# -*- coding: utf-8 -*-
"""S17: dynamic interventions — freeze and time-shift the product state."""

import copy
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset
from model import MLP

PROJECT = Path(__file__).resolve().parents[1]
ROOT = os.path.abspath(os.environ.get("PORT_RUN_DIR", PROJECT))
S4 = os.path.join(ROOT, "artifacts", "s4_features")
OUT = os.path.join(ROOT, "artifacts", "s8_registry")
RUNS = os.path.join(ROOT, "runs_dynamic_interventions")
os.makedirs(RUNS, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
schema = json.load(open(os.path.join(S4, "feature_schema.json"), encoding="utf-8"))
DENSE, DYN, TEXT, PREF = schema["dense_cols"], schema["dyn_cols"], schema["text_cols"], schema["pref_cols"]
FEATS = DENSE + DYN
SEEDS = [42, 123, 777]
CAL = lambda p: p / (p + (1 - p) / 0.25 + 1e-12)




def ece(p, y, bins=10):
    edges = np.linspace(0, 1, bins + 1); idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return float(sum(m.mean() * abs(p[m].mean() - y[m].mean())
                     for m in (idx == j for j in range(bins)) if m.any()))


def boot(pa, pb, y, items, rounds=1000, seed=42):
    rng = np.random.RandomState(seed); uniq = np.unique(items)
    by = [np.where(items == u)[0] for u in uniq]; out = []
    for _ in range(rounds):
        idx = np.concatenate([by[j] for j in rng.randint(0, len(uniq), len(uniq))])
        if len(np.unique(y[idx])) >= 2:
            out.append(roc_auc_score(y[idx], pa[idx]) - roc_auc_score(y[idx], pb[idx]))
    return np.asarray(out)


train_full = pd.read_parquet(os.path.join(S4, "train.parquet"))
val = pd.read_parquet(os.path.join(S4, "val.parquet"))
test = pd.read_parquet(os.path.join(S4, "test.parquet"))
allrows = pd.concat([train_full.assign(split="train"), val.assign(split="val"),
                     test.assign(split="test")], ignore_index=True)
allrows["day"] = pd.to_datetime(allrows.timestamp).values.astype("datetime64[D]").astype(int)
by_item = {int(k): np.sort(g.day.values) for k, g in allrows.groupby("item_id")}
index_by_item_day = {(int(r.item_id), int(r.day)): i for i, r in allrows.iterrows()}


def shifted_features(delta=None, freeze=False):
    feat = allrows.copy()
    src = np.empty(len(allrows), dtype=np.int64)
    for i, r in enumerate(allrows.itertuples()):
        item = int(r.item_id)
        if freeze:
            target = int(by_item[item][0])
        elif delta is None:
            src[i] = i; continue
        else:
            target = int(r.day) + delta
        dates = by_item[item]
        pos = int(np.searchsorted(dates, target))
        cands = [p for p in (pos - 1, pos) if 0 <= p < len(dates)]
        best = min(cands, key=lambda p: abs(int(dates[p]) - target))
        src[i] = index_by_item_day[(item, int(dates[best]))]
    if not freeze and delta is not None:
        # src already filled
        pass
    if freeze:
        src = np.array([index_by_item_day[(int(r.item_id), int(by_item[int(r.item_id)][0]))]
                        for r in allrows.itertuples()], dtype=np.int64)
    feat[FEATS] = allrows.iloc[src][FEATS].values
    tr = feat[(feat.split == "train") & feat.is_train_sample].reset_index(drop=True)
    va = feat[feat.split == "val"].reset_index(drop=True)
    te = feat[feat.split == "test"].reset_index(drop=True)
    return tr, va, te


def arrays(df):
    return (torch.tensor(df.persona_id.values, dtype=torch.long),
            torch.tensor(df[PREF].values, dtype=torch.float32),
            torch.tensor(df.category_id.values, dtype=torch.long),
            torch.tensor(df.orig_price_log_norm.values, dtype=torch.float32).unsqueeze(1),
            torch.tensor(df.price_ratio.values, dtype=torch.float32).unsqueeze(1),
            torch.tensor(df[TEXT].values, dtype=torch.float32),
            torch.tensor(df[DYN].values, dtype=torch.float32),
            torch.tensor(df.y_click.values, dtype=torch.float32))


def predict(model, df, bs=512):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(df), bs):
            a = [t.to(DEVICE) for t in arrays(df.iloc[i:i+bs])[:7]]
            out.append(torch.sigmoid(model(*a)).cpu().numpy())
    return np.concatenate(out)


VARIANTS = {"baseline": None, "freeze_first": "freeze", "shift_m7": -7,
            "shift_p1": 1, "shift_p7": 7}
report, store = {}, {}
t0 = time.time()
for name, spec in VARIANTS.items():
    tr, va, te = shifted_features(freeze=(spec == "freeze"),
                                  delta=spec if isinstance(spec, int) else None)
    res = {}
    for seed in SEEDS:
        torch.manual_seed(seed); np.random.seed(seed); torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        ds = TensorDataset(*arrays(tr))
        g = torch.Generator(); g.manual_seed(seed)
        loader = DataLoader(ds, batch_size=256, shuffle=True, generator=g, num_workers=0)
        model = MLP().to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        crit = nn.BCEWithLogitsLoss()
        best_auc, best_state, wait = -1.0, None, 0
        for ep in range(8):
            model.train()
            for b in loader:
                x = [t.to(DEVICE) for t in b]
                opt.zero_grad(set_to_none=True)
                loss = crit(model(*x[:7]), x[7]); loss.backward(); opt.step()
            pv = predict(model, va)
            auc = roc_auc_score(va.y_click.values, pv)
            if auc > best_auc + 1e-6:
                best_auc, best_state, wait = auc, copy.deepcopy(model.state_dict()), 0
            else:
                wait += 1
                if wait >= 2: break
        model.load_state_dict(best_state)
        d = os.path.join(RUNS, name, f"seed{seed}"); os.makedirs(d, exist_ok=True)
        torch.save({"state_dict": best_state, "architecture": "E0-Fusion-Stats",
                    "variant": name, "seed": seed}, os.path.join(d, "model.pt"))
        raw = predict(model, te); pc = CAL(raw); yte = te.y_click.values
        m = {"variant": name, "seed": seed, "best_val_auc": float(best_auc),
             "test_auc": float(roc_auc_score(yte, pc)), "ece": ece(pc, yte),
             "logloss": float(-np.mean(yte * np.log(np.clip(pc, 1e-9, 1)) +
                                       (1 - yte) * np.log(np.clip(1 - pc, 1e-9, 1))))}
        np.savez_compressed(os.path.join(d, "scores.npz"), y=yte, p=pc, item_id=te.item_id.values)
        json.dump(m, open(os.path.join(d, "metrics.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        res[seed] = m
        store[(name, seed)] = pc
        print(name, seed, "AUC", round(m["test_auc"], 4), flush=True)
    report[name] = {"summary": {"auc_mean": float(np.mean([v["test_auc"] for v in res.values()])),
                                "auc_std": float(np.std([v["test_auc"] for v in res.values()])),
                                "ece_mean": float(np.mean([v["ece"] for v in res.values()])),
                                "logloss_mean": float(np.mean([v["logloss"] for v in res.values()]))}}
    yte = te.y_click.values; items = te.item_id.values
    dlt = boot(store[("baseline", 42)], store[(name, 42)], yte, items)
    report[name]["delta_vs_baseline"] = {"mean": float(dlt.mean()),
        "ci_low": float(np.percentile(dlt, 2.5)), "ci_high": float(np.percentile(dlt, 97.5))}

report["runtime_seconds"] = time.time() - t0
with open(os.path.join(OUT, "dynamic_interventions.json"), "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)
state_path = os.path.join(ROOT, "STATE.json")
state = json.load(open(state_path, encoding="utf-8"))
state["stages"]["S17"] = {"input_hash": state["stages"]["S4"]["output_hash"],
                          "output_hash": hashlib.sha256(open(os.path.join(OUT, "dynamic_interventions.json"), "rb").read()).hexdigest(),
                          "verified": True, "note": "freeze/time-shift dynamic interventions"}
with open(state_path, "w", encoding="utf-8") as f:
    json.dump(state, f, ensure_ascii=False, indent=2)
print("DONE", round(report["runtime_seconds"], 1), "s", flush=True)
