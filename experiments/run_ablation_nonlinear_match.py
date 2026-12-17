# -*- coding: utf-8 -*-
"""AB7: nonlinear match rule -> regenerate labels -> rerun control matrix (S14)."""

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
from model import E0FusionStats

PROJECT = Path(__file__).resolve().parents[1]
ROOT = os.path.abspath(os.environ.get("PORT_RUN_DIR", PROJECT))
AUD = os.path.join(ROOT, "artifacts", "s3_label_audit", "label_audit.parquet")
S4 = os.path.join(ROOT, "artifacts", "s4_features")
S7 = os.path.join(ROOT, "artifacts", "s7_config")
OUT = os.path.join(ROOT, "artifacts", "s8_registry")
LAB = os.path.join(ROOT, "artifacts", "s14_nonlinear_labels")
RUNS = os.path.join(ROOT, "runs_ablation", "AB7_nonlinear")
os.makedirs(LAB, exist_ok=True); os.makedirs(RUNS, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
schema = json.load(open(os.path.join(S4, "feature_schema.json"), encoding="utf-8"))
TEXT, PREF = schema["text_cols"], schema["pref_cols"]
SEEDS = [42, 123, 777]
R = 0.25
CAL = lambda p: p / (p + (1 - p) / R + 1e-12)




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


audit = pd.read_parquet(AUD)
audit["row_id"] = np.arange(len(audit))
p = audit.persona_id.values
ps = audit.price_signal.values
vs = audit.velocity_signal.values
us = audit.urgency_signal.values
disc = audit.discount_rate.values
price = audit.price.values
rating = audit.rating_average.values
rev = audit.review_count.values

m = np.zeros(len(audit), dtype=bool)
m |= (p == 0) & (ps == "deep") & (disc >= 40) & ((disc <= 70) | (vs == "hot"))
m |= (p == 1) & (vs == "hot") & (us == "flash") & (rev >= 100)
m |= (p == 2) & (rating >= 4.9) & (rev >= 600) & (disc >= 10) & (disc <= 35)
m |= (p == 3) & ((price <= 45000) ^ ((disc >= 40) & (rating >= 4.5)))
m |= (p == 4) & (((rating >= 4.9) & (disc >= 45)) | ((vs == "hot") & (price <= 150000)))
match_rate = float(m.mean())

z = (audit.slm_margin.values - 2.3125) / 0.75
q = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
low = np.where(m, 0.60, 0.01)
high = np.where(m, 0.85, 0.03)
p_new = np.round(low + (high - low) * q, 4)
rng_y = np.random.RandomState(42)
y_new = (rng_y.rand(len(audit)) < p_new).astype(int)
labels = audit[["row_id"]].copy()
labels["nonlinear_match"] = m.astype(int)
labels["p_click_new"] = p_new
labels["y_click_new"] = y_new
labels.to_parquet(os.path.join(LAB, "labels.parquet"), index=False)
print("NEW_MATCH_RATE", round(m.mean(), 6), "NEW_CTR", round(y_new.mean(), 6), flush=True)

dfs = {}
for split in ("train", "val", "test"):
    d = pd.read_parquet(os.path.join(S4, f"{split}.parquet"))
    d = d.merge(labels, on="row_id", how="left", validate="1:1")
    if split == "train":
        pos = d[d.y_click_new == 1]
        neg = d[d.y_click_new == 0]
        keep = rng_y.choice(neg.index.values, size=int(len(neg) * R), replace=False)
        d = pd.concat([pos, d.loc[keep]]).sort_index().reset_index(drop=True)
    dfs[split] = d


def arrays(df, use_p, use_d, y_col="y_click_new"):
    return (torch.tensor(df.persona_id.values, dtype=torch.long),
            torch.tensor(df[PREF].values, dtype=torch.float32),
            torch.tensor(df.category_id.values, dtype=torch.long),
            torch.tensor(df.orig_price_log_norm.values, dtype=torch.float32).unsqueeze(1),
            torch.tensor(df.price_ratio.values, dtype=torch.float32).unsqueeze(1),
            torch.tensor(df[TEXT].values, dtype=torch.float32),
            torch.tensor(df[schema["dyn_cols"]].values, dtype=torch.float32),
            torch.tensor(df[y_col].values, dtype=torch.float32))


def predict(model, df, use_p, use_d, bs=512):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(df), bs):
            a = [t.to(DEVICE) for t in arrays(df.iloc[i:i+bs], use_p, use_d)[:7]]
            out.append(torch.sigmoid(model(*a, use_p=use_p, use_d=use_d)).cpu().numpy())
    return np.concatenate(out)


def shuffle_labels(df, seed):
    rng = np.random.RandomState(seed)
    y = df.y_click_new.values.copy()
    keys = df[["category", "timestamp", "persona_id"]].astype(str).agg("|".join, axis=1).values
    for k in np.unique(keys):
        idx = np.where(keys == k)[0]
        if len(idx) > 1:
            y[idx] = y[idx][rng.permutation(len(idx))]
    return y


CELLS = {"full": (True, True, False), "persona_only": (True, False, False),
         "dynamic_only": (False, True, False), "placebo": (True, True, True)}
results, scores_store = {}, {}
t0 = time.time()
for cell, (up, ud, shuffle) in CELLS.items():
    for seed in SEEDS:
        torch.manual_seed(seed); np.random.seed(seed); torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        tr = dfs["train"]
        ytr = shuffle_labels(tr, seed) if shuffle else None
        ds = TensorDataset(*arrays(tr, up, ud) if ytr is None else
                           (*arrays(tr, up, ud)[:7], torch.tensor(ytr, dtype=torch.float32)))
        g = torch.Generator(); g.manual_seed(seed)
        loader = DataLoader(ds, batch_size=256, shuffle=True, generator=g, num_workers=0)
        model = E0FusionStats().to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        crit = nn.BCEWithLogitsLoss()
        best_auc, best_state, best_ep, wait = -1.0, None, 0, 0
        for ep in range(1, 9):
            model.train(); run = 0.0
            for b in loader:
                x = [t.to(DEVICE) for t in b]
                opt.zero_grad(set_to_none=True)
                loss = crit(model(*x[:7], use_p=up, use_d=ud), x[7])
                loss.backward(); opt.step(); run += float(loss.item()) * len(x[7])
            pv = predict(model, dfs["val"], up, ud)
            auc = roc_auc_score(dfs["val"].y_click_new.values, pv)
            if auc > best_auc + 1e-6:
                best_auc, best_ep, wait = auc, ep, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                wait += 1
                if wait >= 2: break
        model.load_state_dict(best_state)
        d = os.path.join(RUNS, cell, f"seed{seed}"); os.makedirs(d, exist_ok=True)
        torch.save({"state_dict": best_state, "architecture": "E0-Fusion-Stats",
                    "ablation": "AB7_nonlinear_match", "cell": cell, "seed": seed,
                    "use_persona": up, "use_dynamic": ud}, os.path.join(d, "model.pt"))
        raw = predict(model, dfs["test"], up, ud)
        pc = CAL(raw)
        yte = dfs["test"].y_click_new.values
        m = {"cell": cell, "seed": seed, "best_epoch": best_ep,
             "best_val_auc": float(best_auc), "test_auc": float(roc_auc_score(yte, pc)),
             "ece": ece(pc, yte),
             "logloss": float(-np.mean(yte * np.log(np.clip(pc, 1e-9, 1)) +
                                       (1 - yte) * np.log(np.clip(1 - pc, 1e-9, 1))))}
        np.savez_compressed(os.path.join(d, "scores.npz"), y=yte, p=pc,
                            item_id=dfs["test"].item_id.values)
        with open(os.path.join(d, "metrics.json"), "w", encoding="utf-8") as f:
            json.dump(m, f, ensure_ascii=False, indent=2)
        results.setdefault(cell, []).append(m)
        scores_store[(cell, seed)] = pc
        print(cell, seed, "AUC", round(m["test_auc"], 4), "ECE", round(m["ece"], 4), flush=True)

summary = {c: {"auc_mean": float(np.mean([x["test_auc"] for x in v])),
               "auc_std": float(np.std([x["test_auc"] for x in v])),
               "ece_mean": float(np.mean([x["ece"] for x in v])),
               "logloss_mean": float(np.mean([x["logloss"] for x in v]))}
           for c, v in results.items()}
yte = dfs["test"].y_click_new.values
it = dfs["test"].item_id.values
boot_res = {}
for c in ["persona_only", "dynamic_only", "placebo"]:
    dlt = boot(scores_store[("full", 42)], scores_store[(c, 42)], yte, it)
    boot_res[f"full_minus_{c}"] = {"mean": float(dlt.mean()),
                                   "ci_low": float(np.percentile(dlt, 2.5)),
                                   "ci_high": float(np.percentile(dlt, 97.5)),
                                   "p_positive": float((dlt > 0).mean())}
oracle = float(roc_auc_score(yte, dfs["test"].p_click_new.values))
report = {"name": "AB7_nonlinear_match", "rule": {
    "P0": "deep & disc>=40 & (disc<=70 or hot)",
    "P1": "hot & flash & review>=100",
    "P2": "rating>=4.9 & review>=600 & 10<=disc<=35",
    "P3": "XOR(price<=45000, disc>=40 & rating>=4.5)",
    "P4": "(rating>=4.9 & disc>=45) or (hot & price<=150000)"},
    "match_rate": match_rate, "new_ctr": float(y_new.mean()),
    "oracle_auc_new": oracle, "summary": summary, "delta_vs_full": boot_res,
    "runtime_seconds": time.time() - t0}
with open(os.path.join(OUT, "ablation_nonlinear_match.json"), "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)
state_path = os.path.join(ROOT, "STATE.json")
state = json.load(open(state_path, encoding="utf-8"))
state["stages"]["S14"] = {"input_hash": state["stages"]["S7"]["output_hash"],
                          "output_hash": hashlib.sha256(open(os.path.join(OUT, "ablation_nonlinear_match.json"), "rb").read()).hexdigest(),
                          "verified": True, "note": "AB7 nonlinear label rule"}
with open(state_path, "w", encoding="utf-8") as f:
    json.dump(state, f, ensure_ascii=False, indent=2)
print("ORACLE", round(oracle, 4), "SUMMARY", json.dumps(summary, ensure_ascii=False), flush=True)
