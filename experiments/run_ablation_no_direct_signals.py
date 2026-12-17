# -*- coding: utf-8 -*-
"""Ablation 3: hide direct point-in-time rule signals (S13)."""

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
S4 = os.path.join(ROOT, "artifacts", "s4_features")
S7 = os.path.join(ROOT, "artifacts", "s7_config")
OUT = os.path.join(ROOT, "artifacts", "s8_registry")
RUNS = os.path.join(ROOT, "runs_ablation", "AB6_no_direct_signals")
os.makedirs(RUNS, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
schema = json.load(open(os.path.join(S4, "feature_schema.json"), encoding="utf-8"))
TEXT, PREF = schema["text_cols"], schema["pref_cols"]
DENSE = schema["dense_cols"]
DYN = schema["dyn_cols"]
HIDE_DENSE = [DENSE.index(c) for c in ["is_flash_sale", "is_min_price", "velocity_norm", "persona_x_velocity"]]
HIDE_DYN = [5, 6]
SEEDS = [42, 123, 777]
CAL = lambda p: p / (p + (1 - p) / 0.25 + 1e-12)




def arrays(df, hide=True):
    dense = df[DENSE].values.astype(np.float32)
    dyn = df[DYN].values.astype(np.float32)
    if hide:
        dense[:, HIDE_DENSE] = 0.0
        dyn[:, HIDE_DYN] = 0.0
    return (torch.tensor(df.persona_id.values, dtype=torch.long),
            torch.tensor(df[PREF].values, dtype=torch.float32),
            torch.tensor(df.category_id.values, dtype=torch.long),
            torch.tensor(dense[:, 0], dtype=torch.float32).unsqueeze(1),
            torch.tensor(dense[:, 2], dtype=torch.float32).unsqueeze(1),
            torch.tensor(df[TEXT].values, dtype=torch.float32),
            torch.tensor(dyn, dtype=torch.float32),
            torch.tensor(df.y_click.values, dtype=torch.float32))


def predict(model, df, bs=512):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(df), bs):
            a = [t.to(DEVICE) for t in arrays(df.iloc[i:i+bs])[:7]]
            out.append(torch.sigmoid(model(*a)).cpu().numpy())
    return np.concatenate(out)


def ece(p, y, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return float(sum(m.mean() * abs(p[m].mean() - y[m].mean())
                     for m in (idx == j for j in range(bins)) if m.any()))


def boot(pa, pb, y, items, rounds=1000, seed=42):
    rng = np.random.RandomState(seed)
    uniq = np.unique(items); by = [np.where(items == u)[0] for u in uniq]
    out = []
    for _ in range(rounds):
        idx = np.concatenate([by[j] for j in rng.randint(0, len(uniq), len(uniq))])
        if len(np.unique(y[idx])) >= 2:
            out.append(roc_auc_score(y[idx], pa[idx]) - roc_auc_score(y[idx], pb[idx]))
    return np.asarray(out)


train = pd.read_parquet(os.path.join(S4, "train.parquet"))
train = train[train.is_train_sample].reset_index(drop=True)
val = pd.read_parquet(os.path.join(S4, "val.parquet"))
test = pd.read_parquet(os.path.join(S4, "test.parquet"))
y_te = test.y_click.values
items_te = test.item_id.values
ref = np.load(os.path.join(ROOT, "runs", "persona_x_dynamic_seed42", "scores.npz"))["p"]

metrics, hist_all = {}, {}
t0 = time.time()
for seed in SEEDS:
    torch.manual_seed(seed); np.random.seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    ds = TensorDataset(*arrays(train))
    g = torch.Generator(); g.manual_seed(seed)
    loader = DataLoader(ds, batch_size=256, shuffle=True, generator=g, num_workers=0)
    model = E0FusionStats().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    crit = nn.BCEWithLogitsLoss()
    best_auc, best_state, best_ep, wait, hist = -1.0, None, 0, 0, []
    for ep in range(1, 9):
        model.train(); run = 0.0
        for b in loader:
            x = [t.to(DEVICE) for t in b]
            opt.zero_grad(set_to_none=True)
            loss = crit(model(*x[:7]), x[7])
            loss.backward(); opt.step()
            run += float(loss.item()) * len(x[7])
        p = predict(model, val)
        auc = roc_auc_score(val.y_click.values, p)
        hist.append({"epoch": ep, "train_loss": run / len(ds), "val_auc": float(auc)})
        if auc > best_auc + 1e-6:
            best_auc, best_ep, wait = auc, ep, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= 2: break
    model.load_state_dict(best_state)
    d = os.path.join(RUNS, f"seed{seed}"); os.makedirs(d, exist_ok=True)
    torch.save({"state_dict": best_state, "architecture": "E0-Fusion-Stats",
                "ablation": "AB6_no_direct_signals", "seed": seed,
                "hidden_dense": [DENSE[i] for i in HIDE_DENSE],
                "hidden_dyn_index": HIDE_DYN}, os.path.join(d, "model.pt"))
    raw = predict(model, test)
    p = CAL(raw)
    m = {"seed": seed, "best_epoch": best_ep, "best_val_auc": float(best_auc),
         "test_auc": float(roc_auc_score(y_te, p)), "ece": ece(p, y_te),
         "logloss": float(-np.mean(y_te * np.log(np.clip(p, 1e-9, 1)) +
                                   (1 - y_te) * np.log(np.clip(1 - p, 1e-9, 1)))),
         "history": hist}
    np.savez_compressed(os.path.join(d, "scores.npz"), y=y_te, p=p)
    with open(os.path.join(d, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(m, f, ensure_ascii=False, indent=2)
    metrics[str(seed)] = m
    hist_all[str(seed)] = hist
    print("AB6 seed", seed, "AUC", round(m["test_auc"], 4), "ECE", round(m["ece"], 4), flush=True)

p42 = np.load(os.path.join(RUNS, "seed42", "scores.npz"))["p"]
dlt = boot(ref, p42, y_te, items_te)
report = {
    "name": "AB6_no_direct_signals", "seeds": SEEDS, "device": str(DEVICE),
    "hidden_dense": [DENSE[i] for i in HIDE_DENSE], "hidden_dyn_index": HIDE_DYN,
    "note": "The retained discount feature can still indicate a flash sale at 30% or more",
    "summary": {"auc_mean": float(np.mean([m["test_auc"] for m in metrics.values()])),
                "auc_std": float(np.std([m["test_auc"] for m in metrics.values()])),
                "ece_mean": float(np.mean([m["ece"] for m in metrics.values()])),
                "logloss_mean": float(np.mean([m["logloss"] for m in metrics.values()]))},
    "delta_vs_main": {"mean": float(dlt.mean()), "ci_low": float(np.percentile(dlt, 2.5)),
                      "ci_high": float(np.percentile(dlt, 97.5)), "p_positive": float((dlt > 0).mean())},
    "per_seed": metrics, "history": hist_all,
    "runtime_seconds": time.time() - t0,
}
with open(os.path.join(OUT, "ablation_no_direct_signals.json"), "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)
state_path = os.path.join(ROOT, "STATE.json")
state = json.load(open(state_path, encoding="utf-8"))
state["stages"]["S13"] = {"input_hash": state["stages"]["S7"]["output_hash"],
                          "output_hash": hashlib.sha256(open(os.path.join(OUT, "ablation_no_direct_signals.json"), "rb").read()).hexdigest(),
                          "verified": True, "note": "AB6 diagnostic outside the E0 comparisons"}
with open(state_path, "w", encoding="utf-8") as f:
    json.dump(state, f, ensure_ascii=False, indent=2)
print("SUMMARY", report["summary"], "DELTA", report["delta_vs_main"], flush=True)
