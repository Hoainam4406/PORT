# -*- coding: utf-8 -*-
"""Ten architecture ablations around persona x dynamic (S18)."""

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
from model import E0Fusion, LRModel, FMModel, WideDeep, DCN, DeepFM, TransformerCross, MoE, FiLM, Bilinear, TabTransformer

PROJECT = Path(__file__).resolve().parents[1]
ROOT = os.path.abspath(os.environ.get("PORT_RUN_DIR", PROJECT))
S4 = os.path.join(ROOT, "artifacts", "s4_features")
S7 = os.path.join(ROOT, "artifacts", "s7_config")
OUT = os.path.join(ROOT, "artifacts", "s8_registry")
RUNS = os.path.join(ROOT, "runs_arch")
os.makedirs(RUNS, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
schema = json.load(open(os.path.join(S4, "feature_schema.json"), encoding="utf-8"))
DENSE, DYN, TEXT, PREF = schema["dense_cols"], schema["dyn_cols"], schema["text_cols"], schema["pref_cols"]
SEED = 42
CAL = lambda p: p / (p + (1 - p) / 0.25 + 1e-12)


def arrays(df):
    return (torch.tensor(df.persona_id.values, dtype=torch.long),
            torch.tensor(df[PREF].values, dtype=torch.float32),
            torch.tensor(df.category_id.values, dtype=torch.long),
            torch.tensor(df[DENSE].values, dtype=torch.float32),
            torch.tensor(df[TEXT].values, dtype=torch.float32),
            torch.tensor(df[DYN].values, dtype=torch.float32),
            torch.tensor(df.y_click.values, dtype=torch.float32))
























MODELS = {
    "AB8_logistic": LRModel, "AB9_fm": FMModel, "AB10_widedeep": WideDeep,
    "AB11_dcn": DCN, "AB12_deepfm": DeepFM, "AB13_transformer_cross": TransformerCross,
    "AB14_moe_persona": MoE, "AB15_film_persona": FiLM, "AB16_bilinear": Bilinear,
    "AB17_tabtransformer": TabTransformer,
}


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


def predict(model, df, bs=512):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(df), bs):
            a = [t.to(DEVICE) for t in arrays(df.iloc[i:i+bs])[:6]]
            out.append(torch.sigmoid(model(*a)).cpu().numpy())
    return np.concatenate(out)


tr = pd.read_parquet(os.path.join(S4, "train.parquet"))
tr = tr[tr.is_train_sample].reset_index(drop=True)
va = pd.read_parquet(os.path.join(S4, "val.parquet"))
te = pd.read_parquet(os.path.join(S4, "test.parquet"))
ref = np.load(os.path.join(ROOT, "runs", "persona_x_dynamic_seed42", "scores.npz"))["p"]
yte = te.y_click.values; it = te.item_id.values
report, t0 = {}, time.time()
for name, cls in MODELS.items():
    torch.manual_seed(SEED); np.random.seed(SEED); torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    ds = TensorDataset(*arrays(tr))
    g = torch.Generator(); g.manual_seed(SEED)
    loader = DataLoader(ds, batch_size=256, shuffle=True, generator=g, num_workers=0)
    model = cls().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    crit = nn.BCEWithLogitsLoss()
    best_auc, best_state, wait = -1.0, None, 0
    for ep in range(8):
        model.train()
        for b in loader:
            x = [t.to(DEVICE) for t in b]
            opt.zero_grad(set_to_none=True)
            loss = crit(model(*x[:6]), x[6]); loss.backward(); opt.step()
        pv = predict(model, va)
        auc = roc_auc_score(va.y_click.values, pv)
        if auc > best_auc + 1e-6:
            best_auc, best_state, wait = auc, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= 2: break
    model.load_state_dict(best_state)
    d = os.path.join(RUNS, name); os.makedirs(d, exist_ok=True)
    torch.save({"state_dict": best_state, "architecture": name, "seed": SEED}, os.path.join(d, "model.pt"))
    raw = predict(model, te); pc = CAL(raw)
    m = {"name": name, "best_val_auc": float(best_auc), "test_auc": float(roc_auc_score(yte, pc)),
         "ece": ece(pc, yte),
         "logloss": float(-np.mean(yte * np.log(np.clip(pc, 1e-9, 1)) +
                                   (1 - yte) * np.log(np.clip(1 - pc, 1e-9, 1))))}
    np.savez_compressed(os.path.join(d, "scores.npz"), y=yte, p=pc, item_id=it)
    json.dump(m, open(os.path.join(d, "metrics.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    dl = boot(ref, pc, yte, it)
    m["delta_vs_E0"] = {"mean": float(dl.mean()), "ci_low": float(np.percentile(dl, 2.5)),
                        "ci_high": float(np.percentile(dl, 97.5))}
    report[name] = m
    print(name, "AUC", round(m["test_auc"], 4), "Δ", round(m["delta_vs_E0"]["mean"], 4), flush=True)

report["runtime_seconds"] = time.time() - t0
with open(os.path.join(OUT, "architecture_ablations.json"), "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)
state_path = os.path.join(ROOT, "STATE.json")
state = json.load(open(state_path, encoding="utf-8"))
state["stages"]["S18"] = {"input_hash": state["stages"]["S7"]["output_hash"],
                          "output_hash": hashlib.sha256(open(os.path.join(OUT, "architecture_ablations.json"), "rb").read()).hexdigest(),
                          "verified": True, "note": "10 architecture ablations"}
with open(state_path, "w", encoding="utf-8") as f:
    json.dump(state, f, ensure_ascii=False, indent=2)
print("DONE", round(report["runtime_seconds"], 1), "s", flush=True)
