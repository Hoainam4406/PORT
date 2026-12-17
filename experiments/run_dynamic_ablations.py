# -*- coding: utf-8 -*-
"""S11: five dynamic-compressor ablations (GRU, LSTM, attention, CNN1D, transformer)."""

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
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset
from model import CompressorModel

PROJECT = Path(__file__).resolve().parents[1]
ROOT = os.path.abspath(os.environ.get("PORT_RUN_DIR", PROJECT))
S4 = os.path.join(ROOT, "artifacts", "s4_features")
SEQ = os.path.join(ROOT, "artifacts", "s10_dynamic_sequences")
S7 = os.path.join(ROOT, "artifacts", "s7_config")
OUT = os.path.join(ROOT, "artifacts", "s8_registry")
RUNS = os.path.join(ROOT, "runs_dynamic")
os.makedirs(RUNS, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
schema = json.load(open(os.path.join(S4, "feature_schema.json"), encoding="utf-8"))
TEXT, PREF = schema["text_cols"], schema["pref_cols"]
SEED, R = 42, 0.25
CAL = lambda p: p / (p + (1 - p) / R + 1e-12)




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


data = {}
for split in ("train", "val", "test"):
    df = pd.read_parquet(os.path.join(S4, f"{split}.parquet"))
    z = np.load(os.path.join(SEQ, f"seq_{split}.npz"))
    if split == "train":
        m = df["is_train_sample"].values
        df = df[m].reset_index(drop=True)
        seq, lens = z["seq"][m], z["lens"][m]
    else:
        seq, lens = z["seq"], z["lens"]
    data[split] = (df, seq, lens)

ref = np.load(os.path.join(ROOT, "runs", "persona_x_dynamic_seed42", "scores.npz"))["p"]
y_te = data["test"][0]["y_click"].values
it_te = data["test"][0]["item_id"].values


def arrays(df, seq, lens):
    return (torch.tensor(df.persona_id.values, dtype=torch.long),
            torch.tensor(df[PREF].values, dtype=torch.float32),
            torch.tensor(df.category_id.values, dtype=torch.long),
            torch.tensor(df.orig_price_log_norm.values, dtype=torch.float32).unsqueeze(1),
            torch.tensor(df.price_ratio.values, dtype=torch.float32).unsqueeze(1),
            torch.tensor(df[TEXT].values, dtype=torch.float32),
            torch.tensor(seq, dtype=torch.float32),
            torch.tensor(lens, dtype=torch.long),
            torch.tensor(df.y_click.values, dtype=torch.float32))


def predict(model, df, seq, lens, bs=256):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(df), bs):
            a = [t.to(DEVICE) for t in arrays(df.iloc[i:i+bs], seq[i:i+bs], lens[i:i+bs])[:8]]
            out.append(torch.sigmoid(model(*a)).cpu().numpy())
    return np.concatenate(out)


results = {}
t0 = time.time()
for kind in ["gru", "lstm", "attention", "cnn", "transformer"]:
    torch.manual_seed(SEED); np.random.seed(SEED); torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    tr_df, tr_seq, tr_lens = data["train"]
    ds = TensorDataset(*arrays(tr_df, tr_seq, tr_lens))
    g = torch.Generator(); g.manual_seed(SEED)
    loader = DataLoader(ds, batch_size=256, shuffle=True, generator=g, num_workers=0)
    model = CompressorModel(kind).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    crit = nn.BCEWithLogitsLoss()
    best_auc, best_state, best_ep, wait, hist = -1.0, None, 0, 0, []
    for ep in range(1, 9):
        model.train(); run = 0.0
        for b in loader:
            x = [t.to(DEVICE) for t in b]
            opt.zero_grad(set_to_none=True)
            loss = crit(model(*x[:8]), x[8])
            loss.backward(); opt.step()
            run += float(loss.item()) * len(x[8])
        va_df, va_seq, va_lens = data["val"]
        p = predict(model, va_df, va_seq, va_lens)
        auc = roc_auc_score(va_df.y_click.values, p)
        hist.append({"epoch": ep, "train_loss": run / len(ds), "val_auc": float(auc)})
        if auc > best_auc + 1e-6:
            best_auc, best_ep, wait = auc, ep, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= 2: break
    model.load_state_dict(best_state)
    d = os.path.join(RUNS, kind); os.makedirs(d, exist_ok=True)
    torch.save({"state_dict": best_state, "architecture": "E0-Fusion-Stats", "compressor": kind,
                "seed": SEED, "best_epoch": best_ep}, os.path.join(d, "model.pt"))
    te_df, te_seq, te_lens = data["test"]
    raw = predict(model, te_df, te_seq, te_lens)
    p = CAL(raw)
    dlt = boot(ref, p, y_te, it_te)
    meta = {"name": f"D_{kind}", "compressor": kind, "best_epoch": best_ep,
            "best_val_auc": float(best_auc), "train_rows": int(len(tr_df)),
            "test_auc": float(roc_auc_score(y_te, p)), "ece": ece(p, y_te),
            "logloss": float(-np.mean(y_te * np.log(np.clip(p, 1e-9, 1)) +
                                      (1 - y_te) * np.log(np.clip(1 - p, 1e-9, 1)))),
            "delta_vs_main": {"mean": float(dlt.mean()), "ci_low": float(np.percentile(dlt, 2.5)),
                             "ci_high": float(np.percentile(dlt, 97.5))}, "history": hist}
    np.savez_compressed(os.path.join(d, "scores.npz"), y=y_te, p=p)
    with open(os.path.join(d, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    results[f"D_{kind}"] = meta
    print(kind, "AUC", round(meta["test_auc"], 4), "delta", round(meta["delta_vs_main"]["mean"], 4),
          "ECE", round(meta["ece"], 4), "ep", best_ep, flush=True)

report = {"stage": "S11", "seed": SEED, "device": str(DEVICE),
          "reference": "persona_x_dynamic_seed42", "reference_auc": float(roc_auc_score(y_te, ref)),
          "sequence_T": 12, "note": "Only the dynamic sequence encoder is changed",
          "runtime_seconds": time.time() - t0, "results": results}
with open(os.path.join(OUT, "dynamic_ablations.json"), "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)
state = json.load(open(os.path.join(ROOT, "STATE.json"), encoding="utf-8"))
state["stages"]["S11"] = {"input_hash": state["stages"]["S10"]["output_hash"],
                          "output_hash": hashlib.sha256(open(os.path.join(OUT, "dynamic_ablations.json"), "rb").read()).hexdigest(),
                          "verified": True}
with open(os.path.join(ROOT, "STATE.json"), "w", encoding="utf-8") as f:
    json.dump(state, f, ensure_ascii=False, indent=2)
print("DONE", round(report["runtime_seconds"], 1), "s", flush=True)
