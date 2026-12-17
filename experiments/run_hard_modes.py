# -*- coding: utf-8 -*-
"""Hard-mode experiments H1-H4 to stress-test the persona x dynamic claim (S15)."""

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
from model import MLPModel, SeqModel

PROJECT = Path(__file__).resolve().parents[1]
ROOT = os.path.abspath(os.environ.get("PORT_RUN_DIR", PROJECT))
AUD = os.path.join(ROOT, "artifacts", "s3_label_audit", "label_audit.parquet")
S4 = os.path.join(ROOT, "artifacts", "s4_features")
SEQ = os.path.join(ROOT, "artifacts", "s10_dynamic_sequences")
OUT = os.path.join(ROOT, "artifacts", "s8_registry")
LAB = os.path.join(ROOT, "artifacts", "s15_hard_mode_labels")
RUNS = os.path.join(ROOT, "runs_hard")
os.makedirs(LAB, exist_ok=True); os.makedirs(RUNS, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
schema = json.load(open(os.path.join(S4, "feature_schema.json"), encoding="utf-8"))
TEXT, PREF, DYN = schema["text_cols"], schema["pref_cols"], schema["dyn_cols"]
DENSE = schema["dense_cols"]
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
z = (audit.slm_margin.values - 2.3125) / 0.75
q = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def original_match(df):
    p = df.persona_id.values
    ps = df.price_signal.values; vs = df.velocity_signal.values
    disc = np.round(df.discount_rate.values).astype(float)
    price = np.round(df.price.values).astype(float)
    rating = np.round(df.rating_average.values, 1).astype(float)
    rev = df.review_count.values.astype(int)
    m = np.zeros(len(df), bool)
    m |= (p == 0) & ((ps == "deep") & (disc >= 40) | (disc >= 60))
    m |= (p == 1) & (vs == "hot")
    m |= (p == 2) & (rating >= 4.9) & (rev >= 600)
    m |= (p == 3) & ((price <= 45000) | (price <= 65000) & (disc >= 40))
    m |= (p == 4) & (rating >= 4.9) & (disc >= 45)
    return m


match0 = original_match(audit)
rng = np.random.RandomState(42)

# H1: collapsed band + 10% label flips
p_h1 = np.round(0.25 + 0.35 * q, 4)
y_h1 = (rng.rand(len(audit)) < p_h1).astype(int)
flip = rng.rand(len(audit)) < 0.10
y_h1 = (y_h1 ^ flip.astype(int)).astype(int)

# H3: permute signals within (category, timestamp), regenerate labels with original rule
perm = audit.copy()
sig_cols = ["price_signal", "velocity_signal", "urgency_signal", "price",
            "discount_rate", "rating_average", "review_count", "velocity"]
key = perm["category"].astype(str) + "|" + perm["timestamp"].astype(str)
for k, idx in perm.groupby(key).groups.items():
    idx = np.asarray(list(idx))
    order = rng.permutation(len(idx))
    perm.loc[idx, sig_cols] = perm.loc[idx, sig_cols].values[order]
m_h3 = original_match(perm)
p_h3 = np.round(np.where(m_h3, 0.60, 0.01) + np.where(m_h3, 0.25, 0.02) * q, 4)
y_h3 = (rng.rand(len(audit)) < p_h3).astype(int)

# H4 dose-response
alphas = [0.0, 0.25, 0.5, 0.75, 1.0]
p_h4 = {}
y_h4 = {}
for a in alphas:
    pv = np.clip(0.10 + 0.30 * q + a * 0.45 * match0.astype(float), 0, 1)
    p_h4[a] = np.round(pv, 4)
    y_h4[a] = (rng.rand(len(audit)) < pv).astype(int)

lab = audit[["row_id"]].copy()
for name, arr in [("p_h1", p_h1), ("y_h1", y_h1), ("p_h3", p_h3), ("y_h3", y_h3)]:
    lab[name] = arr
for a in alphas:
    lab[f"p_h4_{a}"] = p_h4[a]
    lab[f"y_h4_{a}"] = y_h4[a]
lab.to_parquet(os.path.join(LAB, "labels.parquet"), index=False)
print("LABELS match0", round(match0.mean(), 4), "H1_CTR", round(y_h1.mean(), 4),
      "H3_CTR", round(y_h3.mean(), 4), flush=True)

splits = {}
for s in ("train", "val", "test"):
    d = pd.read_parquet(os.path.join(S4, f"{s}.parquet"))
    d = d.merge(lab, on="row_id", how="left", validate="1:1")
    if s == "train":
        m = d.is_train_sample.values
        d = d[m].reset_index(drop=True)
    splits[s] = d


def mlp_arrays(df, ycol, use_p=True, use_d=True):
    return (torch.tensor(df.persona_id.values, dtype=torch.long),
            torch.tensor(df[PREF].values, dtype=torch.float32),
            torch.tensor(df.category_id.values, dtype=torch.long),
            torch.tensor(df.orig_price_log_norm.values, dtype=torch.float32).unsqueeze(1),
            torch.tensor(df.price_ratio.values, dtype=torch.float32).unsqueeze(1),
            torch.tensor(df[TEXT].values, dtype=torch.float32),
            torch.tensor(df[DYN].values, dtype=torch.float32),
            torch.tensor(df[ycol].values, dtype=torch.float32))


def predict_mlp(model, df, ycol, use_p, use_d, bs=512):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(df), bs):
            a = [t.to(DEVICE) for t in mlp_arrays(df.iloc[i:i+bs], ycol, use_p, use_d)[:7]]
            out.append(torch.sigmoid(model(*a, use_p=use_p, use_d=use_d)).cpu().numpy())
    return np.concatenate(out)


def train_mlp(name, ycol, use_p, use_d, seeds, eval_ycol, tag):
    out = {}
    for seed in seeds:
        torch.manual_seed(seed); np.random.seed(seed); torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        ds = TensorDataset(*mlp_arrays(splits["train"], ycol, use_p, use_d))
        g = torch.Generator(); g.manual_seed(seed)
        loader = DataLoader(ds, batch_size=256, shuffle=True, generator=g, num_workers=0)
        model = MLPModel().to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        crit = nn.BCEWithLogitsLoss()
        best_auc, best_state, wait = -1.0, None, 0
        for ep in range(8):
            model.train()
            for b in loader:
                x = [t.to(DEVICE) for t in b]
                opt.zero_grad(set_to_none=True)
                loss = crit(model(*x[:7], use_p=use_p, use_d=use_d), x[7])
                loss.backward(); opt.step()
            pv = predict_mlp(model, splits["val"], ycol, use_p, use_d)
            auc = roc_auc_score(splits["val"][ycol].values, pv)
            if auc > best_auc + 1e-6:
                best_auc, best_state, wait = auc, copy.deepcopy(model.state_dict()), 0
            else:
                wait += 1
                if wait >= 2: break
        model.load_state_dict(best_state)
        d = os.path.join(RUNS, tag, name, f"seed{seed}"); os.makedirs(d, exist_ok=True)
        torch.save({"state_dict": best_state, "architecture": "E0-Fusion-Stats",
                    "hard_mode": tag, "cell": name, "seed": seed}, os.path.join(d, "model.pt"))
        raw = predict_mlp(model, splits["test"], ycol, use_p, use_d)
        pc = CAL(raw)
        yte = splits["test"][eval_ycol].values
        m = {"cell": name, "seed": seed, "best_val_auc": float(best_auc),
             "test_auc": float(roc_auc_score(yte, pc)), "ece": ece(pc, yte),
             "logloss": float(-np.mean(yte * np.log(np.clip(pc, 1e-9, 1)) +
                                       (1 - yte) * np.log(np.clip(1 - pc, 1e-9, 1))))}
        np.savez_compressed(os.path.join(d, "scores.npz"), y=yte, p=pc,
                            item_id=splits["test"].item_id.values)
        with open(os.path.join(d, "metrics.json"), "w", encoding="utf-8") as f:
            json.dump(m, f, ensure_ascii=False, indent=2)
        out[seed] = m
        print(tag, name, seed, "AUC", round(m["test_auc"], 4), flush=True)
    return out


t0 = time.time()
report = {"device": str(DEVICE), "q_source": "slm_margin", "alphas": alphas,
          "match0_rate": float(match0.mean())}

# H1
res = {}
for cell, up, ud in [("full", True, True), ("persona_only", True, False), ("dynamic_only", False, True)]:
    res[cell] = train_mlp(cell, "y_h1", up, ud, [42, 123, 777], "y_h1", "H1")
report["H1"] = {
    "label": "single band p=0.25+0.35q, 10% label flips",
    "oracle_auc": float(roc_auc_score(splits["test"].y_h1.values, splits["test"].p_h1.values)),
    "summary": {c: {"auc_mean": float(np.mean([v["test_auc"] for v in d.values()])),
                    "auc_std": float(np.std([v["test_auc"] for v in d.values()])),
                    "ece_mean": float(np.mean([v["ece"] for v in d.values()])),
                    "logloss_mean": float(np.mean([v["logloss"] for v in d.values()]))}
                for c, d in res.items()},
}
items = splits["test"].item_id.values
yh1 = splits["test"].y_h1.values
p_full = np.load(os.path.join(RUNS, "H1", "full", "seed42", "scores.npz"))["p"]
report["H1"]["delta"] = {}
for c in ("persona_only", "dynamic_only"):
    pb = np.load(os.path.join(RUNS, "H1", c, "seed42", "scores.npz"))["p"]
    dl = boot(p_full, pb, yh1, items)
    report["H1"]["delta"][f"full_minus_{c}"] = {"mean": float(dl.mean()),
        "ci_low": float(np.percentile(dl, 2.5)), "ci_high": float(np.percentile(dl, 97.5))}

# H2: raw sequences + hide direct dense signals
full_train = pd.read_parquet(os.path.join(S4, "train.parquet"))
mask = full_train.is_train_sample.values
seq_train = np.load(os.path.join(SEQ, "seq_train.npz"))
seq_val = np.load(os.path.join(SEQ, "seq_val.npz"))
seq_test = np.load(os.path.join(SEQ, "seq_test.npz"))
seqs = {"train": (seq_train["seq"][mask], seq_train["lens"][mask]),
        "val": (seq_val["seq"], seq_val["lens"]), "test": (seq_test["seq"], seq_test["lens"])}
HIDE = [DENSE.index(c) for c in ["is_flash_sale", "is_min_price", "velocity_norm",
                                  "persona_x_velocity", "discount_norm"]]


def seq_arrays(df, S, ycol):
    dense = df[DENSE].values.astype(np.float32)
    dense[:, HIDE] = 0.0
    seq, lens = S
    return (torch.tensor(df.persona_id.values, dtype=torch.long),
            torch.tensor(df[PREF].values, dtype=torch.float32),
            torch.tensor(df.category_id.values, dtype=torch.long),
            torch.tensor(dense[:, 0], dtype=torch.float32).unsqueeze(1),
            torch.tensor(dense[:, 2], dtype=torch.float32).unsqueeze(1),
            torch.tensor(df[TEXT].values, dtype=torch.float32),
            torch.tensor(seq, dtype=torch.float32), torch.tensor(lens, dtype=torch.long),
            torch.tensor(df[ycol].values, dtype=torch.float32))


def predict_seq(model, df, S, bs=256):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(df), bs):
            a = [t.to(DEVICE) for t in seq_arrays(df.iloc[i:i+bs],
                 (S[0][i:i+bs], S[1][i:i+bs]), "y_click")[:8]]
            out.append(torch.sigmoid(model(*a)).cpu().numpy())
    return np.concatenate(out)


h2 = {}
for seed in [42, 123, 777]:
    torch.manual_seed(seed); np.random.seed(seed); torch.cuda.manual_seed_all(seed)
    ds = TensorDataset(*seq_arrays(splits["train"], seqs["train"], "y_click"))
    g = torch.Generator(); g.manual_seed(seed)
    loader = DataLoader(ds, batch_size=256, shuffle=True, generator=g, num_workers=0)
    model = SeqModel().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    crit = nn.BCEWithLogitsLoss()
    best_auc, best_state, wait = -1.0, None, 0
    for ep in range(8):
        model.train()
        for b in loader:
            x = [t.to(DEVICE) for t in b]
            opt.zero_grad(set_to_none=True)
            loss = crit(model(*x[:8]), x[8]); loss.backward(); opt.step()
        pv = predict_seq(model, splits["val"], seqs["val"])
        auc = roc_auc_score(splits["val"].y_click.values, pv)
        if auc > best_auc + 1e-6:
            best_auc, best_state, wait = auc, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= 2: break
    model.load_state_dict(best_state)
    d = os.path.join(RUNS, "H2", "full", f"seed{seed}"); os.makedirs(d, exist_ok=True)
    torch.save({"state_dict": best_state, "architecture": "E0-Fusion-Stats-GRU",
                "hard_mode": "H2", "hidden_dense": [DENSE[i] for i in HIDE]},
               os.path.join(d, "model.pt"))
    raw = predict_seq(model, splits["test"], seqs["test"])
    pc = CAL(raw); yte = splits["test"].y_click.values
    m = {"seed": seed, "test_auc": float(roc_auc_score(yte, pc)), "ece": ece(pc, yte)}
    np.savez_compressed(os.path.join(d, "scores.npz"), y=yte, p=pc)
    json.dump(m, open(os.path.join(d, "metrics.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    h2[seed] = m
    print("H2 full", seed, "AUC", round(m["test_auc"], 4), flush=True)
report["H2"] = {"label": "raw GRU sequence, direct dense signals hidden",
                "summary": {"auc_mean": float(np.mean([v["test_auc"] for v in h2.values()])),
                            "auc_std": float(np.std([v["test_auc"] for v in h2.values()])),
                            "ece_mean": float(np.mean([v["ece"] for v in h2.values()]))}}

# H3: train on permuted-signal labels, evaluate on real V4 labels
res_h3 = train_mlp("full", "y_h3", True, True, [42, 123, 777], "y_click", "H3")
report["H3"] = {"label": "labels generated from signals permuted within (category,date); evaluated on real labels",
                "train_ctr": float(splits["train"].y_h3.mean()),
                "summary": {"auc_mean": float(np.mean([v["test_auc"] for v in res_h3.values()])),
                            "auc_std": float(np.std([v["test_auc"] for v in res_h3.values()]))}}

# H4 dose-response, 1 seed
h4 = {}
for a in alphas:
    col = f"y_h4_{a}"
    r = {}
    for cell, up, ud in [("full", True, True), ("persona_only", True, False), ("dynamic_only", False, True)]:
        r[cell] = train_mlp(cell, col, up, ud, [42], col, f"H4_alpha{a}")[42]["test_auc"]
    h4[str(a)] = r
report["H4"] = {"label": "p = 0.10 + 0.30q + alpha*0.45*match", "auc_by_alpha": h4}

report["runtime_seconds"] = time.time() - t0
with open(os.path.join(OUT, "hard_modes.json"), "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)
state_path = os.path.join(ROOT, "STATE.json")
state = json.load(open(state_path, encoding="utf-8"))
state["stages"]["S15"] = {"input_hash": state["stages"]["S7"]["output_hash"],
                          "output_hash": hashlib.sha256(open(os.path.join(OUT, "hard_modes.json"), "rb").read()).hexdigest(),
                          "verified": True, "note": "H1-H4 hard modes"}
with open(state_path, "w", encoding="utf-8") as f:
    json.dump(state, f, ensure_ascii=False, indent=2)
print("DONE", round(report["runtime_seconds"], 1), "s", flush=True)
