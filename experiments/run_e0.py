# -*- coding: utf-8 -*-
"""S8: run E0 factorial (static_only/persona_only/dynamic_only/persona_x_dynamic/P x 3 seeds) on local RTX 3050."""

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
S8 = os.path.join(ROOT, "artifacts", "s8_registry")
RUNS = os.path.join(ROOT, "runs")
os.makedirs(S8, exist_ok=True); os.makedirs(RUNS, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DENSE = [f"dense_{i}" for i in range(22)]  # placeholder, replaced below
schema = json.load(open(os.path.join(S4, "feature_schema.json"), encoding="utf-8"))
DYN = schema["dyn_cols"]
TEXT = schema["text_cols"]
PREF = schema["pref_cols"]
SEEDS = [42, 123, 777]
CELLS = {
    "static_only": (False, False, "real"),
    "persona_only": (True, False, "real"),
    "dynamic_only": (False, True, "real"),
    "persona_x_dynamic": (True, True, "real"),
    "placebo":   (True, True, "permuted"),
}
R_SAMPLE = 0.25
CAL = lambda p: p / (p + (1 - p) / R_SAMPLE + 1e-12)




def load(split):
    df = pd.read_parquet(os.path.join(S4, f"{split}.parquet"))
    if split == "train":
        df = df[df["is_train_sample"]].reset_index(drop=True)
    return df


dfs = {s: load(s) for s in ("train", "val", "test")}
print("ROWS", {k: len(v) for k, v in dfs.items()}, "DEVICE", DEVICE, flush=True)


def arrays(df, labels=None):
    y = df["y_click"].values if labels is None else labels
    return (
        torch.tensor(df["persona_id"].values, dtype=torch.long),
        torch.tensor(df[PREF].values, dtype=torch.float32),
        torch.tensor(df["category_id"].values, dtype=torch.long),
        torch.tensor(df["orig_price_log_norm"].values, dtype=torch.float32).unsqueeze(1),
        torch.tensor(df["price_ratio"].values, dtype=torch.float32).unsqueeze(1),
        torch.tensor(df[TEXT].values, dtype=torch.float32),
        torch.tensor(df[DYN].values, dtype=torch.float32),
        torch.tensor(y, dtype=torch.float32),
    )


def permute_labels(df, seed):
    rng = np.random.RandomState(seed)
    y = df["y_click"].values.copy()
    keys = df[["category", "timestamp", "persona_id"]].astype(str).agg("|".join, axis=1).values
    for k in np.unique(keys):
        idx = np.where(keys == k)[0]
        if len(idx) > 1:
            y[idx] = y[idx][rng.permutation(len(idx))]
    return y


def predict(model, df, use_p, use_d, bs=512):
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(df), bs):
            sub = df.iloc[i:i+bs]
            a = [t.to(DEVICE) for t in arrays(sub)[:7]]
            logit = model(*a, use_p=use_p, use_d=use_d)
            outs.append(torch.sigmoid(logit).cpu().numpy())
    return np.concatenate(outs)


def ece(p, y, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    out = 0.0
    for j in range(bins):
        m = idx == j
        if m.any():
            out += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(out)


def bootstrap_delta(y, pa, pb, items, rounds=1000, seed=42):
    rng = np.random.RandomState(seed)
    uniq = np.unique(items)
    idx_by_item = [np.where(items == it)[0] for it in uniq]
    deltas = []
    for _ in range(rounds):
        pick = rng.randint(0, len(uniq), len(uniq))
        idx = np.concatenate([idx_by_item[j] for j in pick])
        if len(np.unique(y[idx])) < 2:
            continue
        deltas.append(roc_auc_score(y[idx], pa[idx]) - roc_auc_score(y[idx], pb[idx]))
    return np.asarray(deltas)


def train_cell(cell, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    use_p, use_d, mech = CELLS[cell]
    tr = dfs["train"]
    lbl = permute_labels(tr, seed) if mech == "permuted" else None
    train_arr = arrays(tr, lbl)
    ds = TensorDataset(*train_arr)
    g = torch.Generator(); g.manual_seed(seed)
    loader = DataLoader(ds, batch_size=256, shuffle=True, generator=g, num_workers=0)
    model = E0FusionStats().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    crit = nn.BCEWithLogitsLoss()
    best_auc, best_state, best_epoch, wait = -1.0, None, 0, 0
    history = []
    for ep in range(1, 9):
        model.train()
        running = 0.0
        for batch in loader:
            x = [t.to(DEVICE, non_blocking=True) for t in batch]
            opt.zero_grad(set_to_none=True)
            logit = model(*x[:7], use_p=use_p, use_d=use_d)
            loss = crit(logit, x[7])
            loss.backward()
            opt.step()
            running += float(loss.item()) * len(x[7])
        vp = predict(model, dfs["val"], use_p, use_d)
        auc = roc_auc_score(dfs["val"]["y_click"].values, vp)
        history.append({"epoch": ep, "train_loss": running / len(ds), "val_auc": float(auc)})
        if auc > best_auc + 1e-6:
            best_auc, best_epoch, wait = auc, ep, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= 2:
                break
    model.load_state_dict(best_state)
    out_dir = os.path.join(RUNS, f"{cell}_seed{seed}")
    os.makedirs(out_dir, exist_ok=True)
    torch.save({
        "state_dict": best_state,
        "architecture": "E0-Fusion-Stats",
        "cell": cell, "seed": seed,
        "use_persona": use_p, "use_dynamic": use_d,
        "label_mechanism": mech,
        "best_epoch": best_epoch, "best_val_auc": float(best_auc),
        "input_schema": {"persona_id": "int64", "pref": f"float32[{len(PREF)}]",
                         "category_id": "int64", "orig": "float32[1]",
                         "ratio": "float32[1]", "text": f"float32[{len(TEXT)}]",
                         "dyn": f"float32[{len(DYN)}]"},
        "calibration": "p/(p+(1-p)/0.25)",
    }, os.path.join(out_dir, "model.pt"))
    test_raw = predict(model, dfs["test"], use_p, use_d)
    y_test = dfs["test"]["y_click"].values
    p_cal = CAL(test_raw)
    metrics = {
        "cell": cell, "seed": seed, "use_persona": use_p, "use_dynamic": use_d,
        "label_mechanism": mech, "best_epoch": best_epoch, "best_val_auc": float(best_auc),
        "test_auc": float(roc_auc_score(y_test, p_cal)),
        "test_logloss": float(-np.mean(y_test * np.log(np.clip(p_cal, 1e-9, 1)) +
                                       (1 - y_test) * np.log(np.clip(1 - p_cal, 1e-9, 1)))),
        "ece": ece(p_cal, y_test), "brier": float(np.mean((p_cal - y_test) ** 2)),
        "mean_pred": float(p_cal.mean()), "history": history,
    }
    out_dir = os.path.join(RUNS, f"{cell}_seed{seed}")
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(os.path.join(out_dir, "scores.npz"),
                        y=y_test, p=p_cal, item_id=dfs["test"]["item_id"].values,
                        tier=dfs["test"]["volatility_tier_id"].values)
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    return metrics


t0 = time.time()
registry = []
for seed in SEEDS:
    for cell in CELLS:
        m = train_cell(cell, seed)
        registry.append(m)
        print(f"{cell} seed={seed} AUC={m['test_auc']:.4f} ECE={m['ece']:.4f} ep={m['best_epoch']}", flush=True)

pd.DataFrame([{k: v for k, v in r.items() if k != "history"} for r in registry]).to_csv(
    os.path.join(S8, "registry.csv"), index=False)

summary = {}
for cell in CELLS:
    vals = [r for r in registry if r["cell"] == cell]
    summary[cell] = {
        "auc_mean": float(np.mean([v["test_auc"] for v in vals])),
        "auc_std": float(np.std([v["test_auc"] for v in vals])),
        "ece_mean": float(np.mean([v["ece"] for v in vals])),
        "ece_std": float(np.std([v["ece"] for v in vals])),
        "logloss_mean": float(np.mean([v["test_logloss"] for v in vals])),
        "logloss_std": float(np.std([v["test_logloss"] for v in vals])),
        "brier_mean": float(np.mean([v["brier"] for v in vals])),
        "brier_std": float(np.std([v["brier"] for v in vals])),
    }

y = dfs["test"]["y_click"].values
items = dfs["test"]["item_id"].values
scores = {c: np.load(os.path.join(RUNS, f"{c}_seed42", "scores.npz"))["p"] for c in CELLS}
oracle = float(roc_auc_score(y, dfs["test"]["p_click"].values))
boot = {}
for c in ["static_only", "persona_only", "dynamic_only", "placebo"]:
    dlt = bootstrap_delta(y, scores["persona_x_dynamic"], scores[c], items, seed=42)
    boot[f"persona_x_dynamic_minus_{c}"] = {
        "mean": float(dlt.mean()), "ci_low": float(np.percentile(dlt, 2.5)),
        "ci_high": float(np.percentile(dlt, 97.5)), "p_positive": float((dlt > 0).mean())}

result = {
    "config_hash": hashlib.sha256(open(os.path.join(S7, "config.json"), "rb").read()).hexdigest(),
    "device": str(DEVICE), "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    "rows": {k: len(v) for k, v in dfs.items()},
    "oracle_auc_test": oracle, "summary": summary, "bootstrap_delta_auc": boot,
    "runtime_seconds": time.time() - t0,
}
with open(os.path.join(S8, "result.json"), "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=2)

state = json.load(open(os.path.join(ROOT, "STATE.json"), encoding="utf-8"))
state["stages"]["S8"] = {
    "input_hash": state["stages"]["S7"]["output_hash"],
    "output_hash": hashlib.sha256(open(os.path.join(S8, "result.json"), "rb").read()).hexdigest(),
    "verified": True}
with open(os.path.join(ROOT, "STATE.json"), "w", encoding="utf-8") as f:
    json.dump(state, f, ensure_ascii=False, indent=2)

print("\nSUMMARY", json.dumps(summary, indent=2), flush=True)
print("ORACLE", oracle, "BOOT", json.dumps(boot, indent=2), flush=True)
print("RUNTIME", round(result["runtime_seconds"], 1), "s", flush=True)
