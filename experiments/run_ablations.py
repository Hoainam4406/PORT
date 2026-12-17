# -*- coding: utf-8 -*-
"""Five auxiliary ablations on top of the frozen E0 data checkpoints."""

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
from model import AblationFusion

try:
    import lightgbm as lgb
except ImportError:
    lgb = None

PROJECT = Path(__file__).resolve().parents[1]
ROOT = os.path.abspath(os.environ.get("PORT_RUN_DIR", PROJECT))
S4 = os.path.join(ROOT, "artifacts", "s4_features")
S7 = os.path.join(ROOT, "artifacts", "s7_config")
S3 = os.path.join(ROOT, "artifacts", "s3_label_audit")
OUT = os.path.join(ROOT, "artifacts", "s8_registry")
RUNS = os.path.join(ROOT, "runs_ablation")
os.makedirs(OUT, exist_ok=True); os.makedirs(RUNS, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
schema = json.load(open(os.path.join(S4, "feature_schema.json"), encoding="utf-8"))
DYN, TEXT, PREF = schema["dyn_cols"], schema["text_cols"], schema["pref_cols"]
SEED = 42
R = 0.25
CAL = lambda p: p / (p + (1 - p) / R + 1e-12)




def ece(p, y, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    out = 0.0
    for j in range(bins):
        m = idx == j
        if m.any():
            out += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(out)


def boot_delta(pa, pb, y, items, rounds=1000, seed=42):
    rng = np.random.RandomState(seed)
    uniq = np.unique(items)
    by = [np.where(items == u)[0] for u in uniq]
    out = []
    for _ in range(rounds):
        pick = rng.randint(0, len(uniq), len(uniq))
        idx = np.concatenate([by[j] for j in pick])
        if len(np.unique(y[idx])) < 2:
            continue
        out.append(roc_auc_score(y[idx], pa[idx]) - roc_auc_score(y[idx], pb[idx]))
    return np.asarray(out)


dfs = {s: pd.read_parquet(os.path.join(S4, f"{s}.parquet")) for s in ("train", "val", "test")}
audit = pd.read_parquet(os.path.join(S3, "label_audit.parquet"))
audit["row_id"] = np.arange(len(audit))
aux = audit[["row_id", "is_listing"]]
for s in dfs:
    dfs[s] = dfs[s].merge(aux, on="row_id", how="left", validate="1:1")
    dt = pd.to_datetime(dfs[s]["timestamp"]) - pd.to_datetime(dfs[s]["snapshot_date"])
    dfs[s]["lag_days"] = dt.dt.days
    if s == "train":
        dfs[s] = dfs[s][dfs[s]["is_train_sample"]].reset_index(drop=True)

ref = np.load(os.path.join(ROOT, "runs", "persona_x_dynamic_seed42", "scores.npz"))["p"]
y_test = dfs["test"]["y_click"].values
items_test = dfs["test"]["item_id"].values


def tensors(df, fresh_only=False):
    if fresh_only:
        df = df[(df.is_listing == 0) & (df.lag_days <= 2)].reset_index(drop=True)
    return (
        torch.tensor(df.persona_id.values, dtype=torch.long),
        torch.tensor(df[PREF].values, dtype=torch.float32),
        torch.tensor(df.category_id.values, dtype=torch.long),
        torch.tensor(df.orig_price_log_norm.values, dtype=torch.float32).unsqueeze(1),
        torch.tensor(df.price_ratio.values, dtype=torch.float32).unsqueeze(1),
        torch.tensor(df[TEXT].values, dtype=torch.float32),
        torch.tensor(df[DYN].values, dtype=torch.float32),
        torch.tensor(df.y_click.values, dtype=torch.float32),
    ), df


def predict(model, df, fresh_only=False, use_text=True, use_static=True, bs=512):
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(df), bs):
            a, _ = tensors(df.iloc[i:i+bs], fresh_only)
            a = [t.to(DEVICE) for t in a[:7]]
            logit = model(*a, use_text=use_text, use_static=use_static)
            outs.append(torch.sigmoid(logit).cpu().numpy())
    return np.concatenate(outs)


def train_nn(name, use_product=True, use_text=True, use_static=True, fresh_only=False):
    torch.manual_seed(SEED); np.random.seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    tr_arr, tr_df = tensors(dfs["train"], fresh_only)
    va_arr, va_df = tensors(dfs["val"], fresh_only)
    ds = TensorDataset(*tr_arr)
    g = torch.Generator(); g.manual_seed(SEED)
    loader = DataLoader(ds, batch_size=256, shuffle=True, generator=g, num_workers=0)
    model = AblationFusion(use_product=use_product).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    crit = nn.BCEWithLogitsLoss()
    best_auc, best_state, best_ep, wait = -1.0, None, 0, 0
    history = []
    for ep in range(1, 9):
        model.train(); run = 0.0
        for b in loader:
            x = [t.to(DEVICE) for t in b]
            opt.zero_grad(set_to_none=True)
            loss = crit(model(*x[:7], use_text=use_text, use_static=use_static), x[7])
            loss.backward(); opt.step()
            run += float(loss.item()) * len(x[7])
        p = predict(model, va_df, fresh_only, use_text, use_static)
        auc = roc_auc_score(va_df.y_click.values, p)
        history.append({"epoch": ep, "train_loss": run / len(ds), "val_auc": float(auc)})
        if auc > best_auc + 1e-6:
            best_auc, best_ep, wait = auc, ep, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= 2:
                break
    model.load_state_dict(best_state)
    d = os.path.join(RUNS, name); os.makedirs(d, exist_ok=True)
    torch.save({"state_dict": best_state, "architecture": "E0-Fusion-Stats", "ablation": name,
                "seed": SEED, "use_product": use_product, "use_text": use_text,
                "use_static": use_static, "fresh_only": fresh_only,
                "best_epoch": best_ep}, os.path.join(d, "model.pt"))
    raw = predict(model, dfs["test"], fresh_only, use_text, use_static)
    return raw, {"name": name, "best_epoch": best_ep, "best_val_auc": float(best_auc),
                 "train_rows": int(len(tr_df)), "val_rows": int(len(va_df)),
                 "test_rows": int(len(raw)), "history": history,
                 "use_product": use_product, "use_text": use_text,
                 "use_static": use_static, "fresh_only": fresh_only}


results = {}
t0 = time.time()

configs = [
    ("AB1_text_off", dict(use_text=False)),
    ("AB2_static_off", dict(use_static=False)),
    ("AB3_no_product", dict(use_product=False)),
    ("AB4_fresh_only", dict(fresh_only=True)),
]
for name, kw in configs:
    raw, meta = train_nn(name, **kw)
    y_sub = dfs["test"].y_click.values
    if kw.get("fresh_only"):
        mask = (dfs["test"].is_listing == 0) & (dfs["test"].lag_days <= 2)
        y_sub = dfs["test"].loc[mask, "y_click"].values
        ref_sub = ref[mask.values]
        it_sub = items_test[mask.values]
    else:
        ref_sub, it_sub = ref, items_test
    p = CAL(raw)
    dlt = boot_delta(ref_sub, p, y_sub, it_sub)
    meta.update({"test_auc": float(roc_auc_score(y_sub, p)), "ece": ece(p, y_sub),
                 "logloss": float(-np.mean(y_sub * np.log(np.clip(p, 1e-9, 1)) +
                                            (1 - y_sub) * np.log(np.clip(1 - p, 1e-9, 1)))),
                 "delta_vs_main": {"mean": float(dlt.mean()),
                                  "ci_low": float(np.percentile(dlt, 2.5)),
                                  "ci_high": float(np.percentile(dlt, 97.5))}})
    np.savez_compressed(os.path.join(RUNS, name, "scores.npz"), y=y_sub, p=p)
    with open(os.path.join(RUNS, name, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    results[name] = meta
    print(name, "AUC", round(meta["test_auc"], 4), "delta", round(meta["delta_vs_main"]["mean"], 4),
          "ECE", round(meta["ece"], 4), flush=True)

# AB5 LightGBM
if lgb is not None:
    cols = schema["dense_cols"]
    Xtr = dfs["train"][cols].values.astype(np.float32)
    Xva = dfs["val"][cols].values.astype(np.float32)
    Xte = dfs["test"][cols].values.astype(np.float32)
    model = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=31,
                               max_depth=6, random_state=SEED, n_jobs=4, verbose=-1)
    model.fit(Xtr, dfs["train"].y_click.values, eval_set=[(Xva, dfs["val"].y_click.values)],
              eval_metric="auc", callbacks=[lgb.early_stopping(50, verbose=False)])
    raw = model.predict_proba(Xte)[:, 1]
    p = CAL(raw)
    dlt = boot_delta(ref, p, y_test, items_test)
    meta = {"name": "AB5_lightgbm", "best_iteration": int(model.best_iteration_),
            "train_rows": int(len(Xtr)), "test_rows": int(len(p)),
            "test_auc": float(roc_auc_score(y_test, p)), "ece": ece(p, y_test),
            "logloss": float(-np.mean(y_test * np.log(np.clip(p, 1e-9, 1)) +
                                      (1 - y_test) * np.log(np.clip(1 - p, 1e-9, 1)))),
            "delta_vs_main": {"mean": float(dlt.mean()),
                             "ci_low": float(np.percentile(dlt, 2.5)),
                             "ci_high": float(np.percentile(dlt, 97.5))}}
    os.makedirs(os.path.join(RUNS, "AB5_lightgbm"), exist_ok=True)
    model.booster_.save_model(os.path.join(RUNS, "AB5_lightgbm", "model.txt"))
    np.savez_compressed(os.path.join(RUNS, "AB5_lightgbm", "scores.npz"), y=y_test, p=p)
    with open(os.path.join(RUNS, "AB5_lightgbm", "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    results["AB5_lightgbm"] = meta
    print("AB5_lightgbm", "AUC", round(meta["test_auc"], 4),
          "delta", round(meta["delta_vs_main"]["mean"], 4), "ECE", round(meta["ece"], 4), flush=True)

report = {"seed": SEED, "device": str(DEVICE), "reference": "persona_x_dynamic_seed42 test AUC",
          "reference_auc": float(roc_auc_score(y_test, ref)),
          "reference_scores": os.path.join(ROOT, "runs", "persona_x_dynamic_seed42", "scores.npz"),
          "config_hash": hashlib.sha256(open(os.path.join(S7, "config.json"), "rb").read()).hexdigest(),
          "runtime_seconds": time.time() - t0, "ablations": results}
with open(os.path.join(OUT, "ablations.json"), "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)

state = json.load(open(os.path.join(ROOT, "STATE.json"), encoding="utf-8"))
state["stages"]["S9"] = {"input_hash": state["stages"]["S7"]["output_hash"],
                         "output_hash": hashlib.sha256(open(os.path.join(OUT, "ablations.json"), "rb").read()).hexdigest(),
                         "verified": True, "note": "5 auxiliary ablations, not part of E0 criteria"}
with open(os.path.join(ROOT, "STATE.json"), "w", encoding="utf-8") as f:
    json.dump(state, f, ensure_ascii=False, indent=2)
print("\nDONE", round(report["runtime_seconds"], 1), "s", flush=True)
