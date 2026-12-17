# -*- coding: utf-8 -*-
"""S19: quantitative data-quality audit of interactions, items and preprocessing."""

import hashlib
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import skew
from sklearn.metrics import roc_auc_score

PROJECT = Path(__file__).resolve().parents[1]
ROOT = os.path.abspath(os.environ.get("PORT_RUN_DIR", PROJECT))
DATA = os.path.abspath(os.environ.get("PORT_DATA_DIR", PROJECT / "dataset"))
ART = os.path.join(ROOT, "artifacts")
S4 = os.path.join(ART, "s4_features")
OUT = os.path.join(ART, "s19_data_quality")
FIG = os.path.join(OUT, "figures")
os.makedirs(OUT, exist_ok=True); os.makedirs(FIG, exist_ok=True)
KEYWORDS = ["ao_thun_nam", "chuot_khong_day", "sua", "tai_nghe_khong_day"]

plt.rcParams.update({"font.family": "serif", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight"})

R = {}


def num_desc(s):
    s = pd.to_numeric(s, errors="coerce").dropna()
    return {"n": int(s.size), "min": float(s.min()), "p25": float(s.quantile(.25)),
            "median": float(s.median()), "p75": float(s.quantile(.75)),
            "p95": float(s.quantile(.95)), "max": float(s.max()),
            "mean": float(s.mean()), "std": float(s.std()), "skew": float(skew(s))}


# ------------------------------------------------------------------ raw items
st = pd.concat([pd.read_csv(os.path.join(DATA, k, "static_products.csv")).assign(kw=k) for k in KEYWORDS])
dy = pd.concat([pd.read_csv(os.path.join(DATA, k, "dynamic_products.csv")).assign(kw=k) for k in KEYWORDS])
R["raw_static"] = {
    "rows": int(len(st)), "unique_ids": int(st.id.nunique()),
    "duplicate_ids": int(st.id.duplicated().sum()), "duplicate_names": int(st.name.duplicated().sum()),
    "missing": {c: int(n) for c, n in st.isna().sum().items() if n > 0},
    "original_price": num_desc(st.original_price),
    "zero_or_negative_price": int((pd.to_numeric(st.original_price, errors="coerce") <= 0).sum()),
}
R["raw_dynamic"] = {
    "rows": int(len(dy)), "unique_items": int(dy.id.nunique()),
    "duplicate_item_day": int(dy.duplicated(subset=["id", "created_at_snapshot"]).sum()),
    "missing": {c: int(n) for c, n in dy.isna().sum().items() if n > 0},
    "price": num_desc(dy.price), "discount_rate": num_desc(dy.discount_rate),
    "sold_count": num_desc(dy.sold_count), "rating_average": num_desc(dy.rating_average),
    "share_rating_zero": float((dy.rating_average.fillna(0) == 0).mean()),
    "share_rating_zero_review_zero": float(((dy.rating_average.fillna(0) == 0) &
                                            (dy.review_count.fillna(0) == 0)).mean()),
    "discount_gt_1_share": float((pd.to_numeric(dy.discount_rate, errors="coerce") > 1).mean()),
}

# ------------------------------------------------------------------ interactions
it = pd.read_parquet(os.path.join(DATA, "interactions_v4.parquet"))
it["lag"] = (pd.to_datetime(it.timestamp) - pd.to_datetime(it.snapshot_date)).dt.days
R["interaction"] = {
    "rows": int(len(it)), "cols": list(it.columns),
    "nulls": int(it.isna().sum().sum()),
    "duplicate_full_rows": int(it.duplicated().sum()),
    "duplicate_user_date_cat": int(it.duplicated(subset=["user_id", "timestamp", "category"]).sum()),
    "unique_users": int(it.user_id.nunique()), "unique_items": int(it.item_id.nunique()),
    "unique_dates": int(it.timestamp.nunique()),
    "persona_rule_accuracy": float((it.user_id % 5 == it.persona_id).mean()),
    "ctr": float(it.y_click.mean()), "clicks": int(it.y_click.sum()),
    "match_share": float((it.slm_match == 1).mean()),
    "mean_p_click": float(it.p_click.mean()),
    "calibration_gap": float(it.y_click.mean() - it.p_click.mean()),
    "oracle_auc": float(roc_auc_score(it.y_click, it.p_click)),
    "slm_margin_auc": float(roc_auc_score(it.y_click, it.slm_margin)),
    "signal_cutoff_unique": it.signal_cutoff.unique().tolist(),
    "snapshot_violations": int((it.lag <= 0).sum()),
    "lag": {"mean": float(it.lag.mean()), "median": float(it.lag.median()),
            "p90": float(it.lag.quantile(.9)), "max": int(it.lag.max()),
            "share_lag1": float((it.lag == 1).mean())},
    "p_band_match": [float(it.loc[it.slm_match == 1, "p_click"].min()),
                     float(it.loc[it.slm_match == 1, "p_click"].max())],
    "p_band_mismatch": [float(it.loc[it.slm_match == 0, "p_click"].min()),
                        float(it.loc[it.slm_match == 0, "p_click"].max())],
    "rows_per_keyword_day": sorted(int(v) for v in it.groupby(["category", "timestamp"]).size().unique()),
    "item_freq": num_desc(it.groupby(["category", "item_id"]).size()),
    "user_freq": num_desc(it.groupby("user_id").size()),
}

# ------------------------------------------------------------------ processed features
schema = json.load(open(os.path.join(S4, "feature_schema.json"), encoding="utf-8"))
DENSE, DYN, TEXT = schema["dense_cols"], schema["dyn_cols"], schema["text_cols"]
splits = {s: pd.read_parquet(os.path.join(S4, f"{s}.parquet")) for s in ("train", "val", "test")}
R["features"] = {"shape": {k: list(v.shape) for k, v in splits.items()},
                 "nulls": {k: int(v.isna().sum().sum()) for k, v in splits.items()},
                 "constant_cols": [c for c in DENSE if float(splits["train"][c].std()) < 1e-8]}
full_train = splits["train"]
sample_train = full_train[full_train.is_train_sample]

R["preprocessing"] = {
    "train_rows_full": int(len(full_train)), "train_rows_sampled": int(len(sample_train)),
    "ctr_full": float(full_train.y_click.mean()), "ctr_sampled": float(sample_train.y_click.mean()),
    "negative_kept_share": float((sample_train.y_click == 0).sum() / (full_train.y_click == 0).sum()),
    "log_transform_skew": {
        "original_price": [float(skew(pd.to_numeric(st.original_price, errors="coerce").dropna())),
                           float(skew(np.log1p(np.maximum(pd.to_numeric(st.original_price, errors="coerce").dropna(), 0))))],
        "sold_count": [float(skew(dy.sold_count.fillna(0))),
                       float(skew(np.log1p(dy.sold_count.fillna(0))))],
        "review_count": [float(skew(dy.review_count.fillna(0))),
                         float(skew(np.log1p(dy.review_count.fillna(0))))],
    },
    "discount_norm_after": num_desc(full_train.discount_norm),
    "rating_norm_zero_share": float((full_train.rating_norm == 0).mean()),
    "rating_norm_090_share": float((np.isclose(full_train.rating_norm, 0.90)).mean()),
    "text_embedding_zero_share": float((full_train[TEXT].values == 0).all(axis=1).mean()),
}
p_s = float(sample_train.y_click.mean()); r = 0.25
R["preprocessing"]["ctr_recovered_after_calibration"] = p_s / (p_s + (1 - p_s) / r)

# PSI train->val / train->test for dense features
def psi(a, b, bins=10):
    edges = np.quantile(a, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    pa = np.histogram(a, bins=edges)[0] / len(a)
    pb = np.histogram(b, bins=edges)[0] / len(b)
    return float(np.sum((pb - pa) * np.log((pb + 1e-9) / (pa + 1e-9))))

psi_tab = []
for c in DENSE:
    psi_tab.append([c, psi(full_train[c].values, splits["val"][c].values),
                    psi(full_train[c].values, splits["test"][c].values)])
R["psi"] = psi_tab

# feature-label association and correlation
assoc = []
for c in DENSE:
    assoc.append([c, float(roc_auc_score(full_train.y_click, full_train[c]))])
R["feature_label_auc"] = sorted(assoc, key=lambda x: -abs(x[1] - 0.5))
corr = full_train[DENSE].corr().abs()
pairs = []
for i, a in enumerate(DENSE):
    for b in DENSE[i+1:]:
        pairs.append([a, b, float(corr.loc[a, b])])
R["high_corr_pairs"] = sorted([p for p in pairs if p[2] >= 0.9], key=lambda x: -x[2])[:20]

# persona_text_cosine self-influence (leave-one-out profile)
train_mask = np.ones(len(full_train), bool)
E = full_train[TEXT].values.astype(np.float64)
y = full_train.y_click.values.astype(np.float64)
pids = full_train.persona_id.values
newcos = np.zeros(len(full_train))
for pid in range(5):
    m = pids == pid
    S = (E[m] * y[m, None]).sum(0)
    K = y[m].sum()
    idx = np.where(m)[0]
    for j in idx:
        denom = K - y[j]
        v = (S - y[j] * E[j]) / denom if denom > 0 else E[m].mean(0)
        n = np.linalg.norm(v)
        v = v / (n + 1e-7) if n > 1e-7 else np.zeros(64)
        newcos[j] = float(np.dot(E[j], v) / (np.linalg.norm(E[j]) + 1e-7))
orig = full_train.persona_text_cosine.values
R["persona_profile_loo"] = {
    "max_abs_diff": float(np.max(np.abs(orig - newcos))),
    "mean_abs_diff": float(np.mean(np.abs(orig - newcos))),
    "share_changed_gt_0.01": float((np.abs(orig - newcos) > 0.01).mean()),
}

# ------------------------------------------------------------------ figures
fig, ax = plt.subplots(figsize=(7.5, 4.2))
x = np.arange(len(DENSE))
ax.bar(x, [p[1] for p in psi_tab], color="#56B4E9", label="Train → Val")
ax.bar(x, [p[2] for p in psi_tab], color="#E69F00", alpha=0.7, width=0.5, label="Train → Test")
ax.axhline(0.1, color="#D55E00", linestyle="--", linewidth=1, label="PSI = 0.1")
ax.set_xticks(x, [c for c in DENSE], rotation=70, ha="right", fontsize=7)
ax.set_ylabel("Population Stability Index")
ax.set_title("Feature drift across splits")
ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_psi.png")); plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
for ax, (name, pair) in zip(axes, R["preprocessing"]["log_transform_skew"].items()):
    ax.bar(["raw", "log1p"], pair, color=["#D55E00", "#009E73"])
    ax.set_title(name); ax.set_ylabel("skewness")
fig.suptitle("Log1p reduces heavy tails", fontweight="bold")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_skew.png")); plt.close(fig)

fig, ax = plt.subplots(figsize=(7.5, 4.5))
top = R["feature_label_auc"][:15]
ax.barh([t[0] for t in top][::-1], [abs(t[1] - 0.5) for t in top][::-1], color="#0072B2")
ax.set_xlabel("|AUC − 0.5|")
ax.set_title("Feature–label association (train split)")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_assoc.png")); plt.close(fig)

with open(os.path.join(OUT, "report.json"), "w", encoding="utf-8") as f:
    json.dump(R, f, ensure_ascii=False, indent=2, default=str)
state_path = os.path.join(ROOT, "STATE.json")
state = json.load(open(state_path, encoding="utf-8"))
state["stages"]["S19"] = {"input_hash": state["stages"]["S4"]["output_hash"],
                          "output_hash": hashlib.sha256(open(os.path.join(OUT, "report.json"), "rb").read()).hexdigest(),
                          "verified": True, "note": "data quality audit"}
with open(state_path, "w", encoding="utf-8") as f:
    json.dump(state, f, ensure_ascii=False, indent=2)

print("STATIC", R["raw_static"]["rows"], "missing", R["raw_static"]["missing"])
print("DYNAMIC", R["raw_dynamic"]["rows"], "dup item-day", R["raw_dynamic"]["duplicate_item_day"])
print("INTER", R["interaction"]["rows"], "nulls", R["interaction"]["nulls"],
      "PIT violations", R["interaction"]["snapshot_violations"])
print("CTR", round(R["interaction"]["ctr"], 6), "gap", round(R["interaction"]["calibration_gap"], 6))
print("SAMPLE CTR", round(R["preprocessing"]["ctr_sampled"], 4),
      "RECOVERED", round(R["preprocessing"]["ctr_recovered_after_calibration"], 6))
print("PSI MAX", max(p[1] for p in R["psi"]), max(p[2] for p in R["psi"]))
print("LOO DIFF", R["persona_profile_loo"])
print("SAVED", os.path.join(OUT, "report.json"))
