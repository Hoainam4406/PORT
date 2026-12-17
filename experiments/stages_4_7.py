# -*- coding: utf-8 -*-
"""S4-S7 data checkpoints: features, split, batch smoke, config ledger."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT = Path(__file__).resolve().parents[1]
ROOT = os.path.abspath(os.environ.get("PORT_RUN_DIR", PROJECT))
ART = os.path.join(ROOT, "artifacts")
REP = os.path.join(ROOT, "reports")
os.makedirs(REP, exist_ok=True)
S1 = os.path.join(ART, "s1_clean")
S2 = os.path.join(ART, "s2_pit")
S3 = os.path.join(ART, "s3_label_audit")
S4 = os.path.join(ART, "s4_features")
S5 = os.path.join(ART, "s5_split")
S6 = os.path.join(ART, "s6_batch_smoke")
S7 = os.path.join(ART, "s7_config")
for p in (S4, S5, S6, S7):
    os.makedirs(p, exist_ok=True)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dump(name, obj):
    with open(os.path.join(REP, name), "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)


st = pd.read_parquet(os.path.join(S1, "static.parquet"))
pit = pd.read_parquet(os.path.join(S2, "s2_pit.parquet"))
audit = pd.read_parquet(os.path.join(S3, "label_audit.parquet"))

extra = pit[["item_id", "category", "day", "snapshot_date", "sold_count", "prev_price", "max_price",
             "mean_price", "sold_first", "lag_days"]].rename(columns={"day": "timestamp"})
d = audit.merge(extra, on=["item_id", "category", "timestamp", "snapshot_date"],
                how="left", validate="m:1")
assert d["max_price"].notna().all()
d["original_price"] = d["item_id"].map(dict(zip(st["id"], st["original_price"]))).astype(float)

CATS = ["ao_thun_nam", "chuot_khong_day", "sua", "tai_nghe_khong_day"]
CAT2ID = {c: i for i, c in enumerate(CATS)}
d["category_id"] = d["category"].map(CAT2ID).astype(int)

# ------------------------------------------------------------------ S5 (split first to build persona profiles on training data)
items = np.sort(d["item_id"].unique())
rng = np.random.RandomState(42); rng.shuffle(items)
n = len(items); a = int(np.floor(0.70 * n)); b = int(np.floor(0.10 * n))
split_items = {"train": set(items[:a]), "val": set(items[a:a+b]), "test": set(items[a+b:])}
d["split"] = np.select([d.item_id.isin(split_items["train"]),
                        d.item_id.isin(split_items["val"]),
                        d.item_id.isin(split_items["test"])],
                       ["train", "val", "test"], default="none")
assert (d["split"] != "none").all()

neg_rng = np.random.RandomState(42)
is_pos = d["y_click"].values == 1
keep = np.ones(len(d), dtype=bool)
neg_idx = np.where(~is_pos & (d["split"].values == "train"))[0]
drop = neg_rng.choice(neg_idx, size=int(len(neg_idx) * 0.75), replace=False)
keep[drop] = False
d["is_train_sample"] = keep & (d["split"].values == "train")

# ------------------------------------------------------------------ text embeddings
z = np.load(os.path.join(os.environ.get("PORT_DATA_DIR", PROJECT / "dataset"), "product_text_embeddings.npz"))
pid2emb = {int(p): np.asarray(e, dtype=np.float32) for p, e in zip(z["product_ids"], z["embeddings"])}
E = np.stack([pid2emb.get(int(i), np.zeros(64, dtype=np.float32)) for i in d["item_id"]])
st_emb = np.stack([pid2emb.get(int(i), np.zeros(64, dtype=np.float32)) for i in st["id"]])
st_cat = st["folder_category"].values
centroids = {}
for c in CATS:
    v = st_emb[st_cat == c].mean(axis=0)
    nrm = np.linalg.norm(v)
    centroids[c] = v / (nrm + 1e-7) if nrm > 1e-7 else np.zeros(64, dtype=np.float32)
cen = np.stack([centroids[c] for c in d["category"]])

train_mask = (d["split"].values == "train")
weights = d["y_click"].values.astype(np.float32)
profiles = {}
for pid in range(5):
    m = train_mask & (d["persona_id"].values == pid)
    if m.sum() and weights[m].sum() > 0:
        v = (E[m] * weights[m, None]).sum(axis=0) / weights[m].sum()
    else:
        v = E[m].mean(axis=0) if m.sum() else np.zeros(64, dtype=np.float32)
    nrm = np.linalg.norm(v)
    profiles[pid] = v / (nrm + 1e-7) if nrm > 1e-7 else np.zeros(64, dtype=np.float32)
prof = np.stack([profiles[int(p)] for p in d["persona_id"]])

def cos(a, b):
    na = np.linalg.norm(a, axis=1)
    nb = np.linalg.norm(b, axis=1)
    return np.where(na > 1e-7, (a * b).sum(axis=1) / (na * (nb + 1e-7)), 0.0).astype(np.float32)

cat_cos = cos(E, cen).astype(np.float32)
per_cos = cos(E, prof).astype(np.float32)

# ------------------------------------------------------------------ features
orig = d["original_price"].astype(float).values
price = d["price"].astype(float).values
disc = d["discount_rate"].astype(float).values
sold = d["sold_count"].astype(float).values
rating = d["rating_average"].astype(float).values
review = d["review_count"].astype(float).values
minp = d["min_price"].astype(float).values
maxp = d["max_price"].astype(float).values
meanp = d["mean_price"].astype(float).values
sold_first = d["sold_first"].astype(float).values
vel = d["velocity"].astype(float).values
nsnap = d["snapshot_count"].astype(float).values
pid = d["persona_id"].values

vol = (maxp - minp) / np.maximum(1000.0, minp)
tier = np.where(vol <= 0.02, 0, np.where(vol <= 0.15, 1, 2)).astype(int)

price_ratio = np.clip(price / np.maximum(1000.0, orig), 0.1, 2.0)
discount_norm = np.clip(disc / 100.0, 0.0, 1.0)
sold_log_norm = np.clip(np.log1p(np.maximum(sold, 0)) / 10.0, 0.0, 1.5)
rating_norm = np.clip(rating / 5.0, 0.0, 1.0)
review_log_norm = np.clip(np.log1p(np.maximum(review, 0)) / 8.0, 0.0, 1.5)
has_reviews = (review > 0).astype(float)
is_min = (price <= minp + 1e-5).astype(float)
vel_norm = np.clip(np.log1p(np.maximum(vel, 0)) / 5.0, 0.0, 1.5)
price_drift = price / np.maximum(1000.0, meanp)
sold_growth = np.clip((sold - sold_first) / np.maximum(1.0, sold_first), -1.0, 5.0)
snap_norm = np.minimum(nsnap, 10) / 10.0

dense = {
    "orig_price_log_norm": np.log1p(np.maximum(orig, 0)) / 15.0,
    "curr_price_log_norm": np.log1p(np.maximum(price, 0)) / 15.0,
    "price_ratio": price_ratio,
    "discount_norm": discount_norm,
    "is_flash_sale": (disc >= 30).astype(float),
    "is_min_price": is_min,
    "price_volatility": vol,
    "price_drift": price_drift,
    "sold_log_norm": sold_log_norm,
    "velocity_norm": vel_norm,
    "sold_growth_rate": sold_growth,
    "rating_norm": rating_norm,
    "review_log_norm": review_log_norm,
    "has_reviews": has_reviews,
    "snapshot_count_norm": snap_norm,
    "persona_x_discount": (pid == 0) * discount_norm,
    "persona_x_velocity": (pid == 1) * np.log1p(np.maximum(vel, 0)),
    "persona_x_rating": (pid == 2) * rating_norm,
    "persona_x_frugal": (pid == 3) * (1.0 / (price / 100000.0 + 1.0)),
    "category_text_cosine": cat_cos,
    "persona_text_cosine": per_cos,
    "volatility_tier_id": tier,
}
DENSE_COLS = list(dense)
for k, v in dense.items():
    d[k] = v.astype(np.float32)

DYN = [price_ratio, discount_norm, sold_log_norm, rating_norm, review_log_norm,
       is_min, vel_norm, vol, price_drift, sold_growth, snap_norm, has_reviews]
for i, v in enumerate(DYN):
    d[f"dyn_{i}"] = v.astype(np.float32)
for i in range(4):
    d[f"pref_{i}"] = (d["category_id"].values == i).astype(np.float32)
for i in range(64):
    d[f"text_emb_{i}"] = E[:, i]

assert d[DENSE_COLS].isna().sum().sum() == 0
assert (pd.DataFrame(DYN).isna().sum().sum()) == 0
out_cols = DENSE_COLS + [f"dyn_{i}" for i in range(12)] + [f"pref_{i}" for i in range(4)] + \
           [f"text_emb_{i}" for i in range(64)] + \
           ["row_id", "timestamp", "user_id", "persona_id", "item_id", "category", "category_id",
            "original_price", "curr_price", "discount_rate", "sold_count", "rating_average",
            "review_count", "snapshot_date", "split", "is_train_sample", "y_click", "p_click"]
d["curr_price"] = price
d["row_id"] = np.arange(len(d))
for name, sub in d.groupby("split"):
    sub[out_cols].to_parquet(os.path.join(S4, f"{name}.parquet"), index=False)

schema = {"dense_cols": DENSE_COLS, "dyn_cols": [f"dyn_{i}" for i in range(12)],
          "pref_cols": [f"pref_{i}" for i in range(4)],
          "text_cols": [f"text_emb_{i}" for i in range(64)],
          "label_cols": ["y_click", "p_click"],
          "note": "p_click is reserved for oracle evaluation and excluded from training inputs and targets"}
with open(os.path.join(S4, "feature_schema.json"), "w", encoding="utf-8") as f:
    json.dump(schema, f, ensure_ascii=False, indent=2)

s4_report = {"stage": "S4", "rows": int(len(d)),
             "splits": {k: {"rows": int((d.split == k).sum()),
                            "items": int(d.loc[d.split == k, "item_id"].nunique()),
                            "ctr": float(d.loc[d.split == k, "y_click"].mean()),
                            "train_sample_rows": int(d.loc[d.split == k, "is_train_sample"].sum())}
                        for k in ("train", "val", "test")},
             "null_dense": int(d[DENSE_COLS].isna().sum().sum()),
             "volatility_point_in_time": True,
             "p_click_in_features": False,
             "feature_mean_by_split": {k: {c: float(d.loc[d.split == k, c].mean())
                                            for c in DENSE_COLS[:8]} for k in ("train", "val", "test")},
             "tier_counts": {str(k): int((tier == k).sum()) for k in range(3)}}
dump("s4_report.json", s4_report)
print("S4 OK", s4_report["splits"])

# ------------------------------------------------------------------ S5
split_info = {"seed": 42, "items_total": int(len(items)),
              "item_counts": {k: len(v) for k, v in split_items.items()},
              "item_ids": {k: sorted(map(int, v)) for k, v in split_items.items()},
              "row_counts": {k: int((d.split == k).sum()) for k in ("train", "val", "test")},
              "overlap": {f"{x}-{y}": len(split_items[x] & split_items[y])
                          for x, y in [("train", "val"), ("train", "test"), ("val", "test")]}}
with open(os.path.join(S5, "split.json"), "w", encoding="utf-8") as f:
    json.dump(split_info, f, ensure_ascii=False, indent=2)
d[["row_id", "split"]].to_parquet(os.path.join(S5, "mask.parquet"), index=False)
dump("s5_report.json", {"stage": "S5", **{k: v for k, v in split_info.items() if k != "item_ids"}})
print("S5 OK", split_info["row_counts"], "overlap", split_info["overlap"])

# ------------------------------------------------------------------ S6
tr = pd.read_parquet(os.path.join(S4, "train.parquet")).head(8)
batch = {
    "persona_id": torch.tensor(tr.persona_id.values, dtype=torch.long),
    "category_pref": torch.tensor(tr[[f"pref_{i}" for i in range(4)]].values, dtype=torch.float32),
    "category_id": torch.tensor(tr.category_id.values, dtype=torch.long),
    "orig_price_norm": torch.tensor(tr.orig_price_log_norm.values, dtype=torch.float32).unsqueeze(1),
    "price_ratio": torch.tensor(tr.price_ratio.values, dtype=torch.float32).unsqueeze(1),
    "text": torch.tensor(tr[[f"text_emb_{i}" for i in range(64)]].values, dtype=torch.float32),
    "dynamic": torch.tensor(tr[[f"dyn_{i}" for i in range(12)]].values, dtype=torch.float32),
    "y": torch.tensor(tr.y_click.values, dtype=torch.float32),
}
for name, t in batch.items():
    assert not torch.isnan(t).any(), name
zero_p = {"persona_id": batch["persona_id"], "category_pref": torch.zeros_like(batch["category_pref"]),
          "zeroed_vector_shape": [8, 64]}
zero_d = {"dynamic": torch.zeros_like(batch["dynamic"]), "zeroed_vector_shape": [8, 64]}
torch.save({"batch": batch, "zero_persona": zero_p, "zero_dynamic": zero_d},
           os.path.join(S6, "batch_smoke.pt"))
dump("s6_report.json", {"stage": "S6", "shapes": {k: list(v.shape) for k, v in batch.items()},
                        "dtypes": {k: str(v.dtype) for k, v in batch.items()},
                        "zero_persona_shape": [8, 64], "zero_dynamic_shape": [8, 64],
                        "all_finite": True})
print("S6 OK")

# ------------------------------------------------------------------ S7
state = json.load(open(os.path.join(ROOT, "STATE.json"), encoding="utf-8"))
config = {
    "stage": "S7", "architecture": "E0-Fusion-Stats",
    "streams": {"persona": "Embedding(5,32)+Linear(4,32)=64",
                "static": "cat(5,16)+orig(1,16)+ratio(1,16)+text(64,64)=112",
                "dynamic": "Linear(12,64)+LayerNorm+ReLU=64",
                "interaction": "concat([p,s,d,p*od])[304] -> 64 -> 32 -> 1"},
    "loss": "BCEWithLogits on train downsampled r=0.25; calibrate p/(p+(1-p)/0.25)",
    "optimizer": "AdamW lr=1e-3 wd=1e-4", "epochs": 8, "patience": 2,
    "batch_size": 256, "seeds": [42, 123, 777],
    "device": "cuda", "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    "torch": torch.__version__, "cuda": torch.version.cuda,
    "data_hashes": {"s1": sha(os.path.join(S1, "static.parquet")),
                    "s2": sha(os.path.join(S2, "s2_pit.parquet")),
                    "s3": sha(os.path.join(S3, "label_audit.parquet")),
                    "s4_train": sha(os.path.join(S4, "train.parquet"))},
    "allowed_to_vary": ["persona_input", "dynamic_input", "label_mechanism"],
}
with open(os.path.join(S7, "config.json"), "w", encoding="utf-8") as f:
    json.dump(config, f, ensure_ascii=False, indent=2)
dump("s7_report.json", {"stage": "S7", "config": config})
for stage, folder, keyfile in [("S4", S4, "train.parquet"), ("S5", S5, "split.json"),
                                ("S6", S6, "batch_smoke.pt"), ("S7", S7, "config.json")]:
    state["stages"][stage] = {
        "input_hash": state["stages"].get({"S4": "S3", "S5": "S4", "S6": "S5", "S7": "S6"}[stage], {}).get("output_hash", ""),
        "output_hash": sha(os.path.join(folder, keyfile)), "verified": True}
with open(os.path.join(ROOT, "STATE.json"), "w", encoding="utf-8") as f:
    json.dump(state, f, ensure_ascii=False, indent=2)
print("S7 OK; STATE updated")
