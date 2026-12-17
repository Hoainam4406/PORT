# -*- coding: utf-8 -*-
"""S10: build point-in-time dynamic sequences for compressor ablations."""

import hashlib
import json
import os
from pathlib import Path
from datetime import timedelta

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
ROOT = os.path.abspath(os.environ.get("PORT_RUN_DIR", PROJECT))
S1 = os.path.join(ROOT, "artifacts", "s1_clean")
S4 = os.path.join(ROOT, "artifacts", "s4_features")
OUT = os.path.join(ROOT, "artifacts", "s10_dynamic_sequences")
REP = os.path.join(ROOT, "reports")
os.makedirs(REP, exist_ok=True)
os.makedirs(OUT, exist_ok=True)
T = 12


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


st = pd.read_parquet(os.path.join(S1, "static.parquet"))
dy = pd.read_parquet(os.path.join(S1, "dynamic.parquet"))
dy["_date"] = pd.to_datetime(dy["created_at_snapshot"]).dt.date
orig = dict(zip(st["id"], pd.to_numeric(st["original_price"], errors="coerce")))
by_item = {i: g.sort_values("created_at_snapshot") for i, g in dy.groupby("id")}


def row_features(item_id, price, disc, sold, rating, review, cummin):
    return [
        float(np.clip(price / max(1000.0, orig.get(item_id, 0.0)), 0.1, 2.0)),
        float(np.clip(disc / 100.0, 0.0, 1.0)),
        float(np.clip(np.log1p(max(0.0, sold)) / 10.0, 0.0, 1.5)),
        float(np.clip(rating / 5.0, 0.0, 1.0)),
        float(np.clip(np.log1p(max(0.0, review)) / 8.0, 0.0, 1.5)),
        float(price <= cummin + 1e-5),
    ]


report = {"stage": "S10", "T": T, "channels": [
    "price_ratio", "discount_norm", "sold_log_norm", "rating_norm", "review_log_norm", "is_min_price"],
          "splits": {}}
for split in ("train", "val", "test"):
    df = pd.read_parquet(os.path.join(S4, f"{split}.parquet"))
    seq = np.zeros((len(df), T, 6), dtype=np.float32)
    lens = np.zeros(len(df), dtype=np.int64)
    for k, r in enumerate(df.itertuples()):
        day = pd.to_datetime(r.timestamp).date()
        past = by_item.get(int(r.item_id))
        past = past[past["_date"] < day] if past is not None else None
        if past is None or len(past) == 0:
            d0 = day - timedelta(days=1)
            vals = [float(orig.get(int(r.item_id), 0.0)), 0.0, 0.0, 0.0, 0, float(orig.get(int(r.item_id), 0.0))]
            prices = [vals[0]]
            seq[k, 0] = row_features(int(r.item_id), vals[0], 0, 0, 0, 0, vals[0])
            lens[k] = 1
            continue
        sub = past.tail(T)
        prices_all = past["price"].astype(float).values
        cm = np.minimum.accumulate(prices_all)[-len(sub):]
        feats = []
        for (_, s), cmin in zip(sub.iterrows(), cm):
            feats.append(row_features(int(r.item_id), float(s["price"]), float(s["discount_rate"]),
                                       float(s["sold_count"]), float(s["rating_average"]),
                                       float(s["review_count"]), float(cmin)))
        L = len(feats)
        seq[k, :L] = feats
        lens[k] = L
    np.savez_compressed(os.path.join(OUT, f"seq_{split}.npz"), seq=seq, lens=lens)
    report["splits"][split] = {
        "rows": int(len(df)), "seq_shape": list(seq.shape),
        "lens_mean": float(lens.mean()), "lens_median": float(np.median(lens)),
        "lens_max": int(lens.max()), "full_T_share": float((lens == T).mean()),
        "listing_like_share": float((lens == 1).mean())}
    print(split, report["splits"][split], flush=True)

with open(os.path.join(REP, "s10_report.json"), "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)
state = json.load(open(os.path.join(ROOT, "STATE.json"), encoding="utf-8"))
state["stages"]["S10"] = {"input_hash": state["stages"]["S4"]["output_hash"],
                          "output_hash": sha(os.path.join(OUT, "seq_train.npz")),
                          "verified": True}
with open(os.path.join(ROOT, "STATE.json"), "w", encoding="utf-8") as f:
    json.dump(state, f, ensure_ascii=False, indent=2)
print("S10 DONE")
