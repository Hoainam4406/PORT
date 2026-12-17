# -*- coding: utf-8 -*-
"""S16: clarify whether product dynamics really vary within items."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
ROOT = os.path.abspath(os.environ.get("PORT_RUN_DIR", PROJECT))
ART = os.path.join(ROOT, "artifacts")
S1 = os.path.join(ART, "s1_clean")
S4 = os.path.join(ART, "s4_features")
OUT = os.path.join(ART, "s16_dynamic_clarity")
os.makedirs(OUT, exist_ok=True)

dy = pd.read_parquet(os.path.join(S1, "dynamic.parquet"))
dy["price_l"] = np.log1p(np.maximum(dy.price, 0))
dy["sold_l"] = np.log1p(np.maximum(dy.sold_count, 0))

report = {"stage": "S16", "rows": int(len(dy)), "items": int(dy.id.nunique())}
cols = ["price_l", "discount_rate", "sold_l", "rating_average"]
var = {}
for c in cols:
    g = dy.groupby("id")[c]
    within = float(g.var(ddof=0).mean())
    between = float(g.mean().var(ddof=0))
    total = float(dy[c].var(ddof=0))
    var[c] = {"within_item_var": round(within, 6), "between_item_var": round(between, 6),
              "total_var": round(total, 6),
              "within_share": round(within / (within + between + 1e-12), 4),
              "items_with_multiple_values": int((g.nunique() > 1).sum())}
report["variance_decomposition"] = var

# PIT volatility vs retrospective volatility on the S2 item-day index
pit = pd.read_parquet(os.path.join(ART, "s2_pit", "s2_pit.parquet"))
pit_v = (pit.max_price - pit.min_price) / np.maximum(1000.0, pit.min_price)
glob = dy.groupby("id")["price"].agg(["min", "max"])
pit = pit.join(glob, on="item_id")
retro_v = (pit["max"] - pit["min"]) / np.maximum(1000.0, pit["min"])

def tier(v):
    return np.where(v <= 0.02, 0, np.where(v <= 0.15, 1, 2))

t_pit, t_retro = tier(pit_v.values), tier(retro_v.values)
report["pit_vs_retrospective"] = {
    "item_days": int(len(pit)),
    "pit_tier_share": {str(k): float((t_pit == k).mean()) for k in range(3)},
    "retro_tier_share": {str(k): float((t_retro == k).mean()) for k in range(3)},
    "tier_changed_share": float((t_pit != t_retro).mean()),
    "pit_vol_mean": float(pit_v.mean()), "retro_vol_mean": float(retro_v.mean()),
}
report["signals"] = {
    "deep_share": float((pit.price_signal == "deep").mean()),
    "hot_share": float((pit.velocity_signal == "hot").mean()),
    "flash_share": float((pit.urgency_signal == "flash").mean()),
    "listing_share": float(pit.is_listing.mean()),
    "lag_mean": float(pit.lag_days.mean()), "lag_median": float(pit.lag_days.median()),
}

per_item = dy.groupby("id").agg(
    n_snapshots=("price", "size"),
    price_nunique=("price", "nunique"),
    discount_nunique=("discount_rate", "nunique"),
    sold_nunique=("sold_count", "nunique"),
    price_min=("price", "min"), price_max=("price", "max"),
    price_std=("price", "std")).reset_index()
per_item.to_parquet(os.path.join(OUT, "per_item.parquet"), index=False)

with open(os.path.join(OUT, "report.json"), "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)
state_path = os.path.join(ROOT, "STATE.json")
state = json.load(open(state_path, encoding="utf-8"))
state["stages"]["S16"] = {"input_hash": state["stages"]["S1"]["output_hash"],
                          "output_hash": hashlib.sha256(open(os.path.join(OUT, "report.json"), "rb").read()).hexdigest(),
                          "verified": True}
with open(state_path, "w", encoding="utf-8") as f:
    json.dump(state, f, ensure_ascii=False, indent=2)
print(json.dumps(report, ensure_ascii=False, indent=2))
