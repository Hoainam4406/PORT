# -*- coding: utf-8 -*-
"""S1-S3 data checkpoints: clean, point-in-time index, label audit."""

import hashlib
import json
import os
from pathlib import Path
from datetime import timedelta

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
ROOT = os.path.abspath(os.environ.get("PORT_RUN_DIR", PROJECT))
DATA = os.path.abspath(os.environ.get("PORT_DATA_DIR", PROJECT / "dataset"))
ART = os.path.join(ROOT, "artifacts")
REP = os.path.join(ROOT, "reports")
os.makedirs(REP, exist_ok=True)
KEYWORDS = ["ao_thun_nam", "chuot_khong_day", "sua", "tai_nghe_khong_day"]
S1 = os.path.join(ART, "s1_clean")
S2 = os.path.join(ART, "s2_pit")
S3 = os.path.join(ART, "s3_label_audit")
for p in (S1, S2, S3):
    os.makedirs(p, exist_ok=True)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dump_report(name, obj):
    with open(os.path.join(REP, name), "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)


def col_stats(df):
    out = {}
    for c in df.columns:
        s = df[c]
        d = {"dtype": str(s.dtype), "null": int(s.isna().sum()), "unique": int(s.nunique())}
        if pd.api.types.is_numeric_dtype(s):
            d.update({"min": float(s.min()), "max": float(s.max()),
                      "mean": float(s.mean()), "median": float(s.median())})
        out[c] = d
    return out


# ------------------------------------------------------------------ S1
st_frames, dy_frames = [], []
for kw in KEYWORDS:
    s = pd.read_csv(os.path.join(DATA, kw, "static_products.csv"))
    d = pd.read_csv(os.path.join(DATA, kw, "dynamic_products.csv"))
    s["folder_category"] = kw
    d["folder_category"] = kw
    st_frames.append(s); dy_frames.append(d)
st = pd.concat(st_frames, ignore_index=True)
dy = pd.concat(dy_frames, ignore_index=True)
st["id"] = st["id"].astype(np.int64); dy["id"] = dy["id"].astype(np.int64)

s1_report = {"stage": "S1", "input_files": {}}
for f in os.listdir(DATA):
    p = os.path.join(DATA, f)
    if os.path.isfile(p):
        s1_report["input_files"][f] = sha(p)
for kw in KEYWORDS:
    for kind in ("static_products.csv", "dynamic_products.csv"):
        p = os.path.join(DATA, kw, kind)
        s1_report["input_files"][f"{kw}/{kind}"] = sha(p)

st["name"] = st["name"].fillna("Sản phẩm Shopee").astype(str)
st["brand_name"] = st["brand_name"].fillna("NoBrand").astype(str)
st["seller_name"] = st["seller_name"].fillna("ShopeeMerchant").astype(str)
st["category"] = st["category"].fillna(-1).astype(int)
st["original_price"] = pd.to_numeric(st["original_price"], errors="coerce").fillna(0).astype(float)
st["orig_price_log"] = np.log1p(np.maximum(st["original_price"], 0.0))

dy["created_at_snapshot"] = pd.to_datetime(dy["created_at_snapshot"], errors="coerce")
dy = dy.dropna(subset=["created_at_snapshot"]).sort_values(["id", "created_at_snapshot"]).reset_index(drop=True)
dy["date"] = dy["created_at_snapshot"].dt.date
for c in ["price", "sold_count", "review_count", "rating_average"]:
    dy[c] = pd.to_numeric(dy[c], errors="coerce")
dy["price"] = dy["price"].fillna(0.0)
dy["price_log"] = np.log1p(np.maximum(dy["price"], 0.0))
dy["discount_rate"] = pd.to_numeric(dy["discount_rate"], errors="coerce").fillna(0.0)
dy["discount_norm"] = np.where(dy["discount_rate"] > 1.0,
                               dy["discount_rate"] / 100.0, dy["discount_rate"]).clip(0.0, 1.0)
dy["sold_count"] = dy["sold_count"].fillna(0.0)
dy["sold_log"] = np.log1p(np.maximum(dy["sold_count"], 0.0))
dy["review_count"] = dy["review_count"].fillna(0).astype(int)
dy["review_log"] = np.log1p(np.maximum(dy["review_count"], 0))
dy["has_reviews"] = (dy["review_count"] > 0).astype(float)
dy["rating_average"] = dy["rating_average"].fillna(0.0)
dy["rating_norm"] = np.where(dy["has_reviews"] > 0, dy["rating_average"] / 5.0, 0.90).clip(0.0, 1.0)

orphan = set(dy["id"]) - set(st["id"])
assert len(orphan) == 0, f"orphan ids: {len(orphan)}"
assert len(st) == 3086 and len(dy) == 10410
s1_report.update({
    "static_rows": int(len(st)), "dynamic_rows": int(len(dy)),
    "orphan_ids": 0,
    "rating_zero_review_zero": int(((dy.rating_average == 0) & (dy.review_count == 0)).sum()),
    "discount_norm_range": [float(dy.discount_norm.min()), float(dy.discount_norm.max())],
    "rating_norm_range": [float(dy.rating_norm.min()), float(dy.rating_norm.max())],
    "static_cols": col_stats(st), "dynamic_cols": col_stats(dy),
})
st.to_parquet(os.path.join(S1, "static.parquet"), index=False)
dy.to_parquet(os.path.join(S1, "dynamic.parquet"), index=False)
dump_report("s1_report.json", s1_report)
print("S1 OK", st.shape, dy.shape)

# ------------------------------------------------------------------ S2
orig_map = dict(zip(st["id"], st["original_price"]))
dates_by_cat = {kw: sorted(dy.loc[dy.folder_category == kw, "date"].unique()) for kw in KEYWORDS}
rows = []
for item_id, grp in dy.groupby("id", sort=False):
    cat = grp["folder_category"].iloc[0]
    first = grp["date"].min()
    orig = float(orig_map.get(item_id, 0.0))
    for day in dates_by_cat[cat]:
        if day < first:
            continue
        past = grp[grp["date"] < day]
        lag = None
        if past.empty:
            price, disc, sold = orig, 0.0, 0.0
            rating, reviews = 0.0, 0
            prev_price, prev_sold, min_price = orig, 0.0, orig
            max_price, mean_price, sold_first, nsnap = orig, orig, 0.0, 1
            is_listing = 1
            price_sig, vel_sig = "listing", "cold"
        else:
            curr = past.iloc[-1]
            price = float(curr["price"]); disc = float(curr["discount_rate"])
            sold = float(curr["sold_count"]); rating = float(curr["rating_average"])
            reviews = int(curr["review_count"])
            prices = past["price"].astype(float).values
            soldv = past["sold_count"].astype(float).values
            min_price, max_price, mean_price = float(prices.min()), float(prices.max()), float(prices.mean())
            sold_first = float(soldv[0])
            nsnap = int(len(past))
            lag = (pd.Timestamp(day) - pd.Timestamp(curr["date"])).days
            is_listing = 0
            if nsnap >= 2:
                prev_price = float(prices[-2])
                if price < prev_price and price <= min_price:
                    price_sig = "deep"
                elif price > prev_price:
                    price_sig = "up"
                else:
                    price_sig = "stable"
                prev_sold = float(soldv[-2])
                velocity = max(0.0, sold - prev_sold)
                vel_sig = "hot" if velocity >= 30 else ("steady" if velocity >= 5 else "cold")
            else:
                prev_price = price; prev_sold = sold; vel_sig = "cold"; price_sig = "stable"
        urgency = "flash" if disc >= 30 else "none"
        rows.append({
            "item_id": int(item_id), "category": cat, "day": str(day),
            "snapshot_date": str(day - timedelta(days=1) if is_listing else past.iloc[-1]["date"]),
            "lag_days": int(lag if lag is not None else 1),
            "is_listing": is_listing,
            "price": float(price), "discount_rate": float(disc), "sold_count": float(sold),
            "rating_average": float(rating), "review_count": int(reviews),
            "prev_price": float(prev_price), "prev_sold": float(prev_sold),
            "min_price": float(min_price), "max_price": float(max_price),
            "mean_price": float(mean_price), "sold_first": float(sold_first),
            "snapshot_count": int(nsnap), "velocity": float(max(0.0, sold - prev_sold)),
            "price_signal": price_sig, "velocity_signal": vel_sig, "urgency_signal": urgency,
        })

pit = pd.DataFrame(rows)
assert (pit["lag_days"] >= 1).all()
pit.to_parquet(os.path.join(S2, "s2_pit.parquet"), index=False)
s2_report = {
    "stage": "S2", "rows": int(len(pit)), "items": int(pit.item_id.nunique()),
    "snapshot_date_lt_day_violations": int((pd.to_datetime(pit.snapshot_date) >= pd.to_datetime(pit.day)).sum()),
    "listing_share": float(pit.is_listing.mean()),
    "price_signal_share": {k: float(v) for k, v in pit.price_signal.value_counts(normalize=True).items()},
    "velocity_signal_share": {k: float(v) for k, v in pit.velocity_signal.value_counts(normalize=True).items()},
    "urgency_share": {k: float(v) for k, v in pit.urgency_signal.value_counts(normalize=True).items()},
    "lag_mean": float(pit.lag_days.mean()), "lag_median": float(pit.lag_days.median()),
    "lag_max": int(pit.lag_days.max()), "columns": col_stats(pit),
}
dump_report("s2_report.json", s2_report)
print("S2 OK", pit.shape, "listing", round(s2_report["listing_share"], 4))

# ------------------------------------------------------------------ S3
inter = pd.read_parquet(os.path.join(DATA, "interactions_v4.parquet"))
key = ["item_id", "category", "timestamp", "snapshot_date"]
pit_key = pit.rename(columns={"day": "timestamp"})[key + [
    "price_signal", "velocity_signal", "urgency_signal", "price", "discount_rate",
    "rating_average", "review_count", "velocity", "min_price", "snapshot_count", "is_listing"]]
chk = inter.merge(pit_key, on=["item_id", "category", "timestamp", "snapshot_date"], how="left", validate="m:1")
assert chk["price_signal"].notna().all(), f"unmatched rows: {int(chk.price_signal.isna().sum())}"

price_r = chk["price"].round().astype(float)
disc_r = chk["discount_rate"].round().astype(float)
rating_r = chk["rating_average"].round(1).astype(float)
rev_r = chk["review_count"].astype(int)

def match_reason(row):
    pid = int(row["persona_id"])
    ps, vs = row["price_signal"], row["velocity_signal"]
    dr, pr, rt, rv = row["_disc"], row["_price"], row["_rating"], row["_reviews"]
    if pid == 0:
        return int((ps == "deep" and dr >= 40) or dr >= 60), "discount/deep"
    if pid == 1:
        return int(vs == "hot"), "hot_trend"
    if pid == 2:
        return int(rt >= 4.9 and rv >= 600), "rating_review"
    if pid == 3:
        return int(pr <= 45000 or (pr <= 65000 and dr >= 40)), "cheap_or_discount"
    return int(rt >= 4.9 and dr >= 45), "rating_discount"

chk["_price"], chk["_disc"] = price_r, disc_r
chk["_rating"], chk["_reviews"] = rating_r, rev_r
res = chk.apply(match_reason, axis=1)
chk["recomputed_match"] = [r[0] for r in res]
chk["match_reason"] = [r[1] for r in res]
chk.drop(columns=["_price", "_disc", "_rating", "_reviews"], inplace=True)
agree = float((chk["recomputed_match"] == chk["slm_match"]).mean())
band_ok = float((((chk.slm_match == 1) & chk.p_click.between(0.60, 0.85)) |
                 ((chk.slm_match == 0) & chk.p_click.between(0.01, 0.03))).mean())
assert agree > 0.999, f"match disagreement: {1-agree:.4%}"
assert band_ok == 1.0
chk.to_parquet(os.path.join(S3, "label_audit.parquet"), index=False)
s3_report = {
    "stage": "S3", "rows": int(len(chk)),
    "match_agreement_with_generator": agree,
    "band_constraint_pass": band_ok,
    "recomputed_match_share": float(chk.recomputed_match.mean()),
    "stored_match_share": float(chk.slm_match.mean()),
    "ctr": float(chk.y_click.mean()),
    "mean_p_click": float(chk.p_click.mean()),
    "calibration_gap": float(chk.y_click.mean() - chk.p_click.mean()),
    "match_by_persona": {str(k): float(v) for k, v in chk.groupby("persona_id").recomputed_match.mean().items()},
    "match_reason_counts": {str(k): int(v) for k, v in chk.match_reason.value_counts().items()},
}
dump_report("s3_report.json", s3_report)
print("S3 OK", "agree", agree, "band", band_ok)

state = {"stages": {
    "S0": {"input": {}, "output_hash": json.load(open(PROJECT / "manifest.json", encoding="utf-8"))["files"][0]["sha256"], "verified": True},
    "S1": {"input_hash": "|".join(sorted(s1_report["input_files"].values()))[:64],
           "output_hash": "|".join(sha(os.path.join(S1, f)) for f in sorted(os.listdir(S1)))[:64],
           "verified": True},
    "S2": {"input_hash": "|".join(sha(os.path.join(S1, f)) for f in sorted(os.listdir(S1)))[:64],
           "output_hash": sha(os.path.join(S2, "s2_pit.parquet")), "verified": True},
    "S3": {"input_hash": sha(os.path.join(S2, "s2_pit.parquet")),
           "output_hash": sha(os.path.join(S3, "label_audit.parquet")), "verified": True},
}}
with open(os.path.join(ROOT, "STATE.json"), "w", encoding="utf-8") as f:
    json.dump(state, f, ensure_ascii=False, indent=2)
print("SAVED STATE.json")
