"""Verify an externally supplied PORT-Inter dataset."""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("interactions", type=Path)
args = parser.parse_args()
df = pd.read_parquet(args.interactions)
print(f"Shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")
ctr = df["y_click"].mean() * 100
oracle_auc = roc_auc_score(df["y_click"], df["p_click"])
print(f"CTR: {ctr:.2f}%")
print(f"Oracle AUC: {oracle_auc:.4f}")
print("Persona Stats:")
print(df.groupby("persona_id")[["y_click", "p_click"]].agg(["count", "mean"]))
print("Category Stats:")
print(df.groupby("category")[["y_click", "p_click"]].agg(["count", "mean"]))

assert len(df) == 116400, f"Expected 116400 rows, got {len(df)}"
assert 4.0 <= ctr <= 9.0, f"CTR {ctr:.2f}% out of range"
assert oracle_auc >= 0.80, f"Oracle AUC {oracle_auc:.4f} < 0.80"
assert (df["signal_cutoff"] == "date_lt_t_crawl_2359").all(), "Unexpected signal_cutoff"
assert (df["snapshot_date"] < df["timestamp"]).all(), "snapshot_date must be before timestamp"
print("ALL VERIFICATION CHECKS PASSED PERFECTLY!")
