"""Turns the raw IndPenSim CSV into a small hourly file. You only need to run it once.

    python scripts/prepare_data.py               uses the real data in data/Mendeley_data/
    python scripts/prepare_data.py --synthetic   makes fake data first, so you can try it without the download
"""
import argparse

from _common import DATA, HOURLY

from ewarn import data, synthetic

p = argparse.ArgumentParser()
p.add_argument("--synthetic", action="store_true")
args = p.parse_args()

if args.synthetic:
    synthetic.make(DATA)
    print("wrote synthetic data (for testing only)")

raw = data.load_raw(DATA)
cols = data.process_columns(raw)
print(f"{raw[data.BATCH].nunique()} batches, {len(raw):,} rows, {len(cols)} process variables:")
for c in cols:
    print("  -", c)
hourly = data.to_hourly(raw, cols)
hourly.to_parquet(HOURLY)
data.load_stats(DATA).to_csv(DATA / "batch_stats.csv")
print(f"wrote {HOURLY} ({len(hourly):,} rows)")
