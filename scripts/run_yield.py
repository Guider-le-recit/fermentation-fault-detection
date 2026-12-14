"""Checks how early in a batch we can predict its final yield. The table and plot go to results/."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from _common import DATA, HOURLY, RESULTS

from ewarn.data import Batches
from ewarn.yield_model import yield_curve

RESULTS.mkdir(exist_ok=True)
batches = Batches.from_hourly(pd.read_parquet(HOURLY))
stats = pd.read_csv(DATA / "batch_stats.csv", index_col=0)
ids = [b for b in batches.ids() if b in stats.index]
curve = yield_curve(batches, stats["yield_kg"], ids, cutoffs=range(10, 201, 10))
curve.to_csv(RESULTS / "yield_curve.csv", index=False)
print(curve.to_string(index=False))

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(curve.hours_observed, curve.r2, marker="o")
ax.set_xlabel("Hours of the batch observed")
ax.set_ylabel("Cross-validated R² for final yield")
ax.set_ylim(min(0, curve.r2.min()), 1)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(RESULTS / "yield_curve.png", dpi=150)
