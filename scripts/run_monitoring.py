"""Trains both monitors on normal batches, then checks how they do on batches they haven't seen,
including the ten faulty ones. The tables and plots end up in results/.
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _common import HOURLY, RESULTS

from ewarn.data import Batches, recipe_inputs
from ewarn.evaluate import detection_table, episode_table, summarize
from ewarn.monitor import PCAMonitor, ZScoreMonitor

RESULTS.mkdir(exist_ok=True)
batches = Batches.from_hourly(pd.read_parquet(HOURLY))
inputs = recipe_inputs(batches, [b for b in batches.ids() if b <= 90])
print("left out (fixed by the recipe):", ", ".join(v.split("(")[0] for v in inputs) or "none")
batches = batches.without(inputs)

rng = np.random.default_rng(0)
train, calib, test_normal = [], [], []
for g in ("recipe", "operator", "raman_apc"):
    ids = rng.permutation(batches.ids(g)).tolist()
    n = len(ids)
    train += ids[: n // 2]
    calib += ids[n // 2 : 3 * n // 4]
    test_normal += ids[3 * n // 4 :]
test = sorted(test_normal) + batches.ids("faulty")

monitors = {"zscore": ZScoreMonitor(), "pca": PCAMonitor()}
summary = {}
for name, m in monitors.items():
    m.fit([batches.X[b] for b in train], [batches.X[b] for b in calib])
    table = detection_table(m, batches, test)
    episodes = episode_table(m, batches, test)
    table.to_csv(RESULTS / f"detection_{name}.csv", index=False)
    episodes.to_csv(RESULTS / f"episodes_{name}.csv", index=False)
    summary[name] = summarize(table, episodes)
    print(f"\n== {name}\n{episodes.to_string(index=False)}\n{summary[name]}")
(RESULTS / "summary.json").write_text(json.dumps(summary, indent=2))

b = batches.ids("faulty")[0]
onset = batches.fault_onset(b)
fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
for ax, (name, m) in zip(axes, monitors.items()):
    stat = m.stat_names[0]
    score = m.score(batches.X[b])[stat]
    alarm = m.first_alarm(batches.X[b])
    ax.semilogy(np.arange(1, len(score) + 1), score, lw=1, label=stat)
    ax.axhline(m.limits_[stat], color="k", ls="--", lw=1, label="99% limit")
    if onset:
        ax.axvline(onset, color="tab:orange", label="fault starts")
    if alarm:
        ax.axvline(alarm, color="tab:red", label="alarm")
    ax.set_ylabel(f"{name}: {stat}")
    ax.legend(loc="upper left", fontsize=8)
axes[0].set_title(f"Batch {b}: z-score baseline vs PCA reconstruction error")
axes[1].set_xlabel("Hour of batch")
fig.tight_layout()
fig.savefig(RESULTS / "control_chart.png", dpi=150)

pca = monitors["pca"]
alarm = pca.first_alarm(batches.X[b])
if alarm:
    c = pca.contributions(batches.X[b], alarm)
    order = np.argsort(c)[::-1][:8]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh([batches.variables[i] for i in order][::-1], c[order][::-1])
    ax.set_title(f"Batch {b}, hour {alarm}: contribution to reconstruction error")
    fig.tight_layout()
    fig.savefig(RESULTS / "contributions.png", dpi=150)
print(f"\nfigures and tables in {RESULTS}")
