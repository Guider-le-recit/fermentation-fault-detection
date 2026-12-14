"""Makes a small fake dataset in the same format as IndPenSim, so the code can be tested
without the real data.

It isn't a model of fermentation at all, just smooth curves with some noise. In batches 91 to 100 one
sensor starts drifting partway through. Don't read anything into results on this data.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

VARS = [
    "Aeration rate(Fg:L/h)",
    "Sugar feed rate(Fs:L/h)",
    "Substrate concentration(S:g/L)",
    "Dissolved oxygen concentration(DO2:mg/L)",
    "Penicillin concentration(P:g/L)",
    "pH(pH:pH)",
    "Temperature(T:K)",
    "carbon dioxide percent in off-gas(CO2outgas:%)",
    "Oxygen Uptake Rate(OUR:(g min^{-1}))",
]


def make(out_dir: str | Path, n_batches: int = 100, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    d = Path(out_dir) / "Mendeley_data"
    d.mkdir(parents=True, exist_ok=True)
    frames, stats = [], []
    for b in range(1, n_batches + 1):
        hours = rng.uniform(200, 230)
        t = np.round(np.arange(0.2, hours, 0.2), 1)
        s = t / 230
        latent = np.c_[np.sin(3 * s), s**2, np.exp(-4 * s)] * rng.normal(1, 0.05, 3)
        load = np.random.default_rng(1).normal(size=(3, len(VARS)))
        X = 10 + latent @ load + rng.normal(0, 0.05, (len(t), len(VARS)))
        fault = np.zeros(len(t), int)
        if b > 90:
            start = rng.uniform(60, 150)
            fault[t >= start] = 1
            k = rng.integers(len(VARS))
            X[:, k] += fault * (t - start).clip(0) * 0.02
        df = pd.DataFrame(X, columns=VARS)
        df.insert(0, "Time (h)", t)
        df["Fault reference(Fault_ref:Fault ref)"] = fault
        # The real file has these two labels swapped; reproduce that here
        df["2-PAT control(PAT_ref:PAT ref)"] = b
        df["Batch reference(Batch_ref:Batch ref)"] = 1 if 60 < b <= 90 else 0
        for w in ("2400", "2399", "2398"):
            df[w] = rng.normal(size=len(t))
        frames.append(df)
        y = 3e6 * (1 + 0.1 * latent[-1].sum()) - (5e5 if b > 90 else 0) + rng.normal(0, 5e4)
        stats.append([b, y * 0.4, y * 0.6, y, int(b > 90)])
    pd.concat(frames).to_csv(d / "100_Batches_IndPenSim_V3.csv", index=False)
    pd.DataFrame(
        stats,
        columns=[
            "Batch ref",
            "Penicllin_harvested_during_batch(kg)",
            "Penicllin_harvested_end_of_batch (kg)",
            "Penicllin_yield_total (kg)",
            "Fault ref(0-NoFault 1-Fault)",
        ],
    ).to_csv(d / "100_Batches_IndPenSim_Statistics.csv", index=False)
    return d
