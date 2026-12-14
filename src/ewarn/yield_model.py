"""How early in a batch can we tell how much penicillin it will make?

For a cut-off of N hours, each batch is summed up by what was measured until then: the average, the
latest value and the trend over the last 10 hours, for every variable. A ridge regression is then
tested with cross-validation. Doing this for different values of N shows how the prediction gets
better as the batch goes on.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import Batches


def features_until(traj: np.ndarray, hours: int) -> np.ndarray:
    w = traj[:hours]
    tail = w[-10:]
    slope = np.polyfit(np.arange(len(tail)), tail, 1)[0] if len(tail) > 1 else np.zeros(w.shape[1])
    return np.concatenate([w.mean(0), w[-1], slope])


def yield_curve(batches: Batches, y: pd.Series, ids: list[int], cutoffs, seed: int = 0) -> pd.DataFrame:
    y_ids = y.loc[ids].to_numpy(float)
    cv = KFold(5, shuffle=True, random_state=seed)
    rows = []
    for n in cutoffs:
        ok = [i for i, b in enumerate(ids) if len(batches.X[b]) >= n]
        X = np.array([features_until(batches.X[ids[i]], n) for i in ok])
        model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 25)))
        pred = cross_val_predict(model, X, y_ids[ok], cv=cv)
        err = y_ids[ok] - pred
        base = y_ids[ok] - y_ids[ok].mean()
        rows.append(
            {
                "hours_observed": n,
                "batches": len(ok),
                "r2": 1 - (err**2).sum() / (base**2).sum(),
                "mae_kg": float(np.abs(err).mean()),
                "baseline_mae_kg": float(np.abs(base).mean()),
            }
        )
    return pd.DataFrame(rows)
