"""Two ways of noticing that a batch is going wrong while it's still running.

Both start by learning what normal batches look like at each hour. A new batch then gets a score
every hour, and if the score stays above a limit for a few hours in a row, that's an alarm.

ZScoreMonitor is the simple baseline. It checks each sensor on its own against its normal range for
that hour, and the score is whichever sensor is furthest out. Plant alarm systems already work
roughly like this.

PCAMonitor looks at how the sensors normally move together. It compresses each hour with PCA and
then tries to rebuild it. If the rebuilt version is far off, the sensors are in a combination that
never showed up in a normal batch, even when no single reading looks odd.

Everything is compared with normal batches at the same hour, because a fermentation is supposed to
change over time and that alone shouldn't set off alarms.
"""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA


class _HourlyScaler:
    def fit(self, trajectories: list[np.ndarray], min_batches: int = 5) -> "_HourlyScaler":
        n_hours = max(len(t) for t in trajectories)
        n_vars = trajectories[0].shape[1]
        mean = np.full((n_hours, n_vars), np.nan)
        std = np.full((n_hours, n_vars), np.nan)
        for h in range(n_hours):
            rows = np.array([t[h] for t in trajectories if len(t) > h])
            if len(rows) >= min_batches:
                mean[h] = rows.mean(0)
                std[h] = rows.std(0, ddof=1)
        # Late hours with too few normal batches reuse the last hour that had enough
        last = np.flatnonzero(~np.isnan(mean[:, 0]))[-1]
        mean[last + 1 :] = mean[last]
        std[last + 1 :] = std[last]
        # A variable that barely varies at some hour would give absurd z-scores, so the spread
        # never goes below a tenth of the variable's overall spread
        overall = np.vstack(trajectories).std(0)
        floor = 0.1 * np.where(overall > 0, overall, 1.0)
        self.mean_, self.std_ = mean, np.maximum(std, floor)
        return self

    def transform(self, t: np.ndarray) -> np.ndarray:
        n = len(t)
        if n > len(self.mean_):
            pad = n - len(self.mean_)
            mean = np.vstack([self.mean_, np.repeat(self.mean_[-1:], pad, 0)])
            std = np.vstack([self.std_, np.repeat(self.std_[-1:], pad, 0)])
        else:
            mean, std = self.mean_[:n], self.std_[:n]
        return (t - mean) / std


class _BaseMonitor:
    """The parts both monitors share: fitting, setting limits, scoring and raising alarms."""

    stat_names: tuple[str, ...] = ()

    def __init__(self, quantile: float = 0.99, run_length: int = 3):
        self.quantile = quantile
        self.run_length = run_length

    def _fit_model(self, Z: np.ndarray) -> None: ...
    def _stats(self, Z: np.ndarray) -> dict[str, np.ndarray]: ...

    def fit(self, train: list[np.ndarray], calibration: list[np.ndarray]) -> "_BaseMonitor":
        """Learns what normal looks like from `train`, then sets the alarm limits using `calibration`.

        The limits come from different batches on purpose. Limits set on the training batches end up too
        tight, and then perfectly normal new batches set off alarms.
        """
        self.scaler_ = _HourlyScaler().fit(train)
        self._fit_model(np.vstack([self.scaler_.transform(t) for t in train]))
        cal = [self.score(t) for t in calibration]
        self.limits_ = {
            s: float(np.quantile(np.concatenate([c[s] for c in cal]), self.quantile))
            for s in self.stat_names
        }
        return self

    def score(self, trajectory: np.ndarray) -> dict[str, np.ndarray]:
        return self._stats(self.scaler_.transform(trajectory))

    def alarms(self, trajectory: np.ndarray) -> np.ndarray:
        """For each hour, whether the alarm is on.

        It switches on once a score has been over its limit for `run_length` hours in a row.
        """
        s = self.score(trajectory)
        over = np.zeros(len(trajectory), bool)
        for name in self.stat_names:
            over |= s[name] > self.limits_[name]
        run = np.convolve(over.astype(int), np.ones(self.run_length, int), "full")[: len(over)]
        return run >= self.run_length

    def first_alarm(self, trajectory: np.ndarray) -> int | None:
        """The hour (counting from 1) when the first alarm went off, or None if it never did."""
        a = np.flatnonzero(self.alarms(trajectory))
        return int(a[0]) + 1 if a.size else None


class ZScoreMonitor(_BaseMonitor):
    stat_names = ("max_abs_z",)

    def _fit_model(self, Z):
        pass

    def _stats(self, Z):
        return {"max_abs_z": np.abs(Z).max(axis=1)}

    def contributions(self, trajectory: np.ndarray, hour: int) -> np.ndarray:
        """How far each sensor is from normal at that hour, as an absolute z-score."""
        return np.abs(self.scaler_.transform(trajectory)[hour - 1])


class PCAMonitor(_BaseMonitor):
    stat_names = ("recon_error",)

    def __init__(self, variance: float = 0.9, **kw):
        super().__init__(**kw)
        self.variance = variance

    def _fit_model(self, Z):
        self.pca_ = PCA(n_components=self.variance, svd_solver="full").fit(Z)

    def _residuals(self, Z):
        return Z - self.pca_.inverse_transform(self.pca_.transform(Z))

    def _stats(self, Z):
        return {"recon_error": np.sum(self._residuals(Z) ** 2, axis=1)}

    def contributions(self, trajectory: np.ndarray, hour: int) -> np.ndarray:
        """How much each sensor adds to the reconstruction error at that hour.

        This shows which sensors look wrong.
        """
        Z = self.scaler_.transform(trajectory)[hour - 1 : hour]
        return self._residuals(Z)[0] ** 2
