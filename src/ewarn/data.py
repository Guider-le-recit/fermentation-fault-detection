"""Loads the IndPenSim data and turns it into one hourly trajectory per batch.

The raw CSV has a row every 0.2 hours, with all 100 batches stacked on top of each other.
The process measurements come first, then the Raman spectra (the columns from "2400" onwards).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

RAW_FILE = "100_Batches_IndPenSim_V3.csv"
STATS_FILE = "100_Batches_IndPenSim_Statistics.csv"

TIME_COL = "Time (h)"
BATCH = "batch"
FAULT_NOW = "fault_now"

GROUPS = {
    "recipe": range(1, 31),
    "operator": range(31, 61),
    "raman_apc": range(61, 91),
    "faulty": range(91, 101),
}

_META_KEYS = ("Batch reference", "Batch_ref", "Batch ID", "Fault", "Control_ref", "PAT", "Raman spec")
# Offline lab results are sparse (mostly NaN); the monitor uses online signals only
_OFFLINE_KEYS = ("offline", "Offline", "off-line")


def group_of(batch_id: int) -> str:
    for name, ids in GROUPS.items():
        if batch_id in ids:
            return name
    raise ValueError(f"unknown batch {batch_id}")


def _find_col(columns, *keys) -> str | None:
    for c in columns:
        if all(k in c for k in keys):
            return c
    return None


def _batch_id_column(df: pd.DataFrame) -> str:
    """Finds the column that actually holds the batch number.

    In the raw file, the batch column and the PAT control column have each other's names. Rather than
    trust either name, this picks the one that looks like a batch number: whole numbers that start at 1
    and only go up as you move down the file.
    """
    candidates = [c for c in df.columns if "Batch_ref" in c or "PAT_ref" in c]
    for c in candidates:
        v = df[c]
        if v.nunique() >= 10 and v.min() == 1 and v.is_monotonic_increasing:
            return c
    raise KeyError(f"no batch-id column among {candidates}")


def load_raw(data_dir: str | Path) -> pd.DataFrame:
    """Reads the raw CSV without the Raman spectra and adds a `batch` and a `fault_now` column."""
    path = Path(data_dir) / "Mendeley_data" / RAW_FILE
    header = pd.read_csv(path, nrows=0).columns
    stop = list(header).index("2400") if "2400" in header else len(header)
    df = pd.read_csv(path, usecols=list(header[:stop]))
    df[BATCH] = df[_batch_id_column(df)].astype(int)
    fault_col = _find_col(df.columns, "Fault_ref")
    df[FAULT_NOW] = (df[fault_col] > 0).astype(int) if fault_col else 0
    return df


def process_columns(df: pd.DataFrame) -> list[str]:
    """Picks the sensor readings worth monitoring.

    Labels, offline lab values and columns that never change are left out.
    """
    cols = []
    for c in df.columns:
        if c in (TIME_COL, BATCH, FAULT_NOW):
            continue
        if any(k in c for k in _META_KEYS + _OFFLINE_KEYS):
            continue
        if not pd.api.types.is_numeric_dtype(df[c]):
            continue
        if df[c].isna().mean() > 0.05 or df[c].std() == 0:
            continue
        cols.append(c)
    return cols


def to_hourly(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Averages each batch into one row per hour.

    If a fault was active at any point in an hour, the whole hour counts as faulty.
    """
    out = df[[BATCH, TIME_COL, FAULT_NOW] + cols].copy()
    out["hour"] = np.ceil(out[TIME_COL]).astype(int)
    agg = {c: "mean" for c in cols}
    agg[FAULT_NOW] = "max"
    hourly = out.groupby([BATCH, "hour"], as_index=False).agg(agg)
    return hourly


def load_stats(data_dir: str | Path) -> pd.DataFrame:
    """Reads the per-batch summary: how much penicillin each batch made and whether it had a fault."""
    s = pd.read_csv(Path(data_dir) / "Mendeley_data" / STATS_FILE)
    batch_col = _find_col(s.columns, "Batch")
    yield_col = _find_col(s.columns, "yield_total")
    fault_col = _find_col(s.columns, "Fault")
    out = pd.DataFrame(
        {
            BATCH: s[batch_col].astype(int),
            "yield_kg": s[yield_col].astype(float),
            "faulty": s[fault_col].astype(int),
        }
    ).set_index(BATCH)
    out["group"] = [group_of(b) for b in out.index]
    return out


@dataclass
class Batches:
    """The hourly data for every batch, with the variables in the same order for each one."""

    variables: list[str]
    X: dict[int, np.ndarray]
    fault_now: dict[int, np.ndarray]

    @classmethod
    def from_hourly(cls, hourly: pd.DataFrame, variables: list[str] | None = None) -> "Batches":
        if variables is None:
            variables = [c for c in hourly.columns if c not in (BATCH, "hour", FAULT_NOW)]
        X, f = {}, {}
        for b, g in hourly.sort_values([BATCH, "hour"]).groupby(BATCH):
            X[int(b)] = g[variables].to_numpy(float)
            f[int(b)] = g[FAULT_NOW].to_numpy(int)
        return cls(variables, X, f)

    def without(self, variables: list[str]) -> "Batches":
        """The same batches with some variables left out."""
        keep = [j for j, v in enumerate(self.variables) if v not in variables]
        return Batches(
            [self.variables[j] for j in keep], {b: x[:, keep] for b, x in self.X.items()}, self.fault_now
        )

    def ids(self, group: str | None = None) -> list[int]:
        ids = sorted(self.X)
        return ids if group is None else [b for b in ids if group_of(b) == group]

    def fault_onset(self, batch_id: int) -> int | None:
        """The hour (counting from 1) when the fault started, or None if the batch was normal."""
        on = np.flatnonzero(self.fault_now[batch_id])
        return int(on[0]) + 1 if on.size else None


def recipe_inputs(batches: Batches, ids: list[int], share: float = 0.5) -> list[str]:
    """Variables that are identical in all the given batches for most hours.

    These are settings the recipe fixes, like aeration rate or air pressure, not measurements of how the
    process is doing. A fault in one of them is caught by checking the input against the recipe, so the
    detectors leave them out and have to find faults through their effects.
    """
    n_hours = min(len(batches.X[b]) for b in ids)
    stacked = np.stack([batches.X[b][:n_hours] for b in ids])
    identical = (stacked.std(axis=0) < 1e-9).mean(axis=0)
    return [v for v, frac in zip(batches.variables, identical) if frac > share]
