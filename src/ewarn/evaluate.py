"""Measures the monitors the way a plant would: how quickly they catch faults and how often
they raise false alarms.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import Batches, group_of


def detection_table(monitor, batches: Batches, ids: list[int]) -> pd.DataFrame:
    """One row per batch: when the fault started, when the monitor first raised an alarm,
    and how long that took.
    """
    rows = []
    for b in ids:
        onset = batches.fault_onset(b)
        alarm = monitor.first_alarm(batches.X[b])
        alarms = monitor.alarms(batches.X[b])
        before = alarms[: (onset - 1) if onset else len(alarms)]
        rows.append(
            {
                "batch": b,
                "group": group_of(b),
                "fault_onset_h": onset,
                "first_alarm_h": alarm,
                "false_alarm_hours": int(before.sum()),
                "detected": bool(onset and alarms[onset - 1 :].any()),
                "delay_h": (
                    int(np.flatnonzero(alarms[onset - 1 :])[0]) if onset and alarms[onset - 1 :].any() else None
                ),
            }
        )
    return pd.DataFrame(rows)


def summarize(table: pd.DataFrame) -> dict:
    faulty = table[table.fault_onset_h.notna()]
    normal = table[table.fault_onset_h.isna()]
    return {
        "faulty_batches": len(faulty),
        "faults_detected": int(faulty.detected.sum()),
        "median_delay_h": float(faulty.delay_h.dropna().median()) if faulty.detected.any() else None,
        "normal_batches": len(normal),
        "normal_batches_with_false_alarm": int((normal.false_alarm_hours > 0).sum()),
    }
