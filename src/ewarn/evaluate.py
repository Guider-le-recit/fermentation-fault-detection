"""Measures the monitors the way a plant would: how quickly they catch faults and how often
they raise false alarms.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import Batches, group_of


def detection_table(monitor, batches: Batches, ids: list[int]) -> pd.DataFrame:
    """One row per batch: when the fault started, how long it lasted, and when the monitor caught it.

    A fault only counts as caught if the alarm goes off while the fault is still active. An alarm that
    only comes after the fault is over reacted to the after-effects, so it's counted as late instead.
    """
    rows = []
    for b in ids:
        onset = batches.fault_onset(b)
        alarms = monitor.alarms(batches.X[b])
        active = batches.fault_now[b].astype(bool)
        during = alarms & active
        before = alarms[: (onset - 1) if onset else len(alarms)]
        after = alarms[(onset - 1) :] if onset else alarms[:0]
        rows.append(
            {
                "batch": b,
                "group": group_of(b),
                "fault_onset_h": onset,
                "fault_hours": int(active.sum()) if onset else None,
                "first_alarm_h": monitor.first_alarm(batches.X[b]),
                "false_alarm_hours": int(before.sum()),
                "detected": bool(during.any()),
                "delay_h": int(np.flatnonzero(during)[0]) + 1 - onset if during.any() else None,
                "late": bool(onset and not during.any() and after.any()),
            }
        )
    return pd.DataFrame(rows)


def summarize(table: pd.DataFrame) -> dict:
    faulty = table[table.fault_onset_h.notna()]
    normal = table[table.fault_onset_h.isna()]
    return {
        "faulty_batches": len(faulty),
        "faults_detected": int(faulty.detected.sum()),
        "caught_too_late": int(faulty.late.sum()),
        "median_delay_h": float(faulty.delay_h.dropna().median()) if faulty.detected.any() else None,
        "normal_batches": len(normal),
        "normal_batches_with_false_alarm": int((normal.false_alarm_hours > 0).sum()),
    }
