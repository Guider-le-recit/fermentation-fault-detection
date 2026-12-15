"""Runs everything on the fake data and checks that the injected faults get caught."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ewarn import data, synthetic  # noqa: E402
from ewarn.evaluate import detection_table, episode_table, fault_episodes, summarize  # noqa: E402
from ewarn.data import Batches  # noqa: E402
from ewarn.monitor import PCAMonitor, ZScoreMonitor  # noqa: E402
from ewarn.yield_model import yield_curve  # noqa: E402


def _batches(tmp_path):
    synthetic.make(tmp_path, seed=1)
    raw = data.load_raw(tmp_path)
    return data.Batches.from_hourly(data.to_hourly(raw, data.process_columns(raw))), raw


def test_loading_fixes_swapped_batch_column(tmp_path):
    b, raw = _batches(tmp_path)
    assert sorted(b.X) == list(range(1, 101))
    assert not any("2400" == c for c in raw.columns)
    assert b.fault_onset(5) is None and b.fault_onset(95) is not None


def test_monitors_detect_faults(tmp_path):
    b, _ = _batches(tmp_path)
    for monitor in (ZScoreMonitor(), PCAMonitor()):
        monitor.fit([b.X[i] for i in range(1, 91, 2)], [b.X[i] for i in range(2, 61, 2)])
        s = summarize(detection_table(monitor, b, list(range(62, 101, 2)) + [91, 93, 95, 97, 99]))
        assert s["faults_detected"] >= 8, s
        assert s["normal_batches_with_false_alarm"] <= 3, s


def test_yield_curve_runs(tmp_path):
    b, _ = _batches(tmp_path)
    stats = data.load_stats(tmp_path)
    curve = yield_curve(b, stats["yield_kg"], b.ids(), cutoffs=[20, 100])
    assert len(curve) == 2 and np.isfinite(curve.r2).all()


def test_recipe_inputs_are_found(tmp_path):
    b, _ = _batches(tmp_path)
    for i in b.X:
        b.X[i][:, 0] = 42.0
    inputs = data.recipe_inputs(b, list(range(1, 91)))
    assert inputs == [b.variables[0]]
    assert b.variables[0] not in b.without(inputs).variables


class _FixedAlarms:
    def __init__(self, alarms):
        self.a = np.array(alarms, bool)

    def alarms(self, _):
        return self.a

    def first_alarm(self, _):
        hits = np.flatnonzero(self.a)
        return int(hits[0]) + 1 if hits.size else None


def test_only_alarms_during_the_fault_count():
    fault = np.array([0, 0, 1, 1, 1, 0, 0, 0])
    b = Batches(["x"], {95: np.zeros((8, 1))}, {95: fault})
    in_time = detection_table(_FixedAlarms([0, 0, 0, 1, 1, 1, 0, 0]), b, [95]).iloc[0]
    assert in_time.detected and in_time.delay_h == 1 and not in_time.late
    too_late = detection_table(_FixedAlarms([0, 0, 0, 0, 0, 0, 1, 1]), b, [95]).iloc[0]
    assert not too_late.detected and too_late.late and pd.isna(too_late.delay_h)


def test_each_fault_episode_is_scored_on_its_own():
    fault = np.array([0, 1, 1, 0, 0, 1, 1, 1, 0])
    assert fault_episodes(fault) == [(2, 3), (6, 8)]
    b = Batches(["x"], {95: np.zeros((9, 1))}, {95: fault})
    ep = episode_table(_FixedAlarms([0, 0, 0, 0, 0, 0, 1, 1, 0]), b, [95])
    assert ep.caught.tolist() == [False, True]
    assert ep.delay_h.tolist()[1] == 1
    s = summarize(detection_table(_FixedAlarms([0] * 9), b, [95]), ep)
    assert s["fault_episodes"] == 2 and s["episodes_caught"] == 1
