"""Runs everything on the fake data and checks that the injected faults get caught."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ewarn import data, synthetic  # noqa: E402
from ewarn.evaluate import detection_table, summarize  # noqa: E402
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
