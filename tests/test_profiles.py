"""Tests for the rule-defined failure profiles. Run in `.venv-ml`:

    .venv-ml/Scripts/python.exe -m pytest tests/test_profiles.py -q

Skipped in `.venv`, which deliberately has no xgboost.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("xgboost")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import profiles  # noqa: E402


def _clips(rows):
    return pd.DataFrame(rows, columns=["miss", "false_alarm", "confusion"])


def test_below_the_floor_is_low_confusion_whatever_else_is_wrong():
    df = _clips([[0.30, 0.10, 0.039], [0.00, 0.00, 0.00]])
    assert list(profiles.assign(df)) == [profiles.LOW, profiles.LOW]


def test_above_the_floor_a_clip_is_named_after_its_largest_component():
    df = _clips([[0.10, 0.02, 0.20], [0.20, 0.02, 0.05], [0.03, 0.12, 0.05], [0.01, 0.01, 0.04]])
    assert list(profiles.assign(df)) == ["confusion_led", "miss_led", "false_alarm_led",
                                         "confusion_led"]


def test_a_tiny_profile_is_folded_into_its_next_largest_component():
    rng = np.random.default_rng(0)
    df = _clips(np.column_stack([rng.uniform(0.05, 0.2, 200), np.full(200, 0.01),
                                 rng.uniform(0.05, 0.2, 200)]))
    df.loc[0, ["miss", "false_alarm", "confusion"]] = [0.05, 0.30, 0.08]  # the only FA-led clip
    labels = profiles.modelling_labels(df)
    assert profiles.assign(df)[0] == "false_alarm_led"
    assert labels[0] == "confusion_led"
    assert "false_alarm_led" not in set(labels)


def test_hinge_knot_recovers_a_planted_threshold():
    rng = np.random.default_rng(1)
    confusion = rng.uniform(0, 0.3, 600)
    df = pd.DataFrame({
        "recording_id": [f"r{i // 2}" for i in range(600)],
        "confusion": confusion,
        "d_cpwer": 1.2 * np.maximum(confusion - 0.06, 0) + rng.normal(0, 0.01, 600)})
    knot, lo, hi = profiles.hinge_knot(df, n_boot=100)
    assert knot == pytest.approx(0.06, abs=0.005)
    assert lo <= 0.06 <= hi
