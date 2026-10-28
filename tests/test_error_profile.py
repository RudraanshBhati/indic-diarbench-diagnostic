"""Error-profile analysis on synthetic data with known slopes. Run in `.venv-ml`."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import error_profile as ep  # noqa: E402


def planted(n: int = 600, seed: int = 0) -> pd.DataFrame:
    """ΔcpWER = 1.2·confusion − 0.4·miss + 0·false_alarm + noise.

    False alarm is built to travel with confusion, so its *raw* relationship to
    the target is strong while its cost with confusion held fixed is zero — the
    situation the joint fit exists to untangle.
    """
    rng = np.random.default_rng(seed)
    conf = rng.uniform(0, 0.4, n)
    df = pd.DataFrame({
        "recording_id": [f"rec_{i // 2:03d}" for i in range(n)],
        "confusion": conf,
        "miss": rng.uniform(0, 0.3, n),
        "false_alarm": 0.2 * conf + rng.uniform(0, 0.02, n),
        "spk_count_error": rng.integers(-2, 3, n).astype(float),
    })
    df["d_cpwer"] = 1.2 * df.confusion - 0.4 * df.miss + rng.normal(0, 0.01, n)
    df["d_wder"] = 1.0 * df.confusion + rng.normal(0, 0.01, n)
    df["d_wer"] = rng.normal(0, 0.01, n)
    return df


def test_marginal_costs_recover_the_planted_slopes():
    c = ep.marginal_costs(planted(), n_boot=200).set_index(["target", "component"])
    conf, miss, fa = (c.loc[("d_cpwer", k)] for k in ("confusion", "miss", "false_alarm"))
    assert conf.cost_per_point == pytest.approx(1.2, abs=0.05) and conf.excludes_zero
    assert miss.cost_per_point == pytest.approx(-0.4, abs=0.05) and miss.excludes_zero
    # Correlated with the target through confusion, worth nothing by itself.
    assert abs(fa.cost_per_point) < 0.15 and not fa.excludes_zero
    assert not c.loc[("d_wer", "confusion")].excludes_zero


def test_dose_response_shows_the_raw_association_the_joint_fit_removes():
    df = planted()
    fa = ep.dose_response(df, "false_alarm", n_boot=50)
    assert len(fa) == ep.N_DOSE_BINS
    assert fa.n_clips.sum() == len(df)
    assert fa.degradation.iloc[-1] > fa.degradation.iloc[0] + 10  # strong raw trend
    assert (fa.lo <= fa.degradation).all() and (fa.degradation <= fa.hi).all()
    # Reported in percentage points.
    assert fa.feature_mean.max() < 15 and fa.feature_mean.max() > 1


def test_principal_axes_partition_the_variance():
    axes = ep.principal_axes(planted())
    assert axes.variance_share.sum() == pytest.approx(1.0)
    assert axes.variance_share.is_monotonic_decreasing
    loads = axes[[c for c in axes.columns if c.startswith("load_")]].to_numpy()
    assert np.allclose(loads @ loads.T, np.eye(4), atol=1e-8)  # orthonormal
    assert (loads[np.arange(4), np.abs(loads).argmax(axis=1)] > 0).all()  # oriented


def test_confusion_cost_by_level_recovers_a_slope_that_differs_by_group():
    df = planted()
    df["group"] = np.where(np.arange(len(df)) % 2 == 0, "a", "b")
    df.loc[df.group == "b", "d_cpwer"] = (
        0.6 * df.confusion - 0.4 * df.miss)[df.group == "b"]
    out = ep.confusion_cost_by(df, "group", n_boot=50).set_index("level")
    assert out.loc["a", "confusion_cost_per_point"] == pytest.approx(1.2, abs=0.08)
    assert out.loc["b", "confusion_cost_per_point"] == pytest.approx(0.6, abs=0.08)
