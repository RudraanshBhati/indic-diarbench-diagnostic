"""Tests for the prediction and regime code. Run in `.venv-ml`:

    .venv-ml/Scripts/python.exe -m pytest tests/test_degradation.py -q

Skipped in `.venv`, which deliberately has no xgboost or shap.

The data here is synthetic with a known answer, so each test checks that the
machinery finds what was planted — and, as importantly, finds nothing where
nothing was planted.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("xgboost")
pytest.importorskip("shap")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import regimes  # noqa: E402
from degradation import (  # noqa: E402
    N_FOLDS, compare_r2, design_matrix, evaluate, group_onehot, grouped_folds,
    out_of_fold, make_regressor, shap_out_of_fold, shap_ranking,
)


def synthetic(n_rec: int = 120, seed: int = 0) -> pd.DataFrame:
    """Clips nested in recordings; `d_cpwer` depends on `confusion` only.

    `rec_noise` is a recording-level effect shared by all its clips, and
    `rec_key` is a feature that identifies the recording — together they are the
    leak that grouped CV exists to block.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(n_rec):
        rec_noise = rng.normal(0, 0.05)
        for _ in range(int(rng.integers(1, 5))):
            conf = rng.uniform(0, 0.4)
            rows.append({
                "recording_id": f"rec_{r:03d}", "confusion": conf,
                "miss": rng.uniform(0, 0.3), "false_alarm": rng.uniform(0, 0.1),
                "rec_key": float(r),
                "dataset_type": ["Near field", "Far field", "In the wild"][r % 3],
                "language_family": "Indo-Aryan",
                "d_cpwer": 0.8 * conf + rec_noise + rng.normal(0, 0.01),
                "noise_target": rec_noise + rng.normal(0, 0.01),
            })
    df = pd.DataFrame(rows)
    df["der"] = df.miss + df.false_alarm + df.confusion
    df["sample_id"] = [f"clip_{i:04d}" for i in range(len(df))]
    return df


def test_no_recording_is_ever_on_both_sides_of_a_split():
    df = synthetic()
    groups = df.recording_id.to_numpy()
    for repeat in range(3):
        folds = grouped_folds(groups, repeat)
        assert len(folds) == N_FOLDS
        tested = np.concatenate([test for _, test in folds])
        assert sorted(tested) == list(range(len(df)))  # each clip tested once
        for train, test in folds:
            assert not set(groups[train]) & set(groups[test])


def test_grouped_cv_blocks_the_recording_leak():
    """A feature that only identifies the recording must predict nothing.

    `noise_target` is pure recording-level noise. Under random K-fold a tree
    would learn rec_key -> noise from sibling clips and score well; grouped, the
    test recordings are unseen and R² must be about zero or below.
    """
    df = synthetic()
    preds = out_of_fold(df[["rec_key"]], df.noise_target.to_numpy(),
                        df.recording_id.to_numpy(), lambda: make_regressor("gbm"), 1)
    ss_res = ((df.noise_target - preds[0]) ** 2).sum()
    ss_tot = ((df.noise_target - df.noise_target.mean()) ** 2).sum()
    assert 1 - ss_res / ss_tot < 0.05


def test_evaluate_recovers_the_planted_signal_and_ranks_feature_sets():
    df = synthetic()
    sets = {"der_only": ["der"], "components": ["miss", "false_alarm", "confusion"]}
    table, oof = evaluate(df, "d_cpwer", feature_sets=sets, n_boot=50)
    r2 = table.set_index(["feature_set", "model"]).r2
    assert r2[("none", "mean")] < 0.01
    assert r2[("components", "linear")] > 0.6
    # DER mixes the one informative component with two that are pure noise here.
    assert r2[("components", "linear")] > r2[("der_only", "linear")] + 0.1

    delta, lo, hi = compare_r2(df, df.d_cpwer.to_numpy(),
                               oof[("components", "linear")], oof[("der_only", "linear")], 200)
    assert lo > 0 and lo < delta < hi


def test_design_matrix_has_fixed_columns_whatever_levels_are_present():
    df = synthetic()
    cols = ["confusion", "dataset_type", "language_family"]
    full = design_matrix(df, cols)
    part = design_matrix(df[df.dataset_type == "Near field"], cols)
    assert list(full.columns) == list(part.columns)
    assert "language_family=Dravidian" in full.columns  # absent level still encoded
    with pytest.raises(ValueError):
        design_matrix(df.assign(dataset_type="Underwater"), cols)


def test_group_onehot_sums_levels_back_into_one_feature():
    v = pd.DataFrame({"confusion": [1.0], "dataset_type=Near field": [0.2],
                      "dataset_type=Far field": [0.3]})
    g = group_onehot(v)
    assert list(g.columns) == ["confusion", "dataset_type"]
    assert g.dataset_type.iloc[0] == pytest.approx(0.5)


def test_shap_is_additive_out_of_fold_and_finds_the_planted_feature():
    df = synthetic()
    cols = ["miss", "false_alarm", "confusion", "dataset_type"]
    sv = shap_out_of_fold(df, "d_cpwer", cols)
    assert list(sv.sample_id) == list(df.sample_id)

    # base + attributions must reproduce the prediction of the same fold's model.
    X, y = design_matrix(df, cols), df.d_cpwer.to_numpy()
    pred = np.zeros(len(df))
    for train, test in grouped_folds(df.recording_id.to_numpy(), 0):
        pred[test] = make_regressor("gbm").fit(X.iloc[train], y[train]).predict(X.iloc[test])
    total = sv.base + sv.drop(columns=["sample_id", "base"]).sum(axis=1)
    assert np.allclose(total, pred, atol=1e-4)

    rank = shap_ranking(sv, df)
    assert rank.feature.iloc[0] == "confusion"
    assert rank.share.iloc[0] > 0.7
    assert rank.direction.iloc[0] > 0.9
    assert np.isnan(rank.set_index("feature").direction["dataset_type"])


# --------------------------------------------------------------------------- #
# Regimes
# --------------------------------------------------------------------------- #

def regime_data(separated: bool, seed: int = 0) -> pd.DataFrame:
    """Three planted error profiles, or one shapeless blob."""
    rng = np.random.default_rng(seed)
    centres = [(0.05, 0.01, 0.02, 0), (0.25, 0.01, 0.03, 0), (0.06, 0.02, 0.30, -3)]
    rows = []
    for i in range(300):
        m, f, c, s = centres[i % 3] if separated else (0.12, 0.02, 0.10, 0)
        spread = 0.01 if separated else 0.05
        rows.append({
            "recording_id": f"rec_{i // 2:03d}",
            "miss": abs(rng.normal(m, spread)), "false_alarm": abs(rng.normal(f, spread / 2)),
            "confusion": abs(rng.normal(c, spread)),
            "spk_count_error": s + int(rng.integers(-1, 2)),
            "d_cpwer": (0.6 * c if separated else 0.05) + rng.normal(0, 0.01),
        })
    return pd.DataFrame(rows)


def test_planted_regimes_are_found_stable_and_ordered_by_cost():
    df = regime_data(separated=True)
    table = regimes.selection_table(df, n_draws=15)
    at3 = table.set_index("k").loc[3]
    assert at3.stability_ari > 0.95 and at3.silhouette > 0.5

    regime = regimes.assign(df, 3)
    assert (regime.to_numpy() == regimes.assign(df, 3).to_numpy()).all()  # deterministic
    cost = df.groupby(regime.to_numpy()).d_cpwer.mean()
    assert list(cost.index) == [0, 1, 2] and cost.is_monotonic_increasing
    # The costliest regime is the planted high-confusion one.
    assert df[regime.to_numpy() == 2].confusion.mean() > 0.25


def test_a_shapeless_blob_is_not_reported_as_regimes():
    """K-means returns clusters for anything; the checks must say they are not real."""
    df = regime_data(separated=False)
    table = regimes.selection_table(df, n_draws=15)
    assert table.silhouette.max() < 0.35
    k = regimes.choose_k(table)
    assert k is None or float(table.set_index("k").silhouette[k]) < 0.35
