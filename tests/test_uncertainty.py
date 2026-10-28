"""Uncertainty summaries, checked against values worked out by hand.

The GPU script only stores arrays; everything that turns them into a number a
model sees is here, and is pure numpy so it can be pinned without a GPU.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from uncertainty import (  # noqa: E402
    NO_RIVAL, assignment_margins, centroid_min_distance, clip_features,
    posterior_entropy, span_mean,
)


def test_entropy_of_certain_and_uniform_posteriors():
    certain = np.log(np.array([[1.0 - 3e-12, 1e-12, 1e-12, 1e-12]]))
    uniform = np.log(np.full((1, 4), 0.25))
    h_c, lc_c = posterior_entropy(certain)
    h_u, lc_u = posterior_entropy(uniform)
    assert h_c[0] == pytest.approx(0.0, abs=1e-9)
    assert lc_c[0] == pytest.approx(0.0, abs=1e-9)
    assert h_u[0] == pytest.approx(math.log(4))
    assert lc_u[0] == pytest.approx(0.75)


# Two orthogonal speakers. Chunk 0 holds one clean embedding of each; chunk 1
# holds one exactly between them (a coin flip) and one that failed to embed.
CENTROIDS = np.array([[1.0, 0.0], [0.0, 1.0]])
EMBEDDINGS = np.array([
    [[1.0, 0.0], [0.0, 2.0]],
    [[1.0, 1.0], [np.nan, np.nan]],
])


def test_margins_by_hand():
    active = np.ones((2, 2), dtype=bool)
    d1, d2, unembeddable = assignment_margins(EMBEDDINGS, CENTROIDS, active)
    # clean ones: distance 0 to their own centroid, 1 to the other (scale ignored)
    # the tie:    cos = 1/sqrt(2) to both -> distance 1 - 0.7071 each, margin 0
    tie = 1 - 1 / math.sqrt(2)
    assert d1 == pytest.approx([0.0, 0.0, tie])
    assert d2 == pytest.approx([1.0, 1.0, tie])
    assert unembeddable == pytest.approx(0.25)  # 1 of 4 active chunk-speakers


def test_inactive_chunk_speakers_are_ignored():
    active = np.array([[True, False], [False, True]])
    d1, d2, unembeddable = assignment_margins(EMBEDDINGS, CENTROIDS, active)
    assert len(d1) == 1 and d1[0] == pytest.approx(0.0)
    assert unembeddable == pytest.approx(0.5)  # the NaN one is active, the tie is not


def test_single_centroid_has_no_margin():
    d1, d2, _ = assignment_margins(EMBEDDINGS[:1], CENTROIDS[:1], np.ones((1, 2), bool))
    assert np.isnan(d2).all()
    f = clip_features(np.zeros(4), np.zeros(4), np.zeros(4), d1, d2, 0.0, float("nan"))
    assert f["unc_margin_mean"] == NO_RIVAL and f["unc_centroid_dist_min"] == NO_RIVAL
    assert f["unc_low_margin_frac"] == 0.0


def test_centroid_min_distance_ignores_zero_padding():
    c = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 3.0], [0.0, 0.0]])
    # closest pair is 45 degrees apart; the zero row is pyannote padding
    assert centroid_min_distance(c) == pytest.approx(1 - 1 / math.sqrt(2))
    assert np.isnan(centroid_min_distance(c[:1]))


def test_clip_features_by_hand():
    entropy = np.array([0.0, 0.2, 0.4, 1.4])
    low_conf = np.array([0.0, 0.1, 0.5, 0.6])      # 2 of 4 above 0.40
    count_var = np.array([0.0, 0.0, 0.25, 0.25])   # 2 of 4 disagree
    d1 = np.array([0.1, 0.2, 0.3, 0.3])
    d2 = np.array([0.6, 0.25, 0.9, 0.35])          # margins 0.5, 0.05, 0.6, 0.05
    f = clip_features(entropy, low_conf, count_var, d1, d2, 0.1, 0.4)
    assert f["unc_entropy_mean"] == pytest.approx(0.5)
    assert f["unc_low_conf_frac"] == pytest.approx(0.5)
    assert f["unc_count_var_mean"] == pytest.approx(0.125)
    assert f["unc_count_disagree_frac"] == pytest.approx(0.5)
    assert f["unc_margin_mean"] == pytest.approx(0.3)
    assert f["unc_low_margin_frac"] == pytest.approx(0.5)
    assert f["unc_centroid_dist_min"] == pytest.approx(0.4)
    assert f["unc_unembeddable_frac"] == pytest.approx(0.1)


def test_empty_clip_yields_finite_features():
    f = clip_features(np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0),
                      0.0, float("nan"))
    assert all(np.isfinite(v) for v in f.values())


def test_span_mean_selects_the_frames_inside_the_turn():
    values = np.arange(10, dtype=float)  # frame i centred at 0.05 + 0.1 * i
    assert span_mean(values, 0.05, 0.1, 0.2, 0.5) == pytest.approx(3.0)  # frames 2,3,4
    assert span_mean(values, 0.05, 0.1, 0.0, 1.0) == pytest.approx(4.5)  # all
    assert np.isnan(span_mean(values, 0.05, 0.1, 0.26, 0.29))            # between centres
    assert np.isnan(span_mean(values, 0.05, 0.1, 5.0, 6.0))              # past the end
