"""Clip-feature tests, with answers worked out by hand before the code was run.

These features become model inputs and regime descriptors, so an error here does
not raise — it quietly becomes a "finding". The worked example below is small
enough to verify on paper.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from features import degradation_targets, timeline_features  # noqa: E402
from rttm import Segment  # noqa: E402

# --------------------------------------------------------------------------- #
# The worked example: a 120 s clip.
#
#   A  [ 0.0 - 30.0]   30.0 s
#   B  [30.0 - 30.5]    0.5 s   <- a backchannel, the only segment under 1 s
#   A  [30.5 - 60.0]   29.5 s
#   B  [50.0 - 60.0]   10.0 s   <- overlaps A for its whole length
#
# By hand:
#   speech union   = 60 s           -> speech fraction 60/120 = 0.5
#   overlap        = 10 s           -> overlap ratio 10/60
#   segments       = 4 in 1 minute  -> turn rate 4.0 / min
#   switches       = A>B, B>A, A>B  -> 3.0 / min
#   short          = 1 of 4         -> 0.25
#   durations      = 0.5, 10, 29.5, 30 -> median 19.75
#   speaking time  = A 59.5, B 10.5 -> shares 0.85 / 0.15
# --------------------------------------------------------------------------- #

CLIP = [
    Segment("A", 0.0, 30.0),
    Segment("B", 30.0, 30.5),
    Segment("A", 30.5, 60.0),
    Segment("B", 50.0, 60.0),
]


def test_timeline_features_match_the_hand_calculation():
    f = timeline_features(CLIP, 120.0, "ref")
    assert f["ref_speech_fraction"] == pytest.approx(0.5)
    assert f["ref_overlap_ratio"] == pytest.approx(10.0 / 60.0)
    assert f["ref_n_speakers"] == 2
    assert f["ref_turn_rate"] == pytest.approx(4.0)
    assert f["ref_switch_rate"] == pytest.approx(3.0)
    assert f["ref_short_frac"] == pytest.approx(0.25)
    assert f["ref_median_dur"] == pytest.approx(19.75)
    assert f["ref_min_speaker_share"] == pytest.approx(0.15)
    expected_entropy = -(0.85 * math.log(0.85) + 0.15 * math.log(0.15)) / math.log(2)
    assert f["ref_speaker_entropy"] == pytest.approx(expected_entropy)


def test_reference_and_hypothesis_sides_are_the_same_computation():
    """`ref_*` and `hyp_*` are only comparable if only the prefix differs."""
    ref = timeline_features(CLIP, 120.0, "ref")
    hyp = timeline_features(CLIP, 120.0, "hyp")
    assert {k.removeprefix("ref_"): v for k, v in ref.items()} == \
           {k.removeprefix("hyp_"): v for k, v in hyp.items()}


def test_rates_are_per_minute_of_speech_not_of_clip():
    """Padding the clip with silence must not make the conversation look slower."""
    assert timeline_features(CLIP, 120.0, "x")["x_turn_rate"] == \
           timeline_features(CLIP, 600.0, "x")["x_turn_rate"]


def test_perfectly_balanced_speakers_have_entropy_one():
    segs = [Segment("A", 0, 10), Segment("B", 10, 20), Segment("C", 20, 30)]
    f = timeline_features(segs, 30.0, "x")
    assert f["x_speaker_entropy"] == pytest.approx(1.0)
    assert f["x_min_speaker_share"] == pytest.approx(1 / 3)


def test_degenerate_timelines_do_not_divide_by_zero():
    empty = timeline_features([], 10.0, "x")
    assert all(v == 0 for v in empty.values())
    solo = timeline_features([Segment("A", 0, 5)], 10.0, "x")
    assert solo["x_speaker_entropy"] == 0.0
    assert solo["x_switch_rate"] == 0.0
    assert solo["x_min_speaker_share"] == 1.0


def test_targets_are_baseline_minus_oracle_joined_on_sample_id():
    """Row order must not matter: the join is on `sample_id`, not position."""
    baseline = pd.DataFrame({"sample_id": ["a", "b"], "cpwer": [0.50, 0.30],
                             "wder": [0.20, 0.05], "wer": [0.40, 0.25],
                             "cpwer_native": [0.44, 0.20]})
    oracle = pd.DataFrame({"sample_id": ["b", "a"], "cpwer": [0.28, 0.30],
                           "wder": [0.06, 0.05], "wer": [0.25, 0.41],
                           "cpwer_native": [0.19, 0.20]})
    t = degradation_targets(baseline, oracle).set_index("sample_id")
    assert t.loc["a", "d_cpwer"] == pytest.approx(0.20)
    assert t.loc["b", "d_cpwer"] == pytest.approx(0.02)
    # Left unclipped on purpose: a clip can score better than its own oracle.
    assert t.loc["b", "d_wder"] == pytest.approx(-0.01)
    assert t.loc["a", "d_wer"] == pytest.approx(-0.01)
    assert t.loc["a", "d_cpwer_native"] == pytest.approx(0.24)
    assert bool(t.loc["a", "severe_10"]) and not bool(t.loc["b", "severe_10"])
    assert bool(t.loc["a", "severe_20"]) and not bool(t.loc["b", "severe_05"])
