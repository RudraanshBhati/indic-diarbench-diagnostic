"""Triage, regime robustness and segment-level uncertainty. Run in `.venv-ml`.

Small hand-checkable cases: each of these functions turns a model output into a
headline number ("reviewing 10% catches 40% of the damage"), and an off-by-one in
a cumulative sum would change the headline without failing anything else.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("xgboost")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import regimes  # noqa: E402
import segment_uncertainty as su  # noqa: E402
from degradation import triage  # noqa: E402
from test_degradation import regime_data  # noqa: E402
from uncertainty import span_mean  # noqa: E402


# --------------------------------------------------------------------------- #
# Triage. Ten clips of 100 words each; clip 0 holds 60 damaged words, clip 1
# holds 30, clip 2 holds 10, the rest none. Total damage 100 words.
#   budget 10% = one clip, 20% = two, 30% = three.
# --------------------------------------------------------------------------- #

def triage_frame() -> pd.DataFrame:
    rate = np.array([0.6, 0.3, 0.1] + [0.0] * 7)
    return pd.DataFrame({"cp_length": 100.0, "d_cpwer": rate})


def test_triage_with_a_perfect_ranking_equals_the_oracle():
    df = triage_frame()
    t = triage(df, df.d_cpwer.to_numpy())
    assert t.damage_caught.tolist() == pytest.approx([0.6, 0.9, 1.0])
    assert t.oracle.tolist() == pytest.approx([0.6, 0.9, 1.0])
    assert t.share_of_possible_gain.tolist() == pytest.approx([1.0, 1.0, 1.0])


def test_triage_with_a_reversed_ranking_finds_nothing_first():
    df = triage_frame()
    t = triage(df, -df.d_cpwer.to_numpy() + np.arange(10) * 1e-6)
    assert t.damage_caught.tolist() == pytest.approx([0.0, 0.0, 0.0])
    assert (t.share_of_possible_gain < 0).all()  # worse than random


def test_triage_budget_is_in_words_and_negative_degradation_is_not_damage():
    # One long clean clip ranked first eats the whole 30% budget.
    df = pd.DataFrame({"cp_length": [300.0, 100.0, 600.0],
                       "d_cpwer": [0.0, 0.5, -0.2]})
    t = triage(df, np.array([3.0, 2.0, 1.0]))
    assert t.damage_caught.tolist() == pytest.approx([0.0, 0.0, 0.0])
    # Negative degradation (a clip that beat its own oracle) adds no damage,
    # so the single damaged clip is all of it.
    assert triage(df, np.array([1.0, 3.0, 2.0])).damage_caught.iloc[0] == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# Regime robustness
# --------------------------------------------------------------------------- #

def test_planted_regimes_survive_every_perturbation():
    df = regime_data(separated=True)
    r = regimes.robustness(df, 3).set_index("perturbation").ari_vs_reported
    # The fixture plants regimes per *clip*: the two clips of a recording belong
    # to different ones. So recording-level clustering must fail here, and that
    # row is read as "is the regime a property of the session", not as validity.
    session = r.pop("recording-level clustering")
    assert (r > 0.9).all(), r.to_dict()
    assert session < 0.5


def test_robustness_exposes_a_partition_of_shapeless_data():
    """A blob can be bootstrap-stable-ish and still not survive a second algorithm."""
    df = regime_data(separated=False)
    r = regimes.robustness(df, 3)
    assert r.ari_vs_reported.min() < 0.8


# --------------------------------------------------------------------------- #
# Segment-level uncertainty
# --------------------------------------------------------------------------- #

def test_vectorised_span_means_agree_with_the_scalar_definition():
    rng = np.random.default_rng(0)
    series = rng.random(500)
    starts = rng.uniform(-1, 9, 200)
    ends = starts + rng.uniform(0, 3, 200)
    fast = su._span_means(series, 0.01, 0.02, starts, ends)
    slow = np.array([span_mean(series, 0.01, 0.02, s, e) for s, e in zip(starts, ends)])
    assert np.array_equal(np.isnan(fast), np.isnan(slow))
    assert np.allclose(fast[~np.isnan(fast)], slow[~np.isnan(slow)])


def segments() -> pd.DataFrame:
    # Two clips. Clip b is uniformly more uncertain AND uniformly worse, so a
    # pooled score separates clips; only within-clip tests localisation.
    return pd.DataFrame({
        "sample_id": ["a"] * 4 + ["b"] * 4,
        "recording_id": ["ra"] * 4 + ["rb"] * 4,
        "score": [0.1, 0.2, 0.3, 0.4, 1.1, 1.2, 1.3, 1.4],
        "wrong": [0, 0, 0, 1, 1, 1, 1, 0],
        "weight": [10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0],
    })


def test_within_clip_removes_the_clip_level_shift():
    df = segments()
    w = su.within_clip(df, "score")
    assert w.groupby(df.sample_id).mean().abs().max() < 1e-12
    assert w.tolist()[:4] == pytest.approx([-0.15, -0.05, 0.05, 0.15])


def test_coverage_by_word_budget_by_hand():
    # 4 segments: the most uncertain has 1 wrong word, the next has 9 wrong
    # words of 9, then two clean 45-word segments. 100 words, 10 wrong.
    df = pd.DataFrame({"score": [0.9, 0.8, 0.2, 0.1], "wrong": [1, 1, 0, 0],
                       "weight": [1.0, 9.0, 45.0, 45.0]})
    c = su.coverage(df, "score").set_index("budget_words")
    # 10% of words = the first two segments exactly = all 10 wrong words.
    assert c.loc[0.10, "misattributed_words_found"] == pytest.approx(1.0)
    assert c.loc[0.10, "oracle"] == pytest.approx(1.0)
    # Ranked the other way, the first 30% of words are all clean.
    c = su.coverage(df, "score", ascending=True).set_index("budget_words")
    assert c.loc[0.30, "misattributed_words_found"] == pytest.approx(0.0)
