"""Segment-alignment and taxonomy tests (§4.3, §4.4), answers derived by hand.

`align.py` decides what every propagation claim in §6 is computed over, so the
cases that matter most here are the ones where a plausible-looking implementation
would silently destroy the effect being measured:

- assigning speakers per segment instead of using the one global permutation
  (:func:`test_uses_global_permutation_not_per_segment`)
- collecting hypothesis text only from the mapped speaker, which folds every E3
  into E4 (:func:`test_hyp_text_is_speaker_agnostic_so_e3_can_exist`)

Both are named in CLAUDE.md as pitfalls. They are pinned rather than trusted.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from align import (  # noqa: E402
    TAU, align_clip, classify, dominant_hyp_speaker, length_bin,
    overlap_stratum, overlap_within, segment_wer, taxonomy_table, words_in_span,
)
from rttm import Segment  # noqa: E402
from score import Word  # noqa: E402


# --------------------------------------------------------------------------- #
# The worked example, reused from test_score.py so the two modules agree.
#
#   reference                              hypothesis
#   [0-2] Alice: we should ship on friday  [0-2] SPK1: we should ship on friday
#   [2-4] Bob:   i disagree lets wait      [2-4] SPK1: i disagree lets wait
#
# Every word is right; the system heard one speaker. cp_wer maps exactly one of
# {Alice, Bob} to SPK1, so by hand one segment is E1 and the other is E3 — a
# *pure attribution error*, the case the whole study exists to count.
# --------------------------------------------------------------------------- #

REF = [
    Segment("Alice", 0.0, 2.0, "we should ship on friday"),
    Segment("Bob", 2.0, 4.0, "i disagree lets wait"),
]
HYP_MERGED = [
    Segment("SPK1", 0.0, 2.0, "we should ship on friday"),
    Segment("SPK1", 2.0, 4.0, "i disagree lets wait"),
]


def _words(segments: list[Segment]) -> list[Word]:
    """Word list with times spread evenly inside each segment."""
    out = []
    for s in segments:
        toks = s.text.split()
        step = s.duration / len(toks)
        for i, t in enumerate(toks):
            out.append(Word(t, s.speaker, s.start + i * step, s.start + (i + 1) * step))
    return out


# --------------------------------------------------------------------------- #
# Taxonomy definition — the docx table, speaker first, ASR second
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("spk,asr,expected", [
    (True, True, "E1"),    # successful
    (True, False, "E2"),   # ASR-only error
    (False, True, "E3"),   # speaker-attribution error
    (False, False, "E4"),  # compound / cascaded
])
def test_classify_matches_docx_table(spk, asr, expected):
    assert classify(spk, asr) == expected


# --------------------------------------------------------------------------- #
# The two pitfalls
# --------------------------------------------------------------------------- #

def test_hyp_text_is_speaker_agnostic_so_e3_can_exist():
    """A misattributed but perfectly-transcribed segment must be E3, never E4.

    If hypothesis text were gathered only from the mapped speaker, the segment
    whose speaker was mapped away would see an empty hypothesis, score
    seg_wer = 1.0, and be classified E4. Pure attribution error would then be
    unobservable by construction — the effect defined away rather than measured.
    """
    a = align_clip("clip", REF, HYP_MERGED, _words(HYP_MERGED))
    classes = [r["error_class"] for r in a.rows]

    assert sorted(classes) == ["E1", "E3"]
    for r in a.rows:
        assert r["seg_wer"] == 0.0, "text is perfect on both segments"
        assert r["asr_correct"] is True

    e3 = next(r for r in a.rows if r["error_class"] == "E3")
    assert e3["speaker_correct"] is False


def test_uses_global_permutation_not_per_segment():
    """Speakers map once per clip. Per-segment mapping would make everything E1.

    Here the system swapped the two speakers wholesale. The global permutation
    absorbs a *consistent* swap, so both segments are correct — that is right, and
    it is why the metric is permutation-invariant.
    """
    hyp = [
        Segment("SPK2", 0.0, 2.0, "we should ship on friday"),
        Segment("SPK1", 2.0, 4.0, "i disagree lets wait"),
    ]
    a = align_clip("clip", REF, hyp, _words(hyp))
    assert [r["error_class"] for r in a.rows] == ["E1", "E1"]
    assert a.assignment == {"Alice": "SPK2", "Bob": "SPK1"}


def test_text_swapped_in_time_is_compound_not_attribution():
    """Both utterances transcribed, but at each other's timestamps -> E4, not E3.

    This pins the boundary between the two classes, which is easy to get wrong.
    E3 means *the right words, at the right time, on the wrong speaker*. Here the
    words are also in the wrong place on the timeline, so the text found inside
    each reference span genuinely does not match it. cpWER is 0 for this clip —
    concatenating per speaker hides the swap entirely — which is precisely the
    kind of failure only a segment-level alignment can see.
    """
    hyp = [
        Segment("SPK1", 0.0, 2.0, "i disagree lets wait"),
        Segment("SPK2", 2.0, 4.0, "we should ship on friday"),
    ]
    a = align_clip("clip", REF, hyp, _words(hyp))
    # cp_wer maps by concatenated text: Alice->SPK2, Bob->SPK1.
    assert a.assignment == {"Alice": "SPK2", "Bob": "SPK1"}
    assert all(r["speaker_correct"] is False for r in a.rows)
    # >= 1.0, not == 1.0: the shorter reference also collects an insertion, so
    # WER exceeds 1 there. seg_wer is unbounded above, as WER always is.
    assert all(r["seg_wer"] >= 1.0 for r in a.rows)
    assert [r["error_class"] for r in a.rows] == ["E4", "E4"]


# --------------------------------------------------------------------------- #
# dominant_hyp_speaker (decision 3)
# --------------------------------------------------------------------------- #

def test_dominant_speaker_is_argmax_time_not_first_or_longest_turn():
    seg = Segment("Alice", 0.0, 10.0, "x")
    hyp = [
        Segment("SPK1", 0.0, 3.0, ""),    # earlier, but only 3s inside
        Segment("SPK2", 3.0, 9.5, ""),    # 6.5s inside -> wins
        Segment("SPK3", 9.5, 40.0, ""),   # longest turn, but 0.5s inside
    ]
    spk, sec, covered = dominant_hyp_speaker(seg, hyp)
    assert spk == "SPK2"
    assert sec == pytest.approx(6.5)
    assert covered == pytest.approx(1.0)


def test_dominant_speaker_unions_repeated_turns_of_one_speaker():
    """Two adjacent turns from one speaker must not be scored as two candidates."""
    seg = Segment("Alice", 0.0, 10.0, "x")
    hyp = [
        Segment("SPK1", 0.0, 3.0, ""),
        Segment("SPK1", 2.5, 6.0, ""),  # overlapping duplicate -> union is 6.0s
        Segment("SPK2", 6.0, 10.0, ""),  # 4.0s
    ]
    spk, sec, _ = dominant_hyp_speaker(seg, hyp)
    assert spk == "SPK1"
    assert sec == pytest.approx(6.0), "overlap counted once, not 3.0+3.5"


def test_tie_goes_to_the_expected_speaker_not_dict_order():
    """A long turn spanning a short utterance ties on time — the tie must not decide.

    Regression test for a real bug. Both speakers cover 100% of Alice's 1 s
    utterance, so `max()` picked by dictionary insertion order. On the oracle
    system — whose hypothesis is bit-identical to the reference and must therefore
    be ~100% correct — that marked 25,148 of 37,500 heavily-overlapped segments
    wrong, pulling the stratum to 32.94% while every other stratum sat at 99.9%.

    The bug landed entirely in the heavy-overlap stratum, which is where §6.4's
    conclusions live, so it would have corrupted the headline rather than adding
    noise.
    """
    seg = Segment("Alice", 5.0, 6.0, "x")
    hyp = [
        Segment("SPK_B", 0.0, 20.0, ""),  # spans everything, inserted first
        Segment("SPK_A", 5.0, 6.0, ""),   # exactly Alice's turn
    ]
    assert dominant_hyp_speaker(seg, hyp)[0] == "SPK_B", "unprefered: dict order wins"
    assert dominant_hyp_speaker(seg, hyp, prefer="SPK_A")[0] == "SPK_A"
    # A genuine loser is still not rescued by `prefer`.
    seg2 = Segment("Alice", 0.0, 10.0, "x")
    hyp2 = [Segment("SPK_A", 0.0, 2.0, ""), Segment("SPK_B", 2.0, 10.0, "")]
    assert dominant_hyp_speaker(seg2, hyp2, prefer="SPK_A")[0] == "SPK_B"


def test_oracle_diarization_scores_perfectly_everywhere():
    """The property that caught the tie bug: a reference-identical hypothesis.

    If the hypothesis *is* the reference, every segment must be E1 or E2 — never
    E3 or E4 — including heavily overlapped ones. There is no attribution error to
    find. Any stratum scoring below 100% speaker-correct here is a bug in the
    alignment code, not a finding about diarization.
    """
    ref = [
        Segment("Alice", 0.0, 10.0, "a b c d e"),
        Segment("Bob", 2.0, 3.0, "yes"),          # fully inside Alice's turn
        Segment("Carol", 4.0, 4.5, "mm"),         # also fully inside
    ]
    a = align_clip("clip", ref, list(ref), _words(ref))
    assert all(r["speaker_correct"] for r in a.rows), \
        "reference-identical hypothesis must be 100% speaker-correct"
    assert all(r["error_class"] in ("E1", "E2") for r in a.rows)


def test_no_hypothesis_speech_is_a_miss():
    seg = Segment("Alice", 0.0, 2.0, "hello there")
    spk, sec, covered = dominant_hyp_speaker(seg, [])
    assert (spk, sec, covered) == (None, 0.0, 0.0)


def test_unmapped_reference_speaker_is_incorrect_not_missing():
    """A reference speaker the system never hypothesised is an attribution failure."""
    ref = [
        Segment("Alice", 0.0, 2.0, "we should ship on friday"),
        Segment("Bob", 2.0, 4.0, "i disagree lets wait"),
        Segment("Carol", 4.0, 6.0, "totally different words here"),
    ]
    hyp = [Segment("SPK1", 0.0, 4.0, "we should ship on friday i disagree lets wait")]
    a = align_clip("clip", ref, hyp, _words(hyp))
    carol = a.rows[2]
    assert carol["hyp_speaker"] is None
    assert carol["speaker_correct"] is False
    assert carol["error_class"] == "E4"  # nothing transcribed there either


# --------------------------------------------------------------------------- #
# words_in_span — words must partition across segments
# --------------------------------------------------------------------------- #

def test_words_are_assigned_by_midpoint_so_they_partition():
    """A word straddling a boundary belongs to exactly one segment, not both.

    Any-overlap assignment would score it twice and inflate insertions on both
    sides of every boundary.
    """
    words = [Word("straddler", "SPK1", 1.8, 2.4)]  # midpoint 2.1 -> second span
    assert words_in_span(words, 0.0, 2.0) == []
    assert [w.text for w in words_in_span(words, 2.0, 4.0)] == ["straddler"]


def test_words_without_timestamps_are_skipped():
    words = [Word("timed", "SPK1", 0.5, 1.0), Word("untimed", "SPK1", None, None)]
    assert [w.text for w in words_in_span(words, 0.0, 2.0)] == ["timed"]


# --------------------------------------------------------------------------- #
# segment_wer
# --------------------------------------------------------------------------- #

def test_empty_hypothesis_is_total_deletion_not_an_error():
    """The diarization-miss case, and it is common — it must not raise."""
    out = segment_wer("we should ship on friday", "")
    assert out["seg_wer"] == 1.0
    assert out["n_del"] == 5 and out["n_sub"] == 0 and out["n_ins"] == 0


def test_zero_word_reference_is_nan_and_excluded():
    """Tag-only segments (7.7% of the corpus) have no defined seg_wer."""
    out = segment_wer("<noise>", "anything at all")
    assert out["n_ref_words"] == 0
    assert out["seg_wer"] != out["seg_wer"]  # NaN

    ref = [Segment("Alice", 0.0, 2.0, "<laughter>")]
    hyp = [Segment("SPK1", 0.0, 2.0, "")]
    a = align_clip("clip", ref, hyp, [])
    assert a.n_zero_word == 1
    assert a.rows[0]["error_class"] is None
    assert a.rows[0]["zero_word_ref"] is True


def test_segment_wer_normalizes_both_sides():
    """Asymmetric normalization is the documented way to inflate WER silently."""
    assert segment_wer("Hello, World!", "hello world")["seg_wer"] == 0.0


# --------------------------------------------------------------------------- #
# tau (decision 1) and length strata (decision 5)
# --------------------------------------------------------------------------- #

def test_tau_boundary_is_inclusive():
    """seg_wer exactly at tau counts as correct — the comparison is <=."""
    # 10 reference words, 3 substitutions -> seg_wer = 0.30 == TAU
    ref = [Segment("Alice", 0.0, 10.0, "a b c d e f g h i j")]
    hyp = [Segment("SPK1", 0.0, 10.0, "a b c d e f g X Y Z")]
    a = align_clip("clip", ref, hyp, _words(hyp))
    assert a.rows[0]["seg_wer"] == pytest.approx(TAU)
    assert a.rows[0]["asr_correct"] is True
    assert a.rows[0]["error_class"] == "E1"


def test_single_word_segment_cannot_be_partially_correct():
    """Decision 5's motivation, pinned: any error on a 1-word segment forces E2/E4."""
    ref = [Segment("Alice", 0.0, 1.0, "haan")]
    hyp = [Segment("SPK1", 0.0, 1.0, "han")]
    a = align_clip("clip", ref, hyp, _words(hyp))
    assert a.rows[0]["seg_wer"] == 1.0
    assert a.rows[0]["length_bin"] == "1"
    assert a.rows[0]["asr_correct"] is False


@pytest.mark.parametrize("n,expected", [
    (1, "1"), (2, "2-4"), (4, "2-4"), (5, "5-9"), (9, "5-9"), (10, "10+"), (500, "10+"),
])
def test_length_bins(n, expected):
    assert length_bin(n) == expected


# --------------------------------------------------------------------------- #
# Graded overlap — the any-touch flag is not usable as a stratifier
# --------------------------------------------------------------------------- #

def test_overlap_fraction_separates_a_boundary_touch_from_being_talked_over():
    """`is_overlap` cannot tell these apart; it fires on 72.9% of real segments."""
    seg = Segment("Alice", 0.0, 10.0, "x")

    touch = [seg, Segment("Bob", 9.9, 12.0, "")]
    sec, frac = overlap_within(seg, touch)
    assert sec == pytest.approx(0.1) and frac == pytest.approx(0.01)
    assert overlap_stratum(frac) == "touch"

    heavy = [seg, Segment("Bob", 1.0, 9.0, "")]
    sec, frac = overlap_within(seg, heavy)
    assert sec == pytest.approx(8.0) and frac == pytest.approx(0.8)
    assert overlap_stratum(frac) == "heavy"


def test_overlap_ignores_the_segments_own_speaker():
    seg = Segment("Alice", 0.0, 10.0, "x")
    ref = [seg, Segment("Alice", 5.0, 15.0, "")]  # same speaker, not overlap
    assert overlap_within(seg, ref) == (0.0, 0.0)


def test_overlap_unions_multiple_interrupters():
    """Three simultaneous interrupters are one overlapped region, not three."""
    seg = Segment("Alice", 0.0, 10.0, "x")
    ref = [seg,
           Segment("Bob", 2.0, 6.0, ""),
           Segment("Carol", 3.0, 7.0, ""),
           Segment("Dave", 5.0, 8.0, "")]
    sec, frac = overlap_within(seg, ref)
    assert sec == pytest.approx(6.0), "union of [2,8), not 4+4+3"
    assert frac == pytest.approx(0.6)


@pytest.mark.parametrize("frac,expected", [
    (0.0, "none"), (0.001, "touch"), (0.10, "touch"),
    (0.1001, "partial"), (0.50, "partial"), (0.51, "heavy"), (1.0, "heavy"),
])
def test_overlap_strata(frac, expected):
    assert overlap_stratum(frac) == expected


# --------------------------------------------------------------------------- #
# Reporting (decision 2): both weightings, always
# --------------------------------------------------------------------------- #

def test_count_and_duration_weighting_disagree_and_both_are_available():
    """A long E1 and three short E4s: 25% vs 77% E1 depending on the weighting.

    They are *meant* to disagree — that is why CLAUDE.md requires both to be
    reported. This pins that the two paths actually compute different things.
    """
    import pandas as pd

    df = pd.DataFrame([
        dict(error_class="E1", duration=100.0, speaker_correct=True, seg_wer=0.0),
        dict(error_class="E4", duration=10.0, speaker_correct=False, seg_wer=1.0),
        dict(error_class="E4", duration=10.0, speaker_correct=False, seg_wer=1.0),
        dict(error_class="E4", duration=10.0, speaker_correct=False, seg_wer=1.0),
    ])
    by_count = taxonomy_table(df, weight="count")
    by_dur = taxonomy_table(df, weight="duration")

    assert by_count.loc["E1", "pct"] == pytest.approx(25.0)
    assert by_dur.loc["E1", "pct"] == pytest.approx(100 * 100 / 130)


def test_taxonomy_table_reclassifies_at_a_different_tau():
    """The sensitivity table must be a re-classification, not a re-run."""
    import pandas as pd

    df = pd.DataFrame([
        dict(error_class="E2", duration=1.0, speaker_correct=True, seg_wer=0.4),
    ])
    assert taxonomy_table(df, tau=0.3).loc["E2", "n"] == 1
    assert taxonomy_table(df, tau=0.5).loc["E1", "n"] == 1
