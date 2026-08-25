"""Segment-level alignment (§4.3) and the E1-E4 error-propagation taxonomy (§4.4).

This is the methodological heart of the paper. The benchmark paper has no
segment-level analysis at all; everything it publishes is a duration-weighted
corpus or language aggregate over eight systems. Aggregates can show *that*
diarization error co-occurs with speaker-attributed ASR error. Only a per-segment
alignment can show *how* one becomes the other, which is what licenses causal
language in §6.

The unit is one **reference segment** (an annotated utterance), and the output is
one row per (clip, system, reference segment).

Taxonomy, exactly as the docx defines it — speaker first, ASR second:

===== ========= ========= =============================
Class Speaker   ASR       Meaning
===== ========= ========= =============================
E1    correct   correct   successful segment
E2    correct   incorrect ASR-only error
E3    incorrect correct   speaker-attribution error
E4    incorrect incorrect compound / cascaded error
===== ========= ========= =============================

Five decisions were fixed in CLAUDE.md *before* this module was written, because
each of them could otherwise be tuned after seeing which version tells a better
story. They are implemented here and must not be quietly changed:

1. **tau = 0.30**, fixed a priori, defines ``asr_correct = seg_wer <= tau``.
   ``seg_wer`` is stored raw so §4.4's sensitivity table over
   tau in {0.1, 0.2, 0.3, 0.5} is a re-classification, not a re-run.
2. **Reference segments are utterances, not turns.** Median 1.76 s / 5 words, but
   the 11.5% longer than 10 s carry half of all speech. So a segment routinely
   spans several hypothesis turns, and every distribution here is reported **both
   by count and duration-weighted** (:func:`taxonomy_table`).
3. **``hyp_speaker`` is the hypothesis speaker holding the largest time overlap**
   with the reference segment, resolved after the single global permutation.
   "The predicted speaker" is otherwise undefined for a 29 s segment.
4. **Zero-word segments are excluded** from the taxonomy and counted
   (``excluded_zero_words``). ``seg_wer`` is undefined without reference words.
5. **Length strata are reported**, because tau is degenerate on short segments: at
   a 5-word median, tau = 0.30 permits ~1.5 errors, and *any* error on a one-word
   segment forces "ASR incorrect". The >=5-word stratum is primary.

Two further choices, made here and worth stating because they decide what the
taxonomy can express:

- **``hyp_text`` is collected speaker-agnostically** — every hypothesis word whose
  midpoint lands inside the segment, whoever the system thinks said it. This is
  what keeps E3 distinguishable from E4. Restricting to the mapped speaker would
  make a misattributed segment score seg_wer = 1.0 by construction, folding every
  E3 into E4 and defining away the effect the paper measures.
- **Speaker mapping is global per clip**, taken from ``cp_wer``'s optimal
  assignment — the same permutation cpWER and WDER use. Never per-segment.
"""

from __future__ import annotations

from dataclasses import dataclass

import jiwer

from normalize import normalize
from rttm import Segment, is_overlapping
from score import Word, cp_wer

# §4.4. Fixed before any result was seen. Changing it changes the paper.
TAU = 0.30

# Reported as a sensitivity table so the taxonomy is never an artifact of one cut.
TAU_SENSITIVITY = (0.1, 0.2, 0.3, 0.5)

# Reference-word-count strata. tau is degenerate below 5 words (see module
# docstring), so `5-9` and `10+` together form the primary stratum.
LENGTH_BINS = ((1, 1, "1"), (2, 4, "2-4"), (5, 9, "5-9"), (10, 10**9, "10+"))
PRIMARY_LENGTH_BINS = ("5-9", "10+")


def length_bin(n_words: int) -> str:
    for lo, hi, name in LENGTH_BINS:
        if lo <= n_words <= hi:
            return name
    return "0"


# --------------------------------------------------------------------------- #
# Per-segment primitives
# --------------------------------------------------------------------------- #

#: Two hypothesis speakers whose overlap with a segment differs by less than this
#: are tied. Ties are real and common: in overlapped speech one speaker's turn
#: often spans another's utterance entirely, so both cover 100% of it.
TIE_TOLERANCE_SEC = 1e-6


def dominant_hyp_speaker(
    seg: Segment, hyp: list[Segment], prefer: str | None = None
) -> tuple[str | None, float, float]:
    """Hypothesis speaker with the greatest time overlap with ``seg`` (decision 3).

    Returns ``(speaker, overlap_seconds, covered_fraction)`` where ``covered_fraction``
    is the share of the reference segment covered by *any* hypothesis speech. A
    segment with no hypothesis speech at all returns ``(None, 0.0, 0.0)`` — that is
    a missed detection, and it is the diarization miss propagating into text.

    Per-speaker intervals are unioned before measuring, so a system that emits two
    adjacent turns for one speaker is not penalized relative to one that emits a
    single turn.

    ``prefer`` breaks **exact ties** and should be passed the expected hypothesis
    speaker. Without it the tie-break is dictionary insertion order, which is
    arbitrary — and not harmlessly so. Where speech overlaps, a long turn by one
    speaker routinely spans a short utterance by another completely, so both cover
    100% of the reference segment and the winner is decided by a coin flip.

    Measured on the oracle-diarization system, whose hypothesis is bit-identical to
    the reference and must therefore score ~100% correct everywhere: arbitrary
    tie-breaking marked **25,148 of 37,500 heavily-overlapped segments wrong**,
    dragging that stratum to 32.94% correct while every other stratum sat at
    99.9%. The artifact lands entirely in the heavy-overlap stratum — exactly
    where §6.4's claims live.

    Preferring the expected speaker on a tie is the conservative reading and the
    correct one: if the system says both A and B speak throughout A's utterance, it
    *has* attributed A's speech to A. The surplus speaker is a false alarm, which
    DER already charges — it must not be charged a second time as an attribution
    error.
    """
    if seg.duration <= 0:
        return None, 0.0, 0.0

    by_spk: dict[str, list[tuple[float, float]]] = {}
    for h in hyp:
        lo, hi = max(seg.start, h.start), min(seg.end, h.end)
        if hi > lo:
            by_spk.setdefault(h.speaker, []).append((lo, hi))

    if not by_spk:
        return None, 0.0, 0.0

    def union_len(ivs: list[tuple[float, float]]) -> float:
        ivs = sorted(ivs)
        total, cur_s, cur_e = 0.0, ivs[0][0], ivs[0][1]
        for s, e in ivs[1:]:
            if s <= cur_e:
                cur_e = max(cur_e, e)
            else:
                total += cur_e - cur_s
                cur_s, cur_e = s, e
        return total + (cur_e - cur_s)

    per_spk = {k: union_len(v) for k, v in by_spk.items()}
    top = max(per_spk.values())
    if prefer is not None and per_spk.get(prefer, -1.0) >= top - TIE_TOLERANCE_SEC:
        best = prefer
    else:
        best = max(per_spk, key=per_spk.get)
    covered = union_len([iv for v in by_spk.values() for iv in v])
    return best, per_spk[best], min(1.0, covered / seg.duration)


def overlap_within(seg: Segment, ref: list[Segment]) -> tuple[float, float]:
    """How much of ``seg`` is talked over by a *different* reference speaker.

    Returns ``(seconds, fraction_of_segment)``.

    This exists because :func:`rttm.is_overlapping` is an any-touch binary: it
    fires when a segment shares a single millisecond with a neighbour, which on
    this corpus is **72.9% of segments** even though only 12.8% of speech *time*
    is overlapped. That flag cannot separate "briefly abutted at the boundary"
    from "spoken entirely over the top of", and §6.4 needs exactly that
    distinction. Keep ``is_overlap`` for continuity with the schema, but bin on
    the fraction.

    Other speakers' intervals are unioned before measuring, so three simultaneous
    interrupters count once.
    """
    if seg.duration <= 0:
        return 0.0, 0.0

    ivs = []
    for o in ref:
        if o.speaker == seg.speaker:
            continue
        lo, hi = max(seg.start, o.start), min(seg.end, o.end)
        if hi > lo:
            ivs.append((lo, hi))
    if not ivs:
        return 0.0, 0.0

    ivs.sort()
    total, cur_s, cur_e = 0.0, ivs[0][0], ivs[0][1]
    for s, e in ivs[1:]:
        if s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    total += cur_e - cur_s
    return total, min(1.0, total / seg.duration)


# Graded overlap strata for §6.4, fixed here rather than after seeing results.
# `none` and `touch` together are what the any-touch binary conflates.
OVERLAP_STRATA = ((0.0, 0.0, "none"), (0.0, 0.10, "touch"),
                  (0.10, 0.50, "partial"), (0.50, 1.01, "heavy"))


def overlap_stratum(frac: float) -> str:
    if frac <= 0.0:
        return "none"
    for lo, hi, name in OVERLAP_STRATA[1:]:
        if lo < frac <= hi:
            return name
    return "heavy"


def words_in_span(words: list[Word], start: float, end: float) -> list[Word]:
    """Hypothesis words whose timestamp midpoint falls inside ``[start, end)``.

    Midpoint rather than any-overlap so each word lands in exactly one reference
    segment even where hypothesis turns straddle a reference boundary — the words
    must partition, or a word spanning a boundary would be scored twice and inflate
    insertions on both sides.
    """
    out = []
    for w in words:
        if w.start is None or w.end is None:
            continue
        mid = 0.5 * (w.start + w.end)
        if start <= mid < end:
            out.append(w)
    return out


def segment_wer(ref_text: str, hyp_text: str) -> dict:
    """WER for one segment, tolerant of the empty hypothesis.

    An empty hypothesis against a non-empty reference is seg_wer = 1.0 (all
    deletions) rather than an error — that case is common and meaningful here: it
    is exactly what a diarization miss looks like at segment level.
    """
    ref, hyp = normalize(ref_text), normalize(hyp_text)
    ref_toks, hyp_toks = ref.split(), hyp.split()

    if not ref_toks:
        return dict(seg_wer=float("nan"), n_ref_words=0, n_hyp_words=len(hyp_toks),
                    n_sub=0, n_del=0, n_ins=len(hyp_toks))
    if not hyp_toks:
        return dict(seg_wer=1.0, n_ref_words=len(ref_toks), n_hyp_words=0,
                    n_sub=0, n_del=len(ref_toks), n_ins=0)

    out = jiwer.process_words(ref, hyp)
    return dict(
        seg_wer=float(out.wer),
        n_ref_words=len(ref_toks),
        n_hyp_words=len(hyp_toks),
        n_sub=int(out.substitutions),
        n_del=int(out.deletions),
        n_ins=int(out.insertions),
    )


def classify(speaker_correct: bool, asr_correct: bool) -> str:
    """The §4.4 taxonomy. Speaker first, ASR second — as the docx table defines it."""
    if speaker_correct:
        return "E1" if asr_correct else "E2"
    return "E3" if asr_correct else "E4"


# --------------------------------------------------------------------------- #
# Clip-level driver
# --------------------------------------------------------------------------- #

@dataclass
class ClipAlignment:
    rows: list[dict]
    n_segments: int
    n_zero_word: int
    assignment: dict[str, str]


def align_clip(
    sample_id: str,
    ref: list[Segment],
    hyp: list[Segment],
    hyp_words: list[Word],
    tau: float = TAU,
) -> ClipAlignment:
    """Align every reference segment of one clip against the hypothesis.

    ``hyp_words`` must carry real timestamps. Our baseline supplies them from the
    CTC greedy path over the model's own emissions, so no second model's errors
    enter the timings. Without timestamps this function cannot place hypothesis
    text on the reference timeline and the taxonomy is not computable.

    Zero-word reference segments are still emitted as rows — with ``error_class``
    None and ``seg_wer`` NaN — so the alignment stays a complete description of the
    reference. Filter on ``error_class.notna()`` for taxonomy work.
    """
    cp = cp_wer(ref, hyp)
    assignment = cp["assignment"]

    ordered = sorted(ref, key=lambda s: (s.start, s.end))
    words = sorted((w for w in hyp_words if w.start is not None and w.end is not None),
                   key=lambda w: (w.start, w.end))

    rows: list[dict] = []
    n_zero = 0

    for idx, seg in enumerate(ordered):
        expected = assignment.get(seg.speaker)
        spk, spk_sec, covered = dominant_hyp_speaker(seg, hyp, prefer=expected)

        # Continuous companion to the argmax decision, so the tie-break rule can
        # be sensitivity-tested instead of trusted: what share of the segment did
        # the expected speaker actually hold?
        exp_share = 0.0
        if expected is not None and seg.duration > 0:
            _, exp_sec, _ = dominant_hyp_speaker(
                seg, [h for h in hyp if h.speaker == expected])
            exp_share = min(1.0, exp_sec / seg.duration)

        # A reference speaker cpWER could not map at all (a speaker the system
        # never hypothesised) is an attribution failure, not a missing value.
        speaker_correct = expected is not None and spk is not None and spk == expected

        ov_sec, ov_frac = overlap_within(seg, ordered)

        in_span = words_in_span(words, seg.start, seg.end)
        w = segment_wer(seg.text, " ".join(x.text for x in in_span))

        zero_word = w["n_ref_words"] == 0
        n_zero += zero_word

        asr_correct = (not zero_word) and w["seg_wer"] <= tau
        error_class = None if zero_word else classify(speaker_correct, asr_correct)

        rows.append({
            "sample_id": sample_id,
            "seg_idx": idx,
            "start_time": seg.start,
            "end_time": seg.end,
            "duration": seg.duration,
            "ref_speaker": seg.speaker,
            "hyp_speaker": spk,
            "expected_hyp_speaker": expected,
            "speaker_correct": speaker_correct,
            "hyp_speaker_seconds": spk_sec,
            "hyp_covered_fraction": covered,
            "expected_speaker_share": exp_share,
            "ref_text": seg.text,
            "hyp_text": " ".join(x.text for x in in_span),
            "seg_wer": w["seg_wer"],
            "asr_correct": asr_correct,
            "error_class": error_class,
            "zero_word_ref": zero_word,
            "n_ref_words": w["n_ref_words"],
            "n_hyp_words": w["n_hyp_words"],
            "n_sub": w["n_sub"],
            "n_del": w["n_del"],
            "n_ins": w["n_ins"],
            "length_bin": length_bin(w["n_ref_words"]),
            "is_overlap": is_overlapping(seg, ordered),
            "overlap_seconds": ov_sec,
            "overlap_fraction": ov_frac,
            "overlap_stratum": overlap_stratum(ov_frac),
        })

    return ClipAlignment(rows=rows, n_segments=len(ordered),
                         n_zero_word=n_zero, assignment=assignment)


# --------------------------------------------------------------------------- #
# §4.4 reporting
# --------------------------------------------------------------------------- #

def taxonomy_table(df, tau: float = TAU, weight: str = "count"):
    """E1-E4 distribution, by segment count or duration-weighted (decision 2).

    Both are always reported. They will disagree — short segments are numerous but
    carry little speech — and choosing whichever reads better after the fact is
    precisely the failure mode the a-priori decisions exist to prevent.
    """
    import pandas as pd

    d = df[df.error_class.notna()].copy()
    if tau != TAU:
        d["error_class"] = [
            classify(sc, sw <= tau) for sc, sw in zip(d.speaker_correct, d.seg_wer)
        ]

    if weight == "duration":
        tot = d.groupby("error_class").duration.sum()
    else:
        tot = d.groupby("error_class").size()

    tot = tot.reindex(["E1", "E2", "E3", "E4"], fill_value=0)
    return pd.DataFrame({
        "n": tot,
        "pct": 100 * tot / tot.sum() if tot.sum() else 0.0,
    })


def tau_sensitivity(df, taus=TAU_SENSITIVITY, weight: str = "count"):
    """The §4.4 sensitivity table: E1-E4 shares across the four tau values."""
    import pandas as pd

    return pd.DataFrame({
        f"tau={t:g}": taxonomy_table(df, tau=t, weight=weight)["pct"] for t in taus
    })
