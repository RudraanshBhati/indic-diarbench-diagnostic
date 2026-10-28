"""Metric computation (§5). Per-clip, never only aggregate.

All four metrics use reference implementations where one exists:

- DER + components : ``pyannote.metrics``
- WER              : ``jiwer``
- cpWER            : ``meeteval``
- WDER             : implemented here — no library provides it. Follows
  El Shafey, Soltau & Shafran (Interspeech 2019), the definition the benchmark
  paper cites as [18].

DER is configured to match the benchmark paper's §4 exactly: **no forgiveness
collar, overlapping speech included**. These are set explicitly rather than left
to library defaults.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import jiwer

from normalize import normalize, strip_gloss
from rttm import Segment, to_pyannote

# Benchmark paper §4: "DER computed without a forgiveness collar and including
# overlapping speech." Do not change without changing the paper.
DER_COLLAR = 0.0
DER_SKIP_OVERLAP = False


@dataclass
class Word:
    """A word with its speaker label, and optionally its time."""
    text: str
    speaker: str
    start: float | None = None
    end: float | None = None


# --------------------------------------------------------------------------- #
# §5.1 Diarization Error Rate
# --------------------------------------------------------------------------- #

def diarization_error_rate(
    ref: list[Segment],
    hyp: list[Segment],
    duration: float | None = None,
) -> dict[str, float]:
    """DER with its Miss / False Alarm / Speaker Confusion decomposition (§4.2).

    Rates are normalized by total reference speech time, so
    ``miss + false_alarm + confusion == der`` up to floating point. Callers
    should assert that invariant — the benchmark paper's Table 3 satisfies it.

    ``duration`` sets the scored region (UEM) to the whole clip, ``[0, duration]``.
    Pass it whenever the clip length is known. Without it pyannote approximates
    the scored region as the union of reference and hypothesis extents, which
    lets a system escape false-alarm penalties for speech it invents outside the
    reference's span, and makes the denominator depend on the hypothesis.
    """
    from pyannote.core import Segment as PSegment, Timeline
    from pyannote.metrics.diarization import DiarizationErrorRate

    metric = DiarizationErrorRate(collar=DER_COLLAR, skip_overlap=DER_SKIP_OVERLAP)
    uem = Timeline([PSegment(0.0, duration)]) if duration and duration > 0 else None
    components = metric(to_pyannote(ref), to_pyannote(hyp), uem=uem, detailed=True)

    total = float(components["total"])
    miss_s = float(components["missed detection"])
    fa_s = float(components["false alarm"])
    conf_s = float(components["confusion"])

    if total <= 0:
        return dict(der=0.0, miss=0.0, false_alarm=0.0, confusion=0.0,
                    miss_sec=miss_s, false_alarm_sec=fa_s, confusion_sec=conf_s,
                    total_ref_sec=0.0)

    return dict(
        der=(miss_s + fa_s + conf_s) / total,
        miss=miss_s / total,
        false_alarm=fa_s / total,
        confusion=conf_s / total,
        miss_sec=miss_s,
        false_alarm_sec=fa_s,
        confusion_sec=conf_s,
        total_ref_sec=total,
    )


# --------------------------------------------------------------------------- #
# §5.2 Word Error Rate
# --------------------------------------------------------------------------- #

def word_error_rate(ref_text: str, hyp_text: str) -> dict[str, float]:
    """Speaker-agnostic WER and CER over the whole clip, with S/D/I counts.

    Both sides pass through the same normalization — asymmetric normalization is
    the documented way to silently inflate WER.

    CER is reported alongside because **WER is not comparable across these 22
    languages**. Its denominator is the orthographic word count, and Dravidian
    words run 36% longer in characters than Indo-Aryan ones (5.76 vs 4.22,
    measured over the whole corpus), so the same acoustic difficulty yields a
    different WER purely from tokenization. That is enough to account for roughly
    half of the benchmark paper's "Dravidian cpWER ~5pp above Indo-Aryan" gap.
    CER is near-immune to this, so any cross-language claim must hold in both.
    """
    ref, hyp = normalize(ref_text), normalize(hyp_text)
    if not ref:
        return dict(wer=0.0, n_sub=0, n_del=0, n_ins=0, n_ref_words=0,
                    n_hyp_words=len(hyp.split()), cer=0.0, n_char_err=0, n_ref_chars=0)

    out = jiwer.process_words(ref, hyp)
    chars = jiwer.process_characters(ref, hyp)
    return dict(
        wer=float(out.wer),
        n_sub=int(out.substitutions),
        n_del=int(out.deletions),
        n_ins=int(out.insertions),
        n_ref_words=len(ref.split()),
        n_hyp_words=len(hyp.split()),
        cer=float(chars.cer),
        n_char_err=int(chars.substitutions + chars.deletions + chars.insertions),
        n_ref_chars=len(ref.replace(" ", "")),
    )


# --------------------------------------------------------------------------- #
# §5.3 Concatenated minimum-permutation WER
# --------------------------------------------------------------------------- #

def _by_speaker(segments: list[Segment]) -> dict[str, str]:
    """Concatenate each speaker's normalized text, in time order."""
    out: dict[str, list[str]] = {}
    for s in sorted(segments, key=lambda x: x.start):
        text = normalize(s.text)
        if text:
            out.setdefault(s.speaker, []).append(text)
    return {k: " ".join(v) for k, v in out.items()}


def cp_wer(ref: list[Segment], hyp: list[Segment]) -> dict:
    """cpWER plus the optimal reference→hypothesis speaker assignment.

    The assignment is reused for WDER and for §4.3 segment alignment, so speaker
    mapping is decided **once per clip**, globally — never per segment.
    """
    from meeteval.wer import cp_word_error_rate

    ref_by, hyp_by = _by_speaker(ref), _by_speaker(hyp)
    if not ref_by:
        return dict(cpwer=0.0, assignment={}, n_ref_speakers=0, n_hyp_speakers=len(hyp_by))
    if not hyp_by:
        hyp_by = {"__empty__": ""}

    res = cp_word_error_rate(ref_by, hyp_by)
    mapping = {r: h for r, h in res.assignment if r is not None and h is not None}

    # DI-cpWER assigns hypothesis words to reference speakers optimally, so it
    # *ignores* diarization errors. The difference is therefore the part of cpWER
    # caused by diarization rather than by transcription:
    #
    #     cpWER − DI-cpWER  =  cost of getting the speakers wrong
    #
    # That is a decomposition, not a correlation, and it is a second opinion on
    # WDER from a maintained library rather than from our own implementation.
    di = _di_cp_wer(ref, hyp)

    return dict(
        cpwer=float(res.error_rate),
        assignment=mapping,
        n_ref_speakers=len(ref_by),
        n_hyp_speakers=len(hyp_by),
        cp_substitutions=int(res.substitutions),
        cp_deletions=int(res.deletions),
        cp_insertions=int(res.insertions),
        # `errors` and `length` are what a *pooled* corpus cpWER needs. Averaging
        # per-clip rates instead would over-weight short clips, and the published
        # figures are duration-weighted.
        cp_errors=int(res.errors),
        cp_length=int(res.length),
        missed_speaker=int(res.missed_speaker),
        falarm_speaker=int(res.falarm_speaker),
        di_cpwer=di["di_cpwer"],
        di_cp_errors=di["di_cp_errors"],
        di_cp_length=di["di_cp_length"],
        # Non-negative by construction: DI-cpWER optimises the assignment cpWER
        # is held to, so it can only be lower.
        diar_cost=float(res.error_rate) - di["di_cpwer"],
    )


def _di_cp_wer(ref: list[Segment], hyp: list[Segment]) -> dict:
    """Diarization-invariant cpWER (§4.5). NaN if the library cannot supply it.

    **Must be given one SegLST entry per utterance, not per speaker.** DI-cpWER
    is "diarization-invariant" because it may assign each *utterance* to whichever
    speaker minimises the error, independent of the label the system gave it. Feed
    it one segment per speaker — each speaker's whole concatenated stream — and
    the only freedom left is permuting entire streams, which is exactly what
    cpWER already does optimally. DI-cpWER then equals cpWER by construction and
    `diar_cost` collapses to ~0.

    That is not hypothetical: an earlier version wrapped the per-speaker streams
    and produced a corpus `cpWER - DI-cpWER` of 0.41 pp, which reads as
    "diarization costs almost nothing" and is arithmetic, not measurement. The
    oracle-diarization contrast puts the real figure near 5.9 pp.
    """
    try:
        from meeteval.io.seglst import SegLST
        from meeteval.wer import greedy_di_cp_word_error_rate
    except ImportError:  # older meeteval without DI-cpWER
        return dict(di_cpwer=float("nan"), di_cp_errors=0, di_cp_length=0)

    def to_seglst(segments: list[Segment]) -> "SegLST":
        entries = []
        for i, s in enumerate(sorted(segments, key=lambda x: x.start)):
            text = normalize(s.text)
            if text:
                entries.append({"segment_index": i, "speaker": s.speaker,
                                "words": text})
        return SegLST(entries)

    ref_lst, hyp_lst = to_seglst(ref), to_seglst(hyp)
    if not len(ref_lst):
        return dict(di_cpwer=float("nan"), di_cp_errors=0, di_cp_length=0)
    if not len(hyp_lst):
        hyp_lst = SegLST([{"segment_index": 0, "speaker": "__empty__", "words": ""}])

    try:
        res = greedy_di_cp_word_error_rate(ref_lst, hyp_lst)
    except Exception:
        return dict(di_cpwer=float("nan"), di_cp_errors=0, di_cp_length=0)

    return dict(
        di_cpwer=float(res.error_rate),
        di_cp_errors=int(res.errors),
        di_cp_length=int(res.length),
    )


# --------------------------------------------------------------------------- #
# §5.4 Word Diarization Error Rate
# --------------------------------------------------------------------------- #

def words_from_segments(segments: list[Segment]) -> list[Word]:
    """Flatten segments into a time-ordered word sequence carrying speaker labels."""
    words: list[Word] = []
    for s in sorted(segments, key=lambda x: x.start):
        toks = normalize(s.text).split()
        if not toks:
            continue
        # Distribute time uniformly across the segment's words. Only used when
        # true word-level timestamps are unavailable.
        step = s.duration / len(toks) if s.duration > 0 else 0.0
        for i, tok in enumerate(toks):
            words.append(Word(tok, s.speaker, s.start + i * step, s.start + (i + 1) * step))
    return words


def word_diarization_error_rate(
    ref_words: list[Word],
    hyp_words: list[Word],
    assignment: dict[str, str],
) -> dict[str, float]:
    """WDER — of the words the ASR got right, how many carry the wrong speaker?

    Following El Shafey et al. (2019)::

        WDER = (S_IS + C_IS) / (S + C)

    where ``C`` is correctly-recognized words and ``S`` substitutions; the ``_IS``
    variants are those same words whose speaker attribution is wrong. Deletions
    and insertions are excluded — a word that was never recognized cannot be
    misattributed.

    ``assignment`` maps reference speaker → hypothesis speaker and must be the
    single global permutation from :func:`cp_wer`.
    """
    ref_tokens = [w.text for w in ref_words]
    hyp_tokens = [w.text for w in hyp_words]

    if not ref_tokens:
        return dict(wder=0.0, n_correct=0, n_sub=0, n_correct_wrong_spk=0,
                    n_sub_wrong_spk=0, n_scored=0)

    out = jiwer.process_words(" ".join(ref_tokens), " ".join(hyp_tokens))

    n_c = n_s = n_c_is = n_s_is = 0
    for chunk in out.alignments[0]:
        if chunk.type not in ("equal", "substitute"):
            continue  # deletions/insertions are outside WDER's scope
        span = chunk.ref_end_idx - chunk.ref_start_idx
        for k in range(span):
            ri = chunk.ref_start_idx + k
            hi = chunk.hyp_start_idx + k
            if ri >= len(ref_words) or hi >= len(hyp_words):
                continue
            expected = assignment.get(ref_words[ri].speaker)
            wrong = expected is None or hyp_words[hi].speaker != expected
            if chunk.type == "equal":
                n_c += 1
                n_c_is += wrong
            else:
                n_s += 1
                n_s_is += wrong

    scored = n_c + n_s
    return dict(
        wder=(n_c_is + n_s_is) / scored if scored else 0.0,
        n_correct=n_c,
        n_sub=n_s,
        n_correct_wrong_spk=n_c_is,
        n_sub_wrong_spk=n_s_is,
        n_scored=scored,
        n_ref_words_wder=len(ref_tokens),
    )


def wder_benchmark_variant(wder: dict, wer: dict) -> float:
    """The WDER the benchmark paper actually reports — NOT El Shafey's.

    Measured, not guessed. Scoring Sarvam's own API output for Hindi with our
    pipeline gave cpWER 30.31 against their published 31 — so the reference,
    normalization and permutation are right — while El Shafey's WDER gave 4.26
    against their published 39. The variant

        WER + (C_IS + S_IS) / N_ref

    gave 31.78, and the residual is explained by our sample being easier than
    full Hindi (3.07% speaker confusion vs their published 5.9%).

    Their own figures rule out El Shafey arithmetically: a system with 5.9%
    speaker confusion cannot have 39% of its correctly-recognised words on the
    wrong speaker.

    Reported only for comparability with their table. It is a poor metric for
    this study — it is dominated by WER (here 28.27 of 31.78), so regressing it
    on DER components would largely re-measure recognition error, when the whole
    question is whether *attribution* failure propagates separately.
    """
    n_ref = wder.get("n_ref_words_wder") or wer.get("n_ref_words") or 0
    if not n_ref:
        return float(wer.get("wer", 0.0))
    wrong = (wder.get("n_correct_wrong_spk") or 0) + (wder.get("n_sub_wrong_spk") or 0)
    return float(wer.get("wer", 0.0)) + wrong / n_ref


# --------------------------------------------------------------------------- #
# Clip-level driver
# --------------------------------------------------------------------------- #

@dataclass
class ClipScores:
    der: dict = field(default_factory=dict)
    wer: dict = field(default_factory=dict)
    cpwer: dict = field(default_factory=dict)
    wder: dict = field(default_factory=dict)
    #: Same metrics against a gloss-stripped reference (§6.8). Secondary by
    #: decision: the raw field is what the benchmark scored, so the raw numbers
    #: remain primary and comparable. See `normalize.strip_gloss`.
    wer_native: dict = field(default_factory=dict)
    cpwer_native: dict = field(default_factory=dict)
    wder_native: dict = field(default_factory=dict)

    def flat(self) -> dict:
        """One flat row per clip.

        Carries the raw numerators and denominators alongside the rates, not just
        the rates: every corpus aggregate in this study is pooled (sum of errors
        over sum of reference units), never a mean of per-clip rates.
        """
        out = {}
        out.update({k: v for k, v in self.der.items()})
        out.update({k: v for k, v in self.wer.items()})
        for key in ("cpwer", "n_ref_speakers", "n_hyp_speakers",
                    "cp_errors", "cp_length", "missed_speaker", "falarm_speaker",
                    "di_cpwer", "di_cp_errors", "di_cp_length", "diar_cost"):
            out[key] = self.cpwer.get(key)
        out["wder"] = self.wder.get("wder")
        # The benchmark's own variant, for comparing against their table only.
        out["wder_benchmark"] = wder_benchmark_variant(self.wder, self.wer)
        out["n_scored_words"] = self.wder.get("n_scored")
        out["n_wrong_spk_words"] = (
            (self.wder.get("n_correct_wrong_spk") or 0)
            + (self.wder.get("n_sub_wrong_spk") or 0)
        )

        # Gloss-stripped reference (§9). Suffixed rather than replacing anything,
        # so no existing column changes meaning and pooled aggregates can be
        # recomputed either way from the same parquet.
        for src, keys in (
            (self.wer_native, ("wer", "n_sub", "n_del", "n_ins", "n_ref_words",
                               "cer", "n_char_err", "n_ref_chars")),
            (self.cpwer_native, ("cpwer", "cp_errors", "cp_length")),
            (self.wder_native, ("wder", "n_scored")),
        ):
            for key in keys:
                out[f"{key}_native"] = src.get(key)
        out["n_wrong_spk_words_native"] = (
            (self.wder_native.get("n_correct_wrong_spk") or 0)
            + (self.wder_native.get("n_sub_wrong_spk") or 0)
        )
        return out


def score_clip(
    ref: list[Segment],
    hyp: list[Segment],
    hyp_words: list[Word] | None = None,
    duration: float | None = None,
    strict: bool = True,
) -> ClipScores:
    """Compute all four metrics for one clip.

    Pass ``hyp_words`` when the system provides true word-level timestamps; the
    fallback distributes word times uniformly within each segment, which is less
    accurate for WDER. Pass ``duration`` so DER is scored over the whole clip.
    """
    der = diarization_error_rate(ref, hyp, duration=duration)
    if strict:
        parts = der["miss"] + der["false_alarm"] + der["confusion"]
        assert abs(parts - der["der"]) < 1e-6, (
            f"DER decomposition broken: {parts} != {der['der']}"
        )

    ref_text = " ".join(s.text for s in sorted(ref, key=lambda x: x.start))
    hyp_text = " ".join(s.text for s in sorted(hyp, key=lambda x: x.start))

    cp = cp_wer(ref, hyp)

    # Corrected variant: the reference with parenthetical glosses removed (§6.8).
    # DER is not recomputed because it uses no text at all. WDER *is* recomputed
    # rather than assumed unchanged: a gloss token is always a deletion and so
    # cannot be scored directly, but removing it can still shift the surrounding
    # word alignment, and the paper states the size of that shift.
    ref_native = [Segment(s.speaker, s.start, s.end, strip_gloss(s.text))
                  for s in ref]
    ref_text_native = " ".join(s.text for s in sorted(ref_native,
                                                      key=lambda x: x.start))
    cp_native = cp_wer(ref_native, hyp)
    hyp_w = hyp_words if hyp_words is not None else words_from_segments(hyp)

    return ClipScores(
        der=der,
        wer=word_error_rate(ref_text, hyp_text),
        cpwer=cp,
        wder=word_diarization_error_rate(
            words_from_segments(ref), hyp_w, cp["assignment"],
        ),
        wer_native=word_error_rate(ref_text_native, hyp_text),
        cpwer_native=cp_native,
        wder_native=word_diarization_error_rate(
            words_from_segments(ref_native), hyp_w, cp_native["assignment"],
        ),
    )
