"""Clip-level features and degradation targets for the failure-regime study.

Everything here is derived from artifacts already on disk — the frozen baseline,
its oracle-diarization twin and the segment alignment. No model is run and
nothing about the baseline changes.

Three feature tiers, kept apart because they answer different questions and
mixing them hides which one a result depends on:

``DIAR_ERROR``
    Miss / false alarm / confusion and the speaker-count error. **Needs the
    reference.** A model on these *explains* degradation; it cannot be deployed.

``REF_CONV``
    The shape of the conversation as annotated: overlap, speaker count, turn
    dynamics, backchannel density. Also needs the reference, but involves no
    system output — it is what makes a clip hard before any model touches it.

``HYP_ONLY``
    The same quantities read off the *system's own* diarization output. Needs no
    reference at all, so a model restricted to these is the only one that could
    warn about degradation on unlabelled audio.

The targets are **deltas against the oracle on identical audio and identical
ASR**, so they are effects of diarization, not associations with it. They are
left unclipped: `stats.wder_floor_correction` clips at zero because it reports an
error rate, whereas a regression target with a point mass at zero would bias
every model fitted to it.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from rttm import Segment, overlap_stats

#: A turn or utterance shorter than this counts as "short". CLAUDE.md's Stage 0
#: audit uses the same 1 s line for backchannels (34.8% of reference segments).
SHORT_SEC = 1.0

#: "Significant" degradation, in cpWER points lost to diarization. Fixed at a
#: round number before any classifier was fitted; `SEVERE_SWEEP` is the
#: sensitivity table, in the same spirit as `ASR_CORRECT_TAU_SWEEP`.
SEVERE_DELTA = 0.10
SEVERE_SWEEP = [0.05, 0.10, 0.20]

#: `d_cpwer_native` is `d_cpwer` against the gloss-stripped reference. Raw stays
#: primary (CLAUDE.md), but gloss tokens are 12% of the raw reference and always
#: wrong, so they dilute every rate in proportion to code-mixing; the native
#: target is what shows whether a code-mixing effect is real or that dilution.
TARGETS = ("d_cpwer", "d_wder", "d_wer", "d_cpwer_native")

DIAR_ERROR = ["miss", "false_alarm", "confusion", "spk_count_error"]

REF_CONV = [
    "num_speakers", "overlap_ratio", "cmi", "log_duration", "ref_speech_fraction",
    "ref_seg_rate", "ref_short_frac", "ref_median_dur", "ref_switch_rate",
    "ref_speaker_entropy", "ref_min_speaker_share", "ref_heavy_overlap_frac",
    "ref_words_per_sec",
]

HYP_ONLY = [
    "hyp_n_speakers", "hyp_overlap_ratio", "log_duration", "hyp_speech_fraction",
    "hyp_turn_rate", "hyp_short_frac", "hyp_median_dur", "hyp_switch_rate",
    "hyp_speaker_entropy", "hyp_min_speaker_share", "hyp_empty_turn_frac",
    "hyp_words_per_sec",
]

#: Known for any clip without listening to it.
CONTEXT = ["dataset_type", "language_family"]


def timeline_features(segments: list[Segment], clip_seconds: float, prefix: str) -> dict[str, float]:
    """Turn-dynamics of one speaker timeline, reference or hypothesis alike.

    One function for both sides on purpose: `ref_switch_rate` and
    `hyp_switch_rate` are only comparable if they are the same computation.

    Rates are per minute of *speech* (union), not of clip, so a clip with long
    silences is not scored as a slow conversation.
    """
    p = prefix
    if not segments:
        return {f"{p}_speech_fraction": 0.0, f"{p}_overlap_ratio": 0.0,
                f"{p}_n_speakers": 0, f"{p}_turn_rate": 0.0, f"{p}_short_frac": 0.0,
                f"{p}_median_dur": 0.0, f"{p}_switch_rate": 0.0,
                f"{p}_speaker_entropy": 0.0, f"{p}_min_speaker_share": 0.0}

    ov = overlap_stats(segments)
    speech_min = ov["speech_union"] / 60.0
    durs = np.array([s.duration for s in segments])

    ordered = sorted(segments, key=lambda s: (s.start, s.end))
    switches = sum(a.speaker != b.speaker for a, b in zip(ordered, ordered[1:]))

    by_spk: dict[str, float] = {}
    for s in segments:
        by_spk[s.speaker] = by_spk.get(s.speaker, 0.0) + s.duration
    total = sum(by_spk.values())
    shares = [v / total for v in by_spk.values()] if total > 0 else []
    # Normalised to [0, 1] so a 2-speaker and a 9-speaker clip are comparable;
    # a single speaker has no balance to speak of and scores 0.
    entropy = -sum(q * math.log(q) for q in shares if q > 0)
    entropy = entropy / math.log(len(shares)) if len(shares) > 1 else 0.0

    return {
        f"{p}_speech_fraction": ov["speech_union"] / clip_seconds if clip_seconds > 0 else 0.0,
        f"{p}_overlap_ratio": ov["overlap_ratio"],
        f"{p}_n_speakers": ov["n_speakers_seen"],
        f"{p}_turn_rate": len(segments) / speech_min if speech_min > 0 else 0.0,
        f"{p}_short_frac": float((durs < SHORT_SEC).mean()),
        f"{p}_median_dur": float(np.median(durs)),
        f"{p}_switch_rate": switches / speech_min if speech_min > 0 else 0.0,
        f"{p}_speaker_entropy": entropy,
        f"{p}_min_speaker_share": min(shares) if shares else 0.0,
    }


def reference_features(alignment: pd.DataFrame, clip_seconds: pd.Series) -> pd.DataFrame:
    """`REF_CONV` turn features, one row per clip, from the segment alignment.

    The alignment holds every reference segment (zero-word ones included), so it
    is a complete copy of the reference timeline and saves re-reading 12 GB of
    dataset parquet for four columns.
    """
    rows = []
    for sid, g in alignment.groupby("sample_id", sort=False):
        segs = [Segment(sp, st, en) for sp, st, en in
                zip(g.ref_speaker, g.start_time, g.end_time)]
        f = timeline_features(segs, float(clip_seconds[sid]), "ref")
        f["sample_id"] = sid
        f["ref_heavy_overlap_frac"] = float((g.overlap_stratum == "heavy").mean())
        rows.append(f)
    out = pd.DataFrame(rows)
    # Same quantities as clip_meta's `num_speakers` / `overlap_ratio`, which stay
    # the names of record; keeping both would put duplicates into every model.
    return out.drop(columns=["ref_n_speakers", "ref_overlap_ratio"]).rename(
        columns={"ref_turn_rate": "ref_seg_rate"})


def hypothesis_features(hyp: pd.DataFrame) -> pd.DataFrame:
    """`HYP_ONLY` features, one row per clip, from stored system output alone."""
    rows = []
    for rec in hyp.to_dict("records"):
        segs = [Segment(s["speaker"], s["start"], s["end"], s["text"] or "")
                for s in rec["hyp_segments"]]
        f = timeline_features(segs, float(rec["duration_seconds"]), "hyp")
        f["sample_id"] = rec["sample_id"]
        f["hyp_empty_turn_frac"] = (
            float(np.mean([not s.text.strip() for s in segs])) if segs else 0.0)
        speech = f["hyp_speech_fraction"] * float(rec["duration_seconds"])
        f["hyp_words_per_sec"] = len(rec["hyp_words"]) / speech if speech > 0 else 0.0
        rows.append(f)
    return pd.DataFrame(rows)


def degradation_targets(baseline: pd.DataFrame, oracle: pd.DataFrame) -> pd.DataFrame:
    """Per-clip cost of imperfect diarization: baseline minus oracle.

    `d_wer` is carried as a **control, not a target of interest** — the corpus
    effect is +0.64 pp with a CI that includes zero, so a model that claims to
    predict it is fitting noise, and that is worth showing rather than assuming.
    """
    o = oracle.set_index("sample_id")
    out = baseline[["sample_id"]].copy()
    for m in ("cpwer", "wder", "wer", "cpwer_native"):
        out[f"d_{m}"] = baseline[m].to_numpy() - o[m].reindex(baseline.sample_id).to_numpy()
    for thr in SEVERE_SWEEP:
        out[f"severe_{int(round(thr * 100)):02d}"] = out["d_cpwer"] >= thr
    return out


def build_feature_table(
    baseline: pd.DataFrame,
    oracle: pd.DataFrame,
    alignment: pd.DataFrame,
    hyp: pd.DataFrame,
) -> pd.DataFrame:
    """One row per clip: identifiers, context, all three tiers, and the targets.

    Single-speaker clips are dropped. A clip with one speaker cannot be
    misattributed, so its degradation is structurally zero and it would sit in
    the data as a free correct prediction.
    """
    keep = ["sample_id", "recording_id", "language", "language_family", "dataset_type",
            "duration_seconds", "num_speakers", "overlap_ratio", "cmi",
            "speech_duration", "n_ref_words", "cp_length", "der",
            "miss", "false_alarm", "confusion", "n_hyp_speakers_diar"]
    df = baseline[keep].copy()
    df["spk_count_error"] = df.n_hyp_speakers_diar - df.num_speakers
    df["log_duration"] = np.log(df.duration_seconds)
    df["ref_words_per_sec"] = df.n_ref_words / df.speech_duration.where(df.speech_duration > 0)

    clip_seconds = df.set_index("sample_id").duration_seconds
    for part in (reference_features(alignment, clip_seconds),
                 hypothesis_features(hyp),
                 degradation_targets(baseline, oracle)):
        df = df.merge(part, on="sample_id", how="left", validate="one_to_one")

    n_single = int((df.num_speakers < 2).sum())
    df = df[df.num_speakers >= 2].reset_index(drop=True)
    df.attrs["n_single_speaker_dropped"] = n_single

    missing = [c for c in DIAR_ERROR + REF_CONV + HYP_ONLY + list(TARGETS)
               if df[c].isna().any()]
    if missing:
        raise ValueError(f"features with missing values after the join: {missing}")
    return df
