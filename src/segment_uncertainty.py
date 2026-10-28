"""Does the diarizer's uncertainty flag *which utterances* lose their speaker?

The clip-level study asks whether uncertainty predicts how much a clip degrades.
This asks the finer question behind "identify uncertain speaker decisions": inside
a clip, are the misattributed utterances the ones the diarizer was unsure about?

**The outcome is attribution of transcribed words, not diarization error.**
That diarizer confidence locates *diarization* errors is already published —
Chowdhury et al. (arXiv:2406.17124) and Plaquet & Bredin (arXiv:2409.15885),
neither of which measures any ASR outcome. Reproducing them here would add
nothing. The unit is the reference segment from `align.py`, the outcome is
`speaker_correct` after the global permutation, and the headline is weighted by
words, because the cost of a wrong speaker label is the words it carries.

Two readings of every score, because they answer different questions:

- *pooled* — over all segments in the corpus. Partly reflects that some clips
  are simply worse; a clip-level feature would score well here too.
- *within-clip* — the score minus its clip mean. Removes everything a clip-level
  model already knows and tests whether uncertainty localises the failure.

Only the frame-level signals are available per segment (posterior entropy,
least-confidence, cross-chunk count disagreement). Embedding margins were stored
per clip without their time position, so they cannot be attached to a segment.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from stats import cluster_bootstrap_ci

SIGNALS = ["seg_entropy", "seg_low_conf", "seg_count_var"]
#: Reference-side context a segment-level detector could not have, used only as
#: yardsticks: how much of the signal is "short" or "overlapped" in disguise.
YARDSTICKS = ["duration", "overlap_fraction"]
#: Review budgets for the coverage table, as shares of words reviewed. 10% and
#: 30% are the operating points Chowdhury et al. report (theirs are in time).
BUDGETS = [0.10, 0.20, 0.30]


def _span_means(series: np.ndarray, f0: float, step: float,
                starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Vectorised `uncertainty.span_mean` over many spans; NaN where a span is empty."""
    cum = np.concatenate([[0.0], np.cumsum(series, dtype=np.float64)])
    lo = np.clip(np.ceil((starts - f0) / step).astype(int), 0, len(series))
    hi = np.clip(np.ceil((ends - f0) / step).astype(int), 0, len(series))
    n = hi - lo
    return np.where(n > 0, (cum[hi] - cum[lo]) / np.maximum(n, 1), np.nan)


def attach_uncertainty(alignment: pd.DataFrame, root: Path) -> pd.DataFrame:
    """Add `SIGNALS` to the segment alignment from the stored per-clip arrays."""
    parts = []
    for (lang, sid), g in alignment.groupby(["language", "sample_id"], sort=False):
        z = np.load(root / lang / f"{sid}.npz")
        f0, step = float(z["frame_start"]), float(z["frame_step"])
        starts, ends = g.start_time.to_numpy(), g.end_time.to_numpy()
        out = g.copy()
        for name, key in zip(SIGNALS, ("frame_entropy", "frame_low_conf", "frame_count_var")):
            out[name] = _span_means(z[key].astype(np.float64), f0, step, starts, ends)
        parts.append(out)
    return pd.concat(parts, ignore_index=True)


def within_clip(df: pd.DataFrame, col: str) -> pd.Series:
    """The score relative to its own clip's mean."""
    return df[col] - df.groupby("sample_id")[col].transform("mean")


def _weighted_auc(d: pd.DataFrame, score: str) -> float:
    if d.wrong.nunique() < 2:
        return float("nan")
    return float(roc_auc_score(d.wrong, d[score], sample_weight=d.weight))


def discrimination(df: pd.DataFrame, n_boot: int = 500) -> pd.DataFrame:
    """Word-weighted AUROC of each signal for "speaker wrong", pooled and within-clip.

    AUROC is for *higher score -> more likely wrong*; a value under 0.5 means the
    signal points the other way (as `duration` does: long segments are safer).
    CIs resample recordings.
    """
    rows = []
    for col in SIGNALS + YARDSTICKS:
        d = df.assign(within=within_clip(df, col))
        row = {"signal": col}
        for label, score in (("pooled", col), ("within_clip", "within")):
            row[label], row[f"{label}_lo"], row[f"{label}_hi"] = cluster_bootstrap_ci(
                d, lambda x, s=score: _weighted_auc(x, s), n_boot=n_boot)
        rows.append(row)
    return pd.DataFrame(rows)


def coverage(df: pd.DataFrame, score: str, ascending: bool = False) -> pd.DataFrame:
    """Share of misattributed words found by reviewing the top x% of *words*.

    The budget is counted in words, not segments. Uncertain segments are short —
    a one-word backchannel sits entirely inside a boundary region — so the least
    confident 10% of segments hold far fewer than 10% of the words, and a
    segment-count budget makes any signal look no better than chance on a
    word-weighted outcome. Review effort scales with words, so that is the unit.

    `random` is the budget itself; `oracle` reviews wrong segments first.
    """
    order = df.sort_values(score, ascending=ascending)
    words = order.weight.to_numpy()
    wrong_words = (order.wrong * order.weight).to_numpy()
    spent = np.cumsum(words) / words.sum()
    found = np.cumsum(wrong_words) / wrong_words.sum()
    wrong_share = wrong_words.sum() / words.sum()
    rows = []
    for b in BUDGETS:
        rows.append({"signal": score, "budget_words": b,
                     "misattributed_words_found": float(np.interp(b, spent, found)),
                     "random": b, "oracle": float(min(1.0, b / wrong_share))})
    return pd.DataFrame(rows)


def incremental_value(df: pd.DataFrame, n_boot: int = 500, seed: int = 20261007) -> pd.DataFrame:
    """Does uncertainty add to segment length and overlap? Grouped-CV AUROC.

    Short and overlapped segments are both more uncertain and more often
    misattributed, so a signal's raw AUROC may be those two facts restated. Three
    models, each predicting "speaker wrong" for segments of recordings it never
    saw: the yardsticks alone, the uncertainty signals alone, and both. The last
    row is the paired difference (both − yardsticks) with a recording-clustered
    CI; it is the number that says whether uncertainty knows something extra.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import GroupKFold

    X = df[SIGNALS + YARDSTICKS].copy()
    X["duration"] = np.log(X["duration"])
    y, w = df.wrong.to_numpy(), df.weight.to_numpy()
    groups = df.recording_id.to_numpy()
    sets = {"yardsticks": YARDSTICKS, "uncertainty": SIGNALS, "both": SIGNALS + YARDSTICKS}

    preds = {name: np.zeros(len(df)) for name in sets}
    for train, test in GroupKFold(5, shuffle=True, random_state=seed).split(X, y, groups):
        for name, cols in sets.items():
            model = HistGradientBoostingClassifier(
                max_depth=4, learning_rate=0.1, max_iter=200, random_state=seed)
            model.fit(X[cols].iloc[train], y[train], sample_weight=w[train])
            preds[name][test] = model.predict_proba(X[cols].iloc[test])[:, 1]

    frame = df[["recording_id", "wrong", "weight"]].assign(**preds)
    rows = []
    for name in sets:
        auc, lo, hi = cluster_bootstrap_ci(frame, lambda d, n=name: _weighted_auc(d, n), n_boot=n_boot)
        rows.append({"features": name, "auroc": auc, "lo": lo, "hi": hi})
    d, lo, hi = cluster_bootstrap_ci(
        frame, lambda x: _weighted_auc(x, "both") - _weighted_auc(x, "yardsticks"), n_boot=n_boot)
    rows.append({"features": "both - yardsticks", "auroc": d, "lo": lo, "hi": hi})
    out = pd.DataFrame(rows)
    out.attrs["predictions"] = frame
    return out


def by_stratum(df: pd.DataFrame, score: str, by: str) -> pd.DataFrame:
    """Within-clip AUROC of one signal inside each level of ``by``.

    Overlap drives both uncertainty and misattribution, so a pooled AUROC could
    be nothing more than "overlapped segments are uncertain and wrong". Holding
    the overlap stratum fixed asks whether the signal says anything beyond that.
    """
    d = df.assign(within=within_clip(df, score))
    rows = []
    for level, g in d.groupby(by, sort=True, observed=True):
        rows.append({"by": by, "level": level, "n_segments": len(g),
                     "wrong_rate": float(np.average(g.wrong, weights=g.weight)),
                     "auroc_within_clip": _weighted_auc(g, "within")})
    return pd.DataFrame(rows)
