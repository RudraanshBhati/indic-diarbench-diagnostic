"""Diarizer uncertainty: reference-free signals of where pyannote was unsure.

pyannote's output is a hard timeline — a list of turns with no confidence
attached. Internally it makes two kinds of decision, and each leaves a
measurable trace of how close the call was:

**Segmentation** ("is anyone speaking, and how many"). The model emits a
posterior over powerset classes every ~17 ms, for 10 s chunks that slide by 1 s,
so each frame is judged ~10 times in different contexts.

- *posterior entropy* — how flat the class distribution is within one chunk.
- *count disagreement* — variance, across the overlapping chunks, of how many
  speakers each one decided were active at the same instant. The chunks see the
  same audio; when they disagree, the decision depended on context rather than
  on the signal.

**Clustering** ("which speaker is this"). Each chunk-local speaker gets an
embedding, assigned to the nearest global centroid.

- *margin* — cosine distance to the second-nearest centroid minus distance to
  the nearest. Near zero means the speaker label was a coin flip.
- *centroid separation* — distance between the two closest speakers. Two
  centroids that close are often one person split in two, or two people the
  embedding cannot tell apart.
- *unembeddable share* — active chunk-speakers whose embedding came back NaN
  because too little clean (non-overlapped) speech was available.

None of this needs a reference, which is the point: these are the features a
deployed system could compute to warn that its own output is unreliable.

This module is pure numpy. The arrays it consumes are written by
`scripts/extract_diar_uncertainty.py`, the only part that needs the GPU.
"""

from __future__ import annotations

import numpy as np

#: Thresholds for the "share of decisions that were close" features. Fixed before
#: any uncertainty feature was related to degradation.
LOW_CONFIDENCE = 0.40   # 1 - max posterior above this: the top class is not a clear winner
LOW_MARGIN = 0.10       # cosine-distance margin below this: a near-tie between speakers
#: Cosine distance of orthogonal embeddings. Used where a margin is undefined
#: because the clip has a single cluster: no second speaker was close, so the
#: assignment was not in doubt. `hyp_n_speakers` already tells a model that the
#: clip has one cluster, so this fill hides nothing.
NO_RIVAL = 1.0

UNCERTAINTY = [
    "unc_entropy_mean", "unc_entropy_p90", "unc_low_conf_frac",
    "unc_count_var_mean", "unc_count_disagree_frac",
    "unc_margin_mean", "unc_margin_p10", "unc_low_margin_frac",
    "unc_centroid_dist_min", "unc_unembeddable_frac",
]


def posterior_entropy(log_probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Entropy (nats) and least-confidence ``1 - max p`` along the last axis.

    Takes log-probabilities, as the powerset segmentation model emits them.
    """
    p = np.exp(log_probs)
    entropy = -(p * log_probs).sum(axis=-1)
    return entropy, 1.0 - p.max(axis=-1)


def assignment_margins(embeddings: np.ndarray, centroids: np.ndarray,
                       active: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Nearest and second-nearest centroid distance for each usable embedding.

    ``embeddings`` is ``(chunks, local_speakers, dim)``, ``active`` the matching
    boolean mask of chunk-speakers the segmentation found speaking. Returns
    ``(d1, d2, unembeddable_fraction)`` where ``d2`` is NaN when there is only
    one centroid.

    Distances are recomputed here rather than taken from pyannote's own
    assignment, so this is a measurement of the geometry and cannot be affected
    by — or affect — the labels the pipeline produced.
    """
    valid = ~np.isnan(embeddings).any(axis=2)
    n_active = int(active.sum())
    unembeddable = float((active & ~valid).sum() / n_active) if n_active else 0.0

    e = embeddings[active & valid]
    if len(e) == 0 or len(centroids) == 0:
        return np.zeros(0), np.zeros(0), unembeddable

    def unit(x: np.ndarray) -> np.ndarray:
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)

    dist = np.sort(1.0 - unit(e) @ unit(centroids).T, axis=1)
    d2 = dist[:, 1] if dist.shape[1] > 1 else np.full(len(e), np.nan)
    return dist[:, 0], d2, unembeddable


def centroid_min_distance(centroids: np.ndarray) -> float:
    """Cosine distance between the two closest speakers; NaN with fewer than two."""
    # Zero rows are padding pyannote adds for speakers that have no centroid.
    c = centroids[np.linalg.norm(centroids, axis=1) > 0]
    if len(c) < 2:
        return float("nan")
    c = c / np.linalg.norm(c, axis=1, keepdims=True)
    dist = 1.0 - c @ c.T
    return float(dist[np.triu_indices(len(c), k=1)].min())


def clip_features(frame_entropy: np.ndarray, frame_low_conf: np.ndarray,
                  frame_count_var: np.ndarray, d1: np.ndarray, d2: np.ndarray,
                  unembeddable_frac: float, centroid_dist_min: float) -> dict[str, float]:
    """Summarise one clip's stored uncertainty arrays into the `UNCERTAINTY` tier."""
    def mean(x: np.ndarray) -> float:
        return float(np.mean(x)) if len(x) else 0.0

    margin = d2 - d1
    has_rival = len(margin) > 0 and not np.isnan(margin).all()
    return {
        "unc_entropy_mean": mean(frame_entropy),
        "unc_entropy_p90": float(np.quantile(frame_entropy, 0.9)) if len(frame_entropy) else 0.0,
        "unc_low_conf_frac": mean(frame_low_conf > LOW_CONFIDENCE),
        "unc_count_var_mean": mean(frame_count_var),
        # float16 storage leaves ~1e-4 of noise around an exact zero.
        "unc_count_disagree_frac": mean(frame_count_var > 1e-3),
        "unc_margin_mean": float(np.nanmean(margin)) if has_rival else NO_RIVAL,
        "unc_margin_p10": float(np.nanquantile(margin, 0.1)) if has_rival else NO_RIVAL,
        "unc_low_margin_frac": float(np.mean(margin < LOW_MARGIN)) if has_rival else 0.0,
        "unc_centroid_dist_min": (NO_RIVAL if np.isnan(centroid_dist_min)
                                  else float(centroid_dist_min)),
        "unc_unembeddable_frac": float(unembeddable_frac),
    }


def span_mean(values: np.ndarray, frame_start: float, frame_step: float,
              start: float, end: float) -> float:
    """Mean of a frame-level series over ``[start, end)``; NaN if it holds no frame.

    Frame ``i`` is centred at ``frame_start + i * frame_step``. Used to attach
    uncertainty to individual turns for the segment-level analysis.
    """
    lo = int(np.ceil((start - frame_start) / frame_step))
    hi = int(np.ceil((end - frame_start) / frame_step))
    lo, hi = max(lo, 0), min(hi, len(values))
    return float(values[lo:hi].mean()) if hi > lo else float("nan")
