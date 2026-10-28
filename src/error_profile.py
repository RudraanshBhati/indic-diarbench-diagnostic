"""The diarization error profile as a continuum, and what each axis costs.

This replaces discrete "failure regimes". Clustering the error profile gave
groups that did not survive a change of algorithm or sample and that added
nothing to the three components (`regimes.robustness`, CLAUDE.md). The data do
not fall into types; they vary smoothly. So instead of asking "which type is this
clip", this module asks the questions that have stable answers:

- *Along which directions do clips differ?* — principal axes of the profile.
- *What does a point of each error cost?* — marginal cost on ΔcpWER / ΔWDER, in
  points of degradation per point of error, the other two held fixed.
- *Is the cost steady along the axis?* — the binned dose-response curve, which
  would show a threshold or saturation that a single slope hides.
- *Does it depend on the conversation?* — the same slope inside pre-defined
  overlap and speaker-count bins (`constants.py`, fixed in Stage 0).

Every interval resamples recordings. Rates are converted to percentage points
throughout, so a coefficient of 0.9 reads "one more point of speaker confusion
costs 0.9 points of cpWER".
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from regimes import REGIME_FEATURES, regime_matrix
from stats import COMPONENTS, cluster_bootstrap_ci

#: Equal-count bins for the dose-response curves. Fixed before any curve was drawn.
N_DOSE_BINS = 8
PROFILE_TARGETS = ("d_cpwer", "d_wder", "d_wer")


def principal_axes(df: pd.DataFrame) -> pd.DataFrame:
    """Principal components of the (transformed, standardised) error profile.

    One row per axis: share of variance, loadings on the four profile features,
    and the correlation of clip scores on that axis with each degradation target.
    The last columns are what make an axis matter or not — a direction can hold
    a third of the variance and cost nothing downstream.
    """
    X = regime_matrix(df)
    X = X - X.mean(axis=0)
    _, sing, vt = np.linalg.svd(X, full_matrices=False)
    var = sing ** 2 / (sing ** 2).sum()
    scores = X @ vt.T
    rows = []
    for i in range(len(REGIME_FEATURES)):
        # Sign is arbitrary in PCA; orient each axis so its largest loading is positive.
        flip = np.sign(vt[i][np.abs(vt[i]).argmax()])
        row = {"axis": f"PC{i + 1}", "variance_share": float(var[i])}
        row.update({f"load_{f}": float(flip * vt[i][j]) for j, f in enumerate(REGIME_FEATURES)})
        for t in PROFILE_TARGETS:
            row[f"r_{t}"] = float(np.corrcoef(flip * scores[:, i], df[t])[0, 1])
        rows.append(row)
    return pd.DataFrame(rows)


def _slopes(d: pd.DataFrame, target: str) -> np.ndarray:
    A = np.column_stack([np.ones(len(d))] + [d[c].to_numpy() for c in COMPONENTS])
    return np.linalg.lstsq(A, d[target].to_numpy(), rcond=None)[0][1:]


def marginal_costs(df: pd.DataFrame, n_boot: int = 2000) -> pd.DataFrame:
    """Points of degradation per point of each DER component, jointly fitted.

    Ordinary least squares on the three components only — never with DER itself,
    which is their sum. Unstandardised on purpose: the standardised effects in
    `stats.cluster_robust_model` rank the components; these say what a point is
    worth, which is what someone trading one error against another needs.
    """
    rows = []
    for t in PROFILE_TARGETS:
        for j, c in enumerate(COMPONENTS):
            est, lo, hi = cluster_bootstrap_ci(
                df, lambda d, t=t, j=j: float(_slopes(d, t)[j]), n_boot=n_boot)
            rows.append({"target": t, "component": c, "cost_per_point": est, "lo": lo, "hi": hi,
                         "excludes_zero": bool(lo > 0 or hi < 0)})
    return pd.DataFrame(rows)


def dose_response(df: pd.DataFrame, feature: str, target: str = "d_cpwer",
                  n_boot: int = 1000) -> pd.DataFrame:
    """Mean degradation in equal-count bins of one feature, in percentage points.

    Raw, not adjusted for the other components: it is the picture a reader can
    check by eye. Read it for *shape* (steady, threshold, saturating) and read
    :func:`marginal_costs` for the size of the effect with the others held fixed.
    """
    bins = pd.qcut(df[feature], N_DOSE_BINS, duplicates="drop")
    rows = []
    for interval, g in df.groupby(bins, observed=True):
        mean, lo, hi = cluster_bootstrap_ci(g, lambda d: float(d[target].mean()), n_boot=n_boot)
        rows.append({"feature": feature, "target": target,
                     "bin_low": 100 * interval.left, "bin_high": 100 * interval.right,
                     "feature_mean": 100 * float(g[feature].mean()), "n_clips": len(g),
                     "n_recordings": g.recording_id.nunique(),
                     "degradation": 100 * mean, "lo": 100 * lo, "hi": 100 * hi})
    return pd.DataFrame(rows)


def confusion_cost_by(df: pd.DataFrame, by: str, target: str = "d_cpwer",
                      n_boot: int = 1000) -> pd.DataFrame:
    """The confusion slope inside each pre-defined level of ``by``.

    Tests whether a point of confusion costs the same in a two-speaker clip as
    in a six-speaker one, or at low overlap as at high. The bins come from
    `constants.py` and predate this analysis.
    """
    j = COMPONENTS.index("confusion")
    rows = []
    for level, g in df.groupby(by, sort=True, observed=True):
        est, lo, hi = cluster_bootstrap_ci(
            g, lambda d: float(_slopes(d, target)[j]), n_boot=n_boot)
        rows.append({"by": by, "level": level, "n_clips": len(g),
                     "n_recordings": g.recording_id.nunique(),
                     "mean_confusion": 100 * float(g.confusion.mean()),
                     "mean_degradation": 100 * float(g[target].mean()),
                     "confusion_cost_per_point": est, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def continuum_evidence(selection: pd.DataFrame, robustness: pd.DataFrame) -> pd.DataFrame:
    """The case that the profile has no natural groups, as one small table.

    Collected from tables already computed, so the claim "this is a continuum"
    rests on stated numbers and not on the absence of a result.
    """
    bic = selection.sort_values("k").gmm_bic.to_numpy()
    return pd.DataFrame([
        {"check": "best silhouette over k=2..8",
         "value": float(selection.silhouette.max()),
         "reading": "under ~0.5 means groups overlap heavily"},
        {"check": "k at which mixture BIC stops improving",
         "value": float(selection.sort_values("k").k.to_numpy()[int(bic.argmin())]),
         "reading": "a real k shows an elbow; improving to the end of the range does not"},
        {"check": "agreement with a second algorithm (ARI)",
         "value": float(robustness.ari_vs_reported.min()),
         "reading": "worst case across perturbations; 1.0 = same groups"},
    ])
