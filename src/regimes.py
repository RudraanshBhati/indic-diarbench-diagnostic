"""Failure-regime discovery: do clips fail in a small number of recurring ways?

Clips are clustered on **how the diarizer failed** — the error profile — and on
nothing else. Conversation features and the degradation targets are deliberately
kept out of the clustering:

- Clustering on the target and then reporting that regimes differ in the target
  is circular.
- Clustering on conversation features and then reporting which conversation
  features characterise each regime is circular in the same way.

So "regime 2 is the high-overlap regime" and "regime 2 costs 20 cpWER points"
are both findings here, not consequences of how the regimes were built.

**Clusters always come out.** K-means partitions uniform noise into k tidy
groups, so a regime table alone is evidence of nothing. Two checks decide whether
the regimes are real, and both are printed for every k rather than for the chosen
one:

- *stability* — refit on bootstrap resamples of recordings, compare assignments
  on the full data (adjusted Rand index). Regimes that reshuffle when 37% of
  recordings change are not regimes.
- *separation* — silhouette. A stable partition with low silhouette is a
  reproducible way of slicing a continuum, which is still useful but must be
  described as that and not as distinct modes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture

from stats import cluster_bootstrap_ci

#: The error profile. Fixed before any clustering was run.
REGIME_FEATURES = ["miss", "false_alarm", "confusion", "spk_count_error"]
#: Rates in [0, 1] are right-skewed with a spike near zero; sqrt is the usual
#: variance-stabiliser for proportions and stops a handful of extreme clips from
#: claiming a cluster each. `spk_count_error` is a signed count and stays raw.
SQRT_FEATURES = ["miss", "false_alarm", "confusion"]

K_RANGE = range(2, 9)
REGIME_SEED = 20261007
N_STABILITY = 100
#: Selection rule, fixed in advance: the **largest** k whose mean bootstrap ARI
#: clears this. Finer regimes are more informative, but only reproducible ones
#: count. If no k clears it, the answer is "no stable regimes" and k is None.
STABILITY_MIN = 0.80
#: Below this the partition slices a continuum rather than separating modes.
SILHOUETTE_SEPARATED = 0.25


def regime_matrix(df: pd.DataFrame) -> np.ndarray:
    """Transform and standardise the error profile for clustering."""
    X = df[REGIME_FEATURES].astype(float).copy()
    X[SQRT_FEATURES] = np.sqrt(X[SQRT_FEATURES])
    return ((X - X.mean()) / X.std(ddof=0)).to_numpy()


def _kmeans(k: int, seed: int = REGIME_SEED) -> KMeans:
    return KMeans(n_clusters=k, n_init=20, random_state=seed)


def stability(X: np.ndarray, groups: np.ndarray, k: int,
              n_draws: int = N_STABILITY, seed: int = REGIME_SEED) -> tuple[float, float]:
    """Mean and 5th-percentile ARI between the full fit and bootstrap refits.

    Recordings are resampled, not clips, for the same reason every CI in this
    repo is clustered: clips of one recording would otherwise prop each other up.
    """
    full = _kmeans(k).fit_predict(X)
    idx_by_group = [np.flatnonzero(groups == g) for g in pd.unique(groups)]
    rng = np.random.default_rng(seed)
    aris = []
    for i in range(n_draws):
        pick = rng.integers(0, len(idx_by_group), size=len(idx_by_group))
        idx = np.concatenate([idx_by_group[j] for j in pick])
        refit = KMeans(n_clusters=k, n_init=5, random_state=seed + i).fit(X[idx])
        aris.append(adjusted_rand_score(full, refit.predict(X)))
    return float(np.mean(aris)), float(np.quantile(aris, 0.05))


def selection_table(df: pd.DataFrame, n_draws: int = N_STABILITY) -> pd.DataFrame:
    """Stability, separation and model-based fit for every candidate k."""
    X = regime_matrix(df)
    groups = df.recording_id.to_numpy()
    rows = []
    for k in K_RANGE:
        labels = _kmeans(k).fit_predict(X)
        ari, ari_p05 = stability(X, groups, k, n_draws)
        gmm = GaussianMixture(n_components=k, n_init=5, random_state=REGIME_SEED).fit(X)
        rows.append({
            "k": k, "stability_ari": ari, "stability_ari_p05": ari_p05,
            "silhouette": float(silhouette_score(X, labels)),
            "gmm_bic": float(gmm.bic(X)),
            "smallest_regime": int(np.bincount(labels).min()),
        })
    return pd.DataFrame(rows)


def choose_k(table: pd.DataFrame) -> int | None:
    """Apply the pre-registered rule: largest k with stability >= `STABILITY_MIN`."""
    ok = table[table.stability_ari >= STABILITY_MIN]
    return int(ok.k.max()) if len(ok) else None


def assign(df: pd.DataFrame, k: int) -> pd.Series:
    """Regime label per clip, numbered by ascending mean cpWER degradation.

    K-means numbering is arbitrary and changes with the seed. Ordering by cost
    makes "regime 0" the benign one in every run and every table.
    """
    labels = _kmeans(k).fit_predict(regime_matrix(df))
    order = df.groupby(labels).d_cpwer.mean().sort_values().index
    remap = {old: new for new, old in enumerate(order)}
    return pd.Series([remap[v] for v in labels], index=df.index, name="regime")


def profile(df: pd.DataFrame, regime: pd.Series, describe: list[str],
            n_boot: int = 2000) -> pd.DataFrame:
    """One row per regime: size, error profile, cost, and what the clips look like.

    `z_*` columns are the regime mean in corpus standard deviations — that is
    what makes a regime nameable ("confusion +1.9 sd") and comparable across
    features on different scales.
    """
    d = df.assign(regime=regime.to_numpy())
    rows = []
    for r, g in d.groupby("regime"):
        row = {"regime": int(r), "n_clips": len(g), "n_recordings": g.recording_id.nunique(),
               "hours": g.duration_seconds.sum() / 3600.0, "share_clips": len(g) / len(d)}
        for t in ("d_cpwer", "d_wder", "d_wer"):
            row[t], row[f"{t}_lo"], row[f"{t}_hi"] = cluster_bootstrap_ci(
                g, lambda x, t=t: float(x[t].mean()), n_boot=n_boot)
        row["severe_10"] = float(g.severe_10.mean())
        for c in REGIME_FEATURES + [c for c in describe if c not in REGIME_FEATURES]:
            row[c] = float(g[c].mean())
            row[f"z_{c}"] = float((g[c].mean() - d[c].mean()) / d[c].std(ddof=0))
        for level, share in g.dataset_type.value_counts(normalize=True).items():
            row[f"share[{level}]"] = float(share)
        rows.append(row)
    return pd.DataFrame(rows).fillna(0.0)


def separation_tests(df: pd.DataFrame, regime: pd.Series) -> pd.DataFrame:
    """Do the regimes differ in degradation? Kruskal-Wallis plus variance explained.

    The p-value treats clips as independent and is therefore optimistic; `eta2`
    (share of target variance between regimes) is the number to quote, and the
    per-regime clustered CIs in :func:`profile` are the honest uncertainty.
    """
    rows = []
    for t in ("d_cpwer", "d_wder", "d_wer"):
        groups = [g[t].to_numpy() for _, g in df.groupby(regime.to_numpy())]
        h, p = sps.kruskal(*groups)
        grand = df[t].mean()
        between = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
        rows.append({"target": t, "kruskal_h": float(h), "p_naive": float(p),
                     "eta2": float(between / ((df[t] - grand) ** 2).sum())})
    return pd.DataFrame(rows)


def robustness(df: pd.DataFrame, k: int, seed: int = REGIME_SEED) -> pd.DataFrame:
    """Do the same regimes come back when the recipe or the sample is changed?

    Each row refits under one perturbation and reports the adjusted Rand index
    against the reported assignment, over all clips. The perturbations target the
    specific ways these regimes could be an artifact:

    - *gmm* — a different algorithm, with elliptical rather than spherical clusters.
    - *raw scale* — without the sqrt transform chosen in `regime_matrix`.
    - *one clip per recording* — 47 recordings supply several clips each (one
      supplies 21); a regime could be those recordings rather than a failure type.
    - *single-clip recordings only* — the stricter version: fit only on
      recordings that contribute a single clip.
    - *recording level* — cluster recording means, then give every clip the
      regime of its recording. Tests whether a regime is a property of the session.
    """
    X = regime_matrix(df)
    base = _kmeans(k, seed).fit_predict(X)
    rows = []

    def add(name: str, labels: np.ndarray, n_fit: int) -> None:
        rows.append({"perturbation": name, "n_fit": n_fit,
                     "ari_vs_reported": float(adjusted_rand_score(base, labels))})

    gmm = GaussianMixture(n_components=k, n_init=5, random_state=seed).fit(X)
    add("gmm instead of k-means", gmm.predict(X), len(X))

    raw = df[REGIME_FEATURES].astype(float)
    raw = ((raw - raw.mean()) / raw.std(ddof=0)).to_numpy()
    add("raw scale (no sqrt)", _kmeans(k, seed).fit_predict(raw), len(X))

    one = df.groupby("recording_id", sort=False).sample(n=1, random_state=seed).index
    pos = df.index.get_indexer(one)
    add("one clip per recording", _kmeans(k, seed).fit(X[pos]).predict(X), len(pos))

    counts = df.recording_id.map(df.recording_id.value_counts()).to_numpy()
    single = np.flatnonzero(counts == 1)
    if len(single) >= 10 * k:  # too few to fit k clusters on: skip, do not guess
        add("single-clip recordings only", _kmeans(k, seed).fit(X[single]).predict(X), len(single))

    means = pd.DataFrame(X).groupby(df.recording_id.to_numpy()).mean()
    rec_label = pd.Series(_kmeans(k, seed).fit_predict(means.to_numpy()), index=means.index)
    add("recording-level clustering", rec_label.reindex(df.recording_id).to_numpy(), len(means))
    return pd.DataFrame(rows)
