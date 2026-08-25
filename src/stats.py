"""Propagation analysis (§4.5, §4.6, §6.2, §6.3): correlations, CIs, mixed effects.

Three statistical hazards shape every function here. All three are named in
CLAUDE.md and each one, left unhandled, produces a confidently wrong result:

1. **Clips are not independent.** 1,164 clips come from 590 recordings, and the
   top 10 recordings hold 17.1% of all clips. Clips of one recording share
   speakers, channel and room. Ordinary CIs and p-values assume independence and
   are therefore too narrow. Every interval here is a **cluster bootstrap that
   resamples recordings**, not clips (:func:`cluster_bootstrap_ci`).

2. **Miss + FA + Confusion == DER by construction.** Putting DER and its
   components in one model is singular. :func:`component_model` accepts the three
   components only, and refuses the combination outright rather than trusting the
   caller to remember.

3. **DER and cpWER share speaker-assignment error by construction**, so their
   correlation is inflated for uninteresting reasons. The honest headline is the
   *contrast* between DER->WER and DER->WDER, which is what
   :func:`propagation_contrast` reports.

A null result is publishable here. Nothing in this module should be tuned until
the numbers come out a particular way.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats as sps

#: Fixed before any interval was computed.
N_BOOTSTRAP = 2000
BOOTSTRAP_SEED = 20260825
CI_LEVEL = 0.95

#: The three DER components. Never model these alongside `der` itself (hazard 2).
COMPONENTS = ("miss", "false_alarm", "confusion")


# --------------------------------------------------------------------------- #
# Pooled aggregation
# --------------------------------------------------------------------------- #

def pooled(df: pd.DataFrame) -> dict[str, float]:
    """Corpus aggregates, pooled over reference units — never a mean of rates.

    Averaging per-clip rates would weight a 3.8 s clip the same as a 60 min one.
    The published Table 3 is duration-weighted, so pooling is what makes ours
    comparable. Defined here rather than in `score_stage1.py` so scoring, stats
    and figures cannot drift apart.
    """
    ref_sec = df.total_ref_sec.sum()
    miss, fa, conf = df.miss_sec.sum(), df.false_alarm_sec.sum(), df.confusion_sec.sum()
    out = {
        "der": 100 * (miss + fa + conf) / ref_sec if ref_sec else 0.0,
        "miss": 100 * miss / ref_sec if ref_sec else 0.0,
        "false_alarm": 100 * fa / ref_sec if ref_sec else 0.0,
        "confusion": 100 * conf / ref_sec if ref_sec else 0.0,
    }
    words = df.n_ref_words.sum()
    out["wer"] = 100 * (df.n_sub.sum() + df.n_del.sum() + df.n_ins.sum()) / words if words else 0.0
    cp_len = df.cp_length.sum()
    out["cpwer"] = 100 * df.cp_errors.sum() / cp_len if cp_len else 0.0
    scored = df.n_scored_words.sum()
    out["wder"] = 100 * df.n_wrong_spk_words.sum() / scored if scored else 0.0
    if "n_ref_chars" in df.columns and df.n_ref_chars.sum():
        out["cer"] = 100 * df.n_char_err.sum() / df.n_ref_chars.sum()
    return out


# --------------------------------------------------------------------------- #
# Cluster bootstrap (hazard 1)
# --------------------------------------------------------------------------- #

def cluster_bootstrap_ci(
    df: pd.DataFrame,
    statistic,
    cluster: str = "recording_id",
    n_boot: int = N_BOOTSTRAP,
    level: float = CI_LEVEL,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float, float]:
    """Percentile CI for ``statistic(df)``, resampling whole ``cluster`` units.

    Returns ``(point_estimate, lo, hi)``.

    Resampling clips would treat 21 clips of ``hindi_nf_001`` as 21 independent
    observations of the same conversation and shrink the interval accordingly.
    Recordings are drawn with replacement and all their clips travel together, so
    the interval reflects the ~590 conversations actually observed rather than the
    1,164 rows.
    """
    point = statistic(df)

    # Resample positional indices, not DataFrames. Concatenating 590 frames per
    # draw makes 2,000 draws take minutes; concatenating their index arrays and
    # slicing once takes seconds, and yields identical samples.
    groups = [np.asarray(v) for v in df.groupby(cluster, sort=True).indices.values()]
    rng = np.random.default_rng(seed)
    n = len(groups)

    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, n, size=n)
        idx = np.concatenate([groups[i] for i in pick])
        try:
            v = statistic(df.take(idx))
        except Exception:
            continue
        if v is not None and np.isfinite(v):
            vals.append(v)

    if not vals:
        return point, float("nan"), float("nan")
    a = (1.0 - level) / 2.0
    return point, float(np.quantile(vals, a)), float(np.quantile(vals, 1 - a))


def _pearson(x: str, y: str):
    def f(d: pd.DataFrame) -> float:
        if d[x].std() == 0 or d[y].std() == 0:
            return float("nan")
        return float(sps.pearsonr(d[x], d[y])[0])
    return f


def _spearman(x: str, y: str):
    def f(d: pd.DataFrame) -> float:
        return float(sps.spearmanr(d[x], d[y])[0])
    return f


def correlation_table(
    df: pd.DataFrame,
    xs: tuple[str, ...],
    ys: tuple[str, ...],
    n_boot: int = N_BOOTSTRAP,
) -> pd.DataFrame:
    """Pearson and Spearman with recording-clustered CIs for each (x, y) pair."""
    rows = []
    for x in xs:
        for y in ys:
            # Only three columns are needed per pair; resampling the full frame
            # copies ~60 columns per draw for nothing.
            sub = df[[x, y, "recording_id"]].dropna()
            r, r_lo, r_hi = cluster_bootstrap_ci(sub, _pearson(x, y), n_boot=n_boot)
            rho, s_lo, s_hi = cluster_bootstrap_ci(sub, _spearman(x, y), n_boot=n_boot)
            rows.append(dict(x=x, y=y, pearson=r, pearson_lo=r_lo, pearson_hi=r_hi,
                             spearman=rho, spearman_lo=s_lo, spearman_hi=s_hi, n=len(df)))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# The WDER measurement floor — measured, not assumed
# --------------------------------------------------------------------------- #

def wder_floor_correction(
    baseline: pd.DataFrame,
    oracle: pd.DataFrame,
    key: str = "sample_id",
    metrics: tuple[str, ...] = ("wder", "cpwer", "wer"),
) -> pd.DataFrame:
    """Subtract each clip's oracle-diarization score to get error *above the floor*.

    **WDER does not start at zero.** Scoring the oracle-diarization system — whose
    hypothesis segments carry bit-identical boundaries and speaker labels to the
    reference, verified — yields a corpus WDER of 5.44, not 0. No attribution
    error exists there to measure: every word is emitted inside a reference
    segment and inherits its speaker by construction.

    The residue is an artifact of how WDER is computed. It aligns *concatenated*
    word sequences, so whenever the ASR emits a different number of words inside a
    segment than the reference contains, the alignment slips across the segment
    boundary and pairs words belonging to adjacent speakers.

    That would be harmless if it were constant. It is not — it scales with exactly
    the variables this study conditions on:

    ==================== ==============
    segment density      spurious WDER
    ==================== ==============
    Q1 (sparse)          1.73
    Q4 (dense)           10.15
    ==================== ==============

    with r = +0.714 against overlap ratio and +0.680 against WER. So overlap
    inflates DER *and* independently inflates the WDER artifact, manufacturing
    correlation between them.

    Correcting it moved our own numbers materially: DER->WDER falls from +0.885 to
    +0.755 (the finding survives), and **miss->WDER collapses from +0.331 to
    +0.086** — that apparent effect was almost entirely the artifact.

    Clipped at zero: a clip scoring below its own floor reflects alignment noise,
    not negative attribution error.

    Consequence beyond this study: any WDER comparison across systems that segment
    differently is confounded by this floor, including the benchmark paper's
    Figure 2. State the floor whenever WDER is reported.
    """
    b = baseline.set_index(key)
    o = oracle.set_index(key)
    out = b.copy()
    for m in metrics:
        if m not in b.columns or m not in o.columns:
            continue
        floor = o[m].reindex(b.index)
        out[f"{m}_floor"] = floor
        out[f"{m}_excess"] = (b[m] - floor).clip(lower=0)
    return out.reset_index()


# --------------------------------------------------------------------------- #
# §6.2 the contrast (hazard 3)
# --------------------------------------------------------------------------- #

def propagation_contrast(df: pd.DataFrame, n_boot: int = N_BOOTSTRAP) -> pd.DataFrame:
    """DER->WER versus DER->WDER, with a CI on the *difference*.

    Leading with the raw DER-cpWER scatter would overstate the case: cpWER
    contains speaker-assignment error by definition, so a correlation is
    guaranteed regardless of whether anything propagates. WER is the control —
    it ignores speakers entirely, so DER has no mechanical route into it.

    The difference is bootstrapped jointly on the same resampled recordings, so
    the interval accounts for the two correlations being measured on identical
    clips rather than treating them as independent.
    """
    def diff(d: pd.DataFrame) -> float:
        return _pearson("der", "wder")(d) - _pearson("der", "wer")(d)

    rows = []
    for y in ("wer", "cpwer", "wder", "wder_excess", "wder_benchmark"):
        if y not in df.columns:
            continue
        sub = df[["der", y, "recording_id"]].dropna()
        r, lo, hi = cluster_bootstrap_ci(sub, _pearson("der", y), n_boot=n_boot)
        rows.append(dict(outcome=y, pearson=r, lo=lo, hi=hi,
                         mechanical="yes" if y in ("cpwer", "wder_benchmark") else "no"))
    out = pd.DataFrame(rows)

    sub = df[["der", "wder", "wer", "recording_id"]].dropna()
    d, lo, hi = cluster_bootstrap_ci(sub, diff, n_boot=n_boot)
    out.attrs["contrast"] = dict(estimate=d, lo=lo, hi=hi)
    return out


# --------------------------------------------------------------------------- #
# §6.3 component ranking (hazard 2)
# --------------------------------------------------------------------------- #

def _standardize(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        sd = out[c].std()
        out[c] = (out[c] - out[c].mean()) / sd if sd > 0 else 0.0
    return out


@dataclass
class ModelResult:
    outcome: str
    coefficients: pd.DataFrame
    n_obs: int
    n_groups: int
    formula: str
    converged: bool

    def __str__(self) -> str:
        head = (f"{self.outcome} ~ {self.formula}\n"
                f"  n = {self.n_obs:,} clips in {self.n_groups:,} recordings"
                f"{'' if self.converged else '   [DID NOT CONVERGE]'}")
        return head + "\n" + self.coefficients.round(4).to_string()


def component_model(
    df: pd.DataFrame,
    outcome: str = "wder",
    fixed: tuple[str, ...] = COMPONENTS,
    covariates: tuple[str, ...] = ("overlap_ratio", "num_speakers"),
    categorical: tuple[str, ...] = ("dataset_type",),
    interactions: tuple[str, ...] = (),
    group: str = "recording_id",
) -> ModelResult:
    """Mixed-effects model with a random intercept for ``recording_id`` (§4.6).

    Continuous predictors are standardized so coefficients are directly
    rankable — which is the whole point of §6.3, whose deliverable is an
    *ordering* of the three DER components by downstream effect, not their raw
    slopes in incommensurable units.

    Raises if ``der`` appears alongside its components: they sum to it exactly, so
    the design matrix is singular and any result would be an artifact of whatever
    the solver did with a rank-deficient matrix.

    The random intercept is what corrects the source paper's design. Their unit of
    analysis is the clip throughout and they never account for clips sharing a
    recording — with the top 10 recordings holding 17.1% of clips, that inflates
    their effective sample size substantially.
    """
    import statsmodels.formula.api as smf

    terms = list(fixed) + list(covariates)
    if "der" in terms and set(COMPONENTS) & set(terms):
        raise ValueError(
            "der and its components are collinear by construction "
            "(miss + false_alarm + confusion == der). Model the components alone."
        )

    need = terms + [outcome, group] + [c for c in categorical if c]
    d = df.dropna(subset=[c for c in need if c in df.columns]).copy()
    d = _standardize(d, [t for t in terms if t in d.columns])

    rhs = " + ".join(terms
                     + [f"C({c})" for c in categorical if c in d.columns]
                     + list(interactions))
    model = smf.mixedlm(f"{outcome} ~ {rhs}", d, groups=d[group])

    import warnings

    # The random-intercept variance sits near zero because 543 of 590 recordings
    # contribute exactly one clip (92%), leaving almost no within-recording
    # replication to estimate it from. lbfgs then inverts a singular matrix.
    # Try the robust optimizers before giving up — see `cluster_robust_model`,
    # which is the companion this weak identification makes necessary.
    res = None
    errors = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for method in ("lbfgs", "bfgs", "cg", "powell"):
            try:
                res = model.fit(method=method, maxiter=2000)
                break
            except Exception as exc:  # LinAlgError, and whatever else optimizers raise
                errors.append(f"{method}: {type(exc).__name__}")
    if res is None:
        raise RuntimeError(
            "mixed model failed under every optimizer (" + "; ".join(errors) + "). "
            "With 92% singleton recordings the random intercept is weakly "
            "identified — use cluster_robust_model() instead.")

    coef = pd.DataFrame({
        "coef": res.params, "se": res.bse, "z": res.tvalues, "p": res.pvalues,
        "ci_lo": res.conf_int()[0], "ci_hi": res.conf_int()[1],
    })
    coef = coef.drop(index=[i for i in coef.index if i.endswith("Var")], errors="ignore")

    return ModelResult(outcome=outcome, coefficients=coef, n_obs=int(res.nobs),
                       n_groups=d[group].nunique(), formula=rhs,
                       converged=bool(res.converged))


def cluster_robust_model(
    df: pd.DataFrame,
    outcome: str = "wder_excess",
    fixed: tuple[str, ...] = COMPONENTS,
    covariates: tuple[str, ...] = ("overlap_ratio", "num_speakers"),
    categorical: tuple[str, ...] = ("dataset_type",),
    interactions: tuple[str, ...] = (),
    group: str = "recording_id",
) -> ModelResult:
    """OLS with standard errors clustered on ``recording_id``.

    The companion to :func:`component_model`, and on this corpus the more
    defensible of the two.

    CLAUDE.md decision 5 requires mixed effects, on the correct reasoning that
    1,164 clips from 590 recordings makes independence false. But the data does
    not support a random intercept well: **543 of 590 recordings (92%) contribute
    exactly one clip**, so there is almost no within-recording replication to
    estimate a variance component from. The MLE lands on the boundary and the
    optimizer inverts a singular matrix — which is what the model failing *is*,
    not a numerical accident to be worked around.

    Cluster-robust OLS solves the same problem — non-independence within
    recordings — without estimating a variance component. It is consistent with
    singleton clusters, and it makes the same correction to standard errors that
    motivated decision 5 in the first place.

    Report both where the mixed model converges. Where it does not, this is the
    result, and the reason belongs in §4.6 rather than in a footnote: the source
    paper's design treats clips as independent, and the honest correction here is
    clustering, not a random intercept the data cannot identify.
    """
    import statsmodels.formula.api as smf

    terms = list(fixed) + list(covariates)
    if "der" in terms and set(COMPONENTS) & set(terms):
        raise ValueError(
            "der and its components are collinear by construction "
            "(miss + false_alarm + confusion == der). Model the components alone.")

    need = terms + [outcome, group] + [c for c in categorical if c]
    d = df.dropna(subset=[c for c in need if c in df.columns]).copy()
    d = _standardize(d, [t for t in terms if t in d.columns])

    rhs = " + ".join(terms
                     + [f"C({c})" for c in categorical if c in d.columns]
                     + list(interactions))
    res = smf.ols(f"{outcome} ~ {rhs}", data=d).fit(
        cov_type="cluster", cov_kwds={"groups": d[group]})

    coef = pd.DataFrame({
        "coef": res.params, "se": res.bse, "z": res.tvalues, "p": res.pvalues,
        "ci_lo": res.conf_int()[0], "ci_hi": res.conf_int()[1],
    })
    return ModelResult(outcome=outcome, coefficients=coef, n_obs=int(res.nobs),
                       n_groups=d[group].nunique(),
                       formula=rhs + "   [OLS, SE clustered on " + group + "]",
                       converged=True)


def rank_components(res: ModelResult) -> pd.DataFrame:
    """The §6.3 deliverable: the three components ordered by standardized effect."""
    rows = []
    for c in COMPONENTS:
        if c in res.coefficients.index:
            r = res.coefficients.loc[c]
            rows.append(dict(component=c, std_coef=r["coef"], se=r["se"],
                             ci_lo=r["ci_lo"], ci_hi=r["ci_hi"], p=r["p"]))
    out = pd.DataFrame(rows).sort_values("std_coef", key=abs, ascending=False)
    out["rank"] = range(1, len(out) + 1)
    return out.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Per-language / per-family (RQ5)
# --------------------------------------------------------------------------- #

def by_group_with_ci(
    df: pd.DataFrame,
    statistic,
    group: str = "language_family",
    min_recordings: int = 5,
    n_boot: int = 500,
) -> pd.DataFrame:
    """A statistic per group with clustered CIs, and an explicit underpowered flag.

    RQ5 is underpowered per language — Kashmiri is 20 clips — so claims are made
    at **language-family** level and the full 22-language table goes to
    supplementary. Groups below ``min_recordings`` are reported with the flag set
    rather than silently dropped: their absence would itself be a finding readers
    could not check.
    """
    rows = []
    for name, g in df.groupby(group, sort=True):
        n_rec = g.recording_id.nunique()
        point, lo, hi = cluster_bootstrap_ci(g, statistic, n_boot=n_boot)
        rows.append(dict(**{group: name}, n_clips=len(g), n_recordings=n_rec,
                         estimate=point, lo=lo, hi=hi,
                         underpowered=n_rec < min_recordings))
    return pd.DataFrame(rows).sort_values("estimate", ascending=False).reset_index(drop=True)
