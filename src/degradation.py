"""Predicting ASR degradation from diarization errors and conversation features.

Runs in `.venv-ml` (xgboost, shap), never in `.venv` — see CLAUDE.md on why
nothing new is installed beside the frozen inference stack.

Four rules shape this module. Each exists because breaking it yields a number
that looks better and means less:

1. **A recording never straddles train and test.** 1,164 clips come from 590
   recordings; clips of one recording share speakers, room and channel. Random
   K-fold would let the model recognise the *conversation* and report that as
   skill. Every split here is grouped on `recording_id`.

2. **Nothing is tuned.** Hyperparameters below were fixed before the first fit
   and are the same for every feature set. Tuning per feature set would need
   nested CV to stay honest, and on 590 groups the tuning noise would be as large
   as the differences being compared.

3. **Feature sets are compared, not just models.** The scientific content is in
   the rows of `FEATURE_SETS` — what DER alone explains, what its components
   add, what survives without a reference. A linear model is always fitted
   beside the boosted one: if they agree, the relationship is linear and the
   paper should say so rather than credit the trees.

4. **`d_wer` is a control.** Diarization's effect on WER is indistinguishable
   from zero at corpus level. Any feature set that "predicts" it well is
   predicting something other than diarization damage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import (
    average_precision_score, mean_absolute_error, r2_score, roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from constants import DATASET_TYPES
from features import CONTEXT, DIAR_ERROR, HYP_ONLY, REF_CONV
from stats import CI_LEVEL, N_BOOTSTRAP, cluster_bootstrap_ci
from uncertainty import UNCERTAINTY

#: Fixed before any model was fitted (rule 2).
N_FOLDS = 5
N_REPEATS = 5
CV_SEED = 20261007

GBM_PARAMS = dict(
    n_estimators=300, learning_rate=0.05, max_depth=3, min_child_weight=5,
    subsample=0.8, colsample_bytree=0.8, random_state=CV_SEED, n_jobs=4,
)
RIDGE_ALPHAS = np.logspace(-2, 3, 12)

#: Ordered from least to most information. The first four need the reference
#: diarization; `hyp_only` is the only one a deployed system could compute.
FEATURE_SETS: dict[str, list[str]] = {
    "der_only": ["der"],
    "components": ["miss", "false_alarm", "confusion"],
    "diar_error": DIAR_ERROR,
    "ref_conv": REF_CONV + CONTEXT,
    "full_reference": DIAR_ERROR + REF_CONV + CONTEXT,
    "hyp_only": HYP_ONLY + CONTEXT,
}
#: Added only once `data/clip_uncertainty.parquet` exists (the GPU re-run). Both
#: are reference-free; `hyp_uncertainty` against `hyp_only` is the test of
#: whether the diarizer's own uncertainty says anything its output does not.
UNCERTAINTY_SETS: dict[str, list[str]] = {
    "uncertainty_only": UNCERTAINTY,
    "hyp_uncertainty": HYP_ONLY + UNCERTAINTY + CONTEXT,
}
REFERENCE_FREE = {"hyp_only", *UNCERTAINTY_SETS}
NEEDS_REFERENCE = {name: name not in REFERENCE_FREE
                   for name in [*FEATURE_SETS, *UNCERTAINTY_SETS]}

LANGUAGE_FAMILIES = ["Indo-Aryan", "Dravidian", "Sino-Tibetan", "Austroasiatic"]
_LEVELS = {"dataset_type": DATASET_TYPES, "language_family": LANGUAGE_FAMILIES}


def design_matrix(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Numeric design matrix; categorical context becomes one-hot columns.

    Levels are fixed here rather than inferred from the frame, so a fold that
    happens to hold no Austroasiatic clip still produces the same columns.
    One-hot names are ``<column>=<level>`` so :func:`group_onehot` can fold their
    attributions back into one feature.
    """
    parts = []
    for c in columns:
        if c in _LEVELS:
            unknown = set(df[c].unique()) - set(_LEVELS[c])
            if unknown:
                raise ValueError(f"unexpected {c} levels: {sorted(unknown)}")
            for level in _LEVELS[c]:
                parts.append((df[c] == level).astype(float).rename(f"{c}={level}"))
        else:
            parts.append(df[c].astype(float))
    return pd.concat(parts, axis=1)


def group_onehot(values: pd.DataFrame) -> pd.DataFrame:
    """Sum per-level attribution columns back into one column per feature.

    SHAP values are additive, so the attribution of `dataset_type` is the sum
    over its indicator columns. Reporting the levels separately would rank a
    three-level factor below a continuous one for no better reason than the
    encoding.
    """
    base = [c.split("=")[0] for c in values.columns]
    return values.T.groupby(base, sort=False).sum().T


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #

def make_regressor(kind: str):
    if kind == "mean":
        return DummyRegressor(strategy="mean")
    if kind == "linear":
        return make_pipeline(StandardScaler(), RidgeCV(alphas=RIDGE_ALPHAS))
    if kind == "gbm":
        from xgboost import XGBRegressor
        return XGBRegressor(**GBM_PARAMS)
    raise ValueError(f"unknown regressor {kind!r}")


def make_classifier(kind: str):
    if kind == "prior":
        return DummyClassifier(strategy="prior")
    if kind == "linear":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    if kind == "gbm":
        from xgboost import XGBClassifier
        return XGBClassifier(**GBM_PARAMS)
    raise ValueError(f"unknown classifier {kind!r}")


# --------------------------------------------------------------------------- #
# Grouped cross-validation (rule 1)
# --------------------------------------------------------------------------- #

def grouped_folds(groups: np.ndarray, repeat: int):
    """Train/test index pairs for one repeat; no group appears on both sides."""
    cv = GroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=CV_SEED + repeat)
    return list(cv.split(np.zeros(len(groups)), groups=groups))


def out_of_fold(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, make,
                n_repeats: int = N_REPEATS) -> np.ndarray:
    """Out-of-fold predictions, shape ``(n_repeats, n_clips)``.

    Every clip is predicted exactly once per repeat, by a model that never saw
    its recording. Classifiers return the positive-class probability.
    """
    preds = np.full((n_repeats, len(y)), np.nan)
    for r in range(n_repeats):
        for train, test in grouped_folds(groups, r):
            model = make().fit(X.iloc[train], y[train])
            if hasattr(model, "predict_proba"):
                preds[r, test] = model.predict_proba(X.iloc[test])[:, 1]
            else:
                preds[r, test] = model.predict(X.iloc[test])
    return preds


def _spearman(y, p) -> float:
    # A constant prediction (the mean baseline) has no rank correlation to report.
    return float(sps.spearmanr(y, p)[0]) if np.std(p) > 0 else float("nan")


REGRESSION_METRICS = {"r2": r2_score, "mae": mean_absolute_error, "spearman": _spearman}
CLASSIFICATION_METRICS = {"auroc": roc_auc_score, "ap": average_precision_score}


def _r2_ci(df: pd.DataFrame, y: np.ndarray, pred: np.ndarray, metric, n_boot: int):
    """Cluster-bootstrap CI for a metric of the repeat-averaged OOF prediction."""
    frame = pd.DataFrame({"recording_id": df.recording_id.to_numpy(), "y": y, "p": pred})

    def stat(d: pd.DataFrame) -> float:
        if d.y.nunique() < 2:
            return float("nan")
        return float(metric(d.y.to_numpy(), d.p.to_numpy()))

    return cluster_bootstrap_ci(frame, stat, n_boot=n_boot)


def evaluate(df: pd.DataFrame, target: str, task: str = "regression",
             feature_sets: dict[str, list[str]] | None = None,
             n_boot: int = N_BOOTSTRAP) -> tuple[pd.DataFrame, dict]:
    """Every feature set x every model for one target, under grouped CV.

    Returns the metric table and ``{(feature_set, model): repeat-averaged OOF}``.
    Metrics are means over repeats; ``*_sd`` is the spread *between repeats*
    (split noise), while the CI on the headline metric resamples recordings
    (sampling noise). They answer different questions and both are reported.
    """
    feature_sets = feature_sets or FEATURE_SETS
    if task == "regression":
        kinds, make, metrics, head = ("mean", "linear", "gbm"), make_regressor, REGRESSION_METRICS, "r2"
        y = df[target].to_numpy(dtype=float)
    else:
        kinds, make, metrics, head = ("prior", "linear", "gbm"), make_classifier, CLASSIFICATION_METRICS, "auroc"
        y = df[target].to_numpy(dtype=int)
    groups = df.recording_id.to_numpy()

    rows, oof = [], {}
    for name, cols in feature_sets.items():
        X = design_matrix(df, cols)
        for kind in kinds:
            if kind in ("mean", "prior") and name != next(iter(feature_sets)):
                continue  # the no-feature baseline is the same for every set
            preds = out_of_fold(X, y, groups, lambda k=kind: make(k))
            row = {"target": target, "feature_set": "none" if kind in ("mean", "prior") else name,
                   "model": kind, "n_features": 0 if kind in ("mean", "prior") else X.shape[1],
                   "needs_reference": NEEDS_REFERENCE.get(name, True)}
            for m, fn in metrics.items():
                vals = [fn(y, p) for p in preds]
                row[m], row[f"{m}_sd"] = float(np.mean(vals)), float(np.std(vals))
            avg = preds.mean(axis=0)
            _, row[f"{head}_lo"], row[f"{head}_hi"] = _r2_ci(df, y, avg, metrics[head], n_boot)
            rows.append(row)
            oof[(row["feature_set"], kind)] = avg
    return pd.DataFrame(rows), oof


def compare_r2(df: pd.DataFrame, y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray,
               n_boot: int = N_BOOTSTRAP) -> tuple[float, float, float]:
    """Paired ΔR² (a − b) with a recording-clustered CI.

    Two feature sets scored on the same clips have correlated errors, so their
    separate CIs overlap far more than the difference warrants. Resampling the
    *pair* is what tests whether one set adds anything to the other.
    """
    frame = pd.DataFrame({"recording_id": df.recording_id.to_numpy(),
                          "y": y, "a": pred_a, "b": pred_b})

    def stat(d: pd.DataFrame) -> float:
        return float(r2_score(d.y, d.a) - r2_score(d.y, d.b))

    return cluster_bootstrap_ci(frame, stat, n_boot=n_boot)


def by_group_metrics(df: pd.DataFrame, y: np.ndarray, pred: np.ndarray, by: str) -> pd.DataFrame:
    """Out-of-fold accuracy within each level of ``by`` (condition, family, ...).

    R² here is against the *group's own* mean, so it asks whether the model ranks
    clips inside far-field, not whether it knows far-field is worse. `bias` is
    mean(prediction - truth): a model can rank a group well and still be
    systematically off for it.
    """
    rows = []
    for level, idx in df.groupby(by, sort=True).indices.items():
        yt, yp = y[idx], pred[idx]
        rows.append({
            "by": by, "level": level, "n_clips": len(idx),
            "n_recordings": df.recording_id.iloc[idx].nunique(),
            "r2": float(r2_score(yt, yp)) if len(idx) > 1 and np.std(yt) > 0 else float("nan"),
            "mae": float(mean_absolute_error(yt, yp)),
            "bias": float(np.mean(yp - yt)),
        })
    return pd.DataFrame(rows)


def leave_one_out(df: pd.DataFrame, target: str, columns: list[str], by: str,
                  kind: str = "gbm") -> np.ndarray:
    """Predict each level of ``by`` from a model trained on all the others.

    Grouped CV still trains on *other recordings of the same language*. Holding
    a whole language (or condition) out is the harder and more honest question
    for a multilingual claim: does what was learned transfer to speech the model
    has never seen any of?
    """
    X = design_matrix(df, columns)
    y = df[target].to_numpy(dtype=float)
    levels = df[by].to_numpy()
    pred = np.full(len(df), np.nan)
    for level in pd.unique(levels):
        test = levels == level
        pred[test] = make_regressor(kind).fit(X[~test], y[~test]).predict(X[test])
    return pred


TRIAGE_BUDGETS = [0.10, 0.20, 0.30]


def triage(df: pd.DataFrame, pred: np.ndarray, target: str = "d_cpwer") -> pd.DataFrame:
    """If the riskiest clips are sent for review, how much damage is caught?

    The practical form of the prediction result. *Damage* is the number of
    speaker-attributed word errors diarization added to a clip (excess over
    oracle, floored at zero); *budget* is the share of the corpus's words
    reviewed, since review effort scales with length, not with clip count.

    `random` reviews in arbitrary order and catches damage in proportion to the
    budget. `oracle` knows each clip's true degradation rate and is the ceiling
    for any ranking. A predictor's value is where it sits between the two.
    """
    words = df.cp_length.to_numpy(dtype=float)
    damage = np.clip(df[target].to_numpy(), 0.0, None) * words

    def curve(score: np.ndarray) -> list[float]:
        order = np.argsort(-score, kind="stable")
        spent = np.cumsum(words[order]) / words.sum()
        found = np.cumsum(damage[order]) / damage.sum()
        return [float(np.interp(b, spent, found)) for b in TRIAGE_BUDGETS]

    got, best = curve(np.asarray(pred, dtype=float)), curve(df[target].to_numpy())
    return pd.DataFrame({
        "budget_words": TRIAGE_BUDGETS, "damage_caught": got, "random": TRIAGE_BUDGETS,
        "oracle": best,
        # 0 = no better than random, 1 = as good as knowing the answer.
        "share_of_possible_gain": [(g - b) / (o - b) for g, b, o in
                                   zip(got, TRIAGE_BUDGETS, best)],
    })


# --------------------------------------------------------------------------- #
# Explanation
# --------------------------------------------------------------------------- #

def shap_out_of_fold(df: pd.DataFrame, target: str, columns: list[str]) -> pd.DataFrame:
    """SHAP values for every clip, each from a model that never saw its recording.

    Explaining a model on its own training clips describes what it memorised.
    Out-of-fold attributions describe what it learned that transfers, which is
    the only reading that supports "why did this recording degrade".

    One row per clip, one column per feature (context levels summed), plus
    ``base`` — the fold's expected value — so ``base + row sum`` reproduces the
    out-of-fold prediction.
    """
    import shap

    X = design_matrix(df, columns)
    y = df[target].to_numpy(dtype=float)
    values = np.zeros(X.shape)
    base = np.zeros(len(X))
    for train, test in grouped_folds(df.recording_id.to_numpy(), 0):
        model = make_regressor("gbm").fit(X.iloc[train], y[train])
        explainer = shap.TreeExplainer(model)
        values[test] = explainer.shap_values(X.iloc[test])
        base[test] = float(np.ravel(explainer.expected_value)[0])
    out = group_onehot(pd.DataFrame(values, columns=X.columns, index=df.index))
    out.insert(0, "base", base)
    out.insert(0, "sample_id", df.sample_id.to_numpy())
    return out


def shap_ranking(shap_values: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """Global importance: mean |SHAP| per feature, its share, and its direction.

    Mean |SHAP| has no sign, and mean SHAP is ~0 by construction, so direction is
    reported as the rank correlation between a feature's value and its own
    attribution: +1 means more of the feature always pushes the prediction up.
    Undefined for categorical context, which has no order.
    """
    v = shap_values.drop(columns=["sample_id", "base"])
    mean_abs = v.abs().mean().sort_values(ascending=False)
    direction = []
    for f in mean_abs.index:
        numeric = f in df.columns and pd.api.types.is_numeric_dtype(df[f])
        direction.append(float(sps.spearmanr(df[f], v[f])[0])
                         if numeric and v[f].std() > 0 else float("nan"))
    return pd.DataFrame({
        "feature": mean_abs.index,
        "mean_abs_shap": mean_abs.to_numpy(),
        "share": (mean_abs / mean_abs.sum()).to_numpy(),
        "direction": direction,
    })


__all__ = [
    "CI_LEVEL", "FEATURE_SETS", "UNCERTAINTY_SETS", "GBM_PARAMS", "N_FOLDS", "N_REPEATS", "compare_r2",
    "by_group_metrics", "design_matrix", "evaluate", "leave_one_out", "group_onehot", "grouped_folds", "out_of_fold",
    "shap_out_of_fold", "shap_ranking", "triage",
]
