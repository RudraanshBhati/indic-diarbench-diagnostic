"""Rule-defined failure profiles, and predicting them without a reference.

Clustering the error profile does not give stable groups (`regimes.robustness`):
the profile is a continuum. This module does the other thing the outline asks
for, honestly labelled: it **defines** a small number of profiles from what the
component analysis established, and asks whether a system could tell which one
a recording is in from its own output.

The profiles are a description, not a discovery. Two rules, both fixed in this
file before any profile's cost or predictability was computed:

1. ``CONFUSION_FLOOR``: below it, speaker confusion does no measurable damage.
   The value comes from the dose-response curve on this same corpus
   (`reports/profile_dose_response.csv`, flat to ~4% and linear above), so it is
   data-derived; :func:`hinge_knot` re-estimates it and puts an interval on it.
2. Above the floor, a clip is named after its largest DER component.

Everything is pure numpy / pandas / sklearn / xgboost and runs in `.venv-ml`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score

from degradation import N_REPEATS, design_matrix, grouped_folds, make_classifier
from stats import N_BOOTSTRAP, cluster_bootstrap_ci

#: Share of reference speech time. See rule 1 in the module docstring.
CONFUSION_FLOOR = 0.04
COMPONENTS = ["miss", "false_alarm", "confusion"]
LOW = "low_confusion"
PROFILES = [LOW, "confusion_led", "miss_led", "false_alarm_led"]
#: A profile holding fewer clips than this share is too small to model on its
#: own. For the classifier its clips take the name of their largest *remaining*
#: component; the profile is still reported in `describe`.
MIN_SHARE = 0.05
#: Candidate knots for the hinge fit, in the same unit as the components.
KNOT_GRID = np.round(np.arange(0.0, 0.1501, 0.005), 3)


def assign(df: pd.DataFrame) -> pd.Series:
    """Profile of every clip, by the two rules above."""
    led = df[COMPONENTS].to_numpy().argmax(axis=1)
    names = np.array(["miss_led", "false_alarm_led", "confusion_led"])[led]
    return pd.Series(np.where(df.confusion < CONFUSION_FLOOR, LOW, names),
                     index=df.index, name="profile")


def _hinge_sse(x: np.ndarray, y: np.ndarray, knot: float) -> float:
    design = np.column_stack([np.ones_like(x), np.maximum(x - knot, 0.0)])
    resid = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
    return float(resid @ resid)


def hinge_knot(df: pd.DataFrame, target: str = "d_cpwer",
               n_boot: int = N_BOOTSTRAP) -> tuple[float, float, float]:
    """Where degradation starts to rise with confusion: ``(knot, lo, hi)``.

    Fits ``target = a + b * max(confusion - knot, 0)`` for every knot on
    `KNOT_GRID` and keeps the best. The interval resamples recordings. This is
    the check on `CONFUSION_FLOOR`: the constant is only defensible if it sits
    inside this interval.
    """
    def best(d: pd.DataFrame) -> float:
        x, y = d.confusion.to_numpy(float), d[target].to_numpy(float)
        return float(KNOT_GRID[int(np.argmin([_hinge_sse(x, y, k) for k in KNOT_GRID]))])

    return cluster_bootstrap_ci(df, best, n_boot=n_boot)


def describe(df: pd.DataFrame, target: str = "d_cpwer") -> pd.DataFrame:
    """One row per profile: size, error rates, cost, and where it occurs.

    ``damage_share`` is the profile's share of all diarization-induced cpWER
    word errors (degradation times the cpWER denominator), the same unit the
    triage analysis uses, so a profile with many short clips is not overcounted.
    """
    profile = assign(df)
    excess = df[target] * df.cp_length
    rows = []
    for name in PROFILES:
        d = df[profile == name]
        if d.empty:
            continue
        row = {"profile": name, "n_clips": len(d), "n_recordings": d.recording_id.nunique(),
               "clip_share": len(d) / len(df),
               **{c: float(d[c].mean()) for c in COMPONENTS},
               "overlap_ratio": float(d.overlap_ratio.mean()),
               "num_speakers": float(d.num_speakers.mean()),
               "degradation": float(d[target].mean()),
               "severe_share": float((d[target] >= 0.10).mean()),
               "damage_share": float(excess[d.index].sum() / excess.sum())}
        for cond, share in d.dataset_type.value_counts(normalize=True).items():
            row[f"share_{cond.lower().replace(' ', '_')}"] = float(share)
        rows.append(row)
    return pd.DataFrame(rows).fillna(0.0)


def modelling_labels(df: pd.DataFrame) -> pd.Series:
    """Profiles as the classifier sees them: tiny ones folded into a neighbour.

    The first version of this rule kept a tiny profile as a class of its own
    (19 false-alarm-led clips, 1.6%); no model recalled any of them, and a
    four-way balanced accuracy with one unlearnable class says little. Changed
    after seeing that, so both numbers are worth quoting if either is.
    """
    profile = assign(df)
    share = profile.value_counts(normalize=True)
    small = [p for p in share.index if p != LOW and share[p] < MIN_SHARE]
    kept = [c for c in COMPONENTS if f"{c}_led" not in small]
    fallback = pd.Series(np.array(kept)[df[kept].to_numpy().argmax(axis=1)], index=df.index) + "_led"
    return profile.where(~profile.isin(small), fallback)


def classify_out_of_fold(df: pd.DataFrame, labels: pd.Series, columns: list[str],
                         kind: str = "gbm", n_repeats: int = N_REPEATS) -> np.ndarray:
    """Out-of-fold class probabilities, shape ``(n_clips, n_classes)``, repeat-averaged.

    Same grouped folds as every other model here: no recording is on both sides.
    Classes are in sorted order of ``labels.unique()``.
    """
    classes = sorted(labels.unique())
    y = labels.map({c: i for i, c in enumerate(classes)}).to_numpy()
    X = design_matrix(df, columns) if columns else pd.DataFrame(np.zeros((len(df), 1)))
    groups = df.recording_id.to_numpy()
    proba = np.zeros((len(df), len(classes)))
    for r in range(n_repeats):
        for train, test in grouped_folds(groups, r):
            model = make_classifier(kind if columns else "prior").fit(X.iloc[train], y[train])
            # A fold can lack a rare class; place its columns where they belong.
            proba[np.ix_(test, model.classes_)] += model.predict_proba(X.iloc[test])
    return proba / n_repeats


def classification_scores(df: pd.DataFrame, labels: pd.Series, proba: np.ndarray,
                          n_boot: int = N_BOOTSTRAP) -> dict[str, float]:
    """Accuracy, balanced accuracy (with a recording-level interval) and macro-F1."""
    classes = sorted(labels.unique())
    frame = pd.DataFrame({"recording_id": df.recording_id.to_numpy(),
                          "y": labels.to_numpy(),
                          "p": np.array(classes)[proba.argmax(axis=1)]})
    bal, lo, hi = cluster_bootstrap_ci(
        frame, lambda d: float(balanced_accuracy_score(d.y, d.p)), n_boot=n_boot)
    return {"accuracy": float((frame.y == frame.p).mean()),
            "balanced_accuracy": bal, "balanced_accuracy_lo": lo, "balanced_accuracy_hi": hi,
            "macro_f1": float(f1_score(frame.y, frame.p, average="macro"))}


def confusion_table(labels: pd.Series, proba: np.ndarray) -> pd.DataFrame:
    """Rows are true profiles, columns predicted; cells are shares of the row."""
    classes = sorted(labels.unique())
    pred = pd.Series(np.array(classes)[proba.argmax(axis=1)], index=labels.index, name="predicted")
    table = pd.crosstab(labels.rename("true"), pred, normalize="index")
    return table.reindex(index=classes, columns=classes, fill_value=0.0)
