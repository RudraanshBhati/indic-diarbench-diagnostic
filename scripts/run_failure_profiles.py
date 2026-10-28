"""Rule-defined failure profiles and their reference-free prediction -> `reports/failure_profiles_*.csv`.

    .venv-ml/Scripts/python.exe scripts/run_failure_profiles.py
    .venv-ml/Scripts/python.exe scripts/run_failure_profiles.py --quick   # smoke run

Runs in `.venv-ml`. Requires `data/clip_features.parquet` and
`data/clip_uncertainty.parquet`. CPU-only, a few minutes; `--quick` cuts the
bootstrap draws and is never for numbers to quote.

Three questions, in order:

1. Is the confusion floor that defines the profiles where the data puts it?
2. What do the profiles look like, and how much of the damage does each hold?
3. Without a reference, can a system tell (a) how much of each error it made,
   (b) whether it is above the confusion floor, (c) which profile it is in?

Writes:
    reports/failure_profiles_floor.csv        hinge knot and its interval
    reports/failure_profiles_summary.csv      one row per profile
    reports/failure_profiles_components.csv   reference-free regression of each component
    reports/failure_profiles_transfer.csv     the same, on a held-out language / condition
    reports/failure_profiles_via_components.csv  damage from estimated components vs directly
    reports/failure_profiles_flag.csv         detecting confusion above the floor
    reports/failure_profiles_classifier.csv   profile classification by feature set
    reports/failure_profiles_confusion.csv    true vs predicted profile, best reference-free set
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd  # noqa: E402
from sklearn.metrics import r2_score  # noqa: E402

import profiles  # noqa: E402
from constants import DATA_DIR, REPO_ROOT  # noqa: E402
from degradation import FEATURE_SETS, UNCERTAINTY_SETS, evaluate, leave_one_out  # noqa: E402
from features import CONTEXT  # noqa: E402
from stats import N_BOOTSTRAP  # noqa: E402
from uncertainty import UNCERTAINTY  # noqa: E402

REPORTS = REPO_ROOT / "reports"

#: Reference-free sets only, least to most information. `context` is the floor
#: that matters here: knowing the room and the language family and nothing else.
SETS = {"context": CONTEXT, "hyp_only": FEATURE_SETS["hyp_only"], **UNCERTAINTY_SETS}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    n_boot = 200 if args.quick else N_BOOTSTRAP

    df = pd.read_parquet(DATA_DIR / "clip_features.parquet")
    df = df.merge(pd.read_parquet(DATA_DIR / "clip_uncertainty.parquet")[["sample_id", *UNCERTAINTY]],
                  on="sample_id", how="left", validate="one_to_one")
    if df[UNCERTAINTY].isna().any(axis=None):
        raise SystemExit("clips lack uncertainty features — rebuild data/clip_uncertainty.parquet")
    REPORTS.mkdir(exist_ok=True)

    # --- 1. the floor ------------------------------------------------------ #
    rows = []
    for target in ("d_cpwer", "d_wder"):
        knot, lo, hi = profiles.hinge_knot(df, target, n_boot=n_boot)
        rows.append({"target": target, "knot": knot, "lo": lo, "hi": hi,
                     "floor_used": profiles.CONFUSION_FLOOR,
                     "floor_inside_interval": lo <= profiles.CONFUSION_FLOOR <= hi})
        print(f"hinge knot, {target}: {100 * knot:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]"
              f"   (floor used: {100 * profiles.CONFUSION_FLOOR:.0f}%)")
    pd.DataFrame(rows).to_csv(REPORTS / "failure_profiles_floor.csv", index=False)

    # --- 2. the profiles --------------------------------------------------- #
    profile = profiles.assign(df)
    summary = profiles.describe(df)
    summary.to_csv(REPORTS / "failure_profiles_summary.csv", index=False)
    print("\n" + summary[["profile", "n_clips", "n_recordings", "miss", "false_alarm", "confusion",
                          "degradation", "severe_share", "damage_share"]].round(3).to_string(index=False))

    # --- 3a. each component, reference-free --------------------------------- #
    parts, held = [], []
    for comp in profiles.COMPONENTS:
        table, oof = evaluate(df, comp, feature_sets=SETS, n_boot=n_boot)
        parts.append(table)
        df[f"{comp}_hat"] = oof[("hyp_uncertainty", "gbm")]
        y = df[comp].to_numpy(float)
        for name in ("hyp_only", "hyp_uncertainty"):
            for by in ("language", "dataset_type"):
                held.append({"component": comp, "feature_set": name, "held_out": by,
                             "r2_held_out": float(r2_score(y, leave_one_out(df, comp, SETS[name], by)))})
    components = pd.concat(parts, ignore_index=True)
    components.to_csv(REPORTS / "failure_profiles_components.csv", index=False)
    pd.DataFrame(held).to_csv(REPORTS / "failure_profiles_transfer.csv", index=False)
    print("\nreference-free R² per component (gbm / linear):")
    for comp in profiles.COMPONENTS:
        for name in SETS:
            sel = components[(components.target == comp) & (components.feature_set == name)]
            g, lin = sel[sel.model == "gbm"].iloc[0], sel[sel.model == "linear"].iloc[0]
            print(f"  {comp:12s} {name:18s} {g.r2:.2f} [{g.r2_lo:.2f}, {g.r2_hi:.2f}]   linear {lin.r2:.2f}")
    print(pd.DataFrame(held).pivot_table(index=["component", "feature_set"], columns="held_out",
                                         values="r2_held_out").round(2).to_string())

    # Does routing through the components beat predicting the damage directly?
    # Stacked: the component estimates are out-of-fold, but each was made by a
    # model that saw the other folds' clips, so read this as approximate.
    hats = [f"{c}_hat" for c in profiles.COMPONENTS]
    via, _ = evaluate(df, "d_cpwer", n_boot=n_boot, feature_sets={
        "confusion_hat": ["confusion_hat"], "components_hat": hats,
        "hyp_uncertainty": SETS["hyp_uncertainty"]})
    via.to_csv(REPORTS / "failure_profiles_via_components.csv", index=False)
    print("\nd_cpwer from estimated components vs directly:")
    print(via[via.model != "mean"][["feature_set", "model", "r2", "r2_lo", "r2_hi"]]
          .round(3).to_string(index=False))

    # --- 3b. above the floor? ------------------------------------------------ #
    df["above_floor"] = (df.confusion >= profiles.CONFUSION_FLOOR).astype(int)
    flag, _ = evaluate(df, "above_floor", task="classification", feature_sets=SETS, n_boot=n_boot)
    flag.to_csv(REPORTS / "failure_profiles_flag.csv", index=False)
    print(f"\nconfusion above the floor: {df.above_floor.mean():.1%} of clips. AUROC:")
    print(flag[["feature_set", "model", "auroc", "auroc_lo", "auroc_hi", "ap"]].round(3).to_string(index=False))

    # --- 3c. which profile? -------------------------------------------------- #
    labels = profiles.modelling_labels(df)
    print("\nclasses modelled:", labels.value_counts().to_dict())
    rows, best = [], None
    for name, cols in {"prior": [], **SETS}.items():
        proba = profiles.classify_out_of_fold(df, labels, cols)
        scores = profiles.classification_scores(df, labels, proba, n_boot=n_boot)
        rows.append({"feature_set": name, **scores})
        if name == "hyp_uncertainty":
            best = proba
    clf = pd.DataFrame(rows)
    clf.to_csv(REPORTS / "failure_profiles_classifier.csv", index=False)
    print(clf.round(3).to_string(index=False))
    table = profiles.confusion_table(labels, best)
    table.to_csv(REPORTS / "failure_profiles_confusion.csv")
    print("\ntrue (rows) vs predicted (columns), hyp_uncertainty:\n" + table.round(2).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
