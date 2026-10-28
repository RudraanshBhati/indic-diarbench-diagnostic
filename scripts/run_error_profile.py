"""Continuous error-profile analysis -> `reports/profile_*.csv`.

    .venv-ml/Scripts/python.exe scripts/run_error_profile.py

CPU-only, a couple of minutes. Requires `data/clip_features.parquet`, and
`reports/regimes_selection.csv` / `reports/regimes_robustness.csv` from
`scripts/run_degradation.py` for the continuum table.

This is the analysis that stands in for discrete failure regimes — see
`src/error_profile.py` for why.

Writes:
    reports/profile_axes.csv           principal axes of the error profile
    reports/profile_marginal_costs.csv degradation per point of each component
    reports/profile_dose_response.csv  binned curves, three components x targets
    reports/profile_confusion_by.csv   the confusion cost inside overlap / speaker bins
    reports/profile_continuum.csv      why this is a continuum, in three numbers
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd  # noqa: E402

import error_profile as ep  # noqa: E402
from constants import DATA_DIR, OVERLAP_BIN_LABELS, REPO_ROOT  # noqa: E402
from stats import COMPONENTS  # noqa: E402

REPORTS = REPO_ROOT / "reports"


def show(title: str, frame: pd.DataFrame) -> None:
    print(f"\n=== {title} ===")
    print(frame.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="few bootstrap draws; smoke test only")
    args = ap.parse_args()
    n_boot = 100 if args.quick else 2000

    df = pd.read_parquet(DATA_DIR / "clip_features.parquet")
    meta = pd.read_parquet(DATA_DIR / "clip_meta.parquet",
                           columns=["sample_id", "overlap_bin", "speaker_bin"])
    df = df.merge(meta, on="sample_id", validate="one_to_one")
    df["overlap_bin"] = pd.Categorical(df.overlap_bin, OVERLAP_BIN_LABELS, ordered=True)
    print(f"{len(df)} clips / {df.recording_id.nunique()} recordings")

    axes = ep.principal_axes(df)
    axes.to_csv(REPORTS / "profile_axes.csv", index=False)
    show("principal axes of the error profile", axes)

    costs = ep.marginal_costs(df, n_boot)
    costs.to_csv(REPORTS / "profile_marginal_costs.csv", index=False)
    show("points of degradation per point of error (other two held fixed)", costs)

    dose = pd.concat([ep.dose_response(df, c, t, n_boot // 2)
                      for t in ("d_cpwer", "d_wder") for c in COMPONENTS], ignore_index=True)
    dose.to_csv(REPORTS / "profile_dose_response.csv", index=False)
    show("dose-response, d_cpwer (percentage points)",
         dose[dose.target == "d_cpwer"].drop(columns=["target", "bin_low", "bin_high"]))

    by = pd.concat([ep.confusion_cost_by(df, "overlap_bin", n_boot=n_boot // 2),
                    ep.confusion_cost_by(df, "speaker_bin", n_boot=n_boot // 2),
                    ep.confusion_cost_by(df, "dataset_type", n_boot=n_boot // 2)],
                   ignore_index=True)
    by.to_csv(REPORTS / "profile_confusion_by.csv", index=False)
    show("cost of a point of confusion (cpWER points) inside pre-defined bins", by)

    sel, rob = REPORTS / "regimes_selection.csv", REPORTS / "regimes_robustness.csv"
    if sel.exists() and rob.exists():
        cont = ep.continuum_evidence(pd.read_csv(sel), pd.read_csv(rob))
        cont.to_csv(REPORTS / "profile_continuum.csv", index=False)
        show("is the profile a continuum", cont)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
