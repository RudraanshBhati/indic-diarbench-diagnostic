"""Do the findings survive a different diarizer? -> `reports/second_diarizer_*.csv`.

    .venv-ml/Scripts/python.exe scripts/run_second_diarizer.py --system diarizen

CPU-only. Requires `data/clip_features.parquet` (pyannote, the baseline) and
`data/clip_features_<system>.parquet`, plus the matching `clip_scores` files.
Everything is restricted to the clips the second system has run on.

Three tests, in increasing order of strictness:

1. **Same cost per point of error?** The marginal-cost fit from
   `error_profile`, on the same clips, once per diarizer.

2. **Does a model trained on one diarizer predict the other's damage?** The
   predictor is fitted on pyannote clips from *other recordings entirely* and
   asked for the second diarizer's degradation. Nothing about the second system,
   and nothing about these recordings, was seen in training. If this works, what
   was learned is a property of diarization errors, not of pyannote's.

3. **Within a clip, does the change in error explain the change in damage?**
   Same audio, same recognizer, same reference, two diarizers: every property of
   the conversation cancels in the difference. Regressing the difference in
   degradation on the differences in the three components is the cleanest
   estimate available of what a point of each error costs, because nothing about
   the clip can confound it.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import mean_absolute_error, r2_score  # noqa: E402

import error_profile as ep  # noqa: E402
from constants import DATA_DIR, REPO_ROOT  # noqa: E402
from degradation import FEATURE_SETS, design_matrix, grouped_folds, make_regressor  # noqa: E402
from stats import COMPONENTS, cluster_bootstrap_ci, pooled  # noqa: E402

REPORTS = REPO_ROOT / "reports"
TRANSFER_SETS = ("der_only", "components", "full_reference", "hyp_only")
TARGETS = ("d_cpwer", "d_wder", "d_wer")


def show(title: str, frame: pd.DataFrame) -> None:
    print(f"\n=== {title} ===")
    print(frame.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def system_summary(ids: set[str], system: str) -> pd.DataFrame:
    """Pooled error rates of both diarizers and the oracle on the shared clips."""
    rows = []
    for label, name in (("pyannote 3.1 (baseline)", "clip_scores.parquet"),
                        (system, f"clip_scores_{system}.parquet"),
                        ("oracle diarization", "clip_scores_oracle.parquet")):
        d = pd.read_parquet(DATA_DIR / name)
        rows.append({"diarizer": label, **pooled(d[d.sample_id.isin(ids)])})
    return pd.DataFrame(rows)


def transfer(train: pd.DataFrame, tests: dict[str, pd.DataFrame], n_boot: int) -> pd.DataFrame:
    """Fit on `train` (pyannote, disjoint recordings); score on each test frame."""
    rows = []
    for target in TARGETS:
        for name in TRANSFER_SETS:
            cols = FEATURE_SETS[name]
            for kind in ("linear", "gbm"):
                model = make_regressor(kind).fit(
                    design_matrix(train, cols), train[target].to_numpy())
                for label, test in tests.items():
                    y = test[target].to_numpy()
                    pred = model.predict(design_matrix(test, cols))
                    frame = pd.DataFrame({"recording_id": test.recording_id.to_numpy(),
                                          "y": y, "p": pred})
                    r2, lo, hi = cluster_bootstrap_ci(
                        frame, lambda d: float(r2_score(d.y, d.p)), n_boot=n_boot)
                    rows.append({"target": target, "feature_set": name, "model": kind,
                                 "tested_on": label, "n_clips": len(test),
                                 "r2": r2, "r2_lo": lo, "r2_hi": hi,
                                 "mae": float(mean_absolute_error(y, pred)),
                                 "bias": float(np.mean(pred - y))})
    return pd.DataFrame(rows)


def transfer_crossfit(base: pd.DataFrame, tests: dict[str, pd.DataFrame], n_boot: int) -> pd.DataFrame:
    """`transfer` when the second system covers every recording.

    There is then no disjoint pool to train on, so the recordings are split
    into grouped folds: each fold's clips, from both diarizers, are predicted by
    a model fitted on pyannote clips of the *other* folds' recordings. Same
    question as `transfer`, and nothing about a tested recording is ever seen
    in training. One repeat of the corpus-wide fold scheme.
    """
    groups = base.recording_id.to_numpy()
    rows = []
    for target in TARGETS:
        for name in TRANSFER_SETS:
            cols = FEATURE_SETS[name]
            for kind in ("linear", "gbm"):
                preds = {label: pd.Series(np.nan, index=t.sample_id) for label, t in tests.items()}
                for tr_idx, te_idx in grouped_folds(groups, 0):
                    train = base.iloc[tr_idx]
                    held = set(base.recording_id.iloc[te_idx])
                    model = make_regressor(kind).fit(design_matrix(train, cols),
                                                     train[target].to_numpy())
                    for label, test in tests.items():
                        part = test[test.recording_id.isin(held)]
                        preds[label][part.sample_id] = model.predict(design_matrix(part, cols))
                for label, test in tests.items():
                    y, pred = test[target].to_numpy(), preds[label][test.sample_id].to_numpy()
                    frame = pd.DataFrame({"recording_id": test.recording_id.to_numpy(),
                                          "y": y, "p": pred})
                    r2, lo, hi = cluster_bootstrap_ci(
                        frame, lambda d: float(r2_score(d.y, d.p)), n_boot=n_boot)
                    rows.append({"target": target, "feature_set": name, "model": kind,
                                 "tested_on": label, "n_clips": len(test),
                                 "r2": r2, "r2_lo": lo, "r2_hi": hi,
                                 "mae": float(mean_absolute_error(y, pred)),
                                 "bias": float(np.mean(pred - y))})
    return pd.DataFrame(rows)


def paired_differences(a: pd.DataFrame, b: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    """Within-clip slopes: Δdegradation on Δ(miss, false alarm, confusion)."""
    a, b = a.set_index("sample_id"), b.set_index("sample_id")
    ids = a.index.intersection(b.index)
    diff = pd.DataFrame({c: b.loc[ids, c] - a.loc[ids, c]
                         for c in (*COMPONENTS, *TARGETS)})
    diff["recording_id"] = a.loc[ids, "recording_id"]
    diff = diff.reset_index(drop=True)
    rows = []
    for target in TARGETS:
        for j, c in enumerate(COMPONENTS):
            est, lo, hi = cluster_bootstrap_ci(
                diff, lambda d, t=target, j=j: float(ep._slopes(d, t)[j]), n_boot=n_boot)
            rows.append({"target": target, "component": c, "cost_per_point": est,
                         "lo": lo, "hi": hi, "excludes_zero": bool(lo > 0 or hi < 0),
                         "sd_of_difference": 100 * float(diff[c].std())})
    out = pd.DataFrame(rows)
    out.attrs["n"] = len(diff)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="diarizen")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    n_boot = 200 if args.quick else 2000

    base = pd.read_parquet(DATA_DIR / "clip_features.parquet")
    other = pd.read_parquet(DATA_DIR / f"clip_features_{args.system}.parquet")
    ids = set(base.sample_id) & set(other.sample_id)
    base_shared = base[base.sample_id.isin(ids)].reset_index(drop=True)
    other = other[other.sample_id.isin(ids)].reset_index(drop=True)
    held = set(base_shared.recording_id)
    train = base[~base.recording_id.isin(held)].reset_index(drop=True)
    langs = ", ".join(sorted(other.language.unique()))
    print(f"{len(ids)} shared clips / {len(held)} recordings ({langs}); "
          f"training pool {len(train)} pyannote clips from other recordings")
    tag = args.system

    summary = system_summary(ids, args.system)
    summary.to_csv(REPORTS / f"second_diarizer_{tag}_summary.csv", index=False)
    show("pooled scores on the shared clips (%)", summary)

    costs = pd.concat([
        ep.marginal_costs(base_shared, n_boot).assign(diarizer="pyannote 3.1"),
        ep.marginal_costs(other, n_boot).assign(diarizer=args.system),
        ep.marginal_costs(base, n_boot).assign(diarizer="pyannote 3.1, whole corpus"),
    ], ignore_index=True)
    costs.to_csv(REPORTS / f"second_diarizer_{tag}_costs.csv", index=False)
    show("cost per point of error, per diarizer",
         costs[costs.target != "d_wer"][["diarizer", "target", "component",
                                        "cost_per_point", "lo", "hi"]])

    tests = {"pyannote 3.1": base_shared, args.system: other}
    if len(train):
        tr = transfer(train, tests, n_boot)
    else:
        print("every recording is covered: transfer by grouped cross-fitting instead")
        tr = transfer_crossfit(base_shared, tests, n_boot)
    tr.to_csv(REPORTS / f"second_diarizer_{tag}_transfer.csv", index=False)
    show("trained on pyannote (other recordings) -> tested on each diarizer",
         tr[tr.target != "d_wer"])

    paired = paired_differences(base_shared, other, n_boot)
    paired.to_csv(REPORTS / f"second_diarizer_{tag}_paired.csv", index=False)
    show(f"within-clip differences ({args.system} minus pyannote), n={paired.attrs['n']}", paired)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
