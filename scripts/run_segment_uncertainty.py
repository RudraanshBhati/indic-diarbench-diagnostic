"""Segment-level test: does diarizer uncertainty flag misattributed words?

    .venv-ml/Scripts/python.exe scripts/run_segment_uncertainty.py
    .venv-ml/Scripts/python.exe scripts/run_segment_uncertainty.py --languages Hindi

CPU-only, a few minutes for the corpus (the bootstrap dominates). Requires
`data/segment_alignment.parquet` and `data/diar_uncertainty/`.

Writes:
    reports/segment_uncertainty_auroc.csv        each signal, pooled and within-clip
    reports/segment_uncertainty_coverage.csv     misattributed words found per review budget
    reports/segment_uncertainty_incremental.csv  uncertainty vs length + overlap
    reports/segment_uncertainty_strata.csv       within overlap stratum and length bin
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import segment_uncertainty as su  # noqa: E402
from constants import DATA_DIR, REPO_ROOT  # noqa: E402

REPORTS = REPO_ROOT / "reports"


def show(title: str, frame: pd.DataFrame) -> None:
    print(f"\n=== {title} ===")
    print(frame.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--languages", nargs="+", metavar="LANG",
                    help="restrict to these languages (output files get a suffix)")
    ap.add_argument("--quick", action="store_true", help="few bootstrap draws; smoke test only")
    args = ap.parse_args()
    n_boot = 50 if args.quick else 500
    suffix = "_" + "_".join(sorted(args.languages)).lower() if args.languages else ""

    alignment = pd.read_parquet(DATA_DIR / "segment_alignment.parquet")
    if args.languages:
        alignment = alignment[alignment.language.isin(args.languages)]
    df = su.attach_uncertainty(alignment, DATA_DIR / "diar_uncertainty")

    # Zero-word segments carry no words to misattribute; same exclusion as §4.4.
    n_zero = int(df.zero_word_ref.sum())
    df = df[~df.zero_word_ref].copy()
    df["wrong"] = (~df.speaker_correct.astype(bool)).astype(int)
    df["weight"] = df.n_ref_words.astype(float)
    print(f"{len(df)} segments / {df.sample_id.nunique()} clips "
          f"({n_zero} zero-word excluded)")
    print(f"speaker wrong: {df.wrong.mean():.1%} of segments, "
          f"{np.average(df.wrong, weights=df.weight):.1%} of words")

    auroc = su.discrimination(df, n_boot)
    auroc.to_csv(REPORTS / f"segment_uncertainty_auroc{suffix}.csv", index=False)
    show("word-weighted AUROC for 'speaker wrong' (duration below 0.5 = shorter is worse)", auroc)

    inc = su.incremental_value(df, n_boot)
    inc.to_csv(REPORTS / f"segment_uncertainty_incremental{suffix}.csv", index=False)
    show("grouped-CV models: reference length + overlap vs uncertainty", inc)

    preds = inc.attrs["predictions"]
    cov = [su.coverage(df, s) for s in su.SIGNALS]
    cov += [su.coverage(df, "duration", ascending=True), su.coverage(df, "overlap_fraction")]
    cov += [su.coverage(preds.rename(columns={m: f"model[{m}]"}), f"model[{m}]")
            for m in ("yardsticks", "uncertainty", "both")]
    cov = pd.concat(cov, ignore_index=True)
    cov.to_csv(REPORTS / f"segment_uncertainty_coverage{suffix}.csv", index=False)
    show("misattributed words found when reviewing the top x% of words", cov)

    strata = pd.concat([su.by_stratum(df, "seg_entropy", "overlap_stratum"),
                        su.by_stratum(df, "seg_entropy", "length_bin"),
                        su.by_stratum(df, "seg_entropy", "asr_correct")], ignore_index=True)
    strata.to_csv(REPORTS / f"segment_uncertainty_strata{suffix}.csv", index=False)
    show("posterior entropy, within-clip AUROC inside each stratum", strata)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
