"""Clip features + degradation targets -> `data/clip_features.parquet`.

    .venv/Scripts/python.exe scripts/build_features.py
    .venv/Scripts/python.exe scripts/build_features.py --system diarizen

CPU-only, about a minute. Requires `data/clip_scores.parquet`,
`data/clip_scores_oracle.parquet`, `data/segment_alignment.parquet` and the
stored baseline hypotheses under `data/hyp/baseline/`. Re-run after any change to
scoring or alignment; nothing downstream caches around it.

`--system` builds the same table for another diarizer whose hypotheses were
transcribed by the same frozen ASR (scores in `data/clip_scores_<system>.parquet`,
output `data/clip_features_<system>.parquet`). The oracle and the reference
timeline are shared: the oracle fixes the recognizer, not the diarizer, and the
reference does not depend on any system. Only clips the system has run on are
included, so a one-language run yields a one-language table.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd  # noqa: E402

from constants import DATA_DIR  # noqa: E402
from features import DIAR_ERROR, HYP_ONLY, REF_CONV, TARGETS, build_feature_table  # noqa: E402



def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="baseline")
    args = ap.parse_args()
    suffix = "" if args.system == "baseline" else f"_{args.system}"
    out_path = DATA_DIR / f"clip_features{suffix}.parquet"

    baseline = pd.read_parquet(DATA_DIR / f"clip_scores{suffix}.parquet")
    oracle = pd.read_parquet(DATA_DIR / "clip_scores_oracle.parquet")
    # Always the baseline's alignment file: only its reference columns are read,
    # and those are the same for every system.
    alignment = pd.read_parquet(
        DATA_DIR / "segment_alignment.parquet",
        columns=["sample_id", "ref_speaker", "start_time", "end_time", "overlap_stratum"])
    alignment = alignment[alignment.sample_id.isin(set(baseline.sample_id))]
    hyp = pd.concat(
        [pd.read_parquet(f, columns=["sample_id", "duration_seconds", "hyp_segments", "hyp_words"])
         for f in sorted((DATA_DIR / "hyp" / args.system).glob("*.parquet"))],
        ignore_index=True)

    df = build_feature_table(baseline, oracle, alignment, hyp)
    df.to_parquet(out_path, index=False)

    print(f"{len(df)} clips / {df.recording_id.nunique()} recordings "
          f"({df.attrs['n_single_speaker_dropped']} single-speaker clips dropped) -> {out_path}")
    print(f"features: {len(DIAR_ERROR)} diarization-error, {len(REF_CONV)} reference "
          f"conversational, {len(HYP_ONLY)} hypothesis-only")
    print("\ntargets (per-clip, rate units):")
    print(df[list(TARGETS)].describe().T[["mean", "std", "min", "50%", "max"]].round(4).to_string())
    for c in [c for c in df.columns if c.startswith("severe_")]:
        print(f"  {c}: {df[c].mean():.1%} of clips")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
