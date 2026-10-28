"""Stored diarizer uncertainty -> `data/clip_uncertainty.parquet`.

    .venv-ml/Scripts/python.exe scripts/build_uncertainty_features.py

CPU-only, seconds. Reads the per-clip arrays written by
`scripts/extract_diar_uncertainty.py` and summarises each into the `UNCERTAINTY`
feature tier. `scripts/run_degradation.py` picks the output up automatically.

Refuses to write if any clip's re-run diarization differed from the stored
baseline: uncertainty measured on a different timeline would be attached to
degradation scored on the original one, and nothing downstream could tell.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from constants import DATA_DIR  # noqa: E402
from uncertainty import UNCERTAINTY, clip_features  # noqa: E402

SRC = DATA_DIR / "diar_uncertainty"
OUT = DATA_DIR / "clip_uncertainty.parquet"


def main() -> int:
    rows, differing = [], []
    for path in sorted(SRC.glob("*/*.npz")):
        z = np.load(path)
        if not bool(z["matches_baseline"]):
            differing.append(path.stem)
            continue
        row = clip_features(
            z["frame_entropy"].astype(float), z["frame_low_conf"].astype(float),
            z["frame_count_var"].astype(float), z["emb_d1"], z["emb_d2"],
            float(z["unembeddable_frac"]), float(z["centroid_dist_min"]))
        row["sample_id"] = path.stem
        rows.append(row)

    if differing:
        print(f"{len(differing)} clips do not match the stored baseline, e.g. "
              f"{differing[:5]} — not writing {OUT.name}")
        return 1
    if not rows:
        print(f"nothing under {SRC} — run scripts/extract_diar_uncertainty.py first")
        return 1

    df = pd.DataFrame(rows)[["sample_id", *UNCERTAINTY]]
    expected = set(pd.read_parquet(DATA_DIR / "clip_features.parquet", columns=["sample_id"]).sample_id)
    missing = expected - set(df.sample_id)
    df.to_parquet(OUT, index=False)
    print(f"{len(df)} clips -> {OUT}")
    if missing:
        print(f"WARNING: {len(missing)} modelled clips have no uncertainty yet; "
              "run_degradation.py will refuse to run until the extraction is complete")
    print(df[UNCERTAINTY].describe().T[["mean", "std", "min", "max"]].round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
