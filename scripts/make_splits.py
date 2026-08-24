"""Fix the dev/test split — BEFORE any results are seen.

Written once, committed to git, and never regenerated. If this file changes after
results exist, every tuned number downstream is void.

Three rules, each forced by the corpus rather than by preference:

1. **Split on `recording_id`, never on clips.** 1,164 clips come from 590
   recordings; `hindi_nf_001` alone supplies 21. Clips of one recording share
   speakers, microphones and room. A clip-level split puts the same speaker in
   dev and test, so "evaluation" measures memorisation and any tuned gain
   evaporates on real audio.

2. **Stratify by (language, dataset_type).** Condition mix is confounded with
   language, so an unstratified split would hand dev and test different
   difficulty profiles.

3. **Tier the languages, because 12 of them cannot be split meaningfully.**
   Measured: 12 languages have exactly 2 recordings (1 dev + 1 test = n=1 per
   side); the other 10 have 20-74. Only the multi-recording tier is eligible for
   tuning. The two-recording tier still gets a split for completeness, but any
   tuned claim restricted to it would be noise.

The split governs **intervention only**. The diagnostic results (RQ1-RQ6) are
observational and use all 1,164 clips — nothing is selected, so there is nothing
to overfit.

  uv run python scripts/make_splits.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from constants import DATA_DIR  # noqa: E402

SEED = 20260823
DEV_FRACTION = 0.30
# A language needs more than a handful of recordings before a grouped split can
# support tuning. Measured, not chosen: the corpus splits cleanly into 12
# languages with 2 recordings and 10 with >=20. Nothing falls between.
MIN_RECORDINGS_FOR_TUNING = 20

OUT = DATA_DIR / "splits.csv"


def main() -> int:
    if OUT.exists():
        print(f"{OUT} already exists — refusing to regenerate.")
        print("The split is fixed once, before results. Delete it deliberately if")
        print("you truly intend to invalidate every tuned number that used it.")
        return 1

    meta = pd.read_parquet(DATA_DIR / "clip_meta.parquet")

    per_lang_recs = meta.groupby("language").recording_id.nunique()
    tier = {lang: ("multi_recording" if n >= MIN_RECORDINGS_FOR_TUNING else "two_recording")
            for lang, n in per_lang_recs.items()}

    rng = np.random.default_rng(SEED)
    rows = []
    for (lang, cond), g in meta.groupby(["language", "dataset_type"], sort=True):
        recs = np.sort(g.recording_id.unique())  # sort first: shuffle must not
        rng.shuffle(recs)                        # depend on groupby ordering
        n_dev = max(1, int(round(len(recs) * DEV_FRACTION))) if len(recs) > 1 else 0
        dev = set(recs[:n_dev])
        for rec in recs:
            rows.append({
                "recording_id": rec,
                "language": lang,
                "dataset_type": cond,
                "language_tier": tier[lang],
                "split": "dev" if rec in dev else "test",
            })

    splits = pd.DataFrame(rows).sort_values(["language", "dataset_type", "recording_id"])
    splits.to_csv(OUT, index=False)

    clips = meta.merge(splits[["recording_id", "split", "language_tier"]],
                       on="recording_id", how="left")

    print(f"seed {SEED}   dev fraction {DEV_FRACTION}   "
          f"tuning threshold >={MIN_RECORDINGS_FOR_TUNING} recordings\n")
    print("recordings and clips by split:")
    print(clips.groupby(["language_tier", "split"]).agg(
        recordings=("recording_id", "nunique"),
        clips=("sample_id", "size"),
        hours=("duration_seconds", lambda s: round(s.sum() / 3600, 1)),
    ).to_string())

    print("\nper language:")
    t = clips.pivot_table(index=["language_tier", "language"], columns="split",
                          values="sample_id", aggfunc="size", fill_value=0)
    print(t.to_string())

    # A speaker leaking across the split would defeat the whole exercise. Speaker
    # ids are only clip-local labels, but recording_id is not: assert no
    # recording spans both sides.
    spanning = clips.groupby("recording_id").split.nunique()
    assert (spanning == 1).all(), f"{(spanning > 1).sum()} recordings span dev and test"
    print(f"\nOK: all {len(splits)} recordings fall on exactly one side")

    print(f"\nwrote {OUT}")
    print("\nTUNING IS PERMITTED ONLY ON: split=='dev' AND language_tier=='multi_recording'")
    print("Everything else is test. Report test once, at the end.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
