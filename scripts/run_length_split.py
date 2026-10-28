"""Where does speaker confusion land? Misattribution by utterance length.

    .venv-ml/Scripts/python.exe scripts/run_length_split.py

CPU-only, about a minute. Requires `data/segment_alignment.parquet` and
`data/clip_features.parquet`.

Joins the clip-level result (a point of confusion costs about a point of
attribution error) to the segment-level one (short utterances lose their speaker
most of the time). Two tables:

`reports/length_split_rates.csv` — per length bin, how often the speaker is
wrong, and that bin's share of utterances, of words, and of the damage counted
each way. The two "share of damage" columns disagree, and that disagreement is
the finding: by utterance the failures are short, by word they are long.

`reports/length_split_costs.csv` — per length bin, two slopes on clip-level
confusion (miss and false alarm held fixed):

- *rate*: points of that bin's own misattribution rate per point of confusion.
  How hard confusion hits utterances of that length.
- *contribution*: points of the clip's overall misattributed-word share that
  arrive through that bin. These add up across bins to the clip-level slope, so
  they say where a point of confusion's cost is actually paid.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from constants import DATA_DIR, REPO_ROOT  # noqa: E402
from stats import COMPONENTS, cluster_bootstrap_ci  # noqa: E402

REPORTS = REPO_ROOT / "reports"
BINS = ["1", "2-4", "5-9", "10+"]
N_BOOT = 2000


def slope(d: pd.DataFrame, y: str) -> float:
    """Coefficient on confusion, with miss and false alarm in the model."""
    d = d[d[y].notna()]
    A = np.column_stack([np.ones(len(d))] + [d[c].to_numpy() for c in COMPONENTS])
    return float(np.linalg.lstsq(A, d[y].to_numpy(), rcond=None)[0][1 + COMPONENTS.index("confusion")])


def main() -> int:
    seg = pd.read_parquet(DATA_DIR / "segment_alignment.parquet",
                          columns=["sample_id", "length_bin", "n_ref_words",
                                   "speaker_correct", "zero_word_ref"])
    seg = seg[~seg.zero_word_ref].copy()
    seg["wrong"] = ~seg.speaker_correct.astype(bool)
    seg["wrong_words"] = seg.wrong * seg.n_ref_words

    g = seg.groupby("length_bin").agg(
        utterances=("wrong", "size"), words=("n_ref_words", "sum"),
        wrong_utterances=("wrong", "sum"), wrong_words=("wrong_words", "sum")).loc[BINS]
    rates = pd.DataFrame({
        "length_words": BINS,
        "speaker_wrong_rate": (g.wrong_utterances / g.utterances).to_numpy(),
        "share_of_utterances": (g.utterances / g.utterances.sum()).to_numpy(),
        "share_of_words": (g.words / g.words.sum()).to_numpy(),
        "share_of_wrong_utterances": (g.wrong_utterances / g.wrong_utterances.sum()).to_numpy(),
        "share_of_wrong_words": (g.wrong_words / g.wrong_words.sum()).to_numpy(),
    })
    rates.to_csv(REPORTS / "length_split_rates.csv", index=False)
    print("=== misattribution by utterance length ===")
    print(rates.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    clips = pd.read_parquet(DATA_DIR / "clip_features.parquet",
                            columns=["sample_id", "recording_id", *COMPONENTS])
    per = seg.groupby(["sample_id", "length_bin"]).agg(
        words=("n_ref_words", "sum"), wrong_words=("wrong_words", "sum")).unstack(fill_value=0)
    total_words = per["words"].sum(axis=1)
    for b in BINS:
        # Undefined (NaN) for a clip with no utterance of this length; `slope` drops those.
        clips[f"rate_{b}"] = clips.sample_id.map(per["wrong_words"][b] / per["words"][b].where(per["words"][b] > 0))
        clips[f"contrib_{b}"] = clips.sample_id.map(per["wrong_words"][b] / total_words)
    clips["contrib_all"] = clips.sample_id.map(per["wrong_words"].sum(axis=1) / total_words)

    rows = []
    for b in [*BINS, "all"]:
        row = {"length_words": b}
        for kind in ("rate", "contrib"):
            col = f"{kind}_{b}"
            if col not in clips:
                continue
            est, lo, hi = cluster_bootstrap_ci(clips, lambda d, c=col: slope(d, c), n_boot=N_BOOT)
            row.update({f"{kind}_per_confusion_point": est, f"{kind}_lo": lo, f"{kind}_hi": hi})
        rows.append(row)
    costs = pd.DataFrame(rows)
    total = costs.loc[costs.length_words == "all", "contrib_per_confusion_point"].iloc[0]
    costs["share_of_cost"] = costs.contrib_per_confusion_point / total
    costs.to_csv(REPORTS / "length_split_costs.csv", index=False)
    print("\n=== what a point of clip-level confusion does, by utterance length ===")
    print(costs.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
