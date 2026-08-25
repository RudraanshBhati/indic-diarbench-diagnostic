"""Render every paper figure to `reports/figures/` as PNG and PDF.

    uv run python scripts/make_figures.py

Requires `data/clip_scores.parquet`, `data/clip_scores_oracle.parquet` (the WDER
floor) and `data/segment_alignment.parquet`. Run `scripts/run_stats.py` first —
figure 5 reads its CSVs rather than refitting, so the figure cannot disagree with
the numbers in the text.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from figures import make_all  # noqa: E402


def main() -> int:
    paths = make_all()
    print(f"\nwrote {len(paths)} figures to {paths[0].parent}")
    for p in paths:
        print(f"  {p.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
