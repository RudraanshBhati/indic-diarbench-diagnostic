# Diarization-to-ASR Error Propagation in Indian Languages

A diagnostic study on [`sarvamai/indic-diarbench`](https://huggingface.co/datasets/sarvamai/indic-diarbench):
how do speaker-diarization failures turn into speaker-attributed ASR failures, and
which conditions amplify that propagation?

The benchmark paper ([arXiv:2607.23808](https://arxiv.org/abs/2607.23808), Interspeech 2026)
reports duration-weighted aggregates across 8 systems. This work goes below that
level — segment-by-segment — to ask *which* diarization error component propagates,
and whether the reported relationships survive controlling for confounds.

- Build spec: [CLAUDE.md](CLAUDE.md)
- Paper section plan: `Indic_DiarBench_Diagnostic_Paper_Structure.docx`
- Deferred LLM-downstream study: [docs/deferred_downstream_study.md](docs/deferred_downstream_study.md)

## Setup

Requires [uv](https://docs.astral.sh/uv/). Python 3.11 is pinned — torch and
pyannote do not support 3.14.

```bash
uv sync                                  # core: scoring, stats, plots (macOS)
uv sync --extra gpu --extra validate     # the 4070 box — BOTH extras together
```

On Windows set `$env:CL="/std:c++20 /EHsc"` (meeteval needs it to build) and
`$env:PYTHONUTF8="1"`. Pass both extras in one command: `--extra validate` on
its own uninstalls torch and pyannote. Never add `faster-whisper` to this
environment — it pulls plain `onnxruntime`, which shadows `onnxruntime-gpu` and
silently drops ASR to CPU.

Create `.env` at the repo root with a Hugging Face token. It is gitignored, and
the value is never logged:

```
HF_TOKEN=hf_...
```

The token is optional for the dataset (public, CC-BY-4.0) but **required** for
`pyannote/speaker-diarization-3.1`, which is gated — accept its terms on the Hub
first.

## Download the corpus

~11.8 GB across 22 per-language parquet files. Resumable; re-run to continue.

```bash
uv run python scripts/download_dataset.py --list
uv run python scripts/download_dataset.py --languages Hindi Kashmiri
uv run python scripts/download_dataset.py --all --yes
uv run python scripts/download_dataset.py --all --yes --no-xet   # if Xet transfer fails
```

Stage 0 does **not** need this — parquet is columnar, so the audit reads only
metadata columns and never fetches the embedded audio.

## Run

```bash
uv run pytest tests/ -q             # 87 scoring/parsing unit tests
uv run python src/corpus_stats.py   # Stage 0: audit + both parsing gates

# Stage 1 — resumable; re-run the same command to continue after any interruption
uv run python scripts/run_inference.py --system baseline --all
uv run python scripts/run_inference.py --system oracle_diar --all
uv run python scripts/score_stage1.py --system baseline

# inspect one clip: audio, reference, and hypothesis on a single timeline
uv run python scripts/export_clip.py --sample-id kashmiri_002 --system baseline
```

## Layout

| Path | Role |
|---|---|
| `src/constants.py` | fixed bins, thresholds, script ranges — all set a priori |
| `src/env.py` | `.env` / token loading (never logs the value) |
| `src/data.py` | dataset access; prefers the local HF cache |
| `src/normalize.py` | text normalization, script detection, code-mixing index |
| `src/rttm.py` | segment timelines, overlap computation, RTTM I/O |
| `src/corpus_stats.py` | Stage 0 audit and gate |
| `data/reference_stats.csv` | published per-language stats, used as the gate target |
| `tests/` | hand-computed cases pinning overlap and normalization semantics |

## Stage gates

Two hard gates, both designed to fail loudly before wasted compute:

- **Stage 0** — our per-language overlap ratios must reproduce the values published
  in the dataset README. This validates segment/timestamp parsing *before any model
  runs*, catching the class of bug that would otherwise silently corrupt every DER.
- **Stage 1** — aggregate DER/cpWER/WDER from the joint gate-calibration system must
  land in the ballpark of the paper's published rows.

Metrics use reference implementations (`pyannote.metrics`, `jiwer`, `meeteval`),
never hand-rolled definitions. DER is computed with **no forgiveness collar and
overlapping speech included**, matching the benchmark paper's §4.

## Status

**Stage 0 complete** — both gates pass. Per-language overlap reproduces the
published values for 22/22 languages (corpus 12.62% vs 12.8%, MAE 0.20pp), and
the benchmark paper's §5 near-field figures reproduce 5/5 on overlap and 5/5 on
speakers-per-clip.

**Stage 1 running** — the frozen baseline (pyannote 3.1 → IndicConformer CTC)
and an oracle-diarization intervention over all 1,164 clips.

**Scoring chain validated against a published system.** Sarvam's own API was run
over 20 Hindi clips and scored with this pipeline: cpWER came out 30.31 against
their published 31. The same exercise showed their WDER is *not* the El Shafey
metric they cite — see [docs/paper_reconciliation.md](docs/paper_reconciliation.md).

See the STATUS section at the top of [CLAUDE.md](CLAUDE.md) for what is done,
what is next, and the environment traps.
