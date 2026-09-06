# Manuscript build

Regenerates `Beyond_Benchmark_Scores_Diarization_ASR_Error_Propagation.docx` in
the repo root, with all 11 figures embedded from `reports/figures/`.

```bash
uv run --with python-docx python scripts/manuscript/runner.py
```

`runner.py` execs the four parts in one namespace, in order:

| file | contains |
|---|---|
| `build_paper.py` | helpers, styles, title, abstract, §1 Introduction |
| `part2.py` | §2 Related Work, §3 Dataset and Setup |
| `part3.py` | §4 Framework, §5 Metrics, §6 Results |
| `part4.py` | §7 Case Studies, §8 Discussion, §9 Limitations, §10 Conclusion, references |

**Close the document in Word first.** Word holds a `~$…docx` lock and the save
will fail or produce a corrupt file otherwise.

## What this replaced

The original draft was written when only Stage 0 was complete. It stated in its
own Limitations that "the inference stages are not yet executed" and carried
empty reporting templates — rows of em-dashes — for every result. This build
fills them from the completed analysis and corrects four claims the finished work
refutes. The full list is in the STATUS section of `CLAUDE.md`.

## Numbers are hard-coded, deliberately

Results are written as literals rather than read from the parquets at build time.
That is a choice, not laziness: the manuscript should not silently change if
someone re-runs an upstream stage, because a paper's numbers must be a fixed
claim that a reader can check. When an analysis genuinely changes, update the
literal and say so in the commit message.

The authority for every figure is `reports/stage3_*.csv`,
`reports/case_studies.md`, and the STATUS block of `CLAUDE.md`. If those and the
manuscript ever disagree, the CSVs win and the manuscript is stale.

## Known outstanding edits

Both are recorded in `CLAUDE.md` under the 2026-09-06 literature check:

- §6.6 must cite BER (arXiv:2211.04304) and narrow its claim — the general
  duration-weighting insight is pre-empted; only the extension to the downstream
  taxonomy is ours.
- DI-cpWER must cite von Neumann et al. (arXiv:2508.02112), which proposes it.
