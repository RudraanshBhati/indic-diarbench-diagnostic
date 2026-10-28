# Manuscript build

Regenerates `Beyond_Benchmark_Scores_Diarization_ASR_Error_Propagation.docx` in
the repo root, with all 11 figures embedded from `reports/figures/`.

```bash
uv run --extra gpu --extra validate --with python-docx python scripts/manuscript/runner.py
```

**Pass both extras.** `uv run` synchronises the project environment before it runs
anything, and without them it resolves the *default* environment — which bumped
`huggingface-hub` past transformers 4.x's `<1.0` ceiling and left `import
transformers` and `import pyannote.audio` raising in `.venv`, while every other
package kept working. `pyproject.toml` now pins that ceiling so the same bump
cannot recur, but the rule is the same one CLAUDE.md states for `uv sync`: never
resolve this project without the extras it actually runs on.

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

## Literature-check edits — applied

Both items from the 2026-09-06 literature check are now in the build. Each
reference was verified against arXiv's own API metadata and abstract, not a
search summary — the check that produced these items also produced one
fabricated claim (`CLAUDE.md`, "Process warning").

- **§6.6 narrowed, BER cited as [46].** Liu and Yu (arXiv:2211.04304) already
  argue that duration weighting lets long segments overwhelm short ones. The
  section no longer calls itself "the result with the widest scope"; it credits
  the general insight and claims only the extension to the downstream
  speaker-attributed taxonomy. The contributions list in §1 says the same.
- **DI-cpWER attributed to von Neumann et al. as [45]** (IEEE TASLP 33,
  3174–3188, 2025 — the journal version of arXiv:2508.02112). Their abstract
  proposes it by name, and `score.py` already computes it with the greedy
  approximation from that same paper. Our contribution is the corroboration.

That edit also fixed a real inconsistency. The paragraph compared DI-cpWER's
**pooled** +6.44 pp against the oracle's **+6.90 pp**, which is a mean of
per-clip differences — two different estimators. Recomputed from
`clip_scores*.parquet`: pooled baseline cpWER 57.64, oracle 51.70, so the
like-for-like figure is **+5.94 pp**, as `CLAUDE.md` states. Table 9 keeps
+6.90 because its interval belongs to that estimator, and the text now says so.
