# Writing handoff — everything the manuscript needs

You are writing the paper. The analysis is finished; nothing below needs to be
re-run to write from. This file is the single reference for **what we found, what
we may claim, and what we must not.**

Read `CLAUDE.md` for how the repo works and `docs/paper_reconciliation.md` for the
detailed argument against the benchmark paper's numbers. The section plan lives in
`Indic_DiarBench_Diagnostic_Paper_Structure.docx`.

---

## 1. The argument in one paragraph

Speaker diarization is graded almost universally by a single number, DER. We show
that DER predicts whether words are attributed to the **right speaker** but says
almost nothing about whether the words are **correct** — and that the failures it
does predict are concentrated exactly where the field's standard reporting method
hides them. We establish this on 1,164 clips across 22 Indian languages by
decomposing DER into its components, aligning errors at the level of individual
utterances, and running a controlled intervention that isolates diarization's
causal contribution.

**The contribution is the diagnostic framework, not a new system.** The baseline
is deliberately mid-pack and frozen. Never write as though improving it were the
goal.

---

## 2. Numbers you may quote

All produced by `scripts/run_stats.py` (tables in `reports/stage3_*.csv`) and
`scripts/score_stage1.py`. Aggregates are **pooled over reference units**, never
means of per-clip rates.

### Corpus (§3)

| | |
|---|---|
| clips / recordings / hours | 1,164 / 590 / 107.7 |
| speakers per clip | 3.97 mean (max 9) |
| overlapped speech | 13.7% of speech time |
| utterances under 1 s | 34.8% |
| code-mixing index | 12.2 |
| reference segments | 98,537 |

### Baseline, §6.1

```
DER 23.74 = miss 11.39 + false alarm 2.90 + confusion 9.46
WER 51.85   CER 44.00   cpWER 57.64   WDER 13.45
```

DER and cpWER fall **inside** the spread of the eight published systems; our DER
sits between AWS (23.5) and Deepgram (32.0). WER has no published reference and
is **uncalibrated** — say so wherever it appears.

### The §6.2 contrast — the paper's opening argument

| | Pearson r | 95% CI |
|---|---|---|
| DER → WER | +0.413 | [+0.337, +0.486] |
| DER → WDER (floor-corrected) | **+0.755** | [+0.718, +0.794] |

Difference **+0.472, 95% CI [+0.408, +0.543]**, clustered by recording.

Lead with the *contrast*, never the DER-cpWER scatter alone: cpWER contains
speaker-assignment error by construction, so correlating it with DER is partly
mechanical and carries no evidence.

### §6.3 which component propagates — RQ2

Standardized effects on floor-corrected WDER, OLS with SEs clustered on
`recording_id`:

| component | β | 95% CI | p |
|---|---|---|---|
| **confusion** | **+0.0920** | [+0.0883, +0.0957] | <1e-16 |
| miss | +0.0048 | [−0.0001, +0.0097] | 0.057 |
| false alarm | +0.0030 | [−0.0015, +0.0075] | 0.19 |

**The control is the argument.** Refit on WER and the ranking *inverts* — false
alarm first (+0.0338), confusion third (+0.0188), miss null. The components
predict *attribution* failure specifically, not error in general.

### The causal decomposition — strongest result in the paper

Oracle diarization: reference boundaries and speaker labels, **identical ASR and
audio**. So these are effects, not associations.

| | cost of imperfect diarization | 95% CI |
|---|---|---|
| WER | +0.64 pp | **[−0.01, +1.29]** — includes zero |
| cpWER | +6.90 pp | [+5.74, +8.10] |
| WDER | +8.73 pp | [+7.84, +9.67] |

Diarization's effect on recognition is statistically indistinguishable from zero.

A second, independent estimate agrees: `cpWER − DI-cpWER = +6.44 pp` against the
oracle's +5.94 pp.

### §4.4 taxonomy

98,537 segments; 7,602 (7.7%) excluded as zero-word (tag-only); 90,935 classified.

| class | by count | duration-weighted |
|---|---|---|
| E1 successful | 9.71% | 18.18% |
| E2 ASR-only | 47.03% | 65.92% |
| E3 attribution | **2.06%** | 0.84% |
| E4 compound | **41.19%** | 15.06% |

**Always report both weightings.** They disagree, and that disagreement is a
finding (see §3 below).

Conditional, which is the robust reading because our ASR is weak:

```
P(speaker wrong | ASR correct) = 17.5%
P(speaker wrong | ASR wrong)   = 46.7%     <- 2.7x
```

Diarization and ASR fail on the **same segments**. Propagation is co-occurrence
driven by a shared cause, not a clean handoff.

### §6.4 the overlap cliff

Graded by the share of each segment that is talked over:

| overlap | speaker-correct |
|---|---|
| none | 75.42% |
| touch (≤10%) | 83.58% |
| partial (10–50%) | 75.33% |
| **heavy (>50%)** | **28.24%** |

With perfect diarization the heavy stratum is **99.81%**, so the collapse is
entirely diarization's doing. Use the graded strata, not the binary `is_overlap`
flag — that flag fires on 72.9% of segments and cannot separate a boundary touch
from being talked over.

### RQ5, language family (near-field only)

confusion → WDER: Dravidian **+0.854**, Indo-Aryan **+0.847**. Sino-Tibetan and
Austroasiatic are flagged **underpowered** (4 and 2 recordings) — report them,
never lean on them.

### Interactions (§4.6)

`confusion × overlap` is significant and **negative** (−0.0037, p=0.012):
confusion propagates *less* strongly at high overlap, most plausibly saturation.
`confusion × condition` is **null** (p=0.70, 0.74) — propagation strength does not
vary by acoustic condition. Both are results; do not bury the null.

### Robustness (§5 / §9)

WhisperX, same diarization **bit-identical** to the baseline, different ASR and
different word-timing mechanism:

| | baseline | whisperx |
|---|---|---|
| DER → WER | +0.443 | +0.209 |
| DER → WDER | +0.813 | +0.717 |
| confusion → WDER | +0.936 | +0.787 |

Every qualitative claim survives, and the contrast widens.

---

## 3. The four findings that most justify publication

**(a) Duration-weighted reporting hides the failures.** E4 is 41.2% by segment
count and 15.1% by duration. Failures concentrate on short utterances — E4 runs
~72% on one-word segments against ~12% on ten-word ones. The benchmark paper
reports everything duration-weighted, which systematically down-weights exactly
where systems fail. Their own text notes models missing "small utterances like
affirmations"; our numbers show that is where the errors live. **This belongs in
the abstract.**

**(b) WDER has a measurement floor, and it is not constant.** Oracle diarization —
hypothesis bit-identical to the reference — scores WDER **5.44, not 0**. It is
word-alignment slippage across segment boundaries, and it scales with segment
density (1.73 → 10.15 across quartiles) and correlates +0.714 with overlap. So
**any cross-system WDER comparison where systems segment differently is
confounded**, the benchmark's Figure 2 included. Correcting it collapsed
miss→WDER from +0.331 to +0.086 — an effect we would otherwise have reported that
does not exist.

**(c) A third of our apparent recognition error is annotation convention.** The
released transcript merges the paper's *two* annotator formats into one field as
a parenthetical gloss — `टाइम(time)`, `டோன்(Tone)ல`. Our normalizer did not treat
`(` as a bracket, so each gloss became a second reference token that no
recognizer emits: **12.29% of all reference tokens, wrong exactly 100.00% of the
time in all 22 languages.** Stripping them moves WER 51.85 → 45.06, cpWER 57.64 →
52.13, CER 44.00 → 31.43. Kashmiri, which uses no glosses, moves 0.00 pp and is
the control.

Two things make this reportable rather than merely embarrassing. First, **the
benchmark scored the raw field too** — Sarvam's own API reproduces their
published cpWER only with glosses counted (Hindi 28.81 vs 31, Tamil 46.31 vs 48),
so our numbers are computed exactly as theirs are and stay comparable; raw
remains primary for that reason. Second, **it changes nothing that matters**:
DER is untouched (23.74 → 23.74, no text), and WDER scores only
`equal`/`substitute` chunks while a gloss is always a *deletion*, so WDER moves
only 13.45 → 13.06 and the correlations are unchanged to three decimals. The
taxonomy, re-run corpus-wide against the stripped reference
(`build_alignment.py --strip-gloss`), moves E4 **41.19% → 40.68%** and E3 2.06% →
2.57%, while E1 rises 9.71% → 14.25% and E2 falls 47.03% → 42.50%. The
conditional probabilities move the *right* way — 17.5% → 15.30% given ASR
correct, 46.7% → 48.90% given ASR wrong, widening the co-occurrence ratio from
2.7x to 3.2x. The overlap cliff is unchanged to two decimals. Report it in §6.8
beside the WDER floor; it is the same species of finding.

Quote the corpus figures above, not the Hindi ones — Hindi's raw E4 is 41.11%,
close enough to the corpus 41.19% to be mistaken for it.

This **retracts** the old claim that our cpWER is "scored against a strictly
harder reference and biased upward" relative to their Table 3. It is not. Do not
repeat it.

**(d) The benchmark's WDER is not the metric it cites.** Their Table 3 gives
Sarvam 5.9% speaker confusion; their Figure 2 gives WDER 34–39%. Incompatible
under El Shafey (their reference [18]). We validated our chain against Sarvam's
own API — cpWER within 1 point on **two** language families (Hindi 30.31 vs 31,
Tamil 47.02 vs 48) — so the discrepancy is theirs. Full argument in
`docs/paper_reconciliation.md`.

---

## 4. What we must NOT claim

Getting these wrong is how the paper gets rejected.

1. **Do not say what their WDER is.** We know it is not El Shafey's. Eight
   candidate definitions were tested and none fits both language cells. An earlier
   draft claimed it was `WER + wrong/N_ref` on Hindi evidence alone; **Tamil
   refuted it**. Never compare our WDER to their cell numerically — state that the
   two are different quantities and stop.

2. **Do not present the mixed-effects model as primary.** 543 of 590 recordings
   (92%) contribute exactly one clip, so the random intercept is weakly identified
   and the MLE lands on the boundary. Cluster-robust OLS is primary. Both fit and
   agree closely (confusion 0.0920 vs 0.0915), so no conclusion depends on the
   choice — but §4.6 must explain the substitution rather than quietly make it.

3. **Do not claim our ASR quality is representative.** WER 51.85, and perfect
   boundaries did not help (oracle 51.51), so it is the model. E1 is only 9.7%, so
   the **absolute** E-class shares partly reflect IndicConformer. The conditional
   probabilities are the robust reading.

4. **Do not claim the findings generalise to strong ASR.** Our robustness test
   spans WER 32–66 — "bad to worse". WhisperX turned out *worse* than
   IndicConformer (Hindi 65.80 vs 42.94), not better. §9 must say the strong-ASR
   case is untested.

5. **Do not compare languages across conditions.** §6.7 is near-field only. All 22
   languages have near-field; only 8 have far-field.

6. **Do not attribute an effect to overlap without controlling speaker count**, or
   vice versa. They correlate at r = +0.45.

7. **Do not claim code-mixing causes Whisper's language switching.** It looked
   that way between languages, but the within-language test refutes it
   (r = +0.437 Hindi, +0.242 Telugu — wrong sign).

8. **Do not re-present DER decomposition into Miss/FA/Confusion as our
   contribution.** That is their Table 3. Ours is the decomposition *per clip*,
   related to downstream error.

---

## 5. Assets ready to drop in

**Figures** — `reports/figures/`, PNG and PDF, regenerate with
`uv run python scripts/make_figures.py`:

| file | section |
|---|---|
| `fig01_framework` | §4.1 — **placeholder**, needs a proper vector drawing |
| `fig02_dataset_distribution` | §3.2–3.4 |
| `fig03_der_vs_wder_and_wer` | §6.2 — the contrast, both panels |
| `fig04_der_vs_cpwer` | §6.2 |
| `fig05_component_effects` | §6.3 — with the WER control panel |
| `fig06_overlap_bins` | §6.4 |
| `fig07_conditions` | §6.5 |
| `fig08_speaker_count` | §6.6 |
| `fig09_language_heatmap` | §6.7 |
| `fig10_taxonomy` | §4.4 — both weightings + length strata |
| `fig11_causal_decomposition` | the oracle result |

**Tables** — `reports/stage3_*.csv`, all regenerable with
`uv run python scripts/run_stats.py`.

**Case studies** — `reports/case_studies.md`, eight mechanisms. Each is selected
by a filter fixed in code *before* candidates were inspected, taking the case
closest to the median segment duration. Candidate counts are printed, and that
table is itself an argument: the textbook attribution error people imagine is
**0.15%** of the corpus, while backchannel loss and word migration are ~13% each.

Two cases carry §7 on their own:
- **`gujarati_080`** — both speakers collapsed into one label, words transcribed
  almost perfectly (seg_wer 0.11), record useless. The thesis in one table.
- **`maithili_008`** — the hypothesis for one segment ends with words belonging to
  the *next* speaker's turn, dragged across during overlap. Word migration visible
  in the text.

---

## 6. What is still missing

1. **§2 Related Work and the §2.6 gap table** — nothing exists. This is the main
   writing task.
2. **fig01** — a real schematic. The matplotlib placeholder has the stages right
   and can serve as a spec.
3. **§7 prose** — the cases are selected and rendered; the narrative is not
   written.
4. **Positioning** (§1, §8) — CLAUDE.md deliberately deferred contribution claims
   until the numbers existed. They exist now.

Not blocking, and deliberately deprioritised: the NeMo Sortformer gate-calibration
system (the Sarvam validation replaced it) and the overlap-threshold intervention
(a §8 extension, not part of the diagnostic argument).

---

## 7. If you need to re-run anything

```bash
# scoring, stats, figures, cases — all CPU-only, minutes not hours
uv run python scripts/score_stage1.py --system baseline
uv run python scripts/run_stats.py
uv run python scripts/make_figures.py
uv run python scripts/case_studies.py
uv run python -m pytest tests/ -q          # 128 tests
```

Inference does **not** need re-running; all hypotheses are on disk under
`data/hyp/`. On Windows always set `$env:PYTHONUTF8="1"`. Read CLAUDE.md's
environment section before touching the venv — several of its rules exist because
violating them silently corrupts results rather than raising errors.
