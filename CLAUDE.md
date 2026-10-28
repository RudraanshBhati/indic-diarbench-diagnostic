# CLAUDE.md — Diarization-to-ASR Error Propagation in Indian Languages

Read this fully before writing any code.

**Paper**: *Beyond Benchmark Scores: Analyzing Diarization-to-ASR Error Propagation across Indian Languages* — a **diagnostic / analytical journal paper**. Full section plan lives in `Indic_DiarBench_Diagnostic_Paper_Structure.docx` (repo root); section numbers below (§N) refer to it. That docx is the authority on paper structure; this file is the authority on how we build it.

**Central claim**: aggregate DER/cpWER/WDER hide *how* diarization failures become speaker-attributed ASR failures. We decompose DER into Miss / False Alarm / Speaker Confusion, align errors at segment level, and quantify which components propagate downstream and which conditions amplify them.

**The novelty is the framework (§4), not a new recognition architecture.** The baseline stays frozen across all analyses. Never "improve the model" to make numbers look better — that destroys the study.

## REFRAME — read this before the status below (2026-10-07)

**The paper's direction changed. `MIKE.docx` (repo root) is now the authority on
structure**, superseding `Indic_DiarBench_Diagnostic_Paper_Structure.docx` and the
title above. Everything measured below still holds and is the foundation; what
changed is what the paper claims on top of it.

Working title: *When Speaker Errors Become Recognition Errors: Uncertainty-Aware
Discovery and Prediction of Diarization Failure Regimes in Multilingual Indian
Speech.* Three additions to the diagnostic study: failure **regimes**, a model
that **predicts** per-clip ASR degradation, and **SHAP** explanation — plus, if
it earns its place, diarizer **uncertainty** as a reference-free predictor.

**Decided: one paper, two stages.** Stage 1 (regimes + prediction + SHAP) is done
from on-disk results. Stage 2 tests whether pyannote's own uncertainty improves
the reference-free model. If it does not, drop "Uncertainty-Aware" from the title
and report it as a negative result — do not tune until it works.

**"ASR degradation" means ΔcpWER / ΔWDER, never ΔWER.** Per clip, baseline minus
oracle. ΔWER is noise at clip level (mean +0.64 pp, sd 5.7 pp; no feature set
reaches R² 0.16) and is carried as a **control**. `MIKE.docx` says "WER/cpWER";
the paper must not promise WER prediction.

**New code, all on the frozen baseline — nothing re-scored, nothing re-tuned:**

| file | what |
|---|---|
| `src/features.py` | three feature tiers (`DIAR_ERROR`, `REF_CONV`, `HYP_ONLY`) and the targets |
| `src/degradation.py` | grouped CV, feature-set comparison, paired ΔR², out-of-fold SHAP |
| `src/regimes.py` | clustering on the error profile, with stability and separation checks |
| `src/uncertainty.py` | summaries of pyannote's posterior and embedding margins (pure numpy) |
| `scripts/build_features.py` | → `data/clip_features.parquet` (1,161 clips; 3 single-speaker dropped) |
| `scripts/run_degradation.py` | → `reports/degradation_*.csv`, `reports/regimes_*.csv` |
| `scripts/extract_diar_uncertainty.py` | GPU, `.venv`: re-runs pyannote only → `data/diar_uncertainty/` |
| `scripts/build_uncertainty_features.py` | → `data/clip_uncertainty.parquet` |

**A fourth interpreter, `.venv-ml`** (xgboost, shap, sklearn; no torch). Modelling
runs there: `.venv-ml/Scripts/python.exe scripts/run_degradation.py`. Same reason
as the other side-envs — nothing new goes into `.venv`. `tests/test_degradation.py`
skips itself in `.venv`.

### Stage 1 results (grouped 5×5 CV by `recording_id`, untuned, CIs clustered)

ΔcpWER, boosted model: DER alone R² **0.36**; components **0.63**; components +
conversation shape **0.75**; system output only (no reference) **0.40**.
Severe-clip (≥10 pp) AUROC 0.83 / 0.93 / 0.95 / 0.76.

- Decomposing DER: **+0.26 R²** [0.18, 0.37]. Conversation shape on top: **+0.12**
  [0.08, 0.16]. Speaker-count error: nothing. The reference is worth **+0.35**.
- **Ridge matches the trees** (0.74 vs 0.75). The relationship is close to linear;
  do not credit the ML model for it.
- SHAP: confusion carries **44%**; nothing else exceeds 9%. Overlap pushes the
  prediction *down* given confusion — the same saturation as the negative
  `confusion × overlap` interaction below.
- **The code-mixing effect is mostly the gloss artifact.** CMI is the #3 feature
  for raw ΔcpWER (6.6%) and #8 against the gloss-stripped target (3.1%). Do not
  report CMI as a driver of degradation on the raw target alone.

**(Superseded — see "Follow-ups" below: these regimes are not robust.)**
**Regimes: four, by a rule fixed in advance** (largest k with bootstrap ARI ≥
0.80). Ordered by cost: benign (+1.2 pp ΔcpWER, 314 clips) / miss-dominated
near-field (+3.9, 377) / many-speaker under-clustering (+8.2, 269) / false alarm
+ confusion, far-field-heavy (+19.8, 201). Two cautions that belong in the paper:
silhouette is **0.252**, on the line between separated modes and a stable slicing
of a continuum; and the many-speaker regime comes from only **40 recordings**
(six supply 15–17 clips each).

### Stage 2 result — uncertainty helps, modestly; the reference still dominates

Extraction ran on all 1,164 clips (`data/diar_uncertainty/`, ~3 h wall with the
GPU shared). **Every clip's re-run turns are bit-identical to the stored
baseline, 1,164/1,164**, so the uncertainty describes the scored timeline.

ΔcpWER, boosted, reference-free: system output only **0.40** → with uncertainty
**0.47**. Paired ΔR² **+0.076 [0.039, 0.117]**; same on ΔWDER (+0.075) and the
gloss-stripped target (+0.078); null on the ΔWER control (+0.019, CI spans 0).
Severe-clip AUROC 0.76 → 0.80.

- **The largest gain is in transfer across recording conditions**: held-out
  condition R² **0.04 → 0.36**. Output-shape features are condition-specific;
  uncertainty is not. Held-out language: 0.38 → 0.45.
- **It does not close the gap.** The reference is still worth **+0.27** over the
  uncertainty-aware model, and that model is **not** significantly better than
  DER alone (+0.108, CI [−0.001, 0.237]). Do not write that uncertainty
  "replaces" or "approximates" the reference.
- **Here the trees do matter**: uncertainty-only is 0.20 linear vs 0.35 boosted —
  the opposite of the reference-based sets.
- Top reference-free features: speaker-balance entropy, closest-centroid
  distance, speech fraction, mean assignment margin, posterior entropy.
  `unc_unembeddable_frac` is identically zero on this corpus — a dead feature;
  drop it from any table.

Honest reading for the title: "uncertainty-aware" is defensible as *a
significant, condition-robust reference-free signal*, not as the headline.

### Follow-ups, 2026-10-07 — one result that changes the paper

**The regimes do not survive stress-testing. Do not present them as discrete
failure modes.** They passed the pre-set bootstrap rule (ARI 0.83), which only
shows the *same recipe on resampled recordings* agrees with itself. Changing the
recipe or the sample (`regimes.robustness` -> `reports/regimes_robustness.csv`):

| perturbation | ARI vs reported |
|---|---|
| GMM instead of k-means | **0.26** |
| raw scale, no sqrt | 0.69 |
| one clip per recording | **0.48** |
| single-clip recordings only (543) | 0.46 |
| recording-level clustering | 0.39 |

And the label carries no information the components lack: regime alone R² 0.24
against 0.63 for the three continuous components, and added to them
**ΔR² −0.000 [−0.005, +0.005]**. The error profile is a continuum; k-means cuts
it reproducibly but arbitrarily. `MIKE.docx` §4.5 / §6.3 and the title's
"Discovering Diarization Failure Regimes" need to become either "a continuum,
with these cuts as a descriptive device" or be dropped. The component-level
story (confusion dominates, miss does not) is the robust version of the same
idea and should carry that section.

**Segment-level uncertainty** (`src/segment_uncertainty.py`,
`scripts/run_segment_uncertainty.py`; 90,935 segments, outcome = speaker wrong,
word-weighted; 14.4% of words misattributed):

- Posterior entropy alone: AUROC **0.815** pooled, **0.751** within-clip.
  Reviewing the most uncertain 10% of words finds **37%** of misattributed words
  (20% -> 60%, 30% -> 73%). Same order as Chowdhury et al.'s 30% at 10%, but on
  a word-attribution outcome rather than diarization error.
- **It is mostly segment length and overlap in disguise.** Reference length +
  overlap fraction: AUROC 0.865. Uncertainty signals: 0.836. Both: 0.874.
  Added value **+0.010 [0.004, 0.016]** — real, tiny.
- The honest framing: length and overlap come from the *reference*; uncertainty
  recovers nearly all of what they know (0.836 vs 0.865) *without* one.
- Useless on one-word segments (within-clip AUROC 0.44), where 77% of words are
  misattributed anyway; best on 10+ word segments (0.68).
- Budgets must be in **words**. By segment count the same signal looks like
  chance (11% found at 10%), because uncertain segments are short.

**Triage** (`degradation.triage` -> `reports/degradation_triage.csv`): review
the riskiest clips first, budget in words, damage = excess cpWER word errors.
At a 10% budget random catches 10%, a perfect ranking 43%. DER alone 33%;
components 38%; components + conversation shape **40%** (92% of the possible
gain). Reference-free: 34% without uncertainty, **30% with it** — uncertainty
improves R² but **not** the ranking of the costliest clips (level at 20%,
slightly ahead at 30%). Do not claim uncertainty improves triage.

### The continuous error profile — what replaces the regimes

`src/error_profile.py`, `scripts/run_error_profile.py` -> `reports/profile_*.csv`.
User decision 2026-10-07: do this instead of discrete regimes.

**What a point of each error costs** (OLS on the three components jointly,
points of degradation per point of error, CIs clustered by recording):

| component | ΔcpWER | ΔWDER |
|---|---|---|
| confusion | **+1.19** [1.11, 1.28] | **+1.04** [0.99, 1.08] |
| miss | **−0.39** [−0.51, −0.28] | −0.15 [−0.24, −0.07] |
| false alarm | +0.03 [−0.25, 0.29] | +0.10 [−0.15, 0.33] |

- **A point of confusion costs a little over a point of cpWER.** Consistent with
  the published reasoning that confusion hits two speakers (Boeddeker et al.),
  and it is the first measurement of it we know of.
- **Miss is negative, and that needs its explanation every time it is quoted.**
  It does not mean missing speech helps. The target is degradation *relative to
  the oracle*, and missed speech here is mostly overlapped speech (the system
  finds 76% of reference overlap) which the single-speaker ASR cannot transcribe
  even with perfect boundaries. So the oracle loses those words too, and the gap
  closes. Read it as "miss costs nothing *that better diarization alone would
  recover*", which is a statement about the cascade, not about miss in general.
  **Checked, not assumed:** miss correlates +0.68 with overlap ratio, and adding
  overlap ratio to the fit moves miss from −0.39 to **−0.03** while confusion
  stays at 1.23. The negative sign is overlap. Report miss as ≈ 0 with overlap
  controlled, and show the uncontrolled −0.39 only alongside that.
- **False alarm is the cautionary example.** Raw, degradation climbs from 2.7 to
  15.7 points across its range; with confusion held fixed the cost is zero.
  It travels with confusion (far-field) and does no damage of its own.
- **Shape**: confusion is flat up to ~4% and then close to linear (top bin: 28%
  confusion -> 30 points). No saturation within the observed range.
- **The cost of confusion falls as the conversation gets harder**: 1.49 per point
  at <5% overlap vs 1.01 at >20%; 1.35 with 2 speakers vs 0.99 with 5+; 1.36
  far-field vs ~1.1 elsewhere. Same saturation as the negative
  `confusion × overlap` interaction.
- Axes: PC1 (41% of profile variance) is miss + under-counted speakers and barely
  relates to damage (r = +0.20); PC2 (33%) is false alarm + confusion and carries
  it (r = +0.60). **The largest direction of variation is not the costly one.**
- Continuum evidence: best silhouette 0.30; mixture BIC still improving at k = 7,
  no elbow; worst-case agreement with a second algorithm 0.26.

### Revision after review — 2026-10-22 (camera-ready due 2026-10-31)

Reviews asked for: data-splitting detail, significance tests, generalisability
across languages and recognizers, reproducibility, recent references all cited,
high-resolution figures, deeper interpretation tied to RQs/hypotheses, a defence
of the method, strict Springer format, "main content 12–15 pages". The guidelines
PDF the user supplied is for **AIST-2026** (10–12 pages, ≤50 refs, abstract ≤250
words without first person or citations, vector figures, no page numbers or
hyperlinks) — which limit applies was not settled.

`.venv-ml/Scripts/python.exe scripts/run_revision_stats.py` -> `reports/revision_*.csv`
(`src/significance.py`: CR1 cluster-robust OLS, bootstrap p, Holm, Wald F).
Camera-ready text: `scripts/manuscript_lncs/content_camera.py`, built with
`build.py --content content_camera.py --template springer_base.docx --out Camera_Ready.docx`
(Springer's own Word styles; `springer_base.docx` comes from the AIST-supplied
splnproc1703.docm via `make_template_base.py`, running heads removed); citations are
`[@key]`, numbered by first use, and the build fails on any cited-but-missing or
listed-but-uncited reference. Vector figures in `camera_ready_figures/`.

- **Significance**: 17 headline tests, Holm-adjusted; 10 significant. Every
  "no cost" claim is non-significant after adjustment (within-clip miss
  p = 0.049 raw, 0.34 Holm — quote both if quoting it).
- **The price of confusion is NOT the same in every language**: within clips,
  Indo-Aryan 1.36 [1.27, 1.45] vs Dravidian 0.96 [0.87, 1.05], F = 31.3.
  **Recognition quality explains it**: price falls by 0.18 per 10 points of
  oracle WER (interaction −1.82 [−2.07, −1.58]): 1.62 at 30% WER, 1.26 at 50%,
  0.89 at 70% (observed 26–75%). With WER in the model the Dravidian gap is
  +0.03 [−0.08, 0.14]; small residual family difference p = 0.02. Gloss-stripped:
  −1.42 [−1.70, −1.14]. Mechanism: a word already misrecognised costs cpWER
  whether or not its speaker is right.
- **Attribution (WDER) per point of confusion is similar across recognizers** on
  identical diarization: IndicConformer 1.09 vs WhisperX 1.18 (124 Hindi+Urdu
  clips, 66 recordings); IndicConformer 1.06 vs Qwen3 1.00 (37 Hindi clips, only
  7 recordings). So: the WDER price generalises; the cpWER price scales with WER.
- Main content of the camera-ready ends on page 13 (~12.6 pages), 15 pages with
  30 references.

### Second diarizer on ALL 22 languages — 2026-10-09 (supersedes "Hindi only" below)

`pwsh scripts/run_diarizen_all.ps1` (detached; logs in `logs/diarizen_all/`):
diarize 96.8 h in 244 min (RTF 0.044), transcribe 2 h 50 min, 0 failed clips.
Hindi turns were reused from the earlier run.

**The within-clip confusion cost replicates corpus-wide, n = 1,161 clips / 590
recordings**: (DiariZen − pyannote) per clip, ΔcpWER on Δcomponents:
confusion **1.20 [1.12, 1.28]**, ΔWDER **1.10 [1.07, 1.14]**; miss 0.16
[−0.01, 0.30] and false alarm 0.25 [−0.11, 0.58], no detectable cost. Against
1.19 [1.11, 1.28] from pyannote across clips. This is the strongest result in
the study: same audio, recognizer and reference, only the diarizer changes.

| pooled, % | DER | miss | FA | conf | WER | cpWER | WDER |
|---|---|---|---|---|---|---|---|
| pyannote 3.1 | 23.74 | 11.39 | 2.90 | 9.46 | 51.86 | 57.64 | 13.45 |
| DiariZen | 18.42 | 11.16 | 2.89 | 4.37 | 50.46 | 51.58 | 9.33 |
| oracle | 0 | 0 | 0 | 0 | 51.51 | 51.70 | 5.44 |

- **A natural experiment by accident**: DiariZen leaves miss (11.4 -> 11.2) and
  false alarm (2.90 -> 2.89) untouched and halves confusion. cpWER falls 6.1
  points, WER 1.4.
- DiariZen's cpWER is again **below the oracle's** (51.58 vs 51.70), corpus-wide.
- **Across clips**, DiariZen's own confusion slope is lower: 0.77 [0.58, 0.94].
  Its remaining confusion sits in the hard, overlapped clips where the price is
  lower (the saturation in `profile_confusion_by.csv`). Quote the within-clip
  1.20 as the estimate; the across-clip number is confounded by which clips
  confusion lands in.
- **Transfer** (`transfer_crossfit`: grouped folds, trained on pyannote clips of
  other recordings, needed because no recording is left uncovered): reference-
  based ΔcpWER R² 0.32 [0.17, 0.45] on DiariZen vs 0.75 on pyannote, with a
  *lower* absolute error (4.0 vs 4.5 points, bias ≈ +1). Reference-free fails
  outright (R² −0.86); DER alone −0.15. Output-shape features are
  diarizer-specific — now on 1,161 clips, not 94.

### Second diarizer: DiariZen — Hindi only so far (2026-10-08)

**A fifth interpreter, `.venv-diarizen`** (Python 3.10, torch 2.1.1+cu121), with
DiariZen and its pyannote 3.1.1 fork vendored under `third_party/DiariZen`
(both gitignored). Checkpoint `BUT-FIT/diarizen-wavlm-large-s80-md`
(CC-BY-NC — research use only; say so in the paper). WavLM segmentation + VBx
clustering, config as shipped. Chosen because `speaker-diarization-community-1`
is gated for this HF account and Sortformer caps at 4 speakers.

Two-step, because it cannot share an interpreter with IndicConformer:

```
.venv-diarizen/Scripts/python.exe scripts/run_diarizen.py --languages Hindi --batch-size 16
.venv/Scripts/python.exe scripts/run_inference.py --system diarizen --languages Hindi
.venv/Scripts/python.exe scripts/score_stage1.py --system diarizen --languages Hindi --out data/clip_scores_diarizen.parquet
.venv-ml/Scripts/python.exe scripts/build_features.py --system diarizen
.venv-ml/Scripts/python.exe scripts/run_second_diarizer.py --system diarizen
```

**`score_stage1.py` defaults `--out` to `data/clip_scores.parquet` — the
baseline's file. Always pass `--out` for any other system.**

**The shipped batch size (32) does not fit a 12 GB card.** It fills VRAM, Windows
pages it to system memory, and RTF goes from 0.05 to 1.0 with the GPU at 98%
utilisation and 79 W. Batch 16 runs at RTF 0.05 in 10.5 GB. Output at batch 8
was compared with batch 32 on three clips: identical turns, boundary difference
exactly 0.0. `src/stored_diar_system.py` inherits `BaselineCascade.run`, so the
ASR half is the baseline's code path and the existing oracle is a valid floor.

Hindi, 94 clips / 64 recordings, same ASR, same audio:

| | DER | miss | FA | conf | WER | cpWER | WDER |
|---|---|---|---|---|---|---|---|
| pyannote 3.1 | 22.70 | 11.43 | 2.89 | 8.38 | 42.95 | 47.92 | 10.26 |
| DiariZen | 18.05 | 10.10 | 3.43 | 4.53 | 42.08 | 42.80 | 7.57 |
| oracle | 0 | 0 | 0 | 0 | 43.46 | 43.77 | 5.43 |

**The headline: the cost of confusion replicates, under the cleanest design we
have.** Per clip, (DiariZen − pyannote) change in degradation regressed on the
change in each component — same audio, recognizer and reference, so nothing
about the conversation can confound it:

| | ΔcpWER per point | ΔWDER per point |
|---|---|---|
| confusion | **1.33** [1.13, 1.56] | **1.02** [0.89, 1.14] |
| miss | 0.22 [−0.25, 0.72] | −0.39 [−0.84, 0.05] |
| false alarm | 0.83 [−0.46, 1.65] | 0.83 [−0.35, 1.46] |

Against 1.19 and 1.04 from pyannote across the whole corpus. Halving confusion
(8.4 -> 4.5) is what moved cpWER by 5 points; miss and FA barely differ between
the two systems and neither has a detectable cost.

**Transfer of the predictor is partial — do not overstate it.** A model fitted on
pyannote clips of *other recordings* predicts DiariZen's damage on Hindi with the
same absolute error as it predicts pyannote's (MAE 0.034 vs 0.035, bias ≈ 0) but
far lower R²: full_reference 0.53 vs 0.86, components 0.32 vs 0.80, with CIs on
the DiariZen side that reach below zero. DiariZen leaves much less damage to
explain (sd of ΔcpWER 0.07), so R² falls while calibration holds. **The
reference-free model does not transfer at all** (R² −0.5): output-shape features
are specific to the diarizer that produced them. DER alone also fails (−0.11).

**DiariZen's cpWER on Hindi is *below* the oracle's** (42.80 vs 43.77), and both
real systems beat the oracle on WER. The oracle transcribes reference utterances
one at a time — median 1.8 s — and so gives the recognizer less context than a
merged diarizer turn does. It is a perfect *diarization*, not an upper bound on
the cascade. Consequence: mean ΔcpWER for DiariZen is +0.35 pp, i.e. the
"degradation" target bottoms out near zero and goes negative for half the clips.
State this wherever the oracle is described as a floor.

Limits: one language, 64 recordings. Extending to all 22 is ~9 GPU hours
(diarization RTF 0.05, ASR 0.03) and resumable per clip.

### The reframed manuscript — first draft, 2026-10-08

`Diarization_Errors_Downstream_Cost_DRAFT.docx` (repo root), built by
`.venv-ml/Scripts/python.exe scripts/manuscript_v2/build.py` (`sections_a.py`
§1–§4, `sections_b.py` §5–§8 + references). ~5,750 words, 11 tables, MIKE's
eight-section outline with §4.5/§6.3 turned into the error-profile analysis and
a negative result on regimes. `scripts/manuscript/` (the first paper) is
untouched. Numbers are literals, as before.

Open items, all marked in the file as red `[DRAFT NOTE]` paragraphs:
- **Title** is a working one ("…Attribution Errors: Measuring and Predicting the
  Downstream Cost…"); the user has not chosen.
- **Authors** placeholder.
- **References** [2], [3], [6], [13]–[19] were written from memory and need
  checking; the rest were verified against the papers.
- **No new figures yet.** Only fig11 from the first paper is embedded. Needed:
  dose-response by component, feature-set comparison, transfer, length split.
- §6.9 (DiCoW) is a stub until that run finishes.

### Rule-defined failure profiles, predicted without a reference — 2026-10-08

`src/profiles.py`, `scripts/run_failure_profiles.py` -> `reports/failure_profiles_*.csv`,
`tests/test_profiles.py`. `.venv-ml`, CPU, ~5 min. The answer to "the outline
wants regimes": **defined** from the component analysis, never called discovered.
Rule: confusion < 4% is `low_confusion`; above it a clip is named after its
largest DER component.

- **The 4% floor is data-derived (same corpus) and checks out**: best hinge knot
  4.5% [3.0, 8.0] for ΔcpWER, 4.0% [2.0, 5.0] for ΔWDER.

| profile | clips | recordings | confusion | ΔcpWER | severe | share of damage |
|---|---|---|---|---|---|---|
| low_confusion | 390 | 247 | 1.6% | −0.3 | 1.5% | −1% |
| confusion_led | 290 | 234 | 20.2% | +20.9 | 76% | **83%** |
| miss_led | 462 | 149 | 8.9% | +4.0 | 15% | 17% |
| false_alarm_led | 19 | 19 | 7.9% | +10.7 | 47% | 2% |

- **A quarter of clips hold five-sixths of the damage.** `miss_led` is the
  largest group and comes from only 149 recordings — the recording-concentration
  caveat applies to it.
- **Reference-free, the system can estimate its own errors** (boosted, grouped CV):
  miss R² **0.64**, confusion **0.57** [0.52, 0.65], false alarm 0.28. Context
  alone (condition + family) gives 0.03 for confusion. Confusion above the floor:
  AUROC **0.89** [0.86, 0.92].
- **Uncertainty earns its place here more clearly than for degradation**:
  confusion from uncertainty alone 0.53 boosted (0.32 linear) vs 0.46 from output
  shape, and held-out-condition transfer for confusion goes 0.24 -> **0.51**.
  Miss and false alarm do **not** transfer across conditions (0.18, −0.33).
- **Three-way profile classification**: accuracy 0.70, balanced accuracy **0.69**
  [0.66, 0.72] against 0.33 prior and 0.47 context-only. 29% of confusion-led
  clips are called miss-led. Stated plainly: the label is a thresholded version
  of the regressions above and adds nothing to them; it exists for description.
- The 19 false-alarm-led clips are folded into their next-largest component for
  the classifier. That rule was changed after the first run (as its own class:
  balanced accuracy 0.51 over four classes, zero recall on it).
- **Routing through the estimated components does not beat predicting damage
  directly**: ΔcpWER R² 0.43 from the three estimates vs 0.47 direct. Do not
  claim a two-stage model helps.

### The MIKE 2026 submission — 10-page LNCS cut, 2026-10-08

"MIKE" is the venue: Mining Intelligence and Knowledge Exploration 2026, IIIT
Bhubaneswar, Springer LNAI. Rules read from mike.org.in/2026: **10 A4 pages
including figures, tables and references; double-blind; LNCS/LNAI format;
Microsoft CMT; deadline 2026-10-09 23:59**, camera-ready 2026-11-03 / 11-09.

`MIKE2026_submission.docx` (+ `.pdf`, repo root) is built in Word format by user
decision (no LaTeX on this machine):

```
.venv-ml/Scripts/python.exe scripts/manuscript_lncs/make_fig.py   # Fig. 1, dose-response
.venv-ml/Scripts/python.exe scripts/manuscript_lncs/build.py      # text lives in content.py
pwsh scripts/manuscript_lncs/check_pages.ps1                      # Word's page count + PDF
```

- It is a cut of the full draft above, not a second source of numbers: 6 tables,
  1 figure, 21 references. Section 6.3 carries the failed clustering *and* the
  rule-defined regimes with their reference-free prediction (added the same day;
  the feature-tier table and the triage sentence were cut to make room). SHAP and the uncertainty
  detail are a paragraph each; DiCoW appears only as future work.
- 2026-10-09: Section 6.5 and the abstract now use the all-language DiariZen
  result (1.20 within clips, Table 5 corpus-wide); the "one language" limitation
  and that future-work item are gone. Copies of the Hindi-only version are in the
  session scratchpad only. Tables 2 and 3 sit *after* the paragraph that follows
  them, because Word left a half-page gap when they did not fit.
- **It sits at exactly 10 pages with about nine lines to spare.** Run
  `check_pages.ps1` after any edit. Word does not float tables, so moving one
  can cost half a page of white space.
- **Anonymous by construction**: no authors, affiliation, acknowledgments or repo
  link, and the file metadata is set to "Anonymous". Restore for camera-ready.
- Table 2 mixes two aggregations and says so: the system rows are pooled (oracle
  cpWER **51.70**; pooled cost WER +0.34 / cpWER +5.94 / WDER +8.01), the cost row
  is the mean per-clip difference (+0.64 / +6.90 / +8.73), which is what the
  intervals and the prediction target are. The full draft's Tables 2 and 3 have
  the same mismatch without the label.
- Reference metadata for the arXiv entries was checked against the arXiv API;
  [2], [3], [6], [13]–[18] and [21] are still from memory.

**Utterance length is a separate problem from confusion**
(`scripts/run_length_split.py` -> `reports/length_split_*.csv`). An earlier
summary in chat called them "the same problem seen from two sides"; the split
says otherwise. Of what a point of clip-level confusion costs, **62% is paid
through 10+ word utterances and 0.6% through one-word ones**. The misattribution
rate of 5+ word utterances rises ~1.1 points per point of confusion; that of
one-word utterances does not rise at all (slope −0.40 [−0.62, −0.16]) — they are
wrong 77% of the time regardless, 56% even with no overlap. Confusion is long
turns given to the wrong person; lost interjections are something else that DER
barely sees.

### Which recognizers / techniques are worth testing next — checked 2026-10-08

Model-card facts read from the HF API and READMEs, benchmark numbers from the PDF.

- **No open recognizer beats IndicConformer on Indian languages.** Voice of India
  (arXiv:2604.19151, Apr 2026), WER on Hindi: IndicConformer **8.2**, omniASR
  LLM-7B 13.7, omniASR LLM-1B 14.9; IndicConformer is ahead in almost every
  language and is in their top tier with Sarvam and Gemini 3 Pro. With Qwen3 and
  Whisper already tried, **swapping in another single-speaker recognizer is not
  worth GPU time.** Our WER of ~43 on Hindi is the conversations (overlap,
  far-field, short turns), not a weak model. This retires "our ASR is weak" as
  the reading of the high WER — say that it is a hard corpus instead.
- **DiCoW v3.3** (`BUT-FIT/DiCoW_v3_3`, CC-BY-4.0, 3.6 GB, Whisper
  large-v3-turbo base): target-speaker ASR *conditioned on the diarization*,
  built to transcribe one speaker through overlap. Designed around DiariZen.
  Trained on English (AMI, NOTSOFAR, LibriMix); authors report multilingual
  ability is retained. This is the one that changes the mechanism: our cascade
  cannot recover overlapped or short interjected speech even with perfect
  boundaries, and this is the open method aimed at exactly that. Risk: Whisper
  translated Telugu/Malayalam to English here — Hindi and Urdu were fine.
- **VibeVoice-ASR** (`microsoft/VibeVoice-ASR`, MIT, ~9B params, 17 GB): joint
  diarization + ASR + timestamps, Hindi in its language list (Tamil is not).
  Would give a joint-system row. **Does not fit 12 GB** unquantized.
- omniASR: Apache-2.0, 1,600+ languages, LLM-1B needs ~6 GB — runnable, but
  worse than IndicConformer per the benchmark above. Pingala (Shunya Labs):
  gated, "other" licence, vendor-reported numbers only. Skip both.

### Literature check for the reframe — 2026-10-07, read from the PDFs

Two papers pre-empt the claim that diarizer confidence locates diarization
errors. **Both must be cited, and neither measures any ASR outcome** (zero
occurrences of WER / cpWER in either text):

- **Chowdhury, Misra, Fuhs, Woszczyna — "Investigating Confidence Estimation
  Measures for Speaker Diarization" (arXiv:2406.17124, Interspeech 2024).**
  Segment-level confidence from embedding geometry; silhouette score is their
  best method, which is the same idea as our assignment margin. AMI and a
  doctor-patient set. Result: lowest-10%-confidence segments hold ~30% of
  diarization errors. Evaluated as DER-vs-coverage only.
- **Plaquet & Bredin — "On the calibration of powerset speaker diarization
  models" (arXiv:2409.15885).** Top-label confidence of the pyannote powerset
  model "can be used to reliably predict high-error regions". Same model family
  as our baseline, same signal as our posterior entropy.

So: *uncertainty flags diarization errors* is **not ours**. What remains ours is
(a) the target — downstream speaker-attributed ASR degradation, measured by an
oracle intervention, (b) clip-level prediction with held-out language and
condition, (c) the comparison against what the reference would have told you,
(d) 22 Indian languages. A turn-level analysis must use *misattributed words* as
its outcome, not diarization error, or it replicates these two papers.

**The "which error type hurts ASR" belief now has citable sources — both
assert it, neither measures it.** Found in the second pass; quotes read from the
PDFs.

- **Taherian & Wang, "Multi-channel Conversational Speaker Separation via Neural
  Diarization" (arXiv:2311.08630), §V-B.** "Of the three diarization errors …
  the first two [missed speech, confusion] are particularly detrimental for ASR
  … false alarm errors do not contribute to cpWER because ASR systems do not
  generate recognition hypotheses for silent frames." Stated as reasoning to
  justify a threshold choice on LibriCSS; no component-level measurement. (An
  earlier search summary misattributed this sentence to arXiv:2506.05796.)
- **Boeddeker, Cord-Landwehr, Haeb-Umbach, "Once more Diarization" (arXiv:
  2406.03155, Interspeech 2024).** "While missed or falsely detected speech at
  most result in errors for a single speaker, speaker confusions result in word
  errors for two speakers." They also use an **oracle segment-level speaker
  assignment** as a cpWER lower bound and report fixing ≥40% of confusion-caused
  word errors on CHiME-6 / DiPCo / LibriCSS. Closest prior use of an oracle to
  price confusion; cite beside the causal decomposition. Theirs is an oracle
  over *labels of fixed segments*; ours replaces boundaries and labels.

Our RQ2 result is the measurement these lack, and it **partly disagrees with
Taherian & Wang**: on this corpus miss has almost no effect on attribution error
(β +0.005, p 0.057; 2% of SHAP), and false alarm ranks *first* on WER. Frame it
as "commonly reasoned, here measured", not as a refutation — different data,
different ASR, and their claim is about cpWER on separated signals.

Also checked:
- **Lanzendörfer et al., "Benchmarking Diarization Models" (arXiv:2509.26177).**
  Five systems, four datasets, en/zh/de/ja/es; "failure modes" analysis by DER
  component — miss first, then confusion at high speaker counts. No ASR metric
  anywhere, no Indian language, no clustering into regimes. Prior use of the
  phrase "failure modes" for diarization; ours are data-driven and tied to cost.
- **DISPLACE 2023 summary (arXiv:2311.12564).** For *speaker* diarization on
  Indian code-mixed speech the miss component is the largest, as in all 22 of
  our languages. The line "shorter duration code-mixed instances is the primary
  source of error" is about **language** diarization — do not cite it for
  speaker diarization, as a search summary did.

**Process note, again.** Two of six search summaries in this pass attached a
real quote to the wrong paper or the wrong task. Every citation above was
confirmed by grepping the PDF text.

## STATUS — read this first (updated 2026-09-06)

**All analysis stages COMPLETE. The manuscript is written. Two live items: the
Qwen3-ASR swap on Hindi (running), and the parenthetical-gloss correction (found
2026-09-06, implemented, and it retracts a documented claim — read that section
before touching any WER number).**

**Environment trap found the hard way, 2026-09-06:** `uv run` synchronises the
project environment first, and **without the extras** it resolves the *default*
environment. Doing that bumped `huggingface-hub` past transformers 4.x's `<1.0`
ceiling and left `import transformers` and `import pyannote.audio` raising in
`.venv` while everything else kept working. `pyproject.toml` now pins
`huggingface-hub<1.0` so that exact bump cannot recur, but the rule stands:
**always `uv run --extra gpu --extra validate …`**, never bare `uv run`. The
manuscript build command in `scripts/manuscript/README.md` was the culprit and
has been fixed. Do not add a `qwen3` extra to `pyproject.toml` — putting
transformers 5.x into uv's universal resolution is what started it; the pins live
there as a comment instead.

Branch `stage1-inference`, pushed through `131b597`. All inference is on disk.

### Qwen3-ASR — BUILT AND RUNNING (2026-09-06)

`src/qwen3_system.py`, interpreter `.venv-qwen3`, registered in
`run_inference.py` as `qwen3` (and `qwen3_oracle`). Hindi run in progress.

**Diarization is identical by construction, not by verification.** WhisperX
re-ran pyannote and we checked the timeline came out bit-identical. This system
removes the possibility of divergence instead: it reads the **stored** baseline
turns from `data/hyp/baseline/<Language>.parquet` and only re-transcribes them.
DER, miss, FA and confusion are equal by identity — verified on the first clips —
and `.venv-qwen3` never loads pyannote, torchaudio or onnxruntime at all, so none
of the shadowing traps below can fire in it.

**Two claims in the old plan were wrong; both were checked against the model
cards rather than assumed:**

- *"Predicts timestamps natively, so no separate forced aligner is needed."*
  **False.** Qwen3-ASR emits `language <NAME><asr_text>…` — text only. Timestamps
  need a separate checkpoint, `Qwen3-ForcedAligner-0.6B`, covering 11 languages
  (zh, en, yue, fr, de, it, ja, ko, pt, ru, es) — **Hindi is not among them**. The
  same aligner wall that held WhisperX to 2 of 22 languages applies here.
  It does not block the experiment: the cascade transcribes per diarization turn,
  so every word inherits its speaker by construction, and WDER needs word *order*
  and *speaker*, never word *times*. Only §4.3 needs times; they are interpolated
  within each turn (`word_time_source="interpolated_in_turn"`), so for this system
  the E1–E4 taxonomy is **secondary and approximate** and the correlations are not.
- *"A strong ASR, so this finally tests the good-recognition regime."* **It is not
  strong on this corpus.** On 37 clips: WER 36.81 vs baseline 37.60 raw, and
  **31.15 vs 30.68 gloss-stripped — no better.** Qwen3-ASR-1.7B scores 5.59 mean
  WER on the Open ASR Leaderboard and lands level with IndicConformer here.
  The strong-ASR question stays open, and §9 must still say so.

**What it does establish** (37 clips, DER bit-identical to baseline):

| | baseline | qwen3 |
|---|---|---|
| DER → WER | +0.637 | +0.657 |
| DER → WDER | +0.934 | +0.914 |
| confusion → WDER | +0.948 | +0.918 |
| miss → WDER | +0.704 | +0.691 |

Every qualitative claim survives a second independent recognizer under a *cleaner*
control than WhisperX had. That is worth reporting even though the WER did not move.

**Real headroom exists and is not ours to claim**: on identical clips,
gloss-stripped, Sarvam's API scores **18.55** (Hindi) and **31.72** (Tamil) against
our **30.68** and **53.26**. Our ASR is genuinely weak; that part is the model.

Sizing: 10,278 merged spans, 11.07 h of span audio, RTF ~0.43 on clip duration,
~4.5 h for Hindi. Unbatched on purpose — CLAUDE.md's own measurement shows batch
size alone shifts 13–22% of transcripts, which §4.3 cannot absorb.

Next: `qwen3_oracle` on Hindi (~4 h) for this system's **own** WDER floor. The
floor scales with the recognizer's word counts (r = +0.680 vs WER), so the
IndicConformer floor cannot be reused, and without it the Qwen3 correlations
cannot be set beside the baseline's floor-corrected +0.755.

### Manuscript

`Beyond_Benchmark_Scores_Diarization_ASR_Error_Propagation.docx` in the repo root
is the current draft — **untracked in git, and it was open in Word at last check**
(a `~$` lock file exists; close Word before regenerating). ~14,500 words, 11
embedded figures, 13 tables. It was rebuilt on 2026-09-06 from the Stage-0-era
draft, which had described the study as unexecuted and carried empty reporting
templates for results we now have.

Regenerate with the scripts in the session scratchpad (`build_paper.py`,
`part2.py`, `part3.py`, `part4.py`, `runner.py`) — **these are outside the repo
and will be lost.** If the document needs to survive as reproducible artifact,
move them into `scripts/` first.

### Literature check — done 2026-09-06, and it changed one claim

The core contributions survive external scrutiny. Two do not survive unamended:

- **The duration-weighting finding is partly pre-empted.** `BER: Balanced Error
  Rate for Speaker Diarization` (arXiv:2211.04304) already proposes a
  segment-level error rate on exactly our reasoning — "errors in short utterances
  or segments tend to be overwhelmed by longer ones". **Cite it, and narrow the
  claim**: what is ours is the extension to the *downstream propagation taxonomy*
  (E4 41.19% by count vs 15.06% by duration on speaker-attributed error), not the
  general insight about duration weighting. The manuscript currently calls §6.6
  "the result with the widest scope" — that overclaims and must be softened.
- **DI-cpWER is not ours.** von Neumann et al., `Word Error Rate Definitions and
  Algorithms for Long-Form Multi-talker Speech Recognition` (arXiv:2508.02112)
  proposes it. Our contribution is the independent corroboration against the
  oracle (6.44 vs 5.94 pp). Add the citation.

Still novel after checking: the component regression (RQ2 — the intuition that
confusion dominates is asserted in industry blogs, never measured), the
oracle causal decomposition, the segment-level E1–E4 taxonomy, the WDER
measurement floor, and the WDER-definition discrepancy in the benchmark.

**No open joint diarization+ASR system exists for Indian languages.** Checked:
MOSS-Transcribe-Diarize 0.9B (joint, Apache-2.0, but only Urdu among South Asian
in its verified language list) and NVIDIA Sortformer (English-trained, caps at 4
speakers — our corpus averages 3.97 with 406 clips at 5+, and its ASR partner
Parakeet has no Indic). This absence is worth one sentence in the paper. Do not
spend more time hunting; the Sarvam API validation already supplies a joint
reference point.

**Process warning.** During that literature check, WebFetch returned a confident
summary claiming arXiv:2508.02112 had already published our WDER floor finding,
with a quoted sentence attributed to its Section 4. Reading the PDF showed **zero
occurrences** of "WDER", "floor" or "segmentation density" — the summary was
fabricated. Verify every literature claim against primary text before acting on
it.

### Prior status (2026-08-25) — all still true

| system | clips | wall | RTF | scored to |
|---|---|---|---|---|
| `baseline` | 1,164 / 22 langs | 4.76 h | 0.0441 | `data/clip_scores.parquet` |
| `oracle_diar` | 1,164 / 22 langs | 2.45 h | 0.0227 | `data/clip_scores_oracle.parquet` |
| `whisperx` | 254 / 4 langs | 1.68 h | 0.0661 | `data/clip_scores_whisperx.parquet` (Hindi+Urdu only) |
| `sarvam_api` | 40 / 2 langs | — | — | `data/clip_scores_sarvam_api.parquet` |

Zero inference failures anywhere. Regenerate any of it with
`scripts/run_inference.py --system <name> --all` (resumes; `--dry-run` to check).

### Headline results so far

**§6.1 baseline, pooled over 1,164 clips / 590 recordings / 107.7 h:**
`DER 23.74 = miss 11.39 + FA 2.90 + conf 9.46`, `WER 51.85  CER 44.00  cpWER 57.64  WDER 13.45`.
DER and cpWER land inside the published eight-system spread (DER sits between AWS
23.5 and Deepgram 32.0).

**§6.2 the contrast** (recording-clustered CIs, floor-corrected where noted):
DER→WER **+0.413**, DER→WDER **+0.885 raw / +0.755 corrected**. The difference
r(DER,WDER) − r(DER,WER) = **+0.472, 95% CI [+0.408, +0.543]**.

**RQ2**: speaker confusion dominates — confusion→WDER **+0.891** corrected, vs
miss **+0.086** and FA **+0.335**. Miss's apparent effect was almost entirely the
WDER measurement artifact.

**The causal decomposition** (oracle vs baseline, identical ASR and audio):
diarization costs **+0.34 WER (0.7%)** but **+8.01 WDER (59.5%)**. Intervention,
not correlation.

**§4.4 taxonomy**, 98,537 segments (7,602 zero-word excluded, 7.7%; 90,935
classified): E1 **9.71%** / E2 **47.03%** / E3 **2.06%** / E4 **41.19%** by count;
18.18 / 65.92 / 0.84 / 15.06 duration-weighted. Pure attribution error (E3) is
rare; **compound failure (E4) dominates**. Conditional: P(speaker wrong | ASR
correct) 17.5%, P(speaker wrong | ASR wrong) 46.7% — the two failures co-occur,
~2.7x. (These are the post-tie-break-fix values; anything quoting E4 42.94 or
E1 9.67 predates that fix and is wrong.)

**The overlap cliff** (graded, not the any-touch flag): speaker-correct 75% /
84% / 75% / **28%** across none / touch / partial / heavy. With perfect
diarization the heavy stratum is **99.81%**, so the collapse is entirely
diarization's doing.

**Duration-weighting hides the failures** — E4 is **41.19%** by count but
**15.06%** by duration, concentrated in short segments (~72% at 1 word → ~12% at
10+). The benchmark paper reports everything duration-weighted. Strong, but see
the literature check above: the general insight is pre-empted by BER
(arXiv:2211.04304) and only the extension to the downstream taxonomy is ours.
Cite BER and phrase accordingly.

### What is done

- Stage 0 audit + both gates (`src/corpus_stats.py`) — `data/clip_meta.parquet`.
- Metrics (`src/score.py`): DER+components, WER, **CER**, cpWER, **DI-cpWER**,
  WDER (+ `wder_benchmark`).
- Systems: `src/asr_diarize.py` (`BaselineCascade`, `OracleDiarizationCascade`),
  `src/whisperx_system.py` (`WhisperXCascade`).
- **Stage 2**: `src/align.py` + `scripts/build_alignment.py` →
  `data/segment_alignment.parquet` and `…_oracle.parquet`, 98,537 rows each.
- **Stage 3 code**: `src/stats.py` — cluster bootstrap, the §6.2 contrast,
  mixed-effects `component_model`, `wder_floor_correction`, per-family CIs.
- 126 tests pass (`tests/test_align.py` is new, 39 of them).
- Scoring chain validated against Sarvam's API on **two** language families.

### What is next, in order

1. **The Qwen3-ASR swap on Hindi** — see "The one thing to do next" above.
2. **Fix the two citations** the literature check surfaced: cite BER
   (arXiv:2211.04304) and narrow §6.6; cite von Neumann et al.
   (arXiv:2508.02112) for DI-cpWER.
3. **fig01** is a matplotlib placeholder. The framework schematic deserves a
   hand-drawn vector version; the placeholder has the stages right and serves as
   a spec.
4. **Move the manuscript build scripts into `scripts/`** if the document is to be
   a reproducible artifact rather than a one-off.

Done and committed since the last status: Stage 3 as a deliverable
(`scripts/run_stats.py` → `reports/stage3_*.csv`), all 11 figures
(`src/figures.py`, `scripts/make_figures.py`), the §7 case studies
(`scripts/case_studies.py` → `reports/case_studies.md`), §2 Related Work and the
§2.6 gap table (in the manuscript), and `docs/WRITING_HANDOFF.md`.

### Deprioritized, with reasons

- **NeMo Sortformer** — the Sarvam validation did its job (cpWER within 1 point on
  two families). A third system for gate calibration is redundant.
- **Extending WhisperX coverage with IndicWav2Vec aligners** — pointless: the
  blocker is Whisper translating to English, not alignment.
- **The overlap-threshold intervention** — real and diagnosed (the system
  reproduces only **76%** of reference overlap, and miss is the top DER component
  in all 22 languages), but it is a §8 extension. Close the diagnostic analysis
  first. Tune on `data/splits.csv` dev only, ship as a *separate* system.

### Open items

- ~~Second validation language~~ **DONE 2026-08-25: Tamil, 20 clips, 0.89 h.**
  cpWER 47.02 vs published 48 — the chain reproduces on a second family. It also
  **refuted** the earlier "their WDER is the variant" claim; see the WDER section
  below. Sarvam credits are now spent.
- **NeMo Sortformer** gate-calibration system is still unbuilt, so the Stage 1
  gate is a range check. The Sarvam validation substitutes for it in practice.
- **WhisperX** robustness system (Stage 5). Install via `--extra whisperx` in a
  SEPARATE env — see the environment warnings.

### Environment gotchas that will bite you

- Always `$env:PYTHONUTF8="1"` on Windows.
- Sync with **both** extras: `uv sync --extra gpu --extra validate`. Running
  `--extra validate` alone **uninstalls torch/pyannote**.
- Never install `faster-whisper` into this env: it pulls plain `onnxruntime`,
  which shadows `onnxruntime-gpu` and silently drops IndicConformer to CPU. If
  `ort.get_available_providers()` lacks `CUDAExecutionProvider`, that is why —
  fix with `uv pip install --reinstall onnxruntime-gpu`.
- `meeteval` needs `$env:CL="/std:c++20 /EHsc"` to build.
- meeteval's "Assuming sort=False because timestamps are missing" is benign.

## WDER has a measurement floor — measured, and it is not constant

Scoring `oracle_diar` — whose hypothesis segments carry **bit-identical boundaries
and speaker labels** to the reference (verified: identity permutation, exact
times) — gives corpus **WDER 5.44, not 0**. No attribution error exists there to
measure; every word is emitted inside a reference segment and inherits its speaker
by construction.

The residue is an artifact of WDER's definition. It aligns *concatenated* word
sequences, so whenever the ASR emits a different number of words inside a segment
than the reference holds, the alignment slips across the boundary and pairs words
belonging to adjacent speakers.

That would be harmless if constant. It is not — it scales with the very variables
this study conditions on: spurious WDER runs **1.73 (sparsest segment-density
quartile) to 10.15 (densest)**, with r = +0.714 against overlap ratio and +0.680
against WER.

**So overlap inflates DER and independently inflates the WDER artifact,
manufacturing correlation between them.** Correcting it (`stats.wder_floor_correction`,
which subtracts each clip's own oracle score) moves our numbers materially:

| | raw | floor-corrected |
|---|---|---|
| DER → WDER | +0.885 | **+0.755** |
| confusion → WDER | +0.909 | **+0.891** |
| miss → WDER | +0.331 | **+0.086** |
| FA → WDER | +0.317 | +0.335 |

The headline survives and RQ2's answer is unchanged — but **miss's apparent effect
was almost entirely the artifact**. Report every WDER as excess-over-oracle and
state the floor. Pooled: raw 14.57 = 5.84 floor + 8.95 genuine.

Consequence beyond this study: **any cross-system WDER comparison where systems
segment differently is confounded by this floor**, the benchmark paper's Figure 2
included. Worth a paragraph in §5.4 — it is a contribution, not just a caveat.

### The tie-break bug this caught (fixed, regression-tested)

`align.dominant_hyp_speaker` picked the argmax hypothesis speaker by time. Where
speech overlaps, a long turn routinely spans a short utterance **completely**, so
both speakers cover 100% of the reference segment and `max()` decided by dict
insertion order — a coin flip.

On oracle, which must score ~100% everywhere, this marked **25,148 of 37,500
heavily-overlapped segments wrong**, dragging that stratum to 32.94% while every
other stratum sat at 99.9%. It landed *entirely* in the heavy-overlap stratum,
which is exactly where §6.4's conclusions live — so it would have corrupted the
headline rather than merely adding noise.

Fixed by breaking exact ties toward the expected speaker: if the system says both
A and B speak throughout A's utterance, it *has* attributed A's speech to A; the
surplus speaker is a false alarm, already charged by DER, and must not be charged
twice. Oracle now scores 99.81–99.99% in every stratum.

**The lesson is the method**: the oracle system is not just a Stage-1 control, it
is a *correctness oracle for the analysis code*. Any stratum where a
reference-identical hypothesis scores below ~100% is a bug in `align.py`. Run
`build_alignment.py --system oracle_diar` after touching that module.

## WhisperX (Stage 5) — it ran, and the coverage is 2 languages, not 13

Lives in its own interpreter, `.venv-whisperx` (gitignored). **Never
`uv sync --extra whisperx`** — that resolves into the main venv and shadows
`onnxruntime-gpu`. Build it with `uv venv .venv-whisperx --python 3.11` then
`uv pip install --python .venv-whisperx …`. Run with
`.venv-whisperx/Scripts/python.exe scripts/run_inference.py --system whisperx …`.

Working pin set, every element forced by a failure that took a while to find:

| package | pin | why |
|---|---|---|
| `whisperx` | **3.3.1** | 3.8.6 requires the pyannote 4.x API |
| `pyannote.audio` | **3.3.2** | must equal the baseline's — see below |
| `speechbrain` | **<1.1** | 1.1.0's lazy `k2_fsa` explodes inside `inspect.stack()`, which lightning calls |
| `ctranslate2` | **>=4.5** | 4.4.0 wants cuDNN 8; torch cu128 ships 9 |
| `setuptools` | **<82** | 84 removed `pkg_resources`, which ctranslate2 imports |
| `onnxruntime-gpu` | (not plain `onnxruntime`) | without a CUDA provider pyannote falls back to SpeechBrain embeddings and demands `k2` |

Also needs `jiwer` (score.py imports it at module scope) and `hf-transfer`. The
VAD checkpoint needs `weights_only=False`, scoped to that one load by
`whisperx_system._relaxed_torch_load` — never process-wide.

### pyannote.audio 4.x silently swaps the model — do not upgrade

In 4.x, `SpeakerDiarization.__init__` defaults `segmentation`, `embedding` **and**
`plda` to `pyannote/speaker-diarization-community-1`, with `clustering="VBxClustering"`
replacing 3.1's agglomerative clustering. Asking for `speaker-diarization-3.1`
under 4.x gets a different model and a different clustering algorithm. It only
surfaced because community-1 is separately gated.

Had it loaded, the WhisperX row would have differed from baseline in **both** ASR
and diarizer, and diarizer effects would have been attributed to the ASR swap.
This is what the `pyannote.audio<4` pin protects. Verified with 3.3.2: WhisperX's
diarization is **bit-identical** to the baseline's (same segments, boundaries,
speakers), so the comparison is a genuine controlled ASR swap.

### The robustness finding: it holds

Same clips, same diarization (DER identical, 22.37), only the recognizer changed:

| | baseline | whisperx |
|---|---|---|
| DER → WER | +0.443 | +0.209 |
| DER → WDER | **+0.813** | **+0.717** |
| confusion → WDER | **+0.936** | **+0.787** |
| miss → WDER | +0.017 | +0.085 |

Every qualitative claim survives a different ASR *and* a different word-timing
mechanism, and the §6.2 contrast widens. §9 limitation 1 is retired for the
languages covered.

### Why coverage is 2, and the failure worth reporting

WhisperX ships wav2vec2 aligners for only `hi`, `ur`, `te`, `ml` of our 22
(verified against the installed `DEFAULT_ALIGN_MODELS_HF`, not the docs). Of those
four, **two are unusable**: Whisper large-v3 *translates to English* rather than
transcribing, despite `task="transcribe"` and an explicit language code (checked
both at `load_model` and at `transcribe`).

| | native script | English |
|---|---|---|
| Hindi | ~99% | 0% |
| Urdu | 100% | 0% |
| Telugu | 29-49% | 11-66% |
| Malayalam | **0%** | 61-100% |

The aligner then deletes the English, so Malayalam returned **11 words across 42
clips**. Inspected against the reference, the translation is genuinely accurate
for the first segments, then compresses, then collapses into a repetition loop
("Microsoft Microsoft Microsoft…"). Its timestamps also merge three reference
speakers into one segment.

**A tested hypothesis that failed**: code-mixing looked like the cause (the two
failures have the highest CMI of the four), but the within-language test refutes
it — r(CMI, native retention) is **+0.437 (Hindi, p=1e-5)** and **+0.242 (Telugu,
p=0.02)**, the wrong sign. Whisper's per-language training coverage is the likelier
explanation. Do not repeat the code-mixing claim.

Worth a paragraph in §8: a WER-only evaluation shows ~100% error and reads as
"Whisper is bad at Malayalam", when it actually performed a *different task*. Only
checking the output script reveals it.

**Whisper is also worse than IndicConformer here** — Hindi WER 65.80 vs 42.94,
CER 73.08 vs 44.31, and 40% fewer words (WhisperX's VAD chunking skips speech the
per-turn baseline catches). So this run did **not** extend the ASR-quality range
upward; the range tested is still WER 32-66, "bad to worse". The question of what
happens with a genuinely strong ASR remains open and belongs in §9.

## Deferred work — do not build now

`docs/deferred_downstream_study.md` holds an earlier spec for an LLM-downstream study (ASR errors → summarization/QA/action-item failures). It is **deferred, not cancelled** — we may return to it as an application-facing extension once the diagnostic paper lands. Two notes for whoever resumes it:

- Its Track D (native vs. Romanized script) was recorded here as **dead as specced**, on the grounds that the Romanized transcripts "were not released". **That is now known to be wrong (2026-09-06)** — see "both reference formats DID ship" below. The published schema does have one transcript field, but it carries both formats merged as parenthetical glosses, and `normalize.strip_gloss` / `normalize.gloss_spans` recover them separately. Track D is **revived and feasible**; it was never blocked by data availability, only by our reading of it.
- Do not interleave it with the current work. The diagnostic paper needs a frozen baseline and a clean analysis chain; bolting downstream LLM tasks on mid-stream muddies both.

## Dataset — verified, not assumed

`sarvamai/indic-diarbench` on HF. Public, not gated, CC-BY-4.0. Paper: arXiv:2607.23808 (Interspeech 2026).

**Real layout** (confirmed against the HF API, not the paper text):
- One **parquet config per language**, 22 configs, split `test` only. Path `<Language>/test-00000-of-00001.parquet`. ~12.06 GB total.
- Sizes range 120 MB (Kashmiri) to 1.38 GB (Bengali). Audio blobs are embedded in the parquet.
- **1,164 clips from only 590 distinct source recordings.** 47 recordings contribute >1 clip; one contributes 21.

**Schema** (identical across all 22 configs):

| Field | Type | Notes |
|---|---|---|
| `audio` | struct<bytes, path> | WAV 16 kHz mono, embedded |
| `recording_id` | string | `<language>_<nf\|ff\|itw>_<nnn>` |
| `language` | string | full name, e.g. `Hindi` |
| `annotated_transcript` | list<struct<speaker_id, transcript, start_time, end_time>> | the reference; **there is no RTTM file** |
| `dataset_type` | string | `Near field` / `Far field` / `In the wild` |
| `sample_id` | string | unique across all 1,164 clips — **the join key** |
| `num_speakers` | int32 | |
| `num_segments` | int32 | |
| `duration_seconds` | double | |

**Three nested units — say which one you mean, every time.** The dataset card and
the paper both use "recording" loosely, and it has caused confusion twice already:

| Unit | Key | Count | Min duration | What it is |
|---|---|---|---|---|
| recording | `recording_id` | 590 | — | one source session |
| **clip** / sample | `sample_id` | 1,164 | **3.8 s** | one dataset row; median 200.6 s |
| segment | — | 98,537 | **0.01 s** | one utterance in `annotated_transcript` |

No clip is shorter than 3.8 s. **Segments** routinely are: 34.8% are under 1 s and
16.2% under 0.5 s — backchannels ("हाँ", "हम्म", "जी"), which are real annotations,
not artifacts. They are also exactly what the paper reports the multimodal LLMs
missing ("small utterances like affirmations and interjections"). The dataset card's
`num_speakers` — "number of distinct speakers in the recording" — is likewise
per **clip**, not per recording.

**Consequences you must respect:**
- **No RTTM ships.** Build reference RTTM from `annotated_transcript` in `src/rttm.py`. Every DER number depends on this being right — hence the Stage 0 gate.
- **Clips are not independent.** Group by `recording_id` for any split, aggregate, or CI. Clips from one recording share speakers and channel. `recording_id` is a required column everywhere.
- **Transcripts contain inline `<noise>`-style tags.** Strip in normalization or WER inflates silently.
- **Transcripts are native-script with Roman-script English inline** — this is the code-mixing signal for §3.6/§6.8. Detect via Unicode block.

**Coverage is unbalanced.** Near-field: all 22 languages (~53 h). Far-field: top 8 only (~27 h). In-the-wild: 10 only (~28 h). Low-resource languages are near-field-only at ~1.1–1.6 h. **Cross-language comparison (§6.7) must be near-field-only** or condition mix is confounded with language.

## Published reference numbers (use as gates, do not re-derive)

Per-language overlap ratios and durations are in the dataset README — fetch and store as `data/reference_stats.csv`. Corpus overlap 12.8%; range 6.1% (Punjabi) to 24.7% (Maithili).

Duration-weighted baselines, benchmark paper Table 3 — **note there is no published WER**, so our WER is uncalibrated:

| Model | DER % | cpWER % | WDER % | Miss | FA | Conf |
|---|---|---|---|---|---|---|
| Sarvam | 16.0 | 38.8 | 33.1 | 6.3 | 3.9 | 5.9 |
| AWS Transcribe | 23.5 | 43.7 | 34.3 | 13.1 | 3.1 | 7.4 |
| Deepgram Nova-3 | 32.0 | 63.2 | 39.3 | 18.3 | 5.4 | 8.3 |
| Azure STT | 34.8 | 60.8 | 39.5 | 24.4 | 1.7 | 8.7 |
| ElevenLabs Scribe | 35.0 | 58.3 | 40.7 | 13.6 | 6.2 | 15.3 |
| AssemblyAI | 40.5 | 88.6 | 43.7 | 25.5 | 5.5 | 9.6 |
| GPT-4o | 36.2 | 83.1 | 40.4 | 17.7 | 3.8 | 14.7 |
| Gemini 3 Pro | 74.0 | 58.9 | 33.0 | 41.7 | 5.8 | 26.5 |

Facts from this table that shape the work:
- **WDER floors around 33% even for the best system** — the phenomenon exists at corpus level. Our job is explaining *how* it arises, not proving that it does.
- **Gemini 3 Pro inverts the ordering**: worst DER (74.0), joint-best WDER (33.0). Broken timeline, decent per-word attribution. The opening argument that DER is a poor proxy.
- Components sum to DER (6.3+3.9+5.9 = 16.1 ≈ 16.0), confirming the invariant `score.py` must assert.

### What the benchmark paper already published (do not claim as contribution)

Read `2607.23808v1.pdf` before writing any results section. Their analysis is **entirely duration-weighted aggregate, n=8 systems, never below language level**. Already published:
- DER decomposition into Miss/FA/Confusion (Table 3) — the docx lists this as a "major contribution"; it is not.
- Overlap ratio vs DER/WDER/cpWER (Figure 3), per-language cpWER/WDER heatmaps (Figure 2).
- "Dravidian near-field cpWER ~5pp above Indo-Aryan at comparable DER"; near-field-only languages worse than multi-condition ones.

Still open, and where our contribution must live:
- **Segment-level anything** (§4.3, §4.4) — they have none.
- **RQ2**: they report components *and* downstream metrics but never regress one on the other. Impossible at n=8; feasible at n=1,164 clips.
- **Confound control** (§4.6) — only marginal correlations published. Their own §5 confounds overlap with speaker count ("Telugu... highest overlap and 4.5 speakers per recording").
- **Code-mixing** (§6.8) — in their title and curation pipeline, never quantified or related to error.
- **Cascaded systems** — §4: "diarization-only models (e.g., Pyannote) are excluded." They benchmarked only joint systems.

**Positioning is deferred until we have our own numbers.** Do not rewrite contribution claims on speculation; produce Stage 0–3 results first, then revisit.

### RESOLVED 2026-09-06 — both reference formats DID ship, merged into one field

**This section previously said the opposite. It was wrong, and the correction
matters because it retracts a claim that was heading into §9.**

Their §3.2 says annotators produced **two** transcript formats — native-script,
and a normalized form with English in Roman script — and that **both are accepted
when computing WER**. This file used to conclude that only one shipped, and
therefore that "our cpWER/WER is scored against a strictly harder reference and is
biased upward" relative to their Table 3.

Both shipped. They are merged into the single `transcript` field as a
**parenthetical gloss**: the native-script word immediately followed by the
English original.

```
Hindi   उस टाइम(time) के ... राइटिंग्स(writings) ... एनहांस(enhance) करते थे
Tamil   ஃபர்ஸ்ட்(First) ... டோன்(Tone)ல ... எஸ்(Yes) மேம்(Ma'am)
```

`normalize.BRACKET_PATTERN` matches `<>`, `[]` and `{}` but **not** `()`, so the
parentheses fell through to the punctuation pass and `टाइम(time)` was scored as
**two** reference tokens. No recognizer emits the second one.

Measured (`scripts/script_convention_gap.py` → `reports/script_convention_gap.csv`):

| | |
|---|---|
| gloss spans, corpus | **153,463** |
| gloss share of reference tokens | **12.29%** |
| error rate on gloss tokens | **exactly 100.00%, all 22 languages** |
| WER | 51.85 raw → **45.06** stripped |
| cpWER | 57.64 → **52.13** |
| CER | 44.00 → **31.43** |

The exact 100.00% is what exposed it — a real acoustic error rate never lands
exactly on 100. Kashmiri uses no glosses (0.38% Latin) and moves 0.00 pp, which
is the control the script asserts on every run.

**Raw stays PRIMARY, by decision.** Sarvam's own API output reproduces their
published cpWER on two languages *only with glosses counted* (Hindi 28.81 vs 31,
Tamil 46.31 vs 48; stripped they give 18.55 and 31.72). So the benchmark scored
the raw field too. Our numbers are therefore **not** biased upward relative to
theirs — they are computed the same way, which strengthens the Stage 1 gate
rather than excusing it. Never repeat the "strictly harder reference" claim.

`score.py` reports both: `wer` / `cpwer` / `cer` (raw, primary, comparable) and
`wer_native` / `cpwer_native` / `cer_native` (gloss-stripped), via
`normalize.strip_gloss`. `normalize()` itself is deliberately unchanged, and
`tests/test_normalize.py` pins that with a regression test — changing it would
silently move every published-comparable number.

**What this does NOT change.** WDER scores only `equal`/`substitute` chunks and a
gloss token is always a *deletion*, so it never enters the metric. Corpus-wide:
DER **23.74 → 23.74** (no text involved), WDER **13.45 → 13.06**. On Hindi,
DER→WDER +0.825 → +0.828 and confusion→WDER +0.944 → +0.949. Every headline
claim — RQ2, the §6.2 contrast, the component ranking, the causal decomposition —
is untouched.

**Taxonomy, measured corpus-wide, not extrapolated.** Regenerate with
`scripts/build_alignment.py --system baseline --strip-gloss` →
`data/segment_alignment_nogloss.parquet` (90,913 classified, 22 fewer than raw
because a few segments were gloss-only).

| | raw | stripped |
|---|---|---|
| E1 successful | 9.71% | **14.25%** |
| E2 ASR-only | 47.03% | 42.50% |
| E3 attribution | 2.06% | 2.57% |
| **E4 compound** | **41.19%** | **40.68%** |
| P(spk wrong \| ASR correct) | 17.5% | 15.30% |
| P(spk wrong \| ASR wrong) | 46.7% | 48.90% |

**E4 moves −0.51 pp — "compound failure dominates" is unaffected**, and the
co-occurrence ratio *strengthens* from 2.67x to 3.20x. The overlap cliff is
unchanged to two decimals (75.42 / 83.58 / 75.32 / 28.23), as it must be: speaker
attribution involves no text.

**What it does change:** the WER-family absolutes, and the E1/E2 boundary
(E1 +4.54 pp, E2 −4.53 pp), because segments judged "ASR wrong" purely on gloss
tokens flip to correct. So "E1 is only 9.71%" understates success, and τ-based
classification is mildly artifact-sensitive at the E1/E2 line — nowhere else.

⚠ Earlier drafts of this section quoted **Hindi-only** figures (E4 41.11 → 40.59,
E1 14.61 → 21.55) which read as corpus-wide because Hindi's raw E4 (41.11)
happens to sit next to the corpus value (41.19). The table above is the corpus.

### Resolved: their "speakers per recording" means per *clip*

Their §5 near-field speaker counts match our **per-clip** mean for all five
published languages (Telugu 4.52 vs 4.5, Maithili 4.71 vs 4.7, Dogri 5.35 vs 5.3,
Santali 4.24 vs 4.2, Urdu 3.77 vs 3.8) and match none of them per source
recording. Their unit of analysis is the clip throughout, and they never account
for clips sharing a recording — which is exactly what §4.6's random intercept for
`recording_id` corrects. Telugu near-field is the sharp case: 46 clips, 22
recordings, and `telugu_nf_001` alone supplies 17 clips and 8 distinct speakers
that no single clip exposes.

### Resolved: the source paper's Telugu figure
§5 calls Telugu the highest-overlap language at 24.7% while Table 2 gives it 20.4%. **Both are correct** — §5 silently reports near-field only. Stage 0 measures near-field Telugu at 24.59% overlap with 4.5 speakers/recording, matching their §5 figures; all-conditions is 20.29%, matching Table 2. Useful confirmation that their language-level analysis is near-field-only, which is why §6.7 here must be too.

### Stage 0 measured facts (use these, they are verified)
- 1,164 clips / 590 recordings / 107.7 h. Near-field 781 clips (22 langs), far-field 173 (8), in-the-wild 210 (10).
- Overlap denominator is `speech_union`, confirmed against published values (MAE 0.20pp).
- **Recording concentration**: the top 10 recordings hold 17.1% of all clips; `hindi_nf_001` alone has 21. Effective n is nearer 590 than 1,164.
- Clip duration: median 201 s, mean 333 s, range 3.8–3,622 s. Only 2% under 60 s, so per-clip WER is stable — but always duration-weight aggregates.
- **Three clips have 1 speaker** (`marathi_030`, `odia_011`, `sanskrit_004`, all <12 s), contradicting the README's "2-9". Exclude them from speaker-confusion analyses — a single-speaker clip cannot be misattributed.
- The `[ ]` bracket convention is **not corpus-wide**: only 71/1,164 clips use it, 831 of 957 spans are Tamil, 865 of 957 in-the-wild. Treat annotator code-switch marks as a per-team artifact, not a label; the Unicode-script CMI is the primary measure.

### Supplementary unavailable
Their `DatasetSummary.csv` (referenced in §5 for language-wise near-vs-far-field results) is **not** in the HF repo — checked, 404. Recompute if needed.

## Systems (§3.7)

**Frozen primary baseline** — every headline number comes from this, unchanged after Stage 1:
- Diarization: `pyannote/speaker-diarization-3.1` (gated — accept terms on HF, needs `HF_TOKEN`)
- ASR: `ai4bharat/indic-conformer-600m-multilingual` — the only open model covering all 22 scheduled languages
- **Decoding: CTC, decided by measurement** (`scripts/compare_decoders.py`, 480 oracle
  segments across 6 languages spanning all four families). RNN-T is *not* better here:
  ΔWER +0.39pp with 95% CI [−1.49, +2.41] (cluster bootstrap by clip — includes zero),
  ΔCER **+5.43pp worse**, and 2.27x slower. Its internal LM emits fluent-but-wrong word
  forms, which WER hides and CER exposes (Bengali +13.5pp CER). Kashmiri and Santali do
  favour RNN-T, which is why the earlier 12-segment Kashmiri test pointed the wrong way —
  do not re-open this on single-language evidence.
- **Word timestamps come from the CTC greedy path over the model's own emissions**
  (`compute_timestamps="w"`), not an external aligner — no second model's errors enter
  the timings. RNN-T offers no timestamps at all. Encoder frame duration is **80 ms**,
  measured (`dur/0.08 + 1` frames exactly), because the repo ships no `FRAME_DURATION_MS`
  and its `from_pretrained` ignores `config.json`.
- The model is **given the language code**, never asked to infer it — oracle language
  information. Defensible (their per-language evaluation implies the same) but state it
  in §3.7; a real deployment on unlabelled Indic audio would not have it.

**Robustness system** — retires §9 limitation 1 ("results may depend on the selected baseline"), never mixed into headline numbers:
- WhisperX (`large-v3` + pyannote + wav2vec2 alignment). **Usable on 2 of 22
  languages, not the ~13 first assumed** — see the WhisperX section below. Report
  the coverage gap explicitly; it is large.

**Gate-calibration system** — a *joint* diarization+ASR system, architecturally comparable to the paper's benchmarked rows:
- NeMo Sortformer (+ Canary/Parakeet ASR). Needed because the benchmark paper **excluded cascaded pipelines**, so neither our baseline nor WhisperX has a comparable published row. This system is what makes the Stage 1 gate a real reproduction check rather than a range check. It also supports a cascaded-vs-joint contrast in §8.2.

### Scoring configuration — must match the paper exactly (their §4)
- **DER: no forgiveness collar, overlapping speech included.** `DiarizationErrorRate(collar=0.0, skip_overlap=False)`. Set explicitly; never rely on library defaults.
- All systems receive the **same single-channel mixed audio**, including near-field (which was *recorded* multi-channel but released as a downmix). Do not attempt per-speaker channel tricks.
- **WDER requires word-level timestamps.** Whisper's native segment timestamps are too coarse. Forced alignment is mandatory, not optional — this constraint drives the whole pipeline design.

## Repo layout

```
src/
  data.py           # HF loading, clip metadata, segment extraction
  rttm.py           # reference + hypothesis RTTM construction, overlap computation
  normalize.py      # Indic text normalization, tag stripping, script detection
  corpus_stats.py   # §3.2-3.6: distributions, overlap ratio, code-mixing index
  asr_diarize.py    # §3.7: run baseline + robustness systems
  score.py          # §5: DER(+Miss/FA/Confusion), WER, cpWER, WDER — per clip
  align.py          # §4.3 segment-level alignment, §4.4 E1-E4 taxonomy
  stats.py          # §4.5-4.6: correlation, mixed-effects regression, bootstrap CIs
  figures.py        # all figures
data/
  reference_stats.csv       # published per-language stats, for gates
  clip_meta.parquet         # one row per clip, no model involved
  clip_scores.parquet       # one row per (clip, system)
  segment_alignment.parquet # one row per (clip, system, reference segment)
notebooks/
reports/figures/
```

## Schemas

### `data/clip_meta.parquet` — one row per clip, model-independent

`sample_id`, `recording_id`, `language`, `language_family`, `dataset_type`, `num_speakers`, `speaker_bin` (`2` / `3-4` / `5+`), `num_segments`, `duration_seconds`, `speech_duration`, `overlap_duration`, `overlap_ratio`, `overlap_bin` (`<5%` / `5-10%` / `10-20%` / `>20%`), `cmi`, `cmi_bin` (`none` / `low` / `moderate` / `high`)

### `data/clip_scores.parquet` — one row per (clip, system)

All `clip_meta` columns, plus:

| Column | Notes |
|---|---|
| `system` | `baseline` / `whisperx` |
| `der`, `miss`, `false_alarm`, `confusion` | rates; **must sum to `der`** — assert this |
| `miss_sec`, `false_alarm_sec`, `confusion_sec` | absolute seconds, for duration-weighting |
| `wer`, `n_sub`, `n_del`, `n_ins`, `n_ref_words` | §5.2 |
| `cpwer` | §5.3, via `meeteval` |
| `wder` | §5.4, needs word timestamps |

### `data/segment_alignment.parquet` — §4.3, the basis of all propagation analysis

One row per **reference** segment: `sample_id`, `recording_id`, `system`, `seg_idx`, `start_time`, `end_time`, `duration`, `ref_speaker`, `hyp_speaker`, `speaker_correct`, `ref_text`, `hyp_text`, `seg_wer`, `asr_correct`, `error_class` (`E1`–`E4`), `is_overlap`, and clip-level context (`language`, `dataset_type`, `num_speakers`, `overlap_bin`).

`hyp_speaker` is assigned **after** the global optimal speaker permutation for that clip — the same mapping cpWER uses. Never map speakers per-segment; that would define away speaker confusion.

## Methodological decisions (underspecified in the docx — resolved here)

1. **"ASR correct" in §4.4 is undefined.** Define `asr_correct = seg_wer <= τ` with **τ = 0.30 fixed before looking at results**, and report the E1–E4 distribution across τ ∈ {0.1, 0.2, 0.3, 0.5} as a sensitivity table. The taxonomy must not be an artifact of one arbitrary cut.
2. **Reference segments are utterances, not turns — fix the taxonomy unit a priori.**
   Measured over all 98,537 reference segments: median 1.76 s / 5 words, mean 4.10 s,
   max 909 s. 35% are under 1 s but carry only 4.8% of speech; the 11.5% over 10 s
   carry 49.8%. A single reference segment routinely spans many hypothesis turns.
   Consequences, all decided before running Stage 2:
   - **Report E1–E4 both ways, always**: by segment count *and* duration-weighted.
     They will disagree, and picking whichever reads better after the fact is the
     exact failure mode the "fix bins first" rule exists to prevent.
   - **`hyp_speaker` for a reference segment = the speaker holding the largest
     time overlap with it**, after the global permutation. Needed because
     "the predicted speaker" is otherwise undefined for a 29 s segment.
   - **Zero-word segments (7.7%, tag-only like `<noise>`) are excluded** from the
     taxonomy and the count is reported. `seg_wer` is undefined for them.
   - **τ is degenerate on short segments** — at a 5-word median, τ=0.30 allows ~1.5
     errors, and any error on a 1-word segment forces "ASR incorrect". So report
     E1–E4 stratified by segment length, and treat the ≥5-word stratum as primary.
   - Median segment length varies 2.6x across languages (Gujarati 2.69 s vs
     Manipuri 1.02 s). That is annotation style, not difficulty: never compare raw
     per-language E1–E4 without conditioning on segment length.
3. **§6.3 collinearity.** Miss + FA + Confusion sum to DER by construction. Regress WDER/cpWER on **the three components only** — never components *and* DER in the same model. Report standardized coefficients so components are rankable.
4. **§6.2 mechanical correlation.** DER and cpWER share speaker-assignment error by construction, so their correlation is inflated for uninteresting reasons. The honest headline is the **contrast**: DER→WER (should be weak; WER ignores speakers) vs DER→WDER (should be strong). Lead §6.2 with that contrast, not the raw scatter.
5. **§4.6 must be mixed-effects.** Random intercept for `recording_id` nested in `language`. 1,164 clips from 590 recordings makes independence false. Fixed effects: DER components, overlap ratio, speaker count, condition. Test DER×Overlap and DER×Condition interactions.
6. **RQ5 is underpowered per-language.** Kashmiri is 20 clips. Report per-language results with bootstrap CIs (resampled by `recording_id`), and make **language-family** the level at which claims are made. Full 22-language table goes to supplementary.

## Build order

### Stage 0 — Audit + parsing validation (no models)
1. Load metadata columns only from all 22 configs — parquet is columnar, so **do not download the 12 GB of audio for this**. Read via `HfFileSystem` + `pyarrow`.
2. Build `clip_meta.parquet`: distributions by language, condition, speaker count, duration (§3.2–3.4).
3. Compute per-clip overlap ratio from segment timestamps (§3.5); compute code-mixing index via Unicode-block token classification (§3.6).
4. **GATE 1**: per-language overlap ratios must reproduce the README's published values (corpus 12.8%, Punjabi 6.1%, Maithili 24.7%, …) within tolerance. This validates segment/timestamp parsing **before any model runs** and catches the RTTM bugs that would silently poison every DER. Log pass/fail per language.
5. **GATE 2**: reproduce the benchmark paper's §5 near-field figures — per-language overlap *and* speakers-per-clip for the five languages they quote, plus in-the-wild being the lowest-overlap condition (6.5%). This exercises the speaker field and the `dataset_type` labels, which the overlap gate never touches: mislabelled conditions would pass Gate 1 and fail here.

**Status: both gates PASS.** Gate 1: 22/22 languages within 3pp, corpus 12.62% vs 12.8%, MAE 0.20pp. Gate 2: 5/5 overlap, 5/5 speakers-per-clip within 0.3, in-the-wild lowest at 6.00%.

### Stage 1 — Baseline inference + scoring (§3.7, §5, §6.1)
1. Run the frozen baseline over the corpus. Dev-loop on Mac with a handful of clips; full run on the 4070.
2. Compute per-clip DER(+components), WER, cpWER, WDER → `clip_scores.parquet`.
3. Assert `miss + false_alarm + confusion == der` per clip.
4. **GATE**: duration-weighted aggregate DER/cpWER/WDER from the **joint gate-calibration system** must land in the ballpark of the published rows — that is the only architecturally comparable comparison, since the paper excluded cascades. The cascaded baseline and WhisperX are additionally required to fall inside the spread spanned by the eight published systems. Wildly off ⇒ debug normalization, DER collar/overlap config, or RTTM parsing before proceeding. WER has no published reference; treat it as uncalibrated and say so in the paper.
5. Deliverable: §6.1 aggregate table.

### Stage 2 — Segment alignment + taxonomy (§4.3, §4.4)
Build `segment_alignment.parquet`; produce the E1–E4 distribution plus the τ sensitivity table. **This is the methodological heart of the paper — it is what distinguishes the manuscript from the original benchmark.** No gate, but it must exist before any Stage 3 claim.

### Stage 3 — Propagation analysis (§4.5, §4.6, §6.2, §6.3)
Correlations (Pearson + Spearman), the DER→WER vs DER→WDER contrast, mixed-effects models, bootstrap CIs, component effect-size ranking. **Do not assume speaker confusion dominates — that is the hypothesis under test, and a null result is publishable.**

### Stage 4 — Conditioning factors (§6.4–6.8)
Overlap bins, acoustic condition, speaker count, cross-lingual/family, code-mixing. Each subsection maps to one RQ.

### Stage 5 — Robustness + case studies (§7, §9)
WhisperX re-run to show conclusions survive a baseline swap; 6–10 qualitative cases drawn from `segment_alignment.parquet`, one per failure mechanism in §7.

## Pitfalls
- Text normalization mismatch (punctuation, casing, digits, noise tags) silently inflates WER. Validate against the published baselines first.
- Treating clips as independent — 1,164 clips, 590 recordings. Always group by `recording_id`.
- Comparing languages across different condition mixes — restrict §6.7 to near-field.
- **Overlap is strongly confounded with speaker count** — measured in Stage 0: r = +0.45 (p≈1e-40, near-field, n=781); mean overlap 9.1% / 15.3% / 20.3% for 2 / 3-4 / 5+ speakers. The benchmark paper's §5 treats these as separate difficulty factors ("highest overlap **and** 4.5 speakers"); they are not separable without a multivariable model. Never attribute an effect to overlap without controlling speaker count, or vice versa.
- Overlap vs *resource level* is a **weak, non-significant** trend, not an established confound: Spearman(hours, near-field overlap) = -0.383, p = 0.078, n = 22; single-condition languages average 17.5% overlap vs 16.1% for three-condition ones. Do not claim a resource-overlap relationship on this evidence — quoting the Punjabi 6.1% / Maithili 24.7% extremes is cherry-picking.
- Regressing on DER *and* its components together (singular by construction).
- Per-segment speaker mapping instead of one global permutation per clip — defines away the effect being measured.
- Choosing τ, overlap bins, or speaker bins after seeing which cut tells the best story. Fix them first; bins are already specified above.
- Claiming causal propagation from correlation alone. Segment-level alignment is what licenses the causal language — use it.
- Running all 22 languages before the pipeline is validated on a small subset.

## Performance — measured, and why it is what it is

Baseline runs at **RTF ~0.073** on the 4070 (≈8.6 h for the corpus; oracle_diar
≈4.1 h at RTF 0.038). That looks slow for models this small. It is not a
misconfiguration — every option was measured and rejected for a reason:

| Attempt | Result |
|---|---|
| Bigger/faster GPU | Pointless. GPU sits at **22.7% util, 41 W, 1.9 GB** — we are dispatch-bound, not compute-bound. ASR fires ~100 tiny GPU calls per clip, one per diarization turn. |
| More worker processes | **Slower.** 2 workers = 231.7 s vs 216.1 s for 1, because each loads its own model copy: 11.9 GB of a 12.3 GB card, 97% occupancy, allocator thrash. |
| Batching the per-turn ASR | **3–5x faster but changes the output.** Rejected — see below. |
| ONNX IO binding | **Pointless.** Profiled one ASR call: the GPU→CPU mel copy is **0.09 ms (0.1%)**; the ONNX encoder is **64.22 ms (95%)**. |
| CUDA Graphs | **Unavailable.** The textbook fix for launch-bound work, but it requires (a) every node on the CUDA EP — our graph has 2 Memcpy fallback nodes, and ORT says so explicitly ("unable to run CUDA graph"), and (b) static shapes, which our variable-length turns violate. |
| TensorRT EP | Available but fuses kernels, so it changes arithmetic — the same objection as batching, plus long per-shape engine builds. Not attempted. |
| **Merging same-speaker turns** | **Adopted.** RTF 0.073 → **0.057** and *better* WER/cpWER/WDER, with DER bit-identical. See §3.7. |

**Why batching is off the table** (do not re-open without re-measuring):
- The model is **bit-deterministic** for a fixed batch size — same chunk twice gives
  identical output, so there is no dither to blame.
- Padding a batch is **actively harmful**: mixing 0.6 s and 12.7 s turns changes
  encoder activations by up to **1.26**. Their ONNX encoder does not mask padded
  frames properly.
- Even with **zero padding** (one chunk replicated N times) output shifts by
  ~0.008 — ordinary cuDNN/ORT kernel-selection noise across batch sizes.
- Net effect on what matters: **13–22% of decoded transcripts change** (Kashmiri
  78%, Hindi 87%, Tamil 79% identical), and sort-by-length bucketing does **not**
  help, confirming the batch dimension rather than padding dominates.
- 20% transcript instability would be tolerable for a corpus average. It is not
  tolerable here: §4.3/§4.4 classify **individual segments** and §4.6 regresses
  **per clip**. Batch-size-dependent transcripts would inject noise straight into
  the contribution.

**The only clean way to go faster is more VRAM**, so that N *unmodified* processes
fit — a 24 GB GPU holds 3 with headroom. Run the whole corpus on one machine
though; splitting a frozen baseline across GPU architectures risks kernel-level
differences in headline numbers.

## Hardware

| Machine | Role |
|---|---|
| MacBook Air M4, 16 GB | Dev loop, Stage 0 (metadata-only, no audio download), dry runs |
| RTX 4070, 12 GB | Stage 1+ inference at scale |

## Environment
`uv` manages everything, Python 3.11. `uv sync` for core (Mac: scoring, stats, plots); `uv sync --extra gpu` on the 4070. Never `pip install` into the venv directly.

**Windows (the 4070 box) — three things that bite, all now handled:**
- `meeteval` ships no wheels and its `setup.py` passes `-std=c++11`, which MSVC
  ignores; the code then fails on designated initializers. Build with
  `$env:CL="/std:c++20 /EHsc"` before `uv sync`. Without it, core sync fails outright.
- PyPI's `win_amd64` torch wheel is **CPU-only** (116 MB vs ~2.5 GB), so a plain
  `uv sync --extra gpu` silently yields a CPU build. `pyproject.toml` pins torch and
  torchaudio to the `pytorch-cu128` index for win32/linux; macOS still resolves from PyPI.
- `torchaudio` ≥ 2.9 removed `torchaudio.AudioMetaData`, which `pyannote.audio` 3.x
  imports at module scope — pyannote will not import at all. Hence `torchaudio<2.9`.

Verified working: torch 2.8.0+cu128, CUDA available on the RTX 4070, torchaudio 2.8.0,
pyannote.audio 3.3.2, onnxruntime-gpu 1.29.0 with `CUDAExecutionProvider`, transformers 4.57.6.

### Resolved by measurement: their WDER is not the WDER they cite

We scored **Sarvam's own API output** (saaras:v4) with our pipeline, on 20 clips
each of **Hindi and Tamil** — one Indo-Aryan, one Dravidian, chosen to be maximally
different.

| | cpWER ours / pub | WDER (El Shafey) ours / pub | confusion (time) |
|---|---|---|---|
| Hindi | **30.31 / 31** | 4.26 / 39 | 3.07% |
| Tamil | **47.02 / 48** | 4.60 / 34 | 1.11% |

**cpWER reproduces within 1 point on both, across two families** — that validates
reference RTTM construction, normalization, the speaker permutation and cpWER.

**Their WDER is not El Shafey's.** The argument is internal to their own paper and
needs none of our code: Table 3 lists Sarvam at **5.9% speaker confusion**, and
~6% of speech time on the wrong speaker cannot produce 34-39% of correctly
recognised words misattributed. Ours are consistent in the way theirs are not
(3.07% → 4.26; 1.11% → 4.60).

**We do NOT know what their metric is, and must not guess in print.** An earlier
version of this file claimed it was the variant `WER + (C_IS+S_IS)/N_ref` on
Hindi evidence alone (31.78 vs 39). **Tamil refuted it** — the variant gives 49.66
against their published 34, because it tracks WER and so rises Hindi→Tamil while
theirs falls. Eight candidate definitions were tested; none fit both cells. The
structural obstacle is that their WDER is *higher* for Hindi (39) than Tamil (34)
while Hindi is easier on every available measure, which no WER-derived definition
can do. Sampling does not explain it (our samples are only ~2pp lower in overlap).

Note the paper **gives no formula** — one sentence citing [18]. Citing El Shafey
while computing something else needs no bad faith, only a different script.

So `score.py` reports **both**: `wder` (El Shafey, cited as [18]) and
`wder_benchmark` (the variant). **`wder` stays primary** — the only one separating
attribution failure from recognition failure, which is what RQ2 asks.
`wder_benchmark` is retained for the record but **must not be labelled "their
metric"**. Never compare our WDER to their cell numerically; state that the two
are different quantities and stop there. Details in `docs/paper_reconciliation.md`.

**This is why CLAUDE.md required a second validation language before printing the
claim.** The rule caught a wrong conclusion drawn from n=1 language.

Scoring uses reference implementations — `pyannote.metrics` (DER + components), `jiwer` (WER), `meeteval` (cpWER). Do not hand-roll metric definitions.

## Definition of done
Stage 0 and Stage 1 have hard gates; do not proceed past either until it explicitly passes and the result is logged. Later stages have no gate but must produce their stated deliverable regardless of outcome — a null result (e.g. speaker confusion does *not* dominate propagation) is a valid and reportable finding.
