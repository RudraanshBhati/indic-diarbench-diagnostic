# CLAUDE.md — Diarization-to-ASR Error Propagation in Indian Languages

Read this fully before writing any code.

**Paper**: *Beyond Benchmark Scores: Analyzing Diarization-to-ASR Error Propagation across Indian Languages* — a **diagnostic / analytical journal paper**. Full section plan lives in `Indic_DiarBench_Diagnostic_Paper_Structure.docx` (repo root); section numbers below (§N) refer to it. That docx is the authority on paper structure; this file is the authority on how we build it.

**Central claim**: aggregate DER/cpWER/WDER hide *how* diarization failures become speaker-attributed ASR failures. We decompose DER into Miss / False Alarm / Speaker Confusion, align errors at segment level, and quantify which components propagate downstream and which conditions amplify them.

**The novelty is the framework (§4), not a new recognition architecture.** The baseline stays frozen across all analyses. Never "improve the model" to make numbers look better — that destroys the study.

## STATUS — read this first (updated 2026-09-06)

**All analysis stages COMPLETE. The manuscript is written. The live work item is
one experiment: swapping in a strong ASR (Qwen3-ASR) on Hindi.**

Branch `stage1-inference`, pushed through `131b597`. All inference is on disk.

### The one thing to do next

Re-run the cascade on **Hindi** with **Qwen3-ASR-1.7B** substituted for
IndicConformer, diarization frozen, exactly as the WhisperX swap was done.

Why this and nothing else: every robustness test so far spans WER 32–66 — "bad to
worse". WhisperX turned out *weaker* than the baseline (Hindi WER 65.80 vs 42.94),
so the question a reviewer asks first — does propagation hold when recognition is
good? — is unanswered. Qwen3-ASR covers Hindi (30 languages, Apache-2.0, 1.7B fits
the 4070) and predicts timestamps natively, so no separate forced aligner is
needed. Hindi is our best-covered language: 94 clips, 64 recordings, 10.7 h.

Build it as a **new system in its own venv**, never in the main one, following the
`.venv-whisperx` pattern documented below. Success criterion is not a better
number: it is whether DER→WDER stays near +0.75 and confusion still dominates.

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

- Its Track D (native vs. Romanized script) is **dead as specced**. The Romanized transcripts described in the dataset paper's annotation pipeline were **not released** — the published schema has exactly one transcript field, verified across Kashmiri, Hindi, Bengali, Tamil and Santali.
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

### The reference transcript we do not have — affects every WER-family number

Their §3.2 says annotators produced **two** transcript formats (native-script, and
a normalized form with English in Roman script) and that **both are accepted when
computing WER**. Only one shipped. So their WER-family metrics are effectively
`min(native, romanized)` and ours can only be `native`: **our cpWER/WER is scored
against a strictly harder reference and is biased upward**, concentrated on
code-mixed utterances. DER and components are unaffected (no text involved); WDER
only weakly.

Consequences: a cpWER above the published rows is *partly expected* and is not by
itself a Stage 1 failure — diagnose with DER first, since DER is unbiased here.
Say this explicitly in §9 and wherever cpWER meets their Table 3. Full argument
in `docs/paper_reconciliation.md`.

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
