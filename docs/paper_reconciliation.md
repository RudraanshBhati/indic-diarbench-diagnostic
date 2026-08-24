# Reconciling our measurements with the benchmark paper

Everything here is checked against `2607.23808v1.pdf` (arXiv:2607.23808) and against
our own Stage 0 output. It exists so that later stages do not re-litigate what the
source paper actually claims, and so a reviewer can see which of our numbers are
independent and which are calibrated against theirs.

## What their numbers mean, in our units

### "Speakers per recording" is per *clip*

Their §5 gives near-field speaker counts for five languages. Those match our
**per-clip** mean, not our per-source-recording mean:

| Language | Published | Ours, per clip | Ours, per `recording_id` |
|---|---|---|---|
| Telugu | 4.5 | 4.52 | 2.73 |
| Maithili | 4.7 | 4.71 | 5.00 |
| Dogri | 5.3 | 5.35 | 5.50 |
| Santali | 4.2 | 4.24 | 4.50 |
| Urdu | 3.8 | 3.77 | 5.00 |

Five of five match the per-clip reading to within 0.05; none match the
per-recording reading. So their "recording" is our `sample_id`.

This is not a quibble about wording. It means **the source paper's unit of
analysis is the clip, and it never accounts for clips sharing a recording.**
Telugu near-field is the clearest case: 46 clips over 22 source recordings, of
which `telugu_nf_001` alone contributes 17 clips and 0.90 of the 3.76 hours, and
carries 8 distinct speakers that no single clip exposes. Our mixed-effects model
with a random intercept for `recording_id` (§4.6) is a genuine correction to
their design, not a stylistic preference.

### §5 is near-field only

Confirmed, and it explains the Telugu discrepancy between their §5 (24.7%
overlap) and their Table 2 (20.4%). Our near-field Telugu is 24.59%, our
all-conditions Telugu is 20.29%. Both of their figures are right; the §5 text
just does not say it has restricted the condition. This is why our §6.7 must be
near-field-only too.

## The reference transcript we do not have

Their §3.2, annotation stage 3, states that annotators produced **two**
transcript formats — native-script (English rendered in Indic script) and a
normalized form (English in Roman script, numerals in Arabic digits) — and that
"**both formats are accepted during word error rate computation** to avoid
penalizing models that differ in output conventions."

The released schema has exactly one `transcript` field. Verified across
Kashmiri, Hindi, Bengali, Tamil and Santali; also recorded in CLAUDE.md.

**Consequence for the Stage 1 gate.** Their WER-family metrics are effectively
`min(WER_native, WER_romanized)` per utterance. Ours can only be `WER_native`.
Our cpWER is therefore scored against a strictly harder reference and is biased
**upward** by an unknown amount, concentrated exactly on code-mixed utterances —
the ones where the two formats diverge. So:

- A cpWER above the published rows is partly expected and is **not** on its own
  evidence of a pipeline bug.
- DER and its components are unaffected: they use no text at all.
- WDER is affected only weakly — it conditions on words the ASR already got
  right, and a word the model wrote in the wrong script counts as a substitution,
  which WDER still scores.
- This asymmetry must be stated in the paper wherever cpWER is compared to their
  table, and it belongs in §9 Limitations.

The size of the bias is measurable and worth measuring: our §6.8 code-mixing
analysis already partitions clips by CMI, so the gap between our cpWER and theirs
should widen with CMI if this explanation is right.

## Their WDER is not El Shafey's WDER — measured

We ran **Sarvam's own API** (`saaras:v4`, batch, `with_diarization=True`, no
`num_speakers`) over 20 Hindi clips from 11 recordings (0.75 h) and scored the
output with our pipeline. Job id `20260824_b5f50c07…`.

| Metric | Ours | Sarvam published (Fig 2, Hindi) |
|---|---|---|
| cpWER | **30.31** | **31** |
| WDER (El Shafey) | **4.26** | 39 |
| WDER (variant `WER + wrong/N_ref`) | **31.78** | 39 |

**cpWER reproduces to within 0.7 points.** That validates the parts of the chain
that were unverified: reference RTTM construction from `annotated_transcript`,
text normalization, the global speaker permutation, and meeteval's cpWER. DER was
already cross-validated against `spy-der` independently.

**Their WDER is a different metric from the one they cite.** Two independent
arguments:

1. *Arithmetic.* Their Table 3 gives Sarvam **5.9% speaker confusion** (share of
   speech time on the wrong speaker). Under El Shafey's
   `(S_IS + C_IS) / (S + C)`, it is impossible for 39% of correctly-recognised
   words to be misattributed when only ~6% of speech time is.
2. *Measurement.* On identical audio, El Shafey gives 4.26 and the variant
   `WER + (C_IS + S_IS)/N_ref` gives 31.78. The residual to 39 is accounted for
   by our sample being easier than full Hindi — 3.07% measured speaker confusion
   against their 5.9%, and 12.3% overlap against Hindi's 15.8%.

**What we do about it.** `score.py` computes both: `wder` (El Shafey) and
`wder_benchmark` (their variant).

- **`wder` stays primary.** It is the definition the paper cites as [18], and
  more importantly it is the only one that isolates *attribution* failure from
  *recognition* failure — which is the whole of RQ2. The variant is dominated by
  WER (28.27 of its 31.78 here), so regressing it on DER components would largely
  re-measure recognition error.
- **`wder_benchmark` is reported only where we compare against their table**,
  with the discrepancy stated.

This must be said explicitly in §5.4 and §8.4. Anyone comparing our WDER to
theirs without it will conclude our system is ~9x better at attribution, when the
two numbers are measuring different things.

## Additional published reference points

Beyond Table 3 (already in CLAUDE.md), the paper publishes:

- **§5 near-field Sarvam DER**: Telugu 27.7, Maithili 22.7, Dogri 23.2,
  Santali 9.7, Urdu 12.8. Stored in `constants.PAPER5_NEARFIELD`.
- **§5 in-the-wild overlap 6.5%**, described as the lowest of the three
  conditions. Ours: 6.00%, and it is the lowest (far-field 12.14%, near-field
  16.47%). Both facts now checked by Stage 0 Gate 2.
- **Figure 2**: per-language cpWER and WDER heatmaps for seven systems — every
  system in Table 3 except GPT-4o. This is the only per-language baseline data
  published. It is a *heatmap*, so the values are recovered from PDF text
  extraction and a few are ambiguous where adjacent cells ran together. Treat as
  approximate; do not gate on it. Useful as a difficulty-ordering check for
  §6.7 — which languages are hard, rather than exactly how hard.

## What they did not do, restated after reading the full text

The paper's entire analysis is Table 3 plus two figures. Confirmed absent:

- Any segment-level analysis.
- Any regression of downstream metrics on DER components. Their "Error Analysis"
  paragraph reads components off Table 3 and describes them qualitatively
  ("no single dominant failure mode", "dominated by missed detection").
- Any confound control. Their §5 states Telugu has "the highest overlap (24.7%)
  **and** 4.5 speakers per recording" without separating the two, which our
  Stage 0 measurement shows are correlated at r = +0.45.
- Any quantification of code-mixing, despite it being in the abstract, the index
  terms, and the annotation pipeline.
- Cascaded systems: §4 excludes "diarization-only models (e.g., Pyannote)"
  explicitly, and evaluates only joint systems.

The one claim we should be careful not to re-present as new: **DER decomposition
into Miss / FA / Confusion is theirs** (Table 3). Ours is the decomposition
*per clip*, related to downstream error. The docx lists the decomposition itself
as a major contribution; it is not.
