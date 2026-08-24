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
