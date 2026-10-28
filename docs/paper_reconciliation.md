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

## The reference transcript — RETRACTED AND CORRECTED (2026-09-06)

> **This section previously claimed only one of the two transcript formats
> shipped, and that our WER was therefore "biased upward" relative to their
> Table 3. Both halves of that are wrong.** The corrected account follows; the
> old conclusion must not be repeated anywhere.

Their §3.2, annotation stage 3, states that annotators produced **two**
transcript formats — native-script (English rendered in Indic script) and a
normalized form (English in Roman script, numerals in Arabic digits) — and that
"**both formats are accepted during word error rate computation** to avoid
penalizing models that differ in output conventions."

The released schema does have exactly one `transcript` field. What was missed is
that the field **encodes both formats at once**, as a parenthetical gloss:

```
उस टाइम(time) के जो लेखक थे ... अपनी जो राइटिंग्स(writings) ... एनहांस(enhance) करते थे
ஃபர்ஸ்ட்(First) வந்து ... நேச்சுரல்(Natural) டோன்(Tone)ல ... எஸ்(Yes) மேம்(Ma'am)
```

`टाइम` is the native-script format; `(time)` is the normalized one. Both are
recoverable — `normalize.strip_gloss` yields the first, `normalize.gloss_spans`
the second.

### Why it went unnoticed, and how it surfaced

`normalize.BRACKET_PATTERN` handles `<>`, `[]`, `{}` but not `()`, so parentheses
were dropped as ordinary punctuation and `टाइम(time)` became two reference
tokens. The tell was in `reports/script_convention_gap.csv`: the error rate on
Roman-script reference tokens came out at **exactly 100.00% in all 22
languages**. A real acoustic error rate is never exactly 100. Kashmiri, which
uses no glosses at all (0.38% Latin), is the control and moves 0.00 pp.

Prevalence: **153,463 gloss spans, 12.29% of all reference tokens.** 97.6% of
Roman-script reference tokens sit inside parentheses, and 10,951 of 10,956 spans
contain nothing but Latin/neutral characters.

### The retraction: our WER is NOT biased upward relative to theirs

We ran Sarvam's own API and scored it both ways:

| | ours, raw | ours, gloss-stripped | published |
|---|---|---|---|
| Hindi cpWER | **28.81** | 18.55 | **31** |
| Tamil cpWER | **46.31** | 31.72 | **48** |

The published numbers match the **raw** column on both languages. Sarvam's output
contains 0.00% Latin tokens and zero parenthetical spans — it writes `टाइम`, like
every other system. So the benchmark computed Table 3 against the raw field,
glosses included, and their §3.2 "both formats are accepted" is not what those
numbers reflect.

Consequences, replacing the old ones:

- Our WER-family metrics are computed **the same way theirs are**. There is no
  relative bias to excuse a high cpWER, and the Stage 1 gate is a stronger check
  than we thought, not a weaker one.
- Both are inflated in **absolute** terms: WER 51.85 → 45.06, cpWER 57.64 →
  52.13, CER 44.00 → 31.43 once glosses are stripped.
- DER and its components remain unaffected — they use no text.
- **WDER is essentially unaffected**, and for a sharper reason than the old text
  gave: WDER scores only `equal` and `substitute` alignment chunks, and a gloss
  token is always a *deletion*, so it never enters the metric at all. Measured on
  94 Hindi clips: 10.25 → 9.98.

`score.py` therefore reports both families. Raw stays primary and comparable;
`*_native` is the corrected absolute. See CLAUDE.md for the full table of what
does and does not move.

## Their WDER is not El Shafey's WDER — and we cannot identify what it is

We ran **Sarvam's own API** (`saaras:v4`, batch, `with_diarization=True`, no
`num_speakers`) over 20 clips each of **Hindi** and **Tamil** — deliberately one
Indo-Aryan and one Dravidian — and scored the output with our own pipeline.

| Metric | Hindi ours | Hindi pub. | Tamil ours | Tamil pub. |
|---|---|---|---|---|
| cpWER | **30.31** | **31** | **47.02** | **48** |
| WDER (El Shafey) | 4.26 | 39 | 4.60 | 34 |
| speech-time confusion | 3.07% | — | 1.11% | — |

**cpWER reproduces to within 1 point on both languages, across two families.**
That validates the previously unverified parts of the chain: reference RTTM
construction from `annotated_transcript`, text normalization, the global speaker
permutation, and meeteval's cpWER. DER was separately cross-validated against
`spy-der`.

### The claim we can defend

Their WDER is **not** El Shafey's metric. The strongest argument is internal to
their own paper and does not depend on our code at all:

- Table 3 gives Sarvam **5.9% speaker confusion** — 5.9% of speech *time* on the
  wrong speaker.
- Figure 2 gives Sarvam **WDER 34-39%** — under El Shafey, that is 34-39% of
  correctly-recognised *words* on the wrong speaker.

Both cannot hold for one system; it would require attribution errors concentrated
about sevenfold into the word-densest regions. Our own numbers are consistent in
exactly the way theirs are not: 3.07% confusion against 4.26 WDER (Hindi), 1.11%
against 4.60 (Tamil) — same order of magnitude, as they must be.

### The claim we withdrew

An earlier version of this document asserted their metric was the variant
`WER + (C_IS + S_IS)/N_ref`, on the strength of Hindi alone (31.78 vs 39).
**Tamil disproves it**: the variant gives 49.66 against their published 34. It
tracks WER, so it rises Hindi→Tamil while theirs falls.

Eight candidate definitions were tested against both cells. None fit:

| Definition | Hindi | Tamil | published |
|---|---|---|---|
| El Shafey `wrong/(C+S)` | 4.3 | 4.6 | 39 / 34 |
| `WER + wrong/N_ref` | 31.8 | 49.7 | |
| `wrong/N_ref` | 3.5 | 3.4 | |
| `(wrong+D)/N_ref` | 21.2 | 29.0 | |
| `(wrong+D+I)/N_ref` | 23.4 | 31.3 | |
| `(wrong+S)/(C+S)` | 14.5 | 29.3 | |

The structural obstacle: their WDER is **higher for Hindi (39) than Tamil (34)**,
while Hindi is easier on every measure available (cpWER 31 vs 48). No
WER-derived definition can move opposite to difficulty like that.

Sampling does not explain the gap. Our 20-clip samples are only mildly easier than
their full languages (overlap 9.87% vs 11.85% Hindi; 10.78% vs 12.18% Tamil, with
speaker counts matching to 0.08), which is nowhere near a 9x effect.

Note also that **the paper gives no formula** — the entire definition is one
sentence citing [18]. Different implementations of "WDER" circulate, so citing
El Shafey while computing something else requires no bad faith, only a script.

### What we do about it

`score.py` computes `wder` (El Shafey) and `wder_benchmark` (the variant).

- **`wder` is primary.** It is the cited definition, and the only one that
  isolates *attribution* failure from *recognition* failure — the whole of RQ2.
- **`wder_benchmark` is retained for the record but must not be presented as
  "their metric"** — Tamil refutes that. It is WER-dominated and is a poor
  regression target regardless.
- **Never compare our WDER to their cell numerically.** State the discrepancy,
  claim only that the two are different quantities, and do not speculate in print
  about which.

This belongs in §5.4 and §8.4. Anyone comparing the two without it will conclude
our system is ~8x better at attribution, when the numbers measure different things.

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
