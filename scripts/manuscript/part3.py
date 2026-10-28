# =========================================================================
H("4. The Error-Propagation Analysis Framework")
P("This section is the methodological core of the paper. Everything preceding it is "
  "instrumentation; everything following it is the application of what is defined here.")

H("4.1 Framework Overview", 2)
P("The framework converts a pair of transcripts — one reference, one hypothesis — into a "
  "table with one row per reference speech segment, in which the diarization outcome and "
  "the recognition outcome for that segment are recorded side by side together with the "
  "conditions under which it occurred. Aggregate metrics remain recoverable from that "
  "table, but so is everything the aggregate discards. Figure 1 shows the pipeline; the "
  "single global speaker permutation is the pivot.")

H("4.2 Diarization Error Decomposition", 2)
P("DER decomposes additively into three components, normalised by total reference speech "
  "time so that the identity DER = Miss + FalseAlarm + SpeakerConfusion holds exactly. We "
  "assert this identity per clip; it holds on all 1,164.")
LEAD("Missed speech.",
     "Reference speech time for which the system hypothesises no speaker. Its downstream "
     "consequence is the most direct of the three: audio never handed to the recognizer "
     "produces no words, so missed speech converts into deletions almost one-for-one. It "
     "is also, per [12], the dominant DER component for most modern systems, and arises "
     "mainly from imprecise onset and offset estimation rather than from wholesale failure "
     "to detect short utterances.")
LEAD("False alarm.",
     "Hypothesised speech time for which the reference has none. This is the component "
     "whose downstream behaviour is least like its DER weight. A recognizer given a "
     "genuinely silent region typically emits nothing, so the false alarm costs DER in "
     "full and cpWER not at all. When the region is not silent but non-speech — music, "
     "applause, keyboard noise — it can produce hallucinated insertions. The asymmetry is "
     "exploitable: [30] deliberately lowers the diarization threshold to trade false "
     "alarms for fewer misses, accepting a worse DER for a better cpWER.")
LEAD("Speaker confusion.",
     "Speech correctly detected but assigned to the wrong speaker, after the optimal "
     "global speaker mapping. Lexically it is harmless — the words survive intact — and it "
     "is therefore invisible to WER by construction. It is the component that should, on "
     "the standard intuition, dominate WDER. We treated that as a hypothesis under test "
     "rather than an assumption, and note that the benchmark's own results contain a case "
     "that argues against it: Gemini 3 Pro's 26.5 pp of speaker confusion coexists with "
     "the joint-best WDER in the published table [1].")

H("4.3 Segment-Level Error Alignment", 2)
P("For each clip and each system we produce one row per reference segment. The reference, "
  "not the hypothesis, indexes the table, because the reference is the thing whose fate we "
  "want to trace; a hypothesis-indexed table cannot represent a segment that was never "
  "hypothesised at all.")
TABLE("Table 3. Schema of the segment alignment table, the object on which all propagation "
      "analysis is performed. 98,537 rows per system.",
      ["Field", "Definition"],
      [["sample_id, recording_id, system", "Provenance; recording_id is the grouping variable for all inference"],
       ["seg_idx, start_time, end_time, duration", "Position of the reference segment in the clip"],
       ["ref_speaker, hyp_speaker", "Reference label, and the hypothesis label after the global permutation"],
       ["speaker_correct", "Boolean: hyp_speaker equals the mapped ref_speaker"],
       ["ref_text, hyp_text, seg_wer", "Normalised text on both sides and the segment-level WER between them"],
       ["asr_correct", "Boolean: seg_wer <= tau, with tau = 0.30 fixed a priori"],
       ["error_class", "E1–E4 (§4.4)"],
       ["overlap_fraction, overlap_stratum", "Share of this segment talked over by another speaker, and its graded bin"],
       ["length_bin", "Reference word count: 1 / 2–4 / 5–9 / 10+"],
       ["language, dataset_type, num_speakers, overlap_bin, cmi_bin", "Clip-level context, denormalised onto every row"]])
P("Two design decisions here do more work than any others. The first is that the "
  "hypothesis speaker for a segment is assigned after computing the single optimal "
  "reference-to-hypothesis speaker permutation for the whole clip — the same mapping cpWER "
  "uses. It would be simpler, and would produce better-looking numbers, to choose the "
  "best-matching hypothesis speaker per segment. It would also be meaningless: per-segment "
  "matching lets a system relabel speakers freely between turns, which defines speaker "
  "confusion out of existence.")
P("The second concerns ties, and is less obvious. Where speech overlaps, a long turn "
  "routinely spans a short utterance completely, so two hypothesis speakers can each cover "
  "100% of a reference segment and the largest-overlap rule has no winner. Breaking such "
  "ties arbitrarily mislabelled 25,148 of 37,500 heavily-overlapped segments in the oracle "
  "system — which must score perfectly — and the damage fell entirely inside the "
  "heavy-overlap stratum where §6.4's conclusions live. Ties are therefore resolved toward "
  "the expected speaker: if the system says both A and B speak throughout A's utterance, "
  "it has attributed A's speech to A, and the surplus speaker is a false alarm that DER "
  "already charges once.")

H("4.4 Error Propagation Taxonomy", 2)
P("Each aligned segment falls into exactly one of four classes, on the cross-product of "
  "diarization correctness and recognition correctness.")
TABLE("Table 4. The E1–E4 error-propagation taxonomy and its interpretation.",
      ["Class", "Speaker", "ASR", "Interpretation", "Metric signature"],
      [["E1", "Correct", "Correct", "Successful segment", "No contribution"],
       ["E2", "Correct", "Incorrect", "Recognition-only failure — acoustic, lexical or linguistic", "WER up, cpWER up, WDER flat"],
       ["E3", "Incorrect", "Correct", "Attribution-only failure — right words, wrong column", "WER flat, WDER up, cpWER up"],
       ["E4", "Incorrect", "Incorrect", "Compound failure — segmentation damage that also destroyed content", "All up"]])
P("The taxonomy exists to prevent a specific inferential error. A high cpWER is compatible "
  "with a corpus dominated by E2, in which case diarization is not the problem and "
  "improving it will not help; with a corpus dominated by E3, in which case the recognizer "
  "is fine and the speaker model is not; and with a corpus dominated by E4, in which case "
  "the two failures are entangled and neither can be fixed alone. These three situations "
  "demand different engineering responses and are indistinguishable from the aggregate.")
LEAD("On the threshold.",
     "'ASR correct' is not a natural kind. We define asr_correct = (seg_wer <= tau) with "
     "tau = 0.30 fixed before any results were examined, and report the full E1–E4 "
     "distribution across tau in {0.10, 0.20, 0.30, 0.50} as a sensitivity table. The "
     "conclusions drawn are those stable across that sweep.")
LEAD("On the unit.",
     "Reference segments are utterances, not turns: median 1.76 s and 5 words, but the "
     "11.5% longer than 10 s carry half of all speech. Three consequences were fixed in "
     "advance. E1–E4 is always reported both by segment count and duration-weighted, "
     "because the two disagree and choosing after the fact is precisely the failure mode "
     "the pre-registration exists to prevent. Zero-word segments — 7,602 of 98,537, 7.7%, "
     "tag-only annotations such as <noise> — are excluded and the count reported, since "
     "seg_wer is undefined for them. And because tau is degenerate on short segments, "
     "where any error on a one-word segment forces 'ASR incorrect', results are stratified "
     "by reference length with the 5-or-more-word strata treated as primary.")

H("4.5 Quantifying Error Propagation", 2)
P("Three methodological hazards shape the estimation, and each is addressed by "
  "construction rather than by caveat.")
LEAD("Mechanical correlation.",
     "DER and cpWER share speaker-assignment error by construction. Their correlation is "
     "therefore inflated for reasons that carry no information, and reporting it as "
     "evidence of propagation would be circular. The honest headline for RQ1 is not the "
     "DER-cpWER scatter but the contrast between DER-WER and DER-WDER. WER is blind to "
     "speakers; if diarization errors were purely a labelling phenomenon, DER would "
     "predict WDER strongly and WER weakly. The size of that gap is the quantity of "
     "interest.")
LEAD("Collinearity among components.",
     "Miss, false alarm and confusion sum to DER exactly. Regressing a downstream metric "
     "on the components and DER together yields a singular design matrix; any software "
     "returning coefficients for such a model has silently dropped or regularised "
     "something. Component models therefore include the three components and never DER, "
     "and coefficients are standardised so components are directly rankable.")
LEAD("Non-independence.",
     "The 1,164 clips come from 590 source recordings, and clips from one recording share "
     "speakers, room and channel. The top ten recordings alone hold 17.1% of clips. "
     "Ordinary least squares on clips would understate every standard error. All "
     "confidence intervals are bootstrapped by resampling recording_id, not clips.")
P("Finally, correlation between clip-level rates does not by itself license the word "
  "propagation, which is causal language. Two things license it here. The segment-level "
  "table exhibits the mechanism directly: when a specific reference segment is missed by "
  "the diarizer and the words of that same segment appear as deletions in the hypothesis, "
  "the mechanism is observed rather than inferred. And the oracle intervention of §6.5 "
  "holds the recognizer and the audio fixed while replacing the diarizer, which makes the "
  "difference an effect rather than an association.")

H("4.6 Statistical Model", 2)
P("The specification for each downstream metric Y regresses Y on the three DER components "
  "together with overlap ratio, speaker count and acoustic condition, with continuous "
  "predictors standardised so that coefficients are rankable. Two interactions were "
  "specified in advance and tested explicitly: confusion x overlap, and confusion x "
  "condition. No others were fitted; adding them post hoc over four factors would "
  "guarantee a significant one.")
LEAD("A departure from the pre-registered specification, and why.",
     "The protocol specified a mixed-effects model with a random intercept for source "
     "recording nested in language. That specification is correct in motivation and poorly "
     "identified in this data: 543 of the 590 recordings (92%) contribute exactly one clip, "
     "so there is almost no within-recording replication from which to estimate a variance "
     "component. The maximum-likelihood estimate lands on the boundary and the optimiser "
     "inverts a singular matrix. We therefore report ordinary least squares with standard "
     "errors clustered on recording_id as the primary specification. It corrects the same "
     "non-independence without estimating a variance component and is consistent with "
     "singleton clusters. Both models are fitted and they agree closely — the confusion "
     "coefficient is 0.0920 under clustering and 0.0915 under mixed effects — so no "
     "conclusion in this paper depends on the choice. We report the substitution rather "
     "than making it silently.")

# =========================================================================
H("5. Evaluation Metrics")
P("All four metrics are computed per clip and stored per clip. Aggregates are derived from "
  "the per-clip table by pooling over reference units — total errors over total reference "
  "units — never by averaging per-clip rates, which over-weights short clips and is not "
  "comparable to the published duration-weighted figures.")
H("5.1 Diarization Error Rate", 2)
P("Computed with pyannote.metrics [36], no forgiveness collar, overlapping speech "
  "included, UEM set to the full clip. Reported with its three-component decomposition, "
  "and the additive identity asserted per clip.")
H("5.2 Word Error Rate", 2)
P("Computed with jiwer after normalisation applied identically to both sides. WER has no "
  "published reference on this corpus, so it is treated as uncalibrated throughout and "
  "used chiefly as the speaker-blind side of the RQ1 contrast, where a constant offset "
  "cancels. We additionally report character error rate, because WER is not comparable "
  "across these 22 languages: its denominator is the orthographic word count, and "
  "Dravidian words run 36% longer in characters than Indo-Aryan ones (5.76 against 4.22, "
  "measured over the whole corpus), so identical acoustic difficulty yields different WER "
  "purely from tokenisation. That effect is large enough to account for roughly half of "
  "the benchmark paper's reported Dravidian–Indo-Aryan cpWER gap, and any cross-language "
  "claim must therefore hold in both metrics.")
H("5.3 Concatenated Minimum-Permutation WER", 2)
P("Computed with MeetEval [29]. The optimal reference-to-hypothesis speaker assignment it "
  "produces is reused for WDER and for the segment alignment, so speaker mapping is "
  "decided once per clip, globally.")
H("5.4 Word Diarization Error Rate", 2)
P("Implemented directly from El Shafey et al. [28]: of the words the recognizer got right "
  "— correct words and substitutions — what fraction carry the wrong speaker. Deletions "
  "and insertions are excluded, since a word never recognised cannot be misattributed.")
P("Two cautions attach to this metric, both established empirically in this study rather "
  "than assumed. First, it has a non-zero measurement floor that varies with segmentation "
  "density and overlap; §6.7 measures it and all WDER-based inference in this paper is "
  "corrected for it. Second, the WDER values published for this corpus are not reproducible "
  "under the definition cited, for reasons internal to the benchmark's own numbers; §6.2 "
  "documents this. We therefore never compare our WDER to theirs numerically.")
H("5.5 Statistical Effect Measures", 2)
P("Pearson and Spearman correlations with percentile confidence intervals from 2,000 "
  "bootstrap resamples at the recording level; standardised regression coefficients with "
  "cluster-robust standard errors; and, for the oracle contrast, paired per-clip "
  "differences with the same clustered bootstrap. Effect sizes and intervals are the basis "
  "of every claim; p-values are reported but are never the sole support for a conclusion.")

# =========================================================================
H("6. Results")
P("Results are presented in the order the analysis was gated: the parsing validation that "
  "licenses every subsequent number (§6.1), the external validation of the scoring chain "
  "(§6.2), then the propagation findings (§6.3–6.5), then two findings about measurement "
  "practice that emerged from the analysis itself (§6.6–6.8), then robustness (§6.9).")

H("6.1 Corpus Audit and the Parsing Gate", 2)
P("The corpus ships no RTTM, so reference timelines are reconstructed from the annotation "
  "records, and an error there would be invisible in every downstream metric. The gate "
  "requires that per-language overlap ratios reproduce the published values. They do, for "
  "all 22 languages, with a mean absolute error of 0.20 pp against a corpus figure of "
  "12.62% versus the published 12.8%. The gate also settled the ambiguous denominator "
  "empirically: the wall-clock speech union reproduces the published figures and the "
  "sum of per-speaker time does not.")
P("A second gate exercised the speaker and condition fields, which the overlap gate never "
  "touches. It reproduces the benchmark's near-field speaker counts for all five languages "
  "they publish and confirms in-the-wild as the lowest-overlap condition at 6.00% against "
  "their reported 6.5%.")
LEAD("Three structural facts follow from the audit, each constraining what any analysis of "
     "this corpus may claim.",
     "First, the 1,164 clips come from only 590 recordings, with the top ten recordings "
     "holding 17.1% of all clips; clip-level intervals computed without accounting for "
     "this are too narrow. Second, overlap and speaker count are correlated at r = +0.45 "
     "(p < 1e-39, near-field, n = 781), with mean overlap rising 9.1% / 15.3% / 20.3% "
     "across the three speaker bins, so the two cannot be separated marginally. Third, the "
     "benchmark's language-level analysis is silently near-field-only — which resolves an "
     "apparent inconsistency in their paper, where Telugu overlap is 24.7% in one section "
     "and 20.4% in another. Our near-field Telugu is 24.59% and our all-conditions Telugu "
     "is 20.29%; both of their figures are right, and only the scope is unstated.")

H("6.2 External Validation of the Scoring Chain", 2)
P("Because the benchmark excluded cascades, no published row is architecturally comparable "
  "to our baseline, and a range check against eight dissimilar systems is weak validation. "
  "We therefore ran a system that does appear in the published table — Sarvam's commercial "
  "API — over matched samples and scored its output with our own pipeline.")
TABLE("Table 5. Our scoring of Sarvam's own API output against that system's published "
      "per-language cells. cpWER reproduces on two language families; WDER does not, for "
      "reasons internal to the benchmark's own reported numbers.",
      ["Language", "cpWER ours", "cpWER published", "WDER ours (El Shafey)", "WDER published",
       "Measured speaker confusion"],
      [["Hindi (Indo-Aryan)", "30.31", "31", "4.26", "39", "3.07%"],
       ["Tamil (Dravidian)", "47.02", "48", "4.60", "34", "1.11%"]])
P("cpWER reproduces to within one point on both languages, across two families. That "
  "validates the parts of the chain that were otherwise unverified: reference timeline "
  "construction from the annotation records, text normalisation, the global speaker "
  "permutation, and the cpWER implementation.")
P("WDER does not reproduce, and the discrepancy is not attributable to our implementation. "
  "The argument is internal to the benchmark's own numbers and requires none of our code: "
  "their Table 3 reports 5.9% speaker confusion for this system, and roughly 6% of speech "
  "time on the wrong speaker cannot yield 34–39% of correctly recognised words "
  "misattributed. Our own figures are consistent in the way theirs are not — 3.07% "
  "confusion against 4.26 WDER, and 1.11% against 4.60. We tested eight candidate "
  "alternative definitions and none fits both published cells; the structural obstacle is "
  "that their WDER is higher for Hindi than for Tamil while Hindi is easier on every "
  "available measure, which no WER-derived definition can produce. We therefore report "
  "only that the published WDER is not the metric its citation describes, make no claim "
  "about what it is, and never compare our WDER to theirs numerically.")

H("6.3 Aggregate Performance and Which Errors Propagate (RQ1, RQ2)", 2)
TABLE("Table 6. Aggregate performance, pooled over reference units across 1,164 clips, "
      "590 recordings and 107.7 hours. The oracle system receives the reference speaker "
      "timeline and is otherwise identical to the baseline.",
      ["System", "DER", "Miss", "FA", "Conf", "WER", "CER", "cpWER", "WDER"],
      [["Cascade baseline (primary)", "23.74", "11.39", "2.90", "9.46", "51.85", "44.00", "57.64", "13.45"],
       ["Oracle diarization (intervention)", "0.00", "0.00", "0.00", "0.00", "51.51", "43.18", "51.70", "5.44"],
       ["WhisperX (robustness, Hi+Ur only)", "22.37", "—", "—", "—", "63.04", "73.08", "67.71", "13.98"]],
      bold_rows=(0,))
P("The baseline's DER and cpWER fall inside the spread spanned by the eight published "
  "systems, with DER sitting between AWS Transcribe (23.5) and Deepgram Nova-3 (32.0). "
  "This is the expected position for a competent open cascade and is what the Stage-1 gate "
  "required. WER is uncalibrated, as noted in §5.2.")
FIGURE("fig03_der_vs_wder_and_wer",
       "Figure 3. RQ1, the central contrast. Diarization error predicts attribution error "
       "strongly (left) and recognition error weakly (right). WER is the control: it "
       "ignores speakers entirely, so DER has no mechanical route into it. The left panel "
       "uses floor-corrected WDER (§6.7); roughly 10% of clips sit at exactly zero, "
       "meaning no attribution error above the measurement floor.")
P("The contrast is the result, not either panel alone. Over 1,164 clips with intervals "
  "resampled by recording, DER-WDER is +0.755 [95% CI +0.718, +0.794] while DER-WER is "
  "+0.413 [+0.337, +0.486]. The difference between the two correlations is +0.472 [+0.408, "
  "+0.543], comfortably excluding zero. Diarization error is strongly associated with "
  "where words are placed and weakly associated with whether they are recognised at all.")
FIGURE("fig04_der_vs_cpwer",
       "Figure 4. DER against cpWER, reported for completeness. The correlation is partly "
       "mechanical: cpWER contains speaker-assignment error by construction, so this "
       "panel cannot serve as evidence of propagation.")
P("Turning to RQ2, the components are entered jointly and DER excluded. Figure 5 gives the "
  "standardised effects on floor-corrected WDER, alongside the same model fitted on "
  "speaker-agnostic WER.")
FIGURE("fig05_component_effects",
       "Figure 5. RQ2. Left: standardised component effects on floor-corrected WDER, OLS "
       "with standard errors clustered on recording. Speaker confusion outweighs the other "
       "two components by roughly twentyfold, and neither of the others reaches "
       "significance. Right: the control. The same model on WER inverts the ranking, "
       "which is what establishes that the components predict attribution failure "
       "specifically rather than error in general.")
TABLE("Table 7. RQ2. Standardised component effects, OLS with standard errors clustered on "
      "recording_id (n = 1,164 clips in 590 recordings). Confusion dominates attribution "
      "error; the ranking inverts on speaker-agnostic WER.",
      ["Component", "on WDER (floor-corrected)", "95% CI", "p", "on WER", "on cpWER"],
      [["Speaker confusion", "+0.0920", "[+0.0883, +0.0957]", "<1e-16", "+0.0188", "+0.1169"],
       ["Missed speech", "+0.0048", "[-0.0001, +0.0097]", "0.057", "+0.0090 (n.s.)", "+0.0170"],
       ["False alarm", "+0.0030", "[-0.0015, +0.0075]", "0.188", "+0.0338", "+0.0260"]],
      bold_rows=(0,))
P("Two features of Table 7 deserve emphasis. The first is the inversion: false alarm has "
  "the largest effect on WER and the smallest on WDER, while confusion has the largest on "
  "WDER and one of the smallest on WER. A component structure that predicted downstream "
  "error generally would not behave this way; one that predicts attribution specifically "
  "does.")
P("The second is a correction to our own pre-registered hypothesis. We predicted that "
  "confusion would dominate WDER while missed speech would dominate cpWER, on the "
  "reasoning that misses delete words while confusion only moves them. The first half "
  "holds and the second does not: confusion dominates cpWER as well (+0.117), with missed "
  "speech last (+0.017). The reasoning was plausible and wrong, and we report it as a "
  "falsified prediction rather than removing it.")

H("6.4 Conditions that Amplify Propagation (RQ3, RQ4, RQ6)", 2)
FIGURE("fig06_overlap_bins",
       "Figure 6. RQ3. Error rises monotonically with overlapped speech across the "
       "pre-registered bins. Bars are pooled over reference units; whiskers are "
       "recording-clustered 95% intervals.")
TABLE("Table 8. RQ3. Performance across the pre-registered overlap bins, and the "
      "segment-level attribution accuracy within each graded overlap stratum.",
      ["Overlap bin", "n clips", "DER", "Confusion", "WDER", "cpWER"],
      [["<5%", "281", "14.55", "5.09", "6.56", "46.64"],
       ["5–10%", "224", "21.62", "9.47", "12.39", "57.52"],
       ["10–20%", "355", "24.66", "9.74", "15.25", "60.87"],
       [">20%", "304", "32.81", "13.29", "21.25", "67.02"]])
P("The clip-level picture is monotone but gradual. The segment-level picture is not: "
  "grading each reference segment by the fraction of its own duration that is overlapped "
  "reveals a threshold rather than a slope. Attribution accuracy is 75.4% for segments "
  "with no overlap, 83.6% for those touched at the boundary, 75.3% for partially "
  "overlapped segments — and 28.2% once a segment is more than half talked over. Under "
  "oracle diarization the same heavy stratum scores 99.8%, so the collapse is attributable "
  "to diarization rather than to the acoustic difficulty of overlapped speech per se.")
P("The interaction test qualifies this. The confusion x overlap term is significant and "
  "negative (-0.0037, p = 0.012), meaning the marginal effect of a unit of confusion on "
  "attribution error is smaller in high-overlap clips, not larger. This is the opposite of "
  "our pre-registered H3 and is most plausibly saturation: in clips already dense with "
  "overlap, attribution error is high enough that additional confusion adds less. Overlap "
  "raises both error levels substantially, but it does not amplify the conversion rate "
  "between them.")
FIGURE("fig07_conditions",
       "Figure 7. RQ4. Acoustic condition. In-the-wild records the lowest DER of the three "
       "conditions, which is a consequence of its lower conversational overlap rather than "
       "of cleaner acoustics.")
P("For RQ4, the conditions differ in error level and in composition, but not in conversion "
  "rate. Near-field carries the highest missed speech (14.11) and far-field the highest "
  "speaker confusion (12.22), consistent with reverberation degrading embeddings while "
  "close microphones degrade nothing but leave dense conversational overlap intact. "
  "In-the-wild records the lowest DER (16.12) despite the worst acoustics, because it has "
  "the least overlap. But the confusion x condition interaction is null (p = 0.70 and "
  "0.74), so acoustic condition changes how much error occurs without changing how that "
  "error propagates. We report this null explicitly; it was a pre-registered test.")
FIGURE("fig08_speaker_count",
       "Figure 8. RQ6. Speaker count. The effect is confounded with overlap at r = +0.45, "
       "so the multivariable estimate in Table 7, not this figure, is the basis of the "
       "claim.")
P("For RQ6, error rises with speaker count but not monotonically: the 3–4 speaker bin "
  "records marginally lower confusion than the 2-speaker bin (8.28 against 8.70) before "
  "rising sharply at 5+ (11.48). Given the r = +0.45 confound with overlap, we do not "
  "attribute this to speaker count marginally. In the multivariable model, speaker count "
  "carries a negative coefficient on floor-corrected WDER once the components and overlap "
  "are held fixed, indicating that its apparent marginal effect operates through the "
  "components rather than independently of them.")

H("6.5 The Causal Contribution of Diarization", 2)
P("Everything above is association. The oracle intervention converts it to an effect: the "
  "recognizer, the audio, the normalisation and the scoring are identical, and only the "
  "speaker timeline changes.")
FIGURE("fig11_causal_decomposition",
       "Figure 11. The cost of imperfect diarization, measured by substituting the "
       "reference timeline into an otherwise identical system. Intervals are "
       "recording-clustered. The WER interval includes zero and is greyed accordingly.",
       5.6)
TABLE("Table 9. Causal decomposition. Paired per-clip differences between the primary "
      "baseline and the oracle-diarization system, with recording-clustered 95% intervals.",
      ["Metric", "Cost of imperfect diarization", "95% CI", "Interpretation"],
      [["WER", "+0.64 pp", "[-0.01, +1.29]", "Indistinguishable from zero"],
       ["cpWER", "+6.90 pp", "[+5.74, +8.10]", "Substantial"],
       ["WDER", "+8.73 pp", "[+7.84, +9.67]", "Substantial; 59.5% of the baseline value"]],
      bold_rows=(0,))
P("Diarization contributes essentially nothing to recognition accuracy and the majority of "
  "attribution error. This is the strongest form of the paper's central claim, and it is "
  "not available from correlation: the same recognizer given perfect boundaries transcribes "
  "no better, which means the words it gets wrong were never a segmentation problem.")
P("An independent estimate agrees. Diarization-invariant cpWER (DI-cpWER) was proposed by "
  "von Neumann et al. [45]: it reassigns each hypothesis utterance to whichever reference "
  "speaker minimises error, so its gap to cpWER reflects what speaker confusion costs. We "
  "compute it with the greedy approximation introduced in that same work. Pooled over the "
  "corpus, DI-cpWER puts the diarization share of cpWER at +6.44 pp, against +5.94 pp for "
  "the oracle intervention pooled the same way. Table 9 reports the oracle as a mean of "
  "per-clip differences (+6.90 pp), which is the estimator its interval belongs to; the "
  "pooled figure is the like-for-like comparison here. The metric is not our contribution — "
  "the corroboration is. The two estimates are methodologically unrelated, one "
  "metric-internal and one an intervention, and they agree within half a point.")

H("6.6 Duration Weighting Conceals Where Failures Occur", 2)
P("The taxonomy is where the analysis stops being a re-description of the aggregate.")
FIGURE("fig10_taxonomy",
       "Figure 10. The E1–E4 taxonomy. Left: the count and duration weightings disagree "
       "sharply. Right: failure concentrates in short segments, which is why they disagree.")
TABLE("Table 10. E1–E4 distribution over 90,935 classified segments (7,602 zero-word "
      "segments excluded, 7.7%). Both weightings are reported because they disagree, and "
      "the disagreement is itself the finding.",
      ["Class", "Interpretation", "By segment count", "Duration-weighted"],
      [["E1", "Successful", "9.71%", "18.18%"],
       ["E2", "Recognition-only failure", "47.03%", "65.92%"],
       ["E3", "Attribution-only failure", "2.06%", "0.84%"],
       ["E4", "Compound failure", "41.19%", "15.06%"]],
      bold_rows=(3,))
P("Two findings follow. The first concerns mechanism. Pure attribution failure — the "
  "textbook propagation case in which correct words land on the wrong speaker — is 2.06% "
  "of segments. Compound failure is 41.19%. Diarization and recognition do not fail "
  "independently: conditional on the recognizer being correct, the speaker is wrong 17.5% "
  "of the time; conditional on the recognizer being wrong, 46.7%. Propagation on this "
  "corpus is not a clean handoff of one stage's error into the next, but the co-occurrence "
  "of both failures on the same difficult segments.")
P("The second concerns reporting practice. "
  "Compound failure is 41.19% of segments by count and 15.06% by duration. The gap is not "
  "noise: failure concentrates on short utterances, with E4 running roughly 72% on "
  "one-word segments against 12% on segments of ten words or more. Duration weighting — "
  "used throughout the reference benchmark and standard in the field — assigns those short "
  "utterances almost no weight. A corpus in which two of every five utterances fail "
  "completely can therefore be reported, entirely correctly by prevailing convention, as "
  "one in which fewer than one in six do.")
P("The general point is not ours. Liu and Yu [46] make it directly for diarization metrics, "
  "observing that errors in short utterances or segments tend to be overwhelmed by longer "
  "ones, and propose a segment-level Balanced Error Rate in response. What this section adds "
  "is the consequence one stage downstream: the same weighting decision governs the "
  "speaker-attributed failure taxonomy, where it is the difference between reporting that "
  "two in five utterances fail and that fewer than one in six do. The insight about duration "
  "weighting is established; its effect on propagation analysis is what we measure.")
P("This matters beyond bookkeeping because the discounted utterances are not incidental. "
  "34.8% of reference utterances in this corpus are under one second, and they are "
  "backchannels and acknowledgements — the turn-taking signals that make a conversational "
  "transcript usable. The benchmark paper itself notes that multimodal systems miss 'small "
  "utterances like affirmations and interjections'; our numbers indicate that this is not "
  "a peripheral observation but a description of where the errors live.")

H("6.7 WDER Has a Non-Constant Measurement Floor", 2)
P("The oracle system provides an unexpected diagnostic. Its hypothesis segments carry "
  "boundaries and speaker labels bit-identical to the reference, and the speaker "
  "permutation is the identity, so every word is emitted inside a reference segment and "
  "inherits the correct speaker by construction. Its WDER must be zero. It is 5.44.")
P("The residue is an artifact of how WDER is computed. The metric aligns concatenated word "
  "sequences, so whenever the recognizer emits a different number of words inside a segment "
  "than the reference contains, the alignment slips across the segment boundary and pairs "
  "words belonging to adjacent speakers. This would be harmless if it were constant. It is "
  "not: the spurious value runs from 1.73 in the sparsest quartile of segment density to "
  "10.15 in the densest, and correlates +0.714 with overlap ratio and +0.680 with WER.")
P("The consequence for this study is that overlap inflates DER and independently inflates "
  "the WDER artifact, manufacturing correlation between them. All WDER-based inference "
  "here is therefore reported as excess over each clip's own oracle score. The correction "
  "is material.")
TABLE("Table 11. Effect of the floor correction on the study's own headline correlations. "
     "The central findings survive; missed speech does not.",
      ["Relationship", "Raw WDER", "Floor-corrected"],
      [["DER -> WDER", "+0.885", "+0.755"],
       ["Speaker confusion -> WDER", "+0.909", "+0.891"],
       ["Missed speech -> WDER", "+0.331", "+0.086"],
       ["False alarm -> WDER", "+0.317", "+0.335"]],
      bold_rows=(2,))
P("The main results survive the correction. Missed speech does not: almost the whole of "
  "its apparent association with attribution error was the artifact. Reported without the "
  "correction, this study would have claimed an effect that does not exist — and would "
  "have appeared to corroborate the diarization-side literature [12] on the dominance of "
  "missed speech, for the wrong reason.")
P("The consequence beyond this study is more general. Any comparison of WDER across "
  "systems that segment differently is confounded by this floor, because the floor is a "
  "function of segmentation density. That includes the per-system WDER heatmaps published "
  "for this corpus. We do not know how large the effect is on those numbers, and note only "
  "that the confound exists and is not currently controlled anywhere in the literature we "
  "are aware of.")

H("6.8 A Third Measurement Artifact: the Parenthetical Gloss", 2)
P("The same class of problem appears once more, this time in the reference rather than in a "
  "metric, and it is worth reporting for the same reason: it is invisible in the aggregate "
  "and it inflates a headline number by an amount no one has accounted for.")
P("As described in §3.6, the released transcript merges the annotation protocol's two "
  "formats into one field by writing the native-script word followed by its English "
  "original in parentheses. Parentheses are not brackets, so normalisation drops them as "
  "punctuation and the gloss survives as an additional reference token — one that no "
  "recognizer in this study, and none of the eight published systems, ever emits. Across "
  "the corpus these tokens are 12.29% of the reference and are scored wrong in exactly "
  "100.00% of cases in all 22 languages. The exactness is the diagnostic: an acoustic error "
  "rate is never exactly one, and a quantity that is tells you it is not measuring "
  "acoustics. Kashmiri, whose annotators used no glosses, is unaffected and serves as an "
  "internal control.")
TABLE("Table 12. Effect of removing parenthetical glosses from the reference. Pooled over "
      "1,164 clips. The raw column is retained as primary because it is what the published "
      "table was computed against; the stripped column is the corrected absolute value.",
      ["Metric", "Raw reference (primary)", "Gloss-stripped", "Difference"],
      [["WER", "51.85", "45.06", "-6.79"],
       ["cpWER", "57.64", "52.13", "-5.51"],
       ["CER", "44.00", "31.43", "-12.57"],
       ["DER", "23.74", "23.74", "0.00"],
       ["WDER", "13.45", "13.06", "-0.39"]],
      bold_rows=(3, 4))
P("Two properties make this reportable rather than merely a defect to fix quietly. The "
  "first is that it does not touch the study's conclusions. DER uses no text at all. WDER "
  "scores only the aligned chunks the recognizer got right or substituted, and a gloss "
  "token is always a deletion, so it can never be scored directly; recomputing it rather "
  "than assuming as much, it moves from 13.45 to 13.06, the residue being alignment shifts "
  "around the removed token. On the Hindi subset the DER-to-WDER correlation moves from "
  "+0.825 to +0.828 and confusion-to-WDER from +0.944 to +0.949. Every propagation result "
  "in this paper is a function of those two families and is unchanged.")
P("Re-running the full segment alignment against the stripped reference confirms the same "
  "for the taxonomy. Compound failure, the headline class, moves from 41.19% to 40.68% and "
  "attribution-only failure from 2.06% to 2.57%. The E1/E2 boundary shifts further — "
  "successful segments from 9.71% to 14.25%, recognition-only failures from 47.03% to "
  "42.50% — because segments judged incorrect solely on gloss tokens become correct, which "
  "means the successful-segment share used elsewhere in this paper is conservative rather "
  "than optimistic. The conditional probabilities move in the direction that strengthens "
  "the co-occurrence claim of §6.6, not away from it: the probability that the speaker is "
  "wrong given the recognizer succeeded falls from 17.5% to 15.30%, and given it failed "
  "rises from 46.7% to 48.90%, widening the ratio from 2.7 to 3.2. Speaker attribution by "
  "overlap stratum is unchanged to two decimal places, as it must be, since attribution "
  "involves no text.")
P("The second is that the reference implementation behind the published benchmark evidently "
  "does the same thing. Scoring the commercial system's own API output through our "
  "pipeline reproduces its published per-language cpWER only when the glosses are counted — "
  "28.81 against a published 31 for Hindi and 46.31 against 48 for Tamil, where stripping "
  "the glosses gives 18.55 and 31.72. That system emits no Roman-script tokens at all. We "
  "therefore keep the raw field as the primary scoring target, so that our numbers remain "
  "commensurable with the published ones, and report the corrected values alongside. It "
  "also retracts a caveat we had expected to make: our WER-family metrics are not scored "
  "against a harder reference than the published systems were, because they are scored "
  "against the same one.")

H("6.9 Robustness to the Choice of Recognizer", 2)
P("The propagation estimates describe one cascade. To test whether the conclusions are "
  "properties of the phenomenon or of IndicConformer, we substituted Whisper large-v3 with "
  "wav2vec2 forced alignment, holding the diarizer fixed. We verified that the diarization "
  "output is bit-identical between the two systems — same segments, same boundaries, same "
  "speaker labels — so the comparison isolates the recognizer.")
TABLE("Table 13. Robustness. Identical clips, identical diarization (DER 22.37 in both), "
      "different recognizer and different word-timing mechanism.",
      ["Relationship", "Cascade baseline", "WhisperX"],
      [["DER -> WER", "+0.443", "+0.209"],
       ["DER -> WDER", "+0.813", "+0.717"],
       ["Speaker confusion -> WDER", "+0.936", "+0.787"],
       ["Missed speech -> WDER", "+0.017", "+0.085"]])
P("Every qualitative conclusion survives, and the RQ1 contrast widens. The findings "
  "describe diarization-to-ASR propagation rather than a property of one recognizer — "
  "within the coverage the substitution permits, which is narrow and worth stating "
  "precisely.")
LEAD("The coverage limitation, and a finding inside it.",
     "WhisperX ships wav2vec2 alignment models for only four of the 22 languages, and "
     "without word timestamps WDER is not computable. Of those four, two proved unusable: "
     "Whisper large-v3 transcribes Malayalam and, partially, Telugu into English rather "
     "than into the native script, despite being given the language code and the "
     "transcription task explicitly. Measured over sampled clips, native-script output is "
     "approximately 99% for Hindi and 100% for Urdu, 29–49% for Telugu, and 0% for "
     "Malayalam. The alignment model, whose vocabulary is native-script, then discards the "
     "English, leaving 11 words across 42 Malayalam clips. Inspection against the "
     "reference shows the translation is accurate for the opening segments before "
     "compressing and finally degenerating into a repetition loop.")
P("This is worth reporting on its own terms. A WER-only evaluation of that output would "
  "show near-total error and would be read as 'Whisper is poor at Malayalam', when what "
  "occurred is that the system performed a different task. Only inspecting the script of "
  "the output distinguishes the two. We tested and rejected the natural explanation: "
  "code-mixing intensity does not predict the switch within languages, with the "
  "correlation between CMI and native-script retention running the wrong way in both "
  "Hindi (+0.437) and Telugu (+0.242). Per-language training coverage is the more likely "
  "cause.")
P("One further caveat on this robustness test. Whisper is not stronger than IndicConformer "
  "here — Hindi WER 65.80 against 42.94 — so the test spans a range of recognizer quality "
  "from poor to worse. It establishes that the conclusions are not artifacts of one model, "
  "but it does not establish what happens with a genuinely strong recognizer.")

H("6.10 Language and Code-Mixing (RQ5)", 2)
P("All cross-lingual analysis is near-field only. Figure 9 gives the per-language "
  "diagnostic profile.")
FIGURE("fig09_language_heatmap",
       "Figure 9. RQ5. Per-language diagnostics, near-field only, sorted by DER. Shading "
       "is normalised within each column. Missed speech is the largest DER component in "
       "every one of the 22 languages.")
P("The figure makes one point that the aggregate cannot. DER and cpWER decouple by "
  "language: Tamil sits mid-table on DER (25.0) and near the worst on cpWER (74.3), "
  "because its difficulty is recognition rather than diarization; Santali has both the "
  "lowest confusion (2.5) and the lowest WDER (3.6). WDER tracks the confusion column, not "
  "the DER column. Two systems, or two languages, with equal DER can present very "
  "different transcripts.")
P("At family level the propagation relationship is strikingly stable: the correlation "
  "between speaker confusion and floor-corrected WDER is +0.854 for Dravidian and +0.847 "
  "for Indo-Aryan. Sino-Tibetan and Austroasiatic are represented by four and two "
  "recordings respectively and are reported as underpowered rather than omitted. We do not "
  "interpret family differences as effects of family membership: family co-varies with "
  "script, corpus size, recognizer training volume and speaker-pool composition, none of "
  "which this design separates.")
P("For code-mixing, the pre-registered hypothesis H5 held. Code-mixing raises recognition "
  "error substantially — pooled WER rises from 45.5 in the low-CMI bin to 65.1 in the high "
  "bin — while floor-corrected attribution error does not rise with it, and if anything "
  "declines slightly (9.75 to 6.55). Code-mixing is a recognition problem on this corpus, "
  "not a diarization one. Given the measurement caveats of §3.6 — Unicode-block detection "
  "cannot identify an English word transliterated into native script, so CMI is a lower "
  "bound — this analysis is reported as exploratory.")
print("built: sections 4-6")
