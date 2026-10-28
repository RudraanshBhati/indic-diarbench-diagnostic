# =========================================================================
H("7. Error Case Studies")
P("Quantitative estimates say how much and under what conditions; they do not show what a "
  "failure looks like. Qualitative sections are also where a paper is most easily, and "
  "least visibly, cherry-picked: a corpus of 98,537 segments contains a vivid example of "
  "any claim one cares to make. Our selection procedure is therefore mechanical. Each "
  "filter is fixed in code before candidates are inspected, and from the matching segments "
  "we take the one closest to the median segment duration — typical of its class rather "
  "than its most extreme member. Candidate counts are reported alongside each case, so the "
  "prevalence of each mechanism is visible and the selection is reproducible.")
TABLE("Table 14. Failure mechanisms and their prevalence. Each case is the median-duration "
      "match to a filter fixed a priori. The counts are themselves a result: the textbook "
      "attribution error is 0.15% of the corpus, while backchannel loss and boundary word "
      "migration are roughly 13% each.",
      ["#", "Mechanism", "Class", "Matching segments", "% of corpus"],
      [["1", "Clean segment, for contrast", "E1", "3,734", "3.79%"],
       ["2", "Correct words attributed to the wrong speaker", "E3", "151", "0.15%"],
       ["3", "Compound failure under heavy overlap", "E4", "5,562", "5.64%"],
       ["4", "A speaker the system never detected", "E4", "2,014", "2.04%"],
       ["5", "A lost backchannel", "E4", "12,951", "13.14%"],
       ["6", "Words migrating across a turn boundary", "E2", "13,172", "13.37%"],
       ["7", "Heavily code-mixed segment", "E2/E4", "1,872", "1.90%"],
       ["8", "Attribution failing on non-overlapped speech", "E3/E4", "555", "0.56%"]])
P("Two cases carry the argument on their own.")
LEAD("Case 2, gujarati_080 (Gujarati, near-field, 2 speakers).",
     "The system collapsed both reference speakers into a single hypothesis label. The "
     "words are transcribed almost perfectly — segment WER 0.11 on the focus segment, with "
     "the surrounding turns comparably clean — and the transcript is nonetheless unusable, "
     "because every turn is attributed to the same person. The clip records 28.4% speaker "
     "confusion and WDER 34.6 against a cpWER of 78.8. This is the paper's thesis in a "
     "single clip: recognition succeeded and the output failed.")
LEAD("Case 6, maithili_008 (Maithili, near-field, 6 reference speakers, 3 hypothesised).",
     "The hypothesis for one reference segment ends with words that belong to the "
     "following speaker's turn, pulled across during a period of overlap. The mechanism "
     "behind the WDER measurement floor of §6.7 is directly visible in the text rather "
     "than inferred from aggregate statistics. The same clip also shows the "
     "speaker-detection deficit in the aggregate: six reference speakers reduced to three.")
P("The full set of eight cases, each with reference and hypothesis text, timings, speaker "
  "labels, overlap status and error class for the focus segment and its three neighbours "
  "on either side, is released with the code as reports/case_studies.md and is regenerable "
  "from the released pipeline.")

# =========================================================================
H("8. Discussion")
H("8.1 What the Results Establish", 2)
P("Four claims are supported at the level of evidence this design can deliver.")
LEAD("DER measures the wrong half of the task it is used to judge.",
     "It predicts attribution error strongly and recognition error weakly, and the "
     "oracle intervention shows that the second relationship is not merely weak but "
     "absent: given perfect boundaries, the recognizer transcribes no better. A single "
     "aggregate DER is routinely used as a proxy for speaker-attributed transcript "
     "quality; on this corpus it is informative about where words land and uninformative "
     "about whether they are correct.")
LEAD("Speaker confusion is the component that propagates.",
     "It outweighs missed speech and false alarm by roughly twentyfold on attribution "
     "error, and the same model on speaker-agnostic WER inverts that ranking. That "
     "inversion is what distinguishes a specific finding from a general one.")
LEAD("Propagation is co-occurrence, not handoff.",
     "Pure attribution failure is 2.06% of segments while compound failure is 41.19%, and "
     "the conditional probability of a speaker error rises from 17.5% to 46.7% depending "
     "on whether the recognizer succeeded. The two stages fail on the same segments "
     "because a shared condition — principally dense overlap — defeats both.")
LEAD("The failures are concentrated where standard reporting cannot see them.",
     "Compound failure is 41.19% of utterances and 15.06% of speech time. Short "
     "utterances, which are 34.8% of all utterances in this corpus, carry the failures and "
     "almost none of the duration weight.")

H("8.2 Implications for System Design", 2)
P("The mapping from finding to recommendation was specified before the results, so that it "
  "could not be reverse-engineered from whichever outcome appeared.")
P("Because speaker confusion rather than missed speech dominates propagation, the leverage "
  "for speaker-attributed transcription is in speaker representation and clustering — "
  "better embeddings, overlap-aware assignment, or joint modelling that lets lexical "
  "context inform speaker decisions — rather than in voice activity detection. This is a "
  "genuine divergence from the diarization-only literature, where missed speech is the "
  "dominant component [12] and is also the largest component here in all 22 languages. "
  "Missed speech dominates the DER number and does not dominate the downstream "
  "consequence, which is precisely the dissociation a component-level analysis exists to "
  "detect.")
P("Because false alarms are downstream-cheap on attribution and the diarizer under-detects "
  "overlap — the system reproduces only 76% of reference overlapped speech, and "
  "under-detects speaker count on 41.4% of clips — the threshold trade that [30] performs "
  "for cpWER is likely to pay here as well: accepting more false alarms in exchange for "
  "fewer misses would worsen DER while improving the metrics that matter. A practitioner "
  "optimising DER would reject that trade, which is an argument against DER as a tuning "
  "objective rather than an argument about thresholds.")
P("Because attribution collapses past roughly half-overlap while degrading gently below "
  "it, overlap-aware segmentation has a threshold character rather than a linear one. The "
  "marginal return on overlap handling is concentrated in a stratum that clip-level overlap "
  "bins do not isolate.")

H("8.3 Implications for Evaluation Practice", 2)
P("Three of our findings are about measurement rather than about systems, and they "
  "generalise beyond this corpus.")
P("The first is that duration weighting is not a neutral aggregation choice for "
  "conversational speech. It is standard, it is defensible for comparing total "
  "transcription burden, and it systematically discounts the short utterances where "
  "failures concentrate. We do not propose replacing it; we propose reporting both, since "
  "the two answer different questions and, on this corpus, differ by a factor of nearly "
  "three on the compound-failure rate.")
P("The second is that WDER has a measurement floor that varies with segmentation density. "
  "A metric intended to isolate attribution returns 5.44 on a system with no attribution "
  "error at all, and the residue correlates +0.714 with overlap — one of the very "
  "variables such analyses condition on. Any cross-system WDER comparison between systems "
  "that segment differently inherits this confound. The correction we apply, subtracting "
  "each clip's own oracle score, requires an oracle-diarization run and is therefore "
  "available to anyone evaluating a cascade, though not to anyone evaluating a black-box "
  "joint system.")
P("The third is that a reference transcript can carry a scoring artifact that no system "
  "can avoid and that no aggregate reveals. This corpus merges its two annotation formats "
  "into one field as a parenthetical gloss, and scoring that field as written charges every "
  "recognizer for 12.29% of reference tokens it was never going to produce — the published "
  "figures for this corpus included, since the same convention reproduces them. The general "
  "lesson is not about parentheses. It is that a reference format designed for human "
  "readers can encode more than one transcript, and that the error rate on the affected "
  "tokens is diagnostic: ours was exactly 100.00% in all 22 languages, which no acoustic "
  "process produces. Checking whether any identifiable class of reference token is failed "
  "at exactly one is a cheap and general audit.")
P("A fourth observation is narrower but bears on reproducibility. The WDER values published "
  "for this corpus are not reproducible under the definition their citation describes, and "
  "the inconsistency is demonstrable from the benchmark's own reported speaker-confusion "
  "figures without reference to our pipeline. We identify the problem and deliberately "
  "decline to speculate about its cause: we tested eight candidate definitions and none "
  "fits the published cells. The practical recommendation is that papers reporting WDER "
  "state the formula rather than only the citation.")

H("8.4 Implications for Indic Speech Technology", 2)
P("The equity argument for diagnostic evaluation is stronger here than the general "
  "methodological one. Duration-weighted corpus aggregates on this corpus are dominated by "
  "the ten large languages, which hold 90.2 of the 107.7 hours. The twelve remaining "
  "languages contribute little to any headline number and exist in near-field only. A "
  "system tuned to the aggregate is tuned to the well-resourced languages under the "
  "easiest acoustic condition, and the aggregate will not report that it has been.")
P("Component-level, condition-stratified diagnosis makes the failure mode visible and, "
  "more usefully, actionable. 'Kashmiri cpWER is high' supports no intervention. The "
  "per-language profile in Figure 9 does: Santali's low confusion and low WDER against "
  "Telugu's high values at similar corpus size indicate different problems requiring "
  "different remedies. Given that the small languages are precisely the ones for which "
  "additional training data is most expensive to collect, knowing which component to "
  "target is worth more there than anywhere else in the corpus.")

H("8.5 Relation to the Reference Benchmark", 2)
P("This work is complementary to Indic DiarBench and depends on it. The benchmark "
  "establishes that speaker-attributed ASR on Indian conversational speech is hard, "
  "quantifies how hard across 22 languages and eight systems, and supplies the corpus, the "
  "metric protocol and the calibration targets used here. We claim none of that. Several "
  "things they publish are explicitly not claimed as contributions: the DER three-way "
  "decomposition, the marginal overlap–DER relationship, the per-language heatmaps, and "
  "the observation that Dravidian near-field cpWER exceeds Indo-Aryan at comparable DER.")
P("The distinction is one of level and of question. Their analysis is duration-weighted, "
  "aggregate, over eight systems, and never descends below the language level; ours is "
  "segment-level over 1,164 clips from 590 recordings with a frozen system and a controlled "
  "intervention. Their question is which system is best; ours is which failure becomes "
  "which failure, and under what conditions. What is new is the regression of downstream "
  "error on error components, which n = 8 cannot support; the segment-level linkage; the "
  "oracle contrast that licenses causal language; the confound control; and the extension "
  "to the cascaded architecture their evaluation excluded by design.")

# =========================================================================
H("9. Limitations")
LEAD("Results are conditional on the chosen baseline.",
     "Propagation estimates describe the pyannote + IndicConformer cascade. The WhisperX "
     "substitution shows the qualitative conclusions survive a change of recognizer, but "
     "its usable coverage is two of 22 languages and the substituted recognizer is weaker "
     "rather than stronger, so the range of recognizer quality tested runs from poor to "
     "worse. What happens with a genuinely strong recognizer is untested. No joint "
     "diarization-ASR system was built, so cascaded-versus-joint claims are outside the "
     "scope of this design.")
LEAD("Recognition quality is low in absolute terms.",
     "Corpus WER is 51.85, and the oracle run shows this is a property of the recognizer "
     "rather than of segmentation. Successful segments are consequently only 9.71% of the "
     "total, which compresses the absolute E1–E4 shares. The conditional probabilities, "
     "which do not depend on the base rate of recognition success, are the robust reading "
     "and are what §8.1 relies on.")
LEAD("The pre-registered random-effects specification was not identifiable.",
     "92% of recordings contribute a single clip, so a random intercept for recording is "
     "estimated from almost no within-group replication. We substituted cluster-robust "
     "standard errors, which address the same non-independence. Both specifications were "
     "fitted and agree, but the substitution is a departure from the registered protocol "
     "and is reported as such.")
LEAD("Coverage is unbalanced and the imbalance is systematic.",
     "Twelve of 22 languages exist only in near-field, and condition availability is "
     "perfectly confounded with corpus size, so no analysis on this corpus can fully "
     "separate language from acoustic condition. Restricting cross-lingual work to "
     "near-field mitigates but does not eliminate this.")
LEAD("Per-language statistical power is low.",
     "Kashmiri contributes 20 clips, Maithili 24, Dogri 26. Family-level claims are the "
     "ones the design supports, and two of the four families are underpowered. "
     "Family differences are associations, not effects of family membership: family "
     "co-varies with script, corpus size, recognizer training volume and speaker pool.")
LEAD("Code-mixing measurement is automatic and imperfect.",
     "Unicode-block script detection cannot identify a borrowed English word transliterated "
     "into native script, which is common in Indian conversational speech and is "
     "systematically counted as monolingual, so the CMI is a lower bound. The independent "
     "annotator bracket signal covers only 71 of 1,164 clips and is concentrated in Tamil "
     "in-the-wild material, so it validates rather than replaces the CMI. Both transcript "
     "formats described in the dataset paper are in fact recoverable from the released "
     "field (§3.6), so a script-robustness contrast is executable; we leave it to future "
     "work rather than claiming it here.")
LEAD("WER is uncalibrated.",
     "The benchmark publishes no WER, so our normalisation cannot be validated against an "
     "external reference. WER is used chiefly as the speaker-blind side of a contrast in "
     "which a constant offset cancels. cpWER, which is calibrated, reproduces a published "
     "per-language cell to within one point on two language families.")
LEAD("Association is not causation, except where it is.",
     "Clip-level regressions estimate associations. The oracle contrast is an intervention "
     "on the diarizer with everything else held fixed, and supports causal language for "
     "the aggregate effect of diarization quality. It does not identify the causal effect "
     "of an individual DER component, since we cannot intervene on missed speech "
     "independently of confusion.")

# =========================================================================
H("10. Conclusion and Future Work")
P("Aggregate benchmark scores establish that speaker-attributed ASR on Indian "
  "conversational speech is unsolved. They do not explain it, and in at least one "
  "documented case they invert the ordering they appear to imply. Explanation requires "
  "descending below the aggregate — to error components, to individual reference segments, "
  "and to a design that holds constant the conditions under which those segments occur.")
P("This paper contributes that apparatus and the results of applying it. Over 1,164 clips "
  "and 98,537 reference segments spanning all 22 scheduled languages, diarization error "
  "predicts attribution error strongly and recognition error weakly, with the difference "
  "between the two correlations at +0.472 [+0.408, +0.543]. Speaker confusion is the "
  "component responsible, outweighing missed speech and false alarm by roughly twentyfold "
  "on attribution error while the same model on speaker-agnostic WER inverts that ranking. "
  "A controlled oracle-diarization intervention attributes 8.73 pp of attribution error to "
  "diarization and an amount indistinguishable from zero to recognition. Propagation "
  "operates by co-occurrence rather than handoff: pure attribution failures are 2% of "
  "segments while compound failures are 41%, and attribution accuracy collapses from 75% "
  "to 28% once a segment is more than half overlapped.")
P("Three results concern measurement. Failures concentrate on short utterances, so "
  "duration-weighted reporting — the field's standard — represents a corpus in which two "
  "of every five utterances fail completely as one in which fewer than one in six do. "
  "WDER carries a measurement floor that scales with segmentation density and overlap, "
  "which confounds cross-system comparison and which, uncorrected, would have led this "
  "study to report an effect of missed speech that does not exist. And the reference "
  "itself carries a scoring artifact — a parenthetical gloss format that charges every "
  "system for 12.29% of tokens it cannot produce — which inflates the WER-family figures "
  "published for this corpus without touching any attribution result. In each case the "
  "quantity that misleads is not wrong so much as unexamined.")
P("Four directions follow, ordered by how directly the results inform them.")
LEAD("Overlap-aware segmentation with a threshold-shaped objective.",
     "Attribution does not degrade linearly with overlap; it holds up to roughly half "
     "overlap and then collapses. The diagnosed defect is specific — the system reproduces "
     "76% of reference overlapped speech — and the oracle run bounds the available gain "
     "before any tuning is attempted. We are pursuing this as a separate intervention "
     "rather than as a modification to the frozen baseline analysed here.")
LEAD("Component-weighted diarization objectives.",
     "If confusion dominates the downstream consequence while missed speech dominates the "
     "DER number, DER is a mis-weighted objective for speaker-attributed transcription. A "
     "weighted variant, or direct WDER-driven threshold selection, is the natural "
     "replacement and is testable with the apparatus released here.")
LEAD("Cross-lingual transfer targeted by component.",
     "Component-level diagnosis identifies what to transfer. If a low-resource language "
     "fails predominantly through missed speech, transferring a speech activity model is "
     "cheap and sufficient; if it fails through confusion, speaker representations must be "
     "adapted, which is considerably harder. Figure 9 provides that diagnosis per language.")
LEAD("Replication with a strong recognizer.",
     "The clearest gap in this study is that both recognizers tested are weak in absolute "
     "terms. Whether the propagation structure holds when recognition is strong is the "
     "single most valuable follow-up, and it requires only re-running the released "
     "pipeline with a better model.")
P("The framework, the fixed analysis constants, the figures and the segment-level tables "
  "are released with the code, and every result in this paper is regenerable from them.")

# =========================================================================
H("References")
refs = [
 '[1] D. Mehendale, A. Mehndiratta, D. Rathi, K. Bhogale, and M. M. Khapra, "Indic DiarBench: A multilingual joint diarization and ASR benchmark for Indian languages," arXiv:2607.23808, 2026.',
 '[2] T. J. Park, N. Kanda, D. Dimitriadis, K. J. Han, S. Watanabe, and S. Narayanan, "A review of speaker diarization: Recent advances with deep learning," Computer Speech & Language, vol. 72, p. 101317, 2022.',
 '[3] H. Bredin, "pyannote.audio 2.1 speaker diarization pipeline: Principle, benchmark, and recipe," in Proc. Interspeech, 2023, pp. 1983–1987.',
 '[4] A. Plaquet and H. Bredin, "Powerset multi-class cross entropy loss for neural speaker diarization," in Proc. Interspeech, 2023.',
 '[5] D. Snyder, D. Garcia-Romero, G. Sell, D. Povey, and S. Khudanpur, "X-vectors: Robust DNN embeddings for speaker recognition," in Proc. ICASSP, 2018, pp. 5329–5333.',
 '[6] B. Desplanques, J. Thienpondt, and K. Demuynck, "ECAPA-TDNN: Emphasized channel attention, propagation and aggregation in TDNN based speaker verification," in Proc. Interspeech, 2020.',
 '[7] Y. Fujita, N. Kanda, S. Horiguchi, Y. Xue, K. Nagamatsu, and S. Watanabe, "End-to-end neural speaker diarization with self-attention," in Proc. ASRU, 2019, pp. 296–303.',
 '[8] S. Horiguchi, Y. Fujita, S. Watanabe, Y. Xue, and P. García, "Encoder-decoder based attractors for end-to-end neural diarization," IEEE/ACM Trans. Audio, Speech, Lang. Process., vol. 30, pp. 1493–1507, 2022.',
 '[9] T. Park, I. Medennikov, K. Dhawan, W. Wang, H. Huang, N. R. Koluguri, K. C. Puvvada, J. Balam, and B. Ginsburg, "Sortformer: A novel approach for permutation-resolved speaker supervision in speech-to-text systems," in Proc. ICML, 2025.',
 '[10] I. Medennikov, T. Park, W. Wang, H. Huang, K. Dhawan, J. Wang, J. Balam, and B. Ginsburg, "Streaming Sortformer: Speaker cache-based online speaker diarization with arrival-time ordering," 2025.',
 '[11] J. Han, F. Landini, J. Rohdin, A. Silnova, M. Diez, and L. Burget, "Leveraging self-supervised learning for speaker diarization," 2024.',
 '[12] L. A. Lanzendörfer, F. Grötschla, C. Blaser, and R. Wattenhofer, "Benchmarking diarization models," arXiv:2509.26177, 2025.',
 '[13] E. Pacheco, A. Orhon, B. Durmus, B. Munyampirwa, and A. Leonov, "SDBench: A comprehensive benchmark suite for speaker diarization," in Proc. Interspeech, 2025, pp. 1598–1602.',
 '[14] A. Vinnikov et al., "NOTSOFAR-1 challenge: New datasets, baseline, and tasks for distant meeting transcription," in Proc. Interspeech, 2024, pp. 5003–5007.',
 '[15] J. Carletta et al., "The AMI meeting corpus: A pre-announcement," in Proc. MLMI, 2005, pp. 28–39.',
 '[16] F. Yu, S. Zhang, Y. Fu, L. Xie et al., "M2MeT: The ICASSP 2022 multi-channel multi-party meeting transcription challenge," in Proc. ICASSP, 2022, pp. 6167–6171.',
 '[17] N. Ryant et al., "The third DIHARD diarization challenge," in Proc. Interspeech, 2021, pp. 3570–3574.',
 '[18] J. S. Chung, J. Huh, A. Nagrani, T. Afouras, and A. Zisserman, "Spot the conversation: Speaker diarisation in the wild," in Proc. Interspeech, 2020, pp. 299–303.',
 '[19] S. Baghel et al., "The DISPLACE challenge 2023 — Diarization of speaker and language in conversational environments," in Proc. Interspeech, 2023, pp. 3562–3566.',
 '[20] S. B. Kalluri et al., "The second DISPLACE challenge: Diarization of speaker and language in conversational environments," in Proc. Interspeech, 2024, pp. 1630–1634.',
 '[21] T. Javed, J. Nawale, E. I. George, S. Joshi, K. S. Bhogale et al., "IndicVoices: Towards building an inclusive multilingual speech dataset for Indian languages," in Findings of ACL, 2024, pp. 10740–10782.',
 '[22] A. Radford, J. W. Kim, T. Xu, G. Brockman, C. McLeavey, and I. Sutskever, "Robust speech recognition via large-scale weak supervision," in Proc. ICML, 2023, pp. 28492–28518.',
 '[23] A. Conneau, M. Ma, S. Khanuja, Y. Zhang, V. Axelrod, S. Dalmia, J. Riesa, C. Rivera, and A. Bapna, "FLEURS: Few-shot learning evaluation of universal representations of speech," in Proc. IEEE SLT, 2023, pp. 798–805.',
 '[24] R. Ardila et al., "Common Voice: A massively-multilingual speech corpus," in Proc. LREC, 2020, pp. 4218–4222.',
 '[25] N. Kanda, Y. Gaur, X. Wang, Z. Meng, and T. Yoshioka, "Serialized output training for end-to-end overlapped speech recognition," 2020.',
 '[26] N. Kanda, X. Xiao, Y. Gaur, X. Wang, Z. Meng, Z. Chen, and T. Yoshioka, "Transcribe-to-diarize: Neural speaker diarization for unlimited number of speakers using end-to-end speaker-attributed ASR," in Proc. ICASSP, 2022, pp. 8082–8086.',
 '[27] S. Watanabe, M. Mandel, J. Barker, E. Vincent, A. Arora, X. Chang et al., "CHiME-6 challenge: Tackling multispeaker speech recognition for unsegmented recordings," in Proc. CHiME Workshop, 2020.',
 '[28] L. El Shafey, H. Soltau, and I. Shafran, "Joint speech recognition and speaker diarization via sequence transduction," in Proc. Interspeech, 2019, pp. 396–400.',
 '[29] T. von Neumann, C. Boeddeker, M. Delcroix, and R. Haeb-Umbach, "MeetEval: A toolkit for computation of word error rates for meeting transcription systems," in CHiME-7 Workshop, 2023.',
 '[30] H. Taherian and D. L. Wang, "Multi-channel conversational speaker separation via neural diarization," arXiv:2311.08630, 2023.',
 '[31] M. Huo, Y. Shao, and Y. Zhang, "TagSpeech: End-to-end multi-speaker ASR and diarization with fine-grained temporal grounding," arXiv:2601.06896, 2026.',
 '[32] S. Chen et al., "WavLM: Large-scale self-supervised pre-training for full stack speech processing," IEEE J. Sel. Topics Signal Process., vol. 16, no. 6, pp. 1505–1518, 2022.',
 '[33] B. Gambäck and A. Das, "On measuring the complexity of code-mixing," in Proc. ICON, 2014.',
 '[34] D. Bates, M. Mächler, B. Bolker, and S. Walker, "Fitting linear mixed-effects models using lme4," Journal of Statistical Software, vol. 67, no. 1, pp. 1–48, 2015.',
 '[35] B. Efron and R. J. Tibshirani, An Introduction to the Bootstrap. Chapman & Hall, 1993.',
 '[36] H. Bredin, "pyannote.metrics: A toolkit for reproducible evaluation, diagnostic, and error analysis of speaker diarization systems," in Proc. Interspeech, 2017, pp. 3587–3591.',
 '[37] Y. Benjamini and Y. Hochberg, "Controlling the false discovery rate: A practical and powerful approach to multiple testing," J. R. Stat. Soc. B, vol. 57, no. 1, pp. 289–300, 1995.',
 '[38] K. S. Bhogale, S. Sundaresan, A. Raman, T. Javed, M. M. Khapra, and P. Kumar, "Vistaar: Diverse benchmarks and training sets for Indian language ASR," in Proc. Interspeech, 2023.',
 '[39] K. S. Bhogale, A. Raman, T. Javed, S. Doddapaneni, A. Kunchukuttan, P. Kumar, and M. M. Khapra, "Effectiveness of mining audio and text pairs from public data for improving ASR systems for low-resource languages," in Proc. ICASSP, 2023.',
 '[40] O. Sadjadi, C. Greenberg, E. Singer, L. Mason, and D. Reynolds, "NIST speaker recognition evaluation plan," Technical Report, NIST, 2021.',
 '[41] X. Anguera, S. Bozonnet, N. Evans, C. Fredouille, G. Friedland, and O. Vinyals, "Speaker diarization: A review of recent research," IEEE Trans. Audio, Speech, Lang. Process., vol. 20, no. 2, pp. 356–370, 2012.',
 '[42] M. Bain, J. Huh, T. Han, and A. Zisserman, "WhisperX: Time-accurate speech transcription of long-form audio," in Proc. Interspeech, 2023.',
 '[43] F. Landini, J. Profant, M. Diez, and L. Burget, "Bayesian HMM clustering of x-vector sequences (VBx) in speaker diarization: Theory, implementation and analysis on standard tasks," 2020.',
 '[44] A. Baevski, H. Zhou, A. Mohamed, and M. Auli, "wav2vec 2.0: A framework for self-supervised learning of speech representations," in Proc. NeurIPS, 2020.',
 '[45] T. von Neumann, C. Boeddeker, M. Delcroix, and R. Haeb-Umbach, "Word error rate definitions and algorithms for long-form multi-talker speech recognition," IEEE/ACM Trans. Audio, Speech, Lang. Process., vol. 33, pp. 3174–3188, 2025.',
 '[46] T. Liu and K. Yu, "BER: Balanced error rate for speaker diarization," arXiv:2211.04304, 2022.',
]
for r in refs:
    p = doc.add_paragraph()
    run = p.add_run(r)
    run.font.size = Pt(9)
    p.paragraph_format.space_after = Pt(3)

doc.save(OUT)
print(f"built: sections 7-11 + references")
print(f"SAVED -> {OUT}")
