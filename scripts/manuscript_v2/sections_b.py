# §5 Experimental Setup, §6 Results, §7 Discussion, §8 Conclusion, references.
# Executed by build.py in its namespace, after sections_a.py.

H("5. Experimental Setup", 1)
H("5.1 Experimental Protocol", 2)
P("Every corpus aggregate is pooled over reference units rather than averaged over clips, so "
  "that a four-second clip does not weigh as much as an hour-long one. Every interval is a 95% "
  "percentile bootstrap that resamples recordings with all their clips (2,000 draws). "
  "Thresholds, bins, hyperparameters and the list of feature-set comparisons were fixed in "
  "code before the corresponding result was computed.")

H("5.2 Diarization and ASR Configuration", 2)
P("The primary cascade is pyannote speaker-diarization-3.1 [18], run without a speaker-count "
  "hint, followed by IndicConformer-600M [19] with CTC decoding, given the language of the "
  "clip. IndicConformer is the only open recognizer covering all 22 languages and, in a recent "
  "independent benchmark of Indian speech, the strongest open model in almost every language "
  "it was tested on (8.2% WER on Hindi against 13.7% for the next open system) [20]. The high "
  "error rates below therefore reflect the difficulty of multi-party conversation rather than "
  "the choice of recognizer. The oracle system replaces the diarizer's turns with the "
  "reference utterances and changes nothing else.")
P("The second diarizer is DiariZen [21] (WavLM-based segmentation with VBx clustering; "
  "checkpoint diarizen-wavlm-large-s80-md, released for non-commercial use), with every "
  "hyperparameter as shipped. Its turns are transcribed by the same recognizer through the "
  "same code path, so the existing oracle is a valid reference point for it. It was run on "
  "the 94 Hindi clips (64 recordings).")
NOTE("The second diarizer covers one language. Extending it to all 22 is about nine GPU hours "
     "and would replace 'on Hindi' throughout Section 6.7 with a corpus-level statement.")

H("5.3 Prediction Models and Baselines", 2)
P("Feature sets, in order of information: DER alone; its three components; components plus "
  "speaker-count error; conversation shape and context; all reference-based features together; "
  "system output and context; uncertainty alone; system output, uncertainty and context. A "
  "model predicting the training mean is the floor. The gradient-boosted model uses 300 trees "
  "of depth 3 with learning rate 0.05; ridge regression selects its penalty by generalised "
  "cross-validation inside each training fold.")

H("5.4 Evaluation Measures", 2)
P("Regression is scored by R², mean absolute error and Spearman correlation on held-out "
  "recordings; detection of severe degradation by area under the ROC curve. To express "
  "prediction as a decision, we rank clips by predicted degradation and report the share of "
  "all diarization-induced word errors found when the riskiest clips are reviewed first, with "
  "the budget counted in words; random order and a ranking by true degradation bound it below "
  "and above.")

# --------------------------------------------------------------------------- #
H("6. Results and Analysis", 1)
H("6.1 Diarization and Downstream ASR Performance", 2)
TABLE("Table 2. Pooled performance of the primary cascade and of the same cascade with "
      "reference diarization (%).",
      ["System", "DER", "Miss", "False alarm", "Confusion", "WER", "cpWER", "WDER"],
      [["pyannote 3.1 + IndicConformer", "23.74", "11.39", "2.90", "9.46", "51.85", "57.64", "13.45"],
       ["reference timeline + IndicConformer", "0", "0", "0", "0", "51.51", "—", "5.44"]])
TABLE("Table 3. Cost of imperfect diarization: primary cascade minus oracle, in percentage "
      "points, with 95% intervals over recordings.",
      ["Metric", "Cost", "95% interval"],
      [["WER", "+0.64", "[−0.01, +1.29]"],
       ["cpWER", "+6.90", "[+5.74, +8.10]"],
       ["WDER", "+8.73", "[+7.84, +9.67]"]])
P("Diarization errors do not make the recognizer hear different words: the effect on WER is "
  "indistinguishable from zero. They change who the words are credited to. A system evaluated "
  "on WER alone would look unaffected by a diarizer that costs it seven points of "
  "speaker-attributed accuracy. This answers RQ1 and fixes the target of everything that "
  "follows: the degradation worth predicting is in cpWER and WDER. At clip level ΔWER "
  "has a standard deviation of 5.7 points around a mean near zero, and no feature set "
  "explains more than 17% of it (Section 6.4).")
FIGURE("fig11_causal_decomposition",
       "Figure 1. Cost of imperfect diarization on WER, cpWER and WDER, from the oracle "
       "comparison.")

H("6.2 Impact of Diarization Error Components on ASR", 2)
TABLE("Table 4. Marginal cost of each DER component: points of degradation per point of "
      "error, the three components fitted jointly.",
      ["Component", "ΔcpWER", "ΔWDER", "ΔWER (control)"],
      [["Speaker confusion", "+1.19 [1.11, 1.28]", "+1.04 [0.99, 1.08]", "+0.14 [0.09, 0.19]"],
       ["Missed speech", "−0.39 [−0.51, −0.28]", "−0.15 [−0.24, −0.07]", "−0.10 [−0.20, −0.02]"],
       ["False alarm", "+0.03 [−0.25, 0.29]", "+0.10 [−0.15, 0.33]", "+0.23 [0.07, 0.39]"]])
LEAD("Confusion.", "A point of speaker confusion costs slightly more than a point of cpWER. "
     "This is the magnitude the two-speaker argument of [10] predicts, measured. The "
     "relationship is flat below about 4% confusion and close to linear above it; the highest "
     "octile of clips averages 28% confusion and 30 points of degradation, with no sign of "
     "saturation in the observed range.")
LEAD("Missed speech.", "The negative coefficient does not mean that missing speech helps. "
     "Missed speech correlates +0.68 with overlap, because most of what the diarizer misses "
     "is the second voice in overlapped speech, and the single-speaker recognizer cannot "
     "transcribe that speech even when the oracle hands it the boundaries. The oracle loses "
     "those words too, so the gap closes. Adding overlap ratio to the fit moves the missed-speech "
     "coefficient from −0.39 to −0.03 and leaves confusion at 1.23. Missed speech "
     "therefore has no cost that better diarization alone would recover in this cascade. This "
     "partly disagrees with [9], who reason that missed speech is particularly detrimental; "
     "their setting (separated multi-channel English, a different recognizer) differs from "
     "ours, and we read the disagreement as a statement about cascades with a single-speaker "
     "recognizer.")
LEAD("False alarm.", "Uncontrolled, degradation rises from 2.7 to 15.7 points across the "
     "range of false alarm. With confusion held fixed its cost is zero. False alarm travels "
     "with confusion in far-field recordings and does no damage of its own to attribution. It "
     "is the only component with a detectable effect on plain WER, consistent with the "
     "recognizer emitting words for non-speech.")
P("The cost of a point of confusion falls as the conversation becomes harder: 1.49 at under "
  "5% overlap against 1.01 above 20%, and 1.35 with two speakers against 0.99 with five or "
  "more. Where much of the speech is already unrecoverable, further confusion has less left to "
  "damage.")

H("6.3 Failure Regimes: A Negative Result", 2)
P("K-means on the transformed error profile, with k chosen by the pre-registered stability "
  "rule, gives four clusters with a bootstrap adjusted Rand index of 0.83. Ordered by cost "
  "they look like regimes: a benign group (+1.2 points of ΔcpWER), a group dominated by "
  "missed speech (+3.9), a many-speaker group in which the diarizer finds too few speakers "
  "(+8.2), and a group with high false alarm and confusion (+19.8). We do not report them as "
  "a finding, for two reasons.")
TABLE("Table 5. Agreement of the four clusters with the same analysis under a changed recipe "
      "or sample (adjusted Rand index; 1.0 is identical).",
      ["Change", "Agreement"],
      [["Gaussian mixture in place of k-means", "0.26"],
       ["No variance-stabilising transform", "0.69"],
       ["One clip per recording", "0.48"],
       ["Recordings contributing a single clip only (543)", "0.46"],
       ["Clustering recordings instead of clips", "0.39"]])
P("First, the clusters are a property of the recipe. Bootstrap stability shows only that one "
  "algorithm agrees with itself on resampled data. Second, the cluster label carries no "
  "information beyond the components: it explains 24% of the variation in ΔcpWER against "
  "63% for the three continuous components, and added to them it changes R² by 0.000 "
  "[−0.005, +0.005]. The best silhouette over k from 2 to 8 is 0.30, and the mixture "
  "model's information criterion is still improving at k = 7 with no elbow. The error profile "
  "is a continuum that k-means partitions reproducibly but arbitrarily. Its two main axes are "
  "informative in a different way: the direction of greatest variation (41% of variance; "
  "missed speech with under-counted speakers) is nearly unrelated to damage (r = +0.20), "
  "while the second (33%; false alarm with confusion) carries it (r = +0.60). The largest "
  "differences between recordings are not the costly ones.")

H("6.4 ASR Degradation Prediction Results", 2)
TABLE("Table 6. Predicting clip-level ΔcpWER on held-out recordings (gradient-boosted "
      "model; ridge R² in the last column).",
      ["Feature set", "Needs reference", "R² [95% interval]", "Severe-clip AUROC", "Ridge R²"],
      [["DER only", "yes", "0.36 [0.25, 0.48]", "0.83", "0.37"],
       ["Components", "yes", "0.63 [0.58, 0.69]", "0.93", "0.66"],
       ["Components + speaker-count error", "yes", "0.63 [0.59, 0.70]", "0.93", "0.66"],
       ["Conversation shape + context", "yes", "0.28 [0.21, 0.37]", "0.77", "0.29"],
       ["All reference-based", "yes", "0.75 [0.71, 0.80]", "0.95", "0.74"],
       ["System output + context", "no", "0.40 [0.32, 0.50]", "0.76", "0.38"],
       ["Uncertainty only", "no", "0.35 [0.28, 0.46]", "0.75", "0.20"],
       ["System output + uncertainty + context", "no", "0.47 [0.41, 0.56]", "0.80", "0.42"]])
TABLE("Table 7. Paired differences in R² on the same clips.",
      ["Comparison", "ΔR² [95% interval]"],
      [["Components over DER", "+0.26 [0.18, 0.37]"],
       ["Speaker-count error over components", "+0.01 [−0.00, 0.01]"],
       ["Conversation shape over diarization errors", "+0.12 [0.08, 0.16]"],
       ["Uncertainty over system output", "+0.08 [0.04, 0.12]"],
       ["System output + uncertainty over DER", "+0.11 [−0.00, 0.24]"],
       ["All reference-based over system output + uncertainty", "+0.27 [0.21, 0.34]"]])
P("Decomposing DER nearly doubles what it explains, and the shape of the conversation adds a "
  "further 0.12. With the reference, a linear model does as well as boosted trees (0.74 "
  "against 0.75): the relationship is close to additive, and the result should not be credited "
  "to the learning algorithm. The same pattern holds for ΔWDER (0.53, 0.73, 0.77 for DER, "
  "components and all reference-based features) and against the gloss-stripped reference. "
  "For the ΔWER control no feature set exceeds 0.17.")
P("Without the reference the picture is different. Features of the system's own output "
  "explain 0.40, not significantly more than DER alone. Adding the diarizer's uncertainty "
  "raises this to 0.47, a gain whose interval excludes zero and which is absent for the "
  "ΔWER control (+0.02 [−0.02, 0.05]). Here the trees matter: uncertainty alone "
  "scores 0.20 under ridge and 0.35 boosted. The reference remains worth 0.27, and the "
  "reference-free model is not significantly better than DER, which itself requires the "
  "reference.")
TABLE("Table 8. Triage: share of diarization-induced word errors found when the riskiest "
      "clips are reviewed first, at a budget of 10% of words.",
      ["Ranking", "Damage found"],
      [["Random order", "10%"], ["DER", "33%"], ["Components", "38%"],
       ["All reference-based", "40%"], ["System output", "34%"],
       ["System output + uncertainty", "30%"], ["True degradation (ceiling)", "43%"]])
P("As a decision rule the reference-based model recovers 92% of the gain that a perfect "
  "ranking would give. Uncertainty improves R² but not the ranking of the costliest clips "
  "at this budget; we do not claim that it improves triage.")

H("6.5 Explainability and Feature Importance", 2)
P("In the reference-based model, speaker confusion accounts for 44% of mean absolute SHAP "
  "and no other feature exceeds 9%. The next are the share of heavily overlapped utterances "
  "(8%), code-mixing index (7%) and overlap ratio (5%), all pushing the prediction down once "
  "confusion is known, the saturation seen in Section 6.2. The code-mixing effect is largely "
  "an artifact of the reference: against the gloss-stripped target it falls from third place "
  "to eighth (3%), because gloss tokens are always wrong and dilute every rate in proportion "
  "to code-mixing. In the reference-free model the leading features are speaker balance (12%), "
  "the distance between the two closest speaker centroids (9%), speech fraction (9%), the mean "
  "assignment margin (9%) and posterior entropy (6%).")

H("6.6 Language-wise and Condition-wise Analysis", 2)
TABLE("Table 9. Transfer of the ΔcpWER predictor to a language or recording condition "
      "absent from training (R²).",
      ["Feature set", "Grouped CV", "Held-out language", "Held-out condition"],
      [["All reference-based", "0.75", "0.74", "0.73"],
       ["System output + context", "0.40", "0.38", "0.04"],
       ["System output + uncertainty + context", "0.47", "0.45", "0.36"]])
P("The reference-based predictor loses almost nothing on a language or condition it has never "
  "seen. Within conditions it is most accurate on far-field (0.84) and least on near-field "
  "(0.68). The reference-free predictor transfers across languages but collapses across "
  "conditions: statistics of a diarizer's output mean different things in different rooms. "
  "The diarizer's uncertainty restores most of that transfer (0.04 to 0.36), which is its "
  "clearest contribution. Indo-Aryan and Dravidian languages behave alike; the Sino-Tibetan "
  "and Austroasiatic families rest on four and two recordings and support no conclusion.")

H("6.7 Robustness to the Diarizer", 2)
TABLE("Table 10. Two diarizers on the 94 Hindi clips, same recognizer and audio (%).",
      ["Diarizer", "DER", "Miss", "False alarm", "Confusion", "WER", "cpWER", "WDER"],
      [["pyannote 3.1", "22.70", "11.43", "2.89", "8.38", "42.95", "47.92", "10.26"],
       ["DiariZen", "18.05", "10.10", "3.43", "4.53", "42.08", "42.80", "7.57"],
       ["Reference timeline", "0", "0", "0", "0", "43.46", "43.77", "5.43"]])
P("DiariZen roughly halves confusion and leaves the other components where they were; cpWER "
  "falls by five points and WER by less than one. Taking, for each clip, the difference "
  "between the two diarizers in each component and in degradation removes every property of "
  "the conversation from the comparison. Regressing one on the other gives a cost of 1.33 "
  "points of ΔcpWER per point of confusion [1.13, 1.56] and 1.02 of ΔWDER [0.89, "
  "1.14], against 1.19 and 1.04 from the primary diarizer across the corpus. Missed speech "
  "(0.22 [−0.25, 0.72]) and false alarm (0.83 [−0.46, 1.65]) have no detectable cost.")
P("Transfer of the predictor is partial. A model fitted on pyannote clips from other "
  "recordings predicts DiariZen's degradation with the same absolute error as pyannote's (3.4 "
  "against 3.5 points) and no bias, but explains much less of it (R² 0.53 against 0.86, "
  "with an interval reaching below zero), because DiariZen leaves little to explain: its mean "
  "ΔcpWER on Hindi is +0.35 points and negative for half the clips, and its cpWER is "
  "below the oracle's. The reference-free model does not transfer at all (R² below zero). "
  "Features read from a diarizer's output are specific to that diarizer.")

H("6.8 Where Attribution Fails: Utterance Length", 2)
TABLE("Table 11. Speaker attribution by reference utterance length (primary cascade, 90,935 "
      "utterances).",
      ["Words", "Speaker wrong", "Share of utterances", "Share of words",
       "Share of wrong utterances", "Share of wrong words"],
      [["1", "76.6%", "21.2%", "1.6%", "37.6%", "8.4%"],
       ["2–4", "63.3%", "22.8%", "4.7%", "33.3%", "20.2%"],
       ["5–9", "41.0%", "18.8%", "9.4%", "17.8%", "26.1%"],
       ["10+", "13.1%", "37.2%", "84.3%", "11.3%", "45.3%"]])
P("By utterance, failure is concentrated in the short ones: utterances of four words or fewer "
  "are 44% of all utterances and 71% of the misattributed ones. By word, the long ones carry "
  "most of the damage, since each holds many words. The two views are both correct and answer "
  "different questions, and the general point that duration weighting hides short segments is "
  "made in [4]. What is specific here is that these are two distinct problems. Splitting the "
  "confusion cost of Section 6.2 by length, 62% of what a point of clip-level confusion costs "
  "is paid through utterances of ten or more words and 0.6% through one-word utterances. "
  "Within length bins, the misattribution rate of utterances of five words or more rises by "
  "about 1.1 points per point of confusion, while that of one-word utterances does not rise "
  "with confusion at all: they are misattributed at a high rate whatever the diarizer does "
  "elsewhere in the clip (56% even with no overlapping speech). Speaker confusion, as DER "
  "measures it, is a problem of long turns given to the wrong person; the loss of short "
  "interjections is a separate failure that DER barely sees.")
P("The diarizer's uncertainty locates misattributed utterances about as well as the reference "
  "would allow. Ranking utterances by segmentation posterior entropy and reviewing the top 10% "
  "of words finds 37% of misattributed words (60% at a 20% budget). Uncertainty signals "
  "together reach an AUROC of 0.84 on held-out recordings, against 0.87 for utterance length "
  "and overlap fraction, which require the reference; combined they reach 0.87, a gain of "
  "0.010 [0.004, 0.016]. This extends the finding of [7, 8] from diarization error to the "
  "attribution of recognised words, and bounds it: most of what uncertainty knows is that an "
  "utterance is short or overlapped. On one-word utterances it is uninformative.")
NOTE("A third system is being run on Hindi: DiCoW, a diarization-conditioned Whisper that "
     "transcribes each speaker through overlap. It tests whether a target-speaker recognizer "
     "recovers the short and overlapped speech this cascade loses. Results to be added here "
     "as Section 6.9; nothing above depends on them.")

# --------------------------------------------------------------------------- #
H("7. Discussion", 1)
H("7.1 Key Findings", 2)
P("The cost of diarization failure in a cascade is a cost of attribution, it is paid almost "
  "entirely by one error type, and it is nearly linear in that type. That is a simpler picture "
  "than a single DER suggests and a more useful one: a system with high DER from missed "
  "overlap and a system with the same DER from confusion will deliver very different "
  "transcripts, and the three components distinguish them where DER cannot. The picture held "
  "under a change of diarizer in the one language tested, under a second definition of the "
  "reference, and in a within-clip comparison that removes the conversation as a confounder.")
P("Two findings are negative and we consider them as informative as the positive ones. "
  "Failures do not fall into types: the regimes a clustering produces are a product of the "
  "clustering. And the reference is hard to replace: a diarizer's own output and uncertainty "
  "say something real about the damage it has done, but much less than its errors do.")

H("7.2 Practical Implications", 2)
BULLET("For system builders: optimise speaker confusion, not DER. In this cascade a point of "
       "confusion removed is worth more than a point of cpWER; a point of missed speech "
       "recovered is worth nothing until the recognizer can transcribe overlapped speech.")
BULLET("For evaluation: report the three components and a speaker-aware transcription metric. "
       "WER is blind to diarization. Report attribution per utterance as well as per word if "
       "turn-taking, agreement or interruption matter to the application.")
BULLET("For deployment: where a reference exists for a sample of traffic, the components "
       "identify the recordings to review nearly as well as knowing the answer. Without one, "
       "a system can flag some of its own risky output, but the signal is modest and does not "
       "carry from one diarizer to another.")

H("7.3 Limitations", 2)
BULLET("One recognizer architecture underlies the main results, and the range of recognition "
       "quality tested is narrow and poor (WER 32 to 66 across the systems tried). Whether a "
       "point of confusion costs the same when recognition is strong is untested.")
BULLET("The recognizer transcribes one speaker at a time. The finding that missed speech "
       "costs nothing recoverable is a property of that design and should not be read as a "
       "statement about missed speech in general.")
BULLET("The second diarizer was run on one language and 64 recordings. Its agreement on the "
       "confusion cost is strong evidence within that scope and none outside it.")
BULLET("The oracle is a perfect diarization, not a ceiling on the cascade; degradation can be "
       "negative, and for a good diarizer it is centred near zero.")
BULLET("The recognizer is told the language of each clip.")
BULLET("Uncertainty features are specific to one diarizer's internals, and utterance-level "
       "assignment margins were not recorded with their time positions.")
BULLET("Two of the four language families are represented by a handful of recordings.")

H("8. Conclusion and Future Work", 1)
P("On 108 hours of multi-party conversation in 22 Indian languages, diarization errors barely "
  "change which words a cascade recognises and substantially change who they are credited to. "
  "The cost is carried by speaker confusion at a little over one point of cpWER per point, a "
  "figure reproduced by a second diarizer; it is predictable to within three-quarters of its "
  "variation when a reference is available, by a linear model that transfers across languages "
  "and conditions; and it is only partly visible to the system itself. Failures form a "
  "continuum rather than regimes, and the loss of short utterances is a separate problem from "
  "confusion that standard weighting conceals.")
P("Three extensions follow directly. Running the second diarizer on all 22 languages would "
  "turn the within-clip estimate into a corpus-level one. A recognizer conditioned on the "
  "target speaker would test whether missed overlap acquires a cost once the speech it hides "
  "becomes recoverable. And recording assignment margins per utterance would test whether the "
  "strongest published confidence measure helps where posterior entropy does not, on the "
  "shortest utterances.")

# --------------------------------------------------------------------------- #
H("References", 1)
NOTE("Entries [1], [4], [5], [7] to [12], [20] and [21] were checked against the papers' own "
     "text or metadata during this study. The remaining entries are standard references "
     "written from memory and must be verified, with venue and pages added, before submission.")
for ref in [
    "[1] Indic DiarBench: A Multilingual Joint Diarization and ASR Benchmark for Indian "
    "Languages. arXiv:2607.23808, 2026.",
    "[2] H. Bredin. pyannote.metrics: a toolkit for reproducible evaluation, diagnostic, and "
    "error analysis of speaker diarization systems. Interspeech, 2017.",
    "[3] L. El Shafey, H. Soltau, I. Shafran. Joint speech recognition and speaker diarization "
    "via sequence transduction. Interspeech, 2019.",
    "[4] T. Liu, K. Yu. BER: Balanced Error Rate for Speaker Diarization. arXiv:2211.04304, 2022.",
    "[5] T. von Neumann et al. Word Error Rate Definitions and Algorithms for Long-Form "
    "Multi-talker Speech Recognition. arXiv:2508.02112, 2025.",
    "[6] T. von Neumann, C. Boeddeker, M. Delcroix, R. Haeb-Umbach. MeetEval: A toolkit for "
    "computation of word error rates for meeting transcription systems. CHiME Workshop, 2023.",
    "[7] A. Chowdhury, A. Misra, M. C. Fuhs, M. Woszczyna. Investigating Confidence Estimation "
    "Measures for Speaker Diarization. Interspeech, 2024. arXiv:2406.17124.",
    "[8] A. Plaquet, H. Bredin. On the calibration of powerset speaker diarization models. "
    "Interspeech, 2024. arXiv:2409.15885.",
    "[9] H. Taherian, D. Wang. Multi-channel Conversational Speaker Separation via Neural "
    "Diarization. arXiv:2311.08630, 2023.",
    "[10] C. Boeddeker, T. Cord-Landwehr, R. Haeb-Umbach. Once more Diarization: Improving "
    "meeting transcription systems through segment-level speaker reassignment. Interspeech, "
    "2024. arXiv:2406.03155.",
    "[11] L. A. Lanzendörfer, F. Grötschla, C. Blaser, R. Wattenhofer. Benchmarking "
    "Diarization Models. arXiv:2509.26177, 2025.",
    "[12] S. Baghel, S. Ramoji, S. Jain, P. R. Chowdhuri, P. Singh, et al. Summary of the "
    "DISPLACE Challenge 2023. arXiv:2311.12564, 2023.",
    "[13] S. Watanabe et al. CHiME-6 Challenge: Tackling multispeaker speech recognition for "
    "unsegmented recordings. CHiME Workshop, 2020.",
    "[14] M. Huijbregts, D. van Leeuwen, C. Wooters. Speaker diarization error analysis using "
    "oracle components. IEEE Transactions on Audio, Speech, and Language Processing, 2012.",
    "[15] A. Ali, S. Renals. Word error rate estimation without ASR output: e-WER2. "
    "Interspeech, 2020. arXiv:2008.03403.",
    "[16] T. Chen, C. Guestrin. XGBoost: A scalable tree boosting system. KDD, 2016.",
    "[17] S. M. Lundberg, S.-I. Lee. A unified approach to interpreting model predictions. "
    "NeurIPS, 2017.",
    "[18] H. Bredin. pyannote.audio 2.1 speaker diarization pipeline: principle, benchmark, "
    "and recipe. Interspeech, 2023.",
    "[19] AI4Bharat. IndicConformer-600M multilingual. Model release, 2024.",
    "[20] Voice of India: A Large-Scale Benchmark for Real-World Speech Recognition in India. "
    "arXiv:2604.19151, 2026.",
    "[21] J. Han, F. Landini, J. Rohdin, A. Silnova, M. Diez, L. Burget. Leveraging "
    "self-supervised learning for speaker diarization. ICASSP, 2025.",
]:
    p = doc.add_paragraph(ref)
    p.runs[0].font.size = Pt(9.5)
