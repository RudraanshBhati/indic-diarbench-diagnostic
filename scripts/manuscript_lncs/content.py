# Text of the MIKE 2026 submission. Executed by build.py in its namespace.
# Markup: **bold**, *italic*. Double-blind: nothing here may identify the authors.

TITLE("When Speaker Errors Become Attribution Errors: Measuring and Predicting the "
      "Downstream Cost of Diarization Failures in Multilingual Indian Speech")
AUTHORS("Anonymous Author(s)", "Affiliation withheld for double-blind review")

ABSTRACT(
    "Speaker diarization is evaluated by diarization error rate (DER), yet its purpose in a "
    "transcription system is downstream: to say who spoke each recognised word. We measure "
    "what diarization failures cost downstream, which failures are responsible, and whether "
    "the cost can be predicted. On Indic DiarBench (1,164 clips, 107.7 hours, 22 Indian "
    "languages) we run one frozen cascade twice per clip, with its own diarization and with "
    "the reference timeline, so that the difference is the effect of diarization alone. "
    "Imperfect diarization leaves word error rate almost unchanged (+0.6 points per clip, "
    "interval includes zero) but raises speaker-attributed error (cpWER) by 6.9 points. DER "
    "predicts that cost poorly (R² 0.36 on held-out recordings); its three components "
    "predict it well (0.63), and one carries the effect: each point of speaker confusion "
    "costs 1.19 points of cpWER, while missed speech and false alarm cost nothing once overlap "
    "and confusion are controlled. A second diarizer, compared within each clip on all 22 languages, gives the same price (1.20). With a reference, a linear model explains 74% "
    "of clip-level damage and transfers to unseen languages and recording conditions; without "
    "one, the system's own output and the diarizer's uncertainty explain 47%. Clustering failures into regimes does not survive a change of algorithm or sample; regimes defined from the components do: a quarter of clips hold 83% of the damage, and the system can recognise them without a reference (AUROC 0.89).",
    ["Speaker diarization", "Speaker-attributed ASR", "Error propagation",
     "Indian languages", "Explainable failure analysis"])

# --------------------------------------------------------------------------- #
H("Introduction")
P("A system that transcribes a conversation has to answer two questions: what was said, and "
  "who said it. In a cascade the second is the job of speaker diarization, and the standard "
  "measure of how well it was done is DER, the share of speech time that is missed, falsely "
  "detected, or credited to the wrong speaker. DER is a property of a timeline. What a user "
  "receives is a transcript, and the link between an error on the timeline and an error in "
  "the transcript is usually asserted rather than measured.")
P("That link matters most where conversations are hardest. Indian-language speech in the wild "
  "is multi-party, heavily overlapped, code-mixed and dense with one-word backchannels. On "
  "Indic DiarBench [1] the best of eight commercial and multimodal systems reaches 16.0% "
  "DER, and one system has the worst DER of the eight and the joint-best word-level "
  "attribution.")
P("Three things are missing from the literature we could find. The cost of each kind of "
  "diarization error is reasoned about but not measured: missed speech and confusion are "
  "said to be “particularly detrimental for ASR” while false alarms “do not "
  "contribute to cpWER” [9], or confusion is said to be worst because it produces errors "
  "for two speakers [10]. Work on diarizer "
  "confidence shows that low-confidence regions contain more diarization errors [7, 8] but "
  "measures no transcription outcome. And benchmark analyses of diarization failure are made "
  "for whole systems and whole languages [1, 11], which cannot separate an error type from "
  "the conversations it occurs in. We therefore ask how much diarization errors damage the "
  "transcript and whether the damage is to the words or to their attribution (RQ1); which "
  "error component is responsible and what a point of it costs (RQ2); whether the damage to "
  "a recording can be predicted, with and without a reference, and whether the prediction "
  "transfers (RQ3); and whether recordings fail in a small number of distinct ways (RQ4). "
  "Our contributions are:")
BULLET("A controlled decomposition of downstream cost: replacing the diarization of a frozen "
       "cascade with the reference timeline isolates the effect of diarization on each clip.")
BULLET("The first component-level price we know of: one point of speaker confusion costs 1.19 "
       "points of cpWER, and a second diarizer reproduces it within clips across all 22 languages.")
BULLET("A predictor of clip-level damage with an account of what it needs: a reference, the "
       "system's own output, or the diarizer's uncertainty.")
BULLET("Failure regimes that are defined rather than discovered: clusters do not survive a change of algorithm or sample, while rule-defined regimes put 83% of the damage in a quarter of the clips and can be recognised without a reference.")

# --------------------------------------------------------------------------- #
H("Related Work")
P("**Diarization of multilingual Indian speech.** Indic DiarBench [1] provides the corpus "
  "used here and benchmarks eight joint diarization and recognition systems on it. Its "
  "analysis is duration-weighted, never goes below the level of a language, and excludes "
  "cascaded systems. The DISPLACE challenge [12] finds, as we do, that missed speech is the "
  "largest component of speaker DER on Indian code-mixed conversation. A five-system "
  "benchmark [11] analyses failure modes by component and reports no transcription metric.")
P("**Diarization and recognition.** The interaction is usually summarised by cpWER [13], "
  "which charges a word as wrong if it is attributed to the wrong speaker, and by word-level "
  "diarization error (WDER) [3]. Von Neumann et al. [5] define a diarization-invariant cpWER "
  "whose gap to cpWER estimates the cost of attribution. Oracle components have long been "
  "used to locate error in diarization pipelines [14], and Boeddeker et al. [10] use an "
  "oracle reassignment of speaker labels to fixed segments as a lower bound on cpWER. Our "
  "oracle replaces boundaries as well as labels and defines a per-clip target rather than a "
  "bound.")
P("**Confidence and quality estimation.** Chowdhury et al. [7] find that the least confident "
  "10% of segments contain about 30% of diarization errors, and Plaquet and Bredin [8] that "
  "the top-label confidence of a powerset segmentation model identifies high-error regions. "
  "Neither relates confidence to a transcription outcome. Reference-free quality estimation is established for recognition [15]; we "
  "found no counterpart for the downstream cost of diarization.")

# --------------------------------------------------------------------------- #
H("Dataset and Problem Formulation")
H("Corpus and Metrics", 2)
P("Indic DiarBench [1] contains 1,164 clips cut from 590 source recordings, 107.7 hours in "
  "all, across the 22 scheduled languages of India. Clips are single-channel and come from "
  "three recording conditions: near-field (781 clips), far-field (173) and in-the-wild "
  "(210). A clip has 3.97 speakers on average. The "
  "reference is a list of 98,537 time-stamped, speaker-labelled utterances, 35.0% of them "
  "shorter than one second. Three single-speaker clips cannot be misattributed and are "
  "excluded from the modelling, leaving 1,161.")
P("Two properties of the corpus constrain every analysis. Clips are not independent: 47 "
  "recordings contribute more than one clip and one contributes 21, so all intervals resample "
  "recordings and all cross-validation keeps a recording on one side of the split. And the "
  "released transcript carries English words twice, in native script and as a parenthetical "
  "gloss; glosses are 12.3% of reference tokens and no recognizer emits them. We score "
  "against the raw reference, as the benchmark does, and repeat the main analyses against a "
  "gloss-stripped one.")
P("DER is computed with no collar and with overlapped speech scored, as in [1], and is the "
  "sum of missed speech, false alarm and speaker confusion. WER ignores speakers; cpWER [13] "
  "concatenates each speaker's words under the best speaker permutation; WDER [3] is the "
  "share of aligned words assigned to the wrong speaker. All use reference implementations "
  "[2, 6].")

H("Degradation Caused by Diarization", 2)
P("Let *S* be a cascade with a fixed recognizer and *O* the same cascade given the reference "
  "timeline in place of its own diarization. For a clip *c* and a metric *m* we define the "
  "degradation")
EQUATION("Δ*m*(*c*) = *m*(*S*, *c*) − *m*(*O*, *c*).")
P("Audio, recognizer and reference are identical in the two runs, so Δ*m* is the effect "
  "of diarization on that clip and not an association with it. ΔcpWER is the primary "
  "target and ΔWDER a second; ΔWER is carried as a control. Two properties of *O* "
  "must be stated. It is a perfect diarization, not an upper bound on the cascade: its "
  "utterances have a median length of 1.8 s and give the recognizer less context than a "
  "merged diarizer turn, so Δ*m* can be negative. And WDER under *O* is 5.4% rather "
  "than zero, because WDER aligns concatenated word sequences and the alignment slips across "
  "speaker boundaries when word counts differ; ΔWDER removes this floor clip by clip.")

# --------------------------------------------------------------------------- #
H("Methodology")
P("**Features.** No component of the cascade is tuned on the corpus. Two feature tiers need the reference: *diarization error* (miss, false alarm, confusion, speaker-count error) and *conversation shape* (speakers, overlap ratio, utterance rate and length, speaker-switch rate, speaker balance, speech fraction, code-mixing index, duration). Three do not: *system output* (the same turn statistics on the diarizer's own timeline, empty turns, recognised words per second), *uncertainty* (segmentation posterior entropy, window disagreement on speaker count, margins between speaker centroids) and *context* (recording condition, language family). Uncertainty features come from a second run of the "
  "diarizer that records what it normally discards; its turns are identical to the stored "
  "ones for all 1,164 clips, so the uncertainty describes the diarization that was scored. "
  "The three error rates sum to DER, so no model includes DER together with its components.")
P("**Error-profile analysis.** We estimate the marginal cost of each component by least "
  "squares on the three components jointly, in points of degradation per point of error, "
  "examine its shape with binned dose-response curves, and re-estimate the confusion cost "
  "inside overlap and speaker-count bins defined before the study. Failure regimes are first sought by k-means on the error profile, with *k* chosen by a rule fixed in advance (the largest *k* stable under bootstrap resampling of recordings) and tested against another algorithm and another sample; they are then defined by rule from the component analysis and predicted from the reference-free tiers.")
P("**Prediction and explanation.** We compare feature sets rather than models. Each set is "
  "fitted with ridge regression and with gradient-boosted trees [16] (300 trees of depth 3, "
  "learning rate 0.05, fixed before the first fit). Evaluation is five-fold cross-validation "
  "grouped by recording and repeated five times; differences between sets are paired "
  "differences in R² on the same clips. Stricter tests hold out an entire language, an "
  "entire recording condition, or a different diarizer. A clip is severely degraded if "
  "ΔcpWER is at least 10 points, a threshold fixed in advance. Predictions are "
  "attributed with SHAP [17], computed out of fold.")

# --------------------------------------------------------------------------- #
H("Experimental Setup")
P("The primary cascade is pyannote speaker-diarization-3.1 [18], run without a speaker-count "
  "hint, followed by IndicConformer-600M [19] with CTC decoding, given the language of the "
  "clip. IndicConformer is the only open recognizer covering all 22 languages and the "
  "strongest open model in almost every language of a recent independent benchmark (8.2% WER "
  "on Hindi against 13.7% for the next open system) [20]; the high error rates below "
  "reflect multi-party conversation rather than the choice of recognizer. The oracle system "
  "replaces the diarizer's turns with the reference utterances and changes nothing else. The "
  "second diarizer is DiariZen [21] (WavLM segmentation with VBx clustering, a "
  "non-commercial checkpoint, hyperparameters as shipped). Its turns are transcribed by the "
  "same recognizer through the same code path, on every clip.")
P("Corpus aggregates are pooled over reference units. Every interval is a 95% percentile "
  "bootstrap that resamples recordings with all their clips (2,000 draws). Thresholds, bins, "
  "hyperparameters and the list of feature-set comparisons were fixed in code before the "
  "corresponding result was computed.")

# --------------------------------------------------------------------------- #
H("Results and Analysis")
H("What Diarization Costs Downstream", 2)
TABLE("The primary cascade and the same cascade with reference diarization (pooled, %), and "
      "the mean per-clip difference.",
      ["System", "DER", "Miss", "FA", "Conf.", "WER", "cpWER", "WDER"],
      [["pyannote 3.1 (primary)", "23.74", "11.39", "2.90", "9.46", "51.85", "57.64", "13.45"],
       ["Reference timeline (oracle)", "0", "0", "0", "0", "51.51", "51.70", "5.44"],
       ["Mean per-clip cost (points)", "", "", "", "", "+0.64", "+6.90", "+8.73"]],
      widths=[44, 11, 11, 9, 10, 11, 13, 12])
P("Diarization errors do not make the recognizer hear different words: the effect on WER is "
  "indistinguishable from zero (Table 1; 95% interval [−0.01, 1.29], against [5.74, 8.10] "
  "for cpWER and [7.84, 9.67] for WDER). They change who the words are credited to. This answers RQ1 and fixes the target of "
  "what follows. At clip level ΔWER has a standard deviation of 5.7 points around a "
  "mean near zero, and no feature set explains more than 17% of it.")

H("Which Error Component Is Responsible", 2)
P("A point of speaker confusion costs slightly more than a point of cpWER (Table 2), the "
  "magnitude the two-speaker argument of [10] predicts. The relationship is flat below about "
  "4% confusion and close to linear above it, with no saturation in the observed range "
  "(Fig. 1). The cost falls as the conversation becomes harder: 1.49 at under 5% overlap "
  "against 1.01 above 20%, and 1.35 with two speakers against 0.99 with five or more.")
P("The negative coefficient of missed speech does not mean that missing speech helps. Missed "
  "speech correlates +0.68 with overlap, because most of what the diarizer misses is the "
  "second voice in overlapped speech, which the single-speaker recognizer cannot transcribe "
  "even when the oracle hands it the boundaries. The oracle loses those words too. Adding "
  "overlap ratio to the fit moves the coefficient from −0.39 to −0.03 and leaves "
  "confusion at 1.23: missed speech has no cost that better diarization alone would recover "
  "in this cascade. This partly disagrees with [9], whose setting (separated multi-channel "
  "English) differs from ours. False alarm is the cautionary case. Uncontrolled, degradation "
  "rises from 2.7 to 15.7 points across its range (Fig. 1); with confusion held fixed its "
  "cost is zero. It travels with confusion in far-field recordings.")
TABLE("Marginal cost of each DER component: points of degradation per point of error, the "
      "three components fitted jointly, with 95% intervals.",
      ["Component", "ΔcpWER", "ΔWDER", "ΔWER (control)"],
      [["Speaker confusion", "+1.19 [1.11, 1.28]", "+1.04 [0.99, 1.08]", "+0.14 [0.09, 0.19]"],
       ["Missed speech", "−0.39 [−0.51, −0.28]", "−0.15 [−0.24, −0.07]",
        "−0.10 [−0.20, −0.02]"],
       ["False alarm", "+0.03 [−0.25, 0.29]", "+0.10 [−0.15, 0.33]", "+0.23 [0.07, 0.39]"]],
      widths=[30, 31, 31, 30])

FIGURE("fig12_dose_response",
       "Mean ΔcpWER across octiles of each DER component, with 95% intervals over "
       "recordings.",
       "Three line charts sharing a vertical axis of delta cpWER in points. Against speaker "
       "confusion the curve is flat near zero up to about 4 percent and then rises almost "
       "linearly to 30 points at 28 percent confusion. Against missed speech it is flat "
       "between 5 and 9 points. Against false alarm it rises from 3 to 16 points.")
H("Failure Regimes: Defined, Not Discovered", 2)
P("K-means with the pre-set stability rule gives four clusters with a bootstrap adjusted "
  "Rand index (ARI) of 0.83, but they do not survive a changed recipe: ARI 0.26 with a "
  "Gaussian mixture in place of k-means and 0.48 with one clip per recording. Nor does the "
  "cluster label carry information: added to the three components it changes R² by 0.000 "
  "[−0.005, 0.005]. The error profile is a continuum that k-means partitions reproducibly "
  "but arbitrarily (RQ4). We therefore define regimes from the component analysis. A clip "
  "with confusion below 4% is *low-confusion*: this is where the cost curve bends (best "
  "hinge fit at 4.5% [3.0, 8.0]). Above it a clip is named after its largest DER component "
  "(Table 3).")
P("A quarter of the clips hold 83% of the damage and a third are on average unharmed. The regimes can "
  "be recognised without a reference. From its own output and uncertainty the system "
  "detects confusion above the threshold with AUROC 0.89 [0.86, 0.92] (0.54 from recording "
  "condition and language family alone), estimates its confusion rate with R² 0.57 [0.52, "
  "0.65] and its missed speech with 0.64, and assigns the three larger regimes with balanced "
  "accuracy 0.69 [0.66, 0.72] against 0.33 for the prior. Uncertainty is what carries the "
  "confusion estimate to an unseen recording condition (R² 0.24 without it, 0.51 with it). "
  "The regime label is a thresholded summary of these estimates and adds nothing to them.")
TABLE("Rule-defined failure regimes. *Severe*: clips with ΔcpWER of at least 10 points. "
      "*Damage*: share of all diarization-induced word errors.",
      ["Regime", "Clips", "Confusion", "ΔcpWER", "Severe", "Damage"],
      [["Low-confusion", "390", "1.6%", "−0.3", "1.5%", "−1%"],
       ["Confusion-led", "290", "20.2%", "+20.9", "76%", "83%"],
       ["Miss-led", "462", "8.9%", "+4.0", "15%", "17%"],
       ["False-alarm-led", "19", "7.9%", "+10.7", "47%", "2%"]],
      widths=[30, 14, 20, 18, 16, 18])

H("Predicting the Damage", 2)
TABLE("Predicting clip-level ΔcpWER on held-out recordings (boosted trees unless "
      "marked). *Lang.* and *Cond.* are R² on a language or recording condition absent "
      "from training.",
      ["Feature set", "Ref.", "R² [95% interval]", "AUROC", "Ridge R²", "Lang.", "Cond."],
      [["DER only", "yes", "0.36 [0.25, 0.48]", "0.83", "0.37", "–", "–"],
       ["Components", "yes", "0.63 [0.58, 0.69]", "0.93", "0.66", "–", "–"],
       ["Conversation shape", "yes", "0.28 [0.21, 0.37]", "0.77", "0.29", "–", "–"],
       ["All reference-based", "yes", "0.75 [0.71, 0.80]", "0.95", "0.74", "0.74", "0.73"],
       ["System output", "no", "0.40 [0.32, 0.50]", "0.76", "0.38", "0.38", "0.04"],
       ["Uncertainty only", "no", "0.35 [0.28, 0.46]", "0.75", "0.20", "–", "–"],
       ["System output + uncertainty", "no", "0.47 [0.41, 0.56]", "0.80", "0.42", "0.45", "0.36"]],
      widths=[40, 8, 27, 13, 14, 10, 10])
P("Decomposing DER nearly doubles what it explains (Table 4; paired gain +0.26 [0.18, "
  "0.37]), and the shape of the conversation adds a further 0.12 [0.08, 0.16]. With the "
  "reference a linear model does as well as boosted trees (0.74 against 0.75): the "
  "relationship is close to additive and should not be credited to the learning algorithm. "
  "The predictor loses almost nothing on a language or condition it has never seen. The same "
  "pattern holds for ΔWDER and against the gloss-stripped reference.")
P("Without the reference the picture differs. Features of the system's own output explain "
  "0.40, and adding the diarizer's uncertainty raises this to 0.47 (+0.08 [0.04, 0.12]; "
  "absent for the ΔWER control). Its clearest contribution is transfer across recording "
  "conditions, which collapses without it (0.04) and is largely restored with it (0.36): "
  "statistics of a diarizer's output mean different things in different rooms. The reference "
  "remains worth 0.27 [0.21, 0.34], and the reference-free model is not significantly better "
  "than DER alone (+0.11 [−0.00, 0.24]).")
P("In the reference-based model speaker confusion accounts for 44% of mean absolute SHAP and "
  "no other feature exceeds 9%. The code-mixing index ranks third (7%) but falls to "
  "eighth (3%) against the gloss-stripped target: gloss tokens are always wrong and dilute "
  "every rate in proportion to code-mixing, so the effect is largely an artifact of the "
  "reference.")

H("A Second Diarizer", 2)
TABLE("Two diarizers on the same 1,161 clips, same recognizer and audio (pooled, %).",
      ["Diarizer", "DER", "Miss", "FA", "Conf.", "WER", "cpWER", "WDER"],
      [["pyannote 3.1", "23.74", "11.39", "2.90", "9.46", "51.86", "57.64", "13.45"],
       ["DiariZen", "18.42", "11.16", "2.89", "4.37", "50.46", "51.58", "9.33"],
       ["Reference timeline", "0", "0", "0", "0", "51.51", "51.70", "5.44"]],
      widths=[32, 11, 11, 9, 10, 11, 13, 12])
P("DiariZen halves confusion and leaves missed speech and false alarm almost exactly where "
  "they were (Table 5), so the corpus offers a near-natural experiment: cpWER falls by six "
  "points and WER by 1.4. Its cpWER is even slightly below the oracle's, which Section 3.2 "
  "anticipates. Differencing the two diarizers within each clip removes every property of the conversation; regressing the change in degradation on the change in each component over all 1,161 clips gives 1.20 points of ΔcpWER per point "
  "of confusion [1.12, 1.28] and 1.10 of ΔWDER [1.07, 1.14], against 1.19 and 1.04 from "
  "the primary diarizer across clips. Missed speech (0.16 [−0.01, 0.30]) and false alarm "
  "(0.25 [−0.11, 0.58]) have no detectable cost. A predictor fitted on pyannote clips of other recordings transfers only partly (R² 0.32 against 0.75, at a lower absolute error), and the reference-free one not at all (R² −0.86): features read from a diarizer's output are specific to that diarizer.")

H("Where Attribution Fails: Utterance Length", 2)
TABLE("Speaker attribution by reference utterance length (primary cascade, 90,935 "
      "utterances).",
      ["Words", "Speaker wrong", "Share of utterances", "Share of words", "Share of wrong words"],
      [["1", "76.6%", "21.2%", "1.6%", "8.4%"],
       ["2–4", "63.3%", "22.8%", "4.7%", "20.2%"],
       ["5–9", "41.0%", "18.8%", "9.4%", "26.1%"],
       ["10+", "13.1%", "37.2%", "84.3%", "45.3%"]],
      widths=[13, 23, 30, 24, 30])
P("By utterance, failure is concentrated in the short ones; by word, the long ones carry "
  "most of the damage (Table 6). The general point that duration weighting hides short "
  "segments is made in [4]. What is specific here is that these are two distinct problems. "
  "Of what a point of clip-level confusion costs, 62% is paid through utterances of ten or "
  "more words and 0.6% through one-word utterances. The misattribution rate of utterances of "
  "five words or more rises by about 1.1 points per point of confusion; that of one-word "
  "utterances does not rise at all, and is 56% even with no overlapping speech. Confusion, "
  "as DER measures it, is long turns given to the wrong person; the loss of short "
  "interjections is a separate failure that DER barely sees.")

# --------------------------------------------------------------------------- #
H("Discussion")
P("The cost of diarization failure in a cascade is a cost of attribution, it is paid almost "
  "entirely by one error type, and it is nearly linear in that type. A system with high DER "
  "from missed overlap and one with the same DER from confusion deliver very different "
  "transcripts, and the three components distinguish them where DER cannot. System builders "
  "should optimise confusion rather than DER: a point of missed speech recovered is worth "
  "nothing until the recognizer can transcribe overlapped speech. Evaluations should report "
  "the components with a speaker-aware transcription metric, per utterance as well as per "
  "word where turn-taking matters. In deployment, a system without a reference can tell whether it is in the costly regime, but its estimate of the damage itself is modest and does not carry from one diarizer to another.")
P("**Limitations.** One recognizer underlies the main results, and it transcribes one "
  "speaker at a time: that missed speech costs nothing recoverable is a property of that "
  "design, not of missed speech in general, and whether a point of confusion costs the same "
  "when recognition is strong is untested. The "
  "recognizer is told the language of each clip. Two of the four language families rest on "
  "a handful of recordings.")

H("Conclusion and Future Work")
P("On 108 hours of multi-party conversation in 22 Indian languages, diarization errors "
  "barely change which words a cascade recognises and substantially change who they are "
  "credited to. The cost is carried by speaker confusion at a little over one point of cpWER "
  "per point, a figure reproduced by a second diarizer; it is predictable to three-quarters "
  "of its variation when a reference is available, and only partly visible to the system "
  "itself. Failures form a continuum; regimes defined on it put most of the damage in a quarter of the clips, which the system can flag without a reference. Future work will test, with a recognizer conditioned on the target speaker, whether missed overlap acquires a cost once that speech becomes recoverable.")

CREDIT("Disclosure of Interests.", "The authors have no competing interests to declare that "
       "are relevant to the content of this article.")

REFERENCES([
    "Mehendale, D., Mehndiratta, A., Rathi, D., Bhogale, K., Khapra, M.M.: Indic DiarBench: A "
    "multilingual joint diarization and ASR benchmark for Indian languages. arXiv preprint "
    "arXiv:2607.23808 (2026)",
    "Bredin, H.: pyannote.metrics: A toolkit for reproducible evaluation, diagnostic, and "
    "error analysis of speaker diarization systems. In: Proc. Interspeech 2017 (2017)",
    "El Shafey, L., Soltau, H., Shafran, I.: Joint speech recognition and speaker diarization "
    "via sequence transduction. In: Proc. Interspeech 2019 (2019)",
    "Liu, T., Yu, K.: BER: Balanced error rate for speaker diarization. arXiv preprint "
    "arXiv:2211.04304 (2022)",
    "von Neumann, T., Boeddeker, C., Delcroix, M., Haeb-Umbach, R.: Word error rate "
    "definitions and algorithms for long-form multi-talker speech recognition. IEEE Trans. "
    "Audio Speech Lang. Process. **33**, 3174–3188 (2025)",
    "von Neumann, T., Boeddeker, C., Delcroix, M., Haeb-Umbach, R.: MeetEval: A toolkit for "
    "computation of word error rates for meeting transcription systems. In: Proc. CHiME "
    "Workshop (2023)",
    "Chowdhury, A., Misra, A., Fuhs, M.C., Woszczyna, M.: Investigating confidence estimation "
    "measures for speaker diarization. In: Proc. Interspeech 2024 (2024)",
    "Plaquet, A., Bredin, H.: On the calibration of powerset speaker diarization models. In: "
    "Proc. Interspeech 2024, pp. 3764–3768 (2024)",
    "Taherian, H., Wang, D.: Multi-channel conversational speaker separation via neural "
    "diarization. arXiv preprint arXiv:2311.08630 (2023)",
    "Boeddeker, C., Cord-Landwehr, T., Haeb-Umbach, R.: Once more diarization: Improving "
    "meeting transcription systems through segment-level speaker reassignment. In: Proc. "
    "Interspeech 2024 (2024)",
    "Lanzendörfer, L.A., Grötschla, F., Blaser, C., Wattenhofer, R.: Benchmarking "
    "diarization models. arXiv preprint arXiv:2509.26177 (2025)",
    "Baghel, S., Ramoji, S., Jain, S., Chowdhuri, P.R., Singh, P., Vijayasenan, D., "
    "Ganapathy, S.: Summary of the DISPLACE challenge 2023 – DIarization of SPeaker and "
    "LAnguage in Conversational Environments. arXiv preprint arXiv:2311.12564 (2023)",
    "Watanabe, S., et al.: CHiME-6 challenge: Tackling multispeaker speech recognition for "
    "unsegmented recordings. In: Proc. CHiME Workshop (2020)",
    "Huijbregts, M., van Leeuwen, D.A., Wooters, C.: Speaker diarization error analysis using "
    "oracle components. IEEE Trans. Audio Speech Lang. Process. **20**(2), 393–403 (2012)",
    "Ali, A., Renals, S.: Word error rate estimation without ASR output: e-WER2. In: Proc. "
    "Interspeech 2020 (2020)",
    "Chen, T., Guestrin, C.: XGBoost: A scalable tree boosting system. In: Proc. 22nd ACM "
    "SIGKDD International Conference on Knowledge Discovery and Data Mining, pp. 785–794 "
    "(2016)",
    "Lundberg, S.M., Lee, S.-I.: A unified approach to interpreting model predictions. In: "
    "Advances in Neural Information Processing Systems, vol. 30 (2017)",
    "Bredin, H.: pyannote.audio 2.1 speaker diarization pipeline: principle, benchmark, and "
    "recipe. In: Proc. Interspeech 2023 (2023)",
    "AI4Bharat: IndicConformer-600M multilingual. "
    "https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual, last accessed "
    "2026/10/08",
    "Bhogale, K., Dhir, M., Walecha, A., Kaur, M., Chhabra, V., Pareek, A., et al.: Voice of "
    "India: A large-scale benchmark for real-world speech recognition in India. arXiv "
    "preprint arXiv:2604.19151 (2026)",
    "Han, J., Landini, F., Rohdin, J., Silnova, A., Diez, M., Burget, L.: Leveraging "
    "self-supervised learning for speaker diarization. In: Proc. ICASSP 2025 (2025)",
])
