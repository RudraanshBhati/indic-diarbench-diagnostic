# Camera-ready revision (October 2026), answering the reviews. Executed by build.py:
#     .venv-ml/Scripts/python.exe scripts/manuscript_lncs/build.py --content content_camera.py --out Camera_Ready.docx
# Markup: **bold**, *italic*; citations as [@key], numbered in order of first use.
# Numbers come from reports/*.csv; reports/revision_*.csv for everything added in review.

META_AUTHOR = "[Authors]"
META_TITLE = "When Speaker Errors Become Attribution Errors"

TITLE("When Speaker Errors Become Attribution Errors: Measuring and Predicting the "
      "Downstream Cost of Diarization Failures in Multilingual Indian Speech")
AUTHORS("[First Author]^1^ and [Second Author]^2^",
        "^1^ [Institution, City, Country]\n^2^ [Institution, City, Country]\n"
        "[corresponding.author@institution.edu]")

ABSTRACT(
    "Speaker diarization is usually judged by diarization error rate (DER), although its "
    "purpose in a transcription system is to attribute each recognised word to a speaker. "
    "This study measures what diarization failures cost downstream, which failures are "
    "responsible, whether the cost can be predicted, and whether it generalises. On Indic "
    "DiarBench (1,164 clips, 107.7 hours, 22 Indian languages), one frozen cascade is run "
    "twice per clip, once with its own diarization and once with the reference timeline, so "
    "that the difference isolates the effect of diarization. Imperfect diarization leaves "
    "word error rate almost unchanged but raises speaker-attributed error (cpWER) by 6.9 "
    "points per clip. Speaker confusion carries this cost: each point of confusion adds 1.19 "
    "points of cpWER, while missed speech and false alarm have no independent cost. A second "
    "diarizer, compared within every clip, reproduces the price (1.20) and the null results. "
    "The price is not universal: it falls from about 1.6 to 0.9 as recognition error rises "
    "from 30% to 70%, which accounts for the apparent difference between Indo-Aryan and "
    "Dravidian languages, while attribution error per point of confusion is similar for three "
    "recognizers. With a reference transcript, a linear model explains 74% of clip-level "
    "damage and transfers to unseen languages and recording conditions; from the system's "
    "own output and the diarizer's uncertainty, 47% is explained. Clustering does not reveal "
    "stable failure regimes, but rule-defined regimes place 83% of the damage in a quarter of "
    "the clips and can be recognised without a reference.",
    ["Speaker diarization", "Speaker-attributed ASR", "Error propagation",
     "Indian languages", "Explainable failure analysis"])

# =========================================================================== #
H("Introduction")
P("A system that transcribes a conversation answers two questions: what was said, and who "
  "said it. In a cascaded system the second question belongs to speaker diarization, and the "
  "standard measure of how well it is answered is the diarization error rate (DER): the share "
  "of speech time that is missed, falsely detected, or credited to the wrong speaker "
  "[@review]. DER describes a timeline. What a user receives is a transcript, and the link "
  "between an error on the timeline and an error in the transcript is usually assumed rather "
  "than measured.")
P("The link matters most where conversations are hardest. Indian-language speech recorded in "
  "everyday settings is multi-party, heavily overlapped, code-mixed and dense with one-word "
  "backchannels [@indicvoices, @displace]. On Indic DiarBench [@indicdiarbench], the best of "
  "eight commercial and multimodal systems reaches 16.0% DER, and one system combines the "
  "worst DER of the eight with the joint-best word-level attribution. A single timeline score "
  "evidently does not tell practitioners what they need to know.")
P("Three gaps motivate this study. First, the cost of each kind of diarization error is "
  "argued but not measured: missed speech and confusion are described as “particularly "
  "detrimental for ASR” while false alarms “do not contribute to cpWER” "
  "[@taherian], and confusion is expected to be worst because it produces errors for two "
  "speakers [@boeddeker]. Second, work on diarizer confidence shows that low-confidence "
  "regions contain more diarization errors [@chowdhury, @plaquet_calib] but measures no "
  "transcription outcome. Third, benchmark analyses of diarization failure are made for whole "
  "systems and whole languages [@indicdiarbench, @benchmarking], which cannot separate an "
  "error type from the conversations in which it occurs.")
P("The study addresses four research questions, each paired with the hypothesis it tests:")
BULLET("**RQ1** How much do diarization errors damage the transcript, and is the damage to the "
       "words or to their attribution? *H1:* diarization errors raise speaker-attributed "
       "error substantially and plain word error rate little.")
BULLET("**RQ2** Which error component is responsible, what does a point of it cost, and does "
       "that price hold across diarizers, languages and recognizers? *H2:* speaker confusion "
       "carries the cost and missed speech and false alarm have no independent cost; *H2b:* "
       "the price is the same everywhere.")
BULLET("**RQ3** Can the damage to a recording be predicted, with and without a reference "
       "transcript, and does the prediction transfer? *H3:* the three DER components predict "
       "damage better than DER, and reference-free features predict it less well.")
BULLET("**RQ4** Do recordings fail in a small number of distinct ways? *H4:* the error "
       "profile forms stable, discrete failure regimes.")
P("The contributions are a controlled decomposition of downstream cost; a component-level "
  "price of diarization error, reproduced within clips by a second diarizer and explained "
  "across languages by recognition quality; a predictor of clip-level damage with an "
  "explicit account of what it requires; and failure regimes defined from the components "
  "after showing that clustered regimes are not stable.")

# =========================================================================== #
H("Related Work")
P("**Diarization of multilingual Indian speech.** Indic DiarBench [@indicdiarbench] provides "
  "the corpus used here and benchmarks eight joint diarization and recognition systems on it. "
  "Its analysis is aggregate, by language, and excludes cascaded systems. The DISPLACE "
  "challenge [@displace] reports, as this study does, that "
  "missed speech is the largest component of speaker DER on Indian code-mixed conversation, "
  "and IndicVoices [@indicvoices] documents the breadth of spontaneous speech across Indian "
  "languages. A recent benchmark [@benchmarking] analyses diarization failure modes by "
  "component without any transcription metric.")
P("**Diarization and recognition.** Meeting-transcription challenges such as CHiME-7 "
  "[@chime7] and NOTSOFAR-1 [@notsofar] evaluate diarization and recognition jointly, and "
  "recent systems integrate the two, from timestamp-aligned recognizers [@whisperx] to "
  "speaker-supervised models [@sortformer] and diarization-conditioned recognition "
  "[@dicow]. The interaction is usually summarised by cpWER [@chime6], which counts a word "
  "as wrong if it is attributed to the wrong speaker, and by word-level diarization error "
  "(WDER) [@wder]. Von Neumann et al. [@werdefs] define a diarization-invariant cpWER whose "
  "gap to cpWER estimates the cost of attribution, and Boeddeker et al. [@boeddeker] use an "
  "oracle reassignment of speaker labels to fixed segments as a lower bound on cpWER. The "
  "oracle used here replaces boundaries as well as labels and defines a per-clip target "
  "rather than a bound.")
P("**Confidence and quality estimation.** Chowdhury et al. [@chowdhury] find that the least "
  "confident 10% of segments contain about 30% of diarization errors, and Plaquet and Bredin "
  "[@plaquet_calib] show that the top-label confidence of a powerset segmentation model "
  "identifies high-error regions. Neither relates confidence to a transcription outcome. "
  "Reference-free quality estimation is established for recognition [@fewer]; no "
  "counterpart for the downstream cost of diarization was found.")

# =========================================================================== #
H("Dataset and Problem Formulation")
H("Corpus", 2)
P("Indic DiarBench [@indicdiarbench] contains 1,164 clips cut from 590 source recordings, "
  "107.7 hours in all, across the 22 scheduled languages of India. Clips are single-channel "
  "16 kHz audio from three recording conditions: near-field (781 clips, all 22 languages), "
  "far-field (173, eight languages) and in-the-wild (210, ten languages). A clip has 3.97 "
  "speakers on average. The reference is a list of 98,537 time-stamped, speaker-labelled "
  "utterances, 35.0% of them shorter than one second. The corpus is released under CC-BY-4.0 "
  "as a single test split. Three single-speaker clips cannot be misattributed and are "
  "excluded from the modelling, leaving 1,161.")
P("Two properties of the corpus constrain every analysis. Clips are not independent: 47 "
  "recordings contribute more than one clip and one contributes 21, so recordings, not clips, "
  "are the unit of resampling and of data splitting (Section 4.3). The released transcript "
  "also carries English words twice, in native script and as a parenthetical gloss; glosses "
  "are 12.3% of reference tokens and no recognizer emits them. Scores are computed against "
  "the raw reference, as in the benchmark, and the main analyses are repeated against a "
  "gloss-stripped reference.")

H("Metrics and Problem Formulation", 2)
P("DER is computed with no collar and with overlapped speech scored, as in "
  "[@indicdiarbench], and is the sum of missed speech, false alarm and speaker confusion. "
  "WER ignores speakers; cpWER [@chime6] concatenates each speaker's words under the best "
  "speaker permutation; WDER [@wder] is the share of aligned words assigned to the wrong "
  "speaker. All metrics use reference implementations [@pyannote_metrics, @meeteval].")
P("Let *S* be a cascade with a fixed recognizer and *O* the same cascade given the reference "
  "timeline in place of its own diarization. For a clip *c* and a metric *m*, the "
  "degradation caused by diarization is")
EQUATION("Δ*m*(*c*) = *m*(*S*, *c*) − *m*(*O*, *c*).")
P("Audio, recognizer and reference are identical in the two runs, so Δ*m* is the effect of "
  "diarization on that clip rather than an association with it. ΔcpWER is the primary "
  "target and ΔWDER a second; ΔWER is carried as a control. Two properties of *O* matter. "
  "It is a perfect diarization, not an upper bound on the cascade: its utterances have a "
  "median length of 1.8 s and give the recognizer less context than a merged diarizer turn, "
  "so Δ*m* can be negative. And WDER under *O* is 5.4% rather than zero, because WDER aligns "
  "concatenated word sequences and the alignment slips across speaker boundaries when word "
  "counts differ; ΔWDER removes this floor clip by clip.")

# =========================================================================== #
H("Methodology")
P("Figure 1 summarises the design: two arms that differ only in the source of the speaker "
  "turns, and four analyses built on their per-clip difference.")
FIGURE("fig12_framework",
       "Study design. The same audio and the same frozen recognizer are used in both arms; "
       "only the source of the speaker turns differs, so the per-clip difference Δm is "
       "caused by diarization. The four analyses below the line are built on Δm.",
       "Flow diagram. An audio clip passes through a diarizer, pyannote 3.1 or DiariZen, into "
       "a frozen IndicConformer recognizer, producing transcript S. A reference timeline "
       "feeds the same recognizer, producing transcript O. Both transcripts lead to a box "
       "labelled degradation, delta m equals m of S minus m of O, for cpWER, WDER and WER. "
       "Below a dividing line, four dashed boxes list the analyses: cost per point of miss, "
       "false alarm and confusion; rule-defined failure regimes; prediction with grouped "
       "cross-validation and SHAP; and the within-clip second-diarizer comparison.")

H("Diarization Error Decomposition and Features", 2)
P("Each clip is described in five feature tiers. Two need the reference: *diarization "
  "error* (missed speech, false alarm, confusion and speaker-count error) and *conversation "
  "shape* (speakers, overlap ratio, utterance rate and length, speaker-switch rate, speaker "
  "balance, speech fraction, code-mixing index and duration). Three do not: *system output* "
  "(the same turn statistics computed on the diarizer's own timeline, empty turns and "
  "recognised words per second), *uncertainty* (segmentation posterior entropy, window "
  "disagreement on the number of speakers, and margins between speaker centroids) and "
  "*context* (recording condition and language family). Uncertainty features come from a second run of the diarizer that "
  "records what it normally discards; its turns are identical to the stored ones for all "
  "1,164 clips. Because the three error rates sum to DER, no model includes DER together "
  "with its components.")

H("Error-Profile Analysis and Failure Regimes", 2)
P("The marginal cost of each component is estimated by least squares on the three "
  "components jointly, in points of degradation per point of error. Its shape is examined "
  "with binned dose-response curves, and the confusion cost is re-estimated within overlap "
  "and speaker-count bins defined before the study. To test whether the price of confusion "
  "depends on recognition quality, the within-clip regression of Section 6.3 is extended "
  "with an interaction between confusion and the clip's WER under the oracle, which involves "
  "no diarization. Failure regimes are first sought by k-means on the error profile, with "
  "*k* chosen by a rule fixed in advance (the largest *k* whose assignments are stable under "
  "bootstrap resampling of recordings) and then tested against a different algorithm and a "
  "different sample. Regimes are finally defined by rule from the component analysis and "
  "predicted from the reference-free tiers.")

H("Predictive Modelling, Data Partitioning and Explanation", 2)
P("No component of the cascade is trained, adapted or tuned on the corpus: the diarizers "
  "and the recognizer are used as released, so the whole corpus is evaluation data for them. "
  "The only models fitted in this study are the predictors of degradation and the regime "
  "classifiers, and they are evaluated as follows.")
BULLET("**Grouped cross-validation.** Five folds are formed by recording, so that all clips "
       "of a recording fall on the same side of every split; this is repeated five times "
       "with different seeds and every clip receives an out-of-fold prediction in each "
       "repeat. Scores are averaged over repeats.")
BULLET("**Held-out language and condition.** Each of the 22 languages, and each of the three "
       "recording conditions, is predicted by a model trained on all the others.")
BULLET("**Held-out diarizer.** Models fitted on pyannote clips from the training-fold "
       "recordings predict the DiariZen degradation of the held-out recordings.")
BULLET("**No tuning on test data.** Hyperparameters, thresholds, bins and the list of "
       "feature-set comparisons were fixed in code before the corresponding result was "
       "computed; the ridge penalty is chosen by cross-validation inside each training fold "
       "only.")
P("Feature sets, rather than learning algorithms, are compared. Each set is fitted with ridge "
  "regression and with gradient-boosted trees [@xgboost] (300 trees of depth 3, learning "
  "rate 0.05), and differences between sets are paired differences in R² on the same clips. "
  "A clip is severely degraded if ΔcpWER is at least 10 points. Predictions are attributed "
  "with SHAP [@shap], computed out of fold so that each clip is explained by a model that did "
  "not see its recording.")

H("Statistical Testing", 2)
P("Every 95% interval is a percentile bootstrap that resamples recordings together with all "
  "their clips (2,000 draws). Costs per point are additionally tested with least squares "
  "using cluster-robust (CR1) standard errors by recording and *t*-tests on G − 1 degrees of "
  "freedom, where G is the number of recordings. Paired differences in cross-validated R² "
  "are tested with a two-sided bootstrap *p*-value, whose smallest resolvable value is "
  "1/2001. Whether the price of confusion differs between language families is tested with a "
  "cluster-robust Wald *F*-test on the confusion-by-family interactions. The seventeen "
  "headline tests are adjusted together with the Holm–Bonferroni procedure.")

# =========================================================================== #
H("Experimental Setup and Reproducibility")
P("**Systems.** The primary cascade is pyannote speaker-diarization-3.1 [@powerset, "
  "@pyannote], run without a speaker-count hint, followed by IndicConformer-600M "
  "[@indicconformer] with CTC decoding, given the language of each clip; consecutive turns "
  "of the same speaker are merged before recognition. IndicConformer is the only open "
  "recognizer covering all 22 languages and the strongest open model in a recent independent "
  "benchmark (8.2% WER on Hindi against 13.7% for the next open system) [@voi]; the high "
  "error rates below reflect multi-party conversation. The oracle replaces the diarizer's turns with the reference "
  "utterances and changes nothing else. The second diarizer is DiariZen [@diarizen] (WavLM "
  "segmentation with VBx clustering, checkpoint diarizen-wavlm-large-s80-md, released for "
  "non-commercial research), with hyperparameters as shipped; its turns are transcribed "
  "through the same code path. For the recognizer comparison, two further recognizers "
  "transcribe the same pyannote timeline: WhisperX with Whisper large-v3 [@whisperx, "
  "@whisper] on Hindi and Urdu, and Qwen3-ASR-1.7B [@qwen3asr] on a subset of Hindi.")
P("**Reproducibility.** All inference ran on one NVIDIA RTX 4070 (12 GB) with PyTorch 2.8 "
  "(CUDA 12.8), pyannote.audio 3.3.2 and ONNX Runtime 1.29; the primary cascade ran at a "
  "real-time factor of 0.044, and DiariZen diarization at 0.044 with batch size 16. DER uses "
  "pyannote.metrics with collar 0 and overlap scored, cpWER uses MeetEval and WER uses jiwer. "
  "Gradient boosting uses minimum child weight 5, row and column subsampling of 0.8 and four "
  "threads; the cross-validation seed is 20261007 and the bootstrap seed 20260825. Numbers in "
  "the paper are regenerated from stored model outputs by scripts that fix every threshold "
  "and seed. [Code-availability statement: to be completed by the authors.]")

# =========================================================================== #
H("Results and Analysis")
H("What Diarization Costs Downstream (RQ1)", 2)
TABLE("Pooled performance on the same 1,161 clips with the same recognizer and audio (%), "
      "and the mean per-clip cost of the primary diarizer relative to the oracle (points).",
      ["System", "DER", "Miss", "FA", "Conf.", "WER", "cpWER", "WDER"],
      [["pyannote 3.1 (primary)", "23.74", "11.39", "2.90", "9.46", "51.85", "57.64", "13.45"],
       ["DiariZen (second diarizer)", "18.42", "11.16", "2.89", "4.37", "50.46", "51.58", "9.33"],
       ["Reference timeline (oracle)", "0", "0", "0", "0", "51.51", "51.70", "5.44"],
       ["Mean per-clip cost, pyannote", "", "", "", "", "+0.64", "+6.90", "+8.73"]],
      widths=[44, 11, 11, 9, 10, 11, 13, 12])
P("Diarization errors barely change which words are recognised: the effect on WER is "
  "indistinguishable from zero (Table 1; 95% interval [−0.01, 1.29]), against [5.74, 8.10] "
  "for cpWER and [7.84, 9.67] for WDER. They change who the words are credited to, which "
  "supports H1. Pooled over the corpus, which weights clips by their length, the cost is "
  "+0.34 points of WER and +5.94 of cpWER. At clip level ΔWER has a "
  "standard deviation of 5.7 points around a mean near zero and no feature set explains more "
  "than 17% of it, so the analyses below target ΔcpWER and ΔWDER.")

H("Which Error Component Is Responsible (RQ2)", 2)
P("A point of speaker confusion costs slightly more than a point of cpWER (Table 2; "
  "*t* = 27.4, *p* < 0.001), the magnitude that the two-speaker argument of [@boeddeker] "
  "anticipates. The relationship is flat below about 4% confusion and close to linear above "
  "it, with no saturation in the observed range (Fig. 2). The price falls as the "
  "conversation becomes harder: 1.49 below 5% overlap against 1.01 above 20%, and 1.35 with "
  "two speakers against 0.99 with five or more.")
P("The negative coefficient of missed speech does not mean that missing speech helps. Missed "
  "speech correlates +0.68 with overlap, because most of what the diarizer misses is the "
  "second voice in overlapped speech, which a single-speaker recognizer cannot transcribe "
  "even when the oracle supplies the boundaries; the oracle loses those words too. Adding "
  "overlap ratio to the fit moves the coefficient from −0.39 to −0.03 (*p* = 0.62) and leaves "
  "confusion at 1.23: missed speech has no cost that better diarization alone would recover "
  "in this cascade, which partly disagrees with the expectation of [@taherian] for separated "
  "multi-channel English. False alarm is the cautionary case: uncontrolled, degradation rises "
  "from 2.7 to 15.7 points across its range (Fig. 2), yet with confusion held fixed its cost "
  "is zero (*p* = 0.81), because false alarm travels with confusion in far-field recordings. "
  "H2 is supported.")
TABLE("Marginal cost of each DER component: points of degradation per point of error, the "
      "three components fitted jointly (primary diarizer, 1,161 clips), with 95% bootstrap "
      "intervals. Tests are reported in Section 6.8.",
      ["Component", "ΔcpWER", "ΔWDER", "ΔWER (control)"],
      [["Speaker confusion", "+1.19 [1.11, 1.28]", "+1.04 [0.99, 1.08]", "+0.14 [0.09, 0.19]"],
       ["Missed speech", "−0.39 [−0.51, −0.28]", "−0.15 [−0.24, −0.07]",
        "−0.10 [−0.20, −0.02]"],
       ["False alarm", "+0.03 [−0.25, 0.29]", "+0.10 [−0.15, 0.33]", "+0.23 [0.07, 0.39]"]],
      widths=[30, 31, 31, 30])
FIGURE("fig13_dose_response",
       "Mean ΔcpWER across octiles of each DER component, with 95% intervals over recordings. "
       "Degradation rises with confusion, not with missed speech; the rise with false alarm "
       "disappears once confusion is held fixed (Table 2).",
       "Three line charts sharing a vertical axis of delta cpWER in points. Against speaker "
       "confusion the curve is flat near zero up to about 4 percent and then rises almost "
       "linearly to 30 points at 28 percent confusion. Against missed speech it stays between "
       "5 and 9 points. Against false alarm it rises from 3 to 16 points.")

H("A Second Diarizer (RQ2)", 2)
P("DiariZen halves confusion and leaves missed speech and false alarm almost exactly where "
  "they were (Table 1), so the corpus offers a near-natural experiment: cpWER falls by six "
  "points and WER by 1.4. Its cpWER is even slightly below the oracle's, as Section 3.2 "
  "allows. Differencing the two diarizers within each clip removes every property of the "
  "conversation; regressing the change in degradation on the changes in the three "
  "components over all 1,161 clips gives 1.20 points of ΔcpWER per point of confusion "
  "[1.12, 1.28] and 1.10 of ΔWDER [1.07, 1.14], against 1.19 and 1.04 for the primary "
  "diarizer across clips. Neither missed speech (0.16 [−0.01, 0.30]) nor false alarm (0.25 "
  "[−0.11, 0.58]) has a detectable cost after Holm adjustment.")
H("Generalisability Across Languages and Recognizers (RQ2)", 2)
P("The price of confusion is positive and significant in every language with enough "
  "recordings to estimate it (twelve languages with at least 20 recordings, all *p* < 0.001), "
  "but it is not the same everywhere: within clips it is 1.36 [1.27, 1.45] for Indo-Aryan "
  "and 0.96 [0.87, 1.05] for Dravidian languages, ranging from 0.88 for Tamil to 1.62 for "
  "Gujarati (cluster-robust *F* = 31.3, *p* < 0.001 for equality across families). H2b is "
  "therefore rejected in its strong form. Figure 3 shows why. The languages line up on a "
  "single trend in recognition quality: the price falls by 0.18 per ten points of oracle "
  "WER (interaction −1.82 [−2.07, −1.58], *p* < 0.001), from 1.62 at 30% WER to 1.26 at 50% "
  "and 0.89 at 70%, all within the observed range. Once recognition quality is in the "
  "model, the Dravidian difference vanishes (+0.03 [−0.08, 0.14]); a small residual "
  "difference between families remains (*p* = 0.02). The result holds against the "
  "gloss-stripped reference (−1.42 [−1.70, −1.14]). A word the recognizer already gets wrong "
  "is an error with or without the right speaker, so misattributing it adds less to cpWER.")
FIGURE("fig14_price_vs_wer",
       "Within-clip price of speaker confusion (DiariZen minus pyannote) for each language "
       "with at least 20 recordings, against the language's recognition error under oracle "
       "diarization, with 95% intervals. The dashed line is the clip-level interaction fit.",
       "Scatter plot. The horizontal axis is word error rate with reference diarization, "
       "from 30 to 70 percent; the vertical axis is delta cpWER per point of confusion, from "
       "0.6 to 1.8. Indo-Aryan languages, drawn as filled circles, sit between 40 and 53 "
       "percent WER with prices from 1.0 to 1.6. Dravidian languages, drawn as open squares, "
       "sit between 61 and 68 percent WER with prices from 0.88 to 1.04. A dashed line falls "
       "from about 1.7 at 26 percent WER to 0.8 at 75 percent and passes close to most "
       "points.")
P("If recognition quality sets the cpWER price of confusion, the attribution of recognised "
  "words should not depend on the recognizer. Table 3 tests this where the diarization is "
  "identical by construction and only the recognizer changes. Per point of confusion, WDER "
  "rises by 1.09 with IndicConformer and 1.18 with WhisperX on the same 124 Hindi and Urdu "
  "clips, although WhisperX's WER is 18 points higher, and by 1.06 and 1.00 for "
  "IndicConformer and Qwen3-ASR on 37 Hindi clips. The attribution cost of confusion thus "
  "generalises across recognizers spanning 38–57% WER; what changes with recognition "
  "quality is how much of it reaches cpWER.")
TABLE("Attribution error (WDER) per point of each DER component when only the recognizer "
      "changes; the diarization is identical within each comparison. Cluster-robust 95% "
      "intervals; *n* is clips (recordings).",
      ["Recognizer", "Clips", "WER", "Confusion", "Missed speech"],
      [["IndicConformer", "124 (66)", "39.1", "1.09 [0.95, 1.23]", "0.09 [−0.05, 0.22]"],
       ["WhisperX (large-v3)", "124 (66)", "57.2", "1.18 [0.94, 1.42]", "0.23 [−0.17, 0.63]"],
       ["IndicConformer", "37 (7)", "38.7", "1.06 [0.94, 1.18]", "0.30 [0.22, 0.39]"],
       ["Qwen3-ASR-1.7B", "37 (7)", "38.0", "1.00 [0.91, 1.10]", "0.36 [0.18, 0.53]"]],
      widths=[34, 17, 11, 30, 30])

H("Failure Regimes: Defined, Not Discovered (RQ4)", 2)
P("K-means with the pre-set stability rule gives four clusters with a bootstrap adjusted "
  "Rand index (ARI) of 0.83, but they do not survive a changed recipe: ARI 0.26 with a "
  "Gaussian mixture in place of k-means and 0.48 with one clip per recording. Nor does the "
  "cluster label carry information: added to the three components it changes R² by 0.000 "
  "[−0.005, 0.005]. H4 is rejected: the error profile is a continuum that k-means "
  "partitions reproducibly but arbitrarily. Regimes are therefore defined from the "
  "component analysis. A clip with confusion below 4% is *low-confusion*, which is where "
  "the cost curve bends (best hinge fit at 4.5% [3.0, 8.0]); above it a clip is named after "
  "its largest DER component (Table 4).")
TABLE("Rule-defined failure regimes. *Severe*: clips with ΔcpWER of at least 10 points. "
      "*Damage*: share of all diarization-induced word errors.",
      ["Regime", "Clips", "Confusion", "ΔcpWER", "Severe", "Damage"],
      [["Low-confusion", "390", "1.6%", "−0.3", "1.5%", "−1%"],
       ["Confusion-led", "290", "20.2%", "+20.9", "76%", "83%"],
       ["Miss-led", "462", "8.9%", "+4.0", "15%", "17%"],
       ["False-alarm-led", "19", "7.9%", "+10.7", "47%", "2%"]],
      widths=[30, 14, 20, 18, 16, 18])
P("A quarter of the clips hold 83% of the damage, and a third are on average unharmed. The "
  "regimes can be recognised without a reference. From its own output and uncertainty the "
  "system detects confusion above the threshold with AUROC 0.89 [0.86, 0.92], against 0.54 "
  "from recording condition and language family alone; it estimates its confusion rate with "
  "R² 0.57 [0.52, 0.65] and its missed speech with 0.64, and assigns the three larger "
  "regimes with balanced accuracy 0.69 [0.66, 0.72] against 0.33 for the prior. Uncertainty "
  "carries the confusion estimate to an unseen recording condition (R² 0.24 without it, 0.51 "
  "with it). The label summarises these estimates and adds no information beyond them.")

H("Predicting the Damage (RQ3)", 2)
TABLE("Predicting clip-level ΔcpWER on held-out recordings (boosted trees unless marked). "
      "*Ref.*: needs a reference transcript. *Lang.* and *Cond.*: R² on a language or "
      "recording condition absent from training.",
      ["Feature set", "Ref.", "R² [95% interval]", "AUROC", "Ridge R²", "Lang.", "Cond."],
      [["DER only", "yes", "0.36 [0.25, 0.48]", "0.83", "0.37", "–", "–"],
       ["Components", "yes", "0.63 [0.58, 0.69]", "0.93", "0.66", "–", "–"],
       ["Conversation shape", "yes", "0.28 [0.21, 0.37]", "0.77", "0.29", "–", "–"],
       ["All reference-based", "yes", "0.75 [0.71, 0.80]", "0.95", "0.74", "0.74", "0.73"],
       ["System output", "no", "0.40 [0.32, 0.50]", "0.76", "0.38", "0.38", "0.04"],
       ["Uncertainty only", "no", "0.35 [0.28, 0.46]", "0.75", "0.20", "–", "–"],
       ["System output + uncertainty", "no", "0.47 [0.41, 0.56]", "0.80", "0.42", "0.45", "0.36"]],
      widths=[39, 8, 27, 15, 13, 10, 10])
P("Decomposing DER nearly doubles what it explains (Table 5; paired gain +0.26 [0.18, "
  "0.37], *p* < 0.001), and the shape of the conversation adds a further 0.12 [0.08, 0.16]. "
  "With the reference, a linear model does as well as boosted trees (0.74 against 0.75): the "
  "relationship is close to additive and should not be credited to the learning algorithm. "
  "The predictor loses almost nothing on a language or condition it has never seen. The same "
  "pattern holds for ΔWDER and against the gloss-stripped reference. H3 is supported.")
P("Without the reference, features of the system's own output explain 0.40, and the "
  "diarizer's uncertainty raises this to 0.47 (+0.08 [0.04, 0.12], *p* = 0.001; absent for "
  "the ΔWER control). Its clearest contribution is transfer across recording conditions, "
  "which collapses without it (0.04) and is largely restored with it (0.36): statistics of a "
  "diarizer's output mean different things in different rooms. The reference is still worth "
  "0.27 [0.21, 0.34], and the reference-free model is not significantly better than DER "
  "alone (+0.11, *p* = 0.05 before and 0.34 after adjustment). On DiariZen the reference-based "
  "predictor explains less (R² 0.32) and the reference-free one fails (R² −0.86): "
  "output features are specific to the diarizer that produced them.")
P("In the reference-based model, speaker confusion accounts for 44% of mean absolute SHAP "
  "and no other feature exceeds 9%. The code-mixing index ranks third (7%) but falls to "
  "eighth (3%) against the gloss-stripped target: gloss tokens are always wrong and dilute "
  "every rate in proportion to code-mixing, so its apparent effect is largely an artifact of "
  "the reference.")

H("Where Attribution Fails: Utterance Length", 2)
P("One-word utterances lose their speaker 76.6% of the time but hold only 1.6% of words, "
  "while utterances of ten or more words are wrong 13.1% of the time and hold 84.3% of words. "
  "These are distinct problems: 62% of what a point of confusion costs is paid through the "
  "long utterances and 0.6% through one-word ones, whose misattribution rate does not rise "
  "with confusion at all (56% even without overlap). Duration weighting hides such segments "
  "[@ber]; DER barely registers the loss of short interjections.")

H("Statistical Significance of the Headline Effects", 2)
P("Seventeen headline tests were adjusted together (Holm). Ten remain significant at the 5% "
  "level: the confusion cost across and within clips for both ΔcpWER and ΔWDER (all "
  "*p* < 0.001), the uncontrolled missed-speech coefficients across clips (*p* < 0.001 and "
  "0.006), and the four R² gains of components over DER, conversation shape over components, "
  "uncertainty over system output and the reference over the reference-free model "
  "(*p* = 0.006–0.008). Every effect described as absent is non-significant after adjustment: "
  "missed speech within clips (*p* = 0.34), false alarm across and within clips "
  "(*p* ≥ 0.57), and the advantage of the reference-free model over DER (*p* = 0.34).")

# =========================================================================== #
H("Discussion")
H("Answers to the Research Questions", 2)
P("**RQ1:** diarization errors damage attribution, not recognition (H1 supported); a system "
  "evaluated on WER alone would look unaffected by a diarizer that costs it about seven "
  "points of speaker-attributed accuracy. **RQ2:** speaker confusion carries the cost, at "
  "1.19 points of cpWER per point across clips and 1.20 within clips, and missed speech and "
  "false alarm cost nothing that better diarization would recover (H2 supported). The price "
  "depends on recognition quality, which explains the language differences, while the "
  "attribution cost per point of confusion is stable across three recognizers (H2b rejected "
  "for cpWER, supported for attribution). **RQ3:** with a reference, three-quarters of the "
  "clip-level damage is explained by a nearly additive model that transfers to unseen "
  "languages and conditions; without one, less than half, and not across diarizers (H3 "
  "supported). **RQ4:** recordings do not fall into natural failure types (H4 rejected), but "
  "rule-defined regimes summarise the continuum and can be recognised without a reference.")

H("Suitability of the Methodology", 2)
P("The questions are causal, so the design is interventional. Correlating DER with "
  "transcript quality across systems or recordings, as benchmarks do, confounds the error "
  "with the conversation in which it occurs; the oracle arm holds audio, recognizer and "
  "reference fixed, and the second diarizer holds the conversation fixed as well, so the "
  "estimated prices are effects rather than associations. Freezing every model rules out tuning to the test data. "
  "Grouping every split and every resample by recording respects the dependence between "
  "clips that share speakers and channel. Comparing feature sets with two model families attributes predictive "
  "power to information rather than to an algorithm. Two limits of the design are deliberate: the oracle is a perfect "
  "diarization rather than an upper bound on the cascade, and the costs are measured for "
  "cascades whose recognizer transcribes one speaker at a time.")

H("Practical Implications and Limitations", 2)
P("System builders should reduce speaker confusion rather than DER; the return grows as "
  "recognition improves, while recovered missed speech is worth nothing until the recognizer "
  "can transcribe overlap. Evaluations should report the three components with a "
  "speaker-aware transcription metric. In deployment, a system can flag its own costly "
  "recordings without a reference.")
P("The main results rest on one primary recognizer that transcribes one speaker at a time; "
  "the recognizer comparison covers two further recognizers on two languages (124 clips "
  "for WhisperX and 37 for Qwen3, the latter from only seven recordings). The trend in recognition "
  "quality is observed between 26% and 75% WER and should not be extrapolated far beyond "
  "it. The recognizer is told the language of each clip, and two of the four language "
  "families rest on six recordings in total.")

H("Conclusion and Future Work")
P("On 108 hours of multi-party conversation in 22 Indian languages, diarization errors "
  "barely change which words a cascade recognises and substantially change who they are "
  "credited to. Speaker confusion carries the cost at a little over one point of cpWER per "
  "point, a price reproduced within clips by a second diarizer and modulated by recognition "
  "quality in a way that explains the differences between language families. The damage is "
  "largely predictable with a reference and partly visible to the system itself. "
  "Future work will test whether a recognizer conditioned on the target speaker [@dicow] "
  "gives missed overlap a cost once that speech becomes recoverable, and whether the price "
  "of confusion approaches its two-speaker limit as recognition improves.")

CREDIT("Disclosure of Interests.", "The authors have no competing interests to declare that "
       "are relevant to the content of this article.")

REFERENCES({
    "review": "Park, T.J., Kanda, N., Dimitriadis, D., Han, K.J., Watanabe, S., Narayanan, S.: "
              "A review of speaker diarization: Recent advances with deep learning. Computer "
              "Speech & Language 72, 101317 (2022)",
    "indicvoices": "Javed, T., Nawale, J.A., George, E.I., Joshi, S., Bhogale, K.S., Mehendale, "
                   "D., et al.: IndicVoices: Towards building an inclusive multilingual speech "
                   "dataset for Indian languages. In: Findings of the Association for "
                   "Computational Linguistics: ACL 2024, pp. 10740–10782 (2024)",
    "displace": "Baghel, S., Ramoji, S., Jain, S., Chowdhuri, P.R., Singh, P., Vijayasenan, D., "
                "Ganapathy, S.: Summary of the DISPLACE challenge 2023 – DIarization of SPeaker "
                "and LAnguage in Conversational Environments. arXiv preprint arXiv:2311.12564 "
                "(2023)",
    "indicdiarbench": "Mehendale, D., Mehndiratta, A., Rathi, D., Bhogale, K., Khapra, M.M.: "
                      "Indic DiarBench: A multilingual joint diarization and ASR benchmark for "
                      "Indian languages. arXiv preprint arXiv:2607.23808 (2026)",
    "taherian": "Taherian, H., Wang, D.: Multi-channel conversational speaker separation via "
                "neural diarization. arXiv preprint arXiv:2311.08630 (2023)",
    "boeddeker": "Boeddeker, C., Cord-Landwehr, T., Haeb-Umbach, R.: Once more diarization: "
                 "Improving meeting transcription systems through segment-level speaker "
                 "reassignment. In: Proc. Interspeech 2024 (2024)",
    "chowdhury": "Chowdhury, A., Misra, A., Fuhs, M.C., Woszczyna, M.: Investigating confidence "
                 "estimation measures for speaker diarization. In: Proc. Interspeech 2024 "
                 "(2024)",
    "plaquet_calib": "Plaquet, A., Bredin, H.: On the calibration of powerset speaker "
                     "diarization models. In: Proc. Interspeech 2024, pp. 3764–3768 (2024)",
    "benchmarking": "Lanzendörfer, L.A., Grötschla, F., Blaser, C., Wattenhofer, R.: "
                    "Benchmarking diarization models. arXiv preprint arXiv:2509.26177 (2025)",
    "chime7": "Cornell, S., Wiesner, M., Watanabe, S., Raj, D., Chang, X., Garcia, P., et al.: "
              "The CHiME-7 DASR challenge: Distant meeting transcription with multiple devices "
              "in diverse scenarios. arXiv preprint arXiv:2306.13734 (2023)",
    "notsofar": "Vinnikov, A., Ivry, A., Hurvitz, A., Abramovski, I., Koubi, S., Gurvich, I., "
                "et al.: NOTSOFAR-1 challenge: New datasets, baseline, and tasks for distant "
                "meeting transcription. arXiv preprint arXiv:2401.08887 (2024)",
    "whisperx": "Bain, M., Huh, J., Han, T., Zisserman, A.: WhisperX: Time-accurate speech "
                "transcription of long-form audio. In: Proc. Interspeech 2023 (2023)",
    "sortformer": "Park, T., Medennikov, I., Dhawan, K., Wang, W., Huang, H., Koluguri, N.R., "
                  "et al.: Sortformer: A novel approach for permutation-resolved speaker "
                  "supervision in speech-to-text systems. In: Proc. 42nd International "
                  "Conference on Machine Learning (ICML) (2025)",
    "dicow": "Polok, A., Klement, D., Kocour, M., Han, J., Landini, F., Yusuf, B., et al.: "
             "DiCoW: Diarization-conditioned Whisper for target speaker automatic speech "
             "recognition. arXiv preprint arXiv:2501.00114 (2024)",
    "chime6": "Watanabe, S., Mandel, M., Barker, J., Vincent, E., Arora, A., Chang, X., et al.: "
              "CHiME-6 challenge: Tackling multispeaker speech recognition for unsegmented "
              "recordings. In: Proc. CHiME Workshop (2020)",
    "wder": "El Shafey, L., Soltau, H., Shafran, I.: Joint speech recognition and speaker "
            "diarization via sequence transduction. In: Proc. Interspeech 2019 (2019)",
    "werdefs": "von Neumann, T., Boeddeker, C., Delcroix, M., Haeb-Umbach, R.: Word error rate "
               "definitions and algorithms for long-form multi-talker speech recognition. IEEE "
               "Trans. Audio Speech Lang. Process. **33**, 3174–3188 (2025)",
    "fewer": "Park, C., Lu, C., Chen, M., Hain, T.: Fast word error rate estimation using "
             "self-supervised representations for speech and text. In: Proc. ICASSP 2025 "
             "(2025)",
    "ber": "Liu, T., Yu, K.: BER: Balanced error rate for speaker diarization. arXiv preprint "
           "arXiv:2211.04304 (2022)",
    "pyannote_metrics": "Bredin, H.: pyannote.metrics: A toolkit for reproducible evaluation, "
                        "diagnostic, and error analysis of speaker diarization systems. In: "
                        "Proc. Interspeech 2017 (2017)",
    "meeteval": "von Neumann, T., Boeddeker, C., Delcroix, M., Haeb-Umbach, R.: MeetEval: A "
                "toolkit for computation of word error rates for meeting transcription "
                "systems. In: Proc. CHiME Workshop (2023)",
    "xgboost": "Chen, T., Guestrin, C.: XGBoost: A scalable tree boosting system. In: Proc. "
               "22nd ACM SIGKDD International Conference on Knowledge Discovery and Data "
               "Mining, pp. 785–794 (2016)",
    "shap": "Lundberg, S.M., Lee, S.-I.: A unified approach to interpreting model predictions. "
            "In: Advances in Neural Information Processing Systems, vol. 30 (2017)",
    "powerset": "Plaquet, A., Bredin, H.: Powerset multi-class cross entropy loss for neural "
                "speaker diarization. In: Proc. Interspeech 2023, pp. 3222–3226 (2023)",
    "pyannote": "Bredin, H.: pyannote.audio 2.1 speaker diarization pipeline: Principle, "
                "benchmark, and recipe. In: Proc. Interspeech 2023 (2023)",
    "indicconformer": "AI4Bharat: IndicConformer-600M multilingual speech recognition model. "
                      "Model release, huggingface.co/ai4bharat/indic-conformer-600m-"
                      "multilingual (2024), last accessed 2026/10/22",
    "voi": "Bhogale, K., Dhir, M., Walecha, A., Kaur, M., Chhabra, V., Pareek, A., et al.: "
           "Voice of India: A large-scale benchmark for real-world speech recognition in "
           "India. In: Proc. Interspeech 2026 (2026)",
    "diarizen": "Han, J., Landini, F., Rohdin, J., Silnova, A., Diez, M., Burget, L.: "
                "Leveraging self-supervised learning for speaker diarization. In: Proc. ICASSP "
                "2025 (2025)",
    "whisper": "Radford, A., Kim, J.W., Xu, T., Brockman, G., McLeavey, C., Sutskever, I.: "
               "Robust speech recognition via large-scale weak supervision. In: Proc. 40th "
               "International Conference on Machine Learning (ICML), pp. 28492–28518 (2023)",
    "qwen3asr": "Shi, X., Wang, X., Guo, Z., Wang, Y., Zhang, P., Zhang, X., et al.: Qwen3-ASR "
                "technical report. arXiv preprint arXiv:2601.21337 (2026)",
})
