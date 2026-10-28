# Title, abstract, §1 Introduction, §2 Related Work, §3 Dataset and Problem
# Formulation, §4 Methodology. Executed by build.py in its namespace.

t = doc.add_paragraph()
t.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = t.add_run("When Speaker Errors Become Attribution Errors: Measuring and Predicting "
              "the Downstream Cost of Diarization Failures in Multilingual Indian Speech")
r.bold = True
r.font.size = Pt(17)
a = doc.add_paragraph()
a.alignment = WD_ALIGN_PARAGRAPH.CENTER
a.add_run("[Authors and affiliations]").italic = True

NOTE("Working title. The outline's title promised 'Recognition Errors' and 'Discovering "
     "Diarization Failure Regimes'. The results support neither phrase as written: the damage "
     "is to speaker attribution, not to recognition, and the regimes did not survive "
     "stress-testing (Section 6.3). The title is the authors' decision; this one states what "
     "was found.")

H("Abstract", 1)
P("Speaker diarization is evaluated almost entirely by diarization error rate (DER), yet its "
  "purpose in a transcription system is downstream: to say who spoke each recognised word. We "
  "measure what diarization failures cost downstream, which failures are responsible, and "
  "whether the cost can be predicted. On Indic DiarBench (1,164 clips, 590 recordings, 107.7 "
  "hours, 22 Indian languages) we run one frozen cascade twice per clip, once with its own "
  "diarization and once with the reference timeline, so that the difference is the effect of "
  "diarization alone. Imperfect diarization changes word error rate by +0.64 points, an "
  "interval that includes zero, but raises speaker-attributed error (cpWER) by 6.9 points. "
  "DER predicts that cost poorly (R² 0.36 on held-out recordings); its three components "
  "predict it well (0.63), and one of them carries the effect: each point of speaker confusion "
  "costs 1.19 points of cpWER, while missed speech and false alarm have no cost of their own "
  "once overlap and confusion are accounted for. A second, architecturally different diarizer "
  "reproduces the confusion cost within clips (1.33) on the one language tested. With the "
  "reference available, 75% of clip-level variation in damage is predictable, a linear model "
  "does as well as boosted trees, and the prediction transfers to an unseen language or "
  "recording condition. Without it, features of the system's own output explain "
  "40%; adding the diarizer's internal uncertainty raises this to 47% and restores transfer "
  "across recording conditions, but does not close the gap. Clustering the error profile into "
  "discrete failure regimes does not survive a change of algorithm or sample; failures vary "
  "along a continuum. Finally, utterances of one word lose their speaker 77% of the time yet "
  "hold 1.6% of words, so duration- and word-weighted metrics barely register them.")

# --------------------------------------------------------------------------- #
H("1. Introduction", 1)
H("1.1 Background and Motivation", 2)
P("A system that transcribes a conversation has to answer two questions: what was said, and "
  "who said it. In a cascade the second is the job of speaker diarization, and the standard "
  "measure of how well it was done is DER, the share of speech time that is missed, falsely "
  "detected, or credited to the wrong speaker. DER is a property of a timeline. What a user "
  "receives is a transcript, and the link between an error on the timeline and an error in the "
  "transcript is usually asserted rather than measured.")
P("That link matters most where conversations are hardest. Indian-language speech in the wild "
  "is multi-party, heavily overlapped, code-mixed and dense with one-word backchannels. Indic "
  "DiarBench [1] reports that even the best of eight commercial and multimodal systems reaches "
  "16.0% DER on it, and that a system can have the worst DER of the eight and the joint-best "
  "word-level attribution. A single timeline number is evidently not telling practitioners what "
  "they need to know.")

H("1.2 Research Gap", 2)
P("Three things are missing from the literature we could find. First, the cost of each kind "
  "of diarization error is reasoned about but not measured: recent work states that missed "
  "speech and confusion are 'particularly detrimental for ASR' while false alarms 'do not "
  "contribute to cpWER' [9], or that confusion is worst because it produces errors for two "
  "speakers [10], in both cases as justification for a design choice and without a "
  "component-level estimate. Second, work on diarizer confidence shows that low-confidence "
  "regions contain more diarization errors [7, 8] but evaluates against diarization error "
  "itself; neither study measures any transcription outcome. Third, benchmark analyses of "
  "diarization failure are made at the level of whole systems and whole languages [1, 11], "
  "which cannot separate an error type from the conversations it happens to occur in.")

H("1.3 Research Questions", 2)
BULLET("RQ1. How much do diarization errors damage the transcript, and is the damage to the "
       "words or to their attribution?")
BULLET("RQ2. Which error component is responsible, and what does a point of it cost?")
BULLET("RQ3. Can the damage to a recording be predicted from its diarization errors and the "
       "shape of the conversation, and does the prediction transfer to unseen languages, "
       "recording conditions and diarizers?")
BULLET("RQ4. Can it be predicted without a reference, from the system's own output and the "
       "diarizer's internal uncertainty?")
BULLET("RQ5. Do recordings fail in a small number of distinct ways?")

H("1.4 Contributions", 2)
BULLET("A controlled decomposition of downstream cost. Swapping the diarization of a frozen "
       "cascade for the reference timeline, on identical audio and recognizer, isolates the "
       "effect of diarization: +0.64 points of WER (interval includes zero) against +6.90 "
       "points of cpWER.")
BULLET("The first component-level price we know of. One point of speaker confusion costs 1.19 "
       "points of cpWER [1.11, 1.28]; missed speech and false alarm cost nothing that better "
       "diarization would recover. The confusion estimate is reproduced within clips by a "
       "second diarizer.")
BULLET("A predictor of clip-level damage with an explicit account of what it needs. With the "
       "reference it explains 75% of variation and transfers across languages and conditions; "
       "a linear model suffices. Without the reference it explains 40 to 47%, and we quantify "
       "what the reference is worth.")
BULLET("A negative result on failure regimes. Clusters of the error profile pass a bootstrap "
       "stability test and still fail a change of algorithm or sample; we report the tests that "
       "expose this and analyse the profile as a continuum instead.")
BULLET("An utterance-level account of where attribution fails. Short utterances are "
       "misattributed most of the time and are nearly invisible to duration- and word-weighted "
       "metrics; a point of confusion, by contrast, is paid for almost entirely by long "
       "utterances. These are two different problems.")

# --------------------------------------------------------------------------- #
H("2. Related Work", 1)
H("2.1 Speaker Diarization in Multilingual Speech", 2)
P("Indic DiarBench [1] provides the corpus used here and benchmarks eight joint diarization "
  "and recognition systems on it, reporting DER with its three components, cpWER and a "
  "word-level attribution error by system and by language. Its analysis is duration-weighted "
  "and never goes below the level of a language; cascaded systems are excluded. The DISPLACE "
  "challenge [12] studies speaker and language diarization on Indian code-mixed conversation "
  "and finds, as we do, that missed speech is the largest component of speaker DER. A recent "
  "five-system benchmark [11] analyses diarization 'failure modes' by component across English, "
  "Mandarin, German, Japanese and Spanish; it reports no transcription metric.")

H("2.2 Diarization-ASR Interaction", 2)
P("The interaction is usually summarised by cpWER [13], which charges a word as wrong if it "
  "is attributed to the wrong speaker, and by word-level diarization error (WDER) [3], the "
  "share of correctly recognised words carrying the wrong speaker. Von Neumann et al. [5] "
  "define a diarization-invariant cpWER whose gap to cpWER estimates the cost of attribution. "
  "Oracle components have long been used to locate error in diarization pipelines [14], and "
  "Boeddeker et al. [10] use an oracle reassignment of speaker labels to fixed segments as a "
  "lower bound on cpWER, recovering at least 40% of confusion-induced word errors on CHiME-6, "
  "DiPCo and LibriCSS. Our oracle replaces boundaries as well as labels and is used to define "
  "a per-clip target rather than a bound. On which error matters, Taherian and Wang [9] and "
  "Boeddeker et al. [10] argue from the mechanics of the cascade; we supply the measurement, "
  "and it agrees with the second and partly disagrees with the first.")

H("2.3 Error Propagation and Explainable Failure Analysis", 2)
P("Chowdhury et al. [7] compare segment-level confidence measures for diarization and find "
  "that the least confident 10% of segments contain about 30% of diarization errors, with a "
  "silhouette score over speaker embeddings the strongest measure. Plaquet and Bredin [8] show "
  "that the top-label confidence of a powerset segmentation model reliably identifies "
  "high-error regions. Both establish that a diarizer's confidence locates its own errors. "
  "Neither relates confidence to a transcription outcome, predicts damage at the level of a "
  "recording, or asks what the confidence is worth relative to a reference. Reference-free "
  "quality estimation is established for recognition, where word error rate is predicted "
  "without transcripts [15]; we found no counterpart for the downstream cost of diarization. "
  "Liu and Yu [4] show that duration weighting lets long segments overwhelm short ones in "
  "diarization scoring, the general form of our observation about short utterances.")
NOTE("The literature search behind Sections 1.2 and 2 was twelve targeted queries, each "
     "citation then checked against the paper's own text. It is not a systematic review; "
     "'we found no counterpart' should be re-tested before submission.")

# --------------------------------------------------------------------------- #
H("3. Dataset and Problem Formulation", 1)
H("3.1 Indic DiarBench", 2)
P("Indic DiarBench [1] contains 1,164 clips cut from 590 source recordings, 107.7 hours in "
  "all, across the 22 scheduled languages of India. Clips are single-channel 16 kHz and come "
  "from three recording conditions: near-field (781 clips, all 22 languages), far-field (173, "
  "eight languages) and in-the-wild (210, ten languages). A clip has 3.97 speakers on average "
  "and up to nine. Overlapped speech is 13.7% of speech time. The reference is a list of "
  "98,537 time-stamped, speaker-labelled utterances; 34.8% of them are shorter than one second. "
  "Three clips with a single speaker are excluded from the modelling, since a single-speaker "
  "clip cannot be misattributed, leaving 1,161.")
P("Two properties of the corpus constrain every analysis. Clips are not independent: 47 "
  "recordings contribute more than one clip and one contributes 21, so all intervals resample "
  "recordings and all cross-validation keeps a recording on one side of the split. And the "
  "released transcript carries English words twice, once in native script and once as a "
  "parenthetical gloss; glosses are 12.3% of reference tokens and no recognizer emits them. We "
  "report against the raw reference, as the benchmark does, and repeat the main analyses "
  "against a gloss-stripped reference.")

H("3.2 Diarization and ASR Evaluation Metrics", 2)
P("DER is computed with no collar and with overlapped speech scored, as in [1], and is the sum "
  "of missed speech, false alarm and speaker confusion, each as a share of reference speech "
  "time. WER ignores speakers. cpWER [13] concatenates each speaker's words and takes the best "
  "speaker permutation. WDER [3] is the share of correctly recognised or substituted words "
  "assigned to the wrong speaker. All are computed with reference implementations.")

H("3.3 Diarization-to-ASR Error Propagation Formulation", 2)
P("Let S be a cascade whose recognizer is fixed, and let S* be the same cascade given the "
  "reference timeline in place of its own diarization. For a clip c and a metric m we define "
  "the degradation")
P("        Δm(c) = m(S, c) − m(S*, c).", italic=True)
P("Because audio, recognizer and reference are identical in the two runs, Δm is the "
  "effect of diarization on that clip and not an association with it. We study ΔcpWER as "
  "the primary target and ΔWDER as a second; ΔWER is carried as a control, since "
  "diarization should have little effect on which words are recognised. Two properties of S* "
  "must be stated. It is a perfect diarization, not an upper bound on the cascade: the "
  "reference utterances it transcribes have a median length of 1.8 seconds and give the "
  "recognizer less context than a merged diarizer turn, so Δm can be negative. And WDER "
  "under S* is not zero (5.4% pooled), because WDER aligns concatenated word sequences and the "
  "alignment slips across boundaries when word counts differ; ΔWDER subtracts this floor "
  "clip by clip.")

# --------------------------------------------------------------------------- #
H("4. Proposed Methodology", 1)
H("4.1 Overall Framework", 2)
P("The framework has five steps: run the frozen cascade and its oracle twin on every clip; "
  "describe each clip by its diarization errors, the shape of the conversation, and what can "
  "be read from the system's own output; analyse how degradation varies along the error "
  "profile; fit predictors of degradation under increasingly strict tests of transfer; and "
  "attribute predictions to features. No component of the cascade is tuned on the corpus at "
  "any step.")

H("4.2 Diarization Error Decomposition", 2)
P("Each clip is described by its missed-speech, false-alarm and speaker-confusion rates and "
  "by the speaker-count error, the number of speakers the diarizer found minus the number "
  "present. The three rates sum to DER by construction, so no model here includes DER together "
  "with its components.")

H("4.3 Conversational and Acoustic Feature Extraction", 2)
P("Features are grouped into three tiers that are never mixed without saying so, because they "
  "differ in what they require.")
TABLE("Table 1. Feature tiers.",
      ["Tier", "Needs reference", "Features"],
      [["Diarization error", "yes", "miss, false alarm, confusion, speaker-count error"],
       ["Conversation shape", "yes", "speakers, overlap ratio, share of heavily overlapped "
        "utterances, utterance rate, share of utterances under 1 s, median utterance length, "
        "speaker-switch rate, speaker balance (entropy, smallest share), speech fraction, "
        "speaking rate, code-mixing index, log duration"],
       ["System output", "no", "the same turn statistics computed on the diarizer's own "
        "timeline, plus share of empty turns and recognised words per second"],
       ["Diarizer uncertainty", "no", "segmentation posterior entropy and least-confidence; "
        "disagreement between overlapping windows on the number of active speakers; margin "
        "between nearest and second-nearest speaker centroid; distance between the two "
        "closest centroids"],
       ["Context", "no", "recording condition, language family"]],
      widths=[1.4, 1.0, 4.1])
P("Turn statistics for the reference and for the system output are produced by one function, "
  "so that the two are the same computation applied to different timelines. Uncertainty "
  "features come from a second run of the diarizer that records what it normally discards; "
  "the turns of that run were compared with the stored ones and are identical for all 1,164 "
  "clips, so the uncertainty describes the diarization that was scored.")

H("4.4 ASR Degradation Quantification", 2)
P("Degradation is computed per clip as in Section 3.3 and left unclipped. A clip is labelled "
  "severely degraded if ΔcpWER is at least 10 points, a threshold fixed before any "
  "classifier was fitted; 5 and 20 points are reported as sensitivity.")

H("4.5 Error-Profile Analysis", 2)
P("The outline of this study called for discovering failure regimes by clustering. We ran "
  "that analysis, with the number of clusters chosen by a rule fixed in advance (the largest k "
  "whose assignments are stable under bootstrap resampling of recordings), and then tested the "
  "result against changes it should survive: a different algorithm, a different scaling, one "
  "clip per recording, and clustering at the level of recordings. Section 6.3 reports that it "
  "does not survive them. The analysis that replaces it treats the profile as continuous. We "
  "estimate the marginal cost of each component by least squares on the three components "
  "jointly, in points of degradation per point of error; examine its shape with binned "
  "dose-response curves; and re-estimate the confusion cost inside overlap and speaker-count "
  "bins that were defined before the study began.")

H("4.6 Predictive Modelling of ASR Degradation", 2)
P("We compare feature sets rather than models. Each set is fitted with ridge regression and "
  "with gradient-boosted trees [16] whose hyperparameters were fixed before the first fit and "
  "are the same for every set. Evaluation is five-fold cross-validation grouped by recording, "
  "repeated five times, with intervals from a bootstrap over recordings. Differences between "
  "feature sets are tested as paired differences in R² on the same clips. Three stricter "
  "tests follow: holding out an entire language, holding out an entire recording condition, "
  "and predicting the degradation produced by a different diarizer with a model fitted only on "
  "the first.")

H("4.7 Explainable Failure Analysis", 2)
P("Predictions are attributed with SHAP [17], computed out of fold so that each clip is "
  "explained by a model that did not see its recording. Attributions to the indicator columns "
  "of a categorical feature are summed. Because mean absolute SHAP has no sign, direction is "
  "reported as the rank correlation between a feature and its own attribution.")
