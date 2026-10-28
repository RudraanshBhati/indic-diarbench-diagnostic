# =========================================================================
H("2. Related Work")
H("2.1 Speaker Diarization", 2)
P("Classical diarization is modular: speech activity detection, uniform or change-point "
  "segmentation, speaker embedding extraction, and clustering [41], [2]. Embeddings moved "
  "from i-vectors to neural x-vectors [5] and then to ECAPA-TDNN [6], and clustering from "
  "agglomerative methods to spectral clustering and Bayesian HMM variational refinement "
  "[43]. The pyannote pipeline [3], [4] is the reference open implementation of this "
  "family, with a powerset multi-class segmentation loss that gives it overlap awareness "
  "at the chunk level. The known weakness of the modular family is error propagation "
  "within the pipeline: a VAD miss cannot be recovered by any downstream stage, and "
  "clustering assumes one speaker per segment, which is false in exactly the overlapping "
  "regions that matter most.")
P("End-to-end neural diarization (EEND) reformulates the task as frame-level multi-label "
  "classification, optimising all of it jointly and modelling overlap explicitly [7]. "
  "Encoder–decoder attractors extend EEND to an unknown speaker count [8]. Permutation "
  "ambiguity, addressed in the original formulation by permutation-invariant training, "
  "becomes computationally awkward as speaker count grows; alternatives include "
  "location-based training in multi-channel settings [30] and arrival-time ordering, as "
  "in Sortformer [9] and its streaming successor [10]. Hybrid systems apply local EEND to "
  "chunks and cluster globally, as in DiariZen [11], which pairs WavLM representations "
  "[32] with pyannote clustering.")
P("Comparative evaluations of these families are recent and informative for our purposes. "
  "Lanzendörfer et al. [12] evaluate five systems across four corpora and 196.6 hours of "
  "multilingual audio and find that missed speech, not speaker confusion, is the dominant "
  "error component across nearly all systems, and further that the misses are concentrated "
  "in boundary imprecision on long segments rather than in wholesale failure to detect "
  "short ones. SDBench [13] unifies thirteen datasets under one evaluation harness. Both "
  "studies analyse diarization in isolation; neither traces the consequences into a "
  "recognizer. Our results speak directly to this: missed speech is indeed the largest "
  "DER component in all 22 languages here, yet it has essentially no independent effect "
  "on attribution error once the measurement floor of §6.7 is removed (§6.3).")

H("2.2 Multilingual Automatic Speech Recognition", 2)
P("Massively multilingual corpora [24], [23] and large weakly-supervised models [22] have "
  "expanded language coverage substantially, but both the corpora and the models are "
  "oriented toward single-speaker, read or short-form speech. For Indian languages "
  "specifically, IndicVoices [21] provides large-scale multilingual training data across "
  "the scheduled languages, and mined and curated corpora such as Shrutilipi and the "
  "Vistaar benchmark suite [38], [39] have driven Indic ASR quality upward. Code-switching "
  "remains a distinct difficulty: an Indian-language conversational utterance can contain "
  "English content words embedded in native-script matrix clauses, which stresses "
  "tokenisation, language identification and lexicon coverage simultaneously. Indic "
  "DiarBench addresses this at the annotation level by accepting both native-script and "
  "Romanised references during scoring [1]; we show in §3.6 that both formats are in fact "
  "present in the single released transcript field, merged as parenthetical glosses, and in "
  "§6.8 that scoring the merged field as written costs every system a fixed penalty on "
  "12.29% of reference tokens.")

H("2.3 Speaker-Attributed ASR", 2)
P("Two architectural families address speaker-attributed transcription. Cascaded systems "
  "run diarization and recognition as separate modules and fuse the outputs; they are "
  "simple to assemble from strong independent components and are what most deployments "
  "use. Joint systems train the two objectives together. Serialized Output Training [25] "
  "converts overlapping speech into a single serialised sequence with speaker-change "
  "markers; Transcribe-to-Diarize [26] derives diarization implicitly from such "
  "speaker-attributed output. Speaker separation can be folded in as well: SSND [30] uses "
  "neural diarization to produce speaker embeddings that resolve the output-stream "
  "assignment of a separation model. Most recently, LLM-based frameworks such as "
  "TagSpeech [31] add explicit temporal grounding to large audio-language models, and "
  "report that cascaded systems retain an advantage in non-overlapping regions while the "
  "joint model wins substantially inside overlap.")
P("That last finding is directly relevant here, because it is a claim about where in the "
  "signal an architectural difference expresses itself, not about which system has the "
  "lower aggregate score. It is exactly the kind of claim our framework is built to make "
  "systematically rather than as an incidental observation, and §6.4 supplies the "
  "cascade-side counterpart: attribution accuracy in this cascade falls from 75% to 28% "
  "once a segment is more than half overlapped.")

H("2.4 Evaluation Metrics for Joint Diarization–ASR", 2)
P("Four metrics recur, and their complementarity is the reason a diagnostic study is "
  "possible at all.")
LEAD("DER", "is the fraction of reference speech time attributed incorrectly, decomposing "
     "additively into missed speech, false alarm and speaker confusion. It is purely "
     "temporal: it knows nothing about words. Two configuration choices — the forgiveness "
     "collar and whether overlapping speech is scored — change it by several absolute "
     "points, which makes cross-paper comparison hazardous unless both are stated.")
LEAD("WER", "measures transcription accuracy with speakers ignored entirely. It is the "
     "appropriate null comparison: a diarization error that does not change WER has not "
     "destroyed lexical content, only its assignment.")
LEAD("cpWER", "[27] concatenates each speaker's utterances and scores under the "
     "reference-to-hypothesis speaker permutation that minimises total WER. It penalises "
     "recognition and attribution jointly, which makes it the right headline number and "
     "the wrong diagnostic one — a bad cpWER does not say which of the two failed.")
LEAD("WDER", "[28] restricts attention to words the recognizer got right (correct words "
     "and substitutions) and asks what fraction carry the wrong speaker. Deletions and "
     "insertions are excluded by construction, since a word that was never recognised "
     "cannot be misattributed. WDER therefore isolates attribution more cleanly than the "
     "others, which is why it is the primary dependent variable here — subject to the "
     "measurement floor we establish in §6.7, which is not a property the metric is "
     "usually assumed to have.")
P("What none of them reveals in isolation is the mapping between them. DER can be large "
  "while cpWER is unaffected (false alarms in silence); DER can be small while WDER is "
  "large (a single confused speaker over a talkative turn); cpWER can be large for reasons "
  "that have nothing to do with diarization at all (a low-resource language the recognizer "
  "simply cannot transcribe). Reference implementations exist for the first three — "
  "pyannote.metrics [36], jiwer, and MeetEval [29] — and we use them rather than "
  "reimplementing definitions; WDER has no standard library implementation and is "
  "implemented directly from [28].")

H("2.5 Error Analysis in Diarization and ASR", 2)
P("Diagnostic work exists on each side of the interface separately. On the diarization "
  "side, [12] decomposes DER by component, by language, by speaker count and by "
  "segment-length bucket, and reaches the non-obvious conclusion that models are "
  "essentially unbiased across segment lengths, so missed speech arises from boundary "
  "imprecision rather than from dropped short utterances. On the joint side, TagSpeech "
  "[31] reports DER separately for overlapping and non-overlapping regions under oracle "
  "masks, exposing a trade-off invisible in the aggregate. Taherian and Wang [30] observe "
  "that missed speech and confusion errors are far more damaging to cpWER than false "
  "alarms, because a recognizer emits nothing on silence, and consequently tune their "
  "diarization threshold to tolerate false alarms in exchange for fewer misses — a direct, "
  "if narrow, instance of the propagation logic this paper generalises.")
P("Indic DiarBench itself reports a correlation between per-language overlap ratio and "
  "DER/cpWER for its best system, and observes that Dravidian near-field cpWER sits "
  "roughly five points above Indo-Aryan at comparable DER [1]. These are genuine findings "
  "and we do not claim them. They are, however, marginal relationships computed at the "
  "language level over eight systems, with overlap and speaker count varying together "
  "across languages.")

H("2.6 Research Gap Summary", 2)
TABLE("Table 1. Coverage of prior work along the five dimensions this study addresses. "
      "Y = addressed; P = partially addressed; — = not addressed.",
      ["Study / category", "DER decomp.", "ASR eval.", "Segment-level propagation",
       "Confound control", "Indic coverage"],
      [["Indic DiarBench [1]", "Y", "Y", "—", "—", "Y (22 langs)"],
       ["DISPLACE 2023/24 [19], [20]", "Y", "P (separate track)", "—", "—", "P (5–7 langs)"],
       ["Lanzendörfer et al. [12]", "Y", "—", "—", "P", "—"],
       ["SDBench [13]", "Y", "—", "—", "—", "—"],
       ["NOTSOFAR-1 [14]", "Y", "Y", "—", "—", "—"],
       ["TagSpeech [31]", "Y", "Y", "P (overlap regions)", "—", "—"],
       ["SSND [30]", "Y", "Y", "P (threshold tuning)", "—", "—"],
       ["DiarizationLM-style post-hoc", "—", "P", "—", "—", "—"],
       ["This work", "Y", "Y", "Y", "Y", "Y (22 langs)"]],
      bold_rows=(8,))
P("The row that defines the contribution is the third and fourth column taken together. "
  "Prior work either decomposes diarization error without a recognizer downstream, or "
  "evaluates both without linking individual failures, or observes a propagation effect "
  "incidentally in a region-wise breakdown. None estimates the independent contribution of "
  "each DER component to downstream error while controlling the factors that co-vary with "
  "it.")

# =========================================================================
H("3. Dataset and Experimental Setup")
H("3.1 Indic DiarBench Overview", 2)
P("All experiments use Indic DiarBench [1], released under CC-BY-4.0 on the Hugging Face "
  "Hub as sarvamai/indic-diarbench. We describe only the properties this study depends on; "
  "the dataset paper is the reference for collection and annotation protocol.")
P("The released layout differs from what the paper text implies, and we state it explicitly "
  "because two of our design decisions follow from it. The corpus ships as one Parquet "
  "configuration per language — 22 configurations, split test only, approximately 12.06 GB "
  "in total, with 16 kHz mono WAV audio embedded as blobs inside the Parquet rows. "
  "Per-language files range from 120 MB (Kashmiri) to 1.38 GB (Bengali). The schema is "
  "identical across all 22 configurations.")
TABLE("Table 2. Released record schema, identical across all 22 language configurations.",
      ["Field", "Type", "Role in this study"],
      [["sample_id", "string", "Unique across all 1,164 clips; the join key for every derived table"],
       ["recording_id", "string", "<language>_<nf|ff|itw>_<nnn>; grouping variable for all inference"],
       ["language", "string", "One of 22; grouping level"],
       ["dataset_type", "string", "Near field / Far field / In the wild; acoustic-condition factor"],
       ["annotated_transcript", "list<struct>", "speaker_id, transcript, start_time, end_time — the reference timeline and text"],
       ["num_speakers", "int32", "Speaker-count factor"],
       ["num_segments", "int32", "Turn density"],
       ["duration_seconds", "double", "Clip length; the UEM extent for DER scoring"],
       ["audio", "struct<bytes, path>", "16 kHz mono WAV, embedded"]])
P("Two consequences follow. First, no RTTM file ships. The reference speaker timeline must "
  "be reconstructed from annotated_transcript, and every DER, cpWER and WDER value in the "
  "study inherits any error in that reconstruction. This is why the study is gated on "
  "reproducing published overlap statistics before a single model is run (§6.1). Second, "
  "the metadata columns can be read without touching the audio blobs, because Parquet is "
  "columnar; the entire corpus audit is therefore performed over the network without "
  "downloading 12 GB.")
P("Two further properties of the released data affect scoring. Transcripts are "
  "native-script with Roman-script English inline, and carry annotator markup for "
  "non-speech events. Both must be handled in normalisation: stripping every bracketed "
  "span deletes real English words from the reference, precisely in the code-mixed regions "
  "this study is interested in, while retaining event tags inflates WER. Our normalisation "
  "resolves bracketed spans by tag vocabulary rather than by bracket type (§3.6).")

H("3.2 Corpus Composition and Language Distribution", 2)
P("The audit measures 1,164 clips drawn from 590 distinct source recordings, totalling "
  "107.7 hours: 781 near-field clips across all 22 languages, 173 far-field clips across "
  "8 languages, and 210 in-the-wild clips across 10 languages. Figure 2 gives the "
  "per-language composition by acoustic condition.")
FIGURE("fig02_dataset_distribution",
       "Figure 2. Corpus composition by language and acoustic condition. Clip counts are "
       "printed at the right of each bar. Twelve languages exist in near-field only, and "
       "condition availability is perfectly confounded with corpus size — which is why "
       "all cross-lingual analysis in this paper is restricted to near-field data.")
P("The distribution is severely unbalanced, and the imbalance is systematic rather than "
  "random. Ten languages hold between 3.1 and 12.6 hours and together account for 90.2 of "
  "the 107.7 hours; the remaining twelve exist in near-field only. Clip counts per language "
  "range from 20 (Kashmiri) to 104 (Bengali). Two consequences follow for the analysis "
  "design. Per-language estimates for the twelve small languages are wide, so "
  "language-family is the level at which claims are made and the full 22-language table is "
  "reported as Figure 9. And because condition availability is perfectly confounded with "
  "corpus size — every large language has all three conditions, every small one has only "
  "near-field — any cross-language comparison that pools conditions is comparing acoustic "
  "difficulty as much as linguistic difficulty. Cross-lingual analysis is therefore "
  "restricted to near-field data throughout.")

H("3.3 Recording Conditions", 2)
H("3.3.1 Near-Field", 3)
P("Recorded with one close-proximity microphone per participant in virtual sessions, with "
  "participants joining from separate locations. High signal-to-noise ratio and minimal "
  "reverberation; the difficulty here is conversational rather than acoustic — dense "
  "interjection, frequent overlap, and sessions deliberately composed with same-gender "
  "speakers to raise confusability [1]. Critically for our purposes, although the sessions "
  "were captured multi-channel, the released audio is a single-channel downmix. All "
  "systems receive the same mixed signal; no per-speaker channel information is available "
  "to any of them, which keeps the comparison fair and prevents an accidental oracle.")
H("3.3.2 Far-Field", 3)
P("Recorded with distant microphones, introducing reverberation, ambient noise and "
  "variable speaker-to-microphone distance. The expected signature is degraded voice "
  "activity detection and degraded embedding quality. Whether this manifests primarily as "
  "missed speech or as speaker confusion is an empirical question (RQ4), and one that the "
  "aggregate condition-wise DER of prior work cannot answer. Our answer, in §6.4, is that "
  "it manifests as confusion: far-field carries the highest speaker-confusion component in "
  "the corpus (12.22) despite having lower missed speech than near-field.")
H("3.3.3 In-the-Wild", 3)
P("Curated from publicly available video with sustained multi-speaker interaction. "
  "Uncontrolled acoustics, channel and codec variability, background music and applause, "
  "and heterogeneous microphone quality. Counter-intuitively, this subset has the lowest "
  "overlap in the corpus, because much of it is moderated or panel-format conversation "
  "with cleaner turn-taking. It is therefore the condition in which acoustic degradation "
  "and conversational density point in opposite directions — useful for separating the "
  "two, and in our results it records the lowest DER of the three conditions precisely "
  "because of it.")

H("3.4 Speaker and Conversation Characteristics", 2)
P("Speaker counts are binned a priori into 2, 3–4 and 5+ speakers per clip; the corpus "
  "mean is 3.97 speakers per clip, with a maximum of 9. Clip duration has median 201 s, "
  "mean 333 s, and range 3.8 s to 3,622 s; only 2% of clips are shorter than 60 s, which "
  "means per-clip WER is a reasonably stable quantity, though aggregates must still be "
  "duration-weighted rather than averaged over clips.")
P("The audit identified three clips (marathi_030, odia_011, sanskrit_004, all under 12 s) "
  "annotated with a single speaker, contradicting the dataset documentation's stated range "
  "of 2–9. These are excluded from all speaker-confusion analyses: a single-speaker clip "
  "cannot exhibit misattribution, and including it would dilute the confusion rate with "
  "structural zeros.")
P("A distinction that matters throughout, and which the dataset documentation blurs: the "
  "corpus has three nested units. There are 590 source recordings, 1,164 clips, and 98,537 "
  "reference segments. No clip is shorter than 3.8 s, but segments routinely are — 34.8% "
  "are under one second and 16.2% under half a second. These are backchannels, real "
  "annotations rather than artifacts, and §6.6 shows they are where the failures "
  "concentrate.")

H("3.5 Overlapping Speech Characteristics", 2)
P("The overlap ratio is computed per clip as the time with at least two distinct speakers "
  "active, divided by the time with at least one speaker active. The definition requires "
  "two decisions that the phrase 'overlapping speech over total speech' leaves open, and "
  "both change the result materially. First, same-speaker overlap — a speaker's own "
  "adjacent or slightly overlapping annotations — is an annotation artifact, not "
  "conversational overlap; we union each speaker's intervals before measuring depth, so it "
  "can never count. Second, the denominator can be either the wall-clock union of speech "
  "(each instant counted once) or the sum of per-speaker speaking time (overlap counted "
  "twice). These differ by several percentage points at corpus level. Rather than assume, "
  "we compute both and let the validation gate decide which the published figures used; "
  "§6.1 reports that the union denominator reproduces them and the sum denominator does "
  "not.")
P("Clips are binned by overlap intensity into <5%, 5–10%, 10–20% and >20%, with edges "
  "fixed before any results were examined. For segment-level analysis we additionally "
  "grade each reference segment by the fraction of its own duration that is overlapped "
  "(none / touch ≤10% / partial 10–50% / heavy >50%), because the binary any-overlap flag "
  "fires on 72.9% of segments and cannot distinguish a boundary touch from being talked "
  "over throughout.")

H("3.6 Code-Mixing Characteristics", 2)
P("Code-mixing is measured per clip with the Code-Mixing Index of Gambäck and Das [33], "
  "reduced to the two-language case of {native script, Latin script}. CMI is 0 for "
  "monolingual text and approaches 50 as the two scripts reach parity. Token script is "
  "assigned by the dominant Unicode block of its characters; a token in a third script is "
  "counted on the native side so that it cannot masquerade as English code-mixing. Clips "
  "are binned into none / low / moderate / high at fixed CMI edges of 0, 10 and 25. The "
  "corpus mean is 12.2.")
P("The audit found a second, independent code-mixing signal and then established that it "
  "cannot be used as the primary measure. Annotators in some teams wrapped spoken English "
  "words in square brackets to mark code-switching. Over six languages we counted 12 tag "
  "types in 7,930 occurrences against 434 non-tag types in 852 occurrences, of which 851 "
  "of 852 are Latin script. But the convention is not corpus-wide: only 71 of 1,164 clips "
  "use it, 831 of 957 marked spans are Tamil, and 865 of 957 are in-the-wild. It is a "
  "per-annotation-team artifact, not a corpus label. We therefore use the Unicode-script "
  "CMI as the primary measure and treat the bracket marks as a validation signal on the "
  "subset where both exist. The normalisation routine resolves each bracketed span by "
  "fuzzy-matching its content against a canonical tag vocabulary: recognised tags are "
  "deleted, unrecognised spans are unwrapped and their content retained as reference words.")
P("The annotation protocol specifies two transcript formats per session — a native-script "
  "form and a Romanised form — with both accepted during WER computation so that models are "
  "not penalised for output convention. The published schema has exactly one transcript "
  "field, which invites the conclusion that only one format was released. It is not the "
  "right conclusion: the field carries both, merged, as a parenthetical gloss in which the "
  "native-script word is immediately followed by its English original — टाइम(time), "
  "ஃபர்ஸ்ட்(First). Removing the parenthetical recovers the native-script format; keeping "
  "only its contents recovers the Romanised one.")
P("This matters for scoring, because a parenthesis is not a bracket. Our normaliser, and "
  "evidently the reference implementation behind the published table, treats the "
  "parentheses as ordinary punctuation and drops them, leaving the gloss as a second "
  "reference token that no recognizer ever emits. Across the corpus these glosses are "
  "12.29% of all reference tokens, and they are scored wrong exactly 100.00% of the time in "
  "all 22 languages — an exactness that is itself the diagnostic, since no acoustic error "
  "rate is ever exactly one. Kashmiri, whose transcripts use no glosses, is unaffected and "
  "serves as the control. Section 9 quantifies the consequence and explains why the raw "
  "field remains the primary scoring target here.")

H("3.7 Systems Under Analysis", 2)
P("This is a diagnostic study, so the system under analysis is a fixed instrument, not a "
  "contribution. It is frozen after validation and never re-tuned to improve a downstream "
  "number; doing so would make the propagation estimates a function of the tuning rather "
  "than of the phenomenon. Four systems are used, for four distinct purposes.")
LEAD("Primary baseline (frozen).",
     "A modular cascade: pyannote/speaker-diarization-3.1 [3], [4] for diarization, and "
     "ai4bharat/indic-conformer-600m-multilingual for recognition — the only openly "
     "available model covering all 22 scheduled languages. Word-level timestamps come from "
     "the greedy CTC path over the recognizer's own emissions rather than an external "
     "aligner, so no second model's errors enter the timings. Every headline number comes "
     "from this system. The cascade architecture is chosen deliberately: it is the "
     "architecture in which component-level propagation is directly observable, since the "
     "diarization output physically determines what audio the recognizer receives.")
LEAD("Oracle-diarization intervention.",
     "Identical to the primary baseline except that the diarizer is replaced by the "
     "reference speaker timeline. Same recognizer, same audio, same scoring, same "
     "normalisation. The difference between the two systems is therefore the causal "
     "contribution of diarization error rather than an association with it, and this is "
     "the system that carries §6.5. It proved to serve a second purpose we did not "
     "anticipate: because a reference-identical hypothesis must score perfectly, any "
     "stratum in which it does not is a defect in the analysis code. It caught three.")
LEAD("Robustness system.",
     "WhisperX [42] — Whisper large-v3 [22] with the same frozen pyannote diarizer and "
     "wav2vec2-based [44] forced alignment. Its purpose is narrow and stated in advance: "
     "to establish that the qualitative propagation conclusions survive a change of "
     "recognizer. It is never pooled into headline numbers. Its usable coverage is far "
     "narrower than planned — two languages, not the thirteen initially scoped — for "
     "reasons documented in §6.9.")
LEAD("External validation.",
     "Rather than build a joint diarization+ASR system for gate calibration, we scored the "
     "output of a system that already appears in the published table. Sarvam's commercial "
     "API was run over matched samples of Hindi and Tamil and scored with our pipeline, so "
     "that our reference construction, normalisation, speaker permutation and cpWER "
     "implementation could be checked against a published per-language cell (§6.2).")
LEAD("Scoring configuration.",
     "DER is computed with no forgiveness collar and overlapping speech included, matching "
     "the benchmark paper's protocol, and both parameters are set explicitly rather than "
     "left to library defaults — the pyannote default collar is not zero, and a silent "
     "default would shift every number by several points. The scored region is set to the "
     "full clip extent. Without an explicit UEM, pyannote approximates the scored region "
     "as the union of reference and hypothesis extents, which lets a system escape "
     "false-alarm penalties for speech it invents outside the reference span and makes the "
     "denominator depend on the hypothesis. All systems receive identical single-channel "
     "mixed audio.")
print("built: sections 2-3")
