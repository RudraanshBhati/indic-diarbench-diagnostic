"""Rebuild the manuscript as a RESULTS paper with figures embedded.

The existing draft was written at Stage 0 and pre-registers analyses that have
since been executed. This regenerates it with the measured results, the figures,
and the corrections that the completed work forces.
"""
from pathlib import Path
import docx
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

ROOT = Path(r"C:\NLP\indic-diarbench-diagnostic")
FIG = ROOT / "reports" / "figures"
OUT = ROOT / "Beyond_Benchmark_Scores_Diarization_ASR_Error_Propagation.docx"

doc = Document()

# ---------- styles ----------
st = doc.styles["Normal"]
st.font.name = "Calibri"
st.font.size = Pt(10.5)
st.paragraph_format.space_after = Pt(6)
st.paragraph_format.line_spacing = 1.15

for name, size, bold in (("Heading 1", 15, True), ("Heading 2", 12.5, True),
                         ("Heading 3", 11, True)):
    s = doc.styles[name]
    s.font.name = "Calibri"
    s.font.size = Pt(size)
    s.font.bold = bold
    s.font.color.rgb = RGBColor(0x1A, 0x1A, 0x1A)


def H(text, level=1):
    doc.add_heading(text, level=level)


def P(text, italic=False, size=None):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.italic = italic
    if size:
        r.font.size = Pt(size)
    return p


def BULLET(text):
    return doc.add_paragraph(text, style="List Bullet")


def LEAD(label, text):
    """Paragraph whose first phrase is bold — used for named findings."""
    p = doc.add_paragraph()
    p.add_run(label).bold = True
    p.add_run(" " + text)
    return p


def CAPTION(text):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.italic = True
    r.font.size = Pt(9)
    p.paragraph_format.space_after = Pt(12)
    return p


def FIGURE(name, caption, width=6.3):
    path = FIG / f"{name}.png"
    if not path.exists():
        P(f"[missing figure: {name}]")
        return
    doc.add_picture(str(path), width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    CAPTION(caption)


def TABLE(caption, header, rows, widths=None, bold_rows=()):
    CAPTION(caption)
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Light Grid Accent 1"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = t.rows[0].cells
    for i, h in enumerate(header):
        hdr[i].text = ""
        run = hdr[i].paragraphs[0].add_run(str(h))
        run.bold = True
        run.font.size = Pt(9)
    for ri, row in enumerate(rows):
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            run = cells[i].paragraphs[0].add_run(str(v))
            run.font.size = Pt(9)
            if ri in bold_rows:
                run.bold = True
    doc.add_paragraph()
    return t


# =========================================================================
# TITLE
# =========================================================================
title = doc.add_heading(
    "Beyond Benchmark Scores: A Diagnostic Framework for Analyzing "
    "Diarization-to-ASR Error Propagation across Indian Languages", level=0)
P("Rudraansh Bhati")
P("Indic DiarBench Diagnostic Study")
P("Code, analysis pipeline and pre-registered constants: "
  "https://github.com/RudraanshBhati/indic-diarbench-diagnostic")

# =========================================================================
H("Abstract")
P("Speaker-attributed automatic speech recognition in real deployments is a cascade: "
  "a diarization module decides who spoke when, and a recognizer decides what was said "
  "inside each hypothesised segment. Benchmarks for this task, including the recently "
  "released Indic DiarBench covering all 22 scheduled languages of India, report "
  "duration-weighted aggregates of Diarization Error Rate (DER), concatenated "
  "minimum-permutation Word Error Rate (cpWER) and Word Diarization Error Rate (WDER) "
  "over a handful of complete systems. Such aggregates establish that the problem is "
  "hard; they do not establish which diarization failure becomes which downstream "
  "failure, nor which recording conditions amplify the conversion. This paper presents "
  "and executes a diagnostic framework that operates two levels below the published "
  "leaderboard. We decompose DER into missed speech, false alarm and speaker confusion; "
  "align all 98,537 reference speech segments to hypothesis speakers under a single "
  "global speaker permutation; classify each into a four-way taxonomy separating "
  "recognition failures from attribution failures and from compounded ones; and "
  "quantify propagation with regression that controls overlap, speaker count, acoustic "
  "condition and language simultaneously, with intervals clustered on source recording. "
  "Over the full 1,164-clip, 107.7-hour corpus we find that diarization error predicts "
  "attribution error strongly (r = +0.755) and recognition error weakly (r = +0.413), a "
  "difference of +0.472 [95% CI +0.408, +0.543]; that speaker confusion dominates "
  "propagation by roughly twentyfold over missed speech and false alarm, while the same "
  "model on speaker-agnostic WER inverts that ranking; and that a controlled "
  "oracle-diarization intervention on identical audio and recognizer attributes +8.73 pp "
  "of WDER but only +0.64 pp of WER, the latter interval including zero. Three further "
  "results concern measurement itself. Compound failures, in which diarization and "
  "recognition fail on the same segment, account for 41.2% of segments by count but only "
  "15.1% by duration, because failures concentrate on short utterances that "
  "duration-weighted reporting — the field's standard — systematically discounts. "
  "WDER carries a non-constant measurement floor: a hypothesis bit-identical to the "
  "reference scores 5.44 rather than 0, and the residue scales with segment density and "
  "overlap, so any cross-system WDER comparison between differently segmenting systems "
  "is confounded. And the released reference merges the corpus's two annotation formats "
  "into a single field as a parenthetical gloss, so 12.29% of reference tokens are charged "
  "against every system as an unavoidable error — inflating the published WER-family "
  "figures for this corpus, ours included, while leaving every attribution result intact. "
  "Bin edges, thresholds and hypotheses were fixed in version control "
  "before the corresponding inference was run.")

P("Index Terms: speaker diarization, speaker-attributed ASR, error propagation, error "
  "analysis, Indian languages, code-mixing, overlapping speech, mixed-effects models",
  italic=True)

# =========================================================================
H("1. Introduction")
H("1.1 Background and Motivation", 2)
P("Speaker diarization answers who spoke when: it partitions a recording into "
  "time-stamped, speaker-labelled regions without prior knowledge of the participants "
  "[41], [2]. Automatic speech recognition answers what was spoken. Neither question is "
  "useful on its own for conversational audio. A meeting transcript that lists the right "
  "words in the right order but attributes them to the wrong participant is, for most "
  "practical purposes, wrong; an action item assigned to the wrong person and a decision "
  "credited to the wrong stakeholder are not minor formatting defects. The task that "
  "matters in deployment is therefore speaker-attributed ASR, which answers who spoke "
  "what, and when.")
P("In production systems this task is almost always realised as a cascade. Voice activity "
  "detection produces speech regions; a speaker embedding extractor and a clustering or "
  "end-to-end diarizer produce speaker-labelled segments; an ASR model transcribes each "
  "segment; and the two outputs are fused into a speaker-attributed transcript. The "
  "architecture is modular and each component is independently improvable, which is "
  "exactly why it is popular — and exactly why it fails in ways that no single component "
  "metric captures. A segment boundary placed 300 ms late truncates a word. A speaker "
  "turn merged with its neighbour hands the recognizer two voices where it expects one. "
  "A short backchannel that the diarizer never detects is a word the recognizer is never "
  "given the chance to get right. Errors do not stay where they are made.")
P("Indian conversational speech is a demanding setting in which to study this. India "
  "recognises 22 scheduled languages spanning four language families — Indo-Aryan, "
  "Dravidian, Sino-Tibetan and Austroasiatic — with distinct phonologies, distinct "
  "scripts and radically unequal quantities of annotated speech. Conversations routinely "
  "code-mix with English at the token level, so a single utterance may carry two writing "
  "systems and two phonotactic systems. Turn-taking in multi-party Indian conversation is "
  "dense: the corpus studied here averages 12.8% overlapping speech, with several "
  "languages above 24%. And deployment conditions range from close-talking microphones "
  "in structured meetings to distant microphones in reverberant rooms to entirely "
  "uncontrolled in-the-wild recordings. Each of these factors has a plausible, and "
  "different, effect on the diarization–ASR interface, and they co-occur.")
P("Large-scale data collection has begun to close the resource gap for single-speaker "
  "Indian-language ASR [21], [38]. Multi-speaker conversational evaluation lagged until "
  "the DISPLACE challenges [19], [20] and, more recently, Indic DiarBench [1], which "
  "released approximately 108 hours of human-corrected, speaker-attributed conversational "
  "speech across all 22 scheduled languages and benchmarked eight commercial and "
  "multimodal systems on joint diarization and ASR. That benchmark makes the aggregate "
  "difficulty of the task quantitatively clear. What it does not do — and does not claim "
  "to do — is explain the mechanism.")

H("1.2 Problem Statement", 2)
P("Benchmark papers in this area, Indic DiarBench included, report duration-weighted "
  "aggregate DER (usually with its three-way decomposition), cpWER and WDER per system, "
  "and per-language heatmaps of the latter two. These numbers rank systems. They do not "
  "answer the question a system builder actually has, which is: given that my DER is 23%, "
  "which of my three error components is costing me downstream, and under which "
  "conditions?")
P("The gap is not rhetorical. Two systems with near-identical DER can have entirely "
  "different downstream profiles, because DER weights missed speech, false alarms and "
  "speaker confusion equally in time while the recognizer does not. Missed speech deletes "
  "words outright. False alarms cost DER but frequently cost cpWER nothing at all, "
  "because a recognizer given a silent region emits nothing. Speaker confusion leaves "
  "every word intact and moves it to the wrong column. Aggregating these into one rate "
  "discards precisely the distinction a designer needs.")
P("The published benchmark supplies a striking demonstration of this in its own results, "
  "which we take as our point of departure. Of the eight systems it evaluates, Gemini 3 "
  "Pro records by far the worst DER (74.0%) while simultaneously recording the joint-best "
  "WDER (33.0%) [1]. A system whose speaker timeline is broken can still attribute the "
  "words it does recognise almost as well as the best-scoring pipeline. DER, in that "
  "instance, is not merely a noisy predictor of downstream quality; it inverts the "
  "ordering. Any claim that diarization quality determines speaker-attributed recognition "
  "quality has to survive that counterexample, and the only way to test it is below the "
  "aggregate.")

H("1.3 Research Gap", 2)
P("We identify five specific gaps in the current literature on multilingual conversational "
  "speech, all addressable with the corpus and metrics that already exist.")
LEAD("No segment-level analysis.",
     "Published diarization–ASR evaluation is conducted at the level of the system, "
     "aggregated over a corpus. Neither Indic DiarBench nor the comparative diarization "
     "benchmarks [12], [13] release or analyse a per-reference-segment record linking a "
     "diarization outcome to a recognition outcome. With n = 8 systems, no regression of "
     "downstream error on error components is statistically possible; with n = 1,164 "
     "clips or n = 98,537 segments, it is.")
LEAD("No ranking of DER components by downstream impact.",
     "DER decomposition into missed speech, false alarm and speaker confusion is standard "
     "and is reported by the benchmark. Relating those components to WDER and cpWER is "
     "not. The prevailing intuition — that speaker confusion is the component that "
     "matters for attribution — is untested and, given that false alarms are structurally "
     "invisible to cpWER, non-obvious.")
LEAD("Uncontrolled confounds in condition-wise analysis.",
     "Existing analyses treat overlap ratio, speaker count, acoustic condition and "
     "language resource level as separate axes of difficulty and report marginal "
     "relationships along each. We show in §6.4 that overlap and speaker count are "
     "strongly correlated in this corpus, which means marginal analysis cannot attribute "
     "an effect to either.")
LEAD("Cascaded pipelines are excluded from the reference benchmark.",
     "Indic DiarBench restricts evaluation to systems that emit joint ASR and diarization "
     "output, explicitly excluding diarization-only models such as pyannote [1], [3]. The "
     "modular cascade — which is what most practitioners deploy and the only architecture "
     "in which component-level propagation is directly observable — has therefore not "
     "been characterised on this corpus at all.")
LEAD("Code-mixing is asserted but never quantified.",
     "Code-mixing appears in the benchmark's title, abstract and annotation protocol as a "
     "defining property of the data. No study relates a measured code-mixing quantity to "
     "any error metric.")

H("1.4 Research Questions", 2)
P("The study is organised around six research questions. Each maps to exactly one results "
  "subsection, and each had a hypothesis and analysis specified in version control before "
  "the corresponding inference was run.")
for q in [
    "RQ1. How strongly are diarization errors associated with speaker-attributed ASR "
    "errors, and is that association stronger for speaker-sensitive metrics (WDER, cpWER) "
    "than for speaker-agnostic WER?",
    "RQ2. Which DER component — missed speech, false alarm, or speaker confusion — has "
    "the largest independent effect on WDER and cpWER?",
    "RQ3. Does overlapping speech amplify the propagation of diarization error into "
    "recognition error, over and above its direct effect on both?",
    "RQ4. Does the propagation pattern differ across near-field, far-field and "
    "in-the-wild recordings, and can differences be attributed to specific components?",
    "RQ5. How do language, language family and code-mixing intensity condition the "
    "propagation, once acoustic condition and speaker count are held fixed?",
    "RQ6. Does increasing speaker count amplify propagation, and is the growth linear or "
    "super-linear?",
]:
    BULLET(q)

H("1.5 Major Contributions", 2)
P("This paper makes five contributions.")
LEAD("A segment-level diagnostic framework, executed over the full corpus (§4, §6).",
     "All 98,537 reference segments are aligned to a hypothesis speaker under the single "
     "global permutation used by cpWER, then classified into a four-way taxonomy (E1–E4) "
     "separating successful segments, recognition-only failures, attribution-only "
     "failures and compound failures. This representation, and not a new recognition "
     "architecture, is the object of the paper.")
LEAD("An identification strategy that separates the DER components from the conditions "
     "they co-occur with (§4.5, §4.6, §6.3).",
     "Downstream error is regressed on the three DER components jointly — never on "
     "components and DER together, which is singular by construction — with standard "
     "errors clustered on source recording, and DER × overlap and DER × condition "
     "interactions tested explicitly.")
LEAD("A controlled intervention that converts association into effect (§6.5).",
     "An oracle-diarization system receives the reference speaker timeline and is "
     "otherwise identical — same recognizer, same audio, same scoring. The difference "
     "from the primary baseline is the causal contribution of diarization error, and it "
     "shows that diarization costs WDER 8.73 pp while its effect on WER is "
     "indistinguishable from zero.")
LEAD("Three findings about measurement practice itself (§6.6–6.8).",
     "First, duration-weighted reporting — used throughout the reference benchmark and "
     "the wider literature — systematically discounts the short utterances where failures "
     "concentrate, making the compound-failure rate appear roughly a third of its "
     "by-count value. That duration weighting obscures short-segment errors is known for "
     "diarization metrics [46]; what is new here is that it governs the downstream "
     "speaker-attributed failure taxonomy in the same way. Second, WDER has a non-zero "
     "measurement floor that scales with "
     "segment density and overlap, which confounds cross-system WDER comparison between "
     "differently segmenting systems. Third, the released reference merges the "
     "corpus's two annotation formats into one field as a parenthetical gloss, so 12.29% "
     "of reference tokens are scored against every system as an error it cannot avoid; "
     "this inflates the published WER-family figures for this corpus, ours included, "
     "without touching any speaker-attribution result.")
LEAD("A validated corpus audit and parsing gate over all 22 languages (§6.1).",
     "Reference speaker timelines are reconstructed from the released annotation records "
     "— the corpus ships no RTTM — and validated by requiring that our per-language "
     "overlap ratios reproduce the published values, which they do to a mean absolute "
     "error of 0.20 pp. The audit additionally recovers structural properties the dataset "
     "documentation does not state and resolves an apparent inconsistency in the "
     "benchmark paper's reported statistics.")

FIGURE("fig01_framework",
       "Figure 1. The diagnostic pipeline. The single global speaker permutation, "
       "computed once per clip, is the pivot: it is what makes the diarization outcome "
       "and the recognition outcome commensurable at segment level.")
print("built: front matter")

