"""§7 — qualitative error cases, selected mechanically rather than by eye.

    uv run python scripts/case_studies.py
    uv run python scripts/case_studies.py --export-audio     # also pull the WAVs

Writes `reports/case_studies.md`: one case per failure mechanism, each with the
reference and hypothesis laid side by side and the neighbouring segments for
context.

**Why the selection rule matters.** Qualitative cases are where a paper is most
easily, and least visibly, cherry-picked: any corpus of 98,537 segments contains
a vivid example of anything you care to claim. So every case here is chosen by a
filter fixed in this file *before* looking at candidates, and from the matches the
**median** one is taken — median by segment duration among candidates, so the case
is typical of its class rather than its most extreme member. The filter and the
candidate count are printed with each case, so a reader can see how common the
mechanism is and re-derive the same choice.

The mechanisms are the ones the quantitative analysis actually found, not a
generic list: they exist to show *what the numbers look like as speech*.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd  # noqa: E402

from constants import DATA_DIR  # noqa: E402

REPORTS = Path(__file__).resolve().parent.parent / "reports"
CONTEXT_SEGMENTS = 3  # neighbours shown either side of the focus segment


# --------------------------------------------------------------------------- #
# The mechanisms. Each filter is fixed here, before any candidate is inspected.
# --------------------------------------------------------------------------- #

def _mechanisms() -> list[dict]:
    return [
        dict(
            key="E1_success",
            title="A clean segment (E1) — for contrast",
            why="Establishes what success looks like: right speaker, right words. "
                "9.7% of classified segments.",
            filt=lambda d: d[(d.error_class == "E1") & (d.n_ref_words >= 8)
                             & (d.overlap_stratum == "none")],
        ),
        dict(
            key="E3_attribution",
            title="Pure attribution error (E3) — the textbook propagation case",
            why="The failure everyone imagines: the words are recognised correctly "
                "and land on the wrong speaker. Only 2.1% of segments — the "
                "quantitative finding is that this clean case is *rare*.",
            filt=lambda d: d[(d.error_class == "E3") & (d.n_ref_words >= 5)
                             & (d.seg_wer <= 0.15)],
        ),
        dict(
            key="E4_heavy_overlap",
            title="Compound failure under heavy overlap (E4) — the dominant mode",
            why="42.9% of segments. Both halves fail together because the same "
                "condition breaks both. Speaker-correctness in this stratum is "
                "28%, against 99.8% with perfect diarization.",
            filt=lambda d: d[(d.error_class == "E4") & (d.overlap_stratum == "heavy")
                             & (d.n_ref_words >= 5)],
        ),
        dict(
            key="missed_speaker",
            title="A speaker the system never found",
            why="The baseline hypothesises 3.24 speakers where the reference has "
                "3.90, and under-detects on 41.4% of clips. When a speaker is "
                "missed, their words are attributed to whoever the system did find.",
            filt=lambda d: d[(d.expected_hyp_speaker.isna()) & (d.n_ref_words >= 5)],
        ),
        dict(
            key="backchannel",
            title="A lost backchannel — where the errors actually live",
            why="34.8% of reference utterances are under one second. E4 runs 72% on "
                "one-word segments against 12% on ten-word ones, and "
                "duration-weighted reporting makes this stratum nearly invisible.",
            filt=lambda d: d[(d.length_bin == "1") & (d.error_class == "E4")
                             & (d.duration <= 1.0)],
        ),
        dict(
            key="boundary_slip",
            title="Words migrating across a turn boundary",
            why="The mechanism behind the WDER measurement floor: hypothesis words "
                "land inside the neighbouring speaker's segment. It is why oracle "
                "diarization still scores WDER 5.44 rather than 0.",
            filt=lambda d: d[(d.speaker_correct) & (d.n_ref_words >= 5)
                             & (d.n_hyp_words >= 3)
                             & (d.hyp_covered_fraction >= 0.95)
                             & (d.seg_wer.between(0.35, 0.75))],
        ),
        dict(
            key="code_mixed",
            title="A heavily code-mixed segment",
            why="Code-mixing is in the corpus title and its curation pipeline but "
                "was never quantified. Corpus CMI is 12.2; these are the segments "
                "where English and the native script interleave.",
            filt=lambda d: d[(d.cmi_bin == "high") & (d.n_ref_words >= 6)
                             & (d.error_class.isin(["E2", "E4"]))],
        ),
        dict(
            key="clean_but_wrong",
            title="No overlap, no excuse — attribution failing on clean speech",
            why="Speaker-correctness is 75% even with *no* overlapping speech, so "
                "overlap is not the only cause. These are clustering errors: two "
                "voices judged to be one person, or one judged to be two.",
            filt=lambda d: d[(~d.speaker_correct) & (d.overlap_stratum == "none")
                             & (d.n_ref_words >= 8) & (d.seg_wer <= 0.5)],
        ),
    ]


def _median_case(cands: pd.DataFrame) -> pd.Series:
    """The most typical candidate: closest to the median segment duration.

    Deliberately not the worst or most vivid one. Extremes are unrepresentative
    and are exactly what makes qualitative sections untrustworthy.
    """
    target = cands.duration.median()
    return cands.iloc[(cands.duration - target).abs().argsort().iloc[0]]


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #

def _fmt_segment(r: pd.Series, focus: bool) -> str:
    mark = "**>>**" if focus else "  "
    ok = "ok" if r.speaker_correct else "WRONG"
    cls = r.error_class if isinstance(r.error_class, str) else "-"
    return (f"| {mark} | {r.start_time:7.2f}–{r.end_time:7.2f} | {r.ref_speaker} "
            f"| {r.hyp_speaker if isinstance(r.hyp_speaker, str) else '(none)'} "
            f"| {ok} | {cls} |\n"
            f"| | ref | {_esc(r.ref_text)} | | | |\n"
            f"| | hyp | {_esc(r.hyp_text)} | | | |\n")


def _esc(text) -> str:
    if not isinstance(text, str):
        return ""
    return text.replace("|", "\\|").replace("\n", " ").strip() or "*(empty)*"


def render(seg: pd.DataFrame, scores: pd.DataFrame) -> str:
    out = ["# §7 Qualitative error cases\n",
           "Each case is selected by a filter fixed in `scripts/case_studies.py` "
           "before any candidate was inspected; from the matches, the one closest "
           "to the **median segment duration** is taken, so the case is typical of "
           "its class rather than its most extreme member. Candidate counts are "
           "given so the reader can see how common each mechanism is.\n",
           f"Drawn from {len(seg):,} reference segments "
           f"({seg.sample_id.nunique():,} clips, system=baseline).\n"]

    by_clip = {sid: g.sort_values("seg_idx") for sid, g in seg.groupby("sample_id")}
    sc = scores.set_index("sample_id")

    for i, mech in enumerate(_mechanisms(), start=1):
        cands = mech["filt"](seg)
        out.append(f"\n---\n\n## Case {i}. {mech['title']}\n")
        out.append(f"*{mech['why']}*\n")
        if not len(cands):
            out.append("\n**No segment matched this filter.** That is itself a "
                       "result: the mechanism does not occur in this corpus.\n")
            continue

        row = _median_case(cands)
        clip = by_clip[row.sample_id]
        s = sc.loc[row.sample_id] if row.sample_id in sc.index else None

        out.append(f"\n**{len(cands):,} segments match** "
                   f"({100*len(cands)/len(seg):.2f}% of the corpus). "
                   f"Median-duration match shown.\n")
        out.append(f"\n- clip `{row.sample_id}` · recording `{row.recording_id}` "
                   f"· {row.language} · {row.dataset_type}\n"
                   f"- segment {int(row.seg_idx)} of {len(clip)}, "
                   f"{row.duration:.2f} s, {int(row.n_ref_words)} reference words\n"
                   f"- overlap on this segment: {100*row.overlap_fraction:.0f}% "
                   f"({row.overlap_stratum}); clip overlap {100*row.overlap_ratio:.1f}%\n"
                   f"- speakers: {int(row.num_speakers)} in reference"
                   + (f", {int(s.n_hyp_speakers_diar)} hypothesised" if s is not None else "")
                   + "\n")
        if s is not None:
            out.append(f"- clip scores: DER {100*s.der:.1f} "
                       f"(miss {100*s.miss:.1f} / FA {100*s.false_alarm:.1f} / "
                       f"conf {100*s.confusion:.1f}), cpWER {100*s.cpwer:.1f}, "
                       f"WDER {100*s.wder:.1f}\n")
        out.append(f"- this segment: seg_wer {row.seg_wer:.2f}, "
                   f"speaker {'correct' if row.speaker_correct else 'WRONG'} "
                   f"(expected `{row.expected_hyp_speaker}`, "
                   f"got `{row.hyp_speaker}`), class **{row.error_class}**\n")

        lo = max(0, int(row.seg_idx) - CONTEXT_SEGMENTS)
        hi = int(row.seg_idx) + CONTEXT_SEGMENTS + 1
        window = clip[(clip.seg_idx >= lo) & (clip.seg_idx < hi)]
        out.append("\n| | time / text | ref spk | hyp spk | attribution | class |\n")
        out.append("|---|---|---|---|---|---|\n")
        for _, r in window.iterrows():
            out.append(_fmt_segment(r, focus=int(r.seg_idx) == int(row.seg_idx)))

        out.append(f"\n<sub>Reproduce: `uv run python scripts/export_clip.py "
                   f"--sample-id {row.sample_id} --system baseline`</sub>\n")

    return "".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", default="baseline")
    ap.add_argument("--export-audio", action="store_true",
                    help="also write the selected clips' WAVs via export_clip.py")
    args = ap.parse_args()

    seg_path = (DATA_DIR / "segment_alignment.parquet" if args.system == "baseline"
                else DATA_DIR / f"segment_alignment_{args.system}.parquet")
    seg = pd.read_parquet(seg_path)
    scores = pd.read_parquet(DATA_DIR / "clip_scores.parquet")

    REPORTS.mkdir(parents=True, exist_ok=True)
    out = REPORTS / "case_studies.md"
    out.write_text(render(seg, scores), encoding="utf-8")
    print(f"wrote {out}")

    for mech in _mechanisms():
        cands = mech["filt"](seg)
        if len(cands):
            row = _median_case(cands)
            print(f"  {mech['key']:18s} {len(cands):6,d} candidates  -> "
                  f"{row.sample_id} seg {int(row.seg_idx)}")
        else:
            print(f"  {mech['key']:18s}      0 candidates  -> none")

    if args.export_audio:
        import subprocess
        seen = set()
        for mech in _mechanisms():
            cands = mech["filt"](seg)
            if not len(cands):
                continue
            sid = _median_case(cands).sample_id
            if sid in seen:
                continue
            seen.add(sid)
            subprocess.run([sys.executable, str(Path(__file__).parent / "export_clip.py"),
                            "--sample-id", sid, "--system", args.system], check=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
