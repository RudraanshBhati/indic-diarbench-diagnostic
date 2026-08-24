"""Stage 1 scoring — hypotheses -> `data/clip_scores.parquet`, plus the gate (§5, §6.1).

Reads what `run_inference.py` stored and scores it. Kept separate from inference
so a scoring change costs seconds, not another pass over the GPU.

Every corpus aggregate here is **pooled** — total errors over total reference
units — never a mean of per-clip rates, which would over-weight short clips. The
published Table 3 is duration-weighted, so this is what makes the two comparable.

  uv run python scripts/score_stage1.py --system baseline
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from constants import DATA_DIR  # noqa: E402
from data import iter_clips  # noqa: E402
from rttm import Segment, segments_from_record  # noqa: E402
from score import Word, score_clip  # noqa: E402

HYP_DIR = DATA_DIR / "hyp"

# Benchmark paper Table 3 — the eight published systems. A cascade has no
# directly comparable row (their §4 excluded diarization-only models), so the
# check is that we land inside the spread these eight span.
PUBLISHED = {
    "Sarvam":        dict(der=16.0, cpwer=38.8, wder=33.1),
    "AWS":           dict(der=23.5, cpwer=43.7, wder=34.3),
    "Deepgram":      dict(der=32.0, cpwer=63.2, wder=39.3),
    "Azure":         dict(der=34.8, cpwer=60.8, wder=39.5),
    "ElevenLabs":    dict(der=35.0, cpwer=58.3, wder=40.7),
    "AssemblyAI":    dict(der=40.5, cpwer=88.6, wder=43.7),
    "GPT-4o":        dict(der=36.2, cpwer=83.1, wder=40.4),
    "Gemini 3 Pro":  dict(der=74.0, cpwer=58.9, wder=33.0),
}


def load_hypotheses(system: str, languages: list[str] | None) -> pd.DataFrame:
    root = HYP_DIR / system
    if not root.is_dir():
        raise FileNotFoundError(f"no hypotheses at {root} — run scripts/run_inference.py")
    files = sorted(root.glob("*.parquet"))
    if languages:
        wanted = {L.lower() for L in languages}
        files = [f for f in files if f.stem.lower() in wanted]
    if not files:
        raise FileNotFoundError(f"no matching hypothesis files under {root}")
    return pd.concat([pq.read_table(f).to_pandas() for f in files], ignore_index=True)


def load_references(languages: list[str]) -> dict[str, list[Segment]]:
    refs: dict[str, list[Segment]] = {}
    for lang in languages:
        for rec in iter_clips(lang, with_audio=False):
            refs[rec["sample_id"]] = segments_from_record(rec)
    return refs


def score_all(hyp_df: pd.DataFrame, refs: dict[str, list[Segment]]) -> pd.DataFrame:
    rows = []
    for rec in hyp_df.to_dict("records"):
        sid = rec["sample_id"]
        ref = refs.get(sid)
        if ref is None:
            print(f"  WARNING: no reference for {sid}, skipped")
            continue

        hyp = [Segment(s["speaker"], s["start"], s["end"], s["text"] or "")
               for s in rec["hyp_segments"]]
        words = [Word(w["text"], w["speaker"], w["start"], w["end"])
                 for w in rec["hyp_words"]]

        s = score_clip(ref, hyp, hyp_words=words or None,
                       duration=rec["duration_seconds"]).flat()
        s.update({
            "sample_id": sid,
            "recording_id": rec["recording_id"],
            "language": rec["language"],
            "dataset_type": rec["dataset_type"],
            "system": rec["system"],
            "duration_seconds": rec["duration_seconds"],
            "n_hyp_speakers_diar": rec["n_hyp_speakers"],
            "word_time_source": rec["word_time_source"],
        })
        rows.append(s)
    return pd.DataFrame(rows)


def pooled(df: pd.DataFrame) -> dict[str, float]:
    """Corpus aggregates, pooled over reference units (not means of rates)."""
    ref_sec = df.total_ref_sec.sum()
    miss, fa, conf = df.miss_sec.sum(), df.false_alarm_sec.sum(), df.confusion_sec.sum()
    out = {
        "der": 100 * (miss + fa + conf) / ref_sec if ref_sec else 0.0,
        "miss": 100 * miss / ref_sec if ref_sec else 0.0,
        "false_alarm": 100 * fa / ref_sec if ref_sec else 0.0,
        "confusion": 100 * conf / ref_sec if ref_sec else 0.0,
    }
    words = df.n_ref_words.sum()
    out["wer"] = 100 * (df.n_sub.sum() + df.n_del.sum() + df.n_ins.sum()) / words if words else 0.0
    cp_len = df.cp_length.sum()
    out["cpwer"] = 100 * df.cp_errors.sum() / cp_len if cp_len else 0.0
    scored = df.n_scored_words.sum()
    out["wder"] = 100 * df.n_wrong_spk_words.sum() / scored if scored else 0.0
    return out


def stage1_gate(agg: dict[str, float], n_langs: int, full_corpus: bool) -> tuple[bool, str]:
    """Do the aggregates land inside the spread the eight published systems span?"""
    lines = []
    ok = True
    for metric in ("der", "cpwer", "wder"):
        vals = [v[metric] for v in PUBLISHED.values()]
        lo, hi = min(vals), max(vals)
        ours = agg[metric]
        inside = lo <= ours <= hi
        ok &= inside
        where = "inside" if inside else ("BELOW" if ours < lo else "ABOVE")
        lines.append(f"  {metric.upper():6s} ours={ours:6.2f}  published span [{lo:.1f}, {hi:.1f}]  {where}")

    note = []
    if not full_corpus:
        note.append(
            f"  NOT COMPARABLE YET: {n_langs}/22 languages scored. The published\n"
            "  figures are duration-weighted over the whole corpus; this is a\n"
            "  smoke check, not the gate."
        )
    if agg["wder"] < min(v["wder"] for v in PUBLISHED.values()):
        note.append(
            "  WDER below the published minimum is expected for a cascade and is\n"
            "  not on its own a failure: ASR runs per diarization turn, so every\n"
            "  word inherits a speaker by construction. The published eight are all\n"
            "  joint systems, which must attribute words themselves."
        )
    if agg["cpwer"] > max(v["cpwer"] for v in PUBLISHED.values()):
        note.append(
            "  cpWER above the published maximum: check normalization first, but\n"
            "  note we score against native-script references only, while their §3.2\n"
            "  accepted native OR Romanized (docs/paper_reconciliation.md)."
        )
    return ok, "\n".join(lines + note)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", default="baseline")
    ap.add_argument("--languages", nargs="+", metavar="LANG")
    ap.add_argument("--out", default=None, help="output parquet (default data/clip_scores.parquet)")
    args = ap.parse_args()

    print(f"loading hypotheses for system={args.system}")
    hyp_df = load_hypotheses(args.system, args.languages)
    langs = sorted(hyp_df.language.unique())
    print(f"  {len(hyp_df)} clips across {len(langs)} languages")

    print("loading references (metadata only)")
    refs = load_references(langs)

    print("scoring")
    scores = score_all(hyp_df, refs)

    bad = scores[(scores.miss + scores.false_alarm + scores.confusion - scores.der).abs() > 1e-6]
    if len(bad):
        print(f"  FATAL: DER decomposition broken on {len(bad)} clips")
        return 1
    print(f"  invariant miss+FA+confusion == DER holds on all {len(scores)} clips")

    meta_path = DATA_DIR / "clip_meta.parquet"
    if meta_path.exists():
        meta = pd.read_parquet(meta_path)
        keep = [c for c in ("sample_id", "language_family", "num_speakers", "speaker_bin",
                            "num_segments", "overlap_ratio", "overlap_bin", "cmi", "cmi_bin",
                            "speech_duration", "overlap_duration") if c in meta.columns]
        scores = scores.merge(meta[keep], on="sample_id", how="left")

    out = Path(args.out) if args.out else DATA_DIR / "clip_scores.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    scores.to_parquet(out, index=False)
    print(f"wrote {out}  ({len(scores)} rows, {len(scores.columns)} cols)")

    agg = pooled(scores)
    print("\n" + "=" * 74)
    print(f"§6.1 AGGREGATE — system={args.system}, pooled over reference units")
    print("=" * 74)
    print(f"  clips {len(scores)}   recordings {scores.recording_id.nunique()}   "
          f"languages {len(langs)}   audio {scores.duration_seconds.sum()/3600:.1f} h")
    print(f"  DER {agg['der']:6.2f}  = miss {agg['miss']:5.2f} + FA {agg['false_alarm']:5.2f} "
          f"+ conf {agg['confusion']:5.2f}")
    print(f"  WER {agg['wer']:6.2f}   cpWER {agg['cpwer']:6.2f}   WDER {agg['wder']:6.2f}")
    print("  (WER has no published reference — treat as uncalibrated)")

    passed, report = stage1_gate(agg, len(langs), full_corpus=len(langs) == 22)
    print("\nSTAGE 1 GATE — inside the published spread?")
    print(report)
    print(f"\nSTAGE 1 GATE: {'PASS' if passed else 'REVIEW'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
