"""Stage 2 — build `data/segment_alignment.parquet` and report §4.4 (E1-E4).

Reads what `run_inference.py` stored, aligns every reference segment against the
hypothesis, and classifies it. CPU-only: it can run while the GPU is busy.

    uv run python scripts/build_alignment.py --system baseline

Stage 2 has no gate, but it must produce its deliverable regardless of what the
numbers say. A finding that speaker confusion does *not* dominate propagation is a
valid and reportable result — see CLAUDE.md "Definition of done".
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from align import (  # noqa: E402
    PRIMARY_LENGTH_BINS,
    TAU,
    align_clip,
    tau_sensitivity,
    taxonomy_table,
)
from constants import DATA_DIR  # noqa: E402
from data import iter_clips  # noqa: E402
from normalize import strip_gloss  # noqa: E402
from rttm import Segment, segments_from_record  # noqa: E402
from score import Word  # noqa: E402

HYP_DIR = DATA_DIR / "hyp"

# Clip-level context carried onto every segment row, so §6.4-6.8 can stratify
# without a join. Cheap in parquet — these columns dictionary-encode.
CLIP_CONTEXT = ("language", "language_family", "dataset_type", "num_speakers",
                "speaker_bin", "overlap_ratio", "overlap_bin", "cmi", "cmi_bin")


def build(system: str, languages: list[str] | None,
          strip_gloss_ref: bool = False) -> pd.DataFrame:
    """Align every reference segment for `system`.

    `strip_gloss_ref` removes the parenthetical English glosses from the
    reference before classification (§6.8). It is **not** the default: the raw
    field is what the published benchmark scored, so the primary taxonomy stays
    comparable. The stripped run exists to state, from measurement rather than
    extrapolation, how far the E1-E4 shares move when the artifact is removed.
    """
    root = HYP_DIR / system
    files = sorted(root.glob("*.parquet"))
    if languages:
        wanted = {L.lower() for L in languages}
        files = [f for f in files if f.stem.lower() in wanted]
    if not files:
        raise FileNotFoundError(f"no hypotheses under {root} — run scripts/run_inference.py")

    all_rows: list[dict] = []
    for f in files:
        lang = f.stem
        hyp_df = pq.read_table(f).to_pandas()
        refs = {r["sample_id"]: segments_from_record(r)
                for r in iter_clips(lang, with_audio=False)}
        if strip_gloss_ref:
            refs = {sid: [Segment(s.speaker, s.start, s.end, strip_gloss(s.text))
                          for s in segs]
                    for sid, segs in refs.items()}

        n_zero = 0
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

            a = align_clip(sid, ref, hyp, words)
            for row in a.rows:
                row["recording_id"] = rec["recording_id"]
                row["system"] = rec["system"]
            all_rows.extend(a.rows)
            n_zero += a.n_zero_word

        print(f"  {lang:12s} {len(hyp_df):4d} clips  "
              f"{len(all_rows):7,d} segments cumulative  ({n_zero} zero-word)")

    return pd.DataFrame(all_rows)


def report(df: pd.DataFrame) -> None:
    scored = df[df.error_class.notna()]
    print("\n" + "=" * 74)
    print(f"§4.4 ERROR-PROPAGATION TAXONOMY — tau = {TAU}")
    print("=" * 74)
    print(f"  {len(df):,} reference segments over {df.sample_id.nunique():,} clips / "
          f"{df.recording_id.nunique():,} recordings")
    print(f"  excluded, zero reference words: {int(df.zero_word_ref.sum()):,} "
          f"({100*df.zero_word_ref.mean():.1f}%) — seg_wer undefined")
    print(f"  classified: {len(scored):,}")

    # Decision 2: both weightings, always. They disagree, and picking the
    # flattering one after the fact is the failure mode the rule prevents.
    by_count = taxonomy_table(scored, weight="count")
    by_dur = taxonomy_table(scored, weight="duration")
    names = {"E1": "successful", "E2": "ASR-only", "E3": "attribution",
             "E4": "compound"}
    print(f"\n  {'':4s} {'':14s} {'by count':>18s}   {'duration-weighted':>20s}")
    for k in ("E1", "E2", "E3", "E4"):
        print(f"  {k}   {names[k]:14s} {int(by_count.loc[k,'n']):8,d} "
              f"{by_count.loc[k,'pct']:6.2f}%   {by_dur.loc[k,'n']/3600:8.2f} h "
              f"{by_dur.loc[k,'pct']:6.2f}%")

    print("\n  tau sensitivity, % by count (§4.4 requires this table):")
    print(tau_sensitivity(scored).round(2).to_string())

    # Decision 5: tau is degenerate on short segments, so the >=5-word strata are
    # primary and the rest are shown for transparency, not for claims.
    print("\n  by reference length (>=5 words is the primary stratum):")
    for b in ("1", "2-4", "5-9", "10+"):
        s = scored[scored.length_bin == b]
        if not len(s):
            continue
        t = taxonomy_table(s)
        mark = "*" if b in PRIMARY_LENGTH_BINS else " "
        print(f"   {mark}{b:>4s}  n={len(s):7,d}  " +
              "  ".join(f"{k} {t.loc[k,'pct']:5.2f}%" for k in ("E1", "E2", "E3", "E4")))

    # The raw E3 share is suppressed by baseline ASR quality: a segment cannot be
    # a *pure* attribution error unless the ASR got it right, and it only does so
    # on 11.8% of segments. Conditioning removes that dependence, and is what the
    # §6.3 claim must rest on — otherwise "E3 is rare" is a statement about
    # IndicConformer, not about propagation.
    e = scored.error_class.value_counts()
    asr_ok, asr_bad = e.get("E1", 0) + e.get("E3", 0), e.get("E2", 0) + e.get("E4", 0)
    print("\n  conditional on ASR outcome (removes the baseline's ASR quality):")
    print(f"    P(speaker wrong | ASR correct) = {100*e.get('E3',0)/asr_ok:5.2f}%   (n={asr_ok:,})")
    print(f"    P(speaker wrong | ASR wrong)   = {100*e.get('E4',0)/asr_bad:5.2f}%   (n={asr_bad:,})")

    print("\n  speaker attribution vs overlap (§6.4), graded — not the any-touch flag:")
    order = ["none", "touch", "partial", "heavy"]
    for b in order:
        g = scored[scored.overlap_stratum == b]
        if not len(g):
            continue
        t = taxonomy_table(g)
        print(f"    {b:8s} n={len(g):7,d}  speaker-correct "
              f"{100*g.speaker_correct.mean():5.2f}%   "
              + "  ".join(f"{k} {t.loc[k,'pct']:5.2f}%" for k in ("E1", "E2", "E3", "E4")))
    print(f"    [any-touch is_overlap fires on {100*scored.is_overlap.mean():.1f}% of segments "
          f"vs {100*scored.overlap_fraction.mean():.1f}% mean overlapped duration]")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", default="baseline")
    ap.add_argument("--languages", nargs="+", metavar="LANG")
    ap.add_argument("--out", default=None)
    ap.add_argument("--strip-gloss", action="store_true",
                    help="remove parenthetical English glosses from the reference "
                         "before classifying (§6.8). Secondary by decision — the "
                         "raw run stays primary and comparable to the published "
                         "benchmark. Writes to a _nogloss output by default so it "
                         "can never overwrite the primary table.")
    args = ap.parse_args()

    print(f"aligning system={args.system}"
          + ("  [reference glosses stripped]" if args.strip_gloss else ""))
    df = build(args.system, args.languages, strip_gloss_ref=args.strip_gloss)

    meta_path = DATA_DIR / "clip_meta.parquet"
    if meta_path.exists():
        meta = pd.read_parquet(meta_path)
        keep = ["sample_id"] + [c for c in CLIP_CONTEXT if c in meta.columns]
        df = df.merge(meta[keep], on="sample_id", how="left")

    default_name = ("segment_alignment_nogloss.parquet" if args.strip_gloss
                    else "segment_alignment.parquet")
    out = Path(args.out) if args.out else DATA_DIR / default_name
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"\nwrote {out}  ({len(df):,} rows, {len(df.columns)} cols)")

    report(df)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
