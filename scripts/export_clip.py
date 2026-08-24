"""Extract one clip to inspectable files — audio, reference, and hypothesis.

Audio and transcripts live inside the per-language parquet, so nothing is
listenable or readable without pulling it out. This does that, and lays the
reference beside the system output on one timeline.

Also the workhorse for §7's error case studies.

  uv run python scripts/export_clip.py --language Kashmiri --index 0
  uv run python scripts/export_clip.py --sample-id kashmiri_003 --system baseline
  uv run python scripts/export_clip.py --language Hindi --index 0 --no-audio
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pyarrow.parquet as pq  # noqa: E402

from constants import DATA_DIR, LANGUAGES  # noqa: E402
from data import iter_clips  # noqa: E402
from rttm import overlap_stats, segments_from_record, write_rttm  # noqa: E402

OUT_DIR = DATA_DIR / "exports"


def find_clip(language: str | None, index: int | None, sample_id: str | None):
    """Locate one clip. Searches every language when only a sample_id is given."""
    if sample_id and not language:
        # sample_ids are '<language>_<nnn>', so the prefix picks the config.
        stem = sample_id.rsplit("_", 1)[0].lower()
        language = next((L for L in LANGUAGES if L.lower() == stem), None)
        if language is None:
            raise SystemExit(f"cannot infer language from sample_id {sample_id!r}")

    for i, rec in enumerate(iter_clips(language)):
        if sample_id and rec["sample_id"] == sample_id:
            return rec
        if sample_id is None and i == (index or 0):
            return rec
    raise SystemExit(f"clip not found (language={language}, index={index}, id={sample_id})")


def load_hypothesis(system: str, language: str, sample_id: str):
    path = DATA_DIR / "hyp" / system / f"{language}.parquet"
    if not path.exists():
        return None
    for row in pq.read_table(path).to_pylist():
        if row["sample_id"] == sample_id:
            return row
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--language")
    ap.add_argument("--index", type=int, default=0, help="nth clip of that language")
    ap.add_argument("--sample-id")
    ap.add_argument("--system", default="baseline", help="hypothesis to lay alongside")
    ap.add_argument("--no-audio", action="store_true", help="skip the WAV (it is large)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if not args.language and not args.sample_id:
        ap.error("give --language (with --index) or --sample-id")

    rec = find_clip(args.language, args.index, args.sample_id)
    sid = rec["sample_id"]
    out = Path(args.out) if args.out else OUT_DIR / sid
    out.mkdir(parents=True, exist_ok=True)

    ref = segments_from_record(rec)
    ov = overlap_stats(ref)

    print(f"clip           {sid}")
    print(f"recording      {rec['recording_id']}")
    print(f"language       {rec['language']}  ({rec['dataset_type']})")
    print(f"duration       {rec['duration_seconds']:.1f}s")
    print(f"speakers       {rec['num_speakers']}   segments {len(ref)}")
    print(f"overlap        {ov['overlap_ratio']*100:.1f}% of {ov['speech_union']:.0f}s speech")

    if not args.no_audio:
        import soundfile as sf

        wav_path = out / f"{sid}.wav"
        sf.write(wav_path, rec["waveform"], rec["sample_rate"])
        print(f"\nwrote {wav_path}  ({wav_path.stat().st_size/1024**2:.1f} MB)")

    write_rttm(ref, sid, out / f"{sid}.ref.rttm")
    print(f"wrote {out / f'{sid}.ref.rttm'}")

    ref_txt = out / f"{sid}.reference.txt"
    with ref_txt.open("w", encoding="utf-8") as fh:
        fh.write(f"# {sid} | {rec['language']} | {rec['dataset_type']} | "
                 f"{rec['num_speakers']} speakers\n")
        fh.write(f"# {'start':>8s} {'end':>8s} {'speaker':<12s} text\n")
        for s in ref:
            fh.write(f"{s.start:10.2f} {s.end:8.2f} {s.speaker:<12s} {s.text.strip()}\n")
    print(f"wrote {ref_txt}")

    hyp = load_hypothesis(args.system, rec["language"], sid)
    if hyp is None:
        print(f"\n(no {args.system} hypothesis stored for this clip)")
    else:
        hyp_txt = out / f"{sid}.{args.system}.txt"
        with hyp_txt.open("w", encoding="utf-8") as fh:
            fh.write(f"# {sid} | system={args.system} | "
                     f"{hyp['n_hyp_speakers']} speakers found, {len(hyp['hyp_segments'])} turns\n")
            for s in hyp["hyp_segments"]:
                fh.write(f"{s['start']:10.2f} {s['end']:8.2f} {s['speaker']:<12s} "
                         f"{(s['text'] or '').strip()}\n")
        print(f"wrote {hyp_txt}")

        merged = out / f"{sid}.timeline.txt"
        events = ([(s.start, s.end, "REF", s.speaker, s.text.strip()) for s in ref]
                  + [(s["start"], s["end"], "HYP", s["speaker"], (s["text"] or "").strip())
                     for s in hyp["hyp_segments"]])
        with merged.open("w", encoding="utf-8") as fh:
            fh.write(f"# {sid}: reference and {args.system} interleaved by time\n\n")
            for start, end, side, spk, text in sorted(events):
                fh.write(f"{start:8.2f}-{end:7.2f} [{side}] {spk:<14s} {text}\n")
        print(f"wrote {merged}   <- reference and hypothesis on one timeline")

    print(f"\nall files in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
