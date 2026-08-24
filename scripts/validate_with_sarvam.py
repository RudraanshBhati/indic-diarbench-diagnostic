"""Validate our scoring chain against a published row (§5, Stage 1 gate).

The problem this solves: the benchmark paper excluded cascaded systems, so none
of its eight rows is architecturally comparable to our baseline. Our numbers
could be wrong — particularly WDER, which no library implements and which we had
to write ourselves — and the only check we would have is that they fall inside a
span as wide as DER 16-74.

So: run a system that IS in Table 3, score it with OUR pipeline, and compare to
its published cell. Sarvam is the best target — it is the strongest published row
(DER 16.0 / cpWER 38.8 / WDER 33.1), it covers all 22 languages, and it is the
dataset authors' own system, so defaults are the most likely to reproduce.

We compare **per language** against Figure 2, not against the Table 3 aggregate:
each aggregate is duration-weighted over whichever languages that system
supports, and we only know those sets approximately from a heatmap. A single
language cell has no such ambiguity.

If our scoring lands near the published cell, the whole chain is validated:
reference RTTM construction, normalization, cpWER, and WDER.

Setup:
    uv sync --extra validate     (installs the sarvamai SDK)
    add SARVAM_API_KEY=... to .env         # https://dashboard.sarvam.ai/

    uv run python scripts/validate_with_sarvam.py --language Hindi --budget-hours 2
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from constants import DATA_DIR  # noqa: E402
from data import iter_clips  # noqa: E402
from env import get_sarvam_key, load_env  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_inference import SCHEMA  # noqa: E402  — one hypothesis schema, shared

SYSTEM = "sarvam_api"
WORK = DATA_DIR / "sarvam_work"

# Sarvam's row in the benchmark's Figure 2, per language: (cpWER %, WDER %).
# Recovered from the published heatmap via PDF text extraction, so treat as +-2.
# Enough to answer "is our chain broken?", not enough for fine calibration.
PUBLISHED_SARVAM = {
    "Assamese": (46, 28), "Bengali": (35, 31), "Bodo": (59, 37), "Dogri": (53, 31),
    "Gujarati": (27, 24), "Hindi": (31, 39), "Kannada": (51, 34), "Kashmiri": (58, 27),
    "Konkani": (41, 21), "Maithili": (65, 36), "Malayalam": (38, 34), "Manipuri": (56, 33),
    "Marathi": (34, 32), "Nepali": (49, 41), "Odia": (37, 24), "Punjabi": (34, 35),
    "Sanskrit": (51, 30), "Santali": (28, 18), "Sindhi": (44, 26), "Tamil": (48, 34),
    "Telugu": (51, 44), "Urdu": (26, 28),
}

# Sarvam language codes. Their API takes BCP-47-ish tags, not our full names.
SARVAM_LANG = {
    "Assamese": "as-IN", "Bengali": "bn-IN", "Bodo": "brx-IN", "Dogri": "doi-IN",
    "Gujarati": "gu-IN", "Hindi": "hi-IN", "Kannada": "kn-IN", "Kashmiri": "ks-IN",
    "Konkani": "kok-IN", "Maithili": "mai-IN", "Malayalam": "ml-IN", "Manipuri": "mni-IN",
    "Marathi": "mr-IN", "Nepali": "ne-IN", "Odia": "od-IN", "Punjabi": "pa-IN",
    "Sanskrit": "sa-IN", "Santali": "sat-IN", "Sindhi": "sd-IN", "Tamil": "ta-IN",
    "Telugu": "te-IN", "Urdu": "ur-IN",
}


#: Clips longer than this are excluded from the validation sample. They are
#: unrepresentative (corpus median is 201 s), they eat the whole budget in one
#: file, and a single clip cannot estimate a per-language error rate.
MAX_VALIDATION_CLIP_SEC = 600.0


SAMPLE_SEED = 20260824

#: No single recording may supply more than this many clips. Recording sizes are
#: extremely uneven (hindi_nf_001 alone has 21 clips of ~192 s), so uncapped
#: sampling hands one conversation two thirds of the sample — the same
#: non-independence this study corrects for elsewhere.
#:
#: 10 is a compromise, chosen by measuring the alternatives. Hindi's clips are
#: bimodal: excluding the very long ones leaves mostly 60 s single-clip
#: recordings, so a tight cap yields an unrepresentatively EASY sample
#: (cap 3 -> 6.2% overlap against a 15.8% corpus). Cap 10 gives 27 clips over 18
#: recordings at 12.4% overlap — still easier than the corpus, which must be
#: stated when comparing against the published cell.
MAX_CLIPS_PER_RECORDING = 10


def pick_clips(language: str, budget_hours: float) -> list[str]:
    """A representative sample of whole recordings, drawn at random.

    Whole recordings rather than scattered clips, because clips of one recording
    share speakers and channel — a scattered sample would look more diverse than
    it truly is.

    **Random order matters.** Both obvious orderings bias the sample, and both
    were tried: largest-first spent an entire 1 h budget on `hindi_051` alone
    (one far-field hour, 9 speakers); smallest-first returned 33 clips with a
    60 s median, 2 speakers and 7.2% overlap against a Hindi corpus of 200 s and
    16.6% overlap — i.e. a systematically *easy* sample that would have flattered
    our numbers against the published cell. A seeded shuffle is unbiased and
    reproducible.

    Clips over MAX_VALIDATION_CLIP_SEC are still excluded: one of them consumes
    the whole budget, and the point is many clips, not many minutes.
    """
    import numpy as np

    meta = pd.read_parquet(DATA_DIR / "clip_meta.parquet")
    g = meta[(meta.language == language)
             & (meta.duration_seconds <= MAX_VALIDATION_CLIP_SEC)]
    if g.empty:
        return []

    by_rec = g.groupby("recording_id").duration_seconds.sum()
    order = np.sort(by_rec.index.to_numpy())          # deterministic starting point
    np.random.default_rng(SAMPLE_SEED).shuffle(order)  # then a seeded shuffle

    # Take recordings in shuffled order, but at most MAX_CLIPS_PER_RECORDING from
    # each. Recording sizes are wildly uneven — `hindi_nf_001` holds 21 clips and
    # 4,029 s — so taking whole recordings hands one conversation two thirds of
    # the sample, which is the same non-independence this study corrects for
    # elsewhere. Capping keeps the sample spread across many conversations.
    #
    # Skipping recordings that "don't fit" and continuing is NOT the answer: once
    # the remaining budget is small only short recordings pass, which produced a
    # 60 s median against a 200 s corpus.
    budget, chosen = budget_hours * 3600, []
    for rec_id in order:
        if budget <= 0:
            break
        clips = g[g.recording_id == rec_id].sort_values("sample_id")
        take = clips.head(MAX_CLIPS_PER_RECORDING)
        chosen += take.sample_id.tolist()
        budget -= float(take.duration_seconds.sum())
    return chosen


def export_audio(language: str, sample_ids: set[str]) -> dict[str, Path]:
    import soundfile as sf

    out = WORK / language
    out.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for rec in iter_clips(language, sample_ids=sample_ids):
        p = out / f"{rec['sample_id']}.wav"
        if not p.exists():
            sf.write(p, rec["waveform"], rec["sample_rate"])
        paths[rec["sample_id"]] = p
    return paths


def submit(paths: dict[str, Path], language: str, out_dir: Path, model: str,
           timeout: float) -> Path:
    """Run one Sarvam batch job. `num_speakers` is deliberately NOT passed.

    The job id is written to disk the moment it exists. Credits are spent
    server-side whether or not our process survives the wait, so losing the
    handle to a finished job means paying twice — which is what nearly happened
    on the first run, when the SDK's 10-minute default expired.
    """
    from sarvamai import SarvamAI

    client = SarvamAI(api_subscription_key=get_sarvam_key(required=True))
    job = client.speech_to_text_job.create_job(
        model=model,
        mode="transcribe",
        language_code=SARVAM_LANG[language],
        with_diarization=True,
        # num_speakers omitted on purpose: the reference speaker count is oracle
        # information none of the benchmarked systems had, and supplying it would
        # flatter exactly the speaker-confusion component under study.
    )

    job_id = getattr(job, "job_id", None) or getattr(job, "id", None)
    record = WORK / language / "job.json"
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps({
        "job_id": job_id, "model": model, "language": language,
        "n_files": len(paths), "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, indent=2))
    print(f"  job_id {job_id}  (saved to {record})")

    job.upload_files(file_paths=[str(p) for p in paths.values()])
    job.start()
    print(f"  {len(paths)} files uploaded, polling (timeout {timeout/60:.0f} min)…")

    try:
        job.wait_until_complete(timeout=timeout)
    except TypeError:
        job.wait_until_complete()  # older SDKs take no arguments

    out_dir.mkdir(parents=True, exist_ok=True)
    job.download_outputs(output_dir=str(out_dir))
    return out_dir


def parse_output(path: Path) -> tuple[list[dict], str]:
    """Sarvam's diarized transcript -> our hypothesis segments.

    Their output carries chunk-level timings with a `speaker_id`, not word-level
    ones. That is sufficient here: WDER needs each word's *speaker*, which it
    inherits from its chunk, exactly as our cascade assigns speakers from turns.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    entries = (data.get("diarized_transcript") or {}).get("entries") or []

    segs = []
    for e in entries:
        start = float(e.get("start_time_seconds") or 0.0)
        end = float(e.get("end_time_seconds") or 0.0)
        if end <= start:
            continue
        segs.append({
            "speaker": str(e.get("speaker_id", "0")),
            "start": start, "end": end,
            "text": (e.get("transcript") or "").strip(),
        })
    return segs, ("diarized" if segs else "empty")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--language", default="Hindi")
    ap.add_argument("--budget-hours", type=float, default=2.0,
                    help="audio to send; Sarvam bills Rs 45/hour with diarization")
    ap.add_argument("--model", default="saaras:v3")
    ap.add_argument("--timeout", type=float, default=3600.0,
                    help="seconds to wait for the batch job (SDK default is only 600)")
    ap.add_argument("--skip-api", action="store_true",
                    help="reuse already-downloaded outputs and just rebuild the parquet")
    args = ap.parse_args()

    load_env()
    if not args.skip_api and not get_sarvam_key():
        print("No Sarvam API key in .env — https://dashboard.sarvam.ai/")
        return 2

    lang = args.language
    sample_ids = pick_clips(lang, args.budget_hours)
    if not sample_ids:
        print(f"no clips fit a {args.budget_hours} h budget for {lang}")
        return 1

    meta = pd.read_parquet(DATA_DIR / "clip_meta.parquet")
    lang_meta = meta[meta.language == lang]
    sel = meta[meta.sample_id.isin(sample_ids)]
    hours = sel.duration_seconds.sum() / 3600
    print(f"{lang}: {len(sample_ids)} clips from {sel.recording_id.nunique()} recordings, "
          f"{hours:.2f} h  (~Rs {hours*45:.0f} with diarization)\n")

    out_dir = WORK / lang / "output"
    if not args.skip_api:
        paths = export_audio(lang, set(sample_ids))
        print(f"  exported {len(paths)} wav files to {WORK / lang}")
        t0 = time.time()
        submit(paths, lang, out_dir, args.model, args.timeout)
        print(f"  completed in {(time.time()-t0)/60:.1f} min")

    rows = []
    for f in sorted(out_dir.glob("*.json")):
        # Sarvam names outputs after the uploaded file, so `hindi_051.wav.json`
        # stems to `hindi_051.wav` — strip every suffix to recover the sample_id.
        sid = f.name.split(".")[0]
        # Resolve against the whole language, not the freshly-picked sample: with
        # --skip-api the output dir may hold results from an earlier selection.
        row = lang_meta[lang_meta.sample_id == sid]
        if row.empty:
            print(f"  no metadata for {f.name} (sample_id={sid!r}), skipped")
            continue
        row = row.iloc[0]
        segs, source = parse_output(f)
        rows.append({
            "sample_id": sid, "recording_id": row.recording_id,
            "language": lang, "dataset_type": row.dataset_type,
            "system": SYSTEM, "duration_seconds": float(row.duration_seconds),
            "hyp_segments": segs, "hyp_words": [],
            "word_time_source": source,
            "n_hyp_speakers": len({s["speaker"] for s in segs}),
            "diar_seconds": 0.0, "asr_seconds": 0.0, "wall_seconds": 0.0,
        })

    if not rows:
        print(f"no parseable outputs in {out_dir}")
        return 1

    dest = DATA_DIR / "hyp" / SYSTEM
    dest.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), dest / f"{lang}.parquet")
    print(f"\nwrote {dest / f'{lang}.parquet'}  ({len(rows)} clips)")

    cp, wd = PUBLISHED_SARVAM.get(lang, (None, None))
    print(f"\nNow score it and compare against Sarvam's published {lang} cell:")
    print(f"    uv run python scripts/score_stage1.py --system {SYSTEM} "
          f"--out data/clip_scores_{SYSTEM}.parquet")
    print(f"  published (Figure 2, +-2): cpWER {cp}   WDER {wd}")
    print("  landing near those validates our RTTM, normalization, cpWER and WDER.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
