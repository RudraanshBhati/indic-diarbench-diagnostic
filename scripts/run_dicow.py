"""Target-speaker ASR: DiCoW conditioned on stored diarization -> `data/hyp/dicow_*/`.

    $env:PYTHONUTF8="1"
    .venv-dicow/Scripts/python.exe scripts/run_dicow.py --diarization diarizen --languages Hindi
    .venv-dicow/Scripts/python.exe scripts/run_dicow.py --diarization oracle   --languages Hindi

Runs in **`.venv-dicow`** (torch 2.5.1, transformers 4.55.0) with the DiCoW
inference code vendored under `third_party/DiCoW`. Writes hypotheses in the same
schema as every other system, so `score_stage1.py` and `build_alignment.py` read
them unchanged (always pass `--out` to those; their default is the baseline's file).

**What this tests.** The baseline recognizer hears one diarization turn at a
time and has no notion of a target speaker. When two people talk at once it
cannot separate them, which is why missed speech costs nothing "that better
diarization would recover": the oracle cannot transcribe that speech either.
DiCoW (Whisper large-v3-turbo with diarization-dependent layers) is given the
whole clip plus, for each speaker, a frame-level mask of silence / target /
non-target / overlap, and asked for that speaker's words. So it is the open
method aimed at exactly the speech our cascade loses: overlapped and
interjected.

`--diarization` selects whose timeline conditions it:

- ``diarizen`` — the stored DiariZen turns (`data/diar/diarizen/`). The pairing
  the DiCoW authors report. System name `dicow_diarizen`.
- ``oracle`` — the reference timeline. System name `dicow_oracle`. This is
  DiCoW's own floor, exactly as `oracle_diar` is IndicConformer's.

**Not a like-for-like recognizer swap, and never to be reported as one.** The
recognizer changes (Whisper-turbo, weaker than IndicConformer on Indic speech)
*and* the way diarization is used changes. Compare each DiCoW system with its
own oracle, and read differences in *where* errors fall, not absolute WER.

Word times are interpolated inside Whisper's segment timestamps
(`word_time_source="interpolated_in_segment"`); cpWER and WDER need word order
and speaker, not word times.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "third_party" / "DiCoW"))

import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from constants import DATA_DIR, META_COLUMNS  # noqa: E402
from data import local_path  # noqa: E402
from rttm import segments_from_record  # noqa: E402

#: Fixed before any clip was run: the current non-enrollment DiCoW release.
MODEL = "BUT-FIT/DiCoW_v3_3"
#: Whisper language codes for the languages it transcribes natively here.
#: Telugu and Malayalam are deliberately absent: large-v3 translated them to
#: English on this corpus (CLAUDE.md, WhisperX section).
WHISPER_LANG = {"Hindi": "hi", "Urdu": "ur"}

SEGMENT_TYPE = pa.list_(pa.struct([
    ("speaker", pa.string()), ("start", pa.float64()),
    ("end", pa.float64()), ("text", pa.string())]))
WORD_TYPE = pa.list_(pa.struct([
    ("text", pa.string()), ("speaker", pa.string()),
    ("start", pa.float64()), ("end", pa.float64())]))
SCHEMA = pa.schema([
    ("sample_id", pa.string()), ("recording_id", pa.string()),
    ("language", pa.string()), ("dataset_type", pa.string()),
    ("system", pa.string()), ("duration_seconds", pa.float64()),
    ("hyp_segments", SEGMENT_TYPE), ("hyp_words", WORD_TYPE),
    ("word_time_source", pa.string()), ("n_hyp_speakers", pa.int32()),
    ("diar_seconds", pa.float64()), ("asr_seconds", pa.float64()),
    ("wall_seconds", pa.float64())])

TIMESTAMPED = re.compile(r"<\|(\d+\.\d+)\|>(.*?)<\|(\d+\.\d+)\|>", re.S)


def stored_turns(language: str) -> dict[str, list[tuple[str, float, float]]]:
    out = {}
    with (DATA_DIR / "diar" / "diarizen" / f"{language}.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                out[rec["sample_id"]] = [(t["speaker"], t["start"], t["end"]) for t in rec["turns"]]
    return out


class FixedDiarization:
    """Stands in for DiCoW's diarization pipeline and returns turns we already have.

    DiCoW's own pipeline would run DiariZen again on every clip. Feeding it the
    stored turns keeps the diarization identical to the one already scored as the
    `diarizen` system, so any difference between the two is the recognizer's.
    """

    def __init__(self):
        self.turns: list[tuple[str, float, float]] = []

    def __call__(self, _path):
        from pyannote.core import Annotation, Segment

        ann = Annotation()
        for i, (spk, start, end) in enumerate(self.turns):
            ann[Segment(start, end), i] = spk
        return ann


def parse_speaker_output(pipeline, text: str, speaker: str) -> list[dict]:
    """`<|t0|>words<|t1|>` spans of one speaker -> segment dicts, in order."""
    segs = []
    for start, body, end in TIMESTAMPED.findall(pipeline.postprocess_text(text)):
        body = body.strip()
        if body and float(end) > float(start):
            segs.append({"speaker": speaker, "start": float(start), "end": float(end), "text": body})
    return segs


def words_from(segments: list[dict]) -> list[dict]:
    words = []
    for s in segments:
        toks = s["text"].split()
        step = (s["end"] - s["start"]) / max(len(toks), 1)
        for i, tok in enumerate(toks):
            words.append({"text": tok, "speaker": s["speaker"],
                          "start": s["start"] + i * step, "end": s["start"] + (i + 1) * step})
    return sorted(words, key=lambda w: (w["start"], w["end"]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--diarization", choices=["diarizen", "oracle"], required=True)
    ap.add_argument("--languages", nargs="+", required=True, metavar="LANG")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--flush", type=int, default=5)
    args = ap.parse_args()
    system = f"dicow_{args.diarization}"
    out_dir = DATA_DIR / "hyp" / system
    out_dir.mkdir(parents=True, exist_ok=True)

    import torch
    from pipeline import DiCoWPipeline
    from tqdm import tqdm
    from transformers import AutoFeatureExtractor, AutoModelForSpeechSeq2Seq, AutoTokenizer

    def create_lower_uppercase_mapping(tok) -> None:
        # Copied from third_party/DiCoW/inference.py, which cannot be imported
        # here: it pulls in DiariZen at module scope, and this interpreter has
        # none. The model's generate() expects this attribute on the tokenizer.
        tok.upper_cased_tokens = {}
        vocab = tok.get_vocab()
        for token, index in vocab.items():
            if len(token) < 1:
                continue
            if token[0] == "Ġ" and len(token) > 1:
                lower = token[0] + token[1].lower() + (token[2:] if len(token) > 2 else "")
            else:
                lower = token[0].lower() + token[1:]
            if lower != token and vocab.get(lower) is not None:
                tok.upper_cased_tokens[vocab[lower]] = index

    model =AutoModelForSpeechSeq2Seq.from_pretrained(MODEL, trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    create_lower_uppercase_mapping(tokenizer)
    model.set_tokenizer(tokenizer)
    diar = FixedDiarization()
    # v3.3 ships `return_timestamps=True` in its generation config. The HF
    # pipeline validates that flag during __init__, before DiCoWPipeline has had
    # the chance to declare itself Whisper-type, and rejects it as a CTC setting.
    # Clear it for construction only and put it back; decoding is unchanged.
    model.generation_config.return_timestamps = None
    pipeline = DiCoWPipeline(
        model, diarization_pipeline=diar, tokenizer=tokenizer,
        feature_extractor=AutoFeatureExtractor.from_pretrained(MODEL),
        device=torch.device("cuda:0" if torch.cuda.is_available() else "cpu"))
    model.generation_config.return_timestamps = True
    if getattr(pipeline, "generation_config", None) is not None:
        pipeline.generation_config.return_timestamps = True

    failures = []
    with tempfile.TemporaryDirectory() as tmp:
        wav_path = str(Path(tmp) / "clip.wav")
        for lang in args.languages:
            if lang not in WHISPER_LANG:
                raise SystemExit(f"{lang}: Whisper does not transcribe it natively on this corpus")
            target = out_dir / f"{lang}.parquet"
            rows = pq.read_table(target).to_pylist() if target.exists() else []
            done = {r["sample_id"] for r in rows}
            turns_by_clip = stored_turns(lang) if args.diarization == "diarizen" else None

            pf = pq.ParquetFile(local_path(lang))
            bar = tqdm(desc=f"{system} {lang} ({len(done)} stored)", unit="clip", dynamic_ncols=True)
            audio = wall_total = 0.0
            n = new = 0
            for rg in range(pf.metadata.num_row_groups):
                for rec in pf.read_row_group(rg, columns=[*META_COLUMNS, "audio"]).to_pylist():
                    if args.limit is not None and n >= args.limit:
                        break
                    n += 1
                    sid = rec["sample_id"]
                    if sid in done:
                        continue
                    if turns_by_clip is not None:
                        diar.turns = turns_by_clip[sid]
                    else:
                        diar.turns = [(s.speaker, s.start, s.end) for s in segments_from_record(rec)]
                    labels = sorted({t[0] for t in diar.turns})
                    Path(wav_path).write_bytes(rec["audio"]["bytes"])
                    t0 = time.perf_counter()
                    try:
                        if not labels:
                            per_spk = []
                        else:
                            per_spk = pipeline(
                                wav_path, return_timestamps=True,
                                generate_kwargs={"language": WHISPER_LANG[lang],
                                                 "task": "transcribe"})["per_spk_outputs"]
                    except Exception as exc:  # noqa: BLE001 — never abort the run
                        failures.append((sid, f"{type(exc).__name__}: {exc}"))
                        bar.write(f"  {sid} FAILED {type(exc).__name__}: {str(exc)[:160]}")
                        torch.cuda.empty_cache()
                        continue
                    wall = time.perf_counter() - t0
                    # DiCoW orders its outputs by `Annotation.labels()`, which is sorted.
                    segments = [s for i, text in enumerate(per_spk)
                                for s in parse_speaker_output(pipeline, text, labels[i])]
                    segments.sort(key=lambda s: (s["start"], s["end"]))
                    rows.append({
                        "sample_id": sid, "recording_id": rec["recording_id"],
                        "language": lang, "dataset_type": rec["dataset_type"], "system": system,
                        "duration_seconds": float(rec["duration_seconds"]),
                        "hyp_segments": segments, "hyp_words": words_from(segments),
                        "word_time_source": "interpolated_in_segment",
                        "n_hyp_speakers": len(labels), "diar_seconds": 0.0,
                        "asr_seconds": wall, "wall_seconds": wall})
                    new += 1
                    audio += float(rec["duration_seconds"])
                    wall_total += wall
                    bar.update(1)
                    bar.set_postfix_str(f"RTF {wall_total / max(audio, 1e-9):.3f}")
                    if new % args.flush == 0:
                        tmp_out = target.with_suffix(".tmp")
                        pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), tmp_out)
                        tmp_out.replace(target)
            bar.close()
            tmp_out = target.with_suffix(".tmp")
            pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), tmp_out)
            tmp_out.replace(target)
            print(f"{lang}: {len(rows)} clips stored, {new} new, {len(failures)} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
