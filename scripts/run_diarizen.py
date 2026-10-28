"""Second diarizer: DiariZen turns for every clip -> `data/diar/diarizen/`.

    $env:PYTHONUTF8="1"
    .venv-diarizen/Scripts/python.exe scripts/run_diarizen.py --languages Hindi
    .venv-diarizen/Scripts/python.exe scripts/run_diarizen.py --all

Runs in **`.venv-diarizen`** (torch 2.1.1, DiariZen's own pyannote fork under
`third_party/DiariZen`). It cannot share an interpreter with the baseline: the
fork is pyannote 3.1.1 with modified pipeline code, and the baseline is pinned to
stock 3.3.2. Diarization only — transcription happens afterwards in `.venv`,
which reads the turns stored here (`--system diarizen` in `run_inference.py`).

Why this system exists. Every result so far rests on one diarizer. DiariZen is
the furthest thing from pyannote 3.1 that is open, ungated and not capped at
four speakers: a WavLM-based segmentation model in place of PyanNet, VBx
clustering in place of agglomerative. If speaker confusion still dominates the
downstream damage here, that finding is about diarization, not about pyannote.

**Nothing is tuned.** The checkpoint and every hyperparameter are as shipped in
the model's `config.toml`. Tuning on this corpus would make the second system a
function of the first one's results.

Resumable: one JSON line per clip, appended as it finishes.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pyarrow.parquet as pq  # noqa: E402

from constants import DATA_DIR, LANGUAGES  # noqa: E402
from data import local_path  # noqa: E402

#: Fixed before any clip was run. The checkpoint the DiariZen README documents.
MODEL = "BUT-FIT/diarizen-wavlm-large-s80-md"
OUT_DIR = DATA_DIR / "diar" / "diarizen"
#: The one departure from the shipped config, and it is a throughput setting, not
#: a model one. The shipped batch of 32 sixteen-second WavLM-large chunks fills a
#: 12 GB card; Windows then pages VRAM into system memory and clips that should
#: take 15 s take minutes (measured: RTF 0.05 -> 1.0, GPU at 98% and 79 W). Chunks
#: are processed independently, so batch size cannot change which model is run;
#: `--limit` runs at 32 and 8 were compared turn-for-turn before this was adopted.
BATCH_SIZE = 8


def stored(language: str) -> set[str]:
    path = OUT_DIR / f"{language}.jsonl"
    if not path.exists():
        return set()
    with path.open(encoding="utf-8") as f:
        return {json.loads(line)["sample_id"] for line in f if line.strip()}


def iter_audio(language: str, skip: set[str], limit: int | None):
    """Yield (sample_id, duration, wav bytes) straight from the dataset parquet.

    The bytes go to DiariZen as-is. It loads them with torchaudio exactly as it
    would a file on disk, so no resampling or re-encoding of ours sits between
    the dataset and the model.
    """
    path = local_path(language)
    if path is None:
        raise FileNotFoundError(f"{language} parquet not in the HF cache")
    pf = pq.ParquetFile(path)
    n = 0
    for rg in range(pf.metadata.num_row_groups):
        table = pf.read_row_group(rg, columns=["sample_id", "duration_seconds", "audio"])
        for rec in table.to_pylist():
            if limit is not None and n >= limit:
                return
            n += 1
            if rec["sample_id"] in skip:
                continue
            yield rec["sample_id"], float(rec["duration_seconds"]), rec["audio"]["bytes"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--languages", nargs="+", metavar="LANG")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--limit", type=int, help="max clips per language (smoke test)")
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = ap.parse_args()
    langs = LANGUAGES if args.all else (args.languages or [])
    if not langs:
        ap.error("pass --all or --languages")

    from diarizen.pipelines.inference import DiariZenPipeline
    from tqdm import tqdm

    import toml
    from huggingface_hub import hf_hub_download, snapshot_download

    hub = Path(snapshot_download(repo_id=MODEL)).expanduser().absolute()
    config = toml.load((hub / "config.toml").as_posix())
    config["inference"]["args"]["batch_size"] = args.batch_size
    embedding = hf_hub_download(repo_id="pyannote/wespeaker-voxceleb-resnet34-LM",
                                filename="pytorch_model.bin")
    with redirect_stdout(io.StringIO()):  # it prints its whole config on load
        # Same construction as DiariZenPipeline.from_pretrained, which offers no
        # way to pass a config; everything but the batch size is as shipped.
        pipeline = DiariZenPipeline(diarizen_hub=hub, embedding_model=embedding,
                                    config_parse=config)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    audio_total = wall_total = 0.0
    failures = []
    for lang in langs:
        done = stored(lang)
        out = (OUT_DIR / f"{lang}.jsonl").open("a", encoding="utf-8")
        bar = tqdm(desc=f"{lang} ({len(done)} stored)", unit="clip", dynamic_ncols=True)
        try:
            for sid, dur, blob in iter_audio(lang, done, args.limit):
                t0 = time.perf_counter()
                try:
                    with redirect_stdout(io.StringIO()):  # per-stage progress prints
                        result = pipeline(io.BytesIO(blob), sess_name=sid)
                except Exception as exc:  # noqa: BLE001 — never abort the run
                    failures.append((sid, f"{type(exc).__name__}: {exc}"))
                    bar.write(f"  {sid} FAILED {type(exc).__name__}: {str(exc)[:120]}")
                    continue
                wall = time.perf_counter() - t0
                turns = [{"speaker": f"SPEAKER_{int(spk):02d}" if str(spk).isdigit() else str(spk),
                          "start": float(t.start), "end": float(t.end)}
                         for t, _, spk in result.itertracks(yield_label=True) if t.end > t.start]
                out.write(json.dumps({"sample_id": sid, "duration_seconds": dur,
                                      "diar_seconds": wall, "model": MODEL,
                                      "turns": turns}) + "\n")
                out.flush()
                audio_total += dur
                wall_total += wall
                bar.update(1)
                bar.set_postfix_str(f"RTF {wall_total / max(audio_total, 1e-9):.3f}")
        finally:
            bar.close()
            out.close()

    print(f"\n{audio_total / 3600:.2f} h of audio in {wall_total / 60:.1f} min, "
          f"{len(failures)} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
