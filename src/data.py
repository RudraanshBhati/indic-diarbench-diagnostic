"""Dataset access (§3.1).

Stage 0 needs metadata only. Parquet is columnar, so reading just the metadata
columns over ``HfFileSystem`` avoids fetching the ~12 GB of embedded audio blobs.
Audio is pulled lazily, per language, only when Stage 1 inference needs it.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from constants import HF_DATASET, HF_SPLIT_FILE, LANGUAGES, META_COLUMNS


def _remote_path(language: str) -> str:
    return f"datasets/{HF_DATASET}/{language}/{HF_SPLIT_FILE}"


def local_path(language: str) -> Path | None:
    """Path to a downloaded parquet in the HF cache, or None if not present.

    Reading locally avoids re-fetching column chunks over the network once
    `scripts/download_dataset.py` has run.
    """
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    repo_dir = hf_home / "hub" / f"datasets--{HF_DATASET.replace('/', '--')}" / "snapshots"
    if not repo_dir.is_dir():
        return None
    for snapshot in repo_dir.iterdir():
        candidate = snapshot / language / HF_SPLIT_FILE
        if candidate.exists():
            return candidate
    return None


def load_language_meta(language: str, fs=None, prefer_local: bool = True) -> pd.DataFrame:
    """Read one language's metadata columns (no audio) into a DataFrame.

    Uses the local HF cache when available, otherwise streams the needed column
    chunks from the Hub. Parquet is columnar, so the remote path still never
    fetches the embedded audio blobs.
    """
    if prefer_local:
        path = local_path(language)
        if path is not None:
            return pq.ParquetFile(path).read(columns=META_COLUMNS).to_pandas()

    from huggingface_hub import HfFileSystem

    fs = fs or HfFileSystem()
    with fs.open(_remote_path(language), "rb") as fh:
        table = pq.ParquetFile(fh).read(columns=META_COLUMNS)
    return table.to_pandas()


def load_all_meta(languages: list[str] | None = None, verbose: bool = True,
                  prefer_local: bool = True) -> pd.DataFrame:
    """Read metadata for every language config."""
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    frames = []
    for lang in languages or LANGUAGES:
        src = "local" if (prefer_local and local_path(lang)) else "remote"
        df = load_language_meta(lang, fs=fs, prefer_local=prefer_local)
        if verbose:
            print(f"  {lang:12s} {len(df):4d} clips  [{src}]")
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def load_language_audio(language: str, split: str = "test"):
    """Load a language config *with* audio, for Stage 1 inference.

    Downloads and caches the full per-language parquet — 120 MB to 1.4 GB. Do not
    call this from Stage 0.
    """
    from datasets import load_dataset

    return load_dataset(HF_DATASET, language, split=split)


# --------------------------------------------------------------------------- #
# Stage 1 audio access
# --------------------------------------------------------------------------- #

# Verified against the corpus, not assumed: every blob is a WAV header plus
# PCM_16 at 16 kHz mono, and its frame count matches `duration_seconds` exactly.
EXPECTED_SR = 16000


def decode_audio(blob: bytes) -> tuple[np.ndarray, int]:
    """Decode one embedded WAV blob to mono float32.

    Returns ``(samples, sample_rate)``. Resamples only if the corpus ever
    departs from 16 kHz, which it does not today — the branch is a guard, not a
    routine code path.
    """
    import io

    import soundfile as sf

    wav, sr = sf.read(io.BytesIO(blob), dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)  # mono; the corpus ships single-channel downmixes

    if sr != EXPECTED_SR:
        import librosa

        wav = librosa.resample(wav, orig_sr=sr, target_sr=EXPECTED_SR)
        sr = EXPECTED_SR
    return np.ascontiguousarray(wav), sr


def iter_clips(language: str, *, sample_ids: set[str] | None = None,
               limit: int | None = None, with_audio: bool = True):
    """Yield clips for one language, one row group at a time.

    Streams by row group so a 1.4 GB config never lands in memory whole. Pass
    ``sample_ids`` to restrict the yield — that is how the runner resumes without
    re-decoding clips it has already processed.
    """
    path = local_path(language)
    if path is None:
        raise FileNotFoundError(
            f"{language} parquet not in the HF cache. Run scripts/download_dataset.py"
        )

    columns = list(META_COLUMNS) + (["audio"] if with_audio else [])
    pf = pq.ParquetFile(path)
    n = 0
    for rg in range(pf.metadata.num_row_groups):
        for rec in pf.read_row_group(rg, columns=columns).to_pylist():
            if sample_ids is not None and rec["sample_id"] not in sample_ids:
                continue
            if limit is not None and n >= limit:
                return
            if with_audio:
                rec["waveform"], rec["sample_rate"] = decode_audio(rec.pop("audio")["bytes"])
            n += 1
            yield rec
