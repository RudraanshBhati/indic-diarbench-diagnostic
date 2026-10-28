"""Re-run the baseline diarizer and keep what it normally throws away.

    $env:PYTHONUTF8="1"
    .venv/Scripts/python.exe scripts/extract_diar_uncertainty.py --all --dry-run
    .venv/Scripts/python.exe scripts/extract_diar_uncertainty.py --all

Runs in `.venv` on the GPU. Diarization only, no ASR: about 1.7 h for the corpus
going by the stored `diar_seconds`. Resumable — one `.npz` per clip under
`data/diar_uncertainty/<Language>/`, written atomically; re-run to continue.

**This does not produce a new system and must not change the baseline.** The
pipeline is loaded by the same `PyannoteDiarizer` the baseline used and called
the same way; the only differences are a read-only `hook` and
`return_embeddings=True`, neither of which alters the output. That is not taken
on trust: every clip's turns are compared against the stored baseline turns in
`data/hyp/baseline/`, the result is saved with the clip, and the run ends with a
count. If any clip differs, the uncertainty describes a *different* diarization
from the one every published number was scored on — do not use it; find out why.

The posterior comes from a second forward pass of the same segmentation model
with powerset conversion switched off, run *after* the pipeline has returned.
The pipeline's own pass yields hard labels only, and reaching into it for the
soft scores would mean modifying the thing being measured.
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from constants import DATA_DIR, LANGUAGES  # noqa: E402
from data import iter_clips  # noqa: E402
from uncertainty import (  # noqa: E402
    assignment_margins, centroid_min_distance, posterior_entropy, span_mean,
)

OUT_DIR = DATA_DIR / "diar_uncertainty"
BASELINE_DIR = DATA_DIR / "hyp" / "baseline"
SAMPLE_RATE = 16000


def clip_path(language: str, sample_id: str) -> Path:
    return OUT_DIR / language / f"{sample_id}.npz"


def stored_turns(language: str) -> dict[str, list[tuple[str, float, float]]]:
    """The baseline's turns, as scored — what this run has to reproduce."""
    df = pd.read_parquet(BASELINE_DIR / f"{language}.parquet",
                         columns=["sample_id", "hyp_segments"])
    return {sid: [(s["speaker"], float(s["start"]), float(s["end"])) for s in segs]
            for sid, segs in zip(df.sample_id, df.hyp_segments)}


def compare_turns(new, old) -> tuple[bool, float]:
    """(bit-identical, largest boundary difference in seconds; inf if structure differs)."""
    if len(new) != len(old) or any(a[0] != b[0] for a, b in zip(new, old)):
        return False, float("inf")
    if not new:
        return True, 0.0
    dt = max(max(abs(a[1] - b[1]), abs(a[2] - b[2])) for a, b in zip(new, old))
    return dt == 0.0, dt


class UncertaintyExtractor:
    def __init__(self, device: str = "cuda"):
        from pyannote.audio import Inference

        from asr_diarize import PyannoteDiarizer

        self.diarizer = PyannoteDiarizer(device)
        self.pipeline = self.diarizer.pipeline
        seg = self.pipeline._segmentation
        # Same model object, same chunking; only the powerset->multilabel argmax
        # is skipped, so the output is the log-posterior the pipeline discards.
        self.soft = Inference(
            seg.model, duration=seg.duration, step=seg.step, skip_aggregation=True,
            skip_conversion=True, batch_size=seg.batch_size, device=self.diarizer.device)
        self.frames = seg.model.receptive_field

    def _aggregate(self, per_chunk: np.ndarray, window) -> np.ndarray:
        """Average a (chunks, frames) quantity over overlapping chunks -> (frames,)."""
        from pyannote.audio import Inference
        from pyannote.core import SlidingWindowFeature

        agg = Inference.aggregate(
            SlidingWindowFeature(per_chunk[..., None].astype(np.float32), window),
            self.frames, hamming=False, missing=0.0, skip_average=False)
        return agg.data[:, 0]

    def run(self, wav: np.ndarray) -> dict:
        import torch

        audio = {"waveform": torch.from_numpy(wav).unsqueeze(0), "sample_rate": SAMPLE_RATE}
        captured: dict = {}

        def hook(name, artefact, file=None, **_):
            # Progress callbacks reuse the step name with artefact=None.
            if artefact is not None and name in ("segmentation", "embeddings"):
                captured[name] = artefact

        result = self.pipeline(audio, hook=hook, return_embeddings=True)
        annotation, centroids = result if isinstance(result, tuple) else (result, None)
        turns = [(str(spk), float(t.start), float(t.end))
                 for t, _, spk in annotation.itertracks(yield_label=True) if t.end > t.start]

        log_probs = self.soft(audio)
        entropy, low_conf = posterior_entropy(log_probs.data)
        window = log_probs.sliding_window
        frame_entropy = self._aggregate(entropy, window)
        frame_low_conf = self._aggregate(low_conf, window)

        segmentation = captured["segmentation"]
        count = segmentation.data.sum(axis=2)
        mean = self._aggregate(count, segmentation.sliding_window)
        mean_sq = self._aggregate(count ** 2, segmentation.sliding_window)
        frame_count_var = np.clip(mean_sq - mean ** 2, 0.0, None)

        active = segmentation.data.sum(axis=1) > 0
        embeddings = captured.get("embeddings")
        if embeddings is None or centroids is None:
            # pyannote exits early when no speaker is ever active.
            d1 = d2 = np.zeros(0)
            unembeddable, centroids = 0.0, np.zeros((0, 0))
        else:
            d1, d2, unembeddable = assignment_margins(embeddings, centroids, active)

        f0 = self.frames.start + 0.5 * self.frames.duration
        step = self.frames.step
        return {
            "turn_speaker": np.array([t[0] for t in turns], dtype=str),
            "turn_start": np.array([t[1] for t in turns]),
            "turn_end": np.array([t[2] for t in turns]),
            "turn_entropy": np.array([span_mean(frame_entropy, f0, step, t[1], t[2]) for t in turns]),
            "turn_count_var": np.array([span_mean(frame_count_var, f0, step, t[1], t[2]) for t in turns]),
            # float16 is ample for quantities in [0, ~2] and keeps the corpus near 150 MB.
            "frame_entropy": frame_entropy.astype(np.float16),
            "frame_low_conf": frame_low_conf.astype(np.float16),
            "frame_count_var": frame_count_var.astype(np.float16),
            "frame_start": np.float64(f0), "frame_step": np.float64(step),
            "emb_d1": d1.astype(np.float32), "emb_d2": d2.astype(np.float32),
            "unembeddable_frac": np.float64(unembeddable),
            "centroid_dist_min": np.float64(centroid_min_distance(np.asarray(centroids))),
            "centroids": np.asarray(centroids, dtype=np.float32),
            "posterior_row_sum_error": np.float64(
                np.abs(np.exp(log_probs.data).sum(axis=-1) - 1.0).max()),
        }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--languages", nargs="+", metavar="LANG")
    ap.add_argument("--all", action="store_true", help="all 22 languages")
    ap.add_argument("--limit", type=int, help="max clips per language (smoke test)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--force", action="store_true", help="redo clips already stored")
    ap.add_argument("--dry-run", action="store_true", help="show the plan, run nothing")
    args = ap.parse_args()

    langs = LANGUAGES if args.all else (args.languages or [])
    if not langs:
        ap.error("pass --all or --languages")

    plan, baseline = [], {}
    for lang in langs:
        baseline[lang] = stored_turns(lang)
        ids = list(baseline[lang])[: args.limit] if args.limit else list(baseline[lang])
        todo = [s for s in ids if args.force or not clip_path(lang, s).exists()]
        plan.append((lang, set(todo)))
        print(f"  {lang:<12} {len(todo):4d} to do, {len(ids) - len(todo):4d} stored")
    total = sum(len(t) for _, t in plan)
    print(f"\n{total} clips to process")
    if args.dry_run or total == 0:
        return 0

    from tqdm import tqdm

    extractor = UncertaintyExtractor(args.device)
    bar = tqdm(total=total, unit="clip", dynamic_ncols=True)
    identical, differing, failures = 0, [], []
    t0 = time.perf_counter()
    try:
        for lang, todo in plan:
            if not todo:
                continue
            (OUT_DIR / lang).mkdir(parents=True, exist_ok=True)
            bar.set_description(lang)
            for rec in iter_clips(lang, sample_ids=todo):
                sid = rec["sample_id"]
                try:
                    out = extractor.run(rec["waveform"])
                except Exception as exc:  # noqa: BLE001 — never abort the run
                    failures.append((sid, f"{type(exc).__name__}: {exc}"))
                    bar.write(f"  {sid} FAILED {type(exc).__name__}: {str(exc)[:100]}\n"
                              f"{traceback.format_exc()[-600:]}")
                    bar.update(1)
                    continue

                new = list(zip(out["turn_speaker"].tolist(), out["turn_start"].tolist(),
                               out["turn_end"].tolist()))
                same, dt = compare_turns(new, baseline[lang][sid])
                out["matches_baseline"] = np.bool_(same)
                out["max_boundary_diff"] = np.float64(dt)
                if same:
                    identical += 1
                else:
                    differing.append((sid, dt))
                    bar.write(f"  {sid} DIFFERS from stored baseline (max boundary diff {dt})")

                path = clip_path(lang, sid)
                tmp = path.with_suffix(".tmp.npz")
                np.savez_compressed(tmp, **out)
                tmp.replace(path)  # atomic: a clip file is never half-written
                bar.update(1)
    except KeyboardInterrupt:
        bar.write("\ninterrupted — everything completed so far is on disk; re-run to resume")
    finally:
        bar.close()

    done = identical + len(differing)
    print(f"\n{done} clips in {(time.perf_counter() - t0) / 60:.1f} min, {len(failures)} failed")
    print(f"bit-identical to the stored baseline: {identical}/{done}")
    if differing:
        print("DIFFERING CLIPS — the uncertainty for these does not describe the scored "
              "baseline:")
        for sid, dt in differing[:20]:
            print(f"  {sid}  max boundary diff {dt}")
    return 1 if differing or failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
