"""Stage 1 inference — run a system over the corpus, store hypotheses.

Writes `data/hyp/<system>/<language>.parquet`. Scoring is a separate step
(`scripts/score_stage1.py`) so a scoring bug never costs a re-run of GPU work.

Built to survive an unattended overnight run:

- **Shard checkpointing.** Results flush to `<Language>.partNNNN.parquet` every
  `--flush` clips. Parquet cannot be appended to, and holding a language in
  memory until the end means a crash 90 clips in loses all 90. Shards are merged
  into one file per language when the language completes.
- **Resume is automatic.** Re-running skips every `sample_id` already on disk,
  in shards or merged files. Interrupt and restart freely.
- **One bad clip cannot end the run.** Per-clip failures are caught, logged to
  `failures.csv`, and the run continues. CUDA OOM additionally frees the cache
  and retries once — long clips are the usual trigger.
- **Ctrl-C flushes** the current buffer before exiting, so nothing in flight is
  lost.

  uv run python scripts/run_inference.py --all --dry-run
  uv run python scripts/run_inference.py --all
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from constants import DATA_DIR, LANGUAGES  # noqa: E402
from data import iter_clips  # noqa: E402

HYP_DIR = DATA_DIR / "hyp"

SEGMENT_TYPE = pa.list_(pa.struct([
    ("speaker", pa.string()), ("start", pa.float64()),
    ("end", pa.float64()), ("text", pa.string()),
]))
WORD_TYPE = pa.list_(pa.struct([
    ("text", pa.string()), ("speaker", pa.string()),
    ("start", pa.float64()), ("end", pa.float64()),
]))
SCHEMA = pa.schema([
    ("sample_id", pa.string()), ("recording_id", pa.string()),
    ("language", pa.string()), ("dataset_type", pa.string()),
    ("system", pa.string()), ("duration_seconds", pa.float64()),
    ("hyp_segments", SEGMENT_TYPE), ("hyp_words", WORD_TYPE),
    ("word_time_source", pa.string()), ("n_hyp_speakers", pa.int32()),
    ("diar_seconds", pa.float64()), ("asr_seconds", pa.float64()),
    ("wall_seconds", pa.float64()),
])


def lang_dir(system: str) -> Path:
    return HYP_DIR / system


def merged_path(system: str, language: str) -> Path:
    return lang_dir(system) / f"{language}.parquet"


def shard_paths(system: str, language: str) -> list[Path]:
    return sorted(lang_dir(system).glob(f"{language}.part*.parquet"))


def done_ids(system: str, language: str) -> set[str]:
    """Every sample_id already stored for this language, merged or sharded."""
    ids: set[str] = set()
    for path in [merged_path(system, language), *shard_paths(system, language)]:
        if not path.exists():
            continue
        try:
            ids |= set(pq.read_table(path, columns=["sample_id"])["sample_id"].to_pylist())
        except Exception:
            print(f"  WARNING: unreadable, ignoring {path.name}")
    return ids


def flush(rows: list[dict], system: str, language: str) -> None:
    if not rows:
        return
    out = lang_dir(system)
    out.mkdir(parents=True, exist_ok=True)
    n = len(shard_paths(system, language))
    path = out / f"{language}.part{n:04d}.parquet"
    tmp = path.with_suffix(".tmp")
    pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), tmp)
    tmp.replace(path)  # rename is atomic: a shard is never half-written


def consolidate(system: str, language: str) -> None:
    """Merge shards into one file per language once it finishes."""
    shards = shard_paths(system, language)
    if not shards:
        return
    tables = []
    target = merged_path(system, language)
    if target.exists():
        tables.append(pq.read_table(target).cast(SCHEMA))
    tables += [pq.read_table(p).cast(SCHEMA) for p in shards]

    table = pa.concat_tables(tables)
    seen, keep = set(), []
    for i, sid in enumerate(table["sample_id"].to_pylist()):
        if sid not in seen:
            seen.add(sid)
            keep.append(i)
    table = table.take(keep)

    tmp = target.with_suffix(".tmp")
    pq.write_table(table, tmp)
    tmp.replace(target)
    for p in shards:
        p.unlink()
    print(f"  consolidated -> {target.name} ({table.num_rows} clips)")


def progress_dir(system: str) -> Path:
    return lang_dir(system) / ".progress"


def write_progress(system: str, worker_id: int, state: dict) -> None:
    """Publish this worker's counters so the supervisor can draw one bar."""
    d = progress_dir(system)
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"worker{worker_id}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state))
    tmp.replace(path)  # atomic: the supervisor never reads a half-written file


def partition_languages(languages: list[str], n: int) -> list[list[str]]:
    """Split languages across workers so each gets a similar number of HOURS.

    Round-robin by count would be badly unbalanced: Bengali is 12.6 h and
    Kashmiri 1.1 h. Longest-processing-time-first greedy binning gets close to
    optimal for this many items, and the whole run is only as fast as its
    slowest worker.
    """
    meta = pd.read_parquet(DATA_DIR / "clip_meta.parquet")
    hours = meta.groupby("language").duration_seconds.sum().to_dict()
    bins: list[list[str]] = [[] for _ in range(n)]
    loads = [0.0] * n
    for lang in sorted(languages, key=lambda L: -hours.get(L, 0.0)):
        i = loads.index(min(loads))
        bins[i].append(lang)
        loads[i] += hours.get(lang, 0.0)
    return [b for b in bins if b]


def supervise(langs: list[str], args, total_audio: float, total_clips: int) -> int:
    """Run N worker processes over disjoint languages, with one shared bar.

    Process-level, not threads: the profile says we are CPU-bound (GPU sat at
    23% with 4 GB of 12 GB used), and that work is Python-side — audio decode,
    the TorchScript mel front-end, and hundreds of small per-turn ONNX calls.
    Threads would just contend on the GIL. Separate processes each get their own
    interpreter, and they share the GPU fine at this memory footprint.
    """
    import subprocess

    from tqdm import tqdm

    groups = partition_languages(langs, args.workers)
    pdir = progress_dir(args.system)
    pdir.mkdir(parents=True, exist_ok=True)
    for stale in pdir.glob("worker*.json"):
        stale.unlink()

    procs = []
    for i, group in enumerate(groups):
        log = (pdir / f"worker{i}.log").open("w", encoding="utf-8")
        cmd = [sys.executable, str(Path(__file__).resolve()),
               "--system", args.system, "--languages", *group,
               "--device", args.device, "--flush", str(args.flush),
               "--workers", "1", "--worker-id", str(i)]
        if args.limit:
            cmd += ["--limit", str(args.limit)]
        if args.force:
            cmd.append("--force")
        procs.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), log, group))
        print(f"  worker {i}: {len(group):2d} languages — {', '.join(group)}")

    print(f"\nlogs: {pdir}\\worker*.log\n")
    bar = tqdm(total=round(total_audio / 3600.0, 2), unit="h",
               dynamic_ncols=True, smoothing=0.05, desc="corpus",
               bar_format="{l_bar}{bar}| {n:.2f}/{total:.2f}h [{elapsed}<{remaining}] {postfix}")
    try:
        while any(p.poll() is None for p, _, _ in procs):
            time.sleep(2.0)
            done_h, clips, fails = 0.0, 0, 0
            active = []
            for f in sorted(pdir.glob("worker*.json")):
                try:
                    st = json.loads(f.read_text())
                except (json.JSONDecodeError, OSError):
                    continue
                done_h += st.get("audio", 0.0) / 3600.0
                clips += st.get("clips", 0)
                fails += st.get("failures", 0)
                if st.get("language"):
                    active.append(st["language"][:8])
            bar.n = round(min(done_h, bar.total), 2)
            alive = sum(1 for p, _, _ in procs if p.poll() is None)
            bar.set_postfix_str(
                f"{clips}/{total_clips} clips | {alive}/{len(procs)} workers"
                f" | fail {fails} | {','.join(active[:3])}", refresh=False)
            bar.refresh()
    except KeyboardInterrupt:
        bar.write("\ninterrupting workers — partial results are already on disk")
        for p, _, _ in procs:
            p.terminate()
    finally:
        for p, log, _ in procs:
            p.wait()
            log.close()
        bar.close()

    codes = [p.returncode for p, _, _ in procs]
    print(f"\nworker exit codes: {codes}")
    if any(c not in (0, None) for c in codes):
        print(f"a worker exited non-zero — check {pdir}\\worker*.log; re-run to resume")
    return 0


def build_system(name: str, device: str):
    if name == "baseline":
        from asr_diarize import BaselineCascade

        return BaselineCascade(device)
    if name == "oracle_diar":
        from asr_diarize import OracleDiarizationCascade

        return OracleDiarizationCascade(device)
    if name == "whisperx":
        # Must be the .venv-whisperx interpreter — see src/whisperx_system.py.
        # Importing this in the main env would shadow onnxruntime-gpu.
        from whisperx_system import WhisperXCascade

        return WhisperXCascade(device)
    if name == "qwen3":
        # Must be the .venv-qwen3 interpreter — see src/qwen3_system.py. It needs
        # transformers>=5.13, which IndicConformer's remote code cannot run under.
        from qwen3_system import Qwen3Cascade

        return Qwen3Cascade(device)
    if name == "qwen3_oracle":
        # Supplies the qwen3 system's own WDER floor; the IndicConformer oracle's
        # floor does not transfer across recognizers. Same interpreter as qwen3.
        from qwen3_system import Qwen3OracleCascade

        return Qwen3OracleCascade(device)
    if name == "diarizen":
        # Second diarizer. Turns come from scripts/run_diarizen.py (its own
        # interpreter); only the frozen ASR runs here.
        from stored_diar_system import StoredDiarizationCascade

        return StoredDiarizationCascade(device)
    raise ValueError(f"unknown system: {name}")


def to_row(rec: dict, hyp, system_name: str, wall: float) -> dict:
    return {
        "sample_id": rec["sample_id"],
        "recording_id": rec["recording_id"],
        "language": rec["language"],
        "dataset_type": rec["dataset_type"],
        "system": system_name,
        "duration_seconds": float(rec["duration_seconds"]),
        "hyp_segments": [
            {"speaker": s.speaker, "start": s.start, "end": s.end, "text": s.text}
            for s in hyp.segments
        ],
        "hyp_words": [
            {"text": w.text, "speaker": w.speaker, "start": w.start, "end": w.end}
            for w in hyp.words
        ],
        "word_time_source": hyp.word_time_source,
        "n_hyp_speakers": hyp.n_speakers,
        "diar_seconds": hyp.diar_seconds,
        "asr_seconds": hyp.asr_seconds,
        "wall_seconds": wall,
    }


def run_clip(system, rec: dict):
    """One clip, with an OOM retry. Long clips are what trigger it."""
    import torch

    try:
        return system.run_record(rec) if hasattr(system, "run_record") \
            else system.run(rec["waveform"], rec["language"])
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        print("      CUDA OOM — cache cleared, retrying once", flush=True)
        return system.run_record(rec) if hasattr(system, "run_record") \
            else system.run(rec["waveform"], rec["language"])


def run_language(system, language: str, args, progress: dict) -> int:
    """Process one language. `progress['bar']` is the shared corpus-wide bar."""
    done = set() if args.force else done_ids(system.name, language)
    bar = progress["bar"]
    buffer: list[dict] = []
    added = 0
    t_lang = time.perf_counter()

    def say(msg: str) -> None:
        """Print without tearing the bar apart."""
        bar.write(msg) if bar is not None else print(msg, flush=True)

    try:
        for rec in iter_clips(language, limit=args.limit):
            if rec["sample_id"] in done:
                continue
            dur = rec["duration_seconds"]
            t0 = time.perf_counter()
            try:
                hyp = run_clip(system, rec)
            except Exception as exc:  # noqa: BLE001 — never abort the run
                say(f"    {rec['sample_id']:<22} FAILED {type(exc).__name__}: {str(exc)[:80]}")
                progress["failures"].append({
                    "sample_id": rec["sample_id"], "language": language,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc()[-1500:],
                })
                if bar is not None:
                    bar.update(dur / 3600.0)  # keep the bar honest about work seen
                continue
            wall = time.perf_counter() - t0

            buffer.append(to_row(rec, hyp, system.name, wall))
            added += 1
            progress["audio"] += dur
            progress["wall"] += wall
            progress["clips"] += 1

            if args.verbose:
                say(f"    {rec['sample_id']:<22} {dur:6.1f}s  {wall:5.1f}s  "
                    f"RTF {wall/max(dur,1e-9):.3f}  turns {len(hyp.segments):3d}  "
                    f"spk {hyp.n_speakers}")

            if bar is not None:
                bar.update(dur / 3600.0)
                bar.set_postfix_str(
                    f"{language[:9]} | {progress['clips']}/{progress['total_clips']} clips"
                    f" | RTF {progress['wall']/max(progress['audio'],1e-9):.3f}"
                    f" | fail {len(progress['failures'])}",
                    refresh=False,
                )

            if progress.get("worker_id") is not None:
                write_progress(system.name, progress["worker_id"], {
                    "audio": progress["audio"], "clips": progress["clips"],
                    "failures": len(progress["failures"]), "language": language,
                })

            if len(buffer) >= args.flush:
                flush(buffer, system.name, language)
                buffer = []
                say(f"      [checkpoint] {language}: {added} clips saved")
    except KeyboardInterrupt:
        flush(buffer, system.name, language)
        raise

    flush(buffer, system.name, language)
    consolidate(system.name, language)
    if added:
        say(f"  {language}: +{added} clips in {(time.perf_counter()-t_lang)/60:.1f} min")
    return added


def plan(languages: list[str], system_name: str, force: bool) -> tuple[float, int, list]:
    """What is left to do, without loading a model."""
    meta = pd.read_parquet(DATA_DIR / "clip_meta.parquet")
    rows, total_audio, total_clips = [], 0.0, 0
    for lang in languages:
        g = meta[meta.language == lang]
        done = set() if force else done_ids(system_name, lang)
        todo = g[~g.sample_id.isin(done)]
        rows.append({"language": lang, "clips_total": len(g), "done": len(g) - len(todo),
                     "todo": len(todo), "hours_todo": todo.duration_seconds.sum() / 3600})
        total_audio += todo.duration_seconds.sum()
        total_clips += len(todo)
    return total_audio, total_clips, rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", default="baseline")
    ap.add_argument("--languages", nargs="+", metavar="LANG")
    ap.add_argument("--all", action="store_true", help="all 22 languages")
    ap.add_argument("--limit", type=int, help="max clips per language (dev loop)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--flush", type=int, default=10, help="checkpoint every N clips")
    ap.add_argument("--force", action="store_true", help="ignore stored results, redo")
    ap.add_argument("--dry-run", action="store_true", help="show the plan, run nothing")
    ap.add_argument("--workers", type=int, default=1,
                    help="parallel worker processes sharing the GPU (default 1). "
                         "The GPU is only ~23%% utilised by one worker at ~4 GB peak, "
                         "so 3 fits in 12 GB and pushes utilisation toward 80%%.")
    ap.add_argument("--worker-id", type=int, default=None,
                    help=argparse.SUPPRESS)  # set by the supervisor, not by hand
    ap.add_argument("--verbose", "-v", action="store_true",
                    help="print a line per clip as well as the progress bar")
    ap.add_argument("--rtf", type=float, default=0.08, help="RTF estimate for the ETA")
    args = ap.parse_args()

    if args.all:
        langs = list(LANGUAGES)
    elif args.languages:
        langs = []
        for name in args.languages:
            match = next((L for L in LANGUAGES if L.lower() == name.lower()), None)
            if not match:
                print(f"ERROR: unknown language {name!r}")
                return 2
            langs.append(match)
    else:
        ap.print_help()
        return 2

    audio, clips, rows = plan(langs, args.system, args.force)
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    print(f"\nremaining: {clips} clips, {audio/3600:.1f} h audio")
    print(f"estimated: {audio*args.rtf/3600:.1f} h at RTF {args.rtf}")
    if args.dry_run:
        print("\n(dry run — nothing executed)")
        return 0
    if clips == 0:
        print("nothing to do.")
        return 0

    # Supervisor mode: fan out to worker processes, each owning whole languages.
    # A worker re-enters this script with --worker-id set and takes the path below.
    if args.workers > 1 and args.worker_id is None:
        print(f"\nsplitting {len(langs)} languages across {args.workers} workers "
              f"(balanced by hours)\n")
        return supervise(langs, args, audio, clips)

    system = build_system(args.system, args.device)
    print(f"\nsystem '{system.name}' loaded, checkpointing every {args.flush} clips\n")

    from tqdm import tqdm

    # Progress is tracked in HOURS OF AUDIO, not clips: clips run from 3.8 s to
    # 3,622 s, so a clip-counting bar would crawl through Bengali and sprint
    # through Kashmiri. Hours make the ETA mean something.
    bar = None if args.worker_id is not None else tqdm(
        total=round(audio / 3600.0, 2), unit="h", unit_scale=False,
        dynamic_ncols=True, smoothing=0.05,
        bar_format="{l_bar}{bar}| {n:.2f}/{total:.2f}h [{elapsed}<{remaining}] {postfix}",
        desc="corpus",
    )
    progress = {"audio": 0.0, "wall": 0.0, "total_audio": audio, "clips": 0,
                "total_clips": clips, "failures": [], "bar": bar,
                "worker_id": args.worker_id}
    t0 = time.perf_counter()
    total = 0
    try:
        for i, lang in enumerate(langs, 1):
            if bar is not None:
                bar.set_description(f"[{i}/{len(langs)}] {lang}")
            else:
                print(f"[{i}/{len(langs)}] {lang}", flush=True)
            total += run_language(system, lang, args, progress)
    except KeyboardInterrupt:
        bar.write("\ninterrupted — everything completed so far is on disk; re-run to resume")
    finally:
        bar.close()
        if progress["failures"]:
            fp = lang_dir(args.system) / "failures.csv"
            pd.DataFrame(progress["failures"]).to_csv(
                fp, mode="a", header=not fp.exists(), index=False)
            print(f"\n{len(progress['failures'])} clip failures logged to {fp}")

    print(f"\n{total} clips in {(time.perf_counter()-t0)/60:.1f} min")
    if progress["audio"]:
        print(f"overall RTF {progress['wall']/progress['audio']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
