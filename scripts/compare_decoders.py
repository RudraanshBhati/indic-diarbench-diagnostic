"""Decide the frozen baseline's decoder: IndicConformer CTC vs RNN-T (§3.7).

This is a **frozen-baseline parameter** — CLAUDE.md forbids changing it after
Stage 1, so it is measured before, not tuned after.

Scored on ORACLE segments (reference boundaries), so diarization contributes
nothing and the comparison isolates the decoder. Sampling is stratified by
language family and resource level, and paired: both decoders see exactly the
same audio.

The trade-off being priced:
  CTC   — word timestamps free, from its own greedy path over its own emissions
  RNN-T — no timestamps at all (`_rnnt_decode` returns text only), but drops
          CTC's conditional-independence assumption, so usually more accurate

If RNN-T wins by enough to matter, the answer is not "switch" but "RNN-T for
text, CTC emissions for alignment" — which costs a second ASR pass.

  uv run python scripts/compare_decoders.py --per-language 80
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from asr_diarize import IndicConformerAsr  # noqa: E402
from constants import DATA_DIR, INDICCONFORMER_LANG  # noqa: E402
from data import iter_clips  # noqa: E402
from normalize import normalize  # noqa: E402
from rttm import segments_from_record  # noqa: E402

# Spans all four language families and both ends of the resource range.
LANGUAGES = ["Hindi", "Bengali", "Tamil", "Kashmiri", "Santali", "Manipuri"]

MIN_SEG_SEC = 1.0
SEED = 20260823


def sample_segments(language: str, n: int, rng: random.Random):
    """Reference segments with enough content to score, spread across clips."""
    pool = []
    for rec in iter_clips(language):
        wav = rec["waveform"]
        for s in segments_from_record(rec):
            if s.duration < MIN_SEG_SEC:
                continue
            if len(normalize(s.text).split()) < 2:
                continue  # tag-only or single token: WER is 0 or 1, no signal
            pool.append((rec["sample_id"], s, wav))
        if len(pool) > n * 6:
            break
    rng.shuffle(pool)
    return pool[:n]


def counts(ref: str, hyp: str) -> tuple[int, int, int, int]:
    """(word errors, ref words, char errors, ref chars) for pooled rates."""
    import jiwer

    r, h = normalize(ref), normalize(hyp)
    if not r:
        return 0, 0, 0, 0
    w = jiwer.process_words(r, h)
    n_w = w.substitutions + w.deletions + w.insertions
    c = jiwer.process_characters(r, h)
    n_c = c.substitutions + c.deletions + c.insertions
    return n_w, len(r.split()), n_c, len(r.replace(" ", ""))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-language", type=int, default=80)
    ap.add_argument("--languages", nargs="+", default=LANGUAGES)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    rng = random.Random(SEED)
    asr = IndicConformerAsr(args.device)
    print(f"decoder comparison — {args.per_language} segments x "
          f"{len(args.languages)} languages, seed {SEED}\n")

    rows = []
    for lang in args.languages:
        code = INDICCONFORMER_LANG[lang]
        picked = sample_segments(lang, args.per_language, rng)
        print(f"{lang:10s} {len(picked):4d} segments", end="", flush=True)

        t_lang = time.perf_counter()
        for sid, seg, wav in picked:
            chunk = torch.from_numpy(np.ascontiguousarray(
                wav[int(seg.start * 16000):int(seg.end * 16000)])).unsqueeze(0)

            t0 = time.perf_counter()
            with torch.inference_mode():
                ctc = asr.model(chunk, code, "ctc")
            t_ctc = time.perf_counter() - t0

            t0 = time.perf_counter()
            try:
                with torch.inference_mode():
                    rnnt = asr.model(chunk, code, "rnnt")
                failed = False
            except Exception:
                rnnt, failed = "", True
            t_rnnt = time.perf_counter() - t0

            cw, nw, cc, nc = counts(seg.text, ctc)
            rw, _, rc, _ = counts(seg.text, rnnt)
            rows.append(dict(
                language=lang, sample_id=sid, dur=seg.duration, ref_words=nw,
                ref_chars=nc, ctc_werr=cw, rnnt_werr=rw, ctc_cerr=cc,
                rnnt_cerr=rc, t_ctc=t_ctc, t_rnnt=t_rnnt, rnnt_failed=failed,
            ))
        print(f"   {time.perf_counter() - t_lang:6.1f}s")

    df = pd.DataFrame(rows)
    out = DATA_DIR / "decoder_comparison.parquet"
    df.to_parquet(out, index=False)

    def pooled(g, dec, unit):
        denom = g[f"ref_{unit}s"].sum()
        return 100 * g[f"{dec}_{unit[0]}err"].sum() / denom if denom else float("nan")

    print("\n" + "=" * 76)
    print("POOLED error rates (total errors / total reference units)")
    print("=" * 76)
    print(f"{'language':11s} {'n':>4s} {'WER_ctc':>8s} {'WER_rnnt':>9s} {'ΔWER':>7s} "
          f"{'CER_ctc':>8s} {'CER_rnnt':>9s} {'ΔCER':>7s}")
    for lang, g in df.groupby("language", sort=False):
        wc, wr = pooled(g, "ctc", "word"), pooled(g, "rnnt", "word")
        cc, cr = pooled(g, "ctc", "char"), pooled(g, "rnnt", "char")
        print(f"{lang:11s} {len(g):4d} {wc:8.2f} {wr:9.2f} {wr-wc:+7.2f} "
              f"{cc:8.2f} {cr:9.2f} {cr-cc:+7.2f}")

    wc, wr = pooled(df, "ctc", "word"), pooled(df, "rnnt", "word")
    cc, cr = pooled(df, "ctc", "char"), pooled(df, "rnnt", "char")
    print("-" * 76)
    print(f"{'OVERALL':11s} {len(df):4d} {wc:8.2f} {wr:9.2f} {wr-wc:+7.2f} "
          f"{cc:8.2f} {cr:9.2f} {cr-cc:+7.2f}")

    # Clips share recordings and segments share clips, so resample whole clips
    # rather than segments -- segment-level resampling would understate the CI.
    clips = df.sample_id.unique()
    boot = []
    brng = np.random.default_rng(SEED)
    for _ in range(2000):
        pick = brng.choice(clips, size=len(clips), replace=True)
        s = pd.concat([df[df.sample_id == c] for c in pick])
        if s.ref_words.sum():
            boot.append(100 * (s.rnnt_werr.sum() - s.ctc_werr.sum()) / s.ref_words.sum())
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"\nΔWER (RNN-T − CTC) = {wr-wc:+.2f} pp   "
          f"95% CI [{lo:+.2f}, {hi:+.2f}]  (2000x cluster bootstrap by clip)")
    print(f"negative favours RNN-T. CI excludes 0: {'YES' if hi < 0 or lo > 0 else 'NO'}")

    print(f"\nRNN-T failures: {int(df.rnnt_failed.sum())}/{len(df)}")
    print(f"time per segment: CTC {df.t_ctc.mean():.3f}s   RNN-T {df.t_rnnt.mean():.3f}s "
          f"({df.t_rnnt.mean()/max(df.t_ctc.mean(),1e-9):.2f}x)")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
