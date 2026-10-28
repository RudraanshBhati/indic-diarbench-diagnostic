"""Robustness: does a recognizer swap change the propagation conclusions? (§6.9)

Compares one system against the frozen baseline **on the clips they share**, and
prints the table the manuscript reports. Until now those numbers were computed
ad hoc and nothing regenerated them; this script is the missing step.

    uv run python scripts/robustness_compare.py --system whisperx
    uv run python scripts/robustness_compare.py --system qwen3

What makes the comparison controlled
------------------------------------
Both systems must run over the *same* diarization, so that any change in the
correlations is attributable to the recognizer alone. The script checks this
rather than assuming it, and says which way the check came out:

* `whisperx` re-runs pyannote 3.1 and the timeline came out bit-identical — a
  property that had to be verified, and that `pyannote.audio` 4.x would silently
  have broken by swapping both the checkpoint and the clustering algorithm.
* `qwen3` reads the baseline's **stored** turns and re-transcribes them, so the
  timeline is identical by construction and cannot diverge.

If per-clip DER differs at all, the comparison is not a controlled ASR swap and
the script says so instead of quietly printing a table.

Floor correction
----------------
WDER has a non-zero measurement floor that scales with how many words the
recognizer emits (CLAUDE.md: r = +0.680 against WER), so **the floor is a
property of the system, not of the corpus** and one system's oracle cannot
correct another's. Correction is applied only where that system's own
oracle run exists — `data/clip_scores_<system>_oracle.parquet` — and the raw
correlations are printed either way, labelled.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from constants import DATA_DIR  # noqa: E402
from stats import _pearson, cluster_bootstrap_ci, wder_floor_correction  # noqa: E402

REPORTS = Path(__file__).resolve().parent.parent / "reports"

#: Where each system's scores live. Scoring writes these via score_stage1.py.
SCORES = {
    "baseline": "clip_scores.parquet",
    "oracle_diar": "clip_scores_oracle.parquet",
    "whisperx": "clip_scores_whisperx.parquet",
    "qwen3": "clip_scores_qwen3.parquet",
    "qwen3_oracle": "clip_scores_qwen3_oracle.parquet",
    "sarvam_api": "clip_scores_sarvam_api.parquet",
}

#: The four relationships the robustness claim rests on. `wder_col` is swapped
#: for the floor-corrected column when that system's own oracle is available.
PAIRS = [("der", "wer"), ("der", "WDER"), ("confusion", "WDER"),
         ("miss", "WDER"), ("false_alarm", "WDER")]

#: Languages whose output for a given system is fit to analyse. This is a
#: correctness guard, not a convenience.
#:
#: WhisperX has hypotheses for 4 languages but is usable on **2**. Whisper
#: large-v3 *translates to English* rather than transcribing Telugu and
#: Malayalam despite `task="transcribe"` and an explicit language code; the
#: wav2vec2 aligner, whose vocabulary is native-script, then deletes the English,
#: so Malayalam returns 11 words across 42 clips. Those rows are not a hard
#: language — they are a system that performed a different task, and pooling them
#: into a correlation silently drags it down: including all four gives
#: DER->WDER +0.520 against +0.717 on the usable pair.
#:
#: A system absent from this map is unrestricted.
USABLE = {
    "whisperx": ("Hindi", "Urdu"),
}


def load(system: str) -> pd.DataFrame:
    path = DATA_DIR / SCORES.get(system, f"clip_scores_{system}.parquet")
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found — score it first:\n"
            f"  uv run python scripts/score_stage1.py --system {system} --out {path}")
    return pd.read_parquet(path)


def maybe_floor_correct(df: pd.DataFrame, system: str) -> tuple[pd.DataFrame, str]:
    """Return (frame, wder column). Uses the system's OWN oracle, or none."""
    oracle_name = "oracle_diar" if system == "baseline" else f"{system}_oracle"
    path = DATA_DIR / SCORES.get(oracle_name, f"clip_scores_{oracle_name}.parquet")
    if not path.exists():
        return df, "wder"
    oracle = pd.read_parquet(path)
    shared = set(df.sample_id) & set(oracle.sample_id)
    if len(shared) < len(df):
        print(f"    note: {system} oracle covers {len(shared)}/{len(df)} clips; "
              "correcting only where available")
    out = wder_floor_correction(df, oracle, metrics=("wder",))
    if "wder_excess" not in out.columns or out.wder_excess.isna().all():
        return df, "wder"
    return out, "wder_excess"


def correlations(df: pd.DataFrame, wder_col: str) -> dict[str, tuple]:
    out = {}
    for x, y in PAIRS:
        ycol = wder_col if y == "WDER" else y
        if x not in df.columns or ycol not in df.columns:
            continue
        sub = df[[x, ycol, "recording_id"]].dropna()
        if len(sub) < 3:
            continue
        out[f"{x} -> {y}"] = cluster_bootstrap_ci(sub, _pearson(x, ycol))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", required=True, help="whisperx / qwen3 / ...")
    ap.add_argument("--baseline", default="baseline")
    ap.add_argument("--languages", nargs="+", metavar="LANG",
                    help="restrict to these languages. For whisperx this MUST be "
                         "Hindi and Urdu — see USABLE below.")
    ap.add_argument("--all-languages", action="store_true",
                    help="override the usable-language restriction and include "
                         "languages known to be broken for this system")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    base = load(args.baseline)
    other = load(args.system)

    langs = args.languages
    if langs is None and not args.all_languages and args.system in USABLE:
        langs = list(USABLE[args.system])
        print(f"restricting to the languages {args.system} is usable on: "
              f"{', '.join(langs)}  (--all-languages to override; see USABLE)")
    if langs:
        wanted = {L.lower() for L in langs}
        base = base[base.language.str.lower().isin(wanted)]
        other = other[other.language.str.lower().isin(wanted)]

    shared = sorted(set(base.sample_id) & set(other.sample_id))
    if not shared:
        print("no clips in common")
        return 1
    base = base[base.sample_id.isin(shared)].sort_values("sample_id").reset_index(drop=True)
    other = other[other.sample_id.isin(shared)].sort_values("sample_id").reset_index(drop=True)

    print(f"{len(shared)} shared clips   {other.recording_id.nunique()} recordings   "
          f"{other.duration_seconds.sum()/3600:.2f} h   "
          f"languages {sorted(other.language.unique())}")

    # --- the control ------------------------------------------------------- #
    dmax = float((base.der.values - other.der.values).__abs__().max())
    identical = dmax < 1e-9
    print(f"\ndiarization control: max |DER(baseline) - DER({args.system})| = {dmax:.2e}"
          f"  ->  {'IDENTICAL' if identical else 'DIFFERENT'}")
    if not identical:
        print("  WARNING: the diarization differs, so this is not a controlled ASR\n"
              "  swap and the correlations below confound recognizer with diarizer.")

    # --- recognition quality, both reference variants ---------------------- #
    def pooled_wer(d, suffix=""):
        s, dl, i, n = (f"n_sub{suffix}", f"n_del{suffix}", f"n_ins{suffix}",
                       f"n_ref_words{suffix}")
        if n not in d.columns:
            return float("nan")
        return 100 * (d[s] + d[dl] + d[i]).sum() / d[n].sum()

    print("\nrecognition quality on these clips (pooled):")
    print(f"  {'system':12s} {'WER raw':>9s} {'WER nogloss':>12s} {'cpWER raw':>10s} "
          f"{'WDER raw':>9s}")
    for name, d in ((args.baseline, base), (args.system, other)):
        cp = 100 * d.cp_errors.sum() / d.cp_length.sum()
        wd = 100 * d.n_wrong_spk_words.sum() / d.n_scored_words.sum()
        print(f"  {name:12s} {pooled_wer(d):9.2f} {pooled_wer(d, '_native'):12.2f} "
              f"{cp:10.2f} {wd:9.2f}")

    # --- the propagation correlations -------------------------------------- #
    rows = []
    print("\npropagation correlations (Pearson, recording-clustered 95% CI):")
    for name, d in ((args.baseline, base), (args.system, other)):
        d2, wcol = maybe_floor_correct(d, name)
        label = "floor-corrected" if wcol != "wder" else "RAW (no oracle for this system)"
        print(f"\n  {name}  [WDER: {label}]")
        for rel, (point, lo, hi) in correlations(d2, wcol).items():
            print(f"    {rel:24s} {point:+.3f}  [{lo:+.3f}, {hi:+.3f}]")
            rows.append({"system": name, "relation": rel, "wder_variant": wcol,
                         "r": point, "lo": lo, "hi": hi, "n_clips": len(d2)})

    df = pd.DataFrame(rows)
    out = Path(args.out) if args.out else REPORTS / f"robustness_{args.system}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.round(4).to_csv(out, index=False)
    print(f"\nwrote {out}")

    print("\nRead this as: the qualitative claims survive if DER->WDER stays well\n"
          "above DER->WER and confusion remains the dominant component. A smaller\n"
          "absolute r is not a failure — a different recognizer changes the\n"
          "variance of the downstream metric, not the direction of propagation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
