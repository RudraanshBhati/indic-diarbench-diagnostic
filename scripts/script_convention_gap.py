"""The parenthetical-gloss artifact: how much of our WER is annotation convention? (§9)

The released `annotated_transcript` writes the native-script word followed by its
English original in parentheses:

    Hindi   उस टाइम(time) के ... राइटिंग्स(writings) ... एनहांस(enhance)
    Tamil   ஃபர்ஸ்ட்(First) ... டோன்(Tone)ல ... எஸ்(Yes) மேம்(Ma'am)

`normalize` does not treat "(" as a bracket, so the parentheses are dropped as
ordinary punctuation and one spoken word becomes two reference tokens. No
recognizer emits the second one.

What this script establishes
----------------------------
1. **Prevalence.** Share of reference tokens that are glosses, per language.
2. **That they are unattainable.** Error rate on gloss tokens, which comes out at
   exactly 100.00% for a system that cannot emit Latin at all. An exactly-100%
   rate is the signature of an artifact; real acoustic error never is.
3. **The size of the correction.** WER against the raw reference (primary, and
   what the benchmark scored) beside WER against the gloss-stripped reference.

Kashmiri is the built-in control: it uses no glosses, so its two WERs must be
identical. If they ever differ, this script is wrong.

Why raw stays primary
---------------------
Sarvam's own API output, scored by us, reproduces their published cpWER on two
languages (Hindi 28.81 vs 31, Tamil 46.31 vs 48) **only with the glosses
counted**; stripped, the same runs give 18.55 and 31.72. So the published Table 3
was computed against the raw field, and raw is what keeps our numbers comparable
to it. The stripped column is the honest absolute measure, reported beside it.

    uv run python scripts/script_convention_gap.py --system baseline
    uv run python scripts/script_convention_gap.py --system qwen3 --languages Hindi

Writes `reports/script_convention_gap.csv`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import jiwer  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from constants import DATA_DIR, LANGUAGES  # noqa: E402
from data import iter_clips  # noqa: E402
from normalize import GLOSS_PATTERN, normalize, strip_gloss, token_script  # noqa: E402
from rttm import segments_from_record  # noqa: E402

REPORTS = Path(__file__).resolve().parent.parent / "reports"


def hypotheses(system: str, language: str) -> dict[str, str]:
    """Whole-clip hypothesis text. Reads shards too, so this can run against a
    language that is still being inferred."""
    root = DATA_DIR / "hyp" / system
    out: dict[str, str] = {}
    for path in sorted(root.glob(f"{language}.parquet")) + \
            sorted(root.glob(f"{language}.part*.parquet")):
        t = pq.read_table(path, columns=["sample_id", "hyp_segments"]).to_pydict()
        for sid, segs in zip(t["sample_id"], t["hyp_segments"]):
            out.setdefault(sid, " ".join(s["text"] for s in segs if s["text"]))
    return out


def tally(language: str, system: str) -> dict[str, int] | None:
    hyp = hypotheses(system, language)
    if not hyp:
        return None

    n = dict(clips=0, spans=0, gloss_tok=0, gloss_err=0, other_tok=0, other_err=0,
             ins=0, raw_err=0, raw_ref=0, nat_err=0, nat_ref=0)

    for rec in iter_clips(language, sample_ids=set(hyp)):
        raw_text = " ".join(s.text for s in segments_from_record(rec))
        h = normalize(hyp[rec["sample_id"]])

        raw = normalize(raw_text)
        nat = normalize(strip_gloss(raw_text))
        if not raw:
            continue
        n["clips"] += 1
        n["spans"] += len(GLOSS_PATTERN.findall(raw_text))

        # Which reference positions are gloss tokens? A gloss token is a token of
        # the raw reference that is absent from the stripped reference. Rather
        # than diff the two, mark by script: 97.6% of Latin tokens are glosses and
        # 99.95% of spans hold only Latin, so script is a faithful proxy here and
        # needs no alignment between the two variants.
        tokens = raw.split()
        out = jiwer.process_words(raw, h)
        for chunk in out.alignments[0]:
            if chunk.type == "insert":
                n["ins"] += chunk.hyp_end_idx - chunk.hyp_start_idx
                continue
            for k in range(chunk.ref_end_idx - chunk.ref_start_idx):
                ri = chunk.ref_start_idx + k
                if ri >= len(tokens):
                    continue
                key = "gloss" if token_script(tokens[ri]) == "Latin" else "other"
                n[f"{key}_tok"] += 1
                if chunk.type != "equal":
                    n[f"{key}_err"] += 1

        n["raw_err"] += out.substitutions + out.deletions + out.insertions
        n["raw_ref"] += len(tokens)
        if nat:
            o2 = jiwer.process_words(nat, h)
            n["nat_err"] += o2.substitutions + o2.deletions + o2.insertions
            n["nat_ref"] += len(nat.split())
    return n


def row(language: str, n: dict[str, int]) -> dict:
    ref = n["gloss_tok"] + n["other_tok"]
    if not ref:
        return {}
    return {
        "language": language,
        "clips": n["clips"],
        "gloss_spans": n["spans"],
        "gloss_tok_pct": 100 * n["gloss_tok"] / ref,
        "err_pct_on_gloss": 100 * n["gloss_err"] / max(n["gloss_tok"], 1),
        "err_pct_on_native": 100 * n["other_err"] / max(n["other_tok"], 1),
        "wer_raw": 100 * n["raw_err"] / max(n["raw_ref"], 1),
        "wer_gloss_stripped": 100 * n["nat_err"] / max(n["nat_ref"], 1),
        "delta": (100 * n["nat_err"] / max(n["nat_ref"], 1)
                  - 100 * n["raw_err"] / max(n["raw_ref"], 1)),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", default="baseline")
    ap.add_argument("--languages", nargs="+", metavar="LANG")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rows, totals = [], {}
    for lang in (args.languages or list(LANGUAGES)):
        n = tally(lang, args.system)
        if n is None:
            print(f"  {lang:12s} no hypotheses for system={args.system}, skipped")
            continue
        r = row(lang, n)
        if not r:
            continue
        rows.append(r)
        for k, v in n.items():
            totals[k] = totals.get(k, 0) + v
        print(f"  {lang:12s} {r['clips']:4d} clips  gloss {r['gloss_tok_pct']:5.2f}% of "
              f"tokens  err on gloss {r['err_pct_on_gloss']:6.2f}%  "
              f"WER {r['wer_raw']:5.2f} -> {r['wer_gloss_stripped']:5.2f}")

    if not rows:
        print("nothing scored")
        return 1

    total = row("TOTAL", totals)
    df = pd.concat([pd.DataFrame(rows), pd.DataFrame([total])], ignore_index=True)

    out = Path(args.out) if args.out else REPORTS / "script_convention_gap.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.round(3).to_csv(out, index=False)

    print("\n" + "=" * 82)
    print(f"PARENTHETICAL GLOSS ARTIFACT — system={args.system}")
    print("=" * 82)
    print(df.round(2).to_string(index=False))
    print(f"\n  Gloss tokens are {total['gloss_tok_pct']:.2f}% of all reference tokens "
          f"and are scored wrong {total['err_pct_on_gloss']:.2f}% of the time.")
    print(f"  WER {total['wer_raw']:.2f} (raw, comparable to the published table) "
          f"-> {total['wer_gloss_stripped']:.2f} (gloss-stripped).")
    print("\n  raw stays PRIMARY: the published Table 3 was computed the same way,\n"
          "  which is why our Sarvam reproduction matches it. See the module\n"
          "  docstring and docs/paper_reconciliation.md.")

    ks = df[df.language == "Kashmiri"]
    if len(ks):
        d = float(ks.iloc[0]["delta"])
        verdict = "PASS" if abs(d) < 1e-9 else f"FAIL (delta {d:+.3f})"
        print(f"\n  Kashmiri control (no glosses, WER must be unchanged): {verdict}")

    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
