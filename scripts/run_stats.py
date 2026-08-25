"""Stage 3 — the propagation analysis (§4.5, §4.6, §6.2, §6.3).

    uv run python scripts/run_stats.py

Produces every number the paper's propagation claims rest on, with
recording-clustered intervals throughout. Writes `reports/stage3_*.csv` so the
tables are reproducible artifacts rather than terminal scrollback.

Three things this script insists on, each because the naive version is wrong:

1. **WDER is floor-corrected.** Raw WDER carries a measurement artifact that
   scales with segment density and overlap (see `stats.wder_floor_correction`),
   which manufactures correlation with DER. Every WDER number here is
   excess-over-oracle. The raw column is printed alongside so the size of the
   correction stays visible.
2. **Intervals resample recordings, not clips.** 1,164 clips come from 590
   recordings and the top 10 recordings hold 17.1% of clips.
3. **Components are never modelled alongside DER.** They sum to it exactly.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd  # noqa: E402

from constants import DATA_DIR  # noqa: E402
from stats import (  # noqa: E402
    COMPONENTS, cluster_bootstrap_ci, cluster_robust_model, component_model,
    correlation_table,
    propagation_contrast, rank_components, wder_floor_correction,
)

REPORTS = Path(__file__).resolve().parent.parent / "reports"


def _rule(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def load() -> pd.DataFrame:
    base = pd.read_parquet(DATA_DIR / "clip_scores.parquet")
    oracle_path = DATA_DIR / "clip_scores_oracle.parquet"
    if not oracle_path.exists():
        raise FileNotFoundError(
            "clip_scores_oracle.parquet is required — it defines the WDER floor. "
            "Run: scripts/run_inference.py --system oracle_diar --all")
    oracle = pd.read_parquet(oracle_path)
    df = wder_floor_correction(base, oracle)
    print(f"{len(df):,} clips / {df.recording_id.nunique():,} recordings / "
          f"{df.language.nunique()} languages / {df.duration_seconds.sum()/3600:.1f} h")
    print(f"WDER  raw {100*df.wder.mean():.2f}  =  floor {100*df.wder_floor.mean():.2f}"
          f"  +  excess {100*df.wder_excess.mean():.2f}")
    return df


def section_62(df: pd.DataFrame) -> None:
    """§6.2 — lead with the contrast, not the raw scatter."""
    _rule("§6.2  DER -> downstream, and the contrast that is the honest headline")
    out = propagation_contrast(df)
    print(f"  {'outcome':16s} {'r':>8s} {'95% CI':>20s}   mechanical?")
    for _, r in out.iterrows():
        print(f"  {r.outcome:16s} {r.pearson:+8.3f}  [{r.lo:+.3f}, {r.hi:+.3f}]"
              f"   {r.mechanical}")
    c = out.attrs["contrast"]
    print(f"\n  CONTRAST  r(DER,WDER) - r(DER,WER) = {c['estimate']:+.3f}"
          f"  95% CI [{c['lo']:+.3f}, {c['hi']:+.3f}]"
          f"   {'excludes zero' if c['lo'] > 0 else 'INCLUDES ZERO'}")
    print("\n  'mechanical = yes' means the metric contains speaker-assignment error\n"
          "  by construction, so a correlation with DER is guaranteed and carries no\n"
          "  evidence. WER is the control: DER has no mechanical route into it.")
    out.to_csv(REPORTS / "stage3_contrast.csv", index=False)


def section_63(df: pd.DataFrame) -> None:
    """§6.3 — which component propagates, ranked and modelled."""
    _rule("§6.3  Which DER component propagates? (floor-corrected WDER)")

    tbl = correlation_table(df, COMPONENTS + ("der",), ("wder_excess", "wer"))
    print("  marginal correlations, recording-clustered CIs")
    for _, r in tbl.iterrows():
        print(f"  {r.x:12s} -> {r.y:12s} r={r.pearson:+.3f} "
              f"[{r.pearson_lo:+.3f}, {r.pearson_hi:+.3f}]  "
              f"rho={r.spearman:+.3f}")
    tbl.to_csv(REPORTS / "stage3_correlations.csv", index=False)

    print("\n  Standardized fixed effects so components are rankable. DER itself is\n"
          "  excluded — it is the sum of the three and would make the design singular.\n"
          "  Both models are reported: cluster-robust OLS is primary here because 92%\n"
          "  of recordings contribute one clip, leaving the random intercept weakly\n"
          "  identified (see stats.cluster_robust_model).")

    ranked = None
    for label, fn, stem in (
        ("CLUSTER-ROBUST OLS (primary)", cluster_robust_model, "cluster_robust"),
        ("MIXED EFFECTS, random intercept for recording_id", component_model, "mixed"),
    ):
        print(f"\n  --- {label} ---")
        try:
            res = fn(df, outcome="wder_excess")
            print(res)
            res.coefficients.to_csv(REPORTS / f"stage3_{stem}_wder.csv")
            if ranked is None:
                ranked = rank_components(res)
        except Exception as exc:
            print(f"  DID NOT FIT: {exc}")

    print("\n  §6.3 DELIVERABLE — components ranked by standardized effect on WDER:")
    for _, r in ranked.iterrows():
        sig = "" if r.p >= 0.05 else "  *"
        print(f"    {int(r['rank'])}. {r.component:12s} beta={r.std_coef:+.4f} "
              f"[{r.ci_lo:+.4f}, {r.ci_hi:+.4f}]  p={r.p:.2e}{sig}")
    ranked.to_csv(REPORTS / "stage3_component_ranking.csv", index=False)

    print("\n  the same model on WER, as a control — components should NOT predict\n"
          "  recognition error if the propagation story is specific to attribution:")
    res_wer = cluster_robust_model(df, outcome="wer")
    print(rank_components(res_wer).to_string(index=False))
    res_wer.coefficients.to_csv(REPORTS / "stage3_cluster_robust_wer.csv")


def section_46(df: pd.DataFrame) -> None:
    """§4.6 — interactions, the part the source paper could not do at n=8."""
    _rule("§4.6  Conditioning and interactions")
    res = component_model(
        df, outcome="wder_excess",
        interactions=("confusion:overlap_ratio", "confusion:C(dataset_type)"))
    print(res)
    res.coefficients.to_csv(REPORTS / "stage3_interactions.csv")
    print("\n  A significant confusion x overlap term means overlap does not merely\n"
          "  raise attribution error, it changes how strongly confusion propagates.")


def section_causal(df: pd.DataFrame) -> None:
    """The oracle contrast — intervention rather than correlation."""
    _rule("Causal decomposition — oracle_diar vs baseline (identical ASR and audio)")
    for metric, label in (("wer", "WER"), ("cpwer", "cpWER"), ("wder", "WDER")):
        floor_col = f"{metric}_floor"
        if floor_col not in df.columns:
            continue
        point, lo, hi = cluster_bootstrap_ci(
            df, lambda d, m=metric, f=floor_col: 100 * (d[m] - d[f]).mean())
        print(f"  {label:6s} diarization's cost {point:+7.2f} pp"
              f"  95% CI [{lo:+.2f}, {hi:+.2f}]")
    print("\n  Same recognizer, same audio, only the speaker boundaries differ — so\n"
          "  these are effects of diarization, not associations with it.")


def section_family(df: pd.DataFrame) -> None:
    """RQ5 — claims at family level; the 22-language table is supplementary."""
    _rule("RQ5  By language family (near-field only — condition mix is confounded)")
    nf = df[df.dataset_type == "Near field"]
    if "language_family" not in nf.columns:
        print("  language_family missing from clip_meta; skipped")
        return
    from stats import _pearson, by_group_with_ci
    out = by_group_with_ci(nf, _pearson("confusion", "wder_excess"),
                           group="language_family")
    print("  confusion -> WDER, by family")
    for _, r in out.iterrows():
        flag = "  UNDERPOWERED" if r.underpowered else ""
        print(f"    {r.language_family:16s} n={r.n_clips:4d} clips / "
              f"{r.n_recordings:3d} recs   r={r.estimate:+.3f} "
              f"[{r.lo:+.3f}, {r.hi:+.3f}]{flag}")
    out.to_csv(REPORTS / "stage3_by_family.csv", index=False)


def main() -> int:
    REPORTS.mkdir(parents=True, exist_ok=True)
    df = load()
    section_62(df)
    section_63(df)
    section_46(df)
    section_causal(df)
    section_family(df)
    print(f"\nwrote tables to {REPORTS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
