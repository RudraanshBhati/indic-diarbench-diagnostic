"""Analyses requested in review -> `reports/revision_*.csv`.

    .venv-ml/Scripts/python.exe scripts/run_revision_stats.py
    .venv-ml/Scripts/python.exe scripts/run_revision_stats.py --quick   # smoke run

CPU-only, a few minutes. Needs the pyannote and DiariZen feature tables, the
uncertainty features, and the WhisperX / Qwen3 score files already on disk.
Nothing is re-run or re-tuned; these are tests on results that exist.

1. **Significance.** Cluster-robust t-tests for every cost-per-point estimate
   (across clips with pyannote; within clips, DiariZen minus pyannote), and
   bootstrap p-values for the paired R² contrasts, Holm-adjusted as one family.
2. **Generalisability across languages.** The within-clip confusion cost per
   language family and per language, and a joint test of whether it differs.
3. **Generalisability across recognizers.** On clips where the diarization is
   identical by construction and only the recognizer changes, the attribution
   error (WDER) per point of each DER component, for each recognizer.

Writes:
    reports/revision_costs.csv            cost per point, all fits, with t-tests
    reports/revision_contrasts.csv        paired ΔR² with bootstrap p
    reports/revision_tests.csv            the headline family, Holm-adjusted
    reports/revision_by_language.csv      within-clip confusion cost per family / language
    reports/revision_heterogeneity.csv    joint test that the cost is the same in every family / language
    reports/revision_recognition_quality.csv  confusion price as recognition worsens; does it explain the families
    reports/revision_recognizers.csv      WDER per point of error, per recognizer
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import r2_score  # noqa: E402

from constants import DATA_DIR, REPO_ROOT  # noqa: E402
from degradation import FEATURE_SETS, UNCERTAINTY_SETS, evaluate  # noqa: E402
from significance import (  # noqa: E402
    bootstrap_draws, bootstrap_p, cluster_robust_ols, holm, wald_test,
)
from stats import N_BOOTSTRAP  # noqa: E402
from uncertainty import UNCERTAINTY  # noqa: E402

REPORTS = REPO_ROOT / "reports"
COMPONENTS = ["miss", "false_alarm", "confusion"]
TARGETS = ["d_cpwer", "d_wder", "d_wer"]
#: Languages with fewer clips than this get a row but no claim.
MIN_CLIPS = 30
#: The R² contrasts the paper states, fixed before computing their p-values.
CONTRASTS = [
    ("components", "der_only", "decomposing DER adds to DER"),
    ("full_reference", "components", "conversation shape adds to the components"),
    ("hyp_uncertainty", "hyp_only", "uncertainty adds to the system's own output"),
    ("full_reference", "hyp_uncertainty", "what the reference is still worth"),
    ("hyp_uncertainty", "der_only", "reference-free model vs DER alone"),
]


def costs(df: pd.DataFrame, label: str, extra: list[str] | None = None) -> pd.DataFrame:
    rows = []
    for t in TARGETS:
        fit = cluster_robust_ols(df, t, COMPONENTS + (extra or []))
        fit = fit[fit.term != "intercept"].assign(target=t, fit=label,
                                                  n_clips=fit.attrs["n"],
                                                  n_recordings=fit.attrs["n_clusters"])
        fit.attrs = {}  # the covariance matrix in attrs breaks pd.concat
        rows.append(fit)
    return pd.concat(rows, ignore_index=True)


def paired(base: pd.DataFrame, other: pd.DataFrame) -> pd.DataFrame:
    """Per-clip differences (other − base) in components and degradation."""
    keep = ["sample_id", "recording_id", "language", "language_family", "dataset_type"]
    m = base[keep + COMPONENTS + TARGETS].merge(
        other[["sample_id"] + COMPONENTS + TARGETS], on="sample_id", suffixes=("_a", "_b"))
    for c in COMPONENTS + TARGETS:
        m[c] = m[f"{c}_b"] - m[f"{c}_a"]
    return m[keep + COMPONENTS + TARGETS]


def by_group(diff: pd.DataFrame, by: str) -> pd.DataFrame:
    rows = []
    for level, d in diff.groupby(by):
        row = {"by": by, "level": level, "n_clips": len(d), "n_recordings": d.recording_id.nunique()}
        if len(d) >= 10 and d.recording_id.nunique() >= 5:
            fit = cluster_robust_ols(d, "d_cpwer", COMPONENTS).set_index("term").loc["confusion"]
            row.update(cost=fit.estimate, lo=fit.lo, hi=fit.hi, p=fit.p)
        row["claim"] = len(d) >= MIN_CLIPS
        rows.append(row)
    return pd.DataFrame(rows)


def heterogeneity(diff: pd.DataFrame, by: str) -> dict:
    """Joint test that the confusion cost is the same in every level of ``by``."""
    levels = sorted(diff[by].unique())
    d = diff.copy()
    inter = []
    for lv in levels[1:]:
        col = f"conf_x_{lv}"
        d[col] = d.confusion * (d[by] == lv)
        d[f"lvl_{lv}"] = (d[by] == lv).astype(float)
        inter.append(col)
    dummies = [f"lvl_{lv}" for lv in levels[1:]]
    fit = cluster_robust_ols(d, "d_cpwer", COMPONENTS + dummies + inter)
    F, p, q = wald_test(fit, inter)
    return {"by": by, "levels": len(levels), "F": F, "df": q, "p": p}


def recognizers() -> pd.DataFrame:
    """WDER per point of each component, per recognizer, on identical diarization.

    WhisperX re-ran the same pyannote and its timeline is bit-identical to the
    baseline's; Qwen3 transcribes the stored baseline turns. So the regressors
    are the same numbers for every recognizer on a clip and only the outcome
    moves. Telugu and Malayalam are excluded: Whisper translated them to English.
    """
    base = pd.read_parquet(DATA_DIR / "clip_scores.parquet")
    rows = []
    for name, file, langs in (("WhisperX (large-v3)", "clip_scores_whisperx.parquet", ["Hindi", "Urdu"]),
                              ("Qwen3-ASR-1.7B", "clip_scores_qwen3_partial.parquet", ["Hindi"])):
        other = pd.read_parquet(DATA_DIR / file)
        other = other[other.language.isin(langs) & (other.num_speakers > 1)]
        ids = set(other.sample_id)
        b = base[base.sample_id.isin(ids)]
        for label, d in (("IndicConformer (same clips)", b), (name, other)):
            fit = cluster_robust_ols(d, "wder", COMPONENTS).set_index("term")
            row = {"comparison": name, "recognizer": label, "n_clips": len(d),
                   "n_recordings": d.recording_id.nunique(),
                   "wer": float(d.wer.mean()), "r_confusion_wder": float(d.confusion.corr(d.wder))}
            for c in COMPONENTS:
                row[f"{c}_cost"], row[f"{c}_lo"], row[f"{c}_hi"], row[f"{c}_p"] = fit.loc[c, ["estimate", "lo", "hi", "p"]]
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    n_boot = 200 if args.quick else N_BOOTSTRAP
    pd.set_option("display.width", 220)

    base = pd.read_parquet(DATA_DIR / "clip_features.parquet")
    other = pd.read_parquet(DATA_DIR / "clip_features_diarizen.parquet")
    base = base.merge(pd.read_parquet(DATA_DIR / "clip_uncertainty.parquet")[["sample_id", *UNCERTAINTY]],
                      on="sample_id", how="left", validate="one_to_one")
    diff = paired(base, other)

    # --- 1. costs with t-tests --------------------------------------------------
    cost = pd.concat([costs(base, "pyannote, across clips"),
                      costs(base, "pyannote, across clips, overlap controlled", ["overlap_ratio"]),
                      costs(diff, "DiariZen minus pyannote, within clips")], ignore_index=True)
    cost.to_csv(REPORTS / "revision_costs.csv", index=False)
    print(cost[cost.target != "d_wer"][["fit", "target", "term", "estimate", "lo", "hi", "t", "p"]]
          .round(4).to_string(index=False))

    # --- paired R² contrasts with bootstrap p -------------------------------------
    sets = {k: v for k, v in {**FEATURE_SETS, **UNCERTAINTY_SETS}.items()
            if k in {a for a, _, _ in CONTRASTS} | {b for _, b, _ in CONTRASTS}}
    _, oof = evaluate(base, "d_cpwer", feature_sets=sets, n_boot=50)
    y = base.d_cpwer.to_numpy()
    rows = []
    for a, b, claim in CONTRASTS:
        frame = pd.DataFrame({"recording_id": base.recording_id, "y": y,
                              "a": oof[(a, "gbm")], "b": oof[(b, "gbm")]})
        stat = lambda d: float(r2_score(d.y, d.a) - r2_score(d.y, d.b))  # noqa: E731
        point, draws = bootstrap_draws(frame, stat, n_boot=n_boot)
        rows.append({"a": a, "b": b, "claim": claim, "delta_r2": point,
                     "lo": float(np.quantile(draws, 0.025)), "hi": float(np.quantile(draws, 0.975)),
                     "p": bootstrap_p(draws)})
    contrasts = pd.DataFrame(rows)
    contrasts.to_csv(REPORTS / "revision_contrasts.csv", index=False)
    print("\n" + contrasts.round(4).to_string(index=False))

    # --- the headline family, Holm-adjusted ----------------------------------------
    pick = cost[cost.target.isin(["d_cpwer", "d_wder"])
                & cost.fit.isin(["pyannote, across clips", "DiariZen minus pyannote, within clips"])]
    family = [{"test": f"{r.fit}: {r.term} cost on {r.target}", "estimate": r.estimate, "p": r.p}
              for r in pick.itertuples()]
    family += [{"test": f"ΔR²: {r.claim}", "estimate": r.delta_r2, "p": r.p} for r in contrasts.itertuples()]
    tests = pd.DataFrame(family)
    tests["p_holm"] = holm(tests.p)
    tests["significant_005"] = tests.p_holm < 0.05
    tests.to_csv(REPORTS / "revision_tests.csv", index=False)
    print(f"\nHolm family of {len(tests)} tests:\n" + tests.round(5).to_string(index=False))

    # --- 2. languages ---------------------------------------------------------------
    by = pd.concat([by_group(diff, "language_family"), by_group(diff, "language")], ignore_index=True)
    by.to_csv(REPORTS / "revision_by_language.csv", index=False)
    het = pd.DataFrame([heterogeneity(diff, "language_family"),
                        heterogeneity(diff[diff.language.isin(
                            diff.language.value_counts()[lambda s: s >= MIN_CLIPS].index)], "language")])
    het.to_csv(REPORTS / "revision_heterogeneity.csv", index=False)
    print("\n" + by.round(3).to_string(index=False))
    print("\nis the within-clip confusion cost the same everywhere?\n" + het.round(4).to_string(index=False))

    # --- 2b. why the price differs: recognition quality --------------------------------
    # The family difference is large (Indo-Aryan 1.36, Dravidian 0.96). A word the
    # recognizer already gets wrong is an error with or without the right speaker,
    # so confusion should cost less where recognition is worse. Recognition quality
    # is measured by the oracle run's WER, which involves no diarization at all.
    orc = pd.read_parquet(DATA_DIR / "clip_scores_oracle.parquet")[["sample_id", "wer", "wer_native"]]
    dq = diff.merge(orc.rename(columns={"wer": "oracle_wer", "wer_native": "oracle_wer_native"}),
                    on="sample_id")
    fams = [lv for lv in sorted(dq.language_family.unique()) if lv != "Indo-Aryan"]
    for lv in fams:
        dq[f"lvl_{lv}"] = (dq.language_family == lv).astype(float)
        dq[f"cx_{lv}"] = dq.confusion * dq[f"lvl_{lv}"]
    rows = []
    for target, wer_col in (("d_cpwer", "oracle_wer"), ("d_cpwer_native", "oracle_wer_native")):
        if target not in dq.columns:
            dq = dq.merge(other[["sample_id", target]].rename(columns={target: "_b"}), on="sample_id") \
                   .merge(base[["sample_id", target]].rename(columns={target: "_a"}), on="sample_id")
            dq[target] = dq._b - dq._a
            dq = dq.drop(columns=["_a", "_b"])
        mean_wer = float(dq[wer_col].mean())
        dq["wer_c"] = dq[wer_col] - mean_wer
        dq["conf_x_wer"] = dq.confusion * dq.wer_c
        fit = cluster_robust_ols(dq, target, COMPONENTS + ["wer_c", "conf_x_wer"]).set_index("term")
        f0 = cluster_robust_ols(dq, target, COMPONENTS + [f"lvl_{lv}" for lv in fams] + [f"cx_{lv}" for lv in fams])
        f1 = cluster_robust_ols(dq, target, COMPONENTS + [f"lvl_{lv}" for lv in fams]
                                + [f"cx_{lv}" for lv in fams] + ["wer_c", "conf_x_wer"])
        row = {"target": target, "recognition_measure": wer_col, "mean_oracle_wer": mean_wer,
               "wer_p05": float(dq[wer_col].quantile(0.05)), "wer_p95": float(dq[wer_col].quantile(0.95)),
               "price_at_mean": fit.loc["confusion", "estimate"],
               "slope_per_unit_wer": fit.loc["conf_x_wer", "estimate"],
               "slope_lo": fit.loc["conf_x_wer", "lo"], "slope_hi": fit.loc["conf_x_wer", "hi"],
               "slope_p": fit.loc["conf_x_wer", "p"]}
        for w in (0.3, 0.5, 0.7):
            row[f"price_at_wer_{int(w * 100)}"] = row["price_at_mean"] + row["slope_per_unit_wer"] * (w - mean_wer)
        for label, f in (("family_only", f0), ("family_given_wer", f1)):
            F, p, _ = wald_test(f, [f"cx_{lv}" for lv in fams])
            dr = f.set_index("term").loc["cx_Dravidian"]
            row.update({f"dravidian_gap_{label}": dr.estimate, f"dravidian_gap_{label}_lo": dr.lo,
                        f"dravidian_gap_{label}_hi": dr.hi, f"family_F_{label}": F, f"family_p_{label}": p})
        rows.append(row)
    quality = pd.DataFrame(rows)
    quality.to_csv(REPORTS / "revision_recognition_quality.csv", index=False)
    print("\nconfusion price vs recognition quality:\n" + quality.T.round(4).to_string())

    # --- 3. recognizers ---------------------------------------------------------------
    rec = recognizers()
    rec.to_csv(REPORTS / "revision_recognizers.csv", index=False)
    print("\n" + rec.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
