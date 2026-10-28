"""Failure regimes, degradation prediction and SHAP -> `reports/degradation_*.csv`.

    .venv-ml/Scripts/python.exe scripts/run_degradation.py
    .venv-ml/Scripts/python.exe scripts/run_degradation.py --quick   # smoke run

Runs in `.venv-ml`, not `.venv`. Requires `data/clip_features.parquet`
(`scripts/build_features.py`). CPU-only, a few minutes; `--quick` cuts the
bootstrap draws and is for checking the script, never for numbers to quote.

Writes:
    reports/degradation_regression.csv      every feature set x model, 3 targets
    reports/degradation_classification.csv  severe-degradation detection
    reports/degradation_contrasts.csv       paired ΔR² between feature sets
    reports/degradation_shap.csv            global attribution ranking
    reports/degradation_by_group.csv        accuracy within condition / family / language
    reports/degradation_transfer.csv        held-out language and condition
    reports/regimes_selection.csv           stability / separation for every k
    reports/regimes_profile.csv             one row per regime
    reports/regimes_tests.csv               do regimes differ in degradation
    reports/regimes_robustness.csv          same regimes under a changed recipe or sample
    reports/regimes_added_value.csv         regime label vs the continuous components
    reports/degradation_triage.csv          damage caught per review budget
    data/clip_regimes.parquet               regime + out-of-fold SHAP per clip
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd  # noqa: E402

import regimes  # noqa: E402
from constants import DATA_DIR, REPO_ROOT  # noqa: E402
from degradation import (  # noqa: E402
    FEATURE_SETS, UNCERTAINTY_SETS, by_group_metrics, compare_r2, leave_one_out,
    triage, evaluate, shap_out_of_fold, shap_ranking,
)
from sklearn.metrics import r2_score  # noqa: E402

from features import DIAR_ERROR, REF_CONV, SEVERE_SWEEP, TARGETS  # noqa: E402
from uncertainty import UNCERTAINTY  # noqa: E402

REPORTS = REPO_ROOT / "reports"

#: Paired comparisons, each one a claim the paper wants to make. Fixed here so
#: the set of contrasts reported does not depend on which came out significant.
CONTRASTS = [
    ("components", "der_only", "decomposing DER adds to DER"),
    ("diar_error", "components", "speaker-count error adds to the components"),
    ("full_reference", "diar_error", "conversation shape adds to the errors"),
    ("hyp_only", "der_only", "reference-free features vs DER itself"),
    ("full_reference", "hyp_only", "what the reference is worth"),
]
#: Appended when the uncertainty features exist. The first is the claim the
#: "uncertainty-aware" framing stands or falls on.
UNCERTAINTY_CONTRASTS = [
    ("hyp_uncertainty", "hyp_only", "uncertainty adds to the system's own output"),
    ("hyp_uncertainty", "der_only", "reference-free with uncertainty vs DER itself"),
    ("full_reference", "hyp_uncertainty", "what the reference is still worth"),
]
#: The model the SHAP analysis explains, and the one the contrasts compare.
SHAP_SET, SHAP_TARGET, CONTRAST_MODEL = "full_reference", "d_cpwer", "gbm"


def show(title: str, frame: pd.DataFrame) -> None:
    print(f"\n=== {title} ===")
    print(frame.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="few bootstrap draws; smoke test only")
    args = ap.parse_args()
    n_boot = 100 if args.quick else 2000
    n_draws = 10 if args.quick else regimes.N_STABILITY

    df = pd.read_parquet(DATA_DIR / "clip_features.parquet")
    print(f"{len(df)} clips / {df.recording_id.nunique()} recordings")

    feature_sets, contrasts = dict(FEATURE_SETS), list(CONTRASTS)
    unc_path = DATA_DIR / "clip_uncertainty.parquet"
    if unc_path.exists():
        df = df.merge(pd.read_parquet(unc_path)[["sample_id", *UNCERTAINTY]],
                      on="sample_id", how="left", validate="one_to_one")
        n_missing = int(df[UNCERTAINTY].isna().any(axis=1).sum())
        if n_missing:
            # A partial run would silently compare feature sets on different clips.
            raise SystemExit(f"{n_missing} clips lack uncertainty features — finish "
                             "scripts/extract_diar_uncertainty.py and rebuild")
        feature_sets.update(UNCERTAINTY_SETS)
        contrasts += UNCERTAINTY_CONTRASTS
        print("uncertainty features found: adding", ", ".join(UNCERTAINTY_SETS))
    else:
        print("no data/clip_uncertainty.parquet — uncertainty feature sets skipped")

    # --- regimes ---------------------------------------------------------- #
    selection = regimes.selection_table(df, n_draws)
    k = regimes.choose_k(selection)
    selection["chosen"] = selection.k == k
    selection.to_csv(REPORTS / "regimes_selection.csv", index=False)
    show("regime selection (rule: largest k with stability_ari >= "
         f"{regimes.STABILITY_MIN})", selection)

    clip_out = df[["sample_id", "recording_id"]].copy()
    if k is None:
        print("\nNO k is stable — there are no reproducible regimes to report.")
    else:
        sil = float(selection.loc[selection.k == k, "silhouette"].iloc[0])
        kind = ("separated modes" if sil >= regimes.SILHOUETTE_SEPARATED
                else "a stable partition of a CONTINUUM, not separated modes")
        print(f"\nchosen k = {k}; silhouette {sil:.3f} -> {kind}")
        regime = regimes.assign(df, k)
        clip_out["regime"] = regime.to_numpy()
        prof = regimes.profile(df, regime, REF_CONV, n_boot)
        prof.to_csv(REPORTS / "regimes_profile.csv", index=False)
        show("regime profile", prof[[
            "regime", "n_clips", "n_recordings", "d_cpwer", "d_cpwer_lo", "d_cpwer_hi",
            "d_wder", "d_wer", "severe_10", "z_miss", "z_false_alarm", "z_confusion",
            "z_spk_count_error", "z_overlap_ratio", "z_num_speakers", "z_ref_switch_rate"]])
        tests = regimes.separation_tests(df, regime)
        tests.to_csv(REPORTS / "regimes_tests.csv", index=False)
        show("do regimes differ in degradation", tests)
        robust = regimes.robustness(df, k)
        robust.to_csv(REPORTS / "regimes_robustness.csv", index=False)
        show("regime robustness (ARI against the reported assignment)", robust)

    # --- prediction ------------------------------------------------------- #
    reg_tables, oofs = [], {}
    for target in TARGETS:
        table, oof = evaluate(df, target, "regression", feature_sets, n_boot)
        reg_tables.append(table)
        oofs[target] = oof
    regression = pd.concat(reg_tables, ignore_index=True)
    regression.to_csv(REPORTS / "degradation_regression.csv", index=False)
    show("regression, grouped 5x5 CV", regression[[
        "target", "feature_set", "model", "needs_reference", "r2", "r2_lo", "r2_hi",
        "mae", "spearman"]])

    rows = []
    for target in TARGETS:
        y = df[target].to_numpy()
        for a, b, claim in contrasts:
            d, lo, hi = compare_r2(df, y, oofs[target][(a, CONTRAST_MODEL)],
                                   oofs[target][(b, CONTRAST_MODEL)], n_boot)
            rows.append({"target": target, "a": a, "b": b, "claim": claim,
                         "delta_r2": d, "lo": lo, "hi": hi,
                         "excludes_zero": bool(lo > 0 or hi < 0)})
    contrasts = pd.DataFrame(rows)
    contrasts.to_csv(REPORTS / "degradation_contrasts.csv", index=False)
    show(f"paired ΔR² ({CONTRAST_MODEL}), recording-clustered CI", contrasts)

    # --- triage ----------------------------------------------------------- #
    y_main = df[SHAP_TARGET].to_numpy()
    tri = []
    for name in ("der_only", "components", "full_reference", "hyp_only", "hyp_uncertainty"):
        if name in feature_sets:
            t = triage(df, oofs[SHAP_TARGET][(name, CONTRAST_MODEL)], SHAP_TARGET)
            t.insert(0, "feature_set", name)
            tri.append(t)
    tri = pd.concat(tri, ignore_index=True)
    tri.to_csv(REPORTS / "degradation_triage.csv", index=False)
    show("triage: damage caught when the riskiest clips are reviewed first", tri)

    # Is a regime label worth anything once the error components are known?
    # Regimes are fitted without the target, so adding them leaks nothing.
    if k is not None:
        levels = [f"regime_{i}" for i in range(k)]
        with_regime = df.assign(**{c: (regime == i).astype(float).to_numpy()
                                   for i, c in enumerate(levels)})
        _, o = evaluate(with_regime, SHAP_TARGET, "regression",
                        {"regime_only": levels, "diar_error": DIAR_ERROR,
                         "diar_error+regime": DIAR_ERROR + levels}, n_boot)
        d, lo, hi = compare_r2(df, y_main, o[("diar_error+regime", CONTRAST_MODEL)],
                               o[("diar_error", CONTRAST_MODEL)], n_boot)
        alone = float(r2_score(y_main, o[("regime_only", CONTRAST_MODEL)]))
        print(f"\nregime label alone: R2 {alone:.3f}; added to the error components: "
              f"dR2 {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        pd.DataFrame([{"regime_only_r2": alone, "delta_r2_added_to_diar_error": d,
                       "lo": lo, "hi": hi}]).to_csv(
            REPORTS / "regimes_added_value.csv", index=False)

    oof_out = df[["sample_id"]].copy()
    for (name, model), pred in oofs[SHAP_TARGET].items():
        oof_out[f"{name}|{model}"] = pred
    oof_out.to_parquet(DATA_DIR / "clip_oof_predictions.parquet", index=False)

    cls_tables = []
    for thr in SEVERE_SWEEP:
        col = f"severe_{int(round(thr * 100)):02d}"
        table, _ = evaluate(df, col, "classification", feature_sets, n_boot)
        table.insert(1, "base_rate", df[col].mean())
        cls_tables.append(table)
    classification = pd.concat(cls_tables, ignore_index=True)
    classification.to_csv(REPORTS / "degradation_classification.csv", index=False)
    show("severe-degradation detection", classification[[
        "target", "base_rate", "feature_set", "model", "auroc", "auroc_lo", "auroc_hi", "ap"]])

    # --- where it works, and whether it transfers ------------------------ #
    # MIKE.docx §6.6. Grouped-CV accuracy inside each condition / family /
    # language, then the harder test: a language or condition never trained on.
    y = df[SHAP_TARGET].to_numpy()
    sets = [s for s in ("full_reference", "hyp_only", "hyp_uncertainty") if s in feature_sets]
    groups, transfer = [], []
    for name in sets:
        pred = oofs[SHAP_TARGET][(name, CONTRAST_MODEL)]
        for by in ("dataset_type", "language_family", "language"):
            g = by_group_metrics(df, y, pred, by)
            g.insert(0, "feature_set", name)
            groups.append(g)
        for by in ("language", "dataset_type"):
            # Context columns would be constant-zero for the held-out level.
            cols = [c for c in feature_sets[name] if c != by]
            held = leave_one_out(df, SHAP_TARGET, cols, by)
            transfer.append({
                "feature_set": name, "held_out": by,
                "r2_grouped_cv": float(regression.query(
                    "target == @SHAP_TARGET and feature_set == @name "
                    "and model == @CONTRAST_MODEL").r2.iloc[0]),
                "r2_held_out": float(1 - ((y - held) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
                "mae_held_out": float(abs(y - held).mean()),
            })
    by_group = pd.concat(groups, ignore_index=True)
    by_group.to_csv(REPORTS / "degradation_by_group.csv", index=False)
    show(f"{SHAP_TARGET} accuracy by condition and family ({CONTRAST_MODEL}, out-of-fold)",
         by_group[by_group.by != "language"])
    transfer = pd.DataFrame(transfer)
    transfer.to_csv(REPORTS / "degradation_transfer.csv", index=False)
    show("transfer to a held-out language / condition", transfer)

    # --- explanation ------------------------------------------------------ #
    shap_values = shap_out_of_fold(df, SHAP_TARGET, FEATURE_SETS[SHAP_SET])
    ranking = shap_ranking(shap_values, df)
    ranking.to_csv(REPORTS / "degradation_shap.csv", index=False)
    show(f"SHAP ranking, {SHAP_SET} -> {SHAP_TARGET} (out-of-fold)", ranking)

    if unc_path.exists():
        # The reference-free model is the one a deployment would have to trust,
        # so it gets its own attribution table.
        unc_shap = shap_ranking(
            shap_out_of_fold(df, SHAP_TARGET, feature_sets["hyp_uncertainty"]), df)
        unc_shap.to_csv(REPORTS / "degradation_shap_reference_free.csv", index=False)
        show(f"SHAP ranking, hyp_uncertainty -> {SHAP_TARGET} (out-of-fold)", unc_shap)

    clip_out = clip_out.merge(
        shap_values.rename(columns={c: f"shap_{c}" for c in shap_values.columns
                                    if c != "sample_id"}), on="sample_id")
    clip_out.to_parquet(DATA_DIR / "clip_regimes.parquet", index=False)
    print(f"\nwrote reports/degradation_*.csv, reports/regimes_*.csv and "
          f"{DATA_DIR / 'clip_regimes.parquet'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
