"""Figures for the Springer submission -> `reports/figures/fig1[2-4]_*.{png,pdf,eps}`.

    .venv-ml/Scripts/python.exe scripts/manuscript_lncs/make_fig.py

Each figure is written three ways: PNG at 600 dpi (embedded in the Word file),
and PDF + EPS as vector originals, which the publisher asks for on acceptance.
Greyscale only, with marker shape and line style carrying identity, because
proceedings print in black and white. Every value drawn comes from a file in
`reports/`; nothing is computed here that the paper does not report.

    fig12_framework        the study design
    fig13_dose_response    degradation across octiles of each DER component
    fig14_price_vs_wer     within-clip confusion price against recognition quality,
                           one point per language
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
REP = ROOT / "reports"
FIG = REP / "figures"
TEXT_WIDTH_IN = 122 / 25.4

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"],
                     "mathtext.fontset": "stix", "font.size": 8, "axes.linewidth": 0.6,
                     "pdf.fonttype": 42, "ps.fonttype": 42,
                     "savefig.bbox": "tight", "savefig.pad_inches": 0.02})

#: Label centres in data coordinates (WER %, price), joined to their point by a
#: thin leader line, placed by hand so no two language names collide.
LABEL_AT = {"Hindi": (34.5, 1.30), "Punjabi": (37.5, 1.18), "Marathi": (49.0, 1.50),
            "Gujarati": (49.0, 1.66), "Bengali": (52.5, 1.37), "Odia": (55.5, 0.90),
            "Telugu": (58.0, 1.20), "Malayalam": (61.5, 0.78), "Kannada": (72.0, 1.10),
            "Tamil": (72.0, 0.88)}


def save(fig, stem):
    for ext in ("png", "pdf", "eps"):
        fig.savefig(FIG / f"{stem}.{ext}", dpi=600)
    plt.close(fig)
    print("wrote", stem)


# --------------------------------------------------------------------------- #
def framework():
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN, 2.9))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")
    fs = 6.2

    def box(x, y, w, h, text, fill="white", dashed=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.0",
                                    lw=0.7, ec="black", fc=fill, ls=(0, (3, 2)) if dashed else "-"))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.2)

    def arrow(p0, p1):
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=7, lw=0.7,
                                     color="black", shrinkA=1.5, shrinkB=1.5))

    box(0, 42, 12, 9, "Audio clip")
    box(0, 18, 12, 9, "Reference\ntimeline")
    box(17, 42, 15, 9, "Diarizer\n(pyannote 3.1\nor DiariZen)")
    box(37.5, 30, 17, 9, "Frozen ASR\n(IndicConformer)", fill="0.92")
    box(60, 42, 13, 9, "Transcript S")
    box(60, 18, 13, 9, "Transcript O")
    box(77, 29, 23, 11, "Degradation\n$\\Delta m = m(S) - m(O)$\n(cpWER, WDER, WER)")
    arrow((12, 46.5), (17, 46.5))
    arrow((32, 46.5), (37.5, 37))
    arrow((12, 22.5), (37.5, 32))
    arrow((54.5, 37), (60, 46.5))
    arrow((54.5, 32), (60, 22.5))
    arrow((73, 46.5), (77, 38))
    arrow((73, 22.5), (77, 31))
    ax.text(24.5, 54.5, "Arm 1: the system as deployed", fontsize=fs, style="italic", ha="center")
    ax.text(24.5, 15.5, "Arm 2: reference turns,\nsame audio and ASR", fontsize=fs,
            style="italic", ha="center")
    ax.plot([0, 100], [12.5, 12.5], lw=0.4, color="0.55")
    labels = ["Cost per point of\nmiss, false alarm,\nconfusion", "Rule-defined\nfailure regimes",
              "Prediction (grouped\ncross-validation)\nand SHAP", "Second diarizer:\nwithin-clip\ncomparison"]
    for i, lab in enumerate(labels):
        box(1 + i * 25, 0.5, 23, 9.5, lab, dashed=True)
    save(fig, "fig12_framework")


# --------------------------------------------------------------------------- #
def dose_response():
    df = pd.read_csv(REP / "profile_dose_response.csv")
    df = df[df.target == "d_cpwer"]
    panels = (("confusion", "Speaker confusion (%)"), ("miss", "Missed speech (%)"),
              ("false_alarm", "False alarm (%)"))
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH_IN, 1.75), sharey=True)
    for ax, (feat, label) in zip(axes, panels):
        d = df[df.feature == feat].sort_values("feature_mean")
        ax.axhline(0, color="0.6", lw=0.5, zorder=0)
        ax.errorbar(d.feature_mean, d.degradation, yerr=[d.degradation - d.lo, d.hi - d.degradation],
                    color="black", lw=0.9, marker="o", ms=3, capsize=1.5, elinewidth=0.6)
        ax.set_xlabel(label)
        ax.set_xlim(left=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(width=0.6, length=2.5)
    axes[0].set_ylabel("ΔcpWER (points)")
    fig.tight_layout(pad=0.3, w_pad=0.8)
    save(fig, "fig13_dose_response")


# --------------------------------------------------------------------------- #
def price_vs_wer():
    q = pd.read_csv(REP / "revision_recognition_quality.csv").set_index("target").loc["d_cpwer"]
    by = pd.read_csv(REP / "revision_by_language.csv")
    by = by[(by.by == "language") & by.cost.notna() & (by.n_recordings >= 20)]
    orc = pd.read_parquet(ROOT / "data" / "clip_scores_oracle.parquet")[["language", "wer"]]
    fam = pd.read_parquet(ROOT / "data" / "clip_meta.parquet")[["language", "language_family"]].drop_duplicates()
    lang_wer = orc.groupby("language").wer.mean().rename("oracle_wer")
    by = by.merge(lang_wer, left_on="level", right_index=True).merge(fam, left_on="level", right_on="language")

    fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN * 0.62, 2.3))
    x = np.linspace(q.wer_p05, q.wer_p95, 50)
    ax.plot(100 * x, q.price_at_mean + q.slope_per_unit_wer * (x - q.mean_oracle_wer),
            color="black", lw=1.0, ls="--")
    marks = {"Indo-Aryan": ("o", "black"), "Dravidian": ("s", "white")}
    for family, (m, fc) in marks.items():
        d = by[by.language_family == family]
        ax.errorbar(100 * d.oracle_wer, d.cost, yerr=[d.cost - d.lo, d.hi - d.cost], fmt=m, ms=4,
                    mfc=fc, mec="black", ecolor="0.45", elinewidth=0.6, capsize=1.5)
        for r in d.itertuples():
            ax.annotate(r.level, (100 * r.oracle_wer, r.cost), xytext=LABEL_AT[r.level],
                        textcoords="data", fontsize=5.8, ha="center", va="center",
                        arrowprops=dict(arrowstyle="-", lw=0.35, color="0.35", shrinkA=1.5, shrinkB=2.5))
    ax.set_xlabel("Recognition error with reference diarization, WER (%)")
    ax.set_ylabel("ΔcpWER per point of confusion")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(width=0.6, length=2.5)
    handles = [Line2D([], [], color="black", ls="--", lw=1.0, label="All clips (interaction fit)"),
               Line2D([], [], marker="o", ls="", mfc="black", mec="black", ms=4, label="Indo-Aryan"),
               Line2D([], [], marker="s", ls="", mfc="white", mec="black", ms=4, label="Dravidian")]
    ax.legend(handles=handles, frameon=False, fontsize=6.3, loc="upper right")
    fig.tight_layout(pad=0.3)
    save(fig, "fig14_price_vs_wer")


if __name__ == "__main__":
    framework()
    dose_response()
    price_vs_wer()
