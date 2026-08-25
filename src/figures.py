"""All paper figures (the docx's "Recommended Figures and Tables" list).

    uv run python -m figures            # from src/, or:
    uv run python scripts/make_figures.py

Every figure obeys the same rules the analysis does, because a figure that
contradicts the text is worse than no figure:

- **WDER is floor-corrected.** Raw WDER contains a measurement artifact that
  scales with segment density and overlap (`stats.wder_floor_correction`).
  Plotting raw WDER against DER would draw a relationship that is partly an
  artifact of the metric. Where raw WDER is shown it is labelled as such.
- **Aggregates are pooled, never means of rates** (`stats.pooled`), matching the
  published duration-weighted figures.
- **Bins are the ones fixed in CLAUDE.md** before results existed — overlap,
  speaker and CMI bins are never re-cut to improve a figure.
- **Cross-language comparison is near-field only.** Condition mix is otherwise
  confounded with language.
- Error bars, where shown, are recording-clustered bootstrap intervals.

Figure 1 (the framework schematic) is a drawing, not a plot; `fig01_framework`
lays out the pipeline honestly but is a placeholder for a properly designed
vector graphic.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from constants import DATA_DIR  # noqa: E402
from stats import cluster_bootstrap_ci, pooled, wder_floor_correction  # noqa: E402

FIGDIR = Path(__file__).resolve().parent.parent / "reports" / "figures"

# Okabe-Ito: colourblind-safe, and prints legibly in greyscale.
CONDITION_COLOR = {
    "Near field": "#0072B2",
    "Far field": "#D55E00",
    "In the wild": "#009E73",
}
COMPONENT_COLOR = {"miss": "#0072B2", "false_alarm": "#E69F00", "confusion": "#D55E00"}

# Bins fixed in CLAUDE.md before any result was seen. Order matters for plots.
OVERLAP_ORDER = ["<5%", "5-10%", "10-20%", ">20%"]
SPEAKER_ORDER = ["2", "3-4", "5+"]
CONDITION_ORDER = ["Near field", "Far field", "In the wild"]


def _style() -> None:
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.5,
        "legend.frameon": False,
        "legend.fontsize": 8,
    })


def _save(fig: plt.Figure, name: str) -> Path:
    FIGDIR.mkdir(parents=True, exist_ok=True)
    path = FIGDIR / f"{name}.png"
    fig.savefig(path)
    fig.savefig(FIGDIR / f"{name}.pdf")
    plt.close(fig)
    return path


def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """clip scores (floor-corrected), clip metadata, segment alignment."""
    base = pd.read_parquet(DATA_DIR / "clip_scores.parquet")
    oracle = pd.read_parquet(DATA_DIR / "clip_scores_oracle.parquet")
    scores = wder_floor_correction(base, oracle)
    meta = pd.read_parquet(DATA_DIR / "clip_meta.parquet")
    seg = pd.read_parquet(DATA_DIR / "segment_alignment.parquet")
    return scores, meta, seg


# --------------------------------------------------------------------------- #
# 1. Framework schematic
# --------------------------------------------------------------------------- #

def fig01_framework() -> Path:
    """The §4.1 pipeline: audio -> diarization -> ASR -> alignment -> propagation.

    Placeholder. This is a diagram, and a hand-designed vector version will read
    better than boxes drawn by matplotlib. Kept in code so the figure list is
    complete and the stages stay accurate as the pipeline changes.
    """
    stages = [
        ("Audio\n(single channel)", "#EEEEEE"),
        ("Diarization\npyannote 3.1", "#CFE3F3"),
        ("ASR per turn\nIndicConformer", "#CFE3F3"),
        ("Reference\nalignment §4.3", "#FCE3C7"),
        ("E1–E4\ntaxonomy §4.4", "#FCE3C7"),
        ("Propagation\n§4.5–4.6", "#D9F0E4"),
    ]
    fig, ax = plt.subplots(figsize=(11, 2.0))
    ax.set_xlim(0, len(stages)); ax.set_ylim(0, 1); ax.axis("off")
    for i, (label, color) in enumerate(stages):
        ax.add_patch(plt.Rectangle((i + 0.06, 0.25), 0.88, 0.5,
                                   facecolor=color, edgecolor="#444444", lw=0.8))
        ax.text(i + 0.5, 0.5, label, ha="center", va="center", fontsize=8)
        if i < len(stages) - 1:
            ax.annotate("", xy=(i + 1.06, 0.5), xytext=(i + 0.94, 0.5),
                        arrowprops=dict(arrowstyle="->", lw=1.0, color="#444444"))
    ax.text(len(stages) / 2, 0.04,
            "DER decomposition feeds the propagation analysis; the baseline is frozen throughout",
            ha="center", fontsize=7.5, style="italic", color="#555555")
    return _save(fig, "fig01_framework")


# --------------------------------------------------------------------------- #
# 2. Dataset distribution
# --------------------------------------------------------------------------- #

def fig02_dataset(meta: pd.DataFrame) -> Path:
    """Clips and hours per language, split by acoustic condition (§3.2–3.4).

    Shows the coverage imbalance that forces §6.7 to be near-field-only: far-field
    exists for 8 languages and in-the-wild for 10, so a cross-language comparison
    over all conditions would confound language with condition.
    """
    hours = (meta.assign(h=meta.duration_seconds / 3600)
             .pivot_table(index="language", columns="dataset_type", values="h",
                          aggfunc="sum", fill_value=0.0))
    hours = hours.reindex(columns=[c for c in CONDITION_ORDER if c in hours.columns])
    hours = hours.loc[hours.sum(axis=1).sort_values(ascending=True).index]

    fig, ax = plt.subplots(figsize=(7, 6))
    left = np.zeros(len(hours))
    for cond in hours.columns:
        ax.barh(hours.index, hours[cond], left=left,
                color=CONDITION_COLOR.get(cond, "#999999"), label=cond, height=0.72)
        left += hours[cond].values
    for y, (lang, total) in enumerate(hours.sum(axis=1).items()):
        n = int((meta.language == lang).sum())
        ax.text(total + 0.15, y, f"{n}", va="center", fontsize=7, color="#555555")

    ax.set_xlabel("hours of audio   (clip count at right)")
    ax.set_title("Corpus by language and acoustic condition\n"
                 "1,164 clips / 590 recordings / 107.7 h", loc="left")
    ax.legend(loc="lower right")
    return _save(fig, "fig02_dataset_distribution")


# --------------------------------------------------------------------------- #
# 3-4. The scatter plots, and the contrast that matters
# --------------------------------------------------------------------------- #

def _scatter(ax, df, ycol, ylabel, title, note=None):
    for cond in CONDITION_ORDER:
        g = df[df.dataset_type == cond]
        if not len(g):
            continue
        ax.scatter(100 * g.der, 100 * g[ycol], s=7, alpha=0.45,
                   color=CONDITION_COLOR[cond], label=cond, linewidths=0)
    x, y = 100 * df.der.values, 100 * df[ycol].values
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() > 2:
        b, a = np.polyfit(x[ok], y[ok], 1)
        xs = np.linspace(x[ok].min(), x[ok].max(), 50)
        # Floor-corrected WDER is clipped at zero, so an unclipped fit line runs
        # below the data at low DER and reads as a plotting error. Clip the line
        # to the range the outcome can actually take.
        ax.plot(xs, np.clip(a + b * xs, 0 if y[ok].min() >= 0 else None, None),
                color="#333333", lw=1.2)
        r = np.corrcoef(x[ok], y[ok])[0, 1]
        ax.text(0.03, 0.95, f"r = {r:+.3f}", transform=ax.transAxes,
                va="top", fontsize=9, fontweight="bold")
        zeros = float((y[ok] <= 0).mean())
        if zeros > 0.02:
            ax.text(0.03, 0.88,
                    f"{100*zeros:.0f}% of clips sit at zero — no attribution\n"
                    "error above the measurement floor",
                    transform=ax.transAxes, va="top", fontsize=6.5, color="#555555")
    ax.set_xlabel("DER (%)")
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
    if note:
        ax.text(0.03, 0.87, note, transform=ax.transAxes, va="top",
                fontsize=7, color="#B00020", style="italic")


def fig03_der_vs_wder(scores: pd.DataFrame) -> Path:
    """DER vs WDER, floor-corrected — and DER vs WER as the control (§6.2).

    The docx asks for the DER-vs-WDER scatter alone. Shown beside DER-vs-WER
    because the *contrast* is the honest headline: WER ignores speakers entirely,
    so DER has no mechanical route into it. A strong DER-WDER slope beside a weak
    DER-WER slope is the evidence; the WDER panel alone is not.
    """
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), sharex=True)
    _scatter(axes[0], scores, "wder_excess", "WDER, floor-corrected (%)",
             "Attribution error tracks diarization")
    _scatter(axes[1], scores, "wer", "WER (%)",
             "Recognition error does not")
    axes[0].legend(loc="lower right")
    fig.suptitle("§6.2  The contrast: DER predicts attribution error, not recognition error",
                 x=0.02, ha="left", fontsize=10)
    fig.tight_layout()
    return _save(fig, "fig03_der_vs_wder_and_wer")


def fig04_der_vs_cpwer(scores: pd.DataFrame) -> Path:
    """DER vs cpWER (§6.2), flagged for the mechanical component it contains."""
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    _scatter(ax, scores, "cpwer", "cpWER (%)", "§6.2  DER vs cpWER",
             note="cpWER contains speaker-assignment error by\n"
                  "construction — correlation is partly mechanical")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return _save(fig, "fig04_der_vs_cpwer")


# --------------------------------------------------------------------------- #
# 5. Component effect sizes
# --------------------------------------------------------------------------- #

def fig05_component_effects() -> Path:
    """§6.3 — standardized component effects on WDER, with WER as the control.

    Reads `reports/stage3_*.csv` rather than refitting, so the figure cannot
    disagree with the numbers in the text.

    The WER panel is the point of the figure: if the ranking there inverts, the
    components predict *attribution* error specifically rather than error in
    general, which is what makes the propagation claim more than a correlation.
    """
    rep = FIGDIR.parent
    wder = pd.read_csv(rep / "stage3_component_ranking.csv")
    wer_path = rep / "stage3_cluster_robust_wer.csv"
    wer = pd.read_csv(wer_path, index_col=0) if wer_path.exists() else None

    fig, axes = plt.subplots(1, 2, figsize=(9, 2.4), sharey=True)
    order = list(wder.sort_values("std_coef").component)

    ax = axes[0]
    for _, r in wder.iterrows():
        y = order.index(r.component)
        ax.plot([r.ci_lo, r.ci_hi], [y, y], color=COMPONENT_COLOR[r.component], lw=2.5)
        ax.plot(r.std_coef, y, "o", color=COMPONENT_COLOR[r.component], ms=7)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([c.replace("_", " ") for c in order])
    ax.axvline(0, color="#888888", lw=0.8, ls="--")
    ax.set_xlabel("standardized effect on WDER (floor-corrected)")
    ax.set_title("Speaker confusion dominates", loc="left")

    ax = axes[1]
    if wer is not None:
        for comp in order:
            if comp not in wer.index:
                continue
            r = wer.loc[comp]
            y = order.index(comp)
            ax.plot([r["ci_lo"], r["ci_hi"]], [y, y], color=COMPONENT_COLOR[comp], lw=2.5)
            ax.plot(r["coef"], y, "o", color=COMPONENT_COLOR[comp], ms=7)
    ax.axvline(0, color="#888888", lw=0.8, ls="--")
    ax.set_xlabel("standardized effect on WER")
    ax.set_title("Control: the ranking inverts", loc="left")

    fig.suptitle("§6.3  Which DER component propagates?   "
                 "OLS, SEs clustered on recording_id",
                 x=0.02, ha="left", fontsize=10)
    fig.tight_layout()
    return _save(fig, "fig05_component_effects")


# --------------------------------------------------------------------------- #
# 6-8. Conditioning factors
# --------------------------------------------------------------------------- #

def _binned_panel(ax, scores, bincol, order, metrics, xlabel):
    present = [b for b in order if b in set(scores[bincol].dropna())]
    width = 0.8 / len(metrics)
    for k, (metric, label, color) in enumerate(metrics):
        vals, los, his = [], [], []
        for b in present:
            g = scores[scores[bincol] == b]
            point, lo, hi = cluster_bootstrap_ci(
                g, lambda d, m=metric: pooled(d)[m], n_boot=400)
            vals.append(point); los.append(point - lo); his.append(hi - point)
        xs = np.arange(len(present)) + (k - (len(metrics) - 1) / 2) * width
        ax.bar(xs, vals, width=width * 0.92, color=color, label=label)
        ax.errorbar(xs, vals, yerr=[los, his], fmt="none",
                    ecolor="#333333", elinewidth=0.8, capsize=2)
    ax.set_xticks(np.arange(len(present)))
    ax.set_xticklabels(present)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("%")
    for i, b in enumerate(present):
        ax.text(i, 0.5, f"n={int((scores[bincol] == b).sum())}",
                ha="center", fontsize=6.5, color="#FFFFFF")


TRIPLE = [("der", "DER", "#0072B2"), ("cpwer", "cpWER", "#E69F00"),
          ("wder", "WDER (raw)", "#D55E00")]


def fig06_overlap(scores: pd.DataFrame) -> Path:
    """§6.4 — performance across the pre-registered overlap bins."""
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    _binned_panel(ax, scores, "overlap_bin", OVERLAP_ORDER, TRIPLE,
                  "overlap ratio (bins fixed a priori)")
    ax.legend(loc="upper left")
    ax.set_title("§6.4  Error rises monotonically with overlapped speech\n"
                 "bars are pooled; whiskers are recording-clustered 95% CIs", loc="left")
    fig.tight_layout()
    return _save(fig, "fig06_overlap_bins")


def fig07_condition(scores: pd.DataFrame) -> Path:
    """§6.5 — performance across acoustic conditions."""
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    _binned_panel(ax, scores, "dataset_type", CONDITION_ORDER, TRIPLE,
                  "acoustic condition")
    ax.legend(loc="upper left")
    ax.set_title("§6.5  Acoustic condition\n"
                 "in-the-wild scores best because it has the least overlap (6.0%), "
                 "not because it is clean", loc="left")
    fig.tight_layout()
    return _save(fig, "fig07_conditions")


def fig08_speakers(scores: pd.DataFrame) -> Path:
    """§6.6 — speaker count. Confounded with overlap at r = +0.45; say so."""
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    _binned_panel(ax, scores, "speaker_bin", SPEAKER_ORDER, TRIPLE,
                  "speakers per clip")
    ax.legend(loc="upper left")
    ax.set_title("§6.6  Speaker count\n"
                 "confounded with overlap (r = +0.45) — never attribute an effect "
                 "to one without controlling the other", loc="left")
    fig.tight_layout()
    return _save(fig, "fig08_speaker_count")


# --------------------------------------------------------------------------- #
# 9. Language heatmap
# --------------------------------------------------------------------------- #

def fig09_language_heatmap(scores: pd.DataFrame) -> Path:
    """§6.7 — per-language diagnostic metrics, near-field only.

    Near-field only because all 22 languages have it and only 8 have far-field:
    comparing across the full corpus would confound language with condition mix.
    Sorted by DER so the difficulty ordering is readable.
    """
    nf = scores[scores.dataset_type == "Near field"]
    rows = []
    for lang, g in nf.groupby("language"):
        a = pooled(g)
        rows.append(dict(language=lang, DER=a["der"], miss=a["miss"],
                         FA=a["false_alarm"], conf=a["confusion"],
                         cpWER=a["cpwer"], WDER=a["wder"], n=len(g)))
    t = pd.DataFrame(rows).set_index("language").sort_values("DER")
    counts = t.pop("n")

    fig, ax = plt.subplots(figsize=(7.2, 7.0))
    # Per-column normalisation: the metrics live on different scales, and a single
    # shared scale would render the components invisible beside cpWER.
    norm = (t - t.min()) / (t.max() - t.min()).replace(0, 1)
    im = ax.imshow(norm.values, cmap="YlOrRd", aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(range(len(t.columns)))
    ax.set_xticklabels(t.columns)
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels([f"{L}  (n={counts[L]})" for L in t.index], fontsize=8)
    ax.grid(False)
    for i in range(len(t)):
        for j in range(len(t.columns)):
            v = t.iloc[i, j]
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7,
                    color="#222222" if norm.iloc[i, j] < 0.6 else "#FFFFFF")
    ax.set_title("§6.7  Per-language diagnostics, near-field only\n"
                 "shading normalised per column; values are percentages", loc="left")
    fig.colorbar(im, ax=ax, shrink=0.5, label="within-column min→max")
    fig.tight_layout()
    return _save(fig, "fig09_language_heatmap")


# --------------------------------------------------------------------------- #
# 10-11. The two figures the findings demand but the docx did not anticipate
# --------------------------------------------------------------------------- #

def fig10_taxonomy(seg: pd.DataFrame) -> Path:
    """§4.4 — E1–E4 by count and by duration, and why the difference matters.

    Not in the docx's figure list, which treats the taxonomy as a table. It needs
    a figure: the count and duration weightings disagree sharply, and that
    disagreement is one of the paper's main arguments — duration-weighted
    reporting, which the benchmark paper uses throughout, hides failures that
    concentrate in short segments.
    """
    d = seg[seg.error_class.notna()]
    classes = ["E1", "E2", "E3", "E4"]
    names = {"E1": "E1 successful", "E2": "E2 ASR-only",
             "E3": "E3 attribution", "E4": "E4 compound"}
    colors = {"E1": "#009E73", "E2": "#E69F00", "E3": "#0072B2", "E4": "#D55E00"}

    by_count = d.groupby("error_class").size().reindex(classes, fill_value=0)
    by_dur = d.groupby("error_class").duration.sum().reindex(classes, fill_value=0)
    pc = 100 * by_count / by_count.sum()
    pd_ = 100 * by_dur / by_dur.sum()

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6),
                             gridspec_kw={"width_ratios": [1, 1.25]})

    ax = axes[0]
    xs = np.arange(len(classes))
    ax.bar(xs - 0.2, pc.values, width=0.38, color=[colors[c] for c in classes])
    ax.bar(xs + 0.2, pd_.values, width=0.38, color=[colors[c] for c in classes],
           alpha=0.45, hatch="///")
    ax.set_xticks(xs); ax.set_xticklabels(classes)
    ax.set_ylabel("% of classified segments")
    # Bars are coloured by class, so a legend keyed on colour would be wrong here.
    # Neutral proxies key the legend on the thing that actually varies: the hatch.
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor="#777777", label="by segment count"),
                       Patch(facecolor="#777777", alpha=0.45, hatch="///",
                             label="duration-weighted")],
              loc="upper right")
    ax.set_ylim(0, max(pc.max(), pd_.max()) * 1.28)
    ax.set_title("The two weightings disagree", loc="left")
    for x, (a, b) in enumerate(zip(pc.values, pd_.values)):
        ax.text(x - 0.2, a + 1, f"{a:.0f}", ha="center", fontsize=7)
        ax.text(x + 0.2, b + 1, f"{b:.0f}", ha="center", fontsize=7)

    ax = axes[1]
    order = ["1", "2-4", "5-9", "10+"]
    present = [b for b in order if b in set(d.length_bin)]
    bottom = np.zeros(len(present))
    for c in classes:
        vals = [100 * (d[d.length_bin == b].error_class == c).mean() for b in present]
        ax.bar(present, vals, bottom=bottom, color=colors[c], label=names[c], width=0.7)
        bottom += np.array(vals)
    ax.set_xlabel("reference segment length (words)")
    ax.set_ylabel("% of segments")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    ax.set_title("Failure concentrates in short segments", loc="left")

    fig.suptitle("§4.4  Error-propagation taxonomy — duration weighting hides "
                 "the failures", x=0.02, ha="left", fontsize=10)
    fig.tight_layout()
    return _save(fig, "fig10_taxonomy")


def fig11_causal(scores: pd.DataFrame) -> Path:
    """Oracle vs baseline — diarization's causal cost, with clustered CIs.

    Also not in the docx list, and arguably the strongest figure in the paper:
    same recognizer, same audio, only the speaker boundaries differ, so these are
    effects of diarization rather than associations with it.
    """
    rows = []
    for metric, label in (("wer", "WER"), ("cpwer", "cpWER"), ("wder", "WDER")):
        floor = f"{metric}_floor"
        if floor not in scores.columns:
            continue
        point, lo, hi = cluster_bootstrap_ci(
            scores, lambda d, m=metric, f=floor: 100 * (d[m] - d[f]).mean())
        rows.append((label, point, lo, hi))

    fig, ax = plt.subplots(figsize=(6.0, 2.8))
    ys = np.arange(len(rows))
    for y, (label, point, lo, hi) in zip(ys, rows):
        crosses_zero = lo <= 0 <= hi
        color = "#999999" if crosses_zero else "#D55E00"
        ax.plot([lo, hi], [y, y], color=color, lw=3)
        ax.plot(point, y, "o", color=color, ms=8)
        ax.text(hi + 0.25, y, f"{point:+.2f} pp", va="center", fontsize=8, color=color)
    ax.axvline(0, color="#333333", lw=1.0, ls="--")
    ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in rows])
    # Headroom for the value labels, which sit outside the interval.
    ax.set_xlim(min(0, min(r[2] for r in rows)) - 0.3,
                max(r[3] for r in rows) * 1.28)
    ax.set_xlabel("cost of imperfect diarization (percentage points)")
    ax.set_title("Causal decomposition: baseline − oracle diarization\n"
                 "identical ASR and audio; grey = interval includes zero", loc="left")
    fig.tight_layout()
    return _save(fig, "fig11_causal_decomposition")


# --------------------------------------------------------------------------- #

def make_all() -> list[Path]:
    _style()
    scores, meta, seg = load()
    out = [
        fig01_framework(),
        fig02_dataset(meta),
        fig03_der_vs_wder(scores),
        fig04_der_vs_cpwer(scores),
        fig06_overlap(scores),
        fig07_condition(scores),
        fig08_speakers(scores),
        fig09_language_heatmap(scores),
        fig10_taxonomy(seg),
        fig11_causal(scores),
    ]
    try:
        out.insert(4, fig05_component_effects())
    except FileNotFoundError:
        print("  fig05 skipped — run scripts/run_stats.py first")
    return out


if __name__ == "__main__":
    for p in make_all():
        print(f"  wrote {p.name}")
