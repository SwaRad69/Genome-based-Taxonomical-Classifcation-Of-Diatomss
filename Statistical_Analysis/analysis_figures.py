"""Publication figures for the comparative benchmark."""

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
import numpy as np

from benchmark_inputs import MODELS, SAMPLING

DATASETS = ("Min5", "Min10")
COLORS = ("#356899", "#007e6c", "#ad4d30")
INK = "#22292f"
MUTED = "#5a656d"
GRID = "#e0e5e8"


def save(fig, folder, name):
    for extension in ("png", "svg"):
        fig.savefig(folder / f"{name}.{extension}", dpi=400, bbox_inches="tight",
                    pad_inches=0.22, facecolor="white")
    plt.close(fig)


def publish_figures(test, hypotheses, folder):
    folder.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12,
        "axes.titleweight": "bold", "text.color": INK, "axes.labelcolor": INK,
        "axes.edgecolor": "#8b969c", "xtick.color": INK, "ytick.color": INK,
        "axes.spines.right": False, "axes.spines.top": False, "svg.fonttype": "none",
    })
    values = test.set_index(["dataset", "model", "sampling"]).F1_macro
    grouped_bars(values, folder)
    heatmap(values, folder)
    forest_plot(hypotheses, folder)


def grouped_bars(values, folder):
    fig, axes = plt.subplots(1, 2, figsize=(10.3, 4.0), sharey=True)
    x = np.arange(len(MODELS))
    for dataset, ax in zip(DATASETS, axes, strict=True):
        for index, (sampling, color) in enumerate(zip(SAMPLING, COLORS, strict=True)):
            heights = [values[dataset, model, sampling] for model in MODELS]
            ax.bar(x + (index - 1) * 0.24, heights, width=0.23, color=color, label=sampling,
                   zorder=3)
        ax.set(xticks=x, xticklabels=MODELS, ylim=(0, 1), title=dataset)
        ax.yaxis.set_major_locator(MultipleLocator(0.2))
        ax.grid(axis="y", color=GRID, zorder=0)
        ax.tick_params(axis="both", length=0, pad=6)
    axes[0].set_ylabel("Held-out macro F1")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    fig.subplots_adjust(top=0.78, bottom=0.18, wspace=0.13)
    save(fig, folder, "heldout_macro_f1_grouped_bars")


def heatmap(values, folder):
    grid = np.array([[values[d, m, s] for d in DATASETS for s in SAMPLING] for m in MODELS])
    fig, ax = plt.subplots(figsize=(8.6, 3.35))
    heat = ax.pcolormesh(np.arange(7) - 0.5, np.arange(5) - 0.5, grid,
                         cmap="Blues", vmin=0, vmax=1, shading="flat")
    ax.invert_yaxis()
    for (i, j), observed in np.ndenumerate(grid):
        ax.text(j, i, f"{observed:.4f}", ha="center", va="center",
                color="white" if observed >= 0.65 else INK)
    ax.set_xticks(range(6), labels=SAMPLING * 2)
    ax.set_yticks(range(4), labels=MODELS)
    ax.tick_params(axis="both", length=0, pad=6)
    ax.xaxis.tick_top()
    for x, dataset in ((1 / 4, "Min5"), (3 / 4, "Min10")):
        ax.text(x, 1.17, dataset, transform=ax.transAxes, ha="center",
                va="bottom", fontweight="bold")
    ax.set_xticks(np.arange(-0.5, 6, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 4, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.9)
    ax.axvline(2.5, color="white", linewidth=3)
    ax.tick_params(which="minor", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    bar = fig.colorbar(heat, ax=ax, shrink=0.8, pad=0.045, ticks=np.linspace(0, 1, 6))
    bar.solids.set_rasterized(False)
    bar.set_label("Held-out macro F1")
    bar.outline.set_visible(False)
    save(fig, folder, "heldout_macro_f1_heatmap")


def forest_plot(results, folder):
    fig = plt.figure(figsize=(12.6, 8.2))
    grid = fig.add_gridspec(6, 2, width_ratios=[1.05, 1], wspace=0.78, hspace=0.0)
    a = fig.add_subplot(grid[:, 0])
    b = fig.add_subplot(grid[1:5, 1])
    h1 = results.loc[results.hypothesis == "H1"]
    paired = results.loc[results.permutation_p_holm.notna()]
    x1 = h1.reported_macro_f1_difference.to_numpy() * 100
    y1 = np.arange(len(h1)) + np.repeat([0.0, 0.9], len(h1) // 2)
    a.scatter(x1, y1, s=29, facecolors="white", edgecolors=COLORS[0], linewidths=1.2, zorder=3)
    a.axhline(np.mean(y1[8:10]), color=GRID, lw=0.9)
    a.set_yticks(y1, [f"{r.dataset}  ·  {r.model_b}  ·  {r.sampling_a}"
                      for r in h1.itertuples(index=False)])
    a.set(xlim=(-77, 4), ylim=(y1[-1] + 0.75, -0.75))
    a.set_title("A   DNABERT-S vs. classical models", loc="left", pad=28)
    a.text(0, 1.013, "Reported differences only · pairing unavailable",
           transform=a.transAxes, color=MUTED)
    a.set_xlabel("DNABERT-S − classical model (percentage points)")
    # Keep the two thresholds together for the paired sampling comparisons.
    paired = paired.sort_values(["dataset", "hypothesis", "comparison_id"], ascending=[False, True, False])
    y2 = np.arange(len(paired)) + np.repeat([0.0, 0.75], len(paired) // 2)
    for y, row in zip(y2, paired.itertuples(index=False), strict=True):
        significant = row.permutation_p_holm <= 0.05
        color = COLORS[1] if significant else MUTED
        delta = row.paired_macro_f1_difference * 100
        lo, hi = row.bootstrap_ci_low * 100, row.bootstrap_ci_high * 100
        b.hlines(y, lo, hi, color=color, linewidth=1.4)
        b.scatter(delta, y, s=30, color=color, zorder=3)
        if significant:
            b.text(hi + 1.2, y, "*", color=color, va="center", fontweight="bold", fontsize=12)
    b.axhline(np.mean(y2[2:4]), color=GRID, lw=0.9)
    b.set_yticks(y2, [f"{r.dataset}  ·  {r.sampling_a} vs. {r.sampling_b}"
                      for r in paired.itertuples(index=False)])
    b.set(xlim=(-5, 65), ylim=(y2[-1] + 0.7, -0.7))
    b.set_title("B   DNABERT-S sampling comparisons", loc="left", pad=28)
    b.text(0, 1.025, "Paired macro F1 differences with 95% bootstrap CIs",
           transform=b.transAxes, color=MUTED)
    b.set_xlabel("Sampling A − sampling B (percentage points)")
    b.legend(handles=[Line2D([], [], linestyle="none", marker="$*$", color=COLORS[1],
                             markersize=8, label="Holm-adjusted permutation p ≤ 0.05")],
             loc="upper left", bbox_to_anchor=(0, -0.14), frameon=False, borderaxespad=0)
    for ax in (a, b):
        ax.axvline(0, color="#7b858c", lw=1, zorder=1)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="both", length=0, pad=6)
    fig.subplots_adjust(left=0.24, right=0.98, top=0.89, bottom=0.09)
    save(fig, folder, "macro_f1_difference_forest_plot")
