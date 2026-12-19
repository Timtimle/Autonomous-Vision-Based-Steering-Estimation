"""Regenerate paper-style result figures from the committed CSV histories.

Run from the checkout root with ``python -m scripts.plot_results``.
Only archived measurements are plotted; this script does not train a model.
PNG is for the README, while PDF/SVG preserve vector lines and text.
"""
from __future__ import annotations

import csv
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FormatStrFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "docs" / "figures"
RUNS = ROOT / "simulator_experiments"
FINAL = "nvidia_sobel_recovery"
BLUE = "#46769c"
OCHRE = "#cd9755"
GREEN = "#548b7d"
INK = "#252a2e"
GRAY = "#777d82"
SEED_COLORS = [BLUE, OCHRE, GREEN, "#8b739a"]

plt.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 11.5,
    "axes.titlesize": 12,
    "axes.labelsize": 11.5,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.edgecolor": INK,
    "axes.linewidth": 0.65,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "legend.frameon": False,
    "legend.fontsize": 10.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "path",
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
})


def read_history(path: Path) -> list[dict[str, float]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        history = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(handle)]
    if not history:
        raise ValueError(f"Empty history: {path}")
    for row in history:
        if not all(np.isfinite(v) for v in row.values()):
            raise ValueError(f"Non-finite metric: {path}")
        if "balanced_mae" in row:
            expected = (row["straight_mae"] + row["turn_mae"]) / 2
            if not np.isclose(row["balanced_mae"], expected, rtol=0, atol=1e-7):
                raise ValueError(f"Inconsistent balanced metric: {path}")
    return history


def style_axis(ax, *, grid="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(pad=4)
    ax.set_axisbelow(True)
    if grid:
        ax.grid(axis=grid, color="#e4e6e7", linewidth=0.55)


def save(fig, stem: str):
    FIGURES.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf", "svg"):
        fig.savefig(FIGURES / f"{stem}.{extension}", dpi=300,
                    bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def training():
    history = read_history(RUNS / FINAL / "history.csv")
    best = min(history, key=lambda r: r["balanced_mae"])
    selected = int(best["epoch"])
    epoch = np.array([int(r["epoch"]) for r in history])
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.45),
                             gridspec_kw={"width_ratios": [1, 1.35]})
    fig.subplots_adjust(left=0.068, right=0.99, bottom=0.17, top=0.87, wspace=0.25)
    for ax in axes:
        style_axis(ax)
        ax.set_xlim(1, epoch[-1])
        ax.set_xticks([1, 5, 10, 15, 20, int(epoch[-1])])
        ax.set_xlabel("Epoch")
        ax.axvline(selected, color=GRAY, linewidth=0.8,
                   linestyle=(0, (3, 3)), zorder=1)

    axes[0].set_title("(a) Training objective", loc="left", pad=12)
    axes[0].plot(epoch, [r["train_loss"] for r in history], color=BLUE, linewidth=1.7)
    axes[0].plot(selected, best["train_loss"], "o", color=BLUE,
                 markersize=4.8, markeredgecolor="white", markeredgewidth=0.8)
    axes[0].set_ylabel("Smooth L1 loss")
    axes[0].set_ylim(0.105, 0.195)
    axes[0].yaxis.set_major_locator(MultipleLocator(0.02))
    axes[0].yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    axes[0].annotate(f"Checkpoint: epoch {selected}",
                     xy=(selected, 0.173), xytext=(selected - 0.9, 0.173),
                     ha="right", va="center", fontsize=10.5, color=GRAY)

    axes[1].set_title("(b) Validation error", loc="left", pad=12)
    series = [("turn_mae", "Turn", OCHRE),
              ("balanced_mae", "Balanced", GREEN),
              ("mae", "Overall", BLUE)]
    for key, label, color in series:
        axes[1].plot(epoch, [r[key] for r in history], label=label,
                     color=color, linewidth=1.7)
        axes[1].plot(selected, best[key], "o", color=color, markersize=4.8,
                     markeredgecolor="white", markeredgewidth=0.8)
    axes[1].set_ylabel("MAE (normalized steering)")
    axes[1].set_ylim(0.185, 0.425)
    axes[1].yaxis.set_major_locator(MultipleLocator(0.05))
    axes[1].yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    axes[1].legend(loc="upper right", handlelength=1.7, ncol=3,
                   columnspacing=1.0, handletextpad=0.5,
                   bbox_to_anchor=(1.01, 1.02))
    save(fig, "training")
    print(f"{FINAL}: selected={selected}, logged={len(history)}, "
          f"MAE={best['mae']:.8f}, turn={best['turn_mae']:.8f}, "
          f"balanced={best['balanced_mae']:.8f}")


def validation_comparison():
    runs = [
        ("public_3cam_scratch", "Custom RGB"),
        ("public_3cam_sobel", "Custom + Sobel"),
        ("sobel_recovery", "Custom + Sobel + recovery"),
        (FINAL, "NVIDIA + Sobel + recovery"),
    ]
    selected = [(name, label, min(read_history(RUNS / name / "history.csv"),
                                 key=lambda r: r["balanced_mae"]))
                for name, label in runs]
    y = np.arange(len(selected))
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.0), sharey=True)
    fig.subplots_adjust(left=0.245, right=0.99, bottom=0.20, top=0.85, wspace=0.12)
    for ax, key, title, color in zip(
            axes, ["mae", "turn_mae"],
            ["(a) Overall MAE", "(b) Turn MAE"], [BLUE, OCHRE]):
        style_axis(ax, grid="x")
        values = [r[key] for _, _, r in selected]
        ax.barh(y, values, height=0.48, color=color, alpha=0.84, edgecolor="none")
        for row, value in enumerate(values):
            ax.text(value + 0.008, row, f"{value:.4f}", va="center", fontsize=10.5)
        ax.set_xlim(0, 0.365)
        ax.set_xticks([0, 0.1, 0.2, 0.3])
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        ax.set_xlabel("Normalized steering error")
        ax.set_title(title, loc="left", pad=12)
        ax.set_ylim(3.6, -0.6)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks(y, [label for _, label, _ in selected])
    axes[1].tick_params(axis="y", labelleft=False)
    save(fig, "validation_comparison")
    for name, _, row in selected:
        print(f"{name}: epoch {int(row['epoch'])}; "
              f"MAE {row['mae']:.8f}; turn {row['turn_mae']:.8f}; "
              f"balanced {row['balanced_mae']:.8f}")


def sullychen_ablation():
    seeds = [42, 123, 2026, 3407]
    groups = {}
    for condition in ["control", "unsharp", "roi40", "roi40_leaky"]:
        values = []
        for seed in seeds:
            history = read_history(ROOT / "steering-dip" /
                                   f"{condition}_seed{seed}" / "history.csv")
            values.append(min(r["val_mae"] for r in history))
        groups[condition] = values
        print(f"{condition}: mean={mean(values):.8f}; sample_SD={stdev(values):.8f}")

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.7))
    fig.subplots_adjust(left=0.07, right=0.97, bottom=0.18, top=0.76, wspace=0.27)
    pairings = [("control", "unsharp", "(a) ROI25: sharpening", ["Control", "Unsharp"]),
                ("roi40", "roi40_leaky", "(b) ROI40: regressor activation", ["ReLU", "LeakyReLU"])]
    markers = ["o", "s", "^", "D"]
    for ax, (left, right, title, labels) in zip(axes, pairings):
        style_axis(ax)
        for i, (seed, color, marker) in enumerate(zip(seeds, SEED_COLORS, markers)):
            ax.plot([0, 1], [groups[left][i], groups[right][i]],
                    color=color, linewidth=1.2, marker=marker, markersize=5,
                    markeredgecolor="white", markeredgewidth=0.6,
                    label=f"Seed {seed}", zorder=3)
        ax.set_title(title, loc="left", pad=10)
        ax.set_xlim(-0.22, 1.22)
        ax.set_xticks([0, 1], labels)
        ax.tick_params(axis="x", length=0, pad=8)
        ax.set_ylabel("Best validation MAE (SullyChen scale)")
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    axes[0].set_ylim(9.95, 10.95)
    axes[0].yaxis.set_major_locator(MultipleLocator(0.2))
    axes[1].set_ylim(8.9, 13.2)
    axes[1].yaxis.set_major_locator(MultipleLocator(1.0))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.53, 0.98),
               ncol=4, handlelength=2.1, columnspacing=2.5)
    save(fig, "sullychen_ablation")


if __name__ == "__main__":
    training()
    validation_comparison()
    sullychen_ablation()
