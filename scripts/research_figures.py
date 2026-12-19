"""Rebuild the empirical figures from the published samples, weights and CSVs."""
import csv
from pathlib import Path
from statistics import mean, stdev
from collections import defaultdict

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.dip.preprocess import preprocess_image
from src.dip.roi import crop_road
from src.model import NvidiaSobelCNN

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "docs/figures"
SAMPLES = FIG / "samples"
RUNS = ROOT / "simulator_experiments"
FINAL = "nvidia_sobel_recovery"
INK, MUTED = "#18354b", "#456172"
TEAL, BLUE, AMBER = "#00796f", "#255e9b", "#a6501f"
plt.rcParams.update({"font.size": 12, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED})


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def photo(name):
    return cv2.cvtColor(cv2.imread(str(SAMPLES / name)), cv2.COLOR_BGR2RGB)


def panel(ax, pixels, title, note="", *, gray=False):
    ax.imshow(pixels, interpolation="nearest", cmap="gray" if gray else None,
              vmin=0 if gray else None, vmax=1 if gray else None)
    ax.set_title(title, loc="left", fontsize=13, weight="bold", color=INK, pad=9)
    if note:
        ax.text(0, -.08, note, va="top", color=MUTED, transform=ax.transAxes)
    ax.set_axis_off()


def save(fig, name):
    fig.savefig(FIG / (name + ".png"), dpi=190, bbox_inches="tight", pad_inches=.15)
    plt.close(fig)


def features():
    frame = photo("011290.jpg")
    roi, boundary = crop_road(frame)
    rgb = preprocess_image(frame)
    x = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float() / 255
    model = NvidiaSobelCNN().eval()
    model.load_state_dict(torch.load(RUNS / FINAL / "best_model.pth",
                                     map_location="cpu", weights_only=True))
    tensors = []

    def capture(layer, inputs):
        tensors.append(inputs[0].clone())

    hook = model.features[0].register_forward_pre_hook(capture)
    with torch.inference_mode():
        model(x)
    hook.remove()
    assert torch.equal(tensors[0][:, :3], x)
    channels = tensors[0][0].numpy()
    assert channels.shape == (4, 66, 200)
    fig = plt.figure(figsize=(13.5, 6.1))
    grid = fig.add_gridspec(2, 3, width_ratios=[1, 1, .76], wspace=.13, hspace=.22)
    ax = fig.add_subplot(grid[0, 0])
    panel(ax, frame, "Camera frame", f"320 × 160 px  ·  crop at row {boundary}")
    ax.axhline(boundary - .5, color="white", linewidth=3.2)
    ax.axhline(boundary - .5, color=AMBER, linewidth=2.2, ls="--")
    panel(fig.add_subplot(grid[0, 1]), roi, "Road region", "320 × 120 px  ·  bottom 75%")
    panel(fig.add_subplot(grid[1, 0]), rgb, "Resized RGB", "200 × 66 px  ·  area interpolation")
    panel(fig.add_subplot(grid[1, 1]), channels[3], "Sobel magnitude",
          "Fixed gradients  ·  clipped to [0, 1]", gray=True)
    stack = grid[:, 2].subgridspec(4, 1, hspace=.05)
    for i, name in enumerate(["R", "G", "B", "Edge"]):
        ax = fig.add_subplot(stack[i])
        ax.imshow(channels[i], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_axis_off()
        if i == 0:
            ax.set_title("Conv1 input  ·  4 × 66 × 200", color=TEAL, loc="left",
                         fontsize=13, weight="bold", pad=10)
        ax.text(1.04, .5, name, transform=ax.transAxes, va="center", color=TEAL, weight="bold")
    save(fig, "features")


def recovery():
    row = rows(SAMPLES / "recording.csv")[0]
    y = float(row["steering"])
    fig, axes = plt.subplots(2, 3, figsize=(13.8, 4.95))
    fig.subplots_adjust(wspace=.09, hspace=.50)
    for ax, camera, offset in zip(axes[0], ["left", "center", "right"], [.20, 0, -.20]):
        pixels = preprocess_image(photo(row[camera]))
        target = np.clip(y + offset, -1, 1)
        panel(ax, pixels, camera.capitalize() + " camera",
              f"Offset {offset:+.2f}   ·   target {target:+.2f}")
    # Fixed draw from the center-camera branch of RecoveryDataset in steer-train.
    image = preprocess_image(photo(row["center"]))
    dx = -14
    h, w = image.shape[:2]
    matrix = np.float32([[1, 0, dx], [0, 1, 0]])
    shifted = cv2.warpAffine(image, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)
    adjusted = y + .01 * dx
    panel(axes[1, 0], image, "Original center view", f"Recorded steering {y:+.2f}")
    panel(axes[1, 1], shifted, "Translate 14 px left", f"Target {np.clip(adjusted, -1, 1):+.2f}")
    panel(axes[1, 2], cv2.flip(shifted, 1), "Flip translated view",
          f"Target {np.clip(-adjusted, -1, 1):+.2f}")
    save(fig, "recovery")


def simulator():
    fig, axes = plt.subplots(1, 4, figsize=(14, 2.4))
    fig.subplots_adjust(wspace=.045)
    for ax, name, label in zip(axes, ["031970", "033850", "011290", "022570"],
                               ["Lake  ·  approach", "Lake  ·  shoreline",
                                "Mountain  ·  descent", "Mountain  ·  shadow"]):
        panel(ax, photo(name + ".jpg"), label)
    save(fig, "simulator")
    fig, axes = plt.subplots(2, 2, figsize=(10, 5.6))
    fig.subplots_adjust(wspace=.055, hspace=.04)
    for i, (name, label) in enumerate([("000430", "Visible road edge"),
                                      ("000780", "Partial road view")]):
        panel(axes[0, i], photo("road-" + name + ".jpg"), label)
        panel(axes[1, i], photo("overlay-" + name + ".jpg"), "")
    save(fig, "segmentation")


def empirical_results():
    groups = defaultdict(dict)
    for path in sorted((ROOT / "steering-dip").glob("*/history.csv")):
        group, seed = path.parent.name.split("_seed")
        groups[group][int(seed)] = min(float(r["val_mae"]) for r in rows(path))
    for group, runs in groups.items():
        scores = [runs[k] for k in sorted(runs)]
        sd = f"{stdev(scores):.4f}" if len(scores) > 1 else "-"
        print(group, " ".join(f"{s:.4f}" for s in scores), f"mean {mean(scores):.4f}", "SD", sd)

    for path in sorted(RUNS.glob("*/history.csv")):
        history = rows(path)
        for r in history:
            expected = (float(r["straight_mae"]) + float(r["turn_mae"])) / 2
            assert np.isclose(float(r["balanced_mae"]), expected, atol=1e-7, rtol=0)
        best = min(history, key=lambda r: float(r["balanced_mae"]))
        print(path.parent.name, best["epoch"], len(history),
              *(f"{float(best[k]):.5f}" for k in ("mae", "turn_mae", "balanced_mae")))
    history = rows(RUNS / FINAL / "history.csv")
    epoch = [int(r["epoch"]) for r in history]
    best = min(history, key=lambda r: float(r["balanced_mae"]))
    selected = int(best["epoch"])
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 3.85), width_ratios=[1, 1.7])
    fig.subplots_adjust(wspace=.18)
    for ax, title in zip(axes, ["Training loss", "Validation error"]):
        ax.set_title(title, loc="left", color=INK, fontsize=14, weight="bold", pad=12)
        ax.set_xlabel("Epoch")
        ax.set_xlim(.7, epoch[-1] + .3)
        ax.set_xticks([1, 5, 10, 15, selected, 20, epoch[-1]])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.grid(axis="y", color="#d7e3e8", lw=.8)
        ax.axvline(selected, ls="--", color=MUTED, lw=1.25)
    axes[0].plot(epoch, [float(r["train_loss"]) for r in history], color=BLUE, lw=2.2)
    axes[0].set_ylabel("Smooth L1")
    axes[0].text(selected - .6, .185, f"Selected at {selected}", ha="right", color=MUTED)
    for key, label, color in [("turn_mae", "Turn", AMBER), ("balanced_mae", "Balanced", TEAL),
                              ("mae", "Overall", BLUE)]:
        axes[1].plot(epoch, [float(r[key]) for r in history], color=color, lw=2.2, label=label)
        axes[1].scatter(selected, float(best[key]), s=56, color=color, edgecolors="white", zorder=4)
    axes[1].set_ylabel("MAE")
    axes[1].legend(loc="lower right", bbox_to_anchor=(1.03, 1.015), ncol=3,
                   frameon=False, fontsize=11, handlelength=1.5, columnspacing=1.1)
    save(fig, "training")


if __name__ == "__main__":
    features()
    recovery()
    simulator()
    empirical_results()
