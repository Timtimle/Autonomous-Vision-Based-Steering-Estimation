"""Rebuild paper-style image plates from the repository's recorded samples.

Run from the project root: python -m scripts.image_panels
The image processing plate uses the unchanged deployed model's fixed Sobel
operator. Historical DIP examples and lane overlays are displayed as saved;
they are not regenerated predictions or ground-truth annotations.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "docs" / "figures"
SAMPLES = FIG / "samples"
INK = "#202428"
GRAY = "#575d62"
BLUE = "#46769c"
OCHRE = "#cd9755"


def style():
    plt.rcParams.update({
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "font.size": 10.5,
        "text.color": INK,
        "axes.labelcolor": INK,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def read_image(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def place_image(fig, image, x, top, width, title, *, gray=False):
    """Place an image at its native aspect ratio; coordinates are figure fractions."""
    height = width * fig.get_figwidth() / fig.get_figheight() * image.shape[0] / image.shape[1]
    ax = fig.add_axes([x, top - height, width, height])
    ax.imshow(image, cmap="gray" if gray else None, vmin=0 if gray else None,
              vmax=1 if gray else None, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#ccd0d3")
        spine.set_linewidth(.45)
    fig.text(x, top + .024, title, ha="left", va="bottom", fontsize=11)
    return ax, height


def note(fig, x, y, text, *, size=10, color=GRAY, ha="left"):
    fig.text(x, y, text, fontsize=size, color=color, ha=ha, va="top")


def save(fig, name):
    for suffix in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{suffix}", dpi=300, bbox_inches="tight",
                    pad_inches=.08, metadata={"Creator": "scripts/image_panels.py"} if suffix == "pdf" else None)
    plt.close(fig)
    print(f"Rendered {name}.png and {name}.pdf")


def features():
    import cv2
    import torch
    import torch.nn.functional as F
    from src.dip.preprocess import preprocess_image
    from src.dip.roi import crop_road
    from src.model import NvidiaSobelCNN

    bgr = cv2.imread(str(SAMPLES / "011290.jpg"))
    if bgr is None:
        raise FileNotFoundError(SAMPLES / "011290.jpg")
    frame = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    roi, boundary = crop_road(frame)
    rgb = cv2.cvtColor(preprocess_image(bgr), cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).unsqueeze(0).float() / 255.0
    model = NvidiaSobelCNN().eval()
    checkpoint = ROOT / "simulator_experiments/nvidia_sobel_recovery/best_model.pth"
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    captured = []
    handle = model.features[0].register_forward_pre_hook(lambda layer, inputs: captured.append(inputs[0].clone()))
    with torch.inference_mode():
        model(x)
        gray = .299 * x[:, 0:1] + .587 * x[:, 1:2] + .114 * x[:, 2:3]
        gradients = F.conv2d(F.pad(gray, (1, 1, 1, 1), mode="replicate"), model.sobel)
        edge = gradients.square().sum(dim=1, keepdim=True).sqrt().clamp(0, 1)
    handle.remove()
    assert tuple(captured[0].shape) == (1, 4, 66, 200)
    assert torch.equal(captured[0][:, :3], x)
    assert torch.equal(captured[0][:, 3:], edge)
    gx, gy = gradients[0].abs().numpy()

    fig = plt.figure(figsize=(9.4, 4.6))
    xs = [.025, .355, .685]
    width = .285
    ax, _ = place_image(fig, frame, xs[0], .90, width, "(a) Camera image")
    ax.axhline(boundary - .5, color="white", linewidth=2.4)
    ax.axhline(boundary - .5, color=OCHRE, linewidth=1.5, dashes=(4, 2))
    place_image(fig, roi, xs[1], .90, width, "(b) Retained road region")
    place_image(fig, rgb, xs[2], .90, width, "(c) Resized RGB")
    note(fig, xs[0], .565, r"$320\times160$; crop at row 40")
    note(fig, xs[1], .565, r"$320\times120$; lower 75%")
    note(fig, xs[2], .565, r"$200\times66$; area interpolation")
    place_image(fig, gx, xs[0], .435, width, r"(d) Horizontal gradient $|G_x|$", gray=True)
    place_image(fig, gy, xs[1], .435, width, r"(e) Vertical gradient $|G_y|$", gray=True)
    place_image(fig, edge[0, 0].numpy(), xs[2], .435, width, r"(f) Sobel magnitude $E$", gray=True)
    note(fig, .50, .175, r"$E=\mathrm{clip}\!\left(\sqrt{G_x^2+G_y^2},\,0,\,1\right)$"
         r"$\qquad X=[R,G,B,E]\in\mathbb{R}^{4\times66\times200}$", size=12, color=INK, ha="center")
    note(fig, .50, .080, "Fixed kernels, replicate padding. All three gradient panels use the same intensity range [0, 1].",
         size=9.5, ha="center")
    save(fig, "features")
    print("Verified Conv1 tensor against the checkpoint: RGB unchanged; Sobel channel exactly equal.")


def recovery():
    import cv2
    from src.dip.preprocess import preprocess_image

    with (SAMPLES / "recording.csv").open(newline="", encoding="utf-8-sig") as file:
        row = next(csv.DictReader(file))
    target = float(row["steering"])

    def processed(camera):
        bgr = cv2.imread(str(SAMPLES / row[camera]))
        if bgr is None:
            raise FileNotFoundError(SAMPLES / row[camera])
        return cv2.cvtColor(preprocess_image(bgr), cv2.COLOR_BGR2RGB)

    fig = plt.figure(figsize=(9.4, 4.0))
    xs = [.025, .355, .685]
    width = .285
    note(fig, .025, .985, "Three-camera training targets", color=INK, size=11)
    for x, camera, offset, letter in zip(xs, ["left", "center", "right"], [.20, 0, -.20], "abc"):
        rgb = processed(camera)
        adjusted = np.clip(target + offset, -1, 1)
        place_image(fig, rgb, x, .835, width, f"({letter}) {camera.capitalize()} camera")
        formula = rf"$y{offset:+.2f}={adjusted:+.2f}$" if offset else rf"$y={target:+.2f}$"
        note(fig, x, .585, formula, color=INK, size=11)
    note(fig, .025, .465, "Recovery augmentation of a center-camera image", color=INK, size=11)
    image = processed("center")
    dx = -14
    h, w = image.shape[:2]
    shifted = cv2.warpAffine(image, np.float32([[1, 0, dx], [0, 1, 0]]), (w, h), borderMode=cv2.BORDER_REPLICATE)
    assert np.array_equal(shifted[:, :w+dx], image[:, -dx:])
    assert np.array_equal(shifted[:, w+dx:], np.repeat(image[:, -1:], -dx, axis=1))
    shifted_target = np.clip(target + .01 * dx, -1, 1)
    flipped = cv2.flip(shifted, 1)
    assert np.array_equal(flipped, shifted[:, ::-1])
    panels = [
        (image, "(d) Original center view", rf"$y={target:+.2f}$"),
        (shifted, "(e) Translate 14 pixels left", rf"$y'=y+0.01\Delta x={shifted_target:+.2f}$"),
        (flipped, "(f) Flip the translated view", rf"$y''=-y'={-shifted_target:+.2f}$"),
    ]
    for x, (pixels, title, formula) in zip(xs, panels):
        place_image(fig, pixels, x, .315, width, title)
        note(fig, x, .065, formula, color=INK, size=11)
    save(fig, "recovery")


def simulator():
    fig = plt.figure(figsize=(9.4, 5.5))
    entries = [
        (.025, .92, "031970.jpg", "(a) Lake Track: approach"),
        (.520, .92, "033850.jpg", "(b) Lake Track: shoreline"),
        (.025, .43, "011290.jpg", "(c) Mountain Track: descent"),
        (.520, .43, "022570.jpg", "(d) Mountain Track: shadow"),
    ]
    for x, top, filename, title in entries:
        place_image(fig, read_image(SAMPLES / filename), x, top, .455, title)
    save(fig, "simulator")


def segmentation():
    fig = plt.figure(figsize=(9.4, 5.6))
    entries = [
        (.025, .92, "road-000430.jpg", "(a) Camera frame 000430"),
        (.520, .92, "road-000780.jpg", "(b) Camera frame 000780"),
        (.025, .43, "overlay-000430.jpg", "(c) Archived road estimate"),
        (.520, .43, "overlay-000780.jpg", "(d) Archived road estimate"),
    ]
    for x, top, filename, title in entries:
        place_image(fig, read_image(SAMPLES / filename), x, top, .455, title)
    save(fig, "segmentation")


def dip_examples():
    fig = plt.figure(figsize=(9.4, 3.9))
    entries = [
        (.025, .91, "preprocessed_sample.jpg", "(a) Crop and resize"),
        (.520, .91, "gamma_sample.jpg", "(b) Gamma correction"),
        (.025, .415, "gaussian_sample.jpg", "(c) Gaussian smoothing"),
        (.520, .415, "unsharp_sample.jpg", "(d) Unsharp masking"),
    ]
    for x, top, filename, title in entries:
        place_image(fig, read_image(ROOT / "outputs" / filename), x, top, .455, title)
    save(fig, "dip_examples")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=["features", "recovery", "simulator", "segmentation", "dip_examples"])
    args = parser.parse_args()
    style()
    for name in args.only or ["features", "recovery", "simulator", "segmentation", "dip_examples"]:
        globals()[name]()


if __name__ == "__main__":
    main()
