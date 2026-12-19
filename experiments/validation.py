"""Shared fixed-split inputs and per-frame validation metrics."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.dataset import SteeringDataset


ROOT = Path(__file__).resolve().parents[1]
SPLITS = {
    "train": "427f4aee178dbb62d523a4cf4b17fb0c6f9d9a9046ed7dc86cd58dc08e720aa9",
    "val": "19fa82a5bb0b9b8490d608798d87279ddc80292ba0440d2a0d93c6940f878fa1",
}
DEFAULT_SEEDS = (42, 123, 2026)


def dataset(split, images):
    csv_path = ROOT / "outputs" / "split" / (split + ".csv")
    expected = SPLITS[split]
    content = csv_path.read_text(encoding="utf-8-sig")
    if hashlib.sha256(content.encode()).hexdigest() != expected:
        raise ValueError(f"Unexpected fixed split or row order: {csv_path}")
    ds = SteeringDataset(split)
    # The current dataset defaults to segmented splits. Use the verified historical rows.
    ds.rows = list(csv.DictReader(content.splitlines()))
    if images is not None:
        ds.images = images
    return ds


def labels(ds):
    return np.array([float(row["angle"]) for row in ds.rows], dtype=np.float32)


def preload(ds, workers):
    """Keep normalized RGB losslessly in RAM at one byte per channel."""
    pixels = torch.empty((len(ds), 3, 66, 200), dtype=torch.uint8)
    targets = torch.empty(len(ds))
    offset = 0
    for images, angles in DataLoader(ds, batch_size=64, num_workers=workers):
        packed = (images * 255).round().to(torch.uint8)
        if not torch.equal(packed.float() / 255, images):
            raise ValueError("Pixel packing changed the baseline input")
        stop = offset + len(images)
        pixels[offset:stop] = packed
        targets[offset:stop] = angles
        offset = stop
    if not np.array_equal(targets.numpy(), labels(ds)):
        raise ValueError("Preload changed the fixed row order")
    return TensorDataset(pixels, targets)


def inputs(batch, device):
    if batch.dtype == torch.uint8:
        batch = batch.float() / 255
    return batch.to(device)


@torch.inference_mode()
def predict(models, loader, device):
    """Decode each batch once, even when evaluating many checkpoints."""
    pieces = {key: [] for key in models}
    targets = []
    for model in models.values():
        model.eval()
    for images, angles in loader:
        images = inputs(images, device)
        targets.append(angles.numpy())
        for key, model in models.items():
            pred = model(images).cpu().numpy()
            if pred.shape != angles.shape or not np.isfinite(pred).all():
                raise ValueError(f"Invalid predictions from {key}")
            pieces[key].append(pred)
    return np.concatenate(targets), {key: np.concatenate(parts) for key, parts in pieces.items()}


def scores(target, pred, median):
    y = target.astype(np.float64)
    absolute = np.abs(y)
    masks = {
        "all": np.ones(len(y), dtype=bool),
        "0-2": absolute < 2,
        "2-10": (absolute >= 2) & (absolute < 10),
        "10-30": (absolute >= 10) & (absolute < 30),
        "30+": absolute >= 30,
    }
    result = []
    for group, mask in masks.items():
        mae = float(np.abs(pred[mask] - y[mask]).mean())
        zero = float(absolute[mask].mean())
        constant = float(np.abs(y[mask] - median).mean())
        result.append(dict(group=group, n=int(mask.sum()), mae=mae, zero_mae=zero,
                           train_median_mae=constant, delta_zero=mae-zero,
                           delta_median=mae-constant))
    return result


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2, allow_nan=False)


def fresh_dir(path):
    path.mkdir(parents=True, exist_ok=False)
    return path
