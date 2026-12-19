import sys
import torch
import numpy as np

from pathlib import Path

root = Path("/kaggle/working/steering-project")
sys.path.insert(0, str(root))

from src.model import SteeringCNN
from src.dip.preprocess import unsharp_masking

device = torch.device("cuda")
output = Path("/kaggle/working/steering-dip")

val = torch.load(
    root / "cache/val.pt",
    map_location="cpu",
    mmap=True
)

images = val["images"]
angles = val["angles"]
absolute = angles.abs()

# Apply original Unsharp Masking
sharpened = torch.empty_like(images)

for i in range(len(images)):
    image = images[i].permute(1, 2, 0).numpy()
    image = np.ascontiguousarray(image)
    result = unsharp_masking(image, amount=1.0)
    sharpened[i] = torch.from_numpy(result).permute(2, 0, 1)

groups = {
    "Overall": torch.ones_like(angles, dtype=torch.bool),
    "0-2": absolute < 2,
    "2-10": (absolute >= 2) & (absolute < 10),
    "10-30": (absolute >= 10) & (absolute < 30),
    ">=30": absolute >= 30,
    ">=90": absolute >= 90,
    ">=180": absolute >= 180,
    ">=270": absolute >= 270
}

scores = {}

# Evaluate saved checkpoints
for seed in [42, 123, 2026, 3407]:
    for mode in ["control", "unsharp"]:
        model = SteeringCNN().to(device)

        model.load_state_dict(torch.load(
            output / f"{mode}_seed{seed}/best_model.pth",
            map_location="cpu"
        ))

        model.eval()
        data = images if mode == "control" else sharpened

        predictions = []

        with torch.inference_mode():
            for batch in data.split(32):
                batch = batch.to(device).float() / 255.0
                predictions.append(model(batch).cpu())

        errors = (torch.cat(predictions) - angles).abs()

        scores[seed, mode] = {
            name: errors[mask].mean().item()
            for name, mask in groups.items()
        }

# Compare mean MAE across seeds
print(f"{'Group':<12}{'Count':>8}{'Control':>12}"
      f"{'Unsharp':>12}{'Improve':>12}")

for name, mask in groups.items():
    c = np.mean([
        scores[s, "control"][name]
        for s in [42, 123, 2026, 3407]
    ])

    u = np.mean([
        scores[s, "unsharp"][name]
        for s in [42, 123, 2026, 3407]
    ])

    improvement = (c - u) / c * 100

    print(f"{name:<12}{mask.sum().item():>8}"
          f"{c:>12.4f}{u:>12.4f}{improvement:>11.2f}%")
