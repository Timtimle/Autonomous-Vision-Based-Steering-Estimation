import sys
import torch
import numpy as np

from pathlib import Path

root = Path("/kaggle/working/steering-project")
sys.path.insert(0, str(root))

from src.model import SteeringCNN

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
output = Path("/kaggle/working/steering-dip")
seeds = [42, 123, 2026, 3407]

# Load validation caches
datasets = {
    "control": torch.load(root / "cache/val.pt", mmap=True),
    "roi40": torch.load(root / "cache_roi40/val.pt", mmap=True)
}

angles = datasets["control"]["angles"]

assert len(angles) == 8150
assert torch.equal(angles, datasets["roi40"]["angles"])

a = angles.abs()

groups = {
    "Overall": torch.ones_like(a, dtype=torch.bool),
    "0-2": a < 2,
    "2-10": (a >= 2) & (a < 10),
    "10-30": (a >= 10) & (a < 30),
    ">=30": a >= 30,
    ">=90": a >= 90,
    ">=180": a >= 180,
    ">=270": a >= 270
}

results = {}

# Evaluate saved checkpoints
for mode in ["control", "roi40"]:
    for seed in seeds:
        model = SteeringCNN().to(device)

        model.load_state_dict(torch.load(
            output / f"{mode}_seed{seed}/best_model.pth",
            map_location="cpu"
        ))

        model.eval()
        predictions = []

        with torch.inference_mode():
            for batch in datasets[mode]["images"].split(128):
                batch = batch.to(device).float() / 255.0
                predictions.append(model(batch).cpu())

        pred = torch.cat(predictions)
        error = (pred - angles).abs()

        results[mode, seed] = {
            name: error[mask].mean().item()
            for name, mask in groups.items()
        }

        print(
            f"{mode} | Seed {seed} | "
            f"MAE: {error.mean():.4f} | "
            f"Pred Std: {pred.std():.6f}"
        )

# Compare average group MAE
print("\n=== ROI COMPARISON ===")
print(f"{'Group':<10}{'Count':>8}{'ROI25':>12}"
      f"{'ROI40':>12}{'Improve':>12}")

for name, mask in groups.items():
    c = np.mean([
        results["control", s][name] for s in seeds
    ])

    r = np.mean([
        results["roi40", s][name] for s in seeds
    ])

    improve = (c - r) / c * 100

    print(f"{name:<10}{mask.sum().item():>8}"
          f"{c:>12.4f}{r:>12.4f}{improve:>11.2f}%")
