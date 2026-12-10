
from src.dataset import SteeringDataset

for name in ("train", "val", "test"):
    dataset = SteeringDataset(name)
    angles = [float(row["angle"]) for row in dataset.rows]

    print(f"\n{name}: {len(angles)} images")
    print(f"Min: {min(angles):.4f}")
    print(f"Max: {max(angles):.4f}")
    print(f"Mean absolute angle: {sum(abs(a) for a in angles) / len(angles):.4f}")
    print(f"Zero angles: {sum(a == 0 for a in angles) / len(angles):.2%}")
