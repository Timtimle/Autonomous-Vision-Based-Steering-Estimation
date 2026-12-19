import sys
import csv
import random
import torch
import numpy as np

from pathlib import Path
from torch import nn
from torch.utils.data import TensorDataset, DataLoader

root = Path("/kaggle/working/steering-project")
sys.path.insert(0, str(root))

from src.model import SteeringCNN
from src.dip.preprocess import gamma_correction, unsharp_masking

mode = sys.argv[1]
seed = int(sys.argv[2])

assert mode in ["control", "gamma", "unsharp"]
assert torch.cuda.is_available()

# Fix random seed
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = torch.device("cuda")

output = Path(f"/kaggle/working/steering-dip/{mode}_seed{seed}")
output.mkdir(parents=True, exist_ok=False)

# Load cached data
from tqdm.auto import tqdm

def load_data(split):
    data = torch.load(
        root / f"cache/{split}.pt",
        map_location="cpu",
        mmap=True
    )

    if mode != "unsharp":
        return data

    images = torch.empty_like(data["images"])

    # Apply original Unsharp Masking once
    for i in tqdm(range(len(images)), desc=f"Unsharp {split}"):
        image = data["images"][i].permute(1, 2, 0).numpy()
        image = np.ascontiguousarray(image)

        filtered = unsharp_masking(image, amount=1.0)

        images[i] = torch.from_numpy(filtered).permute(2, 0, 1)

    return {
        "images": images,
        "angles": data["angles"]
    }

train = load_data("train")
val = load_data("val")

generator = torch.Generator().manual_seed(seed)

train_loader = DataLoader(
    TensorDataset(train["images"], train["angles"]),
    batch_size=32,
    shuffle=True,
    generator=generator
)

val_loader = DataLoader(
    TensorDataset(val["images"], val["angles"]),
    batch_size=32,
    shuffle=False
)

# Build lookup table using original gamma function
lut = torch.from_numpy(
    gamma_correction(np.arange(256, dtype=np.uint8), gamma=0.8)
).to(device)

def prepare(images):
    images = images.to(device)

    if mode == "gamma":
        images = lut[images.long()]

    return images.float() / 255.0

# Original CNN
model = SteeringCNN().to(device)
criterion = nn.HuberLoss(delta=10.0)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

best_mae = float("inf")
bad_epochs = 0

print("Experiment:", mode)
print("GPU:", torch.cuda.get_device_name(0))

with open(output / "history.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["epoch", "train_loss", "train_mae", "val_mae"])

    for epoch in range(1, 21):
        model.train()
        total_loss = 0
        total_error = 0

        for images, angles in train_loader:
            images = prepare(images)
            angles = angles.to(device)

            optimizer.zero_grad()

            predictions = model(images)
            loss = criterion(predictions, angles)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(angles)
            total_error += (predictions.detach() - angles).abs().sum().item()

        train_loss = total_loss / len(train_loader.dataset)
        train_mae = total_error / len(train_loader.dataset)

        # Validation
        model.eval()
        total_error = 0

        with torch.no_grad():
            for images, angles in val_loader:
                images = prepare(images)
                angles = angles.to(device)

                predictions = model(images)
                total_error += (predictions - angles).abs().sum().item()

        val_mae = total_error / len(val_loader.dataset)

        print(
            f"Epoch {epoch:02d} | "
            f"Loss: {train_loss:.4f} | "
            f"Train MAE: {train_mae:.4f} | "
            f"Val MAE: {val_mae:.4f}"
        )

        writer.writerow([epoch, train_loss, train_mae, val_mae])
        f.flush()

        # Save best checkpoint
        if val_mae < best_mae:
            best_mae = val_mae
            bad_epochs = 0

            torch.save(
                model.state_dict(),
                output / "best_model.pth"
            )
            print("Saved best model")
        else:
            bad_epochs += 1

        torch.save({
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "best_mae": best_mae,
            "bad_epochs": bad_epochs,
            "shuffle_rng": generator.get_state()
        }, output / "resume.pt")

        if epoch >= 12 and bad_epochs >= 8:
            print("Early stopping")
            break

print(f"\nBest {mode} MAE: {best_mae:.4f}")
