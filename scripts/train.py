from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.dataset import SteeringDataset
from src.model import SteeringCNN

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_loader = DataLoader(
    SteeringDataset("train"),
    batch_size=32,
    shuffle=True,
    num_workers=0,
)

val_loader = DataLoader(
    SteeringDataset("val"),    
    batch_size=32,
    num_workers=0
)

model = SteeringCNN().to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

best_mae = float("inf")
output = Path("output/best_model.pth")

for epoch in range(1, 2):
    model.train()
    total_loss = 0

    for images, angles in train_loader:
        images = images.to(device)
        angles = angles.to(device)

        optimizer.zero_grad()
        predictions = model(images)
        loss = criterion(predictions, angles)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(images)

    model.eval()
    total_error = 0

    with torch.no_grad():
        for images, angles in val_loader:
            images = images.to(device)
            angles = angles.to(device)

            predictions = model(images)
            total_error += torch.abs(predictions - angles).sum().item()

    mse = total_loss / len(train_loader.dataset)
    mae = total_error / len(val_loader.dataset)

    print(f"Epoch {epoch}: Train MSE={mse:.4f}, Val MAE={mae:.4f}")

    if mae < best_mae:
        best_mae = mae
        output.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), output)

print("Device:", device)
print("Saved:", output)
