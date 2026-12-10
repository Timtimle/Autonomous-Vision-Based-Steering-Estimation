import torch
from torch import nn

class SteeringCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 5, stride = 2, padding = 2),
            nn.ReLU(),
            nn.Conv2d(16, 32, 5, stride = 2, padding = 2), 
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride = 2, padding = 1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((3, 10)),
            nn.Flatten()
        )

        self.regressor = nn.Sequential(
            nn.Linear(64 * 3 * 10, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.regressor(self.features(x)).squeeze(1)

