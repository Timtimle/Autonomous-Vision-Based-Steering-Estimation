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

import torch.nn.functional as F

class SteeringCNNWithSobel(SteeringCNN):
    def __init__(self):
        super().__init__()

        self.regressor[1] = nn.LeakyReLU(0.01)

        old = self.features[0]

        new = nn.Conv2d(
            4, 16, 5,
            stride=2,
            padding=2
        )

        with torch.no_grad():
            new.weight.zero_()
            new.weight[:, :3].copy_(old.weight)
            new.bias.copy_(old.bias)

        self.features[0] = new

        kernels = torch.tensor([
            [[-1, 0, 1],
             [-2, 0, 2],
             [-1, 0, 1]],

            [[-1, -2, -1],
             [0, 0, 0],
             [1, 2, 1]]
        ], dtype=torch.float32)

        self.register_buffer(
            "sobel",
            kernels.unsqueeze(1) / 4.0,
            persistent=False
        )

    def forward(self, x):
        gray = (
            0.299 * x[:, 0:1] +
            0.587 * x[:, 1:2] +
            0.114 * x[:, 2:3]
        )

        gradient = F.conv2d(
            F.pad(
                gray,
                (1, 1, 1, 1),
                mode="replicate"
            ),
            self.sobel
        )

        edge = gradient.square().sum(
            dim=1,
            keepdim=True
        ).sqrt().clamp(0, 1)

        x = torch.cat([x, edge], dim=1)

        return super().forward(x)

class NvidiaSobelCNN(SteeringCNNWithSobel):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(4, 24, 5, stride=2),
            nn.ELU(),
            nn.Conv2d(24, 36, 5, stride=2),
            nn.ELU(),
            nn.Conv2d(36, 48, 5, stride=2),
            nn.ELU(),
            nn.Conv2d(48, 64, 3),
            nn.ELU(),
            nn.Conv2d(64, 64, 3),
            nn.ELU(),
            nn.Flatten()
        )

        self.regressor = nn.Sequential(
            nn.Linear(1152, 100),
            nn.ELU(),
            nn.Linear(100, 50),
            nn.ELU(),
            nn.Linear(50, 10),
            nn.ELU(),
            nn.Linear(10, 1)
        )

