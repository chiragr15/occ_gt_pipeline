# Current implementation of a model plugin layer(dummy model for now)
from __future__ import annotations
import torch
import torch.nn as nn

class SimpleOcc3DNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(1, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv3d(8, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv3d(8, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

def make_model(name: str) -> SimpleOcc3DNet:
    name = name.lower()
    if name in ("fbbev", "fbocc", "protoocc"):
        return SimpleOcc3DNet()
    raise ValueError(f"Unknown model name: {name}")