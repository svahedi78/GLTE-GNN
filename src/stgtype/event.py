"""TRAIN-only quantile interval event-evidence encoder."""
import torch
from torch import nn

class EventEvidenceEncoder(nn.Module):
    def __init__(self, features=81, classes=9, intervals=16, width=128, dropout=.1):
        super().__init__()
        self.register_buffer('knots', torch.zeros(features, intervals+1))
        self.net = nn.Sequential(nn.Linear(features*(intervals+1), width), nn.LayerNorm(width),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(width, width), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(width, classes))

    def basis(self, x):
        lo, hi = self.knots[:, :-1], self.knots[:, 1:]
        width = (hi-lo).clamp_min(1e-4)
        basis = ((x[:, :, None]-lo)/width).clamp(0, 1).flatten(1)
        return torch.cat((x/20, basis), dim=1)

    def forward(self, x):
        return self.net(self.basis(x))
