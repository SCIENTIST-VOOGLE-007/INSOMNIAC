"""
model.py
--------
Shared MLP model architecture used by both centralized and federated clients.
Built with PyTorch so weights can be easily extracted / injected for FL.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import List


INPUT_DIM = 11   # matches len(FEATURE_COLS) in preprocessing.py
HIDDEN_DIMS = [128, 64]
NUM_QUALITY_CLASSES = 2    # poor / good
NUM_INSOMNIA_CLASSES = 3   # Low / Medium / High


class SleepMLP(nn.Module):
    """
    Multi-task MLP:
      - shared encoder
      - head_quality  → binary sleep quality
      - head_insomnia → 3-class insomnia risk
    """

    def __init__(
        self,
        input_dim: int = INPUT_DIM,
        hidden_dims: List[int] = None,
        num_quality_classes: int = NUM_QUALITY_CLASSES,
        num_insomnia_classes: int = NUM_INSOMNIA_CLASSES,
        dropout: float = 0.3,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = HIDDEN_DIMS

        # ── shared encoder ─────────────────────────────────────────────────────
        layers = []
        in_dim = input_dim
        for h in hidden_dims:
            layers += [
                nn.Linear(in_dim, h),
                nn.LayerNorm(h),   # LayerNorm works better than BatchNorm on small client batches
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
            in_dim = h
        self.encoder = nn.Sequential(*layers)

        # ── task heads ─────────────────────────────────────────────────────────
        self.head_quality = nn.Linear(in_dim, num_quality_classes)
        self.head_insomnia = nn.Linear(in_dim, num_insomnia_classes)

    def forward(self, x):
        z = self.encoder(x)
        return self.head_quality(z), self.head_insomnia(z)


# ── weight helpers (used by FL server & clients) ───────────────────────────────

def get_weights(model: SleepMLP) -> List[np.ndarray]:
    """Extract model parameters as a list of numpy arrays."""
    return [p.detach().cpu().numpy() for p in model.parameters()]


def set_weights(model: SleepMLP, weights: List[np.ndarray]) -> None:
    """Inject a list of numpy arrays back into the model parameters."""
    with torch.no_grad():
        for param, w in zip(model.parameters(), weights):
            param.copy_(torch.tensor(w, dtype=param.dtype))


def build_model() -> SleepMLP:
    """Convenience factory – always returns a fresh model with default dims."""
    return SleepMLP()
