"""
utils.py
--------
Shared utilities: metrics, differential-privacy noise, logging helpers,
and result persistence used across all modules.
"""

import json
import os
import time
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
)
from typing import List, Dict, Any

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)


# â”€â”€ metrics â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, label: str = "") -> Dict[str, float]:
    """Return accuracy, precision, recall, F1 (macro) as a dict."""
    avg = "binary" if len(np.unique(y_true)) == 2 else "macro"
    metrics = {
        "accuracy":  round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, average=avg, zero_division=0)), 4),
        "recall":    round(float(recall_score(y_true, y_pred, average=avg, zero_division=0)), 4),
        "f1":        round(float(f1_score(y_true, y_pred, average=avg, zero_division=0)), 4),
    }
    if label:
        print(f"\n[Metrics â€“ {label}]")
        for k, v in metrics.items():
            print(f"  {k:12s}: {v:.4f}")
    return metrics


def get_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    return confusion_matrix(y_true, y_pred)


# â”€â”€ training helpers â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def train_one_epoch(model, loader, optimizer, device):
    """Train for one epoch; returns avg combined loss."""
    model.train()
    ce = torch.nn.CrossEntropyLoss()
    total_loss = 0.0
    for X_batch, yq_batch, yi_batch in loader:
        X_batch = X_batch.to(device)
        yq_batch = yq_batch.to(device)
        yi_batch = yi_batch.to(device)

        optimizer.zero_grad()
        out_q, out_i = model(X_batch)
        loss = ce(out_q, yq_batch) + ce(out_i, yi_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / max(len(loader), 1)


def evaluate(model, loader, device):
    """Evaluate model; returns (y_true_quality, y_pred_quality, y_true_insomnia, y_pred_insomnia)."""
    model.eval()
    yq_true, yq_pred, yi_true, yi_pred = [], [], [], []
    with torch.no_grad():
        for X_batch, yq_batch, yi_batch in loader:
            X_batch = X_batch.to(device)
            out_q, out_i = model(X_batch)
            yq_pred.extend(out_q.argmax(dim=1).cpu().numpy())
            yi_pred.extend(out_i.argmax(dim=1).cpu().numpy())
            yq_true.extend(yq_batch.numpy())
            yi_true.extend(yi_batch.numpy())
    return (
        np.array(yq_true), np.array(yq_pred),
        np.array(yi_true), np.array(yi_pred),
    )


def make_dataloader(X, y_quality, y_insomnia, batch_size=32, shuffle=True):
    """Wrap numpy arrays in a PyTorch DataLoader."""
    from torch.utils.data import TensorDataset, DataLoader
    ds = TensorDataset(
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(y_quality, dtype=torch.long),
        torch.tensor(y_insomnia, dtype=torch.long),
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


# â”€â”€ differential privacy â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def add_dp_noise(weights: List[np.ndarray], noise_multiplier: float = 0.01) -> List[np.ndarray]:
    """
    Simulate Differential Privacy by adding Gaussian noise to model weights.

    In production FL systems (e.g., Google's DP-SGD), noise is added to
    *clipped gradients* before aggregation, not to weights directly.
    This simulation demonstrates the concept:
      - Clip each weight tensor to a max L2 norm (sensitivity)
      - Add calibrated Gaussian noise: Ïƒ = noise_multiplier Ã— sensitivity

    Real-world tools: TensorFlow Privacy, Opacus (PyTorch).
    """
    noisy = []
    sensitivity = 1.0   # L2 clipping bound
    for w in weights:
        # clip
        norm = np.linalg.norm(w)
        if norm > sensitivity:
            w = w * (sensitivity / norm)
        # add noise
        noise = np.random.normal(0, noise_multiplier * sensitivity, w.shape)
        noisy.append(w + noise)
    return noisy


# â”€â”€ secure aggregation note â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
SECURE_AGG_NOTE = """
Secure Aggregation (SecAgg) â€“ Real-World Explanation
=====================================================
In production Federated Learning (e.g., Google's Gboard):

1. Pairwise masking: Each client i generates a random mask r_ij for every
   other client j. Client i sends (weights + r_ij - r_ji) to the server.
   Masks cancel out during summation, so the server only sees the aggregate.

2. Homomorphic Encryption (HE): Clients encrypt weights with a shared public
   key. The server aggregates ciphertexts without decrypting individual updates.

3. Secret Sharing (Shamir): Each client splits its update into n shares and
   distributes them. The server reconstructs the sum only when a threshold
   of shares is available.

This codebase simulates the *averaging* step (FedAvg) without encryption.
To add real SecAgg, integrate the `flwr` SecAgg plugin or use PySyft.
"""


# â”€â”€ result persistence â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def save_results(data: Dict[str, Any], filename: str) -> str:
    path = os.path.join(RESULTS_DIR, filename)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    return path


def load_results(filename: str) -> Dict[str, Any]:
    path = os.path.join(RESULTS_DIR, filename)
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


# â”€â”€ logging â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def log(msg: str, level: str = "INFO"):
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] [{level}] {msg}")

