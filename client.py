"""
client.py
---------
Flower FL client â€“ loads its own private data partition and trains locally.

Run:
  python client.py --client_id 1
  python client.py --client_id 2
  python client.py --client_id 3

Privacy guarantee: raw data NEVER leaves this process.
Only model weight arrays are sent to the server.
"""

import argparse
import time
import numpy as np
import torch
import torch.optim as optim
import flwr as fl
from flwr.common import (
    NDArrays, Scalar, ndarrays_to_parameters, parameters_to_ndarrays,
)
from typing import Dict, Tuple

from preprocessing import load_client_data
from model import build_model, get_weights, set_weights
from utils import (
    train_one_epoch, evaluate, make_dataloader,
    compute_metrics, add_dp_noise, log,
)

EPOCHS_PER_ROUND = 5
LR = 5e-3
BATCH_SIZE = 16
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# â”€â”€ Differential Privacy config â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Set DP_NOISE_MULTIPLIER > 0 to enable simulated DP noise on weights.
# In production use Opacus (https://opacus.ai/) for proper DP-SGD.
DP_NOISE_MULTIPLIER = 0.005   # small noise â€“ keeps accuracy while adding privacy


class SleepClient(fl.client.NumPyClient):
    """
    Flower NumPyClient for a single federated participant.

    Privacy design
    --------------
    â€¢ Raw CSV data is loaded locally and never serialised or transmitted.
    â€¢ Only model parameter arrays (floats) are sent to the server.
    â€¢ Optional Gaussian noise (DP simulation) is added before transmission
      to mitigate gradient-leakage and model-inversion attacks.

    Attack mitigations implemented
    --------------------------------
    1. Gradient Leakage  â€“ DP noise on weights before upload.
    2. Model Inversion   â€“ weights alone cannot reconstruct training samples
                           when combined with SecAgg (see utils.SECURE_AGG_NOTE).
    """

    def __init__(self, client_id: int):
        self.client_id = client_id
        log(f"Client {client_id} â€“ loading private data partition â€¦")

        X, y_quality, y_insomnia = load_client_data(client_id)
        n = len(X)
        split = int(0.8 * n)
        idx = np.random.permutation(n)

        self.train_loader = make_dataloader(
            X[idx[:split]], y_quality[idx[:split]], y_insomnia[idx[:split]],
            batch_size=BATCH_SIZE, shuffle=True,
        )
        self.test_loader = make_dataloader(
            X[idx[split:]], y_quality[idx[split:]], y_insomnia[idx[split:]],
            batch_size=BATCH_SIZE, shuffle=False,
        )
        self.num_train = split
        self.model = build_model().to(DEVICE)
        log(f"Client {client_id} â€“ {n} samples ({split} train / {n-split} val)")

    # â”€â”€ FL interface â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    def get_parameters(self, config) -> NDArrays:
        return get_weights(self.model)

    def set_parameters(self, parameters: NDArrays):
        set_weights(self.model, parameters)

    def fit(self, parameters: NDArrays, config: Dict[str, Scalar]):
        """Receive global weights â†’ train locally â†’ return updated weights."""
        self.set_parameters(parameters)

        optimizer = optim.Adam(self.model.parameters(), lr=LR, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS_PER_ROUND)
        log(f"Client {self.client_id} â€“ local training for {EPOCHS_PER_ROUND} epoch(s) â€¦")

        total_loss = 0.0
        for epoch in range(1, EPOCHS_PER_ROUND + 1):
            loss = train_one_epoch(self.model, self.train_loader, optimizer, DEVICE)
            scheduler.step()
            total_loss += loss
            log(f"  Client {self.client_id} | epoch {epoch}/{EPOCHS_PER_ROUND} | loss={loss:.4f}")

        avg_loss = total_loss / EPOCHS_PER_ROUND

        # quick train-set accuracy
        yq_true, yq_pred, yi_true, yi_pred = evaluate(self.model, self.train_loader, DEVICE)
        q_acc = float(np.mean(yq_true == yq_pred))
        i_acc = float(np.mean(yi_true == yi_pred))
        log(f"  Client {self.client_id} | quality_acc={q_acc:.4f} | insomnia_acc={i_acc:.4f}")

        # â”€â”€ apply DP noise before sending weights â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        weights = get_weights(self.model)
        if DP_NOISE_MULTIPLIER > 0:
            weights = add_dp_noise(weights, noise_multiplier=DP_NOISE_MULTIPLIER)
            log(f"  Client {self.client_id} | DP noise added (Ïƒ={DP_NOISE_MULTIPLIER})")

        return weights, self.num_train, {
            "loss": avg_loss,
            "quality_acc": q_acc,
            "insomnia_acc": i_acc,
        }

    def evaluate(self, parameters: NDArrays, config: Dict[str, Scalar]):
        """Evaluate global model on local validation split."""
        self.set_parameters(parameters)
        yq_true, yq_pred, yi_true, yi_pred = evaluate(self.model, self.test_loader, DEVICE)

        q_acc = float(np.mean(yq_true == yq_pred))
        i_acc = float(np.mean(yi_true == yi_pred))

        # compute cross-entropy loss
        import torch.nn as nn
        ce = nn.CrossEntropyLoss()
        self.model.eval()
        losses = []
        with torch.no_grad():
            for X_b, yq_b, yi_b in self.test_loader:
                out_q, out_i = self.model(X_b.to(DEVICE))
                l = ce(out_q, yq_b.to(DEVICE)) + ce(out_i, yi_b.to(DEVICE))
                losses.append(l.item())
        avg_loss = float(np.mean(losses)) if losses else 0.0

        log(f"  Client {self.client_id} | eval loss={avg_loss:.4f} | "
            f"quality_acc={q_acc:.4f} | insomnia_acc={i_acc:.4f}")

        return avg_loss, len(yq_true), {
            "quality_acc": q_acc,
            "insomnia_acc": i_acc,
        }


# â”€â”€ entry point â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def main():
    parser = argparse.ArgumentParser(description="FL Client")
    parser.add_argument("--client_id", type=int, required=True, help="Client ID (1-based)")
    parser.add_argument("--server",    type=str, default="127.0.0.1:8080", help="Server address")
    args = parser.parse_args()

    print("=" * 60)
    print(f"  FL Client {args.client_id}  |  server={args.server}")
    print("=" * 60)

    client = SleepClient(client_id=args.client_id)

    fl.client.start_client(
        server_address=args.server,
        client=client.to_client(),
    )


if __name__ == "__main__":
    main()

