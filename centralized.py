"""
centralized.py
--------------
Baseline centralized model â€“ trains on the full dataset and saves metrics
for comparison with the federated approach.
"""

import os
import torch
import torch.optim as optim
import numpy as np

from preprocessing import load_and_preprocess, split_for_centralized
from model import build_model, SleepMLP
from utils import (
    train_one_epoch, evaluate, make_dataloader,
    compute_metrics, get_confusion_matrix, save_results, log
)

EPOCHS = 30
LR = 1e-3
BATCH_SIZE = 32
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = os.path.join("results", "centralized_model.pt")


def run_centralized():
    log("Loading and preprocessing dataset â€¦")
    X, y_quality, y_insomnia, feat_names, scaler, les, df_proc = load_and_preprocess()

    log("Splitting into train / test â€¦")
    X_tr, X_te, yq_tr, yq_te, yi_tr, yi_te = split_for_centralized(X, y_quality, y_insomnia)

    train_loader = make_dataloader(X_tr, yq_tr, yi_tr, batch_size=BATCH_SIZE, shuffle=True)
    test_loader  = make_dataloader(X_te, yq_te, yi_te, batch_size=BATCH_SIZE, shuffle=False)

    model = build_model().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    log(f"Training centralized MLP for {EPOCHS} epochs on {DEVICE} â€¦")
    history = {"loss": [], "quality_acc": [], "insomnia_acc": []}

    for epoch in range(1, EPOCHS + 1):
        loss = train_one_epoch(model, train_loader, optimizer, DEVICE)
        scheduler.step()

        yq_true, yq_pred, yi_true, yi_pred = evaluate(model, train_loader, DEVICE)
        q_acc = float(np.mean(yq_true == yq_pred))
        i_acc = float(np.mean(yi_true == yi_pred))

        history["loss"].append(round(loss, 4))
        history["quality_acc"].append(round(q_acc, 4))
        history["insomnia_acc"].append(round(i_acc, 4))

        if epoch % 5 == 0 or epoch == 1:
            log(f"Epoch {epoch:3d}/{EPOCHS} | loss={loss:.4f} | "
                f"quality_acc={q_acc:.4f} | insomnia_acc={i_acc:.4f}")

    # â”€â”€ final evaluation on test set â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    log("\nEvaluating on test set â€¦")
    yq_true, yq_pred, yi_true, yi_pred = evaluate(model, test_loader, DEVICE)

    q_metrics = compute_metrics(yq_true, yq_pred, "Sleep Quality (test)")
    i_metrics = compute_metrics(yi_true, yi_pred, "Insomnia Risk (test)")

    cm_quality  = get_confusion_matrix(yq_true, yq_pred).tolist()
    cm_insomnia = get_confusion_matrix(yi_true, yi_pred).tolist()

    results = {
        "model": "centralized",
        "epochs": EPOCHS,
        "train_samples": len(X_tr),
        "test_samples": len(X_te),
        "sleep_quality_metrics": q_metrics,
        "insomnia_risk_metrics": i_metrics,
        "confusion_matrix_quality": cm_quality,
        "confusion_matrix_insomnia": cm_insomnia,
        "history": history,
    }

    path = save_results(results, "centralized_results.json")
    log(f"Results saved â†’ {path}")

    # save model weights
    os.makedirs("results", exist_ok=True)
    torch.save(model.state_dict(), MODEL_PATH)
    log(f"Model saved â†’ {MODEL_PATH}")

    return results


if __name__ == "__main__":
    print("=" * 60)
    print("  Centralized Baseline â€“ Sleep Health MLP")
    print("=" * 60)
    run_centralized()

