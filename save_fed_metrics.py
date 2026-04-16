"""Run once after FL training to save federated metrics to JSON."""
import torch, json, os
from model import build_model
from preprocessing import load_and_preprocess, split_for_centralized
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

model = build_model()
model.load_state_dict(torch.load('results/federated_model.pt', map_location='cpu'))
model.eval()

X, yq, yi, _, _, _, _ = load_and_preprocess()
_, X_te, _, yq_te, _, yi_te = split_for_centralized(X, yq, yi)

X_te_t = torch.tensor(X_te, dtype=torch.float32)
with torch.no_grad():
    out_q, out_i = model(X_te_t)
    yq_pred = out_q.argmax(dim=1).numpy()
    yi_pred = out_i.argmax(dim=1).numpy()

metrics = {
    "sleep_quality_metrics": {
        "accuracy":  round(accuracy_score(yq_te, yq_pred), 4),
        "precision": round(precision_score(yq_te, yq_pred, average='binary', zero_division=0), 4),
        "recall":    round(recall_score(yq_te, yq_pred, average='binary', zero_division=0), 4),
        "f1":        round(f1_score(yq_te, yq_pred, average='binary', zero_division=0), 4),
    },
    "insomnia_risk_metrics": {
        "accuracy":  round(accuracy_score(yi_te, yi_pred), 4),
        "precision": round(precision_score(yi_te, yi_pred, average='macro', zero_division=0), 4),
        "recall":    round(recall_score(yi_te, yi_pred, average='macro', zero_division=0), 4),
        "f1":        round(f1_score(yi_te, yi_pred, average='macro', zero_division=0), 4),
    },
}

# merge into existing federated_results.json
path = 'results/federated_results.json'
existing = json.load(open(path)) if os.path.exists(path) else {}
existing.update(metrics)
with open(path, 'w') as f:
    json.dump(existing, f, indent=2)

print("Federated metrics saved:")
for k, v in metrics['sleep_quality_metrics'].items():
    print(f"  Sleep Quality  {k}: {v}")
for k, v in metrics['insomnia_risk_metrics'].items():
    print(f"  Insomnia Risk  {k}: {v}")
