import torch
from model import build_model
from preprocessing import load_and_preprocess, split_for_centralized
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

model = build_model()
model.load_state_dict(torch.load('results/federated_model.pt', map_location='cpu'))
model.eval()

X, yq, yi, _, _, _, _ = load_and_preprocess()
X_tr, X_te, yq_tr, yq_te, yi_tr, yi_te = split_for_centralized(X, yq, yi)

X_te_t = torch.tensor(X_te, dtype=torch.float32)
with torch.no_grad():
    out_q, _ = model(X_te_t)
    yq_pred = out_q.argmax(dim=1).numpy()

print('Accuracy :', round(accuracy_score(yq_te, yq_pred), 4))
print('Precision:', round(precision_score(yq_te, yq_pred, average='binary', zero_division=0), 4))
print('Recall   :', round(recall_score(yq_te, yq_pred, average='binary', zero_division=0), 4))
print('F1       :', round(f1_score(yq_te, yq_pred, average='binary', zero_division=0), 4))
