"""
Train & evaluate GPU-accelerated models for:
1. AI-Generated vs. Real Video Detection (GenVideos vs. MSR-VTT)
2. Video-Text Out-of-Context Consistency (MSR-VTT Matched vs. Mismatched)

Uses RTX 4060 CUDA GPU for PyTorch Residual MLPs and compares against
Logistic Regression, Random Forest, and XGBoost baselines.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / "data" / "clip_cache"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


class ResidualMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 512):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.35),
        )
        self.block = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.35),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        h = self.in_proj(x)
        h = h + self.block(h)
        return self.head(h).squeeze(-1)


def compute_metrics(y_true, y_pred, y_prob) -> dict:
    return {
        "test_accuracy": float(accuracy_score(y_true, y_pred)),
        "test_precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "test_recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "test_f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "test_roc_auc": float(roc_auc_score(y_true, y_prob)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def train_torch_classifier(X_train, y_train, X_test, y_test, save_path: Path, epochs: int = 35, seed: int = 42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.15, random_state=seed, stratify=y_train
    )

    loader = DataLoader(
        TensorDataset(torch.tensor(X_tr, dtype=torch.float32), torch.tensor(y_tr, dtype=torch.float32)),
        batch_size=64,
        shuffle=True,
    )

    model = ResidualMLP(X_train.shape[1]).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    X_val_t = torch.tensor(X_val, dtype=torch.float32, device=device)
    y_val_t = torch.tensor(y_val, dtype=torch.float32, device=device)

    best_val_loss = float("inf")
    best_state = None

    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_loss = float(criterion(model(X_val_t), y_val_t).item())
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        X_test_t = torch.tensor(X_test, dtype=torch.float32, device=device)
        y_prob = torch.sigmoid(model(X_test_t)).cpu().numpy()
        y_pred = (y_prob >= 0.5).astype(int)

    torch.save({"state_dict": model.state_dict(), "input_dim": X_train.shape[1]}, save_path)
    metrics = compute_metrics(y_test, y_pred, y_prob)
    metrics["device"] = str(device)
    return metrics


def train_ai_video_detector():
    msrvtt = np.load(CACHE_DIR / "msrvtt_clip_features.npz")
    genvid = np.load(CACHE_DIR / "genvideo_clip_features.npz")

    real_X = msrvtt["video_feats"]
    ai_X = genvid["video_feats"]

    rng = np.random.default_rng(42)
    n = min(len(real_X), len(ai_X))
    real_idx = rng.choice(len(real_X), size=n, replace=False)
    ai_idx = rng.choice(len(ai_X), size=n, replace=False)

    X = np.concatenate([real_X[real_idx], ai_X[ai_idx]], axis=0)
    y = np.concatenate([np.zeros(n, dtype=int), np.ones(n, dtype=int)], axis=0)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    joblib.dump(scaler, MODELS_DIR / "ai_video_scaler.pkl")

    results = {"train_samples": int(len(X_train)), "test_samples": int(len(X_test)), "models": {}}

    baselines = {
        "logistic_regression": LogisticRegression(max_iter=1000, C=1.0, random_state=42),
        "random_forest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
        "xgboost": XGBClassifier(n_estimators=250, max_depth=5, learning_rate=0.05, subsample=0.85, eval_metric="logloss", random_state=42, n_jobs=-1),
    }

    for name, clf in baselines.items():
        clf.fit(X_train_s, y_train)
        y_pred = clf.predict(X_test_s)
        y_prob = clf.predict_proba(X_test_s)[:, 1]
        results["models"][name] = compute_metrics(y_test, y_pred, y_prob)
        joblib.dump(clf, MODELS_DIR / f"ai_video_{name}.pkl")

    results["models"]["pytorch_residual_mlp"] = train_torch_classifier(
        X_train_s, y_train, X_test_s, y_test, MODELS_DIR / "ai_video_detector.pt"
    )
    return results


def build_consistency_pairs(v_embs: np.ndarray, t_embs: np.ndarray, seed: int = 42):
    rng = np.random.default_rng(seed)
    n = len(v_embs)
    pos_cos = np.sum(v_embs * t_embs, axis=-1, keepdims=True)
    X_pos = np.concatenate([v_embs, t_embs, v_embs * t_embs, np.abs(v_embs - t_embs), pos_cos], axis=1)

    neg_idx = (np.arange(n) + rng.integers(1, n, size=n)) % n
    t_neg = t_embs[neg_idx]
    neg_cos = np.sum(v_embs * t_neg, axis=-1, keepdims=True)
    X_neg = np.concatenate([v_embs, t_neg, v_embs * t_neg, np.abs(v_embs - t_neg), neg_cos], axis=1)

    X = np.concatenate([X_pos, X_neg], axis=0)
    y = np.concatenate([np.ones(n, dtype=int), np.zeros(n, dtype=int)], axis=0)
    return X, y


def train_video_text_consistency():
    msrvtt = np.load(CACHE_DIR / "msrvtt_clip_features.npz")
    v_all = msrvtt["mean_embs"]
    t_all = msrvtt["text_embs"]

    # Split by video index FIRST to avoid any video leakage across train/test
    idx = np.arange(len(v_all))
    tr_idx, te_idx = train_test_split(idx, test_size=0.20, random_state=42)

    X_train, y_train = build_consistency_pairs(v_all[tr_idx], t_all[tr_idx], seed=42)
    X_test, y_test = build_consistency_pairs(v_all[te_idx], t_all[te_idx], seed=99)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    joblib.dump(scaler, MODELS_DIR / "consistency_scaler.pkl")

    results = {"train_pairs": int(len(X_train)), "test_pairs": int(len(X_test)), "models": {}}

    for name, clf in {
        "logistic_regression": LogisticRegression(max_iter=1000, C=0.5, random_state=42),
        "xgboost": XGBClassifier(n_estimators=250, max_depth=4, learning_rate=0.05, subsample=0.85, eval_metric="logloss", random_state=42, n_jobs=-1),
    }.items():
        clf.fit(X_train_s, y_train)
        y_pred = clf.predict(X_test_s)
        y_prob = clf.predict_proba(X_test_s)[:, 1]
        results["models"][name] = compute_metrics(y_test, y_pred, y_prob)

    results["models"]["pytorch_residual_mlp"] = train_torch_classifier(
        X_train_s, y_train, X_test_s, y_test, MODELS_DIR / "video_text_consistency.pt"
    )
    return results


def main():
    print("Training Task 1: AI-Generated vs Real Video Detector (GenVideos + MSR-VTT)...", flush=True)
    ai_res = train_ai_video_detector()

    print("Training Task 2: Video-Text Consistency Model (MSR-VTT)...", flush=True)
    cons_res = train_video_text_consistency()

    all_res = {
        "task_1_ai_video_detection": ai_res,
        "task_2_video_text_consistency": cons_res,
    }
    out_path = MODELS_DIR / "genvideo_msrvtt_results.json"
    out_path.write_text(json.dumps(all_res, indent=2), encoding="utf-8")

    print("\n=== Task 1: AI-Generated vs Real Video (GenVideos vs MSR-VTT) ===")
    for k, v in ai_res["models"].items():
        print(f"  {k:22s} -> Acc: {v['test_accuracy']*100:.2f}% | F1: {v['test_f1']:.4f} | ROC-AUC: {v['test_roc_auc']:.4f}")

    print("\n=== Task 2: Video-Text Consistency (MSR-VTT) ===")
    for k, v in cons_res["models"].items():
        print(f"  {k:22s} -> Acc: {v['test_accuracy']*100:.2f}% | F1: {v['test_f1']:.4f} | ROC-AUC: {v['test_roc_auc']:.4f}")


if __name__ == "__main__":
    main()
