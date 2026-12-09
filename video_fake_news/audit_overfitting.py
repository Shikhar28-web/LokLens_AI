"""
Rigorous Overfitting & Domain-Shortcut Audit on RTX 4060 GPU:
1. Checks Train vs Test accuracy gap + 5-Fold Stratified CV on Full Features (1539-dim).
2. Drops semantic topic `mean_emb` (512-dim) and trains Topic-Blind Temporal-Only
   models (1027-dim: std_emb + delta_mean + cos_sim_stats) to verify real AI artifact learning.
3. Checks 3-dim scalar temporal stability alone.
4. Checks Train vs Test gap on Task 2 (Video-Text Consistency).
"""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

from train_genvideo_msrvtt import ResidualMLP, build_consistency_pairs

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / "data" / "clip_cache"
MODELS_DIR = BASE_DIR / "models"


def eval_pytorch_gpu(X_train, y_train, X_test, y_test, epochs: int = 35, seed: int = 42):
    torch.manual_seed(seed)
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
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    X_val_t = torch.tensor(X_val, dtype=torch.float32, device=device)
    y_val_t = torch.tensor(y_val, dtype=torch.float32, device=device)
    best_loss = float("inf")
    best_state = None

    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vl = float(criterion(model(X_val_t), y_val_t).item())
            if vl < best_loss:
                best_loss = vl
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state:
        model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        tr_prob = torch.sigmoid(model(torch.tensor(X_train, dtype=torch.float32, device=device))).cpu().numpy()
        te_prob = torch.sigmoid(model(torch.tensor(X_test, dtype=torch.float32, device=device))).cpu().numpy()

    return {
        "train_acc": float(accuracy_score(y_train, (tr_prob >= 0.5).astype(int))),
        "test_acc": float(accuracy_score(y_test, (te_prob >= 0.5).astype(int))),
        "test_f1": float(f1_score(y_test, (te_prob >= 0.5).astype(int))),
        "test_roc_auc": float(roc_auc_score(y_test, te_prob)),
    }


def audit_feature_set(name: str, X: np.ndarray, y: np.ndarray) -> dict:
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train)
    X_te_s = scaler.transform(X_test)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    out = {}

    for m_name, clf in {
        "logistic_regression": LogisticRegression(max_iter=1000, C=1.0, random_state=42),
        "xgboost": XGBClassifier(n_estimators=250, max_depth=5, learning_rate=0.05, subsample=0.85, eval_metric="logloss", random_state=42, n_jobs=-1),
    }.items():
        cv_acc = cross_val_score(clf, X_tr_s, y_train, cv=cv, scoring="accuracy")
        clf.fit(X_tr_s, y_train)
        tr_acc = accuracy_score(y_train, clf.predict(X_tr_s))
        te_pred = clf.predict(X_te_s)
        te_prob = clf.predict_proba(X_te_s)[:, 1]
        out[m_name] = {
            "train_acc": float(tr_acc),
            "cv_5fold_acc": float(np.mean(cv_acc)),
            "cv_5fold_std": float(np.std(cv_acc)),
            "test_acc": float(accuracy_score(y_test, te_pred)),
            "test_f1": float(f1_score(y_test, te_pred)),
            "test_roc_auc": float(roc_auc_score(y_test, te_prob)),
        }

    out["pytorch_mlp_gpu"] = eval_pytorch_gpu(X_tr_s, y_train, X_te_s, y_test)
    return out


def main():
    msrvtt = np.load(CACHE_DIR / "msrvtt_clip_features.npz")
    genvid = np.load(CACHE_DIR / "genvideo_clip_features.npz")

    real_X = msrvtt["video_feats"]
    ai_X = genvid["video_feats"]

    rng = np.random.default_rng(42)
    n = min(len(real_X), len(ai_X))
    X_full = np.concatenate([real_X[rng.choice(len(real_X), size=n, replace=False)], ai_X], axis=0)
    y_full = np.concatenate([np.zeros(n, dtype=int), np.ones(n, dtype=int)], axis=0)

    # Feature subsets
    X_temporal_only = X_full[:, 512:]       # 1027-dim: NO topic mean_emb!
    X_motion_scalars = X_full[:, 1536:]     # 3-dim: ONLY consecutive cosine sim [mean, std, min]

    # Task 2 Train vs Test gap
    v_all, t_all = msrvtt["mean_embs"], msrvtt["text_embs"]
    idx = np.arange(len(v_all))
    tr_idx, te_idx = train_test_split(idx, test_size=0.20, random_state=42)
    X_c_tr, y_c_tr = build_consistency_pairs(v_all[tr_idx], t_all[tr_idx], seed=42)
    X_c_te, y_c_te = build_consistency_pairs(v_all[te_idx], t_all[te_idx], seed=99)
    sc_c = StandardScaler()
    X_c_tr_s = sc_c.fit_transform(X_c_tr)
    X_c_te_s = sc_c.transform(X_c_te)
    xgb_c = XGBClassifier(n_estimators=250, max_depth=4, learning_rate=0.05, subsample=0.85, eval_metric="logloss", random_state=42, n_jobs=-1)
    xgb_c.fit(X_c_tr_s, y_c_tr)
    cons_audit = {
        "xgboost": {
            "train_acc": float(accuracy_score(y_c_tr, xgb_c.predict(X_c_tr_s))),
            "test_acc": float(accuracy_score(y_c_te, xgb_c.predict(X_c_te_s))),
        },
        "pytorch_mlp_gpu": eval_pytorch_gpu(X_c_tr_s, y_c_tr, X_c_te_s, y_c_te),
    }

    report = {
        "task1_full_1539d": audit_feature_set("full", X_full, y_full),
        "task1_topic_blind_temporal_1027d": audit_feature_set("temporal_only", X_temporal_only, y_full),
        "task1_scalar_motion_3d": audit_feature_set("motion_scalars", X_motion_scalars, y_full),
        "task2_consistency_train_vs_test": cons_audit,
    }

    (MODELS_DIR / "overfitting_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    for section, models in report.items():
        print(f"\n=== {section} ===")
        for m, vals in models.items():
            print(f"  {m:20s}: {vals}")


if __name__ == "__main__":
    main()
