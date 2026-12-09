"""
Train & evaluate baseline multimodal models on Fake Video Corpus (FVC)
inside the standalone `video_fake_news/` directory.

Models compared:
1. Logistic Regression (TF-IDF + Cascade + Visual Frame Features)
2. Random Forest
3. XGBoost
4. PyTorch MLP (GPU-accelerated if CUDA is available)
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "fvc_processed.csv"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

NUMERIC_FEATURES = [
    "total_reposts",
    "youtube_reposts",
    "facebook_reposts",
    "twitter_reposts",
    "other_reposts",
    "platform_diversity",
    "has_frame",
    "blur_laplacian",
    "edge_density",
    "brightness_mean",
    "brightness_std",
    "saturation_mean",
    "saturation_std",
]


class VideoMLP(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.35),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "text",
                TfidfVectorizer(max_features=1000, ngram_range=(1, 2), stop_words="english"),
                "event_title",
            ),
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                NUMERIC_FEATURES,
            ),
        ]
    )


def evaluate_predictions(y_true, y_pred, y_prob) -> dict:
    return {
        "test_accuracy": float(accuracy_score(y_true, y_pred)),
        "test_precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "test_recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "test_f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "test_roc_auc": float(roc_auc_score(y_true, y_prob)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def train_pytorch_mlp(X_train_dense, y_train, X_test_dense, y_test, seed: int = 42) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_tr_sub, X_val, y_tr_sub, y_val = train_test_split(
        X_train_dense, y_train, test_size=0.15, random_state=seed, stratify=y_train
    )

    train_ds = TensorDataset(
        torch.tensor(X_tr_sub, dtype=torch.float32),
        torch.tensor(y_tr_sub.values, dtype=torch.float32),
    )
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)

    model = VideoMLP(X_train_dense.shape[1]).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)

    best_val_loss = float("inf")
    best_state = None

    X_val_t = torch.tensor(X_val, dtype=torch.float32, device=device)
    y_val_t = torch.tensor(y_val.values, dtype=torch.float32, device=device)

    for _epoch in range(30):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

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
        X_test_t = torch.tensor(X_test_dense, dtype=torch.float32, device=device)
        y_prob = torch.sigmoid(model(X_test_t)).cpu().numpy()
        y_pred = (y_prob >= 0.5).astype(int)

    torch.save(model.state_dict(), MODELS_DIR / "video_mlp.pt")
    metrics = evaluate_predictions(y_test, y_pred, y_prob)
    metrics["device"] = str(device)
    return metrics


def main():
    df = pd.read_csv(DATA_PATH)
    df["event_title"] = df["event_title"].fillna("")

    X = df[["event_title"] + NUMERIC_FEATURES]
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    classifiers = {
        "logistic_regression": LogisticRegression(max_iter=1000, C=1.0, random_state=42),
        "random_forest": RandomForestClassifier(n_estimators=300, max_depth=12, random_state=42),
        "xgboost": XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="logloss",
            random_state=42,
        ),
    }

    results = {
        "dataset": "Fake Video Corpus (FVC - YouTube/Facebook/Twitter News Videos)",
        "total_samples": int(len(df)),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "live_frames_available": int(df["has_frame"].sum()),
        "models": {},
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    best_name = None
    best_acc = -1.0
    best_pipeline = None

    for name, clf in classifiers.items():
        pipe = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("classifier", clf),
        ])
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy")
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        metrics = evaluate_predictions(y_test, y_pred, y_prob)
        metrics["cv_5fold_accuracy_mean"] = float(np.mean(cv_scores))
        metrics["cv_5fold_accuracy_std"] = float(np.std(cv_scores))
        results["models"][name] = metrics

        if metrics["test_accuracy"] > best_acc:
            best_acc = metrics["test_accuracy"]
            best_name = name
            best_pipeline = pipe

    # Train PyTorch MLP on preprocessed dense features
    prep = build_preprocessor()
    X_train_dense = prep.fit_transform(X_train).toarray()
    X_test_dense = prep.transform(X_test).toarray()
    mlp_metrics = train_pytorch_mlp(X_train_dense, y_train, X_test_dense, y_test)
    results["models"]["pytorch_mlp"] = mlp_metrics

    # Save best classical/tree pipeline + preprocessor
    joblib.dump(best_pipeline, MODELS_DIR / "best_video_model.pkl")
    results["best_sklearn_model"] = best_name

    results_path = MODELS_DIR / "results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n=== Video Fake News Model Results (FVC Dataset) ===")
    for m_name, m_res in results["models"].items():
        cv_str = f" | 5-Fold CV: {m_res['cv_5fold_accuracy_mean']*100:.2f}%" if "cv_5fold_accuracy_mean" in m_res else ""
        print(
            f"{m_name:20s} -> Test Acc: {m_res['test_accuracy']*100:.2f}% | "
            f"F1: {m_res['test_f1']:.4f} | ROC-AUC: {m_res['test_roc_auc']:.4f}{cv_str}"
        )
    print(f"\nSaved best model ({best_name}) to {MODELS_DIR / 'best_video_model.pkl'}")
    print(f"Saved metrics to {results_path}")


if __name__ == "__main__":
    main()
