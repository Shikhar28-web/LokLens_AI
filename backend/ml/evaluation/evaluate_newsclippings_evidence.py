"""Evaluate the saved evidence model on the official NewsCLIPpings test split."""
import json

import joblib
import numpy as np
import torch

from ml.datasets.newsclippings_loader import load_precomputed_embeddings
from ml.evaluation.metrics import compute_classification_metrics, print_metrics
from ml.preprocessing.newsclippings_preprocessor import _get_clip, build_feature_matrix
from ml.training.train_newsclippings import MLPClassifier
from ml.training.train_newsclippings_evidence import DEST, EVIDENCE, build_features


def main():
    images, captions, labels = load_precomputed_embeddings("test")
    matrix, _ = build_feature_matrix(images, captions, fit=False)
    evidence = json.loads((EVIDENCE / "test.json").read_bytes())
    records = [evidence.get(str(i), {}) for i in range(len(labels))]
    if any(r and int(r["label"]) != y for r, y in zip(records, labels)):
        raise ValueError("Evidence and test annotations disagree")

    encoder, _, device = _get_clip()
    if device == "cuda":
        encoder.half()
    features, available = build_features(matrix, records)
    model, weight = joblib.load(DEST / "classifier.joblib")
    baseline = MLPClassifier(matrix.shape[1]).to(device)
    baseline.load_state_dict(torch.load(DEST / "baseline_mlp.pt", map_location=device))
    baseline.eval()
    with torch.inference_mode():
        probs = np.concatenate([
            baseline(torch.from_numpy(batch).to(device)).softmax(1)[:, 1].cpu().numpy()
            for batch in np.array_split(matrix, 100)
        ])
    probs[available] = ((1 - weight) * probs[available]
                        + weight * model.predict_proba(features[available])[:, 1])
    predictions = (probs >= 0.5).astype(int)
    metrics = compute_classification_metrics(labels, predictions, probs, ["MATCHED", "MISMATCHED"])
    print_metrics(metrics, "NewsCLIPpings standalone evidence model")
    print(f"Correct: {(predictions == labels).sum()}/{len(labels)}")
    print(f"With evidence: {available.sum()}/{len(labels)}")
    print("Confusion matrix:", metrics["confusion_matrix"])


if __name__ == "__main__":
    main()
