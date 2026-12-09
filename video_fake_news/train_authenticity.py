"""Fit the visual authenticity detector on a labeled, group-disjoint video manifest."""

import argparse
import io
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import joblib
import numpy as np
import torch
from PIL import Image
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import CLIPModel, CLIPProcessor
from xgboost import XGBClassifier

from authenticity_features import authenticity_features
from predict_video import (
    CLIP_ID, MODELS_DIR, encode_video_frames, extract_frames_from_video, load_torch_mlp, score_legacy_detector,
)
from prepare_clip_datasets import compute_temporal_feature_vector


def read_manifest(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    groups = {}
    files = set()
    splits = ("train", "validation", "test")
    for row in rows:
        group = (row["source"], row["group"])
        split = row["split"]
        if split not in splits or row["label"] not in (0, 1):
            raise ValueError(f"Invalid split or label: {row['path']}")
        video = (path.parent / row["path"]).resolve()
        if groups.setdefault(group, split) != split or video in files:
            raise ValueError(f"Repeated video or group split across partitions: {row['path']}")
        files.add(video)

    for split in splits:
        if {row["label"] for row in rows if row["split"] == split} != {0, 1}:
            raise ValueError(f"{split} must contain both real and generated footage")
    return rows


def jpeg_view(frames: list[Image.Image]) -> list[Image.Image]:
    result = []
    for frame in frames:
        resized = frame.copy()
        resized.thumbnail((336, 336), Image.Resampling.LANCZOS)
        with io.BytesIO() as buffer:
            resized.save(buffer, format="JPEG", quality=70)
            buffer.seek(0)
            with Image.open(buffer) as compressed:
                result.append(compressed.convert("RGB"))
    return result


def extract_dataset(rows: list[dict], root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cv2.setNumThreads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = CLIPModel.from_pretrained(CLIP_ID).to(device).eval()
    processor = CLIPProcessor.from_pretrained(CLIP_ID)
    legacy = load_torch_mlp(MODELS_DIR / "ai_video_detector.pt", device)
    legacy_scaler = joblib.load(MODELS_DIR / "ai_video_scaler.pkl")
    original, compressed, legacy_scores = [], [], []
    for index, row in enumerate(rows, start=1):
        frames = extract_frames_from_video(str(root / row["path"]))
        embeddings = encode_video_frames(frames, encoder, processor, device)
        original.append(authenticity_features(frames, embeddings))
        altered = jpeg_view(frames)
        compressed.append(authenticity_features(altered, encode_video_frames(altered, encoder, processor, device)))
        temporal = compute_temporal_feature_vector(embeddings)
        legacy_scores.append(score_legacy_detector(temporal, legacy, legacy_scaler, device))
        if index % 25 == 0 or index == len(rows):
            print(f"Extracted {index}/{len(rows)} clips on {device}", flush=True)
    return np.stack(original), np.stack(compressed), np.asarray(legacy_scores)


def metrics(labels: np.ndarray, scores: np.ndarray) -> dict:
    predictions = scores >= 0.5
    return {
        "videos": len(labels),
        "accuracy": float(np.mean(predictions == labels)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "confusion_matrix_real_then_generated": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
    }


def select_legacy_weight(labels: np.ndarray, visual: np.ndarray, legacy: np.ndarray) -> float:
    def validation_quality(weight: float) -> tuple[float, float]:
        result = metrics(labels, (1.0 - weight) * visual + weight * legacy)
        return result["balanced_accuracy"], result["roc_auc"]

    return max((0.5, 0.25, 0.75, 0.0), key=validation_quality)


def model_candidates() -> dict:
    return {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000)),
        "Extra trees": ExtraTreesClassifier(n_estimators=350, min_samples_leaf=4, random_state=42, n_jobs=4),
        "Boosted trees": XGBClassifier(n_estimators=250, max_depth=3, learning_rate=0.045,
                                       subsample=0.8, colsample_bytree=0.75, n_jobs=4, random_state=42),
    }


def fit_candidates(original, compressed, labels, train, validation):
    features = np.concatenate((original[train], compressed[train]))
    targets = np.tile(labels[train], 2)
    candidates = model_candidates()
    validation_results = {}
    for name, model in candidates.items():
        model.fit(features, targets)
        clean = metrics(labels[validation], model.predict_proba(original[validation])[:, 1])
        altered = metrics(labels[validation], model.predict_proba(compressed[validation])[:, 1])
        validation_results[name] = {"original": clean, "jpeg": altered}
    best = max(validation_results, key=lambda name: min(
        view["balanced_accuracy"] for view in validation_results[name].values()))
    return best, candidates[best], validation_results


def fit_and_evaluate(rows, original, compressed, legacy_scores):
    labels = np.asarray([row["label"] for row in rows])
    split = np.asarray([row["split"] for row in rows])
    sources = np.asarray([row["source"] for row in rows])
    train, validation, test = (split == name for name in ("train", "validation", "test"))
    name, model, validation_results = fit_candidates(original, compressed, labels, train, validation)
    test_scores = model.predict_proba(original[test])[:, 1]
    test_jpeg_scores = model.predict_proba(compressed[test])[:, 1]
    report = {
        "selected_model": name,
        "counts": {partition: int(np.sum(split == partition)) for partition in ("train", "validation", "test")},
        "validation": validation_results,
        "test": metrics(labels[test], test_scores),
        "test_jpeg": metrics(labels[test], test_jpeg_scores),
        "legacy_test": metrics(labels[test], legacy_scores[test]),
        "test_correct_by_source": {},
        "held_out_generators": {},
    }
    for source in np.unique(sources[test]):
        group = sources[test] == source
        report["test_correct_by_source"][source] = {
            "total": int(group.sum()), "correct": int(np.sum((test_scores[group] >= 0.5) == labels[test][group])),
        }
    # Refit without each generator and test on that generator plus the same held-out real footage.
    for generator in np.unique(sources[labels == 1]):
        seen = sources != generator
        if not np.any(train & seen & (labels == 1)) or not np.any(validation & seen & (labels == 1)):
            continue
        _, cross_model, _ = fit_candidates(original, compressed, labels, train & seen, validation & seen)
        cross_test = test & ((sources == generator) | (labels == 0))
        if np.unique(labels[cross_test]).size == 2:
            report["held_out_generators"][generator] = metrics(
                labels[cross_test], cross_model.predict_proba(original[cross_test])[:, 1])
    return model, report


def save_model(model, destination: Path) -> None:
    with NamedTemporaryFile(dir=destination.parent, suffix=".pkl", delete=False) as temp:
        temporary = Path(temp.name)
    try:
        joblib.dump(model, temporary, compress=3)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path,
                        help="JSONL with path, numeric label (real=0), source, group and split for each clip")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    rows = read_manifest(args.manifest)
    original, compressed, legacy_scores = extract_dataset(rows, args.manifest.parent)
    model, report = fit_and_evaluate(rows, original, compressed, legacy_scores)
    validation = np.asarray([row["split"] == "validation" for row in rows])
    test = np.asarray([row["split"] == "test" for row in rows])
    labels = np.asarray([row["label"] for row in rows])
    visual_validation = model.predict_proba(original[validation])[:, 1]
    legacy_weight = select_legacy_weight(labels[validation], visual_validation, legacy_scores[validation])
    test_scores = (1.0 - legacy_weight) * model.predict_proba(original[test])[:, 1] + legacy_weight * legacy_scores[test]
    report["legacy_weight"] = legacy_weight
    report["combined_test"] = metrics(labels[test], test_scores)
    save_model({"visual_model": model, "legacy_weight": legacy_weight}, args.output)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
