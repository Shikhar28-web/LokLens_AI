"""Train a detector with grouped splits and equal dataset/class weighting."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import cv2
import joblib
import numpy as np
import torch
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import CLIPModel, CLIPProcessor
from xgboost import XGBClassifier

from authenticity_features import face_forensics_features, multisource_features
from predict_video import AUTHENTICITY_MODEL, CLIP_ID, MODELS_DIR, encode_video_frames, extract_frames_from_video, load_torch_mlp
from train_authenticity import jpeg_view, metrics, save_model


def extract(rows, cache):
    from concurrent.futures import ThreadPoolExecutor
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    encoder = CLIPModel.from_pretrained(CLIP_ID).to(device).eval()
    processor = CLIPProcessor.from_pretrained(CLIP_ID)

    # Fast parallel CPU extraction for clips whose v2 CLIP embeddings are already cached
    cpu_tasks = []
    gpu_rows = []
    for row in rows:
        path = Path(row["path"])
        f_v2 = f"v2/{path.resolve()}/{path.stat().st_size}"
        f_v3 = f"v3/{path.resolve()}/{path.stat().st_size}"
        item_v2 = cache / (hashlib.sha256(f_v2.encode()).hexdigest() + ".npz")
        item = cache / (hashlib.sha256(f_v3.encode()).hexdigest() + ".npz")
        if not item.exists():
            if item_v2.exists():
                cpu_tasks.append((path, item_v2, item))
            else:
                gpu_rows.append((path, item))

    def _process_cpu(t):
        path, item_v2, item = t
        frames = extract_frames_from_video(str(path))
        compressed = jpeg_view(frames)
        with np.load(item_v2) as d2:
            c_vec = np.concatenate((d2["clean"], face_forensics_features(frames))).astype(np.float32)
            a_vec = np.concatenate((d2["altered"], face_forensics_features(compressed))).astype(np.float32)
        np.savez_compressed(item, clean=c_vec, altered=a_vec)

    if cpu_tasks:
        print(f"Extracting face-crop forensics in parallel for {len(cpu_tasks)} cached clips...", flush=True)
        with ThreadPoolExecutor(max_workers=8) as pool:
            for idx, _ in enumerate(pool.map(_process_cpu, cpu_tasks), 1):
                if idx % 250 == 0 or idx == len(cpu_tasks):
                    print(f"  CPU face-forensics: {idx}/{len(cpu_tasks)}", flush=True)

    for idx, (path, item) in enumerate(gpu_rows, 1):
        frames = extract_frames_from_video(str(path))
        compressed = jpeg_view(frames)
        embeddings = encode_video_frames(frames, encoder, processor, device)
        compressed_embeddings = encode_video_frames(compressed, encoder, processor, device)
        np.savez_compressed(item, clean=multisource_features(frames, embeddings),
                            altered=multisource_features(compressed, compressed_embeddings))
        if idx % 50 == 0 or idx == len(gpu_rows):
            print(f"  GPU CLIP+face: {idx}/{len(gpu_rows)}", flush=True)

    clean, altered = [], []
    for row in rows:
        path = Path(row["path"])
        f_v3 = f"v3/{path.resolve()}/{path.stat().st_size}"
        item = cache / (hashlib.sha256(f_v3.encode()).hexdigest() + ".npz")
        with np.load(item) as data:
            clean.append(data["clean"])
            altered.append(data["altered"])
    return np.stack(clean), np.stack(altered)


def evaluate(rows, labels, scores, mask):
    output = {}
    for dataset in sorted({r["dataset"] for r in rows}):
        subset = mask & np.asarray([r["dataset"] == dataset for r in rows])
        if np.unique(labels[subset]).size == 2:
            output[dataset] = metrics(labels[subset], scores[subset])
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines()]
    groups, paths = {}, set()
    content_splits = {}
    for row in rows:
        key = (row["dataset"], row["group"], bool(row.get("evaluation_only")))
        if groups.setdefault(key, row["split"]) != row["split"]:
            raise ValueError(f"Group crosses partitions: {key}")
        if row["path"] in paths:
            raise ValueError("Duplicate file in manifest")
        paths.add(row["path"])
        with Path(row["path"]).open("rb") as content:
            digest = hashlib.file_digest(content, "sha256").hexdigest()
        if content_splits.setdefault(digest, row["split"]) != row["split"]:
            raise ValueError("Identical video content crosses partitions")
        if row.get("evaluation_only") and row["split"] != "external_test":
            raise ValueError("Evaluation-only clip in development partitions")
    cache = args.manifest.parent / "features_v2"
    cache.mkdir(exist_ok=True)
    clean, altered = extract(rows, cache)
    labels = np.asarray([r["label"] for r in rows])
    splits = np.asarray([r["split"] for r in rows])
    train, val, test = (splits == p for p in ("train", "validation", "test"))
    frequency = Counter((r["dataset"], r["label"]) for r in rows if r["split"] == "train")
    weights = np.asarray([1 / frequency[r["dataset"], r["label"]] for r in rows if r["split"] == "train"])
    weights /= weights.mean()
    train_features = np.concatenate((clean[train], altered[train]))
    train_labels = np.tile(labels[train], 2)
    train_weights = np.tile(weights, 2)
    candidates = {
        "linear": make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=1500)),
        "trees": ExtraTreesClassifier(n_estimators=400, min_samples_leaf=4, max_features=0.3, n_jobs=4, random_state=42),
        "boosted": XGBClassifier(n_estimators=350, max_depth=3, learning_rate=0.035,
                                  subsample=0.8, colsample_bytree=0.65, n_jobs=4, random_state=42),
    }
    validation, qualities = {}, {}
    for name, model in candidates.items():
        kwargs = {"logisticregression__sample_weight": train_weights} if name == "linear" else {"sample_weight": train_weights}
        model.fit(train_features, train_labels, **kwargs)
        original = evaluate(rows, labels, model.predict_proba(clean)[:, 1], val)
        compressed = evaluate(rows, labels, model.predict_proba(altered)[:, 1], val)
        validation[name] = {"original": original, "jpeg": compressed}
        accuracies = [result["balanced_accuracy"] for view in validation[name].values() for result in view.values()]
        qualities[name] = (min(accuracies), float(np.mean(accuracies)))
        print(f"{name} validation minimum/mean: {qualities[name]}", flush=True)
    selected = max(qualities, key=qualities.get)
    model = candidates[selected]
    scores = model.predict_proba(clean)[:, 1]
    report = {
        "selected_model": selected, "feature_version": 2, "threshold": 0.5,
        "counts": dict(Counter(splits.tolist())), "validation": validation,
        "test_by_dataset": evaluate(rows, labels, scores, test),
        "test_overall": metrics(labels[test], scores[test]),
        "jpeg_test_by_dataset": evaluate(rows, labels, model.predict_proba(altered)[:, 1], test),
        "split_counts": {d: dict(Counter(r["split"] for r in rows if r["dataset"] == d)) for d in sorted({r["dataset"] for r in rows})},
        "test_clips": [dict(dataset=r["dataset"], path=r["path"], group=r["group"], label=r["label"], ai_score=float(s))
                       for r, s in zip(rows, scores) if r["split"] == "test"],
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "training_by_dataset": evaluate(rows, labels, scores, train),
    }
    if AUTHENTICITY_MODEL.exists():
        previous = joblib.load(AUTHENTICITY_MODEL)
        if previous.get("feature_version", 1) == 1:
            visual_scores = previous["visual_model"].predict_proba(clean[:, -102:])[:, 1]
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            legacy = load_torch_mlp(MODELS_DIR / "ai_video_detector.pt", device)
            scaler = joblib.load(MODELS_DIR / "ai_video_scaler.pkl")
            with torch.inference_mode():
                inputs = torch.as_tensor(scaler.transform(clean[:, :1539]), dtype=torch.float32, device=device)
                legacy_scores = torch.sigmoid(legacy(inputs)).cpu().numpy()
            weight = previous["legacy_weight"]
            previous_scores = (1 - weight) * visual_scores + weight * legacy_scores
            report["previous_model_test_by_dataset"] = evaluate(rows, labels, previous_scores, test)
    external = splits == "external_test"
    if external.any():
        report["evaluation_only_generated"] = {"total": int(external.sum()), "detected": int(np.sum(scores[external] >= 0.5))}
    save_model({"visual_model": model, "feature_version": 3, "legacy_weight": 0.0}, args.output)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key not in ("validation", "test_clips")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
