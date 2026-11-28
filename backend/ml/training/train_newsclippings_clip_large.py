"""Evaluate an image-and-caption-only ViT-L/14 classifier on NewsCLIPpings."""

import argparse
import io
import json
import tarfile
from pathlib import Path

import joblib
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
from torch.nn.functional import normalize
from transformers import CLIPModel, CLIPProcessor

from ml.datasets.newsclippings_loader import iter_disjoint_splits, load_annotations


ENCODER = "openai/clip-vit-large-patch14"
OUTPUT = Path("models/newsclippings_image_text/clip_large")


def load_splits():
    splits = {}
    for name, retained, matrix, labels in iter_disjoint_splits():
        annotations = load_annotations(name)
        splits[name] = (
            [annotations[i]["image_id"] for i in retained],
            [annotations[i]["id"] for i in retained],
            labels,
            matrix[:, -1].copy(),
        )
    return splits


def read_metadata(archive, ids):
    for member in archive:
        if member.isfile() and member.name.rstrip("/") in ("origin/data.json", "./origin/data.json", "data.json"):
            with archive.extractfile(member) as file:
                records = json.load(file)
            metadata = {int(row["id"]): row for row in records if int(row["id"]) in ids}
            missing = ids - metadata.keys()
            if missing:
                raise ValueError(f"VisualNews metadata is missing {len(missing)} required IDs.")
            return metadata
    raise ValueError("VisualNews data.json is missing. Supply the complete official origin.tar archive.")


def encode_captions(metadata, ids, model, processor, batch_size):
    vectors = {}
    ordered = sorted(ids)
    for start in range(0, len(ordered), batch_size):
        batch_ids = ordered[start:start + batch_size]
        captions = [metadata[i]["caption"] for i in batch_ids]
        encoded = processor.tokenizer(
            captions, padding=True, truncation=True, max_length=77, return_tensors="pt"
        ).to(model.device)
        pooled = model.text_model(**encoded).pooler_output
        features = normalize(model.text_projection(pooled).float(), dim=1).cpu().numpy()
        vectors.update(zip(batch_ids, features))
    return vectors


def encode_images(archive, metadata, ids, model, processor, batch_size):
    paths = {}
    for i in ids:
        path = metadata[i]["image_path"].removeprefix("./").removeprefix("origin/")
        paths.setdefault(path, []).append(i)

    vectors = {}
    images, batch_keys = [], []
    batches = 0

    def encode_batch():
        pixels = processor.image_processor(images, return_tensors="pt")["pixel_values"]
        pooled = model.vision_model(pixel_values=pixels.to(model.device, model.dtype)).pooler_output
        features = normalize(model.visual_projection(pooled).float(), dim=1).cpu().numpy()
        for keys, vector in zip(batch_keys, features):
            vectors.update((key, vector) for key in keys)
        images.clear()
        batch_keys.clear()

    for member in archive:
        key = member.name.removeprefix("./").removeprefix("origin/")
        if not member.isfile() or key not in paths:
            continue
        with archive.extractfile(member) as file, Image.open(io.BytesIO(file.read())) as raw:
            images.append(raw.convert("RGB"))
        batch_keys.append(paths.pop(key))
        if len(images) == batch_size:
            encode_batch()
            batches += 1
            if batches % 100 == 0:
                print(f"Encoded {len(vectors):,}/{len(ids):,} images", flush=True)
        if not paths:
            break
    if paths:
        raise ValueError(f"Archive is missing {len(paths)} required image paths.")
    if images:
        encode_batch()
    return vectors


def compute_similarities(args, splits):
    image_ids = {i for images, _, _, _ in splits.values() for i in images}
    caption_ids = {i for _, captions, _, _ in splits.values() for i in captions}
    with tarfile.open(args.archive, "r:") as archive:
        metadata = read_metadata(archive, image_ids | caption_ids)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = CLIPProcessor.from_pretrained(args.encoder, local_files_only=True)
    model = CLIPModel.from_pretrained(args.encoder, local_files_only=True).eval().to(
        device=device, dtype=torch.float16 if device.type == "cuda" else torch.float32
    )
    with torch.inference_mode():
        captions = encode_captions(metadata, caption_ids, model, processor, args.batch_size)
        with tarfile.open(args.archive, "r:") as archive:
            images = encode_images(archive, metadata, image_ids, model, processor, args.batch_size)
    return {
        split: np.einsum("ij,ij->i", np.stack([images[i] for i in image]), np.stack([captions[i] for i in caption]))
        for split, (image, caption, _, _) in splits.items()
    }


def fit_and_test(splits, similarities, output, encoder):
    # Compare the published one-cosine approach with a two-encoder variant.
    candidates = {}
    for feature_set in ("clip_large", "both_encoders"):
        features = {
            split: np.column_stack([similarities[split], small]) if feature_set == "both_encoders"
            else similarities[split][:, None]
            for split, (_, _, _, small) in splits.items()
        }
        estimators = {
            "logistic": LogisticRegression(),
            "mlp": MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=200, random_state=42),
        }
        for kind, estimator in estimators.items():
            model = make_pipeline(StandardScaler(), estimator)
            model.fit(features["train"], splits["train"][2])
            validation_accuracy = accuracy_score(splits["val"][2], model.predict(features["val"]))
            candidates[feature_set, kind] = validation_accuracy, model, features["test"]
    name = max(candidates, key=lambda key: candidates[key][0])
    accuracy, model, test = candidates[name]
    labels = splits["test"][2]
    predictions = model.predict(test)
    report = {
        "encoder": encoder,
        "selected_features": name[0],
        "selected_classifier": name[1],
        "validation_accuracy": accuracy,
        "validation_candidates": {f"{features}/{kind}": value[0] for (features, kind), value in candidates.items()},
        "test_accuracy": accuracy_score(labels, predictions),
        "balanced_accuracy": balanced_accuracy_score(labels, predictions),
        "roc_auc": roc_auc_score(labels, model.predict_proba(test)[:, 1]),
        "correct": int((predictions == labels).sum()),
        "test_size": len(labels),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
    }
    joblib.dump(model, output / "classifier.joblib")
    (output / "results.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(report, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="Complete VisualNews origin.tar file")
    parser.add_argument("--encoder", default=ENCODER, help="Cached CLIP checkpoint or local directory")
    parser.add_argument("--batch-size", type=int, default=24)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    splits = load_splits()
    similarities = compute_similarities(args, splits)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fit_and_test(splits, similarities, OUTPUT, args.encoder)


if __name__ == "__main__":
    main()
