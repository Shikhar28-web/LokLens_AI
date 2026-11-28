"""Train an image–caption classifier on the four published NewsCLIPpings training sets."""

import argparse
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from torch import nn
from torch.nn.functional import normalize

from ml.datasets.newsclippings_loader import (
    iter_disjoint_splits,
    load_annotations,
    load_precomputed_embeddings,
)
from ml.training.train_newsclippings import MLPClassifier, set_seed


ROOT = Path("data/datasets/newsclippings/news_clippings")
OUTPUT = Path("models/newsclippings_image_text/expanded_training")
TRAIN_SETS = (
    "person_sbert_text_text",
    "scene_resnet_place",
    "semantics_clip_text_image",
    "semantics_clip_text_text",
)


def digest(vector):
    return hashlib.sha256(np.asarray(vector, dtype=np.float32).tobytes()).digest()


def load_training_pairs(train_sets=TRAIN_SETS):
    held_ids, held_images, held_captions = set(), set(), set()
    for split in ("val", "test"):
        for row in load_annotations(split):
            held_ids.update((row["id"], row["image_id"]))
        images, captions, _ = load_precomputed_embeddings(split)
        held_images.update(map(digest, images))
        held_captions.update(map(digest, captions))

    pairs = []
    counts = {}
    for name in (*train_sets, "merged_balanced"):
        annotations = json.loads((ROOT / "data" / name / "train.json").read_bytes())["annotations"]
        records = [(r["image_id"], r["id"], int(r["falsified"])) for r in annotations]
        pairs.extend(records)
        counts[name] = {"published": len(records)}
    paths = {
        key: ROOT / "embeddings" / f"clip_{key}_embeddings" / f"clip_{key}_embeddings_train.pkl"
        for key in ("image", "text")
    }

    def read_vectors(key, ids, held):
        with paths[key].open("rb") as file:
            mapping = pickle.load(file)
        bank = np.empty((len(ids), 512), dtype=np.float32)
        index = {}
        fingerprints = {}
        for item in ids - held_ids:
            if item not in mapping and str(item) not in mapping:
                continue
            vector = np.asarray(mapping[item] if item in mapping else mapping[str(item)], dtype=np.float32)
            fingerprint = digest(vector)
            if fingerprint in held:
                continue
            if fingerprint not in fingerprints:
                next_index = len(fingerprints)
                fingerprints[fingerprint] = next_index
                bank[next_index] = vector
            index[item] = fingerprints[fingerprint]
        return bank[:len(fingerprints)], index

    image_bank, image_index = read_vectors("image", {r[0] for r in pairs}, held_images)
    caption_bank, caption_index = read_vectors("text", {r[1] for r in pairs}, held_captions)
    unique = {}
    offset = 0
    for name, stats in counts.items():
        stop = offset + stats["published"]
        retained = 0
        for image, caption, label in pairs[offset:stop]:
            if image not in image_index or caption not in caption_index:
                continue
            key = (image_index[image], caption_index[caption])
            unique[key] = label if unique.get(key, label) == label else -1
            retained += 1
        stats["aligned_and_disjoint"] = retained
        offset = stop

    index_pairs = np.array([(*key, label) for key, label in unique.items() if label >= 0], dtype=np.int64)
    coverage = {
        "subsets": counts,
        "unique_training_pairs": len(index_pairs),
        "class_counts": np.bincount(index_pairs[:, 2], minlength=2).tolist(),
    }
    print(json.dumps(coverage), flush=True)
    return image_bank, caption_bank, index_pairs, coverage


class PairClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.image_projection = nn.Linear(512, 256)
        self.caption_projection = nn.Linear(512, 256)
        self.head = MLPClassifier(2049 + 256, [512, 256], dropout=0.35)

    def forward(self, image, caption):
        image, caption = normalize(image, dim=1), normalize(caption, dim=1)
        product = image * caption
        projected = normalize(self.image_projection(image), dim=1)
        projected = projected * normalize(self.caption_projection(caption), dim=1)
        features = torch.cat(
            (image, caption, image - caption, product.sum(1, keepdim=True), product * 16, projected * 16),
            dim=1,
        )
        return self.head(features)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subsets", nargs="+", choices=TRAIN_SETS, default=TRAIN_SETS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    set_seed(42)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image, caption, pairs, coverage = load_training_pairs(args.subsets)
    image, caption, pairs = (torch.from_numpy(x).to(device) for x in (image, caption, pairs))
    splits = {
        name: (torch.from_numpy(matrix[:, :1024].copy()).to(device), labels)
        for name, _, matrix, labels in iter_disjoint_splits()
    }
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / "model.pt"
    model = PairClassifier().to(device)
    history = []

    def probabilities(matrix):
        model.eval()
        with torch.inference_mode():
            return torch.cat([
                model(batch[:, :512], batch[:, 512:]).softmax(1)[:, 1] for batch in matrix.split(1024)
            ]).cpu().numpy()

    def train_phase(name, labels, batch_inputs, epochs, learning_rate):
        nonlocal best_score, best_threshold
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
        weights = len(labels) / (2 * torch.bincount(labels).float())
        criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.02)
        val, val_labels = splits["val"]
        for epoch in range(1, epochs + 1):
            model.train()
            losses = []
            for indices in torch.randperm(len(labels), device=device).split(1024):
                if len(indices) < 2:
                    continue
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(*batch_inputs(indices)), labels[indices])
                loss.backward()
                optimizer.step()
                losses.append(loss.detach())
            prob = probabilities(val)
            score, threshold = max(
                (accuracy_score(val_labels, prob >= cut), float(cut))
                for cut in np.linspace(0.35, 0.65, 31)
            )
            row = dict(phase=name, epoch=epoch, loss=float(torch.stack(losses).mean()),
                       validation_accuracy=score, threshold=threshold)
            print(row, flush=True)
            history.append(row)
            if score > best_score:
                best_score, best_threshold = score, threshold
                torch.save(model.state_dict(), checkpoint)

    best_score, best_threshold = 0.0, 0.5
    train_phase("expanded", pairs[:, 2],
                lambda idx: (image[pairs[idx, 0]], caption[pairs[idx, 1]]), 10, 0.001)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    merged, labels = splits["train"]
    train_phase("merged_balanced", torch.from_numpy(labels).to(device),
                lambda idx: (merged[idx, :512], merged[idx, 512:]), 8, 0.0002)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    test, labels = splits["test"]
    prob = probabilities(test)
    pred = prob >= best_threshold
    report = dict(
        coverage=coverage, validation_accuracy=best_score, threshold=best_threshold,
        test_accuracy=accuracy_score(labels, pred), correct=int((labels == pred).sum()), test_size=len(labels),
        macro_f1=f1_score(labels, pred, average="macro"), roc_auc=roc_auc_score(labels, prob),
        confusion_matrix=confusion_matrix(labels, pred, labels=[0, 1]).tolist(), history=history,
    )
    (args.output / "results.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print({key: value for key, value in report.items() if key != "history"}, flush=True)


if __name__ == "__main__":
    main()
