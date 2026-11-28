"""Train a standalone classifier on NewsCLIPpings public search links and CLIP features.

Run from backend: python -m ml.training.train_newsclippings_evidence
Evidence files: data/datasets/newsclippings/evidence_links/{train,val,test}.json
Source: https://github.com/S-Abdelnabi/OoC-multi-modal-fc/tree/main/evidence_links
"""
import json
import re
import shutil
from collections import Counter
from itertools import combinations
from pathlib import Path
from urllib.parse import unquote, urlsplit

import joblib
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics import accuracy_score

from ml.datasets.newsclippings_loader import iter_disjoint_splits
from ml.evaluation.metrics import compute_classification_metrics
from ml.preprocessing.newsclippings_preprocessor import _get_clip, embed_texts_clip
from ml.training.train_newsclippings import MLPClassifier, OUTPUT_DIR

EVIDENCE = Path("data/datasets/newsclippings/evidence_links")
DEST = OUTPUT_DIR / "evidence"
STOP = ENGLISH_STOP_WORDS | set("jpg jpeg png html htm news article gallery images photos image photo gettyimages uploads sites content stock pictures world media file".split())


def words(text):
    return [w for w in re.findall(r"[^\W\d_]{3,}", text.lower()) if w not in STOP and len(w) < 32]


def search_terms(links):
    docs = []
    for pair in links:
        tokens = []
        for url in reversed(pair):
            if isinstance(url, str):
                tokens.extend(words(unquote(urlsplit(url).path)))
        if tokens:
            docs.append(list(dict.fromkeys(tokens)))
    frequency = Counter(word for doc in docs for word in doc)
    return [word for word, _ in frequency.most_common(36)], [set(doc) for doc in docs]


def summarize(record):
    direct, d_docs = search_terms(record.get("links_direct_search", []))
    inverse, i_docs = search_terms(record.get("links_inv_search", []))
    entities = list(dict.fromkeys(words(" ".join(record.get("entities", [])))))
    groups = [set(direct), set(inverse), set(entities)]
    lexical = []
    for g, h in combinations(groups, 2):
        lexical.extend([len(g & h), len(g & h) / max(1, len(g | h))])
    lexical.append(max((len(d & i) / max(1, len(d | i)) for d in d_docs for i in i_docs), default=0))
    return [" ".join(group) for group in (direct, inverse, entities)], lexical


def build_features(matrix, records):
    descriptions, lexical = zip(*(summarize(record) for record in records))
    texts = list(dict.fromkeys(t for row in descriptions for t in row if t))
    vectors = embed_texts_clip(texts, batch_size=192).astype(np.float32) if texts else []
    index = dict(zip(texts, vectors))
    index[""] = np.zeros(512, dtype=np.float32)
    features = [np.array(lexical, dtype=np.float32)]
    image, caption = matrix[:, :512], matrix[:, 512:1024]
    groups = [image, caption]
    for col in zip(*descriptions):
        groups.append(np.stack([index[t] for t in col]))
    for g, h in combinations(groups, 2):
        features.append(np.einsum("ij,ij->i", g, h)[:, None])
    return np.column_stack(features), np.array([any(row) for row in descriptions])


def main():
    DEST.mkdir(exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder, _, _ = _get_clip()
    if device == "cuda":
        encoder.half()
    baseline = MLPClassifier(1537).to(device)
    baseline.load_state_dict(torch.load(OUTPUT_DIR / "mlp_best.pt", map_location=device))
    baseline.eval()
    splits = {}
    for name, indices, matrix, labels in iter_disjoint_splits():
        with (EVIDENCE / f"{name}.json").open(encoding="utf8") as file:
            evidence = json.load(file)
        records = [evidence.get(str(i), {}) for i in indices]
        for record, label in zip(records, labels):
            if record and int(record["label"]) != label:
                raise ValueError(f"Misaligned evidence in {name}")
        print(f"Encoding {name}: {len(records)} pairs", flush=True)
        features, available = build_features(matrix, records)
        with torch.inference_mode():
            baseline_prob = np.concatenate([
                baseline(torch.from_numpy(chunk).to(device)).softmax(1)[:, 1].cpu().numpy()
                for chunk in np.array_split(matrix, 100)
            ])
        splits[name] = features, labels, available, baseline_prob
        print(f"{name}: evidence available {available.sum()}/{len(labels)}", flush=True)

    x, y, available, _ = splits["train"]
    vx, vy, va, vp = splits["val"]
    best = -1
    for leaves in [7, 15, 31]:
        candidate = HistGradientBoostingClassifier(max_leaf_nodes=leaves, max_iter=250,
                      learning_rate=0.06, l2_regularization=2, early_stopping=False, random_state=42)
        candidate.fit(x[available], y[available])
        ev = candidate.predict_proba(vx)[:, 1]
        for weight in [0.5, 0.7, 0.85, 1.0]:
            preds = np.where(va, weight * ev + (1-weight) * vp, vp)
            acc = accuracy_score(vy, preds >= 0.5)
            if acc > best:
                best, selected = acc, (candidate, weight)
    model, weight = selected
    shutil.copyfile(OUTPUT_DIR / "mlp_best.pt", DEST / "baseline_mlp.pt")
    joblib.dump(selected, DEST / "classifier.joblib")
    model, weight = joblib.load(DEST / "classifier.joblib")
    tx, ty, ta, tp = splits["test"]
    probs = np.where(ta, weight * model.predict_proba(tx)[:, 1] + (1-weight)*tp, tp)
    report = compute_classification_metrics(ty, probs >= 0.5, probs, ["MATCHED", "MISMATCHED"])
    report.update(validation_accuracy=best, baseline_test_accuracy=accuracy_score(ty, tp >= 0.5),
                  evidence_weight=weight, leaf_nodes=model.max_leaf_nodes,
                  test_with_evidence=int(ta.sum()), test_total=len(ty))
    (DEST / "results.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
