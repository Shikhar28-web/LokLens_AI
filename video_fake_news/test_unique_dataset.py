"""
Zero-Shot Cross-Dataset Evaluation on a Unique External Dataset:
Google/Jigsaw DeepFakeDetection (`angads24/deepfake-video`)
- Contains 200 Real & 200 Deepfake human speech / podium / interview videos
- 100% unseen in CivicBench, ComGenVid, RealOrFake, MSR-VTT, or GenVideos
"""

import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import joblib
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from transformers import CLIPModel, CLIPProcessor

from authenticity_features import multisource_features
from predict_video import AUTHENTICITY_MODEL, CLIP_ID, encode_video_frames, extract_frames_from_video

BASE_DIR = Path(__file__).resolve().parent
EVAL_DIR = BASE_DIR / "data" / "deepfake_eval"
MODELS_DIR = BASE_DIR / "models"


def download_clip(item: tuple[str, int]) -> dict | None:
    rel_path, label = item
    sub = "real" if label == 0 else "fake"
    dest = EVAL_DIR / sub / Path(rel_path).name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists() or dest.stat().st_size < 1000:
        url = f"https://huggingface.co/datasets/angads24/deepfake-video/resolve/main/{rel_path}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=45) as resp:
                dest.write_bytes(resp.read())
        except Exception:
            return None
    return {"path": str(dest), "filename": dest.name, "label": label}


    def pick_speech_clips(files: list[str], count: int) -> list[str]:
    priority_terms = ("podium_speech", "meeting_serious", "talking_against_wall", "talking_angry", "secret_conversation")
    prioritized = [f for f in files if any(t in f for t in priority_terms)]
    others = [f for f in files if f not in prioritized]
    return (prioritized + others)[:count]


def main():
    print("Fetching file list from angads24/deepfake-video...", flush=True)
    info = json.loads(urllib.request.urlopen("https://huggingface.co/api/datasets/angads24/deepfake-video", timeout=30).read())
    all_files = sorted(s["rfilename"] for s in info.get("siblings", []) if s["rfilename"].endswith(".mp4"))

    real_files = pick_speech_clips([f for f in all_files if "/real/" in f], 15)
    fake_files = pick_speech_clips([f for f in all_files if "/fake/" in f], 15)

    items = [(f, 0) for f in real_files] + [(f, 1) for f in fake_files]
    print(f"Downloading {len(items)} balanced speech/podium clips (15 Real + 15 Deepfake)...", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        clips = [c for c in pool.map(download_clip, items) if c is not None]

    print(f"Downloaded {len(clips)} clips. Running video_authenticity.pkl on GPU...", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cv2.setNumThreads(1)
    encoder = CLIPModel.from_pretrained(CLIP_ID, local_files_only=True).to(device).eval()
    processor = CLIPProcessor.from_pretrained(CLIP_ID, local_files_only=True)
    bundle = joblib.load(AUTHENTICITY_MODEL)
    model = bundle["visual_model"]

    y_true, y_prob, details = [], [], []
    for idx, clip in enumerate(clips, 1):
        frames = extract_frames_from_video(clip["path"], max_frames=16)
        embs = encode_video_frames(frames, encoder, processor, device)
        feats = multisource_features(frames, embs).reshape(1, -1)
        prob = float(model.predict_proba(feats)[0, 1])
        pred = int(prob >= 0.5)
        y_true.append(clip["label"])
        y_prob.append(prob)
        details.append({
            "filename": clip["filename"],
            "true": "FAKE" if clip["label"] == 1 else "REAL",
            "predicted": "FAKE" if pred == 1 else "REAL",
            "score": round(prob, 4),
            "correct": pred == clip["label"],
        })
        if idx % 10 == 0 or idx == len(clips):
            print(f"  Evaluated {idx}/{len(clips)} clips...", flush=True)

    y_true_arr = np.asarray(y_true)
    y_prob_arr = np.asarray(y_prob)
    y_pred_arr = (y_prob_arr >= 0.5).astype(int)

    report = {
        "dataset": "angads24/deepfake-video (Google/Jigsaw DeepFakeDetection)",
        "total_clips": len(clips),
        "accuracy": float(accuracy_score(y_true_arr, y_pred_arr)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true_arr, y_pred_arr)),
        "precision": float(precision_score(y_true_arr, y_pred_arr, zero_division=0)),
        "recall": float(recall_score(y_true_arr, y_pred_arr, zero_division=0)),
        "f1": float(f1_score(y_true_arr, y_pred_arr, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true_arr, y_prob_arr)),
        "confusion_matrix_real_then_fake": confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1]).tolist(),
        "clips": details,
    }

    out_path = MODELS_DIR / "unique_dataset_test.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== Unique Dataset Zero-Shot Evaluation (angads24/deepfake-video) ===")
    print(f"Accuracy:          {report['accuracy']*100:.2f}%")
    print(f"Balanced Accuracy: {report['balanced_accuracy']*100:.2f}%")
    print(f"ROC-AUC:           {report['roc_auc']:.4f}")
    print(f"F1 Score:          {report['f1']:.4f}")
    print(f"Confusion Matrix:  {report['confusion_matrix_real_then_fake']}")


if __name__ == "__main__":
    main()
