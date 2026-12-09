"""
Standalone video verification predictor.
Uses the visual authenticity detector and the optional caption matcher to output:
1. video_authenticity_verdict (LIKELY_AI_GENERATED / POSSIBLY_AI_GENERATED / LIKELY_AUTHENTIC)
2. ai_generated_probability
3. video_text_consistency (MATCHED / MISMATCHED) & consistency_score (when caption is provided)
"""

import argparse
import json
from pathlib import Path

import cv2
import joblib
import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from authenticity_features import authenticity_features, multisource_features
from prepare_clip_datasets import compute_temporal_feature_vector
from train_genvideo_msrvtt import ResidualMLP

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
CLIP_ID = "openai/clip-vit-base-patch32"
AUTHENTICITY_MODEL = MODELS_DIR / "video_authenticity.pkl"


def extract_frames_from_video(video_path: str, max_frames: int = 16) -> list[Image.Image]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video file: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    indices = np.linspace(0, max(total_frames - 1, 0), min(max_frames, total_frames), dtype=int)

    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if ok and frame is not None:
            frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    cap.release()

    if len(frames) < 2:
        raise ValueError(f"Video has fewer than 2 readable frames: {video_path}")
    return frames


def load_torch_mlp(ckpt_path: Path, device: torch.device) -> ResidualMLP:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = ResidualMLP(ckpt["input_dim"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


@torch.inference_mode()
def encode_video_frames(
    frames: list[Image.Image], model: CLIPModel, processor: CLIPProcessor, device: torch.device
) -> np.ndarray:
    inputs = processor(images=frames, return_tensors="pt").to(device)
    features = model.get_image_features(**inputs)
    if not isinstance(features, torch.Tensor):
        features = features.pooler_output
    return features.cpu().numpy().astype(np.float32)


@torch.inference_mode()
def score_legacy_detector(temporal_features, model, scaler, device) -> float:
    values = scaler.transform(temporal_features.reshape(1, -1))
    logits = model(torch.as_tensor(values, dtype=torch.float32, device=device))
    return float(torch.sigmoid(logits).item())


def predict_video(video_path: str, caption: str | None = None) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frames = extract_frames_from_video(video_path, max_frames=16)

    clip_model = CLIPModel.from_pretrained(CLIP_ID).to(device).eval()
    clip_proc = CLIPProcessor.from_pretrained(CLIP_ID)
    frame_embs = encode_video_frames(frames, clip_model, clip_proc, device)

    detector = joblib.load(AUTHENTICITY_MODEL)
    feature_extractor = multisource_features if detector.get("feature_version", 1) >= 2 else authenticity_features
    features = feature_extractor(frames, frame_embs)
    visual_score = float(detector["visual_model"].predict_proba(features.reshape(1, -1))[0, 1])
    temporal_vec = compute_temporal_feature_vector(frame_embs)
    legacy_weight = detector["legacy_weight"]
    ai_prob = visual_score
    if legacy_weight:
        legacy_model = load_torch_mlp(MODELS_DIR / "ai_video_detector.pt", device)
        legacy_scaler = joblib.load(MODELS_DIR / "ai_video_scaler.pkl")
        legacy_score = score_legacy_detector(temporal_vec, legacy_model, legacy_scaler, device)
        ai_prob = (1.0 - legacy_weight) * visual_score + legacy_weight * legacy_score

    if ai_prob >= 0.75:
        ai_verdict = "LIKELY_AI_GENERATED"
    elif ai_prob >= 0.45:
        ai_verdict = "POSSIBLY_AI_GENERATED"
    else:
        ai_verdict = "LIKELY_AUTHENTIC"

    output = {
        "video_path": str(video_path),
        "frames_analyzed": len(frames),
        "video_authenticity_verdict": ai_verdict,
        "video_authenticity_prediction": "AI_GENERATED" if ai_prob >= 0.50 else "AUTHENTIC",
        "ai_generated_probability": round(ai_prob, 4),
        "real_video_probability": round(1.0 - ai_prob, 4),
    }

    if caption and caption.strip():
        with torch.no_grad():
            txt_inputs = clip_proc(text=[caption.strip()], return_tensors="pt", padding=True, truncation=True, max_length=77).to(device)
            txt_feats = clip_model.get_text_features(**txt_inputs)
            if not isinstance(txt_feats, torch.Tensor):
                txt_feats = txt_feats.pooler_output
            txt_feats = txt_feats / txt_feats.norm(dim=-1, keepdim=True)
            t_emb = txt_feats.cpu().numpy().astype(np.float32)[0]

        v_emb = temporal_vec[:512]
        cos_sim = np.array([float(np.sum(v_emb * t_emb))], dtype=np.float32)
        pair_vec = np.concatenate([v_emb, t_emb, v_emb * t_emb, np.abs(v_emb - t_emb), cos_sim]).reshape(1, -1)

        cons_scaler = joblib.load(MODELS_DIR / "consistency_scaler.pkl")
        cons_model = load_torch_mlp(MODELS_DIR / "video_text_consistency.pt", device)
        X_cons = cons_scaler.transform(pair_vec)
        with torch.no_grad():
            match_prob = float(torch.sigmoid(cons_model(torch.tensor(X_cons, dtype=torch.float32, device=device))).item())

        output["video_text_consistency"] = "MATCHED" if match_prob >= 0.5 else "MISMATCHED"
        output["consistency_score"] = round(match_prob, 4)
        output["clip_cosine_similarity"] = round(float(cos_sim[0]), 4)

    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Standalone LokLens Video AI & Consistency Predictor")
    parser.add_argument("--video", required=True, help="Path to .mp4 / .avi / .mov video file")
    parser.add_argument("--caption", default=None, help="Optional headline or caption to check video-text consistency")
    args = parser.parse_args()

    result = predict_video(video_path=args.video, caption=args.caption)
    print(json.dumps(result, indent=2))
