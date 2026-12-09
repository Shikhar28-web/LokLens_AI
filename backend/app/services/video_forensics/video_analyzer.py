"""
Backend Video Forensics & Authenticity Service.
Connects the trained `video_fake_news/` models (v3 multisource authenticity detector
and MSR-VTT video-text consistency model) into the main LokLens AI backend pipeline.
"""

from __future__ import annotations

import logging
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import numpy as np
import torch
from transformers import CLIPModel, CLIPProcessor

logger = logging.getLogger(__name__)

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

# Locate project root & video_fake_news module
_PROJECT_ROOT = Path(__file__).resolve().parents[4]
_VIDEO_PKG_DIR = _PROJECT_ROOT / "video_fake_news"
if str(_VIDEO_PKG_DIR) not in sys.path:
    sys.path.insert(0, str(_VIDEO_PKG_DIR))

from authenticity_features import authenticity_features, multisource_features  # noqa: E402
from predict_video import (  # noqa: E402
    AUTHENTICITY_MODEL,
    CLIP_ID,
    MODELS_DIR,
    encode_video_frames,
    extract_frames_from_video,
    load_torch_mlp,
    score_legacy_detector,
)
from prepare_clip_datasets import compute_temporal_feature_vector  # noqa: E402

_CACHE: Dict[str, Any] = {}


def is_video_file(file_path: Optional[str]) -> bool:
    if not file_path:
        return False
    return Path(file_path).suffix.lower() in VIDEO_EXTENSIONS


def _get_models():
    if "initialized" in _CACHE:
        return _CACHE

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        clip_model = CLIPModel.from_pretrained(CLIP_ID, local_files_only=True).to(device).eval()
        clip_proc = CLIPProcessor.from_pretrained(CLIP_ID, local_files_only=True)
    except Exception:
        clip_model = CLIPModel.from_pretrained(CLIP_ID).to(device).eval()
        clip_proc = CLIPProcessor.from_pretrained(CLIP_ID)

    detector = joblib.load(AUTHENTICITY_MODEL)

    cons_scaler = None
    cons_model = None
    cons_path = MODELS_DIR / "video_text_consistency.pt"
    cons_scaler_path = MODELS_DIR / "consistency_scaler.pkl"
    if cons_path.exists() and cons_scaler_path.exists():
        cons_scaler = joblib.load(cons_scaler_path)
        cons_model = load_torch_mlp(cons_path, device)

    _CACHE.update({
        "initialized": True,
        "device": device,
        "clip_model": clip_model,
        "clip_proc": clip_proc,
        "detector": detector,
        "cons_scaler": cons_scaler,
        "cons_model": cons_model,
    })
    logger.info("Loaded video authenticity & consistency models on %s", device)
    return _CACHE


def analyze_video(
    video_path: str,
    caption: Optional[str] = None,
    run_keyframe_ocr: bool = True,
) -> Dict[str, Any]:
    """
    Analyze a video file for:
    1. AI-generated / manipulated video authenticity (v3 multisource model)
    2. Video-Text consistency (when caption is provided)
    3. Optional keyframe OCR extraction for embedded news headlines/chyrons
    """
    ctx = _get_models()
    device = ctx["device"]
    clip_model = ctx["clip_model"]
    clip_proc = ctx["clip_proc"]
    detector = ctx["detector"]

    frames = extract_frames_from_video(video_path, max_frames=16)
    frame_embs = encode_video_frames(frames, clip_model, clip_proc, device)

    feature_extractor = (
        multisource_features if detector.get("feature_version", 1) >= 2 else authenticity_features
    )
    features = feature_extractor(frames, frame_embs)
    visual_score = float(detector["visual_model"].predict_proba(features.reshape(1, -1))[0, 1])

    temporal_vec = compute_temporal_feature_vector(frame_embs)
    legacy_weight = float(detector.get("legacy_weight", 0.0))
    ai_prob = visual_score
    if legacy_weight > 0.0:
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

    result: Dict[str, Any] = {
        "video_path": str(video_path),
        "frames_analyzed": len(frames),
        "feature_version": int(detector.get("feature_version", 3)),
        "video_authenticity_verdict": ai_verdict,
        "video_authenticity_prediction": "AI_GENERATED" if ai_prob >= 0.50 else "AUTHENTIC",
        "ai_generated_probability": round(ai_prob, 4),
        "real_video_probability": round(1.0 - ai_prob, 4),
    }

    # Optional Video-Text Consistency check
    if caption and caption.strip() and ctx["cons_model"] is not None:
        with torch.no_grad():
            txt_inputs = clip_proc(
                text=[caption.strip()],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=77,
            ).to(device)
            txt_feats = clip_model.get_text_features(**txt_inputs)
            if not isinstance(txt_feats, torch.Tensor):
                txt_feats = txt_feats.pooler_output
            txt_feats = txt_feats / txt_feats.norm(dim=-1, keepdim=True)
            t_emb = txt_feats.cpu().numpy().astype(np.float32)[0]

        v_emb = temporal_vec[:512]
        cos_sim = np.array([float(np.sum(v_emb * t_emb))], dtype=np.float32)
        pair_vec = np.concatenate([v_emb, t_emb, v_emb * t_emb, np.abs(v_emb - t_emb), cos_sim]).reshape(1, -1)
        X_cons = ctx["cons_scaler"].transform(pair_vec)
        with torch.no_grad():
            match_prob = float(
                torch.sigmoid(ctx["cons_model"](torch.tensor(X_cons, dtype=torch.float32, device=device))).item()
            )
        result["video_text_consistency"] = "MATCHED" if match_prob >= 0.5 else "MISMATCHED"
        result["consistency_score"] = round(match_prob, 4)
        result["clip_cosine_similarity"] = round(float(cos_sim[0]), 4)

    # Optional middle-keyframe OCR so news chyrons inside videos can be fact-checked
    ocr_data: Dict[str, Any] = {}
    if run_keyframe_ocr and frames:
        try:
            from app.services.ocr.ocr_engine import extract_text

            mid_frame = frames[len(frames) // 2]
            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tf:
                tmp_img = Path(tf.name)
            try:
                mid_frame.save(tmp_img, format="JPEG", quality=92)
                ocr_data = extract_text(str(tmp_img))
            finally:
                tmp_img.unlink(missing_ok=True)
        except Exception as e:
            logger.debug("Video keyframe OCR skipped: %s", e)

    result["ocr_data"] = ocr_data
    return result
