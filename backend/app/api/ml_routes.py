"""
ML Inference API Endpoints
===========================
Exposes direct inference for each of the 4 independent models:
1. POST /api/v1/ml/verify-claim            -> FEVER claim verification
2. POST /api/v1/ml/classify-news           -> FakeNewsNet news article classifier
3. POST /api/v1/ml/image-text-consistency  -> NewsCLIPpings image-text consistency
4. POST /api/v1/ml/video-verify            -> FakeTT multimodal video classifier
5. POST /api/v1/ml/unified-route           -> Unified Multimodal Router
"""

from typing import List, Optional, Dict, Any
from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from pydantic import BaseModel, Field, HttpUrl

from ml.inference.unified_router import get_router

router = APIRouter()


class ClaimVerificationRequest(BaseModel):
    claim: str = Field(..., description="The factual claim to verify")
    evidence: str = Field(..., description="The evidence passage or sentence to verify against")


class NewsClassificationRequest(BaseModel):
    text: str = Field(..., description="Full text content of the news article")
    title: Optional[str] = Field("", description="Optional article headline")


class ImageSearchEvidence(BaseModel):
    links_direct_search: list[tuple[HttpUrl, HttpUrl]] = Field(
        default_factory=list, max_length=20,
        description="Caption-search results. Each pair contains the image URL and its publisher page URL.",
    )
    links_inv_search: list[tuple[HttpUrl, HttpUrl]] = Field(
        default_factory=list, max_length=20,
        description="Reverse-image-search matches. Each pair contains the image URL and its publisher page URL.",
    )
    entities: list[str] = Field(
        default_factory=list, max_length=50, description="Names or labels independently identified in the image.",
    )


class ImageTextConsistencyRequest(BaseModel):
    caption: str = Field(..., description="News caption or claim text associated with the image")
    image_path: Optional[str] = Field(None, description="Absolute or relative path to the image file")
    evidence: Optional[ImageSearchEvidence] = Field(
        None, description="Supply search evidence to use the evidence-trained model. Requires a readable image_path.",
    )


class UnifiedRouteRequest(BaseModel):
    text: Optional[str] = None
    title: Optional[str] = None
    claims: Optional[List[str]] = None
    evidence_texts: Optional[List[str]] = None
    image_path: Optional[str] = None


@router.post("/verify-claim", summary="FEVER Claim-Evidence Verification")
def verify_claim(req: ClaimVerificationRequest):
    """
    Classify whether retrieved evidence SUPPORTS, REFUTES, or provides NOT ENOUGH INFO for a claim.
    """
    try:
        from ml.inference.fever_inference import predict
        return predict(req.claim, req.evidence)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/classify-news", summary="FakeNewsNet News Article Classifier")
def classify_news(req: NewsClassificationRequest):
    """
    Classify a news article as REAL or FAKE. Uses DistilBERT by default with a TF-IDF and NER fallback.
    """
    try:
        from ml.inference.fakenewsnet_inference import predict
        return predict(req.text, title=req.title or "")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/image-text-consistency", summary="NewsCLIPpings Consistency Detection")
def image_text_consistency(req: ImageTextConsistencyRequest):
    """
    Return MATCHED or MISMATCHED. Include search evidence to score the pair with the evidence-trained model.
    Use the returned model_type to identify the classifier used.
    """
    try:
        from ml.inference.newsclippings_inference import predict
        evidence = req.evidence.model_dump(mode="json") if req.evidence is not None else None
        return predict(image_path=req.image_path, caption=req.caption, evidence=evidence)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/video-verify", summary="Video Authenticity & Consistency Verification")
async def verify_video(
    video: UploadFile = File(...),
    caption: Optional[str] = Form(None),
):
    """
    Verify whether an uploaded video is AI-generated or authentic (v3 multisource model),
    and optionally check video-text consistency against a caption.
    """
    import tempfile
    from pathlib import Path
    from app.services.video_forensics.video_analyzer import VIDEO_EXTENSIONS, analyze_video

    ext = Path(video.filename or "upload.mp4").suffix.lower() or ".mp4"
    if ext not in VIDEO_EXTENSIONS:
        raise HTTPException(status_code=422, detail=f"Unsupported video format '{ext}'.")

    data = await video.read()
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tf:
        tmp_path = Path(tf.name)
    try:
        tmp_path.write_bytes(data)
        return analyze_video(str(tmp_path), caption=caption, run_keyframe_ocr=True)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        tmp_path.unlink(missing_ok=True)


@router.post("/unified-route", summary="Unified Multimodal ML Router")
def unified_route(req: UnifiedRouteRequest):
    """
    Single multimodal entry point: routes text, image, and video to their respective models
    and returns a combined, calibrated evaluation report.
    """
    try:
        unified_router = get_router()
        req_dict = req.model_dump() if hasattr(req, "model_dump") else req.dict()
        return unified_router.route(req_dict)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
