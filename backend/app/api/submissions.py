"""
Submissions router — creates and manages verification submissions.

Endpoints:
  POST   /api/submissions               Create a new submission
  POST   /api/submissions/{id}/analyze  Trigger the analysis pipeline
  GET    /api/submissions/{id}          Get submission status
  GET    /api/submissions/{id}/claims   List extracted claims
  GET    /api/submissions/{id}/evidence List all evidence
  GET    /api/submissions/{id}/sources  List all sources
  GET    /api/submissions/{id}/report   Full verification report
  GET    /api/submissions/{id}/timeline Timeline of events
  GET    /api/submissions/{id}/graph    Evidence graph
"""

from __future__ import annotations

import hashlib
import logging
import uuid
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.database import get_db
from app.models.submission import Submission
from app.models.claim import Claim
from app.models.evidence import Evidence
from app.models.source import Source
from app.models.image import Image
from app.models.timeline import Timeline
from app.models.graph_edge import EvidenceGraphEdge
from app.models.verdict import Verdict
from app.schemas.submission import SubmissionCreate, SubmissionResponse
from app.schemas.claim import ClaimResponse
from app.schemas.evidence import EvidenceResponse
from app.schemas.report import (
    FullReportResponse,
    GraphResponse,
    GraphEdgeResponse,
    GraphNodeResponse,
    SourceResponse,
    TimelineEventResponse,
    VerdictResponse,
)
from app.utils.security import validate_image_upload

logger = logging.getLogger(__name__)
settings = get_settings()
router = APIRouter()


# ── Helpers ────────────────────────────────────────────────────────────────────

async def _get_submission_or_404(submission_id: str, db: AsyncSession) -> Submission:
    result = await db.execute(select(Submission).where(Submission.id == submission_id))
    submission = result.scalar_one_or_none()
    if not submission:
        raise HTTPException(status_code=404, detail="Submission not found")
    return submission


# ── Create submission ──────────────────────────────────────────────────────────

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
MAX_VIDEO_BYTES = 100 * 1024 * 1024  # 100 MB


@router.post("", response_model=SubmissionResponse, status_code=status.HTTP_201_CREATED)
async def create_submission(
    text: Optional[str] = Form(None),
    image: Optional[UploadFile] = File(None),
    video: Optional[UploadFile] = File(None),
    db: AsyncSession = Depends(get_db),
) -> Submission:
    """
    Create a new submission. Accepts:
    - text only
    - image or video only
    - image/video + text (multimodal)
    """
    media_file = video or image
    if not text and not media_file:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="At least one of 'text', 'image', or 'video' must be provided.",
        )

    image_path: Optional[str] = None

    if media_file:
        ext = Path(media_file.filename or "").suffix.lower()
        is_vid = bool(video) or ext in VIDEO_EXTENSIONS or (media_file.content_type or "").startswith("video/")
        if is_vid:
            if ext not in VIDEO_EXTENSIONS:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=f"Unsupported video format '{ext}'. Supported: {', '.join(sorted(VIDEO_EXTENSIONS))}",
                )
            video_bytes = await media_file.read()
            if len(video_bytes) > MAX_VIDEO_BYTES:
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail="Video exceeds maximum size of 100 MB.",
                )
            safe_name = f"{uuid.uuid4()}{ext}"
            dest = settings.upload_path / safe_name
            dest.write_bytes(video_bytes)
            image_path = str(dest)
            logger.info("Video saved to %s", dest)
        else:
            # Security: validate MIME type and file size before reading
            image_bytes = await validate_image_upload(media_file, settings)
            safe_name = f"{uuid.uuid4()}{ext or '.jpg'}"
            dest = settings.upload_path / safe_name
            dest.write_bytes(image_bytes)
            image_path = str(dest)
            logger.info("Image saved to %s", dest)

    # Determine input type
    if text and media_file:
        input_type = "multimodal"
    elif media_file:
        input_type = "image"
    else:
        input_type = "text"

    submission = Submission(
        id=str(uuid.uuid4()),
        input_type=input_type,
        raw_text=text.strip() if text else None,
        image_path=image_path,
        status="queued",
    )
    db.add(submission)
    await db.flush()
    logger.info("Created submission %s (%s)", submission.id, input_type)
    return submission


# ── Trigger analysis ───────────────────────────────────────────────────────────

@router.post("/{submission_id}/analyze", response_model=SubmissionResponse)
async def analyze_submission(
    submission_id: str,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
) -> Submission:
    """
    Trigger the full verification pipeline for a submission.
    Processing runs asynchronously; poll GET /{id} for status.
    """
    submission = await _get_submission_or_404(submission_id, db)

    if submission.status not in ("queued", "error"):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Submission is already in status '{submission.status}'.",
        )

    submission.status = "processing"
    await db.commit()

    # Background task: runs after the response is sent, with its own DB session
    async def _run_pipeline_wrapper(sub_id: str) -> None:
        from app.database import AsyncSessionLocal
        from app.services.pipeline import run_pipeline
        async with AsyncSessionLocal() as session:
            await run_pipeline(sub_id, session)

    background_tasks.add_task(_run_pipeline_wrapper, submission_id)
    return submission


# ── Get submission status ──────────────────────────────────────────────────────

@router.get("/{submission_id}", response_model=SubmissionResponse)
async def get_submission(
    submission_id: str,
    db: AsyncSession = Depends(get_db),
) -> Submission:
    return await _get_submission_or_404(submission_id, db)


# ── List claims ────────────────────────────────────────────────────────────────

@router.get("/{submission_id}/claims", response_model=List[ClaimResponse])
async def list_claims(
    submission_id: str,
    db: AsyncSession = Depends(get_db),
) -> List[Claim]:
    await _get_submission_or_404(submission_id, db)
    result = await db.execute(
        select(Claim).where(Claim.submission_id == submission_id).order_by(Claim.created_at)
    )
    return list(result.scalars().all())


# ── List evidence ──────────────────────────────────────────────────────────────

@router.get("/{submission_id}/evidence", response_model=List[EvidenceResponse])
async def list_evidence(
    submission_id: str,
    db: AsyncSession = Depends(get_db),
) -> List[Evidence]:
    await _get_submission_or_404(submission_id, db)
    # Evidence is linked via claims → join
    claims_result = await db.execute(
        select(Claim.id).where(Claim.submission_id == submission_id)
    )
    claim_ids = [r for r in claims_result.scalars().all()]
    if not claim_ids:
        return []
    result = await db.execute(
        select(Evidence).where(Evidence.claim_id.in_(claim_ids))
    )
    return list(result.scalars().all())


# ── List sources ───────────────────────────────────────────────────────────────

@router.get("/{submission_id}/sources", response_model=List[SourceResponse])
async def list_sources(
    submission_id: str,
    db: AsyncSession = Depends(get_db),
) -> List[Source]:
    """Returns deduplicated sources retrieved for this submission."""
    await _get_submission_or_404(submission_id, db)
    
    from app.models.document import Document
    result = await db.execute(
        select(Source).distinct()
        .join(Document, Source.id == Document.source_id)
        .join(Evidence, Document.id == Evidence.document_id)
        .join(Claim, Evidence.claim_id == Claim.id)
        .where(Claim.submission_id == submission_id)
    )
    return list(result.scalars().all())


# ── Full report ────────────────────────────────────────────────────────────────

@router.get("/{submission_id}/report")
async def get_report(
    submission_id: str,
    db: AsyncSession = Depends(get_db),
):
    submission = await _get_submission_or_404(submission_id, db)

    if submission.status != "complete":
        raise HTTPException(
            status_code=status.HTTP_425_TOO_EARLY,
            detail=f"Report not ready. Current status: '{submission.status}'.",
        )

    # Fetch verdict
    verdict_result = await db.execute(
        select(Verdict).where(Verdict.submission_id == submission_id)
    )
    verdict = verdict_result.scalar_one_or_none()

    if verdict and verdict.explanation_json and "full_report" in verdict.explanation_json:
        return verdict.explanation_json["full_report"]
        
    return {"status": "Processing or missing report"}


# ── Timeline ───────────────────────────────────────────────────────────────────

@router.get("/{submission_id}/timeline", response_model=List[TimelineEventResponse])
async def get_timeline(
    submission_id: str,
    db: AsyncSession = Depends(get_db),
) -> List[Timeline]:
    await _get_submission_or_404(submission_id, db)
    result = await db.execute(
        select(Timeline)
        .where(Timeline.submission_id == submission_id)
        .order_by(Timeline.event_date)
    )
    return list(result.scalars().all())


# ── Evidence graph ─────────────────────────────────────────────────────────────

@router.get("/{submission_id}/graph", response_model=GraphResponse)
async def get_graph(
    submission_id: str,
    db: AsyncSession = Depends(get_db),
) -> GraphResponse:
    await _get_submission_or_404(submission_id, db)
    result = await db.execute(
        select(EvidenceGraphEdge).where(EvidenceGraphEdge.submission_id == submission_id)
    )
    edges = list(result.scalars().all())

    # Derive unique node set from edges
    node_set: dict[str, GraphNodeResponse] = {}
    edge_responses: List[GraphEdgeResponse] = []

    for e in edges:
        for ntype, nid in [
            (e.from_node_type, e.from_node_id),
            (e.to_node_type, e.to_node_id),
        ]:
            key = f"{ntype}:{nid}"
            if key not in node_set:
                node_set[key] = GraphNodeResponse(
                    node_type=ntype, node_id=nid, label=f"{ntype}/{nid[:8]}"
                )
        edge_responses.append(
            GraphEdgeResponse(
                from_node_type=e.from_node_type,
                from_node_id=e.from_node_id,
                to_node_type=e.to_node_type,
                to_node_id=e.to_node_id,
                relationship_type=e.relationship_type,
                weight=e.weight,
            )
        )

    return GraphResponse(nodes=list(node_set.values()), edges=edge_responses)
