"""
Runs all 30 samples (10 texts, 10 images, 10 videos) end-to-end through
LokLens AI's real `run_pipeline` and records exact accuracy & per-sample verdicts.
"""

import asyncio
import json
import os
import sys
import uuid
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = BASE_DIR / "backend"
EVAL_DIR = BASE_DIR / "evaluation_30_samples"

sys.path.insert(0, str(BACKEND_DIR))
os.chdir(str(BACKEND_DIR))

from sqlalchemy import select  # noqa: E402
from app.database import AsyncSessionLocal, init_db  # noqa: E402
from app.models.submission import Submission  # noqa: E402
from app.models.verdict import Verdict  # noqa: E402
from app.services.pipeline import run_pipeline  # noqa: E402


def is_claim_correct(expected: str, claim_verdict: str | None) -> bool:
    v = (claim_verdict or "").upper()
    if expected == "REAL":
        return v == "SUPPORTED"
    return v in ("CONTRADICTED", "LIKELY_FALSE", "LIKELY_MISLEADING")


def is_video_correct(expected: str, video_verdict: str | None) -> bool:
    v = (video_verdict or "").upper()
    if expected == "REAL":
        return v == "LIKELY_AUTHENTIC"
    return v in ("LIKELY_AI_GENERATED", "POSSIBLY_AI_GENERATED")


async def evaluate_one(input_type: str, raw_text: str | None, media_path: str | None):
    sub_id = str(uuid.uuid4())
    async with AsyncSessionLocal() as db:
        sub = Submission(
            id=sub_id,
            input_type=input_type,
            raw_text=raw_text,
            image_path=media_path,
            status="queued",
        )
        db.add(sub)
        await db.commit()
        await run_pipeline(sub_id, db)

    async with AsyncSessionLocal() as db:
        sub_res = await db.execute(select(Submission).where(Submission.id == sub_id))
        sub_obj = sub_res.scalar_one()
        v_res = await db.execute(select(Verdict).where(Verdict.submission_id == sub_id))
        verdict = v_res.scalar_one_or_none()

        ocr_text = ""
        if verdict and isinstance(verdict.explanation_json, dict):
            fr = verdict.explanation_json.get("full_report", {})
            ocr_text = (fr.get("ocr") or {}).get("processed_text", "")

        return {
            "submission_id": sub_id,
            "status": sub_obj.status,
            "claim_verdict": verdict.claim_verdict if verdict else None,
            "image_verdict": verdict.image_verdict if verdict else None,
            "overall_status": verdict.overall_status if verdict else None,
            "image_confidence": verdict.image_confidence if verdict else None,
            "ocr_extracted": ocr_text[:120],
            "error": sub_obj.error_message,
        }


async def main():
    await init_db()
    manifest = json.loads((EVAL_DIR / "ground_truth.json").read_text(encoding="utf-8"))

    report = {"texts": [], "images": [], "videos": [], "summary": {}}

    # 1. Texts
    print("=== Evaluating 10 Texts ===", flush=True)
    for item in manifest["texts"]:
        out = await evaluate_one("text", item["claim"], None)
        ok = is_claim_correct(item["expected"], out["claim_verdict"])
        report["texts"].append({**item, **out, "correct": ok})
        print(f"  {item['id']} | Expected: {item['expected']:4s} | Got: {str(out['claim_verdict']):20s} | {'OK' if ok else 'WRONG'}", flush=True)

    # 2. Images
    print("\n=== Evaluating 10 Images ===", flush=True)
    for item in manifest["images"]:
        out = await evaluate_one("image", None, item["path"])
        ok = is_claim_correct(item["expected"], out["claim_verdict"])
        report["images"].append({**item, **out, "correct": ok})
        print(f"  {item['id']} | Expected: {item['expected']:4s} | Got: {str(out['claim_verdict']):20s} | OCR: {out['ocr_extracted'][:45]} | {'OK' if ok else 'WRONG'}", flush=True)

    # 3. Videos
    print("\n=== Evaluating 10 Videos ===", flush=True)
    for item in manifest["videos"]:
        out = await evaluate_one("image", None, item["path"])
        ok = is_video_correct(item["expected"], out["image_verdict"])
        report["videos"].append({**item, **out, "correct": ok})
        print(f"  {item['id']} | Expected: {item['expected']:12s} | Got: {str(out['image_verdict']):21s} (p_ai={out['image_confidence']}) | {'OK' if ok else 'WRONG'}", flush=True)

    # 4. Summary
    t_ok = sum(1 for r in report["texts"] if r["correct"])
    i_ok = sum(1 for r in report["images"] if r["correct"])
    v_ok = sum(1 for r in report["videos"] if r["correct"])
    tot_ok = t_ok + i_ok + v_ok

    report["summary"] = {
        "texts": {"correct": t_ok, "wrong": 10 - t_ok, "total": 10, "accuracy_percent": round(t_ok / 10 * 100, 2)},
        "images": {"correct": i_ok, "wrong": 10 - i_ok, "total": 10, "accuracy_percent": round(i_ok / 10 * 100, 2)},
        "videos": {"correct": v_ok, "wrong": 10 - v_ok, "total": 10, "accuracy_percent": round(v_ok / 10 * 100, 2)},
        "overall": {"correct": tot_ok, "wrong": 30 - tot_ok, "total": 30, "accuracy_percent": round(tot_ok / 30 * 100, 2)},
    }

    (EVAL_DIR / "evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== OVERALL 30-SAMPLE PIPELINE SUMMARY ===", flush=True)
    print(json.dumps(report["summary"], indent=2), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
