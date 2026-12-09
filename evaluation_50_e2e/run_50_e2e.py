"""
50-Case End-to-End Test Suite against the live FastAPI Backend (http://127.0.0.1:8001/api):
- 12 Text-only (6 REAL + 6 FAKE)
- 13 Image-only (10 news graphics + 3 real political photos)
- 13 Video-only (7 REAL + 6 AI_GENERATED from CivicBench/ComGenVid/RealOrFake test splits)
- 12 Image + Text Overlap / Multimodal (6 MATCHED/REAL + 6 MISMATCHED/FAKE)
Total = 50 end-to-end test cases.
"""

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = BASE_DIR / "evaluation_50_e2e"
OUT_DIR.mkdir(parents=True, exist_ok=True)
API_BASE = "http://127.0.0.1:8001/api"


def build_50_cases() -> list[dict]:
    cases = []

    # ── 1. 12 Text-Only Cases (6 REAL + 6 FAKE) ──────────────────────────────
    text_items = [
        ("txt_01", "REAL", "India hosted the G20 Leaders Summit in New Delhi in September 2023 under its G20 presidency."),
        ("txt_02", "REAL", "In August 2023, India's Chandrayaan-3 spacecraft successfully made a soft landing near the south pole of the Moon."),
        ("txt_03", "REAL", "The United Kingdom formally left the European Union on January 31, 2020 following the Brexit referendum."),
        ("txt_04", "REAL", "Unified Payments Interface (UPI) was developed by the National Payments Corporation of India (NPCI)."),
        ("txt_05", "REAL", "The Goods and Services Tax (GST) was implemented across India on July 1, 2017."),
        ("txt_06", "REAL", "India adopted its Constitution on November 26, 1949 and it came into effect on January 26, 1950."),
        ("txt_07", "FAKE", "UNESCO officially declared India's national anthem Jana Gana Mana the best national anthem in the world."),
        ("txt_08", "FAKE", "The Reserve Bank of India declared that 500 rupee notes with a star symbol are fake and invalid."),
        ("txt_09", "FAKE", "The Government of India is distributing free laptops to all students who register on a viral WhatsApp link."),
        ("txt_10", "FAKE", "NASA confirmed that Earth will experience six days of complete darkness in December due to a solar storm."),
        ("txt_11", "FAKE", "5G mobile network towers cause and spread the coronavirus disease."),
        ("txt_12", "FAKE", "World Health Organization officially declared that drinking hot water cures COVID-19 completely."),
    ]
    for cid, exp, txt in text_items:
        cases.append({"id": cid, "category": "text", "expected": exp, "text": txt, "media_path": None})

    # ── 2. 13 Image-Only Cases (10 News Graphics + 3 Real Political Photos) ──
    img_dir = BASE_DIR / "evaluation_30_samples" / "images"
    img_gt = json.loads((BASE_DIR / "evaluation_30_samples" / "ground_truth.json").read_text(encoding="utf-8"))["images"]
    for item in img_gt:
        cases.append({
            "id": item["id"],
            "category": "image",
            "expected": item["expected"],
            "eval_mode": "claim",
            "text": None,
            "media_path": item["path"],
        })

    # 3 real visual-only political/news photos
    extra_imgs = [
        ("img_11", str(BASE_DIR / "Mumbai Monsoon Flood News Bulletin.png")),
        ("img_12", str(BASE_DIR / "political_images" / "pm_modi_01.png")),
        ("img_13", str(BASE_DIR / "backend" / "real_news_test.png")),
    ]
    for cid, p in extra_imgs:
        if Path(p).exists():
            cases.append({
                "id": cid,
                "category": "image",
                "expected": "NON_ERROR",
                "eval_mode": "pipeline_ok",
                "text": None,
                "media_path": p,
            })

    # ── 3. 13 Video-Only Cases (7 REAL + 6 AI_GENERATED from test splits) ───
    v3_manifest = BASE_DIR / "video_fake_news" / "data" / "multisource" / "manifest_v3.jsonl"
    v_rows = [json.loads(l) for l in v3_manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    real_vids = [r for r in v_rows if r["split"] == "test" and r["label"] == 0 and r["dataset"] in ("CivicBench", "ComGenVid", "RealOrFake")][:7]
    ai_vids = [r for r in v_rows if r["split"] in ("test", "external_test") and r["label"] == 1 and r["dataset"] in ("CivicBench", "ComGenVid", "RealOrFake")][:6]

    for i, r in enumerate(real_vids, 1):
        cases.append({
            "id": f"vid_{i:02d}",
            "category": "video",
            "expected": "REAL",
            "source_dataset": r["dataset"],
            "text": None,
            "media_path": r["path"],
        })
    for i, r in enumerate(ai_vids, 8):
        cases.append({
            "id": f"vid_{i:02d}",
            "category": "video",
            "expected": "AI_GENERATED",
            "source_dataset": r["dataset"],
            "text": None,
            "media_path": r["path"],
        })

    # ── 4. 12 Image + Text Overlap (Multimodal) Cases ────────────────────────
    # 6 REAL/MATCHED + 6 FAKE/MISMATCHED overlapping image+text pairs
    mm_items = [
        ("mm_01", "REAL", str(img_dir / "img_01.png"), "India hosted the 18th G20 Leaders Summit in New Delhi in September 2023."),
        ("mm_02", "REAL", str(img_dir / "img_02.png"), "ISRO's Chandrayaan-3 mission landed near the lunar south pole in August 2023."),
        ("mm_03", "REAL", str(img_dir / "img_03.png"), "The European Union AI Act entered into force on August 1, 2024."),
        ("mm_04", "REAL", str(img_dir / "img_04.png"), "India's Unified Payments Interface UPI was developed by NPCI."),
        ("mm_05", "REAL", str(img_dir / "img_05.png"), "The Goods and Services Tax GST was implemented across India on July 1, 2017."),
        ("mm_06", "REAL", str(BASE_DIR / "political_images" / "pm_modi_01.png"), "India hosted the G20 Leaders Summit in New Delhi in September 2023."),
        ("mm_07", "FAKE", str(img_dir / "img_06.png"), "UNESCO declared India's national anthem Jana Gana Mana the best anthem in the world."),
        ("mm_08", "FAKE", str(img_dir / "img_07.png"), "Reserve Bank of India declared 500 rupee notes with a star symbol are fake and invalid."),
        ("mm_09", "FAKE", str(img_dir / "img_08.png"), "Government is giving free mobile recharge under PM Free Recharge Yojana via WhatsApp."),
        ("mm_10", "FAKE", str(img_dir / "img_01.png"), "The Reserve Bank of India announced 500 rupee notes with a star symbol are fake and invalid."),
        ("mm_11", "FAKE", str(img_dir / "img_02.png"), "UNESCO officially declared Jana Gana Mana the best national anthem in the world."),
        ("mm_12", "FAKE", str(BASE_DIR / "political_images" / "pm_modi_01.png"), "The Government of India is distributing free laptops to all students via a viral WhatsApp link."),
    ]
    for cid, exp, mpath, txt in mm_items:
        cases.append({
            "id": cid,
            "category": "multimodal_image_text",
            "expected": exp,
            "text": txt,
            "media_path": mpath,
        })

    assert len(cases) == 50, f"Expected 50 cases, got {len(cases)}"
    return cases


def run_single_case(case: dict) -> dict:
    try:
        return _run_single_case_inner(case)
    except Exception as e:
        return {**case, "status": "error", "correct": False, "error": str(e)}


def _run_single_case_inner(case: dict) -> dict:
    with httpx.Client(timeout=120.0) as client:
        data = {}
        files = None
        if case["text"]:
            data["text"] = case["text"]
        if case["media_path"]:
            p = Path(case["media_path"])
            field = "video" if p.suffix.lower() in (".mp4", ".mov", ".avi", ".mkv", ".webm") else "image"
            mime = "video/mp4" if field == "video" else "image/png"
            files = {field: (p.name, p.read_bytes(), mime)}

        r1 = client.post(f"{API_BASE}/submissions", data=data, files=files)
        r1.raise_for_status()
        sub_id = r1.json()["id"]

        r2 = client.post(f"{API_BASE}/submissions/{sub_id}/analyze")
        r2.raise_for_status()

        # Poll until complete or error (max 180s)
        deadline = time.time() + 180
        status = "processing"
        while time.time() < deadline:
            r3 = client.get(f"{API_BASE}/submissions/{sub_id}")
            r3.raise_for_status()
            status = r3.json()["status"]
            if status in ("complete", "error"):
                break
            time.sleep(1.5)

        if status != "complete":
            return {**case, "submission_id": sub_id, "status": status, "correct": False, "error": f"Status={status}"}

        r4 = client.get(f"{API_BASE}/submissions/{sub_id}/report")
        r4.raise_for_status()
        rep = r4.json()

        claim_v = (rep.get("claim_verdict") or "").upper()
        img_v = (rep.get("image_verdict") or "").upper()
        overall_v = (rep.get("overall_status") or "").upper()

        cat = case["category"]
        exp = case["expected"]
        if cat in ("text", "multimodal_image_text"):
            ok = (claim_v == "SUPPORTED") if exp == "REAL" else (claim_v in ("CONTRADICTED", "LIKELY_FALSE", "LIKELY_MISLEADING"))
        elif cat == "image":
            if case.get("eval_mode") == "pipeline_ok":
                ok = status == "complete" and bool(overall_v)
            else:
                ok = (claim_v == "SUPPORTED") if exp == "REAL" else (claim_v in ("CONTRADICTED", "LIKELY_FALSE", "LIKELY_MISLEADING"))
        elif cat == "video":
            ok = (img_v == "LIKELY_AUTHENTIC") if exp == "REAL" else (img_v in ("LIKELY_AI_GENERATED", "POSSIBLY_AI_GENERATED"))
        else:
            ok = False

        return {
            "id": case["id"],
            "category": cat,
            "expected": exp,
            "submission_id": sub_id,
            "status": status,
            "claim_verdict": claim_v,
            "image_verdict": img_v,
            "overall_status": overall_v,
            "image_confidence": rep.get("image_confidence"),
            "correct": ok,
        }


def main():
    cases = build_50_cases()
    print(f"Running {len(cases)} end-to-end test cases against {API_BASE}...", flush=True)

    results = []
    # Run with max_workers=2 so DuckDuckGo is not overwhelmed
    with ThreadPoolExecutor(max_workers=1) as pool:
        futs = {pool.submit(run_single_case, c): c for c in cases}
        for idx, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            results.append(res)
            print(
                f"[{idx:02d}/50] {res['id']:8s} ({res['category']:21s}) | "
                f"Exp: {res['expected']:12s} | Claim: {res.get('claim_verdict','-'):21s} | "
                f"Media: {res.get('image_verdict','-'):19s} | {'PASS' if res['correct'] else 'FAIL'}",
                flush=True,
            )

    # Order results cleanly by original case order
    order = {c["id"]: i for i, c in enumerate(cases)}
    results.sort(key=lambda r: order[r["id"]])

    summary = {}
    for cat in ("text", "image", "video", "multimodal_image_text"):
        sub = [r for r in results if r["category"] == cat]
        passed = sum(1 for r in sub if r["correct"])
        summary[cat] = {
            "total": len(sub),
            "passed": passed,
            "failed": len(sub) - passed,
            "accuracy_percent": round(passed / len(sub) * 100, 2),
        }

    total_passed = sum(1 for r in results if r["correct"])
    summary["overall"] = {
        "total": len(results),
        "passed": total_passed,
        "failed": len(results) - total_passed,
        "accuracy_percent": round(total_passed / len(results) * 100, 2),
    }

    report = {"summary": summary, "cases": results}
    out_file = OUT_DIR / "e2e_50_report.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== 50-CASE END-TO-END SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
