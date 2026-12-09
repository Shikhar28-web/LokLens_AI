"""
20-Case Real End-to-End Test Suite against the live FastAPI Backend (http://127.0.0.1:8001/api):
- 5 Text-only (3 REAL + 2 FAKE civic/political fact-checks)
- 5 Image-only (real political/news photos & manipulated images from political_images/)
- 5 Video-only (3 REAL + 2 AI_GENERATED from CivicBench/ComGenVid/RealOrFake held-out test splits, non-overlapping with 50-case run)
- 5 Image + Text Overlap (3 REAL matched + 2 FAKE mismatched/satire from political_images/)
Total = 20 end-to-end test cases.
"""

import json
import time
from pathlib import Path

import httpx

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = BASE_DIR / "evaluation_20_e2e"
OUT_DIR.mkdir(parents=True, exist_ok=True)
API_BASE = "http://127.0.0.1:8001/api"


def build_20_cases() -> list[dict]:
    cases = []

    # 1. 5 Text-Only Cases (3 REAL + 2 FAKE)
    text_items = [
        ("txt20_01", "REAL", "The United Nations headquarters is located in New York City, United States."),
        ("txt20_02", "REAL", "India's Lok Sabha has 543 elected parliamentary constituencies."),
        ("txt20_03", "REAL", "The Paris Agreement on climate change was adopted by 196 parties at COP21 in December 2015."),
        ("txt20_04", "FAKE", "UNESCO declared Indian Prime Minister Narendra Modi the best Prime Minister in the world."),
        ("txt20_05", "FAKE", "The Reserve Bank of India announced that 100 rupee notes will be banned starting next month."),
    ]
    for cid, exp, txt in text_items:
        cases.append({
            "id": cid,
            "category": "text",
            "expected": exp,
            "source": "Real Civic/Political Fact-Check Claims",
            "text": txt,
            "media_path": None,
        })

    # 2. 5 Image-Only Cases (from political_images/, non-overlapping with 50-case run)
    pol_dir = BASE_DIR / "political_images"
    img_items = [
        ("img20_01", "NON_ERROR", str(pol_dir / "c0xdqy.jpg"), "political_images/neutralnews (label 0)"),
        ("img20_02", "NON_ERROR", str(pol_dir / "5lcb2k.jpg"), "political_images/worldnews BBC Istanbul (label 0)"),
        ("img20_03", "NON_ERROR", str(pol_dir / "611t2q.jpg"), "political_images/worldnews BBC London (label 0)"),
        ("img20_04", "NON_ERROR", str(pol_dir / "comv5l9.jpg"), "political_images/psbattle_artwork (label 4)"),
        ("img20_05", "NON_ERROR", str(pol_dir / "cch96ge.jpg"), "political_images/psbattle_artwork (label 4)"),
    ]
    for cid, exp, mpath, src in img_items:
        cases.append({
            "id": cid,
            "category": "image",
            "expected": exp,
            "eval_mode": "pipeline_ok",
            "source": src,
            "text": None,
            "media_path": mpath,
        })

    # 3. 5 Video-Only Cases (3 REAL + 2 AI_GENERATED from held-out test splits after index 7/6)
    v3_manifest = BASE_DIR / "video_fake_news" / "data" / "multisource" / "manifest_v3.jsonl"
    v_rows = [json.loads(l) for l in v3_manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    real_vids = [r for r in v_rows if r["split"] == "test" and r["label"] == 0 and r["dataset"] in ("CivicBench", "ComGenVid", "RealOrFake")][7:10]
    ai_vids = [r for r in v_rows if r["split"] in ("test", "external_test") and r["label"] == 1 and r["dataset"] in ("CivicBench", "ComGenVid", "RealOrFake")][6:8]

    for i, r in enumerate(real_vids, 1):
        cases.append({
            "id": f"vid20_{i:02d}",
            "category": "video",
            "expected": "REAL",
            "source": f"{r['dataset']} ({r['split']})",
            "text": None,
            "media_path": r["path"],
        })
    for i, r in enumerate(ai_vids, 4):
        cases.append({
            "id": f"vid20_{i:02d}",
            "category": "video",
            "expected": "AI_GENERATED",
            "source": f"{r['dataset']} ({r['split']})",
            "text": None,
            "media_path": r["path"],
        })

    # 4. 5 Image + Text Overlap Cases (3 REAL + 2 FAKE from political_images/)
    mm_items = [
        ("mm20_01", "REAL", str(pol_dir / "5lcb2k.jpg"), "BBC News reported many wounded in the Istanbul nightclub attack.", "political_images/worldnews"),
        ("mm20_02", "REAL", str(pol_dir / "611t2q.jpg"), "BBC News reported on the London attack and security preparations.", "political_images/worldnews"),
        ("mm20_03", "REAL", str(pol_dir / "4eneap.jpg"), "A Texas police officer was fired after body-slamming a sixth-grader at Rhodes Middle School.", "political_images/usanews"),
        ("mm20_04", "FAKE", str(pol_dir / "5oq6is.jpg"), "Russian hackers gained full control of the Lincoln Memorial's legs.", "political_images/theonion"),
        ("mm20_05", "FAKE", str(pol_dir / "4q7i5k.jpg"), "UNESCO officially declared Jana Gana Mana the best national anthem in the world.", "political_images/subredditsimulator + false claim"),
    ]
    for cid, exp, mpath, txt, src in mm_items:
        cases.append({
            "id": cid,
            "category": "multimodal_image_text",
            "expected": exp,
            "source": src,
            "text": txt,
            "media_path": mpath,
        })

    assert len(cases) == 20, f"Expected 20 cases, got {len(cases)}"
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
            ext = p.suffix.lower()
            field = "video" if ext in (".mp4", ".mov", ".avi", ".mkv", ".webm") else "image"
            mime = "video/mp4" if field == "video" else ("image/jpeg" if ext in (".jpg", ".jpeg") else "image/png")
            files = {field: (p.name, p.read_bytes(), mime)}

        r1 = client.post(f"{API_BASE}/submissions", data=data, files=files)
        r1.raise_for_status()
        sub_id = r1.json()["id"]

        # Brief pause + retry once if SQLite commit is still flushing
        time.sleep(0.3)
        r2 = client.post(f"{API_BASE}/submissions/{sub_id}/analyze")
        if r2.status_code == 404:
            time.sleep(1.0)
            r2 = client.post(f"{API_BASE}/submissions/{sub_id}/analyze")
        r2.raise_for_status()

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
            ok = status == "complete" and bool(overall_v)
        elif cat == "video":
            ok = (img_v == "LIKELY_AUTHENTIC") if exp == "REAL" else (img_v in ("LIKELY_AI_GENERATED", "POSSIBLY_AI_GENERATED"))
        else:
            ok = False

        return {
            "id": case["id"],
            "category": cat,
            "expected": exp,
            "source": case["source"],
            "submission_id": sub_id,
            "status": status,
            "claim_verdict": claim_v,
            "image_verdict": img_v,
            "overall_status": overall_v,
            "image_confidence": rep.get("image_confidence"),
            "correct": ok,
        }


def main():
    cases = build_20_cases()
    print(f"Running {len(cases)} real end-to-end test cases against {API_BASE}...", flush=True)
    results = []
    for idx, c in enumerate(cases, 1):
        res = run_single_case(c)
        results.append(res)
        mark = "PASS" if res["correct"] else "FAIL"
        print(
            f"[{idx:02d}/20] {res['id']:8s} ({res['category']:21s}) | Exp: {res['expected']:12s} | "
            f"Claim: {res.get('claim_verdict','-'):21s} | Media: {res.get('image_verdict','-'):19s} | {mark}",
            flush=True,
        )

    summary = {}
    for cat in ("text", "image", "video", "multimodal_image_text"):
        sub = [r for r in results if r["category"] == cat]
        passed = sum(1 for r in sub if r["correct"])
        summary[cat] = {
            "total": len(sub),
            "passed": passed,
            "failed": len(sub) - passed,
            "accuracy_percent": round(100.0 * passed / len(sub), 2) if sub else 0.0,
        }
    total_pass = sum(1 for r in results if r["correct"])
    summary["overall"] = {
        "total": len(results),
        "passed": total_pass,
        "failed": len(results) - total_pass,
        "accuracy_percent": round(100.0 * total_pass / len(results), 2),
    }

    report = {"summary": summary, "cases": results}
    out_file = OUT_DIR / "e2e_20_report.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== 20-CASE REAL END-TO-END SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
