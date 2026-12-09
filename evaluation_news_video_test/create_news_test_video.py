"""
Generate a realistic news-channel broadcast test video for LokLens AI
and test it against both /api/ml/video-verify and the full /api/submissions pipeline.
"""

import json
import time
from pathlib import Path

import cv2
import httpx
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = BASE_DIR / "evaluation_news_video_test"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SRC_VIDEO = Path(r"C:\Users\Shikhar\AppData\Local\Temp\political-lens-civicbench\0df1e721c65c685f.mp4")
OUT_VIDEO = OUT_DIR / "news_channel_g20_test.mp4"
OUT_TEXT = OUT_DIR / "news_channel_g20_test.txt"

NEWS_CONTENT = (
    "India hosted the 18th G20 Leaders Summit in New Delhi in September 2023 "
    "under its G20 presidency, welcoming world leaders for global economic and diplomatic talks."
)
LOWER_THIRD_TITLE = "BREAKING NEWS | G20 SUMMIT NEW DELHI"
LOWER_THIRD_LINE = "India hosted the 18th G20 Leaders Summit in New Delhi in September 2023."


def build_news_video():
    cap = cv2.VideoCapture(str(SRC_VIDEO))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source video: {SRC_VIDEO}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 360
    # Ensure at least 640x360 for crisp OCR on lower-third banner
    target_w = max(w, 960)
    target_h = int(h * (target_w / w))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(OUT_VIDEO), fourcc, fps, (target_w, target_h))

    frame_idx = 0
    max_frames = int(fps * 6)  # ~6 seconds
    while frame_idx < max_frames:
        ok, frame = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
            if not ok:
                break

        frame = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

        # Top-right channel bug: "LOKLENS NEWS | LIVE"
        cv2.rectangle(frame, (target_w - 260, 16), (target_w - 16, 56), (180, 20, 20), -1)
        cv2.putText(
            frame,
            "LOKLENS NEWS | LIVE",
            (target_w - 246, 43),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        # Bottom lower-third news banner (high contrast white-on-navy/red for crisp OCR)
        banner_top = target_h - 105
        cv2.rectangle(frame, (0, banner_top), (target_w, banner_top + 32), (185, 25, 25), -1)
        cv2.putText(
            frame,
            LOWER_THIRD_TITLE,
            (18, banner_top + 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        cv2.rectangle(frame, (0, banner_top + 32), (target_w, target_h), (245, 247, 250), -1)
        cv2.putText(
            frame,
            LOWER_THIRD_LINE,
            (18, banner_top + 66),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (15, 23, 42),
            2,
            cv2.LINE_AA,
        )

        # Scrolling ticker strip
        cv2.rectangle(frame, (0, target_h - 26), (target_w, target_h), (15, 23, 42), -1)
        cv2.putText(
            frame,
            "WORLD NEWS: G20 LEADERS SUMMIT CONCLUDES IN NEW DELHI  |  DIPLOMACY & GLOBAL ECONOMY",
            (18, target_h - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (250, 204, 21),
            1,
            cv2.LINE_AA,
        )

        writer.write(frame)
        frame_idx += 1

    cap.release()
    writer.release()
    OUT_TEXT.write_text(NEWS_CONTENT, encoding="utf-8")
    print(f"Generated news video ({frame_idx} frames): {OUT_VIDEO}")


def test_live():
    with httpx.Client(timeout=120.0) as client:
        # 1. Direct video-verify endpoint
        r_ml = client.post(
            "http://127.0.0.1:8001/api/ml/video-verify",
            files={"video": (OUT_VIDEO.name, OUT_VIDEO.read_bytes(), "video/mp4")},
        )
        r_ml.raise_for_status()
        print("DIRECT /api/ml/video-verify:", json.dumps(r_ml.json(), indent=2))

        # 2. Full E2E pipeline (/api/submissions) with news content
        r1 = client.post(
            "http://127.0.0.1:8001/api/submissions",
            data={"text": NEWS_CONTENT},
            files={"video": (OUT_VIDEO.name, OUT_VIDEO.read_bytes(), "video/mp4")},
        )
        r1.raise_for_status()
        sub_id = r1.json()["id"]
        time.sleep(0.3)
        r2 = client.post(f"http://127.0.0.1:8001/api/submissions/{sub_id}/analyze")
        if r2.status_code == 404:
            time.sleep(1.0)
            r2 = client.post(f"http://127.0.0.1:8001/api/submissions/{sub_id}/analyze")
        r2.raise_for_status()

        for _ in range(90):
            r3 = client.get(f"http://127.0.0.1:8001/api/submissions/{sub_id}")
            r3.raise_for_status()
            st = r3.json()["status"]
            if st in ("complete", "error"):
                break
            time.sleep(1.5)

        r4 = client.get(f"http://127.0.0.1:8001/api/submissions/{sub_id}/report")
        r4.raise_for_status()
        rep = r4.json()
        print("FULL E2E REPORT SUMMARY:", json.dumps({
            "submission_id": sub_id,
            "overall_status": rep.get("overall_status"),
            "claim_verdict": rep.get("claim_verdict"),
            "image_verdict": rep.get("image_verdict"),
            "image_confidence": rep.get("image_confidence"),
            "video_analysis": rep.get("video_analysis"),
        }, indent=2))


if __name__ == "__main__":
    build_news_video()
    test_live()
