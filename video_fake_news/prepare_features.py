"""
Prepare multimodal features for Fake Video Corpus (FVC):
1. Text: event_title
2. Social Cascade Propagation: repost counts across YouTube, Facebook, Twitter
3. Visual Keyframe Features: OpenCV sharpness, edge density, brightness, contrast, saturation
"""

import os
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
FRAMES_DIR = DATA_DIR / "frames"
FRAMES_DIR.mkdir(parents=True, exist_ok=True)


def extract_youtube_id(url: str) -> str | None:
    if not isinstance(url, str):
        return None
    m = re.search(r"(?:v=|youtu\.be/)([A-Za-z0-9_-]{11})", url)
    return m.group(1) if m else None


def fetch_and_extract_frame_features(row_tuple) -> dict:
    idx, cascade_id, video_url = row_tuple
    yt_id = extract_youtube_id(video_url)
    result = {
        "cascade_id": cascade_id,
        "has_frame": 0,
        "blur_laplacian": np.nan,
        "edge_density": np.nan,
        "brightness_mean": np.nan,
        "brightness_std": np.nan,
        "saturation_mean": np.nan,
        "saturation_std": np.nan,
    }
    if not yt_id:
        return result

    frame_path = FRAMES_DIR / f"{cascade_id}_{yt_id}.jpg"
    if not frame_path.exists():
        thumb_url = f"https://img.youtube.com/vi/{yt_id}/hqdefault.jpg"
        try:
            req = urllib.request.Request(thumb_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=5) as resp:
                if resp.status == 200:
                    data = resp.read()
                    if len(data) > 2000:
                        frame_path.write_bytes(data)
        except Exception:
            return result

    if not frame_path.exists():
        return result

    img = cv2.imread(str(frame_path))
    if img is None:
        return result

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    edges = cv2.Canny(gray, 100, 200)

    result.update({
        "has_frame": 1,
        "blur_laplacian": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "edge_density": float(np.mean(edges > 0)),
        "brightness_mean": float(np.mean(gray)),
        "brightness_std": float(np.std(gray)),
        "saturation_mean": float(np.mean(hsv[:, :, 1])),
        "saturation_std": float(np.std(hsv[:, :, 1])),
    })
    return result


def load_fvc_queries(path: Path) -> pd.DataFrame:
    """Safely parse FVC_text_queries.csv where translated columns may contain unquoted commas."""
    rows = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        header = f.readline()
        for line in f:
            line = line.rstrip("\r\n")
            if not line:
                continue
            parts = line.split(",", 4)
            if len(parts) >= 4:
                rows.append({
                    "cascade_id": parts[0].strip(),
                    "video_url": parts[1].strip(),
                    "label": parts[2].strip(),
                    "event_title": parts[3].strip(),
                })
    return pd.DataFrame(rows)


def main():
    queries_df = load_fvc_queries(DATA_DIR / "FVC_text_queries.csv")
    dup_df = pd.read_csv(DATA_DIR / "FVC_dup.csv", on_bad_lines="skip")

    # 1. Social cascade features from FVC_dup.csv
    dup_df["platform"] = dup_df["video_url"].fillna("").apply(
        lambda u: "youtube" if ("youtube.com" in u or "youtu.be" in u)
        else ("facebook" if "facebook.com" in u
              else ("twitter" if ("twitter.com" in u or "x.com" in u) else "other"))
    )

    cascade_stats = []
    for cid, grp in dup_df.groupby("cascade_id"):
        counts = grp["platform"].value_counts().to_dict()
        cascade_stats.append({
            "cascade_id": cid,
            "total_reposts": int(len(grp)),
            "youtube_reposts": int(counts.get("youtube", 0)),
            "facebook_reposts": int(counts.get("facebook", 0)),
            "twitter_reposts": int(counts.get("twitter", 0)),
            "other_reposts": int(counts.get("other", 0)),
            "platform_diversity": int(len([k for k, v in counts.items() if v > 0])),
        })
    cascade_df = pd.DataFrame(cascade_stats)

    # 2. Merge with main FVC dataset
    df = queries_df[["cascade_id", "video_url", "label", "event_title"]].copy()
    df["target"] = (df["label"].str.strip().str.lower() == "fake").astype(int)
    df = df.merge(cascade_df, on="cascade_id", how="left")
    for col in ["total_reposts", "youtube_reposts", "facebook_reposts", "twitter_reposts", "other_reposts", "platform_diversity"]:
        df[col] = df[col].fillna(0).astype(int)

    # 3. Extract visual keyframe features concurrently
    tasks = [(i, row["cascade_id"], row["video_url"]) for i, row in df.iterrows()]
    frame_rows = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        futures = [pool.submit(fetch_and_extract_frame_features, t) for t in tasks]
        for fut in as_completed(futures):
            frame_rows.append(fut.result())

    frames_df = pd.DataFrame(frame_rows)
    df = df.merge(frames_df, on="cascade_id", how="left")

    out_path = DATA_DIR / "fvc_processed.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved processed dataset to {out_path}")
    print(f"Total videos: {len(df)} | Fake: {df['target'].sum()} | Real: {(df['target'] == 0).sum()}")
    print(f"Live video frames extracted: {int(df['has_frame'].sum())} / {len(df)}")


if __name__ == "__main__":
    main()
