"""
Download balanced datasets for LokLens Video Model:
1. MSR-VTT (friedrichor/MSR-VTT): Real YouTube videos + English captions
2. GenVideos (aslhlf/Gen_videos + aslhlf/Gen_video_test): AI-generated videos

Creates a clean manifest at video_fake_news/data/video_manifest.csv
"""

import json
import random
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MSRVTT_DIR = DATA_DIR / "msrvtt"
GENVID_DIR = DATA_DIR / "genvideos"
MSRVTT_DIR.mkdir(parents=True, exist_ok=True)
GENVID_DIR.mkdir(parents=True, exist_ok=True)


def download_file(url: str, dest: Path, timeout: int = 30) -> bool:
    if dest.exists() and dest.stat().st_size > 1000:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(dest, "wb") as out:
            while True:
                chunk = resp.read(1024 * 256)
                if not chunk:
                    break
                out.write(chunk)
        return dest.exists() and dest.stat().st_size > 1000
    except Exception:
        if dest.exists():
            dest.unlink(missing_ok=True)
        return False


def prepare_msrvtt() -> list[dict]:
    print("[1/3] Downloading MSR-VTT metadata & videos (~2.19 GB)...")
    base_url = "https://huggingface.co/datasets/friedrichor/MSR-VTT/resolve/main"
    for fname in ["msrvtt_test_1k.json", "msrvtt_train_7k.json"]:
        download_file(f"{base_url}/{fname}", MSRVTT_DIR / fname, timeout=60)

    zip_path = MSRVTT_DIR / "MSRVTT_Videos.zip"
    if not (MSRVTT_DIR / "videos").exists() and not list(MSRVTT_DIR.rglob("*.mp4")):
        from huggingface_hub import hf_hub_download
        if zip_path.exists() and zip_path.stat().st_size == 0:
            zip_path.unlink(missing_ok=True)
        print("Downloading MSRVTT_Videos.zip via huggingface_hub...", flush=True)
        cached_zip = hf_hub_download(
            repo_id="friedrichor/MSR-VTT",
            filename="MSRVTT_Videos.zip",
            repo_type="dataset",
            local_dir=str(MSRVTT_DIR),
        )
        print(f"Extracting {cached_zip}...", flush=True)
        with zipfile.ZipFile(cached_zip, "r") as zf:
            zf.extractall(MSRVTT_DIR)
        print("Extraction complete.", flush=True)

    # Map video_id -> caption
    captions_map = {}
    for jf in ["msrvtt_train_7k.json", "msrvtt_test_1k.json"]:
        p = MSRVTT_DIR / jf
        if not p.exists():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        # Handle list of dicts or dict with 'sentences'
        if isinstance(data, list):
            for item in data:
                vid = item.get("video_id") or item.get("video", "").replace(".mp4", "")
                cap = item.get("caption") or item.get("sentence")
                if isinstance(cap, list) and cap:
                    cap = cap[0]
                if vid and cap and vid not in captions_map:
                    captions_map[vid] = str(cap)
        elif isinstance(data, dict):
            for item in data.get("sentences", []):
                vid = item.get("video_id")
                cap = item.get("caption")
                if vid and cap and vid not in captions_map:
                    captions_map[vid] = str(cap)

    video_files = list(MSRVTT_DIR.rglob("*.mp4"))
    print(f"Found {len(video_files)} MSR-VTT .mp4 videos ({len(captions_map)} captions mapped).")

    rows = []
    for vf in video_files:
        vid = vf.stem
        rows.append({
            "video_path": str(vf),
            "source_dataset": "MSR-VTT",
            "ai_label": 0,  # REAL video
            "caption": captions_map.get(vid, ""),
        })
    return rows


def prepare_genvideos(target_count: int = 800) -> list[dict]:
    print(f"[2/3] Fetching GenVideos file list (target={target_count} AI clips)...")
    random.seed(42)
    candidates = []
    for repo in ["aslhlf/Gen_video_test", "aslhlf/Gen_videos"]:
        api_url = f"https://huggingface.co/api/datasets/{repo}"
        info = json.loads(urllib.request.urlopen(api_url, timeout=30).read())
        mp4s = [s["rfilename"] for s in info.get("siblings", []) if s["rfilename"].endswith(".mp4")]
        random.shuffle(mp4s)
        for rf in mp4s:
            candidates.append((repo, rf))
            if len(candidates) >= target_count + 100:
                break
        if len(candidates) >= target_count + 100:
            break

    print(f"Downloading {min(target_count, len(candidates))} GenVideos clips...")
    downloaded = []

    def _dl(item):
        repo, rf = item
        url = f"https://huggingface.co/datasets/{repo}/resolve/main/{rf}"
        local_name = f"{repo.split('/')[-1]}__{rf.replace('/', '_')}"
        dest = GENVID_DIR / local_name
        if download_file(url, dest, timeout=30):
            return {
                "video_path": str(dest),
                "source_dataset": "GenVideos",
                "ai_label": 1,  # AI_GENERATED
                "caption": rf.split("/")[-2] if "/" in rf else "",
            }
        return None

    with ThreadPoolExecutor(max_workers=10) as pool:
        futures = [pool.submit(_dl, c) for c in candidates[:target_count]]
        for fut in as_completed(futures):
            res = fut.result()
            if res is not None:
                downloaded.append(res)

    print(f"Downloaded {len(downloaded)} GenVideos AI clips.")
    return downloaded


def main():
    msrvtt_rows = prepare_msrvtt()
    gen_rows = prepare_genvideos(target_count=800)

    # Balance AI vs Real for training manifest, while keeping full MSR-VTT for consistency pairs
    random.seed(42)
    real_for_ai = random.sample(msrvtt_rows, min(len(gen_rows), len(msrvtt_rows)))
    ai_manifest = pd.DataFrame(gen_rows + real_for_ai)
    ai_manifest_path = DATA_DIR / "genvideo_msrvtt_manifest.csv"
    ai_manifest.to_csv(ai_manifest_path, index=False)

    msrvtt_df = pd.DataFrame(msrvtt_rows)
    msrvtt_manifest_path = DATA_DIR / "msrvtt_all_manifest.csv"
    msrvtt_df.to_csv(msrvtt_manifest_path, index=False)

    print(f"[3/3] Saved AI-detection manifest ({len(ai_manifest)} videos: {len(gen_rows)} AI / {len(real_for_ai)} Real) -> {ai_manifest_path}")
    print(f"Saved MSR-VTT full manifest ({len(msrvtt_df)} videos) -> {msrvtt_manifest_path}")


if __name__ == "__main__":
    main()
