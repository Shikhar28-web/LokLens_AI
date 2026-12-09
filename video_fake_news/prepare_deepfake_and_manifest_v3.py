"""
Download balanced clips from `angads24/deepfake-video` (Google/Jigsaw DeepFakeDetection)
and merge them with `manifest.jsonl` (CivicBench, ComGenVid, RealOrFake) into a
group-disjoint `manifest_v3.jsonl` across all 4 datasets.
"""

import hashlib
import json
import random
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DEEPFAKE_DIR = DATA_DIR / "deepfake_eval"
OLD_MANIFEST = DATA_DIR / "multisource" / "manifest.jsonl"
NEW_MANIFEST = DATA_DIR / "multisource" / "manifest_v3.jsonl"


def download_clip(item: tuple[str, int]) -> dict | None:
    rel_path, label = item
    sub = "real" if label == 0 else "fake"
    fname = Path(rel_path).name
    dest = DEEPFAKE_DIR / sub / fname
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists() or dest.stat().st_size < 1000:
        url = f"https://huggingface.co/datasets/angads24/deepfake-video/resolve/main/{rel_path}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=45) as resp:
                dest.write_bytes(resp.read())
        except Exception:
            if dest.exists():
                dest.unlink(missing_ok=True)
            return None

    # Group by scene name (e.g. podium_speech_happy, meeting_serious) so scenes never cross splits
    parts = fname.split("__")
    scene = parts[1] if len(parts) >= 2 else fname
    return {
        "path": str(dest.resolve()),
        "dataset": "DeepFakeDetection",
        "source": "deepfake_faceswap" if label == 1 else "real_actor",
        "group": scene,
        "label": label,
    }


def main():
    print("Fetching file list from angads24/deepfake-video...", flush=True)
    info = json.loads(
        urllib.request.urlopen("https://huggingface.co/api/datasets/angads24/deepfake-video", timeout=30).read()
    )
    all_files = sorted(s["rfilename"] for s in info.get("siblings", []) if s["rfilename"].endswith(".mp4"))
    real_files = [f for f in all_files if "/real/" in f]
    fake_files = [f for f in all_files if "/fake/" in f]

    # Take 100 real + 100 fake = 200 clips (includes the 29 already downloaded)
    random.seed(42)
    selected_real = real_files[:100]
    selected_fake = fake_files[:100]
    items = [(f, 0) for f in selected_real] + [(f, 1) for f in selected_fake]

    print(f"Downloading / verifying {len(items)} DeepFakeDetection clips...", flush=True)
    with ThreadPoolExecutor(max_workers=10) as pool:
        df_rows = [r for r in pool.map(download_clip, items) if r is not None]

    # Assign group-disjoint splits by scene (~65% train, ~15% validation, ~20% test)
    scenes = sorted({r["group"] for r in df_rows})
    random.Random(42).shuffle(scenes)
    n_train = max(1, int(len(scenes) * 0.65))
    n_val = max(1, int(len(scenes) * 0.15))
    scene_to_split = {}
    for i, sc in enumerate(scenes):
        if i < n_train:
            scene_to_split[sc] = "train"
        elif i < n_train + n_val:
            scene_to_split[sc] = "validation"
        else:
            scene_to_split[sc] = "test"

    for r in df_rows:
        r["split"] = scene_to_split[r["group"]]

    # Load existing 3-dataset manifest and deduplicate by sha256
    old_rows = [json.loads(line) for line in OLD_MANIFEST.read_text(encoding="utf-8").splitlines() if line.strip()]
    seen_hashes = set()
    final_rows = []
    for r in old_rows + df_rows:
        p = Path(r["path"])
        if not p.exists():
            continue
        with p.open("rb") as f:
            h = hashlib.file_digest(f, "sha256").hexdigest()
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        final_rows.append(r)

    NEW_MANIFEST.write_text("\n".join(json.dumps(r) for r in final_rows) + "\n", encoding="utf-8")
    print(f"Saved manifest_v3.jsonl with {len(final_rows)} total clips (DeepFakeDetection: {len(df_rows)})", flush=True)


if __name__ == "__main__":
    main()
