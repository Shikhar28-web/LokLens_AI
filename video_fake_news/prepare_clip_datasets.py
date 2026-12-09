"""
Prepare GPU-extracted CLIP ViT-B/32 temporal features WITHOUT downloading multi-GB zips:
1. MSR-VTT (iejMac/CLIP-MSR-VTT): Streams 3 shards (~1,000+ real YouTube videos + captions)
2. GenVideos (aslhlf/Gen_video_test + aslhlf/Gen_videos): Streams AI-generated .mp4 clips
   one-by-one, extracts 16 frames -> CLIP ViT-B/32 on RTX 4060 GPU -> deletes temp .mp4 immediately.
"""

import io
import json
import os
import random
import tarfile
import tempfile
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "clip_cache"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def compute_temporal_feature_vector(frame_embs: np.ndarray) -> np.ndarray:
    """
    Given (T, 512) frame embeddings, L2-normalize each frame and compute:
    - mean_emb (512)
    - std_emb (512)
    - delta_mean (512): mean absolute frame-to-frame difference
    - consecutive cosine similarity stats: [mean, std, min] (3)
    Total = 1539 dims.
    """
    norms = np.linalg.norm(frame_embs, axis=-1, keepdims=True)
    norms = np.maximum(norms, 1e-8)
    normed = (frame_embs.astype(np.float32) / norms)

    if len(normed) > 16:
        idx = np.linspace(0, len(normed) - 1, 16, dtype=int)
        normed = normed[idx]

    mean_emb = np.mean(normed, axis=0)
    std_emb = np.std(normed, axis=0)

    if len(normed) > 1:
        diffs = np.abs(normed[1:] - normed[:-1])
        delta_mean = np.mean(diffs, axis=0)
        cos_sims = np.sum(normed[1:] * normed[:-1], axis=-1)
        sim_stats = np.array([
            float(np.mean(cos_sims)),
            float(np.std(cos_sims)),
            float(np.min(cos_sims)),
        ], dtype=np.float32)
    else:
        delta_mean = np.zeros(512, dtype=np.float32)
        sim_stats = np.array([1.0, 0.0, 1.0], dtype=np.float32)

    return np.concatenate([mean_emb, std_emb, delta_mean, sim_stats]).astype(np.float32)


def load_msrvtt_shards(num_shards: int = 3):
    print(f"[1/3] Streaming {num_shards} shards from iejMac/CLIP-MSR-VTT...", flush=True)
    video_feats = []
    mean_embs = []
    captions = []
    video_ids = []

    for shard_idx in range(num_shards):
        url = (
            f"https://huggingface.co/datasets/iejMac/CLIP-MSR-VTT/resolve/main/"
            f"data/oai_b32/test_full_fps/{shard_idx:09d}.tar"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        raw = urllib.request.urlopen(req, timeout=60).read()
        tf = tarfile.open(fileobj=io.BytesIO(raw))

        grouped = {}
        for member in tf.getmembers():
            if not member.isfile():
                continue
            stem, ext = os.path.splitext(member.name)
            grouped.setdefault(stem, {})[ext] = member

        for vid, parts in grouped.items():
            if ".npy" not in parts or ".txt" not in parts:
                continue
            arr = np.load(io.BytesIO(tf.extractfile(parts[".npy"]).read()))
            if arr.ndim != 2 or arr.shape[1] != 512 or len(arr) < 2:
                continue
            txt_raw = tf.extractfile(parts[".txt"]).read().decode("utf-8", errors="ignore").strip()
            cap = txt_raw.split(";")[0].strip()
            if not cap:
                continue

            feat_vec = compute_temporal_feature_vector(arr)
            video_feats.append(feat_vec)
            mean_embs.append(feat_vec[:512])
            captions.append(cap)
            video_ids.append(vid)

        print(f"  Shard {shard_idx}: cumulative real videos = {len(video_feats)}", flush=True)

    return (
        np.stack(video_feats),
        np.stack(mean_embs),
        captions,
        video_ids,
    )


def encode_captions_clip(captions: list[str], model: CLIPModel, processor: CLIPProcessor, device: torch.device) -> np.ndarray:
    print(f"[2/3] Encoding {len(captions)} MSR-VTT captions with CLIP on {device}...", flush=True)
    all_embs = []
    batch_size = 64
    model.eval()
    with torch.no_grad():
        for i in range(0, len(captions), batch_size):
            batch = captions[i : i + batch_size]
            inputs = processor(text=batch, return_tensors="pt", padding=True, truncation=True, max_length=77).to(device)
            feats = model.get_text_features(**inputs)
            if not isinstance(feats, torch.Tensor):
                feats = feats.pooler_output
            feats = feats / feats.norm(dim=-1, keepdim=True)
            all_embs.append(feats.cpu().numpy().astype(np.float32))
    return np.concatenate(all_embs, axis=0)


def stream_genvideos_clip(target_count: int, model: CLIPModel, processor: CLIPProcessor, device: torch.device) -> np.ndarray:
    print(f"[3/3] Streaming up to {target_count} GenVideos clips through CLIP on {device}...", flush=True)
    random.seed(42)
    candidates = []
    for repo in ["aslhlf/Gen_video_test", "aslhlf/Gen_videos"]:
        api_url = f"https://huggingface.co/api/datasets/{repo}"
        info = json.loads(urllib.request.urlopen(api_url, timeout=30).read())
        mp4s = [s["rfilename"] for s in info.get("siblings", []) if s["rfilename"].endswith(".mp4")]
        random.shuffle(mp4s)
        for rf in mp4s:
            candidates.append((repo, rf))
            if len(candidates) >= target_count + 120:
                break
        if len(candidates) >= target_count + 120:
            break

    ai_feats = []
    model.eval()
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir) / "clip_tmp.mp4"
        for idx, (repo, rf) in enumerate(candidates):
            if len(ai_feats) >= target_count:
                break
            url = f"https://huggingface.co/datasets/{repo}/resolve/main/{rf}"
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=20) as resp:
                    tmp_path.write_bytes(resp.read())

                cap = cv2.VideoCapture(str(tmp_path))
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
                frame_indices = np.linspace(0, max(total_frames - 1, 0), min(16, total_frames), dtype=int)
                pil_frames = []
                for f_idx in frame_indices:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(f_idx))
                    ok, frame = cap.read()
                    if ok and frame is not None:
                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        pil_frames.append(Image.fromarray(rgb))
                cap.release()
                tmp_path.unlink(missing_ok=True)

                if len(pil_frames) < 2:
                    continue

                with torch.no_grad():
                    inputs = processor(images=pil_frames, return_tensors="pt").to(device)
                    img_feats = model.get_image_features(**inputs)
                    if not isinstance(img_feats, torch.Tensor):
                        img_feats = img_feats.pooler_output
                    embs = img_feats.cpu().numpy().astype(np.float32)

                ai_feats.append(compute_temporal_feature_vector(embs))
                if len(ai_feats) % 50 == 0:
                    print(f"  Processed {len(ai_feats)}/{target_count} AI videos...", flush=True)
            except Exception:
                tmp_path.unlink(missing_ok=True)
                continue

    return np.stack(ai_feats)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)

    real_feats, real_mean_embs, captions, video_ids = load_msrvtt_shards(num_shards=3)

    clip_id = "openai/clip-vit-base-patch32"
    model = CLIPModel.from_pretrained(clip_id).to(device)
    processor = CLIPProcessor.from_pretrained(clip_id)

    text_embs = encode_captions_clip(captions, model, processor, device)
    ai_feats = stream_genvideos_clip(target_count=min(700, len(real_feats)), model=model, processor=processor, device=device)

    np.savez_compressed(
        DATA_DIR / "msrvtt_clip_features.npz",
        video_feats=real_feats,
        mean_embs=real_mean_embs,
        text_embs=text_embs,
    )
    (DATA_DIR / "msrvtt_captions.json").write_text(
        json.dumps({"video_ids": video_ids, "captions": captions}, indent=2),
        encoding="utf-8",
    )
    np.savez_compressed(DATA_DIR / "genvideo_clip_features.npz", video_feats=ai_feats)

    print(f"\nSaved Real MSR-VTT features: {real_feats.shape}", flush=True)
    print(f"Saved AI GenVideos features: {ai_feats.shape}", flush=True)


if __name__ == "__main__":
    main()
