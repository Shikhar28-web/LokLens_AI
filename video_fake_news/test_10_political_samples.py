"""
Test the trained GenVideos + MSR-VTT models on 10 COMPLETELY UNSEEN political/news samples:
- 5 unseen Real Political/News videos from MSR-VTT Shard 3 (never used in Shards 0-2)
- 5 unseen AI-generated videos from GenVideos (outside the first 700 training/testing clips)
- 10 Political/News Video-Text Consistency pairs (5 MATCHED real political pairs + 5 MISMATCHED political pairs)
"""

import io
import json
import random
import tarfile
import tempfile
import urllib.request
from pathlib import Path

import cv2
import joblib
import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from prepare_clip_datasets import compute_temporal_feature_vector
from train_genvideo_msrvtt import ResidualMLP

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / "data" / "clip_cache"
MODELS_DIR = BASE_DIR / "models"


def load_torch_mlp(ckpt_path: Path, device: torch.device) -> ResidualMLP:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = ResidualMLP(ckpt["input_dim"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def get_unseen_msrvtt_political_samples(seen_ids: set[str]):
    target_ids = ["video8506", "video8093", "video9474", "video7940", "video9964"]
    for vid in target_ids:
        assert vid not in seen_ids, f"Leakage detected: {vid} was in training/testing set!"

    url = "https://huggingface.co/datasets/iejMac/CLIP-MSR-VTT/resolve/main/data/oai_b32/test_full_fps/000000003.tar"
    raw = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=60).read()
    tf = tarfile.open(fileobj=io.BytesIO(raw))

    samples = []
    for vid in target_ids:
        arr = np.load(io.BytesIO(tf.extractfile(f"{vid}.npy").read()))
        txt = tf.extractfile(f"{vid}.txt").read().decode("utf-8", "ignore").split(";")[0].strip()
        feat_vec = compute_temporal_feature_vector(arr)
        samples.append({
            "sample_id": vid,
            "source": "MSR-VTT Shard 3 (Unseen)",
            "true_ai_label": 0,
            "true_ai_str": "REAL",
            "caption": txt,
            "feat_vec": feat_vec,
        })
    return samples


def get_unseen_genvideo_samples(model: CLIPModel, processor: CLIPProcessor, device: torch.device, count: int = 5):
    # Reconstruct exact first 700 candidate list from prepare_clip_datasets.py so we skip them 100%
    random.seed(42)
    seen_candidates = set()
    all_gen_videos = []
    for repo in ["aslhlf/Gen_video_test", "aslhlf/Gen_videos"]:
        api_url = f"https://huggingface.co/api/datasets/{repo}"
        info = json.loads(urllib.request.urlopen(api_url, timeout=30).read())
        mp4s = [s["rfilename"] for s in info.get("siblings", []) if s["rfilename"].endswith(".mp4")]
        random.shuffle(mp4s)
        for rf in mp4s:
            all_gen_videos.append((repo, rf))

    seen_candidates = set(all_gen_videos[:820])
    unseen_pool = [x for x in all_gen_videos[850:] if x not in seen_candidates]

    samples = []
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir) / "unseen_ai.mp4"
        for repo, rf in unseen_pool:
            if len(samples) >= count:
                break
            url = f"https://huggingface.co/datasets/{repo}/resolve/main/{rf}"
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=25) as resp:
                    tmp_path.write_bytes(resp.read())

                cap = cv2.VideoCapture(str(tmp_path))
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
                idxs = np.linspace(0, max(total - 1, 0), min(16, total), dtype=int)
                frames = []
                for idx in idxs:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                    ok, fr = cap.read()
                    if ok and fr is not None:
                        frames.append(Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)))
                cap.release()
                tmp_path.unlink(missing_ok=True)
                if len(frames) < 2:
                    continue

                with torch.no_grad():
                    inputs = processor(images=frames, return_tensors="pt").to(device)
                    feats = model.get_image_features(**inputs)
                    if not isinstance(feats, torch.Tensor):
                        feats = feats.pooler_output
                    embs = feats.cpu().numpy().astype(np.float32)

                samples.append({
                    "sample_id": Path(rf).name[:16],
                    "source": "GenVideos (Unseen idx >= 850)",
                    "true_ai_label": 1,
                    "true_ai_str": "AI_GENERATED",
                    "caption": f"AI synthetic clip ({rf.split('/')[-2]})",
                    "feat_vec": compute_temporal_feature_vector(embs),
                })
            except Exception:
                tmp_path.unlink(missing_ok=True)
                continue
    return samples


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seen_data = json.loads((CACHE_DIR / "msrvtt_captions.json").read_text(encoding="utf-8"))
    seen_ids = set(seen_data["video_ids"])

    clip_id = "openai/clip-vit-base-patch32"
    clip_model = CLIPModel.from_pretrained(clip_id).to(device)
    clip_proc = CLIPProcessor.from_pretrained(clip_id)
    clip_model.eval()

    ai_scaler = joblib.load(MODELS_DIR / "ai_video_scaler.pkl")
    ai_model = load_torch_mlp(MODELS_DIR / "ai_video_detector.pt", device)

    cons_scaler = joblib.load(MODELS_DIR / "consistency_scaler.pkl")
    cons_model = load_torch_mlp(MODELS_DIR / "video_text_consistency.pt", device)

    print("Fetching 5 unseen real political/news videos + 5 unseen AI videos...", flush=True)
    real_samples = get_unseen_msrvtt_political_samples(seen_ids)
    ai_samples = get_unseen_genvideo_samples(clip_model, clip_proc, device, count=5)
    all_10_videos = real_samples + ai_samples

    # Part A: Test Task 1 (Real vs AI) on 10 unseen videos
    video_results = []
    ai_correct = 0
    for s in all_10_videos:
        X_ai = ai_scaler.transform(s["feat_vec"].reshape(1, -1))
        with torch.no_grad():
            prob_ai = float(torch.sigmoid(ai_model(torch.tensor(X_ai, dtype=torch.float32, device=device))).item())
        pred_label = 1 if prob_ai >= 0.5 else 0
        ok = pred_label == s["true_ai_label"]
        ai_correct += int(ok)
        video_results.append({
            "sample_id": s["sample_id"],
            "source": s["source"],
            "true_label": s["true_ai_str"],
            "predicted": "AI_GENERATED" if pred_label == 1 else "REAL",
            "ai_probability": round(prob_ai, 4),
            "correct": ok,
        })

    # Part B: Test Task 2 (Video-Text Consistency) on 10 unseen political pairs
    # 5 matched political pairs + 5 mismatched political claims
    fake_political_claims = [
        "Thousands of protesters clash with riot police outside Parliament in London",
        "Prime Minister announces emergency nationwide banking freeze on live TV",
        "Satellite footage confirms missile launch near border during midnight drill",
        "Supreme Court strikes down federal election law in landmark 5-4 ruling",
        "Leaked Pentagon briefing shows secret UFO summit in Geneva",
    ]

    consistency_cases = []
    for i, s in enumerate(real_samples):
        consistency_cases.append((s, s["caption"], 1, "MATCHED"))
        consistency_cases.append((s, fake_political_claims[i], 0, "MISMATCHED"))

    cons_results = []
    cons_correct = 0
    for s, claim_text, true_c, true_c_str in consistency_cases:
        with torch.no_grad():
            txt_in = clip_proc(text=[claim_text], return_tensors="pt", padding=True, truncation=True, max_length=77).to(device)
            t_feats = clip_model.get_text_features(**txt_in)
            if not isinstance(t_feats, torch.Tensor):
                t_feats = t_feats.pooler_output
            t_feats = t_feats / t_feats.norm(dim=-1, keepdim=True)
            t_emb = t_feats.cpu().numpy().astype(np.float32)[0]

        v_emb = s["feat_vec"][:512]
        cos_sim = np.array([float(np.sum(v_emb * t_emb))], dtype=np.float32)
        pair_vec = np.concatenate([v_emb, t_emb, v_emb * t_emb, np.abs(v_emb - t_emb), cos_sim]).reshape(1, -1)
        X_c = cons_scaler.transform(pair_vec)
        with torch.no_grad():
            prob_match = float(torch.sigmoid(cons_model(torch.tensor(X_c, dtype=torch.float32, device=device))).item())
        pred_c = 1 if prob_match >= 0.5 else 0
        ok = pred_c == true_c
        cons_correct += int(ok)
        cons_results.append({
            "video_id": s["sample_id"],
            "tested_caption": claim_text,
            "true_consistency": true_c_str,
            "predicted": "MATCHED" if pred_c == 1 else "MISMATCHED",
            "match_probability": round(prob_match, 4),
            "correct": ok,
        })

    report = {
        "unseen_ai_vs_real_accuracy": f"{ai_correct}/{len(video_results)} ({ai_correct/len(video_results)*100:.1f}%)",
        "unseen_political_consistency_accuracy": f"{cons_correct}/{len(cons_results)} ({cons_correct/len(cons_results)*100:.1f}%)",
        "video_authenticity_results": video_results,
        "political_consistency_results": cons_results,
    }
    out_path = MODELS_DIR / "unseen_10_political_test.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== 10 Unseen Videos: Real Political vs AI-Generated ===")
    for r in video_results:
        print(f"  {r['sample_id']:18s} | True: {r['true_label']:12s} | Pred: {r['predicted']:12s} (p_ai={r['ai_probability']:.3f}) | {'OK' if r['correct'] else 'MISS'}")
    print(f"Accuracy: {report['unseen_ai_vs_real_accuracy']}")

    print("\n=== 10 Unseen Political Video-Text Consistency Cases ===")
    for r in cons_results:
        print(f"  {r['video_id']:10s} | True: {r['true_consistency']:10s} | Pred: {r['predicted']:10s} (p_match={r['match_probability']:.3f}) | {'OK' if r['correct'] else 'MISS'} | {r['tested_caption'][:55]}")
    print(f"Accuracy: {report['unseen_political_consistency_accuracy']}")


if __name__ == "__main__":
    main()
