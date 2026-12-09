"""
Builds 30 political & news evaluation samples in `evaluation_30_samples/`:
- 10 Texts (5 REAL news facts, 5 FAKE debunked political/news hoaxes)
- 10 News Graphic Images (5 REAL news headlines, 5 FAKE hoax headlines, rendered cleanly for OCR)
- 10 Videos (5 unseen REAL civic/news videos + 5 unseen AI-GENERATED videos from CivicBench test/external_test)
"""

import json
import shutil
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

BASE_DIR = Path(__file__).resolve().parent.parent
EVAL_DIR = BASE_DIR / "evaluation_30_samples"
TEXT_DIR = EVAL_DIR / "texts"
IMG_DIR = EVAL_DIR / "images"
VID_DIR = EVAL_DIR / "videos"
for d in (TEXT_DIR, IMG_DIR, VID_DIR):
    d.mkdir(parents=True, exist_ok=True)

TEXT_SAMPLES = [
    # 5 REAL political & news facts
    {
        "id": "text_01",
        "expected": "REAL",
        "claim": "India hosted the G20 Leaders Summit in New Delhi in September 2023 under its G20 presidency.",
    },
    {
        "id": "text_02",
        "expected": "REAL",
        "claim": "In August 2023, India's Chandrayaan-3 spacecraft successfully made a soft landing near the south pole of the Moon.",
    },
    {
        "id": "text_03",
        "expected": "REAL",
        "claim": "The United Kingdom formally left the European Union on January 31, 2020 following the Brexit referendum.",
    },
    {
        "id": "text_04",
        "expected": "REAL",
        "claim": "Unified Payments Interface (UPI) was developed by the National Payments Corporation of India (NPCI).",
    },
    {
        "id": "text_05",
        "expected": "REAL",
        "claim": "The Goods and Services Tax (GST) was implemented across India on July 1, 2017.",
    },
    # 5 FAKE / CONTRADICTED political & public hoaxes
    {
        "id": "text_06",
        "expected": "FAKE",
        "claim": "UNESCO officially declared India's national anthem Jana Gana Mana the best national anthem in the world.",
    },
    {
        "id": "text_07",
        "expected": "FAKE",
        "claim": "The Reserve Bank of India declared that 500 rupee notes with a star symbol are fake and invalid.",
    },
    {
        "id": "text_08",
        "expected": "FAKE",
        "claim": "The Government of India is distributing free laptops to all students who register on a viral WhatsApp link.",
    },
    {
        "id": "text_09",
        "expected": "FAKE",
        "claim": "NASA confirmed that Earth will experience six days of complete darkness in December due to a solar storm.",
    },
    {
        "id": "text_10",
        "expected": "FAKE",
        "claim": "5G mobile network towers cause and spread the coronavirus disease.",
    },
]

IMAGE_SAMPLES = [
    # 5 REAL political & news bulletin graphics
    {
        "id": "img_01",
        "expected": "REAL",
        "banner": "WORLD NEWS BULLETIN",
        "headline": "India hosted the 18th G20 Leaders Summit in New Delhi in September 2023.",
    },
    {
        "id": "img_02",
        "expected": "REAL",
        "banner": "SCIENCE & POLICY",
        "headline": "ISRO's Chandrayaan-3 mission landed safely near the lunar south pole in August 2023.",
    },
    {
        "id": "img_03",
        "expected": "REAL",
        "banner": "EUROPEAN POLICY",
        "headline": "The European Union AI Act officially entered into force on August 1, 2024.",
    },
    {
        "id": "img_04",
        "expected": "REAL",
        "banner": "DIGITAL ECONOMY",
        "headline": "India's Unified Payments Interface UPI was launched by the National Payments Corporation of India.",
    },
    {
        "id": "img_05",
        "expected": "REAL",
        "banner": "ECONOMIC POLICY",
        "headline": "The Goods and Services Tax GST was implemented across India on July 1, 2017.",
    },
    # 5 FAKE political & public hoax graphics
    {
        "id": "img_06",
        "expected": "FAKE",
        "banner": "VIRAL CLAIM",
        "headline": "UNESCO declared India's national anthem Jana Gana Mana the best anthem in the world.",
    },
    {
        "id": "img_07",
        "expected": "FAKE",
        "banner": "BREAKING ALERT",
        "headline": "Reserve Bank of India declared 500 rupee notes with a star symbol are fake and invalid.",
    },
    {
        "id": "img_08",
        "expected": "FAKE",
        "banner": "GOVERNMENT SCHEME",
        "headline": "Government is giving free mobile recharge under PM Free Recharge Yojana via WhatsApp.",
    },
    {
        "id": "img_09",
        "expected": "FAKE",
        "banner": "GLOBAL NEWS",
        "headline": "NASA confirmed Earth will experience six days of complete darkness due to a solar storm.",
    },
    {
        "id": "img_10",
        "expected": "FAKE",
        "banner": "HEALTH ALERT",
        "headline": "5G mobile network towers cause and spread the coronavirus pandemic.",
    },
]


def render_news_graphic(banner: str, headline: str, out_path: Path, is_fake: bool):
    w, h = 1100, 520
    img = Image.new("RGB", (w, h), color=(248, 250, 252))
    draw = ImageDraw.Draw(img)

    # Neutral newsroom banner color for all images (no color shortcut)
    banner_color = (30, 64, 175)
    draw.rectangle([0, 0, w, 95], fill=banner_color)

    try:
        font_banner = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 36)
        font_body = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 34)
    except Exception:
        font_banner = ImageFont.load_default()
        font_body = ImageFont.load_default()

    draw.text((48, 28), banner, fill=(255, 255, 255), font=font_banner)

    # Word wrap headline cleanly
    words = headline.split()
    lines, cur = [], ""
    for word in words:
        cand = f"{cur} {word}".strip()
        if len(cand) <= 44:
            cur = cand
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)

    y = 155
    for line in lines:
        draw.text((52, y), line, fill=(15, 23, 42), font=font_body)
        y += 58

    img.save(out_path, format="PNG")


def main():
    manifest = {"texts": [], "images": [], "videos": []}

    # 1. Save 10 text files
    for item in TEXT_SAMPLES:
        p = TEXT_DIR / f"{item['id']}.txt"
        p.write_text(item["claim"], encoding="utf-8")
        manifest["texts"].append({**item, "path": str(p)})

    # 2. Render 10 news graphic images
    for item in IMAGE_SAMPLES:
        p = IMG_DIR / f"{item['id']}.png"
        render_news_graphic(item["banner"], item["headline"], p, is_fake=(item["expected"] == "FAKE"))
        manifest["images"].append({**item, "path": str(p)})

    # 3. Copy 10 unseen CivicBench test/external_test videos (5 REAL + 5 AI_GENERATED)
    v3_manifest = BASE_DIR / "video_fake_news" / "data" / "multisource" / "manifest_v3.jsonl"
    rows = [json.loads(l) for l in v3_manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    civic_real_test = [r for r in rows if r["dataset"] == "CivicBench" and r["split"] == "test" and r["label"] == 0][:5]
    civic_ai_test = [r for r in rows if r["dataset"] == "CivicBench" and r["split"] in ("test", "external_test") and r["label"] == 1][:5]

    for idx, r in enumerate(civic_real_test, 1):
        dest = VID_DIR / f"vid_real_{idx:02d}.mp4"
        shutil.copy2(r["path"], dest)
        manifest["videos"].append({
            "id": f"vid_{idx:02d}",
            "expected": "REAL",
            "source": r["source"],
            "split": r["split"],
            "path": str(dest),
        })

    for idx, r in enumerate(civic_ai_test, 6):
        dest = VID_DIR / f"vid_ai_{idx:02d}.mp4"
        shutil.copy2(r["path"], dest)
        manifest["videos"].append({
            "id": f"vid_{idx:02d}",
            "expected": "AI_GENERATED",
            "source": r["source"],
            "split": r["split"],
            "path": str(dest),
        })

    (EVAL_DIR / "ground_truth.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Created 30 samples in {EVAL_DIR}: {len(manifest['texts'])} texts, {len(manifest['images'])} images, {len(manifest['videos'])} videos")


if __name__ == "__main__":
    main()
