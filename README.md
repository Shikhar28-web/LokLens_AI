# LokLens AI

**Multimodal Evidence-Based News, Social Media, Image & Video Verification Pipeline**

LokLens AI is an end-to-end investigative platform engineered to detect political misinformation, verify viral claims, and analyze digital image and video authenticity. Instead of relying on ungrounded black-box generation, LokLens AI combines **four specialized ML models**, **digital image/video forensics**, **dual-engine multilingual OCR**, and **live web & social media retrieval** (**X/Twitter, Instagram, Reddit, YouTube**) to produce transparent, source-cited verdicts.

![LokLens AI 4-Model Performance](winning_4_models_accuracy_f1.png)

---

## Key Capabilities

1. **Four-Modality Verification Pipeline**
   - **Text Claims & Articles:** Claim extraction, live DuckDuckGo retrieval, `0.40 * TF-IDF + BM25Okapi` ranking, domain authority weighting, and DeBERTa-v3 NLI + DistilBERT credibility scoring.
   - **Image Forensics & OCR:** Pixel/frequency forensics (2D FFT, Noise Variance, ELA, ORB Copy-Move, 64-bit pHash) paired with Tesseract + PaddleOCR (`en` + `hi`) and infographic/mixed-media guards.
   - **Image–Text Overlap:** Evidence-trained `CLIP ViT-B/32` detects out-of-context image–caption pairings (`MATCHED` vs. `MISMATCHED`).
   - **Video Authenticity & Consistency:** `CLIP ViT-B/32` temporal + spatial/frequency/facial forensics (`Multisource Linear v3`), `MSR-VTT` Residual MLP video–text consistency, and middle-keyframe OCR claim extraction.

2. **Social Media Intelligence & Discourse Monitoring**
   - Targeted search across **X (Twitter), Instagram, Reddit, and YouTube** alongside mainstream news and certified fact-checkers.
   - Synthesizes social media commentary separately from authoritative evidence.

3. **Interactive Intelligence Dashboard**
   - React 19 + TypeScript + Vite + Tailwind UI supporting **Text, Image, Image+Text, and Video** (`.mp4`, `.mov`, `.avi`, `.mkv`, `.webm` up to 100 MB) uploads, forensic gauges, claim breakdowns, and source citations.

---

## Machine Learning Models, Datasets & Verified Benchmarks

All models were trained and evaluated on `NVIDIA GeForce RTX 4060 Laptop GPU` (`8.59 GB VRAM`, PyTorch `2.14.1+cu126`, Transformers `5.17.0`).

| Model | Task / Modality | Architecture | Dataset(s) | Accuracy | Macro F1 | ROC-AUC | API Endpoint |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **FakeNewsNet Political Classifier** | News Credibility (Text) | `distilbert-base-uncased` (vs. XGBoost baseline) | FakeNewsNet + ISOT (`2,532` articles; `254` test) | **93.31%** | **93.31%** | — | `POST /api/ml/classify-news` |
| **FEVER Claim Verifier** | Claim NLI (Text) | `DeBERTa-v3 NLI` (`pretrained_nli_deberta_base`) | `pietrolesci/nli_fever` (FEVER v1.0 NLI) | **76.71%** | **76.74%** | — | `POST /api/ml/verify-claim` |
| **NewsCLIPpings Consistency** | Image–Text Overlap | Evidence-Trained `CLIP ViT-B/32` | `NewsCLIPpings` (`7,264` test pairs) | **84.39%** | **84.39%** | **92.52%** | `POST /api/ml/image-text-consistency` |
| **Video Authenticity (v3)** | Video Authenticity & Consistency | `Multisource Linear (v3)` (`StandardScaler + LogisticRegression`) + `MSR-VTT` Residual MLP | CivicBench, ComGenVid, RealOrFake, DeepFakeDetection (`3,100` clips; CivicBench JPEG test, `N=51`) | **82.35%** | **82.24%** | **90.84%** | `POST /api/ml/video-verify` |

---

### 1. Text News Credibility Classifier (`backend/models/fakenewsnet_classifier/`)
- **Datasets:** Combined **FakeNewsNet** (`BuzzFeed` + `PolitiFact`) and **ISOT Political News** (`2,532` balanced articles: `2,025` train / `253` val / `254` test), with wire-service datelines (`(Reuters)`, `(AP)`, `(AFP)`) stripped to eliminate publisher shortcut bias.
- **Selected Model (`DistilBERT`):** **93.31%** Accuracy, **93.31%** Macro Precision, **93.31%** Macro Recall, **93.31%** Macro F1.
- **Baselines (`val` / `test`):** XGBoost (`92.52%` test), Random Forest (`91.70%` val), Logistic Regression (`90.91%` val), Naive Bayes (`84.19%` val).
- **Test Confusion Matrix ($N = 254$):** `[[118, 9], [8, 119]]`.

### 2. Claim Verification NLI (`backend/models/fever_claim_verifier/`)
- **Dataset:** `pietrolesci/nli_fever` (FEVER v1.0 NLI: `SUPPORTS`, `REFUTES`, `NOT ENOUGH INFO`).
- **Model (`DeBERTa-v3 NLI`):** **76.71%** Test Accuracy, **76.74%** Macro F1 (`best_val_f1 = 78.42%` at Epoch 2).
- **Pipeline Integration:** Works alongside DuckDuckGo search, `trafilatura` extraction, `0.40 * TF-IDF + BM25Okapi` ranking, domain authority scoring, and negation/numeric-tolerance ($\pm 5\%$) stance verification.

### 3. Image–Text Overlap & Consistency (`backend/models/newsclippings_image_text/`)
- **Dataset:** `NewsCLIPpings` (`7,264` balanced test pairs: `3,632` `MATCHED`, `3,632` `MISMATCHED`).
- **Model:** Evidence-Trained `CLIP ViT-B/32` (`evidence_weight = 0.7`) achieving **84.39%** Accuracy, **84.39%** Macro F1, **92.52%** ROC-AUC, and **92.77%** PR-AUC (vs. **72.92%** baseline CLIP MLP without evidence).
- **Test Confusion Matrix ($N = 7,264$):** `[[3062, 570], [564, 3068]]`.

### 4. Video Authenticity & Consistency (`video_fake_news/` & `backend/app/services/video_forensics/video_analyzer.py`)
- **Training Datasets (`3,100` clips total):** Multi-source corpus combining **CivicBench**, **ComGenVid**, **RealOrFake**, and **DeepFakeDetection** (`1,987` train / `553` val / `540` test / `20` external test), plus **MSR-VTT** for video–text caption consistency (`video_text_consistency.pt` Residual MLP).
- **Feature Engineering (`video_fake_news/authenticity_features.py`):**
  - `compute_temporal_feature_vector` (**1,539-dim** temporal CLIP ViT-B/32 embeddings & frame-to-frame dynamics + half-clip temporal shift)
  - `authenticity_features` (**102-dim** spatial, frequency, and compression artifacts)
  - `face_forensics_features` (**11-dim** facial consistency cues)
- **Classifier:** `StandardScaler + LogisticRegression(C=0.01)` (`video_authenticity.pkl`), paired with middle-keyframe OCR (`ocr_engine.py`) so embedded broadcast banners/chyrons in videos are automatically extracted and fact-checked.
- **Reported Benchmark (CivicBench JPEG-degraded robustness test, $N = 51$):**
  - **Accuracy:** **82.35%** | **Macro F1:** **82.24%** | **Macro Precision:** **82.18%** | **Macro Recall / Balanced Acc:** **82.38%** | **ROC-AUC:** **90.84%**
  - **Confusion Matrix ($N = 51$):** `[[23, 5], [4, 19]]`
- **API & Pipeline Integration:** Exposed via `POST /api/ml/video-verify` and integrated into `POST /api/submissions` + `POST /api/submissions/{id}/analyze` (`pipeline.py`), returning `video_analysis` in `/report` and handling pure-video inputs gracefully (`NO_TEXT_FOUND`).

---

## End-to-End Evaluation & Confusion Matrices

![LokLens AI Confusion Matrices](overall_confusion_matrices.png)

Across **70 real end-to-end test cases** (`evaluation_50_e2e/` + `evaluation_20_e2e/`) executed against the live FastAPI backend:
- **20-Case Disjoint Real Suite (`evaluation_20_e2e/e2e_20_report.json`):** **20/20** completed without server errors; **14/20 (70.00%)** overall accuracy (**Text:** `80%`, **Image:** `100%`, **Video:** `80%`, **Image+Text:** `20%`).
- **Combined 70-Case Suite:** **37/49 (75.51%)** accuracy across all completed non-404 runs (**37/70 = 52.86%** raw including `21` initial SQLite commit-race `404`s from the 50-case run).
- **Broadcast News Video Demo (`evaluation_news_video_test/news_channel_g20_test.mp4`):** Verified live as `LIKELY_AUTHENTIC` (**97.76%** real probability) with `SUPPORTED` claim verification via keyframe OCR + web evidence retrieval.

---

## Digital Image Forensics & Calibration Rules

### 1. AI Generation & Manipulation Calibration (`ai_score_estimator.py`)
$$\text{AI Score} = (\text{Frequency} \times 0.50) + (\text{Noise} \times 0.25) + (\text{ELA} \times 0.25) + \text{EXIF Adjustment } (-0.10)$$

| Metric / Score Condition | Verdict Label | Interpretation |
| :--- | :--- | :--- |
| `Frequency > 0.80` & `ELA < 0.15` & `Noise < 0.15` | `UNKNOWN` (Infographic) | Guards text-heavy graphics/screenshots against false AI positives |
| `AI Score >= 0.75` | `LIKELY_AI_GENERATED` | Strong GAN/Diffusion spectral signatures |
| `AI Score >= 0.55` or (`AI Score >= 0.40` & `Frequency > 0.60`) | `POSSIBLY_AI_GENERATED` | Elevated synthetic spectral anomalies |
| `ELA >= 0.75` or `Copy-Move >= 0.60` | `LIKELY_MANIPULATED` | High confidence of splicing or clone-stamping |
| `ELA >= 0.60` or `Noise >= 0.60` or `Copy-Move >= 0.40` | `POSSIBLY_MANIPULATED` | Localized compression or sensor noise discrepancies |
| `AI, ELA, Noise, Copy-Move` all `< 0.20` | `LIKELY_AUTHENTIC` | Consistent sensor noise, $1/f^2$ spectrum, uniform JPEG |

### 2. Forensics, OCR & Source Authority Modules
- **ELA (`ela_analyzer.py`):** Resaves at `quality = 90`, normalizes $\sigma$ via $\text{clip}((\sigma - 10)/70, 0, 1)$.
- **Local Noise Variance (`noise_analyzer.py`):** $16 \times 16$ block variance over $|I - \text{medianBlur}_3(I)|$.
- **2D FFT (`frequency_analyzer.py`):** Radially averaged high-to-mid frequency energy ratio.
- **Copy-Move (`copy_move_detector.py`):** ORB ($N=1000$) keypoints with $d_{\text{spatial}} > 50\text{ px}$ and $d_{\text{Hamming}} < 30$.
- **Perceptual Hash (`phash_matcher.py`):** 64-bit DCT pHash ($D \le 10$ bits) to detect viral image recirculation.
- **Dual-Engine OCR (`ocr_engine.py`):** Layout classifier (`screenshot`, `document`, `dark_mode_screenshot`, `meme`, `news_graphic`, `general_image`), CLAHE/bilateral/sharpening/deskewing, Tesseract + PaddleOCR (`en`, `hi`).
- **Source Authority (`quality_scorer.py`):** `1.00` Gov/Edu $\rightarrow$ `0.95` Fact-Checkers $\rightarrow$ `0.85` Mainstream News $\rightarrow$ `0.55–0.60` Generic Web $\rightarrow$ `0.45` Social Media.

---

## Architecture & Tech Stack

```
User Input (Text / Image / Video / Image+Text)
   │
   ├──► [Text] ──► Claim Extraction + DuckDuckGo Retrieval + BM25/TF-IDF Ranking
   │                 ├──► DistilBERT (FakeNewsNet + ISOT) ──► News Credibility
   │                 └──► DeBERTa-v3 NLI (FEVER) + Evidence Classifier ──► Stance
   │
   ├──► [Image / Image+Text]
   │      ├──► Forensics (FFT + Noise + ELA + ORB Copy-Move + pHash + EXIF)
   │      ├──► Dual OCR (Tesseract + PaddleOCR, en/hi) ──► Text Pipeline
   │      └──► Evidence-Trained CLIP (NewsCLIPpings) ──► Image–Text Consistency
   │
   └──► [Video / Video+Text]
          ├──► Video Forensics (CLIP ViT-B/32 + Multisource Linear v3) ──► AI vs. Real
          ├──► Video–Text Consistency (MSR-VTT Residual MLP)
          └──► Middle-Keyframe OCR ──► Text Pipeline (or NO_TEXT_FOUND)
```

| Layer | Technologies |
| :--- | :--- |
| **Backend API** | FastAPI, Uvicorn, Python 3.11+, SQLAlchemy, `aiosqlite` |
| **Deep Learning & NLP** | PyTorch (`2.14.1+cu126`), Transformers (`5.17.0`), Datasets (`5.2.0`), `scikit-learn`, `xgboost`, `rank-bm25`, `spacy`, `nltk` |
| **Vision, Video & OCR** | `opencv-python-headless`, Pillow, NumPy, `imagehash`, `piexif`, `pytesseract`, `paddleocr` |
| **Web Retrieval** | `ddgs` (DuckDuckGo), `trafilatura`, `beautifulsoup4`, `httpx` |
| **Frontend UI** | React 19, TypeScript, Vite, Tailwind CSS, Lucide Icons |

---

## Quick Start

### 1. Setup Backend Environment
```powershell
cd backend
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Launch the Backend Server
```powershell
cd backend
$env:HF_HUB_OFFLINE="1"
$env:TRANSFORMERS_OFFLINE="1"
.\venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8001
```
Interactive Swagger API documentation: **http://127.0.0.1:8001/docs**

### 3. Launch the Frontend UI
```powershell
cd frontend
npm install
npm run dev
```
Open **http://localhost:5173** in your browser.

---

## License
Open-source under the **MIT License**. Designed for transparent, evidence-grounded verification of political claims, images, and videos.
