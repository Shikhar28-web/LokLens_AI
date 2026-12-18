# LokLens AI

**Multimodal Political Claim, Image, Video and Audio Verification Pipeline**

LokLens AI is an end-to-end investigative platform engineered to detect political misinformation, verify viral claims, and analyze image, video, and audio authenticity. LokLens AI combines trained classifiers, image and video forensics, multilingual OCR, audio deepfake detection, and live web retrieval to produce source-linked reports. Configured language-model services can assist claim extraction and summary writing, with fallbacks when unavailable.

The tables below associate each recorded metric with its evaluation dataset and model configuration.

---

## Key Capabilities

1. **Four-Modality Verification Pipeline**
   - **Text Claims & Articles:** Claim extraction, live retrieval, source-weighted TF-IDF/BM25/token-overlap ranking, DeBERTa NLI, and an XGBoost credibility indicator. A fine-tuned DistilBERT classifier is also available.
   - **Image Forensics & OCR:** Pixel/frequency forensics (2D FFT, Noise Variance, ELA, ORB Copy-Move, 64-bit pHash) paired with Tesseract + PaddleOCR (`en` + `hi`) and infographic/mixed-media guards.
   - **Image–Text Overlap:** CLIP ViT-B/32 with an expanded pair classifier detects caption mismatches. Supplying evidence activates the separately evaluated evidence-assisted classifier.
   - **Video Authenticity & Consistency:** `CLIP ViT-B/32` temporal + spatial/frequency/facial forensics (`Multisource Linear v3`), `MSR-VTT` Residual MLP video–text consistency, and middle-keyframe OCR claim extraction.
   - **Audio Authenticity:** Fusion v4 combines XLS-R speech features and a spectral CNN for standalone audio and video soundtracks.

2. **Social Media Intelligence & Discourse Monitoring**
   - Targeted search across **X (Twitter), Instagram, Reddit, and YouTube** alongside mainstream news and certified fact-checkers.
   - Synthesizes social media commentary separately from authoritative evidence.

3. **Interactive Intelligence Dashboard**
   - React 19 + TypeScript + Vite + Tailwind UI supporting **Text, Image, Image+Text, Audio, and Video** (audio/video files up to 100 MB) uploads, forensic gauges, claim breakdowns, and source citations.

---

## Machine Learning Models, Datasets & Verified Benchmarks

The following are saved component evaluations. Accuracy depends on the task, test source and configuration. The main pipeline currently selects the XGBoost text baseline and the expanded image-caption classifier when evidence is absent. Separate endpoints or experiments can use other saved models.

| Input / task | Algorithm or model | Training data | Evaluation | Accuracy |
| --- | --- | --- | --- | --- |
| Image authenticity | ELA, FFT, residual noise, ORB copy-move, EXIF and pHash rules | Engineered forensic rules | Dedicated branch-wide evaluation pending | — |
| Text credibility, main pipeline | TF-IDF + XGBoost | Project FakeNewsNet-related / ISOT political-news corpus | 254-article test | **92.52%** |
| Text credibility, transformer experiment | DistilBERT | Same recorded corpus | 254-article test | **93.31%** |
| Claim–evidence verification | DeBERTa NLI | FEVER NLI (`pietrolesci/nli_fever`) | Saved NLI test | **76.71%** |
| Image + text, pair-only path | CLIP ViT-B/32 + expanded pair classifier | NewsCLIPpings | 7,264 pairs | **75.04%** |
| Image + text, evidence-assisted experiment | CLIP features + histogram gradient boosting / baseline MLP blend | NewsCLIPpings with evidence features | 7,264 pairs | **84.39%** |
| Video authenticity | StandardScaler + logistic regression, multisource v3 | CivicBench, ComGenVid, RealOrFake, DeepFakeDetection | 540-clip combined test | **86.48%** |
| Video robustness | Same multisource v3 classifier | Same training mixture | 51-clip CivicBench JPEG test | **82.35%** |
| Video + text | CLIP features + residual MLP | MSR-VTT-derived matching/mismatching pairs | 450 pairs | **89.33%** |
| Audio | Fusion v4, XLS-R + spectral CNN | Political subsets of In-the-Wild, DeepVoice and SCDF | Unseen Warren Commission benchmark, 100 clips | **72.00%** |

The 72% audio result describes the Warren Commission test. A second external audio benchmark scored 51%, giving 61.5% combined accuracy across 200 clips. See the audio evaluation below. Component accuracies use different datasets and should be reported alongside their test conditions.

---

### 1. Text News Credibility Classifier (`backend/models/fakenewsnet_classifier/`)
- **Datasets:** Combined **FakeNewsNet** (`BuzzFeed` + `PolitiFact`) and **ISOT Political News** (`2,532` balanced articles: `2,025` train / `253` val / `254` test), with wire-service datelines (`(Reuters)`, `(AP)`, `(AFP)`) stripped to reduce publisher shortcut cues.
- **Transformer experiment (`DistilBERT`):** **93.31%** Accuracy, **93.31%** Macro Precision, **93.31%** Macro Recall, **93.31%** Macro F1.
- **Baselines (`val` / `test`):** XGBoost (`92.52%` test), Random Forest (`91.70%` val), Logistic Regression (`90.91%` val), Naive Bayes (`84.19%` val).
- **Pipeline selection:** The main submission pipeline requests `prefer="baseline"`, selecting the XGBoost path. A separate DistilBERT PolitiFact-held-out audit scored **75.88%**, illustrating source-transfer limitations.
- **DistilBERT Test Confusion Matrix ($N = 254$):** `[[118, 9], [8, 119]]`.

### 2. Claim Verification NLI (`backend/models/fever_claim_verifier/`)
- **Dataset:** `pietrolesci/nli_fever` (FEVER v1.0 NLI: `SUPPORTS`, `REFUTES`, `NOT ENOUGH INFO`).
- **Model (`DeBERTa-v3 NLI`):** **76.71%** Test Accuracy, **76.74%** Macro F1 (`best_val_f1 = 78.42%` at Epoch 2).
- **Pipeline Integration:** Works alongside DuckDuckGo search, `trafilatura` extraction, `authority_factor * (0.35 * TF-IDF + 0.35 * normalized_BM25 + 0.30 * token_overlap)` ranking, domain authority scoring, and negation/numeric-tolerance ($\pm 5\%$) stance verification.

### 3. Image–Text Overlap & Consistency (`backend/models/newsclippings_image_text/`)
- **Dataset:** `NewsCLIPpings` (`7,264` balanced test pairs: `3,632` `MATCHED`, `3,632` `MISMATCHED`).
- **Default pair-only configuration:** Expanded CLIP pair classifier, **75.04%** test accuracy (5,451/7,264), threshold **0.56**, macro F1 **0.7501**, ROC-AUC **0.8403**. The consistency inference module prefers this checkpoint when evidence is absent.
- **Evidence-assisted experiment:** Evidence-Trained `CLIP ViT-B/32` (`evidence_weight = 0.7`) achieving **84.39%** Accuracy, **84.39%** Macro F1, **92.52%** ROC-AUC, and **92.77%** PR-AUC (vs. **72.92%** baseline CLIP MLP without evidence).
- **Evidence-assisted Test Confusion Matrix ($N = 7,264$):** `[[3062, 570], [564, 3068]]`.

### 4. Video Authenticity & Consistency (`video_fake_news/` & `backend/app/services/video_forensics/video_analyzer.py`)
- **Training Datasets (`3,100` clips total):** Multi-source corpus combining **CivicBench**, **ComGenVid**, **RealOrFake**, and **DeepFakeDetection** (`1,987` train / `553` val / `540` test / `20` external test), plus **MSR-VTT** for video–text caption consistency (`video_text_consistency.pt` Residual MLP).
- **Feature Engineering (`video_fake_news/authenticity_features.py`):**
  - `compute_temporal_feature_vector` (**1,539-dim** temporal CLIP ViT-B/32 embeddings & frame-to-frame dynamics + half-clip temporal shift)
  - `authenticity_features` (**102-dim** spatial, frequency, and compression artifacts)
  - `face_forensics_features` (**11-dim** facial consistency cues)
- **Classifier:** `StandardScaler + LogisticRegression(C=0.01)` (`video_authenticity.pkl`), paired with middle-keyframe OCR (`ocr_engine.py`) so embedded broadcast banners/chyrons in videos are automatically extracted and fact-checked.
- **Combined test:** **86.48%** accuracy (467/540), balanced accuracy **86.49%**, ROC-AUC **0.9287**. Confusion matrix, real then generated, `[[240, 38], [35, 227]]`.
- **Video-caption consistency:** The integrated residual MLP scored **89.33%** on 450 MSR-VTT-derived test pairs. XGBoost scored **90.89%** in the comparison experiment.
- **Reported Benchmark (CivicBench JPEG-degraded robustness test, $N = 51$):**
  - **Accuracy:** **82.35%** | **Macro F1:** **82.24%** | **Macro Precision:** **82.18%** | **Macro Recall / Balanced Acc:** **82.38%** | **ROC-AUC:** **90.84%**
  - **Confusion Matrix ($N = 51$):** `[[23, 5], [4, 19]]`
- **API & Pipeline Integration:** Exposed via `POST /api/ml/video-verify` and integrated into `POST /api/submissions` + `POST /api/submissions/{id}/analyze` (`pipeline.py`), returning `video_analysis` in `/report` and handling pure-video inputs gracefully (`NO_TEXT_FOUND`).

---

### 5. Audio Authenticity (Fusion v4)

Use **Audio** for a standalone recording or upload a video to analyze its soundtrack. Supported audio extensions are WAV, MP3, M4A, AAC, FLAC, OGG and OPUS. The report contains `audio_analysis`, including the model, verdict, synthetic score, decision threshold, input type and processing status.

**Architecture and preprocessing**

- Mono audio at 16 kHz, limited to the first 120 seconds.
- Four-second windows with a two-second stride and an RMS energy gate of 0.003.
- XLS-R 300M encoder with a learned mixture of its final four hidden layers.
- Attention-weighted mean and standard-deviation pooling, producing 256 speech features.
- A two-stage spectral CNN over 64-bin log-mel features, producing 32 spectral features.
- A 288-feature fusion vector and a 64-unit classifier head with dropout 0.2.
- Trimmed-mean aggregation of window logits followed by temperature scaling.

**Training configuration**

V4 continues from an earlier fusion checkpoint. The v4 script uses five fine-tuning epochs, AdamW, learning rate `2.5e-5`, weight decay `0.01`, batch size 8, cosine scheduling and binary cross-entropy. The final six XLS-R layers and the custom fusion components are trainable. Augmentation includes gain changes, filtering, resampling, noise and reverberation. Validation selects the checkpoint and decision rule.

The saved deployment temperature is **1.84372**, and the synthetic decision threshold is **0.15849**. The output labels are `LIKELY_SYNTHETIC` and `LIKELY_GENUINE`. Recordings without usable audio return a processing status and explanatory message.

**External evaluation**

| Benchmark | Genuine / synthetic | Correct | Accuracy | Macro F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| Warren Commission, LJSpeech readings + published WaveFake counterparts | 50 / 50 | 72/100 | **72.00%** | 0.6997 | 0.9274 |
| Supreme Court excerpts + local SpeechT5 HiFi-GAN reconstructions | 50 / 50 | 51/100 | **51.00%** | 0.3552 | 0.7484 |
| Combined external clips | 100 / 100 | 123/200 | **61.50%** | — | — |

The Warren confusion matrix is `[[23, 27], [1, 49]]`, with actual and predicted classes ordered genuine then synthetic. It detects 49/50 synthetic clips and flags 27/50 genuine clips as synthetic.

Both sets were excluded from training and threshold selection. Exact file checks found zero matches against 14,892 prior manifest entries. Alternate encodings, related events and near-duplicate recordings require further overlap checks. The Warren set represents political-history narration from one original narrator. The court set measures neural reconstruction of existing speech.

Saved v4 within-corpus reports also list **91.71%** on 181 DeepVoice clips, **86.67%** on 30 SCDF clips, and **97.41%** on 1,315 usable additional-politician clips. These older subsets require an audit across ancestor checkpoints before asserting complete training-history independence.

**Video and audio behavior**

A video receives visual findings and a separate soundtrack verdict in the same report. A silent video can still receive its visual report. The integration presents per-modality findings, with joint audiovisual fusion remaining future work. Claim verification uses supplied text and OCR. Spoken-claim transcription remains a future extension. Audio evaluation currently covers English speech.

The local default checkpoint is `audi/runs/fusion_english_v4/detector.pt`. Configure `AUDIO_CHECKPOINT_PATH` if its location changes. Checkpoints and datasets must be provisioned locally. The audio directory excludes its data and run artifacts from Git.

## End-to-End Evaluation & Confusion Matrices

![LokLens AI Confusion Matrices](overall_confusion_matrices.png)

These historical suites predate audio integration. A fresh whole-system evaluation covering audio remains pending. Integration checks for the audio addition passed the frontend build and 12 backend smoke tests, with direct API checks for genuine audio, synthetic audio, video with sound and silent video. Live retrieval was unavailable during those integration checks.

Across **70 historical end-to-end test cases** (`evaluation_50_e2e/` + `evaluation_20_e2e/`) executed against the live FastAPI backend:
- **20-Case Disjoint Real Suite (`evaluation_20_e2e/e2e_20_report.json`):** **20/20** completed without server errors; **14/20 (70.00%)** overall accuracy (**Text:** `80%`, **Image:** `100%`, **Video:** `80%`, **Image+Text:** `20%`).
- **Combined 70-Case Suite:** **37/49 (75.51%)** accuracy across all completed non-404 runs (**37/70 = 52.86%** raw including `21` recorded `404` failures from the 50-case run).
- **Broadcast News Video Demo (`evaluation_news_video_test/news_channel_g20_test.mp4`):** Verified live as `LIKELY_AUTHENTIC` (**97.76%** real probability) with `SUPPORTED` claim verification via keyframe OCR + web evidence retrieval.

---

## Digital Image Forensics & Calibration Rules

### 1. AI Generation & Manipulation Calibration (`ai_score_estimator.py`)
The default score is `clip(0.50 * frequency + 0.25 * noise + 0.25 * ELA + EXIF adjustment, 0, 1)`. Mixed photo/text graphics use weights 0.25, 0.35 and 0.40 respectively. These are engineered rules. Standalone branch-wide accuracy remains to be measured.

| Metric / Score Condition | Verdict Label | Interpretation |
| :--- | :--- | :--- |
| `Frequency > 0.80` & `ELA < 0.15` & `Noise < 0.15` | `UNKNOWN` (Infographic) | Guards text-heavy graphics/screenshots against false AI positives |
| `AI Score >= 0.80` | `LIKELY_AI_GENERATED` | Strong GAN/Diffusion spectral signatures |
| `AI Score >= 0.60` | `POSSIBLY_AI_GENERATED` | Elevated synthetic spectral anomalies |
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
User Input (Text / Image / Video / Audio / Media + Text)
   │
   ├──► [Text] ──► Claim Extraction + DuckDuckGo Retrieval + BM25/TF-IDF Ranking
   │                 ├──► XGBoost baseline (DistilBERT also evaluated) ──► News Credibility
   │                 └──► DeBERTa-v3 NLI (FEVER) + Evidence Classifier ──► Stance
   │
   ├──► [Image / Image+Text]
   │      ├──► Forensics (FFT + Noise + ELA + ORB Copy-Move + pHash + EXIF)
   │      ├──► Dual OCR (Tesseract + PaddleOCR, en/hi) ──► Text Pipeline
   │      └──► CLIP pair classifier (optional evidence-assisted path) ──► Image–Text Consistency
   │
   ├──► [Standalone Audio] ──► Fusion v4 ──► Genuine / Synthetic score
   │
   └──► [Video / Video+Text]
          ├──► Video Forensics (CLIP ViT-B/32 + Multisource Linear v3) ──► AI vs. Real
          ├──► Video–Text Consistency (MSR-VTT Residual MLP)
          ├──► Soundtrack ──► Fusion v4 audio verdict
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
Interactive Swagger API documentation is available at **http://127.0.0.1:8001/docs**.

The offline flags require model assets to be provisioned before startup. Live evidence retrieval still needs network access. Optional summary/claim assistance uses the configured Ollama service or OpenAI API settings.

### 3. Launch the Frontend UI
```powershell
cd frontend
npm install
npm run dev
```
Open **http://localhost:5173** in your browser.

---

## License
Application source is provided under the **MIT License**. Datasets, pretrained weights and media retain their respective licenses. In particular, the audio research records noncommercial restrictions for In-the-Wild. Review source-specific terms when redistributing assets.

Designed for evidence-grounded verification of political claims, images, video and audio.
