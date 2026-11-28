# LokLens AI — ML Training Pipeline Documentation

## Overview

This document explains how to set up, train, and run the ML models for Text and Image verification in LokLens AI:
1. **FEVER Claim Verification**: Natural Language Inference (SUPPORTS, REFUTES, NOT ENOUGH INFO)
2. **FakeNewsNet News Classifier**: Article text & headline classification (FAKE, REAL)
3. **NewsCLIPpings Consistency**: Multimodal Image-Text consistency (MATCHED, MISMATCHED)

---

## Directory Structure

```
ml/
├── config/
│   └── datasets.yaml          ← Edit dataset paths here (never in code)
├── datasets/
│   ├── fever_loader.py        ← FEVER HuggingFace loader
│   ├── fakenewsnet_loader.py  ← FakeNewsNet loader
│   └── newsclippings_loader.py← NewsCLIPpings annotation + embedding loader
├── preprocessing/
│   ├── fever_preprocessor.py
│   ├── fakenewsnet_preprocessor.py
│   └── newsclippings_preprocessor.py
├── training/
│   ├── train_fever.py
│   ├── train_fakenewsnet.py
│   └── train_newsclippings.py
├── evaluation/
│   └── metrics.py             ← Shared evaluation utilities
└── inference/
    ├── fever_inference.py
    ├── fakenewsnet_inference.py
    ├── newsclippings_inference.py
    └── unified_router.py      ← Route inputs to text / image model(s)

models/
├── fever_claim_verifier/
├── fakenewsnet_classifier/
└── newsclippings_image_text/
```

---

## Setup

### 1. Install Additional Dependencies

```bash
cd d:\Projects\Political_lens\backend
.\venv\Scripts\pip.exe install -r requirements-ml.txt
```

### 2. Configure Dataset Paths

Edit `ml/config/datasets.yaml` if your dataset files are in non-default locations.
Never hardcode paths in training scripts.

---

## Dataset Setup

### 1. FEVER (`pietrolesci/nli_fever` — Automatic)

Downloads automatically from HuggingFace into `data/datasets/fever/` (`208,346` train / `19,998` val / `19,998` test).
`fever_preprocessor.py` maps `premise` (claim) and `hypothesis` (evidence) and aligns labels to `0 = SUPPORTS`, `1 = REFUTES`, `2 = NOT ENOUGH INFO`.

```bash
.\venv\Scripts\python.exe ml/datasets/fever_loader.py
```

### 2. FakeNewsNet + ISOT Political News (Local / Kaggle)

- **FakeNewsNet content CSVs** (`data/datasets/fakenewsnet/`): `BuzzFeed_{fake,real}_news_content.csv` and `PolitiFact_{fake,real}_news_content.csv`.
- **ISOT Political News** (`data/datasets/isot/`): `Fake.csv` (`politics`, `Government News`) and `True.csv` (`politicsNews`).
- `fakenewsnet_loader.py` merges, deduplicates conflicting titles, and balances classes (`2,532` total: `1,266` REAL / `1,266` FAKE).
- `fakenewsnet_preprocessor.py` strips wire-service datelines (`WASHINGTON (Reuters) -`, `BRUSSELS —`, `(AP)`, `(AFP)`) to eliminate publisher-tag shortcut bias.

### 3. NewsCLIPpings (`merged_balanced` — Semi-Automatic)

Option A (default — precomputed `openai/clip-vit-base-patch32` embeddings, `71,072` train / `7,024` val / `7,264` test):
```bash
# Clone repo and download annotations + precomputed embeddings
.\venv\Scripts\python.exe ml/training/train_newsclippings.py --setup --mode all
```
No raw images needed. The `--setup` flag clones the GitHub repo and runs `download.sh`.

Option B (raw images — requires VisualNews access):
1. Submit request at the [VisualNews GitHub](https://github.com/g-luo/news_clippings)
2. Extract downloaded files to `data/datasets/visual_news/`
3. Set `use_precomputed_embeddings: false` in `datasets.yaml`

---

## Training & Current Benchmarks

All training scripts support GPU automatically (RTX 4060 — CUDA 12.6, `bfloat16` mixed precision).

### FEVER Claim Verifier (`cross-encoder/nli-deberta-v3-small`)

- **Model showing `74.85%` accuracy**: Fine-tuned **`cross-encoder/nli-deberta-v3-small`** (`models/fever_claim_verifier/best_model/`, `model_type: "transformer"`). *(The TF-IDF + Logistic Regression baseline scored `29.54%`.)*
- **Current Test Metrics (9,999 pairs)**: Accuracy **`74.85%`**, Macro/Weighted F1 **`0.7484`**
- **Single Input Format (`POST /api/ml/verify-claim`)**:
  ```json
  {
    "claim": "The BJP won 240 seats in India's 2024 parliamentary election.",
    "evidence": "The Bharatiya Janata Party won 240 seats in India's 2024 Lok Sabha election."
  }
  ```

```bash
# Baseline only (TF-IDF + Logistic Regression)
.\venv\Scripts\python.exe ml/training/train_fever.py --mode baseline

# Transformer fine-tuning (cross-encoder/nli-deberta-v3-small, 18k stratified subset)
.\venv\Scripts\python.exe ml/training/train_fever.py --mode transformer

# Both
.\venv\Scripts\python.exe ml/training/train_fever.py --mode all
```

### FakeNewsNet Political Classifier (`distilbert-base-uncased` + `XGBoost`)

- **Current Test Metrics (254 unseen articles, dateline-stripped)**:
  - **DistilBERT (`transformer`)**: Accuracy **`93.31%`**, F1 **`0.9331`**, Confusion Matrix `[[118, 9], [8, 119]]`
  - **XGBoost (`baseline`)**: Accuracy **`92.52%`**, F1 **`0.9252`**, Confusion Matrix `[[119, 8], [11, 116]]`

```bash
# Traditional ML baselines (LR / NB / RF / XGBoost with TF-IDF + NER)
.\venv\Scripts\python.exe ml/training/train_fakenewsnet.py --mode baseline

# DistilBERT fine-tuning
.\venv\Scripts\python.exe ml/training/train_fakenewsnet.py --mode transformer

# Both
.\venv\Scripts\python.exe ml/training/train_fakenewsnet.py --mode all
```

### NewsCLIPpings image–caption consistency

The baseline uses 1,537 features from normalized CLIP image and text vectors, their signed difference, and their cosine similarity. Training retained 71,027 training pairs and 7,021 validation pairs after excluding overlaps in VisualNews IDs or identical embeddings across splits. The official test split contains 7,264 pairs, evenly divided between `MATCHED` and `MISMATCHED`.

| Model | Test accuracy | Macro F1 | ROC-AUC |
|---|---:|---:|---:|
| Logistic regression | 68.19% | 0.6811 | 0.7533 |
| Random forest | 65.65% | 0.6565 | 0.7187 |
| XGBoost | 69.38% | 0.6936 | 0.7774 |
| MLP used by the image–caption endpoint | 72.92% | 0.7292 | 0.8052 |
| Standalone evidence classifier | **84.39%** | **0.8439** | **0.9252** |

The standalone model extracts terms from archived caption-search URLs, reverse-image-search URLs, and recognized entities. A gradient-boosted classifier uses lexical overlap and CLIP similarities. Validation selected a blend of 70% evidence-model probability and 30% MLP probability, reaching **84.52% validation accuracy**. When evidence is missing, the prediction comes entirely from the saved MLP. The researchers provide the [archived evidence links and format](https://github.com/S-Abdelnabi/OoC-multi-modal-fc/tree/main/evidence_links).

#### Test the saved NewsCLIPpings model

Run from `D:\Projects\Political_lens\backend` in PowerShell. Use the project virtual environment with the ML dependencies and a cached `openai/clip-vit-base-patch32` encoder and processor. For a fresh checkout, supply these local benchmark files:

| Required input | Path relative to `backend` |
|---|---|
| Saved classifier and fallback weights | `models/newsclippings_image_text/evidence/{classifier.joblib,baseline_mlp.pt}` |
| Test annotations | `data/datasets/newsclippings/news_clippings/data/merged_balanced/test.json` |
| Precomputed image and caption vectors | `data/datasets/newsclippings/news_clippings/embeddings/clip_{image,text}_embeddings/clip_{image,text}_embeddings_test.pkl` (use the same modality in both places) |
| Archived evidence | `data/datasets/newsclippings/evidence_links/test.json` (upstream filename `links_test.json`) |

```powershell
$env:HF_HUB_OFFLINE = "1"
.\venv\Scripts\python.exe -m ml.evaluation.evaluate_newsclippings_evidence
```

The evaluator loads both saved components, recomputes all test predictions, and prints the metrics. The recorded run classified **6,130/7,264** correctly with **7,232/7,264** pairs containing usable evidence. Its confusion matrix was `[[3062, 570], [564, 3068]]` (actual rows, predicted columns, ordered `MATCHED`, `MISMATCHED`). The stored report is `models/newsclippings_image_text/evidence/results.json`.

For backend regression checks, run `.\venv\Scripts\python.exe -m pytest tests/unit/test_ml_pipeline.py -v`. This exercises the model endpoints and split-isolation checks. The standalone evaluation command above measures the 84.39% model directly.

#### Use search evidence in Swagger

Open `POST /api/ml/image-text-consistency` in Swagger and include an `evidence` object with your image path and caption. In each search result pair, put the image URL first and the page that publishes it second. Include independently identified image entities when available. The API reads terms from the supplied URLs and entity names.

```json
{
  "image_path": "test2.jpg",
  "caption": "Apollo 11 astronaut Buzz Aldrin stands on the Moon in a white spacesuit.",
  "evidence": {
    "links_inv_search": [
      [
        "https://images-assets.nasa.gov/image/as11-40-5903/as11-40-5903~orig.jpg",
        "https://commons.wikimedia.org/wiki/File:AS11-40-5903_-_Buzz_Aldrin_by_Neil_Armstrong_(full_frame).jpg"
      ]
    ],
    "entities": ["Buzz Aldrin", "Apollo 11", "Moon"]
  }
}
```

Replace `test2.jpg` with the path to your own Apollo 11 image if needed. Use `links_direct_search` for results from searching the caption. `model_type: "evidence"` confirms the trained evidence classifier ran. Requests without evidence or without usable evidence terms use `model_type: "mlp"` when the MLP loads successfully. The 84.39% result was measured using archived benchmark evidence.

#### Reproduce training

With train, validation, and test embeddings and the three archived evidence files (`train.json`, `val.json`, `test.json`) in place, run the following from `backend`. These commands **write new model artifacts**.

```powershell
.\venv\Scripts\python.exe -m ml.training.train_newsclippings --mode all
.\venv\Scripts\python.exe -m ml.training.train_newsclippings_evidence
```

---

## Inference

### Individual model inference

```python
from ml.inference.fever_inference import predict as fever_predict
result = fever_predict(claim="The moon landing happened in 1969.", evidence="Apollo 11 landed on the Moon on July 20, 1969.")
print(result)

from ml.inference.fakenewsnet_inference import predict as fnn_predict
result = fnn_predict(text="..article text..", title="Headline")
print(result)

from ml.inference.newsclippings_inference import predict as nc_predict
result = nc_predict(image_path="path/to/image.jpg", caption="Image caption text")
print(result)
```

### Unified router (recommended for integration)

```python
from ml.inference.unified_router import router

# Text analysis
result = router.analyze_text(text="...", title="...", claims=["claim1"], evidence_texts=["evidence1"])

# Image analysis
result = router.analyze_image(image_path="img.jpg", caption="caption text")
```

---

## Model Outputs

All inference functions return structured dicts. Confidence scores reflect the
**model's output distribution**, NOT the probability that a news claim is factually true.
Always combine ML outputs with evidence retrieval results before presenting verdicts.

---

## Reproducibility

All training uses `SEED=42`. GPU training results may vary slightly between runs due to
CUDA non-determinism. Set `CUBLAS_WORKSPACE_CONFIG=:4096:8` for full determinism at the
cost of some performance.

---

## Hardware Notes

- **GPU**: NVIDIA RTX 4060 Laptop (8 GB VRAM) — CUDA 12.6
- **Batch sizes** are tuned for 8 GB VRAM. If you see OOM errors, halve the batch size.
- **Transformer fine-tuning**: FEVER ~3h, FakeNewsNet ~1h (all with RTX 4060)
- **XGBoost** uses GPU acceleration (`device="cuda"`) automatically
- **Whisper** uses GPU for transcription when available

