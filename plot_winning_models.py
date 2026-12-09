import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

# 1. Load real metrics directly from your saved winning model result files
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "backend" / "models"
VIDEO_RESULTS = BASE_DIR / "video_fake_news" / "models" / "multisource_v3_results.json"

with open(MODELS_DIR / "fever_claim_verifier" / "all_results.json", "r", encoding="utf-8") as f:
    fever_data = json.load(f)["transformer"]

with open(MODELS_DIR / "fakenewsnet_classifier" / "all_results.json", "r", encoding="utf-8") as f:
    fnn_data = json.load(f)["transformer"]

with open(MODELS_DIR / "newsclippings_image_text" / "evidence" / "results.json", "r", encoding="utf-8") as f:
    nc_data = json.load(f)

with open(VIDEO_RESULTS, "r", encoding="utf-8") as f:
    vid_data = json.load(f)["jpeg_test_by_dataset"]["CivicBench"]

# Compute exact Video Macro Precision, Recall, and F1 from its saved confusion matrix [[TN, FP], [FN, TP]]
tn, fp = vid_data["confusion_matrix_real_then_generated"][0]
fn, tp = vid_data["confusion_matrix_real_then_generated"][1]
vid_prec_real = tn / (tn + fn)
vid_rec_real = tn / (tn + fp)
vid_f1_real = 2 * tn / (2 * tn + fp + fn)
vid_prec_fake = tp / (tp + fp)
vid_rec_fake = tp / (tp + fn)
vid_f1_fake = 2 * tp / (2 * tp + fp + fn)
vid_macro_prec = ((vid_prec_real + vid_prec_fake) / 2) * 100
vid_macro_rec = ((vid_rec_real + vid_rec_fake) / 2) * 100
vid_macro_f1 = ((vid_f1_real + vid_f1_fake) / 2) * 100

# 2. Prepare metrics for all 4 winning models
models = [
    "A: FEVER\n(DeBERTa-v3 NLI)",
    "B: FakeNewsNet + ISOT\n(DistilBERT)",
    "C: NewsCLIPpings\n(Evidence CLIP)",
    "D: Video Authenticity\n(Multisource v3)",
]

accuracy = [
    fever_data["test_accuracy"] * 100,
    fnn_data["test_accuracy"] * 100,
    nc_data["accuracy"] * 100,
    vid_data["accuracy"] * 100,
]

f1_score = [
    fever_data["test_f1_macro"] * 100,
    fnn_data["test_f1_macro"] * 100,
    nc_data["f1_macro"] * 100,
    vid_macro_f1,
]

# Print full metric breakdown to console
print("\n=== All 4 Production Models — Full Metrics ===")
print(f"A (FEVER DeBERTa-v3):      Acc={accuracy[0]:.2f}% | Macro-F1={f1_score[0]:.2f}%")
print(f"B (FakeNewsNet DistilBERT):Acc={accuracy[1]:.2f}% | Prec={fnn_data['test_precision']*100:.2f}% | Rec={fnn_data['test_recall']*100:.2f}% | Macro-F1={f1_score[1]:.2f}%")
print(f"C (NewsCLIPpings CLIP):    Acc={accuracy[2]:.2f}% | Prec={nc_data['precision_macro']*100:.2f}% | Rec={nc_data['recall_macro']*100:.2f}% | Macro-F1={f1_score[2]:.2f}% | ROC-AUC={nc_data['roc_auc']*100:.2f}%")
print(f"D (Video Multisource v3):  Acc={accuracy[3]:.2f}% | Prec={vid_macro_prec:.2f}% | Rec={vid_macro_rec:.2f}% | Macro-F1={f1_score[3]:.2f}% | ROC-AUC={vid_data['roc_auc']*100:.2f}%")

# 3. Grouped bar chart sized cleanly for laptop display
x = np.arange(len(models))
width = 0.34

fig, ax = plt.subplots(figsize=(9.2, 5.0), dpi=100)

bars1 = ax.bar(x - width / 2, accuracy, width, label="Accuracy (%)", color="#2563EB", edgecolor="black", linewidth=0.6)
bars2 = ax.bar(x + width / 2, f1_score, width, label="Macro F1-Score (%)", color="#10B981", edgecolor="black", linewidth=0.6)

ax.set_title("LokLens AI — Accuracy & Macro F1-Score of All 4 Production Models", fontsize=12.5, fontweight="bold", pad=12)
ax.set_ylabel("Score (%)", fontsize=10.5, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels(models, fontsize=9.5, fontweight="bold")
ax.set_ylim(0, 112)
ax.grid(axis="y", linestyle="--", alpha=0.45)
ax.set_axisbelow(True)
ax.legend(frameon=True, fontsize=9.5, loc="upper left")

for bar in bars1:
    h = bar.get_height()
    ax.annotate(
        f"{h:.2f}%",
        xy=(bar.get_x() + bar.get_width() / 2, h),
        xytext=(0, 4),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=9,
        fontweight="bold",
    )

for bar in bars2:
    h = bar.get_height()
    ax.annotate(
        f"{h:.2f}%",
        xy=(bar.get_x() + bar.get_width() / 2, h),
        xytext=(0, 4),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=9,
        fontweight="bold",
    )

output_path = BASE_DIR / "winning_4_models_accuracy_f1.png"
plt.tight_layout()
plt.savefig(output_path, dpi=300, bbox_inches="tight")
plt.show()
print(f"\nSaved graph to {output_path}")
