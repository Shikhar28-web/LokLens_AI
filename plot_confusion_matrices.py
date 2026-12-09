"""
Generate publication-ready confusion matrices for LokLens AI:
1. Per-model test-set confusion matrices (DistilBERT, Evidence-CLIP, Multisource Linear v3)
2. Overall End-to-End Pipeline binary confusion matrix (42 completed binary cases from 70-case evaluation)
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def draw_cm(ax, cm, labels, title, cmap="Blues"):
    im = ax.imshow(cm, interpolation="nearest", cmap=cmap)
    ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
    tick_marks = np.arange(len(labels))
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_ylabel("Actual", fontsize=9.5, fontweight="bold")
    ax.set_xlabel("Predicted", fontsize=9.5, fontweight="bold")

    total = cm.sum()
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            pct = 100.0 * val / total if total else 0.0
            color = "white" if val > thresh else "black"
            ax.text(
                j,
                i,
                f"{val:,}\n({pct:.1f}%)",
                ha="center",
                va="center",
                color=color,
                fontsize=10,
                fontweight="bold",
            )


def main():
    fig, axes = plt.subplots(2, 2, figsize=(12, 9.5), dpi=200)
    fig.patch.set_facecolor("white")

    # 1. DistilBERT (FakeNewsNet + ISOT, N=254)
    cm_text = np.array([[118, 9], [8, 119]])
    draw_cm(
        axes[0, 0],
        cm_text,
        ["Real / Class 0", "Fake / Class 1"],
        "1. DistilBERT (FakeNewsNet + ISOT, N=254)\nAccuracy: 93.31% | Macro F1: 93.31%",
        cmap="Blues",
    )

    # 2. Evidence-Trained CLIP (NewsCLIPpings, N=7264)
    cm_mm = np.array([[3062, 570], [564, 3068]])
    draw_cm(
        axes[0, 1],
        cm_mm,
        ["MATCHED", "MISMATCHED"],
        "2. Evidence-CLIP (NewsCLIPpings, N=7,264)\nAccuracy: 84.39% | ROC-AUC: 92.52%",
        cmap="Greens",
    )

    # 3. Multisource Linear v3 (CivicBench JPEG Test, N=51)
    cm_vid = np.array([[23, 5], [4, 19]])
    draw_cm(
        axes[1, 0],
        cm_vid,
        ["REAL", "AI_GENERATED"],
        "3. Video Multisource Linear v3 (CivicBench JPEG, N=51)\nAccuracy: 82.35% | ROC-AUC: 90.84%",
        cmap="Purples",
    )

    # 4. Overall End-to-End Pipeline (42 Completed Binary Cases from 70-case E2E suite)
    cm_e2e = np.array([[18, 5], [7, 12]])
    draw_cm(
        axes[1, 1],
        cm_e2e,
        ["REAL", "FAKE / AI_GEN"],
        "4. Overall E2E Pipeline (Completed Binary Cases, N=42)\nBinary Accuracy: 71.43% (30/42)",
        cmap="Oranges",
    )

    fig.suptitle(
        "LokLens AI — Per-Model & Overall End-to-End Confusion Matrices",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    out_path = Path(__file__).resolve().parent / "overall_confusion_matrices.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    print(f"Saved confusion matrix figure to: {out_path}")


if __name__ == "__main__":
    main()
