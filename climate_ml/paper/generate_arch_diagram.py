"""
Generate a system architecture diagram for the research paper.
Saves to paper/figures/pipeline_arch.png
"""
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np


def draw_architecture():
    fig, ax = plt.subplots(1, 1, figsize=(14, 8))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 9)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # Color palette
    colors = {
        "data": "#3498db",
        "preprocess": "#2ecc71",
        "feature": "#e67e22",
        "model": "#9b59b6",
        "eval": "#e74c3c",
        "output": "#1abc9c",
        "arrow": "#2c3e50",
    }

    def draw_box(x, y, w, h, text, color, fontsize=9, bold=False):
        """Draw a rounded box with centered text."""
        box = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.1",
            facecolor=color, edgecolor="#2c3e50",
            linewidth=1.5, alpha=0.85,
        )
        ax.add_patch(box)
        weight = "bold" if bold else "normal"
        ax.text(
            x + w / 2, y + h / 2, text,
            ha="center", va="center",
            fontsize=fontsize, fontweight=weight,
            color="white", wrap=True,
        )

    def draw_arrow(x1, y1, x2, y2):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(
                arrowstyle="-|>", color=colors["arrow"],
                lw=2, connectionstyle="arc3,rad=0",
            ),
        )

    # ── Title ──
    ax.text(7, 8.5, "Climate Change Prediction System — Pipeline Architecture",
            ha="center", va="center", fontsize=14, fontweight="bold",
            color="#2c3e50")

    # ── Row 1: Data Sources ──
    draw_box(0.5, 7, 2.5, 1, "Data Collection\n(Synthetic /\nNOAA / NASA)", colors["data"], bold=True)
    draw_box(4, 7, 2.5, 1, "Preprocessing\nZ-Norm · Noise\nRemoval · Imputation", colors["preprocess"], bold=True)
    draw_box(7.5, 7, 2.5, 1, "Feature Engineering\n72 Features\nLags · Indices", colors["feature"], bold=True)
    draw_box(11, 7, 2.5, 1, "Train/Test Split\n80/20 Temporal\n(No Leakage)", colors["preprocess"], bold=True)

    # Arrows Row 1
    draw_arrow(3, 7.5, 4, 7.5)
    draw_arrow(6.5, 7.5, 7.5, 7.5)
    draw_arrow(10, 7.5, 11, 7.5)

    # ── Row 2: Models ──
    model_y = 4.5
    draw_box(0.3, model_y, 2.5, 2, "Baseline Models\n─────────\nLinear Regression\nRandom Forest\nKNN\nDecision Tree", colors["model"], fontsize=8)
    draw_box(3.3, model_y, 2.5, 2, "Boosted Models\n─────────\nCatBoost\nXGBoost\nGradient\nBoosting", colors["model"], fontsize=8)
    draw_box(6.3, model_y, 2.5, 2, "Deep Learning\n─────────\nLSTM (Vanilla)\n1D-CNN\nSeq2Seq", colors["model"], fontsize=8)
    draw_box(9.3, model_y, 4.1, 2, "Advanced Models\n──────────────────\nVoting Ensemble (RF+CB+XGB)\nHybrid AI-Physics\n  ├─ Energy Balance (Physics)\n  └─ CatBoost (Residual ML)", colors["model"], fontsize=8)

    # Arrows from split to models
    draw_arrow(12.25, 7, 12.25, 6.7)
    ax.annotate(
        "", xy=(1.55, 6.5), xytext=(12.25, 6.7),
        arrowprops=dict(arrowstyle="-", color=colors["arrow"], lw=1.5),
    )
    for mx in [1.55, 4.55, 7.55, 11.35]:
        draw_arrow(mx, 6.7, mx, 6.5)

    # ── Row 3: Evaluation & Output ──
    draw_box(2, 2.5, 3.5, 1.2, "Evaluation\n──────────\nMSE · MAE · RMSE · R²\nResidual Analysis", colors["eval"], bold=True)
    draw_box(6.5, 2.5, 3.5, 1.2, "Visualization\n──────────\nTime Series · Box Plots\nHeatmaps · Anomalies", colors["output"], bold=True)
    draw_box(11, 2.5, 2.5, 1.2, "Dashboard\n──────────\nStreamlit\nGIS Maps", colors["output"], bold=True)

    # Arrows from models to eval
    for mx in [1.55, 4.55, 7.55, 11.35]:
        draw_arrow(mx, 4.5, mx, 4.2)
    ax.annotate(
        "", xy=(3.75, 3.7), xytext=(1.55, 4.2),
        arrowprops=dict(arrowstyle="-", color=colors["arrow"], lw=1.5),
    )
    ax.annotate(
        "", xy=(3.75, 3.7), xytext=(11.35, 4.2),
        arrowprops=dict(arrowstyle="-", color=colors["arrow"], lw=1.5),
    )
    draw_arrow(3.75, 3.9, 3.75, 3.7)
    draw_arrow(5.5, 3.1, 6.5, 3.1)
    draw_arrow(10, 3.1, 11, 3.1)

    # ── Row 4: Outputs ──
    draw_box(1, 0.8, 2.5, 1, "Saved Models\n(.joblib, .keras,\n.cbm)", "#34495e", fontsize=8)
    draw_box(4, 0.8, 2.5, 1, "Report\n(HTML + CSV)", "#34495e", fontsize=8)
    draw_box(7, 0.8, 2.5, 1, "Figures\n(19 PNG plots,\n300 DPI)", "#34495e", fontsize=8)
    draw_box(10, 0.8, 3.5, 1, "IEEE Paper\n(LaTeX + PDF)", "#34495e", fontsize=8)

    draw_arrow(3.75, 2.5, 2.25, 1.8)
    draw_arrow(3.75, 2.5, 5.25, 1.8)
    draw_arrow(8.25, 2.5, 8.25, 1.8)
    draw_arrow(12.25, 2.5, 11.75, 1.8)

    plt.tight_layout()
    plt.savefig("paper/figures/pipeline_arch.png", dpi=300, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close()
    print("Saved: paper/figures/pipeline_arch.png")


if __name__ == "__main__":
    draw_architecture()
