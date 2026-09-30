from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "figure_candidates"
OUT.mkdir(parents=True, exist_ok=True)

PNG = OUT / "figure3_candidate_v2.png"
PDF = OUT / "figure3_candidate_v2.pdf"


def rounded_box(
    ax, x, y, w, h, edge, face,
    linewidth=2.0, radius=0.02, zorder=1
):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.008,rounding_size={radius}",
        linewidth=linewidth,
        edgecolor=edge,
        facecolor=face,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def arrow(ax, x1, y1, x2, y2, lw=2.4):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>",
            mutation_scale=15,
            linewidth=lw,
            color="black",
            zorder=10,
        )
    )


fig, ax = plt.subplots(figsize=(16, 9))
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")


# ============================================================
# LOOP 1 — LOSO
# ============================================================

rounded_box(
    ax, 0.025, 0.06, 0.95, 0.87,
    edge="#1565C0",
    face="#E3F2FD",
    linewidth=2.2,
)

ax.text(
    0.06, 0.90,
    "Loop 1: LOSO Cross-Validation (Each Held-out State)",
    fontsize=17,
    fontweight="bold",
    color="#1565C0",
)


# ============================================================
# LOOP 2 — MULTI-SEED
# ============================================================

rounded_box(
    ax, 0.205, 0.095, 0.66, 0.77,
    edge="#2E7D32",
    face="#E8F5E9",
    linewidth=2.2,
)

ax.text(
    0.245, 0.835,
    "Loop 2: Multi-seed Repetition",
    fontsize=17,
    fontweight="bold",
    color="#2E7D32",
)


# ============================================================
# LOOP 3 — ARCHITECTURE
# ============================================================

rounded_box(
    ax, 0.345, 0.15, 0.46, 0.63,
    edge="#7B1FA2",
    face="#F3E5F5",
    linewidth=2.2,
)

ax.text(
    0.385, 0.745,
    "Loop 3: CNN Architecture",
    fontsize=17,
    fontweight="bold",
    color="#6A1B9A",
)


# ============================================================
# LOOP 4 — TRAINING
# ============================================================

rounded_box(
    ax, 0.455, 0.205, 0.295, 0.49,
    edge="#EF6C00",
    face="#FFF3E0",
    linewidth=2.2,
)

ax.text(
    0.6025, 0.655,
    "Loop 4: Training & Model Selection",
    ha="center",
    va="center",
    fontsize=13.5,
    fontweight="bold",
    color="#E65100",
)


# ============================================================
# LEFT — LOSO DEFINITION
# ============================================================

rounded_box(
    ax, 0.055, 0.36, 0.125, 0.19,
    edge="#90CAF9",
    face="white",
    linewidth=1.5,
)

ax.text(
    0.1175, 0.505,
    "States:\nNSW · Tas · Vic · WA",
    ha="center",
    va="center",
    fontsize=11.2,
    color="#0D47A1",
)

ax.text(
    0.1175, 0.425,
    "Test:\nheld-out state",
    ha="center",
    va="center",
    fontsize=10.8,
    color="#0D47A1",
)

ax.text(
    0.1175, 0.375,
    "Train/validation:\nremaining 3 states",
    ha="center",
    va="center",
    fontsize=10.4,
    color="#0D47A1",
)

arrow(ax, 0.19, 0.455, 0.225, 0.455)


# ============================================================
# SEEDS
# ============================================================

rounded_box(
    ax, 0.245, 0.405, 0.065, 0.105,
    edge="#A5D6A7",
    face="white",
    linewidth=1.5,
)

ax.text(
    0.2775, 0.457,
    "Seeds\n42\n123\n2025",
    ha="center",
    va="center",
    fontsize=11.0,
    color="#1B5E20",
)

arrow(ax, 0.32, 0.455, 0.355, 0.455)


# ============================================================
# MODELS
# ============================================================

rounded_box(
    ax, 0.355, 0.415, 0.075, 0.085,
    edge="#CE93D8",
    face="white",
    linewidth=1.5,
)

ax.text(
    0.3925, 0.4575,
    "Models\nResNet50\nEfficientNet-B0",
    ha="center",
    va="center",
    fontsize=9.3,
    color="#4A148C",
    linespacing=1.05,
)

arrow(ax, 0.44, 0.455, 0.47, 0.455)


# ============================================================
# TRAINING DETAILS
# ============================================================

rounded_box(
    ax, 0.515, 0.575, 0.175, 0.043,
    edge="#9E9E9E",
    face="white",
    linewidth=1.3,
)

ax.text(
    0.6025, 0.5965,
    "Maximum: 50 epochs",
    ha="center",
    va="center",
    fontsize=11.2,
    fontweight="bold",
)

arrow(ax, 0.6025, 0.570, 0.6025, 0.535)

rounded_box(
    ax, 0.505, 0.465, 0.195, 0.058,
    edge="#9E9E9E",
    face="white",
    linewidth=1.3,
)

ax.text(
    0.6025, 0.494,
    "Train: log-space MSE\nValidate: WRMSLE",
    ha="center",
    va="center",
    fontsize=10.6,
    linespacing=1.05,
)

arrow(ax, 0.6025, 0.455, 0.6025, 0.425)


rounded_box(
    ax, 0.505, 0.355, 0.195, 0.055,
    edge="#FFB74D",
    face="#FFF8E1",
    linewidth=1.5,
)

ax.text(
    0.6025, 0.3825,
    "Validation WRMSLE improved?",
    ha="center",
    va="center",
    fontsize=10.4,
    fontweight="bold",
)


# Best checkpoint branch
ax.text(
    0.488, 0.322,
    "YES",
    fontsize=10.5,
    fontweight="bold",
    color="#2E7D32",
)

rounded_box(
    ax, 0.47, 0.255, 0.12, 0.055,
    edge="#43A047",
    face="#E8F5E9",
    linewidth=1.4,
)

ax.text(
    0.53, 0.282,
    "Save best\ncheckpoint",
    ha="center",
    va="center",
    fontsize=10.5,
    fontweight="bold",
    color="#1B5E20",
)

arrow(ax, 0.565, 0.345, 0.535, 0.315, lw=1.8)


# No-improvement branch
ax.text(
    0.69, 0.322,
    "NO",
    fontsize=10.5,
    fontweight="bold",
    color="#C62828",
)

rounded_box(
    ax, 0.615, 0.255, 0.115, 0.055,
    edge="#EF6C00",
    face="#FFF3E0",
    linewidth=1.4,
)

ax.text(
    0.6725, 0.282,
    "Patience +1",
    ha="center",
    va="center",
    fontsize=10.5,
)

arrow(ax, 0.640, 0.345, 0.670, 0.315, lw=1.8)

ax.text(
    0.6025, 0.218,
    "Stop after 5 consecutive epochs without improvement;\n"
    "restore the best validation-WRMSLE checkpoint",
    ha="center",
    va="center",
    fontsize=7.8,
    color="#BF360C",
    linespacing=1.05,
)


# ============================================================
# TEST EVALUATION
# ============================================================

rounded_box(
    ax, 0.835, 0.37, 0.12, 0.17,
    edge="#388E3C",
    face="#C8E6C9",
    linewidth=1.5,
)

ax.text(
    0.895, 0.49,
    "Evaluate restored\nbest checkpoint",
    ha="center",
    va="center",
    fontsize=11,
    fontweight="bold",
)

ax.text(
    0.895, 0.425,
    "Held-out state",
    ha="center",
    va="center",
    fontsize=11,
)

ax.text(
    0.895, 0.385,
    "WRMSLE · MAE\nRMSE · R²",
    ha="center",
    va="center",
    fontsize=10.5,
    fontweight="bold",
)

arrow(ax, 0.75, 0.455, 0.835, 0.455)


# ============================================================
# TOTAL
# ============================================================

rounded_box(
    ax, 0.355, 0.100, 0.44, 0.050,
    edge="#78909C",
    face="#ECEFF1",
    linewidth=1.2,
)

ax.text(
    0.575, 0.125,
    "4 held-out states × 3 seeds × 2 CNN architectures = 24 experiments",
    ha="center",
    va="center",
    fontsize=9.4,
    fontweight="bold",
    color="#263238",
)


fig.savefig(PNG, dpi=300, bbox_inches="tight")
fig.savefig(PDF, bbox_inches="tight")
plt.close(fig)

print("Figure 3 candidate generated:")
print(PNG)
print(PDF)