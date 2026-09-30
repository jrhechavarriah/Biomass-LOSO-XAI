from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "figure_candidates"
OUT.mkdir(parents=True, exist_ok=True)

PNG = OUT / "graphical_abstract_candidate_v2.png"
PDF = OUT / "graphical_abstract_candidate_v2.pdf"


def box(ax, x, y, w, h, edge, face, radius=0.025, lw=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.008,rounding_size={radius}",
        linewidth=lw,
        edgecolor=edge,
        facecolor=face,
    )
    ax.add_patch(p)
    return p


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>",
            mutation_scale=22,
            linewidth=2.5,
            color="#455A64",
        )
    )


fig, ax = plt.subplots(figsize=(16, 9))
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")


# ============================================================
# HEADER
# ============================================================

ax.text(
    0.5, 0.945,
    "Multi-seed LOSO + XAI for Reliable Pasture Biomass Estimation",
    ha="center",
    va="center",
    fontsize=20,
    fontweight="bold",
    color="#17324D",
)

ax.text(
    0.5, 0.895,
    "Does predictive performance survive geographical domain shift?",
    ha="center",
    va="center",
    fontsize=12.5,
    color="#546E7A",
)


# ============================================================
# PANEL 1 — DATA
# ============================================================

box(
    ax, 0.035, 0.32, 0.20, 0.48,
    "#1565C0", "#E3F2FD"
)

ax.text(
    0.135, 0.75,
    "SPATIAL DATA",
    ha="center",
    fontsize=13.5,
    fontweight="bold",
    color="#0D47A1",
)

# stylized UAV image
box(
    ax, 0.07, 0.59, 0.13, 0.10,
    "#90CAF9", "#BBDEFB",
    radius=0.012, lw=1.3,
)

# simple field strips
for i in range(5):
    ax.plot(
        [0.075, 0.195],
        [0.605 + i * 0.016, 0.625 + i * 0.012],
        linewidth=3,
        alpha=0.65,
    )

ax.text(
    0.135, 0.54,
    "CSIRO Image2Biomass",
    ha="center",
    fontsize=12,
    fontweight="bold",
)

ax.text(
    0.135, 0.485,
    "357 unique UAV images",
    ha="center",
    fontsize=12,
)

ax.text(
    0.135, 0.425,
    "4 geographical domains",
    ha="center",
    fontsize=11.5,
)

ax.text(
    0.135, 0.385,
    "NSW  ·  Tas  ·  Vic  ·  WA",
    ha="center",
    fontsize=11.5,
    fontweight="bold",
    color="#1565C0",
)

ax.text(
    0.135, 0.345,
    "RGB imagery + metadata",
    ha="center",
    fontsize=10.5,
    color="#1565C0",
    fontweight="bold",
)


# ============================================================
# PANEL 2 — STRESS TEST
# ============================================================

box(
    ax, 0.275, 0.32, 0.22, 0.48,
    "#2E7D32", "#E8F5E9"
)

ax.text(
    0.385, 0.755,
    "GEOGRAPHIC\nSTRESS TEST",
    ha="center",
    va="center",
    fontsize=12.5,
    fontweight="bold",
    color="#1B5E20",
    linespacing=0.95,
)

# four state nodes
state_x = [0.315, 0.36, 0.41, 0.455]

for x, state in zip(
    state_x,
    ["NSW", "Tas", "Vic", "WA"],
):
    ax.add_patch(
        Circle(
            (x, 0.65),
            0.027,
            facecolor="white",
            edgecolor="#43A047",
            linewidth=1.5,
        )
    )
    ax.text(
        x, 0.65,
        state,
        ha="center",
        va="center",
        fontsize=9,
        fontweight="bold",
        color="#1B5E20",
    )

ax.text(
     0.385, 0.575,
    "Hold one state out",
    ha="center",
    fontsize=11.5,
    fontweight="bold",
)

ax.text(
    0.385, 0.475,
    "4 held-out states\n"
    "× 3 random seeds\n"
    "× 2 CNN architectures",
    ha="center",
    va="center",
    fontsize=10.8,
    linespacing=1.25,
)

ax.text(
    0.385, 0.385,
    "ResNet50  ·  EfficientNet-B0",
    ha="center",
    fontsize=9.8,
)

ax.text(
    0.385, 0.345,
    "24 LOSO experiments",
    ha="center",
    fontsize=11.5,
    fontweight="bold",
    color="#1B5E20",
)


# ============================================================
# PANEL 3 — EVIDENCE
# ============================================================

box(
    ax, 0.535, 0.32, 0.20, 0.48,
    "#EF6C00", "#FFF3E0"
)

ax.text(
    0.635, 0.75,
    "ROBUST EVIDENCE",
    ha="center",
    fontsize=13.0,
    fontweight="bold",
    color="#E65100",
)

ax.text(
    0.635, 0.695,
    "CNN",
    ha="center",
    va="center",
    fontsize=13,
    fontweight="bold",
)

ax.text(
    0.635, 0.640,
    "VS",
    ha="center",
    va="center",
    fontsize=10.5,
)

ax.text(
    0.635, 0.575,
    "Random Forest\nmetadata baseline",
    ha="center",
    va="center",
    fontsize=11.5,
    fontweight="bold",
    linespacing=1.05,
)

ax.plot(
    [0.575, 0.695],
    [0.525, 0.525],
    linewidth=1.5,
    color="#B0BEC5",
)

ax.text(
    0.635, 0.475,
    "WRMSLE · MAE · RMSE · R²",
    ha="center",
    fontsize=10.5,
)

ax.text(
    0.635, 0.415,
    "Run-level bootstrap\n95% confidence intervals",
    ha="center",
    fontsize=10.5,
)

ax.text(
    0.635, 0.345,
    "Performance varies\nacross unseen domains",
    ha="center",
    fontsize=11.5,
    fontweight="bold",
    color="#E65100",
)


# ============================================================
# PANEL 4 — XAI
# ============================================================

box(
    ax, 0.775, 0.32, 0.19, 0.48,
    "#7B1FA2", "#F3E5F5"
)

ax.text(
    0.87, 0.75,
    "XAI AUDIT",
    ha="center",
    fontsize=13.5,
    fontweight="bold",
    color="#6A1B9A",
)

# stylized RGB -> heatmap
box(
    ax, 0.80, 0.61, 0.055, 0.07,
    "#B39DDB", "white",
    radius=0.008, lw=1.2,
)

ax.text(
    0.8275, 0.645,
    "RGB",
    ha="center",
    va="center",
    fontsize=9,
)

arrow(ax, 0.857, 0.645, 0.882, 0.645)

box(
    ax, 0.885, 0.61, 0.055, 0.07,
    "#AB47BC", "#E1BEE7",
    radius=0.008, lw=1.2,
)

ax.text(
    0.9125, 0.645,
    "CAM",
    ha="center",
    va="center",
    fontsize=9,
    fontweight="bold",
    color="#4A148C",
)

ax.text(
    0.87, 0.555,
    "ResNet50 · seed 42",
    ha="center",
    fontsize=10.5,
)

ax.text(
    0.87, 0.505,
    "Dry_Total_g",
    ha="center",
    fontsize=10.5,
    fontweight="bold",
)

ax.text(
    0.87, 0.445,
    "4 states ×\n"
    "(5 lowest-error +\n"
    "5 highest-error cases)",
    ha="center",
    va="center",
    fontsize=10.5,
)

ax.text(
    0.87, 0.355,
    "40 Grad-CAM maps",
    ha="center",
    fontsize=12,
    fontweight="bold",
    color="#6A1B9A",
)


# ============================================================
# FLOW ARROWS
# ============================================================

arrow(ax, 0.237, 0.56, 0.27, 0.56)
arrow(ax, 0.497, 0.56, 0.53, 0.56)
arrow(ax, 0.737, 0.56, 0.77, 0.56)


# ============================================================
# TAKE-HOME MESSAGE
# ============================================================

box(
    ax, 0.055, 0.075, 0.89, 0.155,
    "#546E7A", "#ECEFF1",
    radius=0.018, lw=1.3,
)

ax.text(
    0.085, 0.195,
    "TAKE-HOME MESSAGE",
    fontsize=10.5,
    fontweight="bold",
    color="#37474F",
)

ax.text(
    0.5, 0.155,
    "Conventional validation can overestimate deployment reliability when\n"
    "geographical generalization is not tested explicitly.",
    ha="center",
    va="center",
    fontsize=11.8,
    fontweight="bold",
    color="#263238",
    linespacing=1.25,
)

ax.text(
    0.5, 0.105,
    "LOSO + competitive baseline + XAI provide complementary evidence "
    "for deployment-oriented evaluation.",
    ha="center",
    va="center",
    fontsize=10.3,
    color="#455A64",
)

fig.savefig(PNG, dpi=300, bbox_inches="tight")
fig.savefig(PDF, bbox_inches="tight")
plt.close(fig)

print("Graphical Abstract candidate generated:")
print(PNG)
print(PDF)