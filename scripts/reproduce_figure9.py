"""Reproduce final-paper Figure 9 from the frozen historical Grad-CAM artifact."""

from pathlib import Path
import hashlib

import matplotlib as mpl
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import pandas as pd


SUMMARY = Path("artifacts/xai_historical_summary.csv")
GRADCAM = Path(
    "artifacts/xai_gradcam_historical/"
    "WA/worst_error/"
    "resnet50_seed42_fold_WA_worst_error_ID1139918758_Dry_Total_g.png"
)
OUTPUT_DIR = Path("outputs/paper_reproduction")

EXPECTED_IMAGE_ID = "ID1139918758.jpg"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    df = pd.read_csv(SUMMARY)

    row = df[
        (df["model"] == "resnet50")
        & (df["seed"] == 42)
        & (df["fold_state"] == "WA")
        & (df["xai_group"] == "worst_error")
        & (df["image_id"] == EXPECTED_IMAGE_ID)
        & (df["target_name"] == "Dry_Total_g")
    ]

    if len(row) != 1:
        raise RuntimeError(
            f"Expected exactly one historical Figure 9 record; found {len(row)}"
        )

    if not GRADCAM.exists():
        raise FileNotFoundError(GRADCAM)

    r = row.iloc[0]

    # Historical Figure 9 identity assertion.
    if r["image_id"] != EXPECTED_IMAGE_ID:
        raise RuntimeError("Unexpected Figure 9 image ID")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    audit = pd.DataFrame(
        [{
            "model": r["model"],
            "seed": int(r["seed"]),
            "fold_state": r["fold_state"],
            "xai_group": r["xai_group"],
            "image_id": r["image_id"],
            "target_name": r["target_name"],
            "true_Dry_Total_g": r["true_Dry_Total_g"],
            "pred_Dry_Total_g": r["pred_Dry_Total_g"],
            "abs_error_Dry_Total_g": r["abs_error_Dry_Total_g"],
            "vegetation_attention_ratio": r["vegetation_attention_ratio"],
            "gradcam_path": GRADCAM.as_posix(),
            "gradcam_sha256": sha256(GRADCAM),
        }]
    )

    audit_path = OUTPUT_DIR / "figure9_wa_shortcut_learning.csv"
    audit.to_csv(audit_path, index=False)

    # Exact historical rendering parameters from notebook Cell 50.
    img = mpimg.imread(GRADCAM)

    fig, ax = plt.subplots(
        figsize=(8, 4.5),
        dpi=300,
    )

    ax.imshow(img)
    ax.axis("off")

    norm = mpl.colors.Normalize(vmin=0, vmax=1)
    cmap = mpl.cm.jet

    sm = mpl.cm.ScalarMappable(
        cmap=cmap,
        norm=norm,
    )
    sm.set_array([])

    cbar = fig.colorbar(
        sm,
        ax=ax,
        fraction=0.035,
        pad=0.02,
        shrink=0.75,
    )

    cbar.set_label(
        "Normalized Attention",
        fontsize=10,
    )
    cbar.ax.tick_params(labelsize=9)

    plt.tight_layout()

    png_path = (
        OUTPUT_DIR /
        "figure9_wa_shortcut_learning_gradcam_scale.png"
    )

    plt.savefig(
        png_path,
        dpi=600,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("FIGURE 9 HISTORICAL XAI AUDIT")
    print("=" * 100)
    print(audit.to_string(index=False))
    print()
    print("Historical case assertion: PASS")
    print("Frozen Grad-CAM artifact: PASS")
    print("Grad-CAM SHA256:", sha256(GRADCAM))
    print("Figure:", png_path)
    print("Data  :", audit_path)


if __name__ == "__main__":
    main()