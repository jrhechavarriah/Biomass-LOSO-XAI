"""Reproduce final-paper Figure 8 from frozen historical Grad-CAM artifacts."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import pandas as pd


SUMMARY = Path("artifacts/xai_historical_summary.csv")
GRADCAM_DIR = Path("artifacts/xai_gradcam_historical")
OUTPUT_DIR = Path("outputs/paper_reproduction")

STATE_ORDER = ["NSW", "Tas", "Vic", "WA"]

EXPECTED_IDS = {
    "NSW": "ID384648061.jpg",
    "Tas": "ID158170916.jpg",
    "Vic": "ID1675365449.jpg",
    "WA": "ID681680726.jpg",
}


def gradcam_path(row):
    stem_id = Path(row["image_id"]).stem
    filename = (
        f"resnet50_seed42_fold_{row['fold_state']}_"
        f"worst_error_{stem_id}_Dry_Total_g.png"
    )
    return (
        GRADCAM_DIR
        / row["fold_state"]
        / "worst_error"
        / filename
    )


def main():
    df = pd.read_csv(SUMMARY)

    required = {
        "model",
        "seed",
        "fold_state",
        "xai_group",
        "image_id",
        "target_name",
        "true_Dry_Total_g",
        "pred_Dry_Total_g",
        "abs_error_Dry_Total_g",
        "vegetation_attention_ratio",
    }

    missing = required - set(df.columns)
    if missing:
        raise RuntimeError(f"Missing columns: {sorted(missing)}")

    df = df[
        (df["model"] == "resnet50")
        & (df["seed"] == 42)
        & (df["target_name"] == "Dry_Total_g")
        & (df["xai_group"] == "worst_error")
    ].copy()

    worst_cases = (
        df.sort_values(
            ["fold_state", "abs_error_Dry_Total_g"],
            ascending=[True, False],
        )
        .groupby("fold_state", observed=False)
        .head(1)
        .reset_index(drop=True)
    )

    worst_cases["fold_state"] = pd.Categorical(
        worst_cases["fold_state"],
        categories=STATE_ORDER,
        ordered=True,
    )
    worst_cases = worst_cases.sort_values("fold_state")

    if len(worst_cases) != 4:
        raise RuntimeError(
            f"Expected 4 worst cases, found {len(worst_cases)}"
        )

    for row in worst_cases.itertuples(index=False):
        expected = EXPECTED_IDS[row.fold_state]
        if row.image_id != expected:
            raise RuntimeError(
                f"{row.fold_state}: expected {expected}, "
                f"found {row.image_id}"
            )

        p = gradcam_path(row._asdict())
        if not p.exists():
            raise FileNotFoundError(p)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    audit = worst_cases.copy()
    audit["gradcam_path"] = [
        gradcam_path(row).as_posix()
        for _, row in worst_cases.iterrows()
    ]
    audit.to_csv(
        OUTPUT_DIR / "figure8_gradcam_worst_cases.csv",
        index=False,
    )

    # Historical Figure 8 rendering parameters.
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(12, 7),
        dpi=300,
    )

    axes = axes.flatten()

    for ax, (_, row) in zip(axes, worst_cases.iterrows()):
        img = mpimg.imread(gradcam_path(row))

        state = row["fold_state"]
        abs_error = row["abs_error_Dry_Total_g"]
        true_value = row["true_Dry_Total_g"]
        pred_value = row["pred_Dry_Total_g"]
        veg_attention = row["vegetation_attention_ratio"]

        ax.imshow(img)
        ax.axis("off")

        ax.set_title(
            f"{state} worst case\n"
            f"True={true_value:.1f} g | Pred={pred_value:.1f} g | "
            f"AbsErr={abs_error:.1f} g\n"
            f"Vegetation attention={veg_attention:.3f}",
            fontsize=9,
            fontweight="bold",
            pad=2,
        )

    norm = mpl.colors.Normalize(vmin=0, vmax=1)
    cmap = mpl.cm.jet

    sm = mpl.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])

    cbar = fig.colorbar(
        sm,
        ax=axes,
        fraction=0.025,
        pad=0.04,
        shrink=1.1,
    )

    cbar.set_label(
        "Normalized Attention",
        fontsize=10,
    )
    cbar.ax.tick_params(labelsize=9)

    plt.subplots_adjust(
        left=0.02,
        right=0.86,
        top=0.96,
        bottom=0.03,
        hspace=-0.15,
        wspace=0.03,
    )

    png_path = (
        OUTPUT_DIR /
        "figure8_gradcam_worst_cases_mosaic_scale.png"
    )

    plt.savefig(
        png_path,
        dpi=600,
        bbox_inches="tight",
    )
    plt.close(fig)

    print("FIGURE 8 HISTORICAL XAI AUDIT")
    print("=" * 100)
    print(
        worst_cases[
            [
                "fold_state",
                "image_id",
                "true_Dry_Total_g",
                "pred_Dry_Total_g",
                "abs_error_Dry_Total_g",
                "vegetation_attention_ratio",
            ]
        ].to_string(index=False)
    )
    print()
    print("Historical case assertions: PASS")
    print("Frozen Grad-CAM artifacts: PASS")
    print("Figure:", png_path)
    print(
        "Data  :",
        OUTPUT_DIR / "figure8_gradcam_worst_cases.csv",
    )


if __name__ == "__main__":
    main()