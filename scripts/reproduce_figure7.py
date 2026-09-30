"""Reproduce paper Figure 7: LOSO WRMSLE comparison of CNNs and RF."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


STATES = ["NSW", "Tas", "Vic", "WA"]

EXPECTED = {
    "efficientnet_b0": {
        "NSW": 1.483900,
        "Tas": 0.911103,
        "Vic": 0.922551,
        "WA": 1.518545,
    },
    "resnet50": {
        "NSW": 1.321135,
        "Tas": 0.869272,
        "Vic": 0.888604,
        "WA": 1.460310,
    },
    "random_forest_metadata": {
        "NSW": 1.127877,
        "Tas": 0.879773,
        "Vic": 0.882679,
        "WA": 1.365730,
    },
}


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--cnn",
        type=Path,
        default=Path("artifacts/seed_level_metrics.csv"),
    )

    parser.add_argument(
        "--rf",
        type=Path,
        default=Path(
            "outputs/paper_reproduction/"
            "random_forest_metadata_baseline.csv"
        ),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "outputs/paper_reproduction/figure7_rf_vs_cnn.png"
        ),
    )

    args = parser.parse_args()

    cnn = pd.read_csv(args.cnn)
    rf = pd.read_csv(args.rf)

    summary = (
        cnn.groupby(["model", "fold_state"])["test_WRMSLE_all"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )

    # ---------------------------------------------------------
    # Scientific conformance checks
    # ---------------------------------------------------------

    for model in ["efficientnet_b0", "resnet50"]:
        sub = summary[summary["model"] == model].set_index("fold_state")

        if set(sub.index) != set(STATES):
            raise RuntimeError(
                f"Unexpected states for {model}: {sorted(sub.index)}"
            )

        if not (sub["count"] == 3).all():
            raise RuntimeError(
                f"Expected exactly 3 seeds per state for {model}."
            )

        for state in STATES:
            observed = float(sub.loc[state, "mean"])
            expected = EXPECTED[model][state]

            if not np.isclose(
                observed,
                expected,
                rtol=0.0,
                atol=5e-7,
            ):
                raise RuntimeError(
                    f"{model}/{state}: "
                    f"observed={observed}, expected={expected}"
                )

    rf_indexed = rf.set_index("fold_state")

    if set(rf_indexed.index) != set(STATES):
        raise RuntimeError(
            f"Unexpected RF states: {sorted(rf_indexed.index)}"
        )

    for state in STATES:
        observed = float(
            rf_indexed.loc[state, "test_WRMSLE_all"]
        )
        expected = EXPECTED["random_forest_metadata"][state]

        if not np.isclose(
            observed,
            expected,
            rtol=0.0,
            atol=5e-7,
        ):
            raise RuntimeError(
                f"RF/{state}: "
                f"observed={observed}, expected={expected}"
            )

    # ---------------------------------------------------------
    # Values for plotting
    # ---------------------------------------------------------

    eff = (
        summary[summary["model"] == "efficientnet_b0"]
        .set_index("fold_state")
        .loc[STATES]
    )

    res = (
        summary[summary["model"] == "resnet50"]
        .set_index("fold_state")
        .loc[STATES]
    )

    rf_plot = rf_indexed.loc[STATES]

    x = np.arange(len(STATES))
    width = 0.24

    fig, ax = plt.subplots(figsize=(8.5, 5.2))

    ax.bar(
        x - width,
        eff["mean"],
        width,
        label="EfficientNet-B0",
        color="#1f77b4",
    )

    ax.bar(
        x,
        res["mean"],
        width,
        label="ResNet50",
        color="#2ca02c",
    )

    ax.bar(
        x + width,
        rf_plot["test_WRMSLE_all"],
        width,
        label="Random Forest",
        color="#7f7f7f",
    )

    ax.set_title(
        "Deep Learning Models vs Metadata-Based Random Forest Baseline"
    )
    ax.set_xlabel("Held-out state")
    ax.set_ylabel("Test WRMSLE")
    ax.set_xticks(x)
    ax.set_xticklabels(STATES)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        args.output,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    # ---------------------------------------------------------
    # Machine-readable source table
    # ---------------------------------------------------------

    table = pd.DataFrame({
        "fold_state": STATES,
        "efficientnet_b0_mean": eff["mean"].to_numpy(),
        "efficientnet_b0_sd": eff["std"].to_numpy(),
        "resnet50_mean": res["mean"].to_numpy(),
        "resnet50_sd": res["std"].to_numpy(),
        "random_forest": (
            rf_plot["test_WRMSLE_all"].to_numpy()
        ),
    })

    table_path = args.output.with_suffix(".csv")
    table.to_csv(table_path, index=False)

    print("FIGURE 7 SOURCE VALUES")
    print("=" * 72)
    print(table.to_string(index=False))
    print()
    print("Scientific assertions: PASS")
    print("Figure:", args.output)
    print("Data  :", table_path)


if __name__ == "__main__":
    main()
