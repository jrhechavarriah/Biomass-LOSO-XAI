"""Reproduce final-paper Figure 6: CNN comparison under LOSO validation."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


STATES = ["NSW", "Tas", "Vic", "WA"]
SEEDS = [42, 123, 2025]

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
}


def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    required = {
        "model",
        "seed",
        "fold_state",
        "test_WRMSLE_all",
    }

    missing = required - set(df.columns)
    if missing:
        raise RuntimeError(
            f"Missing required columns: {sorted(missing)}"
        )

    rows = []

    for model in ["efficientnet_b0", "resnet50"]:
        for state in STATES:
            part = df[
                (df["model"] == model) &
                (df["fold_state"] == state)
            ].sort_values("seed")

            if len(part) != 3:
                raise RuntimeError(
                    f"{model}/{state}: expected 3 runs, found {len(part)}."
                )

            seeds = sorted(part["seed"].astype(int).tolist())
            if seeds != SEEDS:
                raise RuntimeError(
                    f"{model}/{state}: unexpected seeds {seeds}."
                )

            rows.append({
                "model": model,
                "fold_state": state,
                "n_seeds": len(part),
                "test_WRMSLE_mean":
                    part["test_WRMSLE_all"].mean(),
                "test_WRMSLE_sd":
                    part["test_WRMSLE_all"].std(ddof=1),
            })

    return pd.DataFrame(rows)


def audit_summary(summary: pd.DataFrame) -> None:
    if len(summary) != 8:
        raise RuntimeError(
            f"Expected 8 model/state summaries, found {len(summary)}."
        )

    for row in summary.itertuples(index=False):
        expected = EXPECTED[row.model][row.fold_state]

        if row.n_seeds != 3:
            raise RuntimeError(
                f"{row.model}/{row.fold_state}: n_seeds != 3"
            )

        if not np.isclose(
            row.test_WRMSLE_mean,
            expected,
            rtol=0.0,
            atol=5e-7,
        ):
            raise RuntimeError(
                f"{row.model}/{row.fold_state}: "
                f"observed={row.test_WRMSLE_mean}, "
                f"expected={expected}"
            )


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--metrics",
        type=Path,
        default=Path("artifacts/seed_level_metrics.csv"),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/paper_reproduction"),
    )

    args = parser.parse_args()

    df = pd.read_csv(args.metrics)

    summary = build_summary(df)
    audit_summary(summary)

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    csv_path = (
        args.output_dir /
        "figure6_model_comparison_loso.csv"
    )

    png_path = (
        args.output_dir /
        "figure6_model_comparison_loso.png"
    )

    summary.to_csv(csv_path, index=False)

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

    x = np.arange(len(STATES))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.bar(
        x - width / 2,
        eff["test_WRMSLE_mean"],
        width,
        label="EfficientNet-B0",
        color="#1f77b4",
        edgecolor="black",
    )

    ax.bar(
        x + width / 2,
        res["test_WRMSLE_mean"],
        width,
        label="ResNet50",
        color="#2ca02c",
        edgecolor="black",
    )

    ax.set_title("Model Comparison under LOSO Validation")
    ax.set_xlabel("Held-out LOSO State")
    ax.set_ylabel("Mean Test WRMSLE")
    ax.set_xticks(x)
    ax.set_xticklabels(STATES)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(title="Model")

    fig.tight_layout()

    fig.savefig(
        png_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("FIGURE 6 MODEL COMPARISON AUDIT")
    print("=" * 90)
    print(summary.to_string(index=False))
    print()
    print("Scientific assertions: PASS")
    print("Figure:", png_path)
    print("Data  :", csv_path)


if __name__ == "__main__":
    main()