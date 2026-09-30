"""Reproduce final-paper Figures 4 and 5 from historical seed-level metrics."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


STATES = ["NSW", "Tas", "Vic", "WA"]
SEEDS = [42, 123, 2025]

EXPECTED = {
    "resnet50": {
        "NSW": (0.626411, 1.321135),
        "Tas": (0.635920, 0.869272),
        "Vic": (0.650363, 0.888604),
        "WA":  (0.576443, 1.460310),
    },
    "efficientnet_b0": {
        "NSW": (0.684224, 1.483900),
        "Tas": (0.908477, 0.911103),
        "Vic": (0.799298, 0.922551),
        "WA":  (0.672507, 1.518545),
    },
}


def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    required = {
        "model",
        "seed",
        "fold_state",
        "val_WRMSLE_all",
        "test_WRMSLE_all",
    }

    missing = required - set(df.columns)
    if missing:
        raise RuntimeError(
            f"Missing required columns: {sorted(missing)}"
        )

    subset = df[
        df["model"].isin(EXPECTED) &
        df["fold_state"].isin(STATES)
    ].copy()

    if len(subset) != 24:
        raise RuntimeError(
            f"Expected 24 seed-level runs, found {len(subset)}."
        )

    rows = []

    for model in ["resnet50", "efficientnet_b0"]:
        for state in STATES:
            part = subset[
                (subset["model"] == model) &
                (subset["fold_state"] == state)
            ].sort_values("seed")

            if len(part) != 3:
                raise RuntimeError(
                    f"{model}/{state}: expected 3 runs, found {len(part)}."
                )

            observed_seeds = sorted(part["seed"].astype(int).tolist())
            if observed_seeds != SEEDS:
                raise RuntimeError(
                    f"{model}/{state}: unexpected seeds {observed_seeds}."
                )

            rows.append({
                "model": model,
                "fold_state": state,
                "n_seeds": len(part),
                "val_WRMSLE_mean": part["val_WRMSLE_all"].mean(),
                "val_WRMSLE_sd": part["val_WRMSLE_all"].std(ddof=1),
                "test_WRMSLE_mean": part["test_WRMSLE_all"].mean(),
                "test_WRMSLE_sd": part["test_WRMSLE_all"].std(ddof=1),
            })

    return pd.DataFrame(rows)


def audit_summary(summary: pd.DataFrame) -> None:
    for row in summary.itertuples(index=False):
        expected_val, expected_test = EXPECTED[row.model][row.fold_state]

        if row.n_seeds != 3:
            raise RuntimeError(
                f"{row.model}/{row.fold_state}: n_seeds != 3"
            )

        if not np.isclose(
            row.val_WRMSLE_mean,
            expected_val,
            rtol=0.0,
            atol=5e-7,
        ):
            raise RuntimeError(
                f"{row.model}/{row.fold_state}: "
                f"validation mean mismatch: "
                f"{row.val_WRMSLE_mean} vs {expected_val}"
            )

        if not np.isclose(
            row.test_WRMSLE_mean,
            expected_test,
            rtol=0.0,
            atol=5e-7,
        ):
            raise RuntimeError(
                f"{row.model}/{row.fold_state}: "
                f"test mean mismatch: "
                f"{row.test_WRMSLE_mean} vs {expected_test}"
            )


def make_figure(
    summary: pd.DataFrame,
    model: str,
    output: Path,
) -> None:
    part = (
        summary[summary["model"] == model]
        .set_index("fold_state")
        .loc[STATES]
    )

    x = np.arange(len(STATES))
    width = 0.40

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.bar(
        x - width / 2,
        part["val_WRMSLE_mean"],
        width,
        label="Validation WRMSLE",
        color="blue",
        edgecolor="black",
    )

    ax.bar(
        x + width / 2,
        part["test_WRMSLE_mean"],
        width,
        label="Test WRMSLE",
        color="red",
        edgecolor="black",
    )

    ax.set_title(
        f"Validation vs Test Generalization Gap - {model}"
    )
    ax.set_xlabel("Held-out LOSO State")
    ax.set_ylabel("WRMSLE")
    ax.set_xticks(x)
    ax.set_xticklabels(STATES)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend()

    fig.tight_layout()

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        output,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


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
        "figures4_5_generalization_gap.csv"
    )

    summary.to_csv(
        csv_path,
        index=False,
    )

    fig4 = (
        args.output_dir /
        "figure4_validation_test_gap_resnet50.png"
    )

    fig5 = (
        args.output_dir /
        "figure5_validation_test_gap_efficientnet_b0.png"
    )

    make_figure(
        summary,
        "resnet50",
        fig4,
    )

    make_figure(
        summary,
        "efficientnet_b0",
        fig5,
    )

    print("FIGURES 4-5 GENERALIZATION GAP AUDIT")
    print("=" * 100)
    print(summary.to_string(index=False))
    print()
    print("Scientific assertions: PASS")
    print("Figure 4:", fig4)
    print("Figure 5:", fig5)
    print("Data    :", csv_path)


if __name__ == "__main__":
    main()