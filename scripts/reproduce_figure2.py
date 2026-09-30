"""Reproduce paper Figure 2: Dry_Total_g heterogeneity by geographical domain."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import seaborn as sns

from src.dataset import load_train_data


STATES = ["NSW", "Tas", "Vic", "WA"]

EXPECTED_COUNTS = {
    "NSW": 75,
    "Tas": 138,
    "Vic": 112,
    "WA": 32,
}

EXPECTED = {
    "NSW": {
        "min": 7.6000,
        "q1": 46.550000,
        "median": 63.3000,
        "q3": 93.8000,
        "max": 185.7000,
    },
    "Tas": {
        "min": 4.3000,
        "q1": 21.245675,
        "median": 32.8128,
        "q3": 49.3472,
        "max": 107.9859,
    },
    "Vic": {
        "min": 10.1912,
        "q1": 29.250000,
        "median": 40.2300,
        "q3": 52.4525,
        "max": 108.2500,
    },
    "WA": {
        "min": 1.0400,
        "q1": 10.835000,
        "median": 32.2700,
        "q3": 46.9525,
        "max": 72.1700,
    },
}


def compute_statistics(df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for state in STATES:
        values = (
            df.loc[df["State"] == state, "Dry_Total_g"]
            .dropna()
            .to_numpy(dtype=float)
        )

        q1, median, q3 = np.quantile(
            values,
            [0.25, 0.50, 0.75],
        )

        iqr = q3 - q1
        low_fence = q1 - 1.5 * iqr
        high_fence = q3 + 1.5 * iqr

        inlier = values[
            (values >= low_fence) &
            (values <= high_fence)
        ]

        outliers = values[
            (values < low_fence) |
            (values > high_fence)
        ]

        rows.append({
            "fold_state": state,
            "count": len(values),
            "min": float(values.min()),
            "q1": float(q1),
            "median": float(median),
            "q3": float(q3),
            "max": float(values.max()),
            "iqr": float(iqr),
            "low_fence": float(low_fence),
            "high_fence": float(high_fence),
            "lower_whisker": float(inlier.min()),
            "upper_whisker": float(inlier.max()),
            "n_outliers": int(len(outliers)),
        })

    return pd.DataFrame(rows)


def audit_statistics(stats: pd.DataFrame) -> None:
    indexed = stats.set_index("fold_state")

    if list(stats["fold_state"]) != STATES:
        raise RuntimeError("Unexpected state ordering.")

    if int(stats["count"].sum()) != 357:
        raise RuntimeError(
            f"Expected 357 observations, found {stats['count'].sum()}."
        )

    for state in STATES:
        if int(indexed.loc[state, "count"]) != EXPECTED_COUNTS[state]:
            raise RuntimeError(
                f"Unexpected count for {state}."
            )

        for field in ["min", "q1", "median", "q3", "max"]:
            observed = float(indexed.loc[state, field])
            expected = EXPECTED[state][field]

            if not np.isclose(
                observed,
                expected,
                rtol=0.0,
                atol=5e-7,
            ):
                raise RuntimeError(
                    f"{state}/{field}: "
                    f"observed={observed}, expected={expected}"
                )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        required=True,
        type=Path,
        help="Root of the public CSIRO biomass dataset.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "outputs/paper_reproduction/figure2_eda_boxplot.png"
        ),
    )

    args = parser.parse_args()

    df = load_train_data(args.dataset)

    stats = compute_statistics(df)
    audit_statistics(stats)

    # Historical Figure 2 rendering:
    # recovered from Biomass_LOSO_XAI.ipynb.
    # The original paper used seaborn.boxplot with its default
    # categorical palette and the order NSW, Tas, Vic, WA.
    fig, ax = plt.subplots(figsize=(10, 6))

    historical_palette = {
        "NSW": "#3274A1",
        "Tas": "#E1812C",
        "Vic": "#3A923A",
        "WA": "#C03D3E",
    }

    sns.boxplot(
        x="State",
        y="Dry_Total_g",
        hue="State",
        data=df,
        order=STATES,
        hue_order=STATES,
        palette=historical_palette,
        dodge=False,
        legend=False,
        ax=ax,
        flierprops={
            "marker": "d",
            "markerfacecolor": "#3F3F3F",
            "markeredgecolor": "#3F3F3F",
            "markersize": 5,
        },
    )

    ax.set_title(
        "Biomass Heterogeneity (Dry_Total_g) by Geographical Domain"
    )
    ax.set_ylabel("Dry_Total_g (g)")
    ax.set_xlabel("State (Domain)")
    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.7,
    )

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

    csv_path = args.output.with_suffix(".csv")
    stats.to_csv(csv_path, index=False)

    print("FIGURE 2 BOXPLOT STATISTICS")
    print("=" * 90)
    print(stats.to_string(index=False))
    print()
    print("Scientific assertions: PASS")
    print("Figure:", args.output)
    print("Data  :", csv_path)


if __name__ == "__main__":
    main()