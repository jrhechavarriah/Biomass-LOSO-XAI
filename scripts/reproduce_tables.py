from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


TARGETS = [
    "Dry_Clover_g",
    "Dry_Dead_g",
    "Dry_Green_g",
    "Dry_Total_g",
    "GDM_g",
]

EXPECTED_MODELS = {"resnet50", "efficientnet_b0"}
EXPECTED_SEEDS = {42, 123, 2025}
EXPECTED_STATES = {"NSW", "Tas", "Vic", "WA"}


def validate_input(df: pd.DataFrame) -> None:
    required = {
        "fold_id",
        "model",
        "seed",
        "fold_state",
        "n_train",
        "n_val",
        "n_test",
        "best_epoch",
        "stopped_epoch",
        "test_WRMSLE_all",
        "test_WRMSLE_CI95_low",
        "test_WRMSLE_CI95_high",
    }

    required.update(f"test_WRMSLE_{target}" for target in TARGETS)

    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if len(df) != 24:
        raise ValueError(f"Expected 24 historical runs, found {len(df)}")

    if set(df["model"]) != EXPECTED_MODELS:
        raise ValueError("Unexpected model set")

    if set(df["seed"].astype(int)) != EXPECTED_SEEDS:
        raise ValueError("Unexpected seed set")

    if set(df["fold_state"]) != EXPECTED_STATES:
        raise ValueError("Unexpected fold-state set")

    if df[["model", "seed", "fold_state"]].duplicated().any():
        raise ValueError("Duplicate model/seed/fold_state combinations")

    counts = df.groupby(["model", "fold_state"]).size()
    if not (counts == 3).all():
        raise ValueError(
            "Expected exactly three seed-level runs per model/state"
        )

    if df[list(required)].isna().any().any():
        raise ValueError("Missing values in required scientific fields")


def architecture_state_summary(df: pd.DataFrame) -> pd.DataFrame:
    out = (
        df.groupby(["model", "fold_state"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            mean_test_WRMSLE=("test_WRMSLE_all", "mean"),
            sd_across_seeds=("test_WRMSLE_all", "std"),
            min_test_WRMSLE=("test_WRMSLE_all", "min"),
            max_test_WRMSLE=("test_WRMSLE_all", "max"),
            mean_best_epoch=("best_epoch", "mean"),
            mean_stopped_epoch=("stopped_epoch", "mean"),
        )
    )

    return out.sort_values(["model", "fold_state"]).reset_index(drop=True)

def paper_table2(df: pd.DataFrame) -> pd.DataFrame:
    """Reproduce manuscript Table 2 from the frozen historical runs.

    Mean WRMSLE and SD are calculated across the three random seeds.
    Each seed-level run already contains a 95% bootstrap confidence
    interval estimated from its held-out test samples. The manuscript
    table reports the mean lower and upper bootstrap bounds across the
    three corresponding seed-level runs.
    """
    rows = []

    for (model, state), group in df.groupby(["model", "fold_state"]):
        values = group["test_WRMSLE_all"]

        rows.append(
            {
                "model": model,
                "fold_state": state,
                "n_seeds": len(values),
                "mean_test_WRMSLE": values.mean(),
                "sd_across_seeds": values.std(ddof=1),
                "mean_bootstrap_ci95_low":
                    group["test_WRMSLE_CI95_low"].mean(),
                "mean_bootstrap_ci95_high":
                    group["test_WRMSLE_CI95_high"].mean(),
            }
        )

    return (
        pd.DataFrame(rows)
        .sort_values(["model", "fold_state"])
        .reset_index(drop=True)
    )


def architecture_summary(df: pd.DataFrame) -> pd.DataFrame:
    out = (
        df.groupby("model", as_index=False)
        .agg(
            n_runs=("fold_id", "count"),
            n_states=("fold_state", "nunique"),
            n_seeds=("seed", "nunique"),
            mean_test_WRMSLE=("test_WRMSLE_all", "mean"),
            sd_across_runs=("test_WRMSLE_all", "std"),
            min_test_WRMSLE=("test_WRMSLE_all", "min"),
            max_test_WRMSLE=("test_WRMSLE_all", "max"),
            mean_best_epoch=("best_epoch", "mean"),
            mean_stopped_epoch=("stopped_epoch", "mean"),
        )
    )

    return out.sort_values("model").reset_index(drop=True)


def target_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for model, group in df.groupby("model"):
        for target in TARGETS:
            values = group[f"test_WRMSLE_{target}"]

            rows.append(
                {
                    "model": model,
                    "target": target,
                    "n_runs": len(values),
                    "mean_test_WRMSLE": values.mean(),
                    "sd_across_runs": values.std(),
                    "min_test_WRMSLE": values.min(),
                    "max_test_WRMSLE": values.max(),
                }
            )

    return (
        pd.DataFrame(rows)
        .sort_values(["model", "target"])
        .reset_index(drop=True)
    )


def paper_dry_total_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize Dry_Total_g test metrics across the three seeds per LOSO fold."""

    metric_columns = {
        "WRMSLE": "test_WRMSLE_all",
        "MAE": "test_MAE_Dry_Total_g",
        "RMSE": "test_RMSE_Dry_Total_g",
        "R2": "test_R2_Dry_Total_g",
    }

    missing = sorted(
        column
        for column in metric_columns.values()
        if column not in df.columns
    )
    if missing:
        raise ValueError(
            f"Missing Dry_Total_g metric columns: {missing}"
        )

    rows = []

    for (model, state), group in df.groupby(["model", "fold_state"]):
        row = {
            "model": model,
            "fold_state": state,
            "n_seeds": group["seed"].nunique(),
        }

        for metric, column in metric_columns.items():
            values = group[column]

            row[f"{metric}_mean"] = values.mean()
            row[f"{metric}_sd_across_seeds"] = values.std(ddof=1)

        rows.append(row)

    return (
        pd.DataFrame(rows)
        .sort_values(["model", "fold_state"])
        .reset_index(drop=True)
    )


def seed_level_core(df: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "fold_id",
        "model",
        "seed",
        "fold_state",
        "n_train",
        "n_val",
        "n_test",
        "best_epoch",
        "stopped_epoch",
        "test_WRMSLE_all",
    ]

    return (
        df[cols]
        .sort_values(["model", "fold_state", "seed"])
        .reset_index(drop=True)
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Reproduce descriptive paper-companion tables from the frozen "
            "24 historical LOSO runs. No model training is performed."
        )
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=Path("artifacts/seed_level_metrics.csv"),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/tables"),
    )

    args = parser.parse_args()

    df = pd.read_csv(args.input)
    validate_input(df)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    tables = {
        "architecture_state_summary.csv":
            architecture_state_summary(df),
        "architecture_summary.csv":
            architecture_summary(df),
        "target_summary.csv":
            target_summary(df),
        "seed_level_core.csv":
            seed_level_core(df),
        "paper_table2_loso_wrmsle.csv":
            paper_table2(df),
        "paper_dry_total_metrics.csv":
            paper_dry_total_metrics(df),
    }

    for name, table in tables.items():
        path = args.output_dir / name
        table.to_csv(path, index=False, lineterminator="\n")
        print(f"{name}: {table.shape}")

    print("=" * 72)
    print("TABLE REPRODUCTION COMPLETE")
    print("Source: frozen historical seed-level metrics")
    print("No model training performed.")
    print(
        "SD interpretation: descriptive variability across the runs "
        "being aggregated."
    )
    print("=" * 72)


if __name__ == "__main__":
    main()