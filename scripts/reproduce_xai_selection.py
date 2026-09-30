from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


STATES = ("NSW", "Tas", "Vic", "WA")
TARGET = "Dry_Total_g"
MODEL = "resnet50"
SEED = 42
TOP_K = 5


def select_candidates(
    predictions: pd.DataFrame,
    state: str,
    top_k: int = TOP_K,
) -> pd.DataFrame:
    required = {
        "_image_path",
        "model",
        "seed",
        "fold_state",
        f"true_{TARGET}",
        f"pred_{TARGET}",
    }

    missing = sorted(required - set(predictions.columns))
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if not (predictions["model"] == MODEL).all():
        raise ValueError(f"Expected model={MODEL}")

    if not (predictions["seed"] == SEED).all():
        raise ValueError(f"Expected seed={SEED}")

    if not (predictions["fold_state"] == state).all():
        raise ValueError(f"Expected fold_state={state}")

    work = predictions[
        [
            "_image_path",
            f"true_{TARGET}",
            f"pred_{TARGET}",
        ]
    ].copy()

    work["image_id"] = work["_image_path"].astype(str).map(
        lambda value: Path(value).name
    )

    work["actual_Dry_Total_g"] = pd.to_numeric(
        work[f"true_{TARGET}"],
        errors="raise",
    )

    work["predicted_Dry_Total_g"] = pd.to_numeric(
        work[f"pred_{TARGET}"],
        errors="raise",
    )

    work["absolute_error"] = (
        work["predicted_Dry_Total_g"]
        - work["actual_Dry_Total_g"]
    ).abs()

    if work["image_id"].duplicated().any():
        raise ValueError(f"Duplicate image IDs in fold {state}")

    best = (
        work.sort_values(
            ["absolute_error", "image_id"],
            ascending=[True, True],
            kind="mergesort",
        )
        .head(top_k)
        .copy()
    )

    worst = (
        work.sort_values(
            ["absolute_error", "image_id"],
            ascending=[False, True],
            kind="mergesort",
        )
        .head(top_k)
        .copy()
    )

    output = []

    for group_name, selected in (
        ("BEST_5", best),
        ("WORST_5", worst),
    ):
        selected = selected.reset_index(drop=True)

        for rank, row in selected.iterrows():
            output.append(
                {
                    "state": state,
                    "run_id": f"{MODEL}_seed{SEED}_fold_{state}",
                    "selection_group": group_name,
                    "selection_rank": rank + 1,
                    "image_id": row["image_id"],
                    "actual_Dry_Total_g":
                        row["actual_Dry_Total_g"],
                    "predicted_Dry_Total_g":
                        row["predicted_Dry_Total_g"],
                    "absolute_error":
                        row["absolute_error"],
                }
            )

    return pd.DataFrame(output)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Reproduce the manuscript XAI candidate selection from "
            "preserved historical ResNet50 seed-42 predictions."
        )
    )

    parser.add_argument(
        "--predictions-dir",
        type=Path,
        required=True,
        help=(
            "Directory containing the four preserved historical "
            "resnet50_seed42_fold_<STATE>_predictions.csv files."
        ),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/xai_historical_selection.csv"),
    )

    args = parser.parse_args()

    frames = []

    for state in STATES:
        source = (
            args.predictions_dir
            / f"{MODEL}_seed{SEED}_fold_{state}_predictions.csv"
        )

        if not source.exists():
            raise FileNotFoundError(source)

        predictions = pd.read_csv(source)

        selected = select_candidates(
            predictions=predictions,
            state=state,
        )

        frames.append(selected)

    result = pd.concat(frames, ignore_index=True)

    if len(result) != 40:
        raise AssertionError(
            f"Expected 40 selected samples, found {len(result)}"
        )

    if result["image_id"].nunique() != 40:
        raise AssertionError(
            "Expected 40 unique selected image IDs."
        )

    counts = result.groupby(
        ["state", "selection_group"]
    ).size()

    if not (counts == TOP_K).all():
        raise AssertionError(
            f"Unexpected group counts:\n{counts}"
        )

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    result.to_csv(
        args.output,
        index=False,
    )

    print("=" * 72)
    print("HISTORICAL XAI SELECTION REPRODUCED")
    print("=" * 72)
    print("model       :", MODEL)
    print("seed        :", SEED)
    print("target      :", TARGET)
    print("states      :", ", ".join(STATES))
    print("rule        : 5 lowest + 5 highest absolute errors/state")
    print("rows        :", len(result))
    print("unique IDs  :", result["image_id"].nunique())
    print("output      :", args.output)
    print("=" * 72)


if __name__ == "__main__":
    main()