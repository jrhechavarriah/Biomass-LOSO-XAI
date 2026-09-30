"""Reproduce the metadata-only Random Forest LOSO baseline used in the paper."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.dataset import load_train_data


TARGETS = [
    "Dry_Clover_g",
    "Dry_Dead_g",
    "Dry_Green_g",
    "Dry_Total_g",
    "GDM_g",
]

STATE_COL = "State"

CANDIDATE_FEATURES = [
    "Species",
    "Pre_GSHH_NDVI",
    "Height_Ave_cm",
    "NDVI",
    "Month",
    "month",
]


def wrmsle(y_true, y_pred, eps: float = 1e-9) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 0, None)
    return float(
        np.sqrt(
            np.mean(
                (np.log1p(y_pred + eps) - np.log1p(y_true + eps)) ** 2
            )
        )
    )


def compute_metrics(y_true, y_pred, prefix="") -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 0, None)

    out = {f"{prefix}WRMSLE_all": wrmsle(y_true, y_pred)}

    for i, target in enumerate(TARGETS):
        yt = y_true[:, i]
        yp = y_pred[:, i]

        out[f"{prefix}WRMSLE_{target}"] = wrmsle(yt, yp)
        out[f"{prefix}MAE_{target}"] = float(mean_absolute_error(yt, yp))
        out[f"{prefix}RMSE_{target}"] = float(
            np.sqrt(mean_squared_error(yt, yp))
        )

        try:
            out[f"{prefix}R2_{target}"] = float(r2_score(yt, yp))
        except Exception:
            out[f"{prefix}R2_{target}"] = np.nan

    return out


def bootstrap_ci(
    y_true,
    y_pred,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float]:

    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    n = len(y_true)
    scores = []

    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        scores.append(wrmsle(y_true[idx], y_pred[idx]))

    return (
        float(np.percentile(scores, 100 * alpha / 2)),
        float(np.percentile(scores, 100 * (1 - alpha / 2))),
    )


def run_random_forest_metadata_baseline(df: pd.DataFrame) -> pd.DataFrame:

    feature_cols = [c for c in CANDIDATE_FEATURES if c in df.columns]

    if not feature_cols:
        raise RuntimeError("No metadata features found.")

    numeric_features = [
        c for c in feature_cols
        if pd.api.types.is_numeric_dtype(df[c])
    ]

    categorical_features = [
        c for c in feature_cols
        if c not in numeric_features
    ]

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])

    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipe, numeric_features),
        ("cat", categorical_pipe, categorical_features),
    ])

    rf = MultiOutputRegressor(
        RandomForestRegressor(
            n_estimators=500,
            random_state=42,
            n_jobs=-1,
            min_samples_leaf=2,
        )
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", rf),
    ])

    states = sorted(df[STATE_COL].dropna().unique())
    results = []

    for state in states:

        train_df = df[df[STATE_COL] != state].reset_index(drop=True)
        test_df = df[df[STATE_COL] == state].reset_index(drop=True)

        X_train = train_df[feature_cols]
        y_train = train_df[TARGETS].values

        X_test = test_df[feature_cols]
        y_test = test_df[TARGETS].values

        pipeline.fit(X_train, y_train)

        pred = np.clip(pipeline.predict(X_test), 0, None)

        row = {
            "model": "random_forest_metadata",
            "seed": 42,
            "fold_state": state,
            "n_train": len(train_df),
            "n_val": 0,
            "n_test": len(test_df),
            "metadata_features": ",".join(feature_cols),
        }

        row.update(compute_metrics(y_test, pred, prefix="test_"))

        ci_low, ci_high = bootstrap_ci(
            y_test,
            pred,
            seed=42,
        )

        row["test_WRMSLE_CI95_low"] = ci_low
        row["test_WRMSLE_CI95_high"] = ci_high

        results.append(row)

    return pd.DataFrame(results)


def main():

    parser = argparse.ArgumentParser()



    parser.add_argument(
        "--dataset",
        required=True,
        type=Path,
        help="Root of the public CSIRO biomass dataset containing train.csv.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/random_forest_metadata_baseline.csv"),
    )

    args = parser.parse_args()

    df = load_train_data(args.dataset)

    if len(df) != 357:
        raise RuntimeError(
            f"Expected 357 image-level rows, found {len(df)}."
        )

    state_counts = df["State"].value_counts().to_dict()

    expected_counts = {
        "NSW": 75,
        "Tas": 138,
        "Vic": 112,
        "WA": 32,
    }

    if state_counts != expected_counts:
        raise RuntimeError(
            f"Unexpected state counts: {state_counts}"
        )

    result = run_random_forest_metadata_baseline(df)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)

    print(result[
        [
            "fold_state",
            "n_train",
            "n_test",
            "metadata_features",
            "test_WRMSLE_all",
            "test_WRMSLE_CI95_low",
            "test_WRMSLE_CI95_high",
        ]
    ].to_string(index=False))

    print()
    print("Saved:", args.output)


if __name__ == "__main__":
    main()