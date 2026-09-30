from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "artifacts" / "seed_level_metrics.csv"
OUT = ROOT / "tables" / "supplementary"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(SOURCE)


# ============================================================
# BASIC SOURCE AUDIT
# ============================================================

required_id_cols = [
    "fold_id",
    "model",
    "seed",
    "fold_state",
    "n_train",
    "n_val",
    "n_test",
    "best_epoch",
    "stopped_epoch",
]

required_ci_cols = [
    "test_WRMSLE_CI95_low",
    "test_WRMSLE_CI95_high",
]

missing = [
    c for c in required_id_cols + required_ci_cols
    if c not in df.columns
]

if missing:
    raise RuntimeError(
        "Missing required source columns: "
        + ", ".join(missing)
    )


# ============================================================
# TABLE S1 — complete seed-level TEST metrics
# ============================================================

id_cols = required_id_cols

metric_cols = [
    c for c in df.columns
    if c.startswith("test_")
    and c != "test_val_ratio_WRMSLE"
]

s1 = df[id_cols + metric_cols].copy()

s1 = s1.sort_values(
    ["model", "fold_state", "seed"]
).reset_index(drop=True)

# Historical supplementary Table S1 contained 32 columns:
# 9 identifiers + 23 TEST-derived fields.
if len(s1) != 24:
    raise RuntimeError(
        f"Expected 24 S1 rows, found {len(s1)}."
    )

if len(s1.columns) != 32:
    raise RuntimeError(
        f"Expected 32 S1 columns, found {len(s1.columns)}."
    )

if s1.duplicated(
    ["model", "fold_state", "seed"]
).any():
    raise RuntimeError(
        "Duplicate model/state/seed combinations in S1."
    )

s1_path = (
    OUT /
    "Table_S1_complete_seed_level_loso_metrics.csv"
)

s1.to_csv(
    s1_path,
    index=False,
    encoding="utf-8",
)


# ============================================================
# TABLE S2 — mean + SD across seeds
# ============================================================

group_cols = ["model", "fold_state"]

numeric_metrics = [
    c for c in metric_cols
    if pd.api.types.is_numeric_dtype(df[c])
]

mean_df = (
    df.groupby(group_cols)[numeric_metrics]
    .mean()
    .add_suffix("_mean")
)

sd_df = (
    df.groupby(group_cols)[numeric_metrics]
    .std(ddof=1)
    .add_suffix("_sd")
)

s2 = (
    mean_df
    .join(sd_df)
    .reset_index()
)

# Stable historical-style ordering:
# mean followed by SD for each metric.
ordered = ["model", "fold_state"]

for metric in numeric_metrics:
    ordered.extend([
        f"{metric}_mean",
        f"{metric}_sd",
    ])

s2 = s2[ordered]

if len(s2) != 8:
    raise RuntimeError(
        f"Expected 8 S2 rows, found {len(s2)}."
    )

if len(s2.columns) != 48:
    raise RuntimeError(
        f"Expected 48 S2 columns, found {len(s2.columns)}."
    )

s2_path = (
    OUT /
    "Table_S2_aggregated_loso_metrics_across_seeds.csv"
)

s2.to_csv(
    s2_path,
    index=False,
    encoding="utf-8",
)


# ============================================================
# INTERNAL S1 -> S2 NUMERICAL AUDIT
# ============================================================

audit = (
    s1.groupby(group_cols)[numeric_metrics]
    .agg(["mean", "std"])
)

for metric in numeric_metrics:
    observed_mean = (
        audit[(metric, "mean")]
        .reset_index(drop=True)
        .to_numpy(dtype=float)
    )

    observed_sd = (
        audit[(metric, "std")]
        .reset_index(drop=True)
        .to_numpy(dtype=float)
    )

    expected_mean = (
        s2[f"{metric}_mean"]
        .to_numpy(dtype=float)
    )

    expected_sd = (
        s2[f"{metric}_sd"]
        .to_numpy(dtype=float)
    )

    if not np.allclose(
        observed_mean,
        expected_mean,
        rtol=0.0,
        atol=1e-12,
        equal_nan=True,
    ):
        raise RuntimeError(
            f"S1 -> S2 mean audit failed for {metric}."
        )

    if not np.allclose(
        observed_sd,
        expected_sd,
        rtol=0.0,
        atol=1e-12,
        equal_nan=True,
    ):
        raise RuntimeError(
            f"S1 -> S2 SD audit failed for {metric}."
        )


# ============================================================
# HUMAN-READABLE S2 — mean ± SD
# ============================================================

pretty = s2[["model", "fold_state"]].copy()

for metric in numeric_metrics:
    pretty[metric] = (
        s2[f"{metric}_mean"].map(
            lambda x: f"{x:.3f}"
        )
        + " ± "
        + s2[f"{metric}_sd"].map(
            lambda x: f"{x:.3f}"
        )
    )

if len(pretty.columns) != 25:
    raise RuntimeError(
        "Expected 25 columns in human-readable S2, "
        f"found {len(pretty.columns)}."
    )

pretty_path = (
    OUT /
    "Table_S2_mean_sd_human_readable.csv"
)

pretty.to_csv(
    pretty_path,
    index=False,
    encoding="utf-8-sig",
)


# ============================================================
# REPORT
# ============================================================

print("=" * 72)
print("SUPPLEMENTARY TABLES BUILT")
print("=" * 72)
print(f"Source : {SOURCE}")
print()
print(
    f"S1: {len(s1)} rows x "
    f"{len(s1.columns)} columns"
)
print(
    f"S2: {len(s2)} rows x "
    f"{len(s2.columns)} columns"
)
print(
    f"S2 human-readable: {len(pretty)} rows x "
    f"{len(pretty.columns)} columns"
)
print()
print("S1 -> S2 internal consistency: PASS")
print()
print(s1_path)
print(s2_path)
print(pretty_path)