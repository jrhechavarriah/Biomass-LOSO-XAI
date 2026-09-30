"""Audit reproduced Random Forest results against a frozen reference CSV."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--reference",
        required=True,
        type=Path,
        help="Frozen reference Random Forest CSV.",
    )

    parser.add_argument(
        "--reproduced",
        required=True,
        type=Path,
        help="Newly reproduced Random Forest CSV.",
    )

    parser.add_argument(
        "--tolerance",
        type=float,
        default=1e-12,
    )

    args = parser.parse_args()

    reference = (
        pd.read_csv(args.reference)
        .sort_values("fold_state")
        .reset_index(drop=True)
    )

    reproduced = (
        pd.read_csv(args.reproduced)
        .sort_values("fold_state")
        .reset_index(drop=True)
    )

    checks = {}

    checks["shape"] = reference.shape == reproduced.shape
    checks["columns"] = reference.columns.tolist() == reproduced.columns.tolist()

    numeric = reference.select_dtypes(include="number").columns.tolist()
    nonnumeric = [c for c in reference.columns if c not in numeric]

    if checks["shape"] and checks["columns"]:
        differences = (
            reference[numeric] - reproduced[numeric]
        ).abs()

        max_diff = float(differences.to_numpy().max())

        checks["numeric"] = bool(
            np.allclose(
                reference[numeric],
                reproduced[numeric],
                rtol=args.tolerance,
                atol=args.tolerance,
                equal_nan=True,
            )
        )

        checks["nonnumeric"] = all(
            reference[c].equals(reproduced[c])
            for c in nonnumeric
        )
    else:
        max_diff = float("nan")
        checks["numeric"] = False
        checks["nonnumeric"] = False

    print("RANDOM FOREST REPRODUCTION AUDIT")
    print("=" * 50)
    print("Reference :", args.reference)
    print("Reproduced:", args.reproduced)
    print("Shape     :", reference.shape, reproduced.shape)
    print("Max diff  :", max_diff)
    print()

    for name, passed in checks.items():
        print(f"{name:12s}: {'PASS' if passed else 'FAIL'}")

    overall = all(checks.values())

    print()
    print("OVERALL:", "PASS" if overall else "FAIL")

    if not overall:
        raise SystemExit(1)


if __name__ == "__main__":
    main()