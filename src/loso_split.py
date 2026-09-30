"""
LOSO split utilities for the Biomass-LOSO-XAI paper companion.

The test set is defined exclusively by the held-out Australian state.
The remaining states form the internal pool, which is shuffled using
numpy.random.default_rng(seed). The first 20% (integer floor, minimum 1)
is assigned to validation and the remainder to training.

Paper companion version: 2.0.0
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class LOSOSplit:
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray


def make_loso_split(
    df: pd.DataFrame,
    held_out_state: str,
    seed: int,
    state_column: str = "State",
    validation_fraction: float = 0.20,
) -> LOSOSplit:
    """
    Construct one leave-one-state-out train/validation/test split.

    Parameters
    ----------
    df:
        One-row-per-image dataframe.
    held_out_state:
        State used exclusively as the external test domain.
    seed:
        Seed for the internal train/validation shuffle.
    state_column:
        Column containing state/domain labels.
    validation_fraction:
        Fraction of the non-held-out pool assigned to validation.

    Returns
    -------
    LOSOSplit
        Positional integer indices into ``df``.
    """
    if state_column not in df.columns:
        raise KeyError(f"Missing state column: {state_column}")

    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must satisfy 0 < fraction < 1.")

    states = df[state_column].astype(str).to_numpy()

    test_idx = np.flatnonzero(states == str(held_out_state))
    internal_idx = np.flatnonzero(states != str(held_out_state))

    if len(test_idx) == 0:
        raise ValueError(
            f"Held-out state '{held_out_state}' has no observations."
        )

    if len(internal_idx) < 2:
        raise ValueError(
            "At least two non-held-out observations are required."
        )

    rng = np.random.default_rng(seed)

    shuffled_internal = internal_idx.copy()
    rng.shuffle(shuffled_internal)

    val_size = max(
        1,
        int(validation_fraction * len(shuffled_internal)),
    )

    val_idx = shuffled_internal[:val_size]
    train_idx = shuffled_internal[val_size:]

    if len(train_idx) == 0:
        raise ValueError("Training split is empty.")

    return LOSOSplit(
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
    )