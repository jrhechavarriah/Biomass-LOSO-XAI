"""
Metrics and training objective for the Biomass-LOSO-XAI paper companion.

This module intentionally contains only the minimal mathematical
implementation required to reproduce the objective and evaluation metric
reported in the associated paper.

Paper companion version: 2.0.0
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor


def log_space_mse_torch(prediction: Tensor, target: Tensor) -> Tensor:
    """
    Training objective used by the CNN experiments.

    Computes:

        mean((log1p(prediction) - log1p(target)) ** 2)

    across all samples and biomass targets.

    Predictions are expected to be non-negative because the model heads
    use a Softplus output activation.
    """
    if prediction.shape != target.shape:
        raise ValueError(
            f"Shape mismatch: prediction={prediction.shape}, target={target.shape}"
        )

    return torch.mean(
        (torch.log1p(prediction) - torch.log1p(target)) ** 2
    )


def wrmsle_numpy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    eps: float = 1e-8,
) -> float:
    """
    Evaluation metric used by the historical LOSO implementation.

    Computes:

        sqrt(mean((log1p(y_pred + eps) - log1p(y_true + eps)) ** 2))

    across all samples and biomass targets.

    The historical project refers to this metric as WRMSLE. The five
    outputs contribute equally through the element-wise mean; no separate
    target-specific weighting vector is applied.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"Shape mismatch: y_true={y_true.shape}, y_pred={y_pred.shape}"
        )

    if np.any(y_true < 0):
        raise ValueError("y_true contains negative values.")

    if np.any(y_pred < 0):
        raise ValueError("y_pred contains negative values.")

    return float(
        np.sqrt(
            np.mean(
                (
                    np.log1p(y_pred + eps)
                    - np.log1p(y_true + eps)
                )
                ** 2
            )
        )
    )