"""
CNN model definitions for the Biomass-LOSO-XAI paper companion.

The implementations reproduce the two transfer-learning architectures
reported in the associated paper:

- ResNet50 with ImageNet-1K V2 weights
- EfficientNet-B0 with ImageNet-1K V1 weights

Both regression heads use:
    Dropout(0.3) -> Linear(5) -> Softplus

Paper companion version: 2.0.0
"""

from __future__ import annotations

from torch import nn
from torchvision import models


SUPPORTED_MODELS = ("resnet50", "efficientnet_b0")


def build_model(
    model_name: str,
    n_outputs: int = 5,
    dropout: float = 0.3,
) -> nn.Module:
    """
    Build one of the CNN regressors used in the LOSO experiments.

    Parameters
    ----------
    model_name:
        Either ``resnet50`` or ``efficientnet_b0``.
    n_outputs:
        Number of biomass regression targets.
    dropout:
        Dropout probability immediately before the output layer.
    """
    name = model_name.lower().strip()

    if n_outputs <= 0:
        raise ValueError("n_outputs must be positive.")

    if not 0.0 <= dropout < 1.0:
        raise ValueError("dropout must satisfy 0 <= dropout < 1.")

    if name == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2
        model = models.resnet50(weights=weights)

        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, n_outputs),
            nn.Softplus(),
        )

        return model

    if name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
        model = models.efficientnet_b0(weights=weights)

        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, n_outputs),
            nn.Softplus(),
        )

        return model

    raise ValueError(
        f"Unsupported model '{model_name}'. "
        f"Expected one of: {', '.join(SUPPORTED_MODELS)}."
    )