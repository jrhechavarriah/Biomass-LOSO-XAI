"""
Image preprocessing for the Biomass-LOSO-XAI paper companion.

The transforms reproduce the historical LOSO implementation used for
the experiments reported in the associated paper.

Paper companion version: 2.0.0
"""

from __future__ import annotations

from torchvision import transforms as T


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_train_transform(image_size: int = 224) -> T.Compose:
    """
    Training transform used in the LOSO CNN experiments.

    Order:
        Resize
        RandomHorizontalFlip(p=0.5)
        RandomVerticalFlip(p=0.2)
        RandomRotation(degrees=10)
        ToTensor
        ImageNet normalization
    """
    return T.Compose(
        [
            T.Resize((image_size, image_size)),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomVerticalFlip(p=0.2),
            T.RandomRotation(degrees=10),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def build_eval_transform(image_size: int = 224) -> T.Compose:
    """
    Deterministic validation/test transform.

    No stochastic augmentation is applied during validation or testing.
    """
    return T.Compose(
        [
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
