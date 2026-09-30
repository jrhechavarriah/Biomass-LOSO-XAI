"""
Dataset utilities for the Biomass-LOSO-XAI paper companion.

The public CSIRO biomass training table is distributed in long format:
one row per image-target pair. Each image has five biomass targets.

This module reconstructs the image-level wide table used by the
historical LOSO experiments.

No dataset images or CSV files are redistributed by this repository.
"""

from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset


TARGETS = [
    "Dry_Clover_g",
    "Dry_Dead_g",
    "Dry_Green_g",
    "Dry_Total_g",
    "GDM_g",
]

META_COLUMNS = [
    "image_path",
    "Sampling_Date",
    "State",
    "Species",
    "Pre_GSHH_NDVI",
    "Height_Ave_cm",
]

REQUIRED_LONG_COLUMNS = META_COLUMNS + [
    "target_name",
    "target",
]


def resolve_image_path(value, dataset_path: Path) -> Path:
    """Resolve an image reference relative to the dataset root."""

    dataset_path = Path(dataset_path)
    value = str(value)

    candidates = [
        dataset_path / value,
        dataset_path / "train" / value,
        dataset_path / "train_images" / value,
        dataset_path / "images" / value,
        dataset_path / f"{value}.jpg",
        dataset_path / "train" / f"{value}.jpg",
        dataset_path / "train_images" / f"{value}.jpg",
        dataset_path / "images" / f"{value}.jpg",
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    matches = list(dataset_path.rglob(Path(value).name))
    if matches:
        return matches[0]

    matches = list(dataset_path.rglob(f"{Path(value).stem}.jpg"))
    if matches:
        return matches[0]

    raise FileNotFoundError(f"Image not found for value: {value}")


def reconstruct_wide_dataframe(
    raw: pd.DataFrame,
    dataset_path: Path | None = None,
    resolve_images: bool = True,
) -> pd.DataFrame:
    """
    Convert the public long-format training table to one row per image.

    Historical reconstruction:
        index   = image metadata columns
        columns = target_name
        values  = target
        aggfunc = first
    """

    missing = [c for c in REQUIRED_LONG_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    unexpected_targets = sorted(
        set(raw["target_name"].dropna().unique()) - set(TARGETS)
    )
    if unexpected_targets:
        raise ValueError(
            f"Unexpected target names: {unexpected_targets}"
        )

    duplicate_pairs = raw.duplicated(
        subset=["image_path", "target_name"],
        keep=False,
    )
    if duplicate_pairs.any():
        raise ValueError(
            "Duplicate image_path/target_name pairs detected; "
            "refusing to silently aggregate them."
        )

    wide = (
        raw
        .pivot_table(
            index=META_COLUMNS,
            columns="target_name",
            values="target",
            aggfunc="first",
        )
        .reset_index()
    )

    wide.columns.name = None

    missing_targets = [t for t in TARGETS if t not in wide.columns]
    if missing_targets:
        raise ValueError(
            f"Missing target columns after pivot: {missing_targets}"
        )

    wide["Sampling_Date"] = pd.to_datetime(
        wide["Sampling_Date"],
        errors="coerce",
    )
    wide["month"] = wide["Sampling_Date"].dt.month

    required_non_null = TARGETS + ["State"]

    if resolve_images:
        if dataset_path is None:
            raise ValueError(
                "dataset_path is required when resolve_images=True"
            )

        wide["_image_path"] = wide["image_path"].apply(
            lambda x: str(resolve_image_path(x, Path(dataset_path)))
        )
        required_non_null.append("_image_path")

    wide = wide.dropna(
        subset=required_non_null
    ).reset_index(drop=True)

    return wide


def load_train_data(dataset_path: Path) -> pd.DataFrame:
    """Load train.csv and reconstruct the historical image-level table."""

    dataset_path = Path(dataset_path)
    train_csv = dataset_path / "train.csv"

    if not train_csv.exists():
        raise FileNotFoundError(
            f"train.csv not found at: {train_csv}"
        )

    raw = pd.read_csv(train_csv)

    return reconstruct_wide_dataframe(
        raw,
        dataset_path=dataset_path,
        resolve_images=True,
    )


class BiomassImageDataset(Dataset):
    """PyTorch dataset for five-output biomass regression."""

    def __init__(self, dataframe: pd.DataFrame, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform
        self.y = self.df[TARGETS].values.astype("float32")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        path = self.df.loc[idx, "_image_path"]

        image = Image.open(path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        target = torch.tensor(
            self.y[idx],
            dtype=torch.float32,
        )

        return image, target
