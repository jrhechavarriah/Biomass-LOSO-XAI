import pandas as pd
import pytest

from src.dataset import (
    META_COLUMNS,
    TARGETS,
    reconstruct_wide_dataframe,
)


def make_long_dataframe():
    metadata = {
        "Sampling_Date": "2025-01-15",
        "State": "NSW",
        "Species": "Mixed",
        "Pre_GSHH_NDVI": 0.55,
        "Height_Ave_cm": 12.0,
    }

    rows = []

    for image_number in range(2):
        image_path = f"train/ID{image_number}.jpg"

        for target_number, target_name in enumerate(TARGETS):
            rows.append(
                {
                    "sample_id": (
                        f"ID{image_number}_{target_name}"
                    ),
                    "image_path": image_path,
                    **metadata,
                    "target_name": target_name,
                    "target": float(
                        10 * image_number + target_number
                    ),
                }
            )

    return pd.DataFrame(rows)


def test_target_order_matches_historical_protocol():
    assert TARGETS == [
        "Dry_Clover_g",
        "Dry_Dead_g",
        "Dry_Green_g",
        "Dry_Total_g",
        "GDM_g",
    ]


def test_long_to_wide_reconstruction():
    raw = make_long_dataframe()

    wide = reconstruct_wide_dataframe(
        raw,
        resolve_images=False,
    )

    assert len(raw) == 10
    assert len(wide) == 2
    assert wide["image_path"].nunique() == 2

    for target in TARGETS:
        assert target in wide.columns
        assert wide[target].notna().all()


def test_target_values_preserved():
    raw = make_long_dataframe()

    wide = reconstruct_wide_dataframe(
        raw,
        resolve_images=False,
    )

    first = wide.loc[
        wide["image_path"] == "train/ID0.jpg"
    ].iloc[0]

    assert first["Dry_Clover_g"] == 0.0
    assert first["Dry_Dead_g"] == 1.0
    assert first["Dry_Green_g"] == 2.0
    assert first["Dry_Total_g"] == 3.0
    assert first["GDM_g"] == 4.0


def test_duplicate_image_target_pair_is_rejected():
    raw = make_long_dataframe()

    raw = pd.concat(
        [raw, raw.iloc[[0]]],
        ignore_index=True,
    )

    with pytest.raises(
        ValueError,
        match="Duplicate image_path/target_name",
    ):
        reconstruct_wide_dataframe(
            raw,
            resolve_images=False,
        )


def test_missing_required_column_is_rejected():
    raw = make_long_dataframe().drop(
        columns=["State"]
    )

    with pytest.raises(
        ValueError,
        match="Missing required columns",
    ):
        reconstruct_wide_dataframe(
            raw,
            resolve_images=False,
        )


def test_unexpected_target_is_rejected():
    raw = make_long_dataframe()

    raw.loc[0, "target_name"] = "UNKNOWN_TARGET"

    with pytest.raises(
        ValueError,
        match="Unexpected target names",
    ):
        reconstruct_wide_dataframe(
            raw,
            resolve_images=False,
        )


def test_historical_metadata_columns():
    assert META_COLUMNS == [
        "image_path",
        "Sampling_Date",
        "State",
        "Species",
        "Pre_GSHH_NDVI",
        "Height_Ave_cm",
    ]