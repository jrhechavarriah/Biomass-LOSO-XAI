from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn
from torchvision import models

from src.data_preprocessing import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    build_eval_transform,
    build_train_transform,
)
from src.loso_split import make_loso_split
from src.metrics import log_space_mse_torch, wrmsle_numpy


def test_metric_identity():
    y = np.array([[1.0, 2.0, 3.0, 4.0, 5.0]])
    assert wrmsle_numpy(y, y) == 0.0


def test_metric_matches_historical_expression():
    y_true = np.array(
        [
            [0.0, 10.0, 20.0, 30.0, 40.0],
            [5.0, 15.0, 25.0, 35.0, 45.0],
        ]
    )
    y_pred = np.array(
        [
            [1.0, 9.0, 22.0, 28.0, 41.0],
            [4.0, 17.0, 23.0, 38.0, 44.0],
        ]
    )

    observed = wrmsle_numpy(y_true, y_pred)

    expected = float(
        np.sqrt(
            np.mean(
                (
                    np.log1p(y_pred + 1e-8)
                    - np.log1p(y_true + 1e-8)
                )
                ** 2
            )
        )
    )

    assert observed == expected


def test_training_objective():
    prediction = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0]])
    target = torch.tensor([[1.5, 2.5, 3.5, 4.5, 5.5]])

    observed = log_space_mse_torch(prediction, target)
    expected = torch.mean(
        (torch.log1p(prediction) - torch.log1p(target)) ** 2
    )

    assert torch.equal(observed, expected)


def test_preprocessing_protocol():
    train = build_train_transform()
    evaluation = build_eval_transform()

    assert train.transforms[0].size == (224, 224)
    assert train.transforms[1].p == 0.5
    assert train.transforms[2].p == 0.2
    assert tuple(train.transforms[3].degrees) == (-10.0, 10.0)

    assert list(train.transforms[-1].mean) == IMAGENET_MEAN
    assert list(train.transforms[-1].std) == IMAGENET_STD

    assert evaluation.transforms[0].size == (224, 224)
    assert len(evaluation.transforms) == 3


def test_architecture_dimensions():
    resnet = models.resnet50(weights=None)
    efficientnet = models.efficientnet_b0(weights=None)

    assert resnet.fc.in_features == 2048
    assert efficientnet.classifier[1].in_features == 1280


def test_expected_regression_head():
    head_2048 = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(2048, 5),
        nn.Softplus(),
    )

    assert isinstance(head_2048[0], nn.Dropout)
    assert head_2048[0].p == 0.3
    assert head_2048[1].in_features == 2048
    assert head_2048[1].out_features == 5
    assert isinstance(head_2048[2], nn.Softplus)


def test_loso_split_is_disjoint_and_seeded():
    df = pd.DataFrame(
        {
            "State": (
                ["NSW"] * 3
                + ["Tas"] * 4
                + ["Vic"] * 5
                + ["WA"] * 3
            )
        }
    )

    a = make_loso_split(df, "NSW", 42)
    b = make_loso_split(df, "NSW", 42)
    c = make_loso_split(df, "NSW", 123)

    assert set(a.train_idx).isdisjoint(a.val_idx)
    assert set(a.train_idx).isdisjoint(a.test_idx)
    assert set(a.val_idx).isdisjoint(a.test_idx)

    assert set(df.iloc[a.test_idx]["State"]) == {"NSW"}
    assert set(df.iloc[a.train_idx]["State"]) == {"Tas", "Vic", "WA"}

    assert np.array_equal(a.train_idx, b.train_idx)
    assert np.array_equal(a.val_idx, b.val_idx)

    assert not np.array_equal(a.val_idx, c.val_idx)
    assert np.array_equal(a.test_idx, c.test_idx)
