"""
Reproduce one CNN LOSO experiment from the Biomass-LOSO-XAI study.

This is the minimal public paper-companion runner. It reproduces the
historical experimental protocol but does not claim bit-exact numerical
reproduction across hardware/software environments.

Example
-------
python scripts/reproduce_loso.py ^
    --dataset-root D:/path/to/csiro-biomass ^
    --model resnet50 ^
    --seed 42 ^
    --held-out-state NSW
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader


REPO_ROOT = Path(__file__).resolve().parents[1]

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


from src.data_preprocessing import (  # noqa: E402
    build_eval_transform,
    build_train_transform,
)
from src.dataset import (  # noqa: E402
    BiomassImageDataset,
    TARGETS,
    load_train_data,
)
from src.loso_split import make_loso_split  # noqa: E402
from src.metrics import (  # noqa: E402
    log_space_mse_torch,
    wrmsle_numpy,
)
from src.models import SUPPORTED_MODELS, build_model  # noqa: E402


STATES = ("NSW", "Tas", "Vic", "WA")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Reproduce one historical CNN LOSO run."
    )

    parser.add_argument(
        "--dataset-root",
        type=Path,
        required=True,
        help="Root containing the public CSIRO train.csv and images.",
    )

    parser.add_argument(
        "--model",
        choices=SUPPORTED_MODELS,
        required=True,
    )

    parser.add_argument(
        "--seed",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--held-out-state",
        choices=STATES,
        required=True,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs") / "paper_companion",
    )

    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--max-epochs",
        type=int,
        default=50,
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-4,
    )

    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4,
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--smoke",
        action="store_true",
        help=(
            "Infrastructure smoke test: run at most one epoch. "
            "Not a scientific reproduction result."
        ),
    )

    return parser.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    os.environ["PYTHONHASHSEED"] = str(seed)

    # Historical configuration.
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def select_device(requested: str) -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")

    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but is not available."
            )
        return torch.device("cuda")

    return torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )


def make_loaders(
    df,
    split,
    batch_size,
    num_workers,
):
    train_df = df.iloc[split.train_idx].reset_index(drop=True)
    val_df = df.iloc[split.val_idx].reset_index(drop=True)
    test_df = df.iloc[split.test_idx].reset_index(drop=True)

    train_dataset = BiomassImageDataset(
        train_df,
        transform=build_train_transform(224),
    )

    val_dataset = BiomassImageDataset(
        val_df,
        transform=build_eval_transform(224),
    )

    test_dataset = BiomassImageDataset(
        test_df,
        transform=build_eval_transform(224),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    return (
        train_loader,
        val_loader,
        test_loader,
        train_df,
        val_df,
        test_df,
    )


def train_one_epoch(
    model,
    loader,
    optimizer,
    device,
):
    model.train()

    running_loss = 0.0
    n_samples = 0

    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)

        optimizer.zero_grad(set_to_none=True)

        predictions = model(images)

        loss = log_space_mse_torch(
            predictions,
            targets,
        )

        loss.backward()
        optimizer.step()

        batch_n = images.size(0)

        running_loss += loss.item() * batch_n
        n_samples += batch_n

    return running_loss / n_samples


@torch.no_grad()
def predict(
    model,
    loader,
    device,
):
    model.eval()

    true_batches = []
    pred_batches = []

    for images, targets in loader:
        images = images.to(device)

        predictions = model(images)

        true_batches.append(
            targets.cpu().numpy()
        )
        pred_batches.append(
            predictions.cpu().numpy()
        )

    y_true = np.concatenate(
        true_batches,
        axis=0,
    )

    y_pred = np.concatenate(
        pred_batches,
        axis=0,
    )

    return y_true, y_pred


def main():
    args = parse_args()

    if args.batch_size <= 0:
        raise ValueError("batch-size must be positive.")

    if args.max_epochs <= 0:
        raise ValueError("max-epochs must be positive.")

    if args.patience <= 0:
        raise ValueError("patience must be positive.")

    set_seed(args.seed)

    device = select_device(args.device)

    df = load_train_data(
        args.dataset_root
    )

    split = make_loso_split(
        df,
        held_out_state=args.held_out_state,
        seed=args.seed,
    )

    (
        train_loader,
        val_loader,
        test_loader,
        train_df,
        val_df,
        test_df,
    ) = make_loaders(
        df,
        split,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    print("=" * 72)
    print("BIOMASS-LOSO-XAI — PAPER COMPANION")
    print("=" * 72)
    print("model            :", args.model)
    print("seed             :", args.seed)
    print("held_out_state   :", args.held_out_state)
    print("device           :", device)
    print("train_n          :", len(train_df))
    print("validation_n     :", len(val_df))
    print("test_n           :", len(test_df))
    print("targets          :", TARGETS)
    print("smoke_test       :", args.smoke)
    print("=" * 72)

    model = build_model(
        args.model,
        n_outputs=len(TARGETS),
        dropout=0.3,
    ).to(device)

    optimizer = AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    max_epochs = (
        min(args.max_epochs, 1)
        if args.smoke
        else args.max_epochs
    )

    best_val = float("inf")
    best_epoch = None
    best_state = None
    epochs_without_improvement = 0

    history = []

    start_time = time.time()

    for epoch in range(1, max_epochs + 1):
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
        )

        y_val, pred_val = predict(
            model,
            val_loader,
            device,
        )

        val_wrmsle = wrmsle_numpy(
            y_val,
            pred_val,
        )

        history.append(
            {
                "epoch": epoch,
                "train_log_mse": train_loss,
                "val_wrmsle": val_wrmsle,
            }
        )

        print(
            f"epoch={epoch:02d} "
            f"train_log_mse={train_loss:.8f} "
            f"val_wrmsle={val_wrmsle:.8f}"
        )

        if val_wrmsle < best_val:
            best_val = val_wrmsle
            best_epoch = epoch

            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

            epochs_without_improvement = 0

        else:
            epochs_without_improvement += 1

            if epochs_without_improvement >= args.patience:
                print(
                    "Early stopping at epoch",
                    epoch,
                )
                break

    if best_state is None:
        raise RuntimeError(
            "No best model state was recorded."
        )

    model.load_state_dict(best_state)

    y_test, pred_test = predict(
        model,
        test_loader,
        device,
    )

    test_wrmsle = wrmsle_numpy(
        y_test,
        pred_test,
    )

    runtime_seconds = time.time() - start_time

    fold_id = (
        f"{args.model}"
        f"_seed{args.seed}"
        f"_fold_{args.held_out_state}"
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    history_path = (
        output_dir
        / f"{fold_id}_history.csv"
    )

    predictions_path = (
        output_dir
        / f"{fold_id}_predictions.csv"
    )

    result_path = (
        output_dir
        / f"{fold_id}_result.json"
    )

    checkpoint_path = (
        output_dir
        / f"{fold_id}.pth"
    )

    pd.DataFrame(history).to_csv(
        history_path,
        index=False,
    )

    pred_table = test_df[
        ["image_path", "State"]
    ].copy()

    for i, target in enumerate(TARGETS):
        pred_table[f"true_{target}"] = (
            y_test[:, i]
        )
        pred_table[f"pred_{target}"] = (
            pred_test[:, i]
        )

    pred_table.to_csv(
        predictions_path,
        index=False,
    )

    result = {
        "fold_id": fold_id,
        "model": args.model,
        "seed": args.seed,
        "held_out_state": args.held_out_state,
        "train_n": len(train_df),
        "validation_n": len(val_df),
        "test_n": len(test_df),
        "best_epoch": best_epoch,
        "best_val_wrmsle": best_val,
        "test_wrmsle": test_wrmsle,
        "runtime_seconds": runtime_seconds,
        "device": str(device),
        "targets": TARGETS,
        "smoke_test": bool(args.smoke),
    }

    result_path.write_text(
        json.dumps(
            result,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    torch.save(
        {
            "model_state_dict": best_state,
            "model": args.model,
            "seed": args.seed,
            "held_out_state": args.held_out_state,
            "targets": TARGETS,
            "best_epoch": best_epoch,
            "best_val_wrmsle": best_val,
        },
        checkpoint_path,
    )

    print("=" * 72)
    print("RUN COMPLETE")
    print("best_epoch       :", best_epoch)
    print("best_val_wrmsle  :", best_val)
    print("test_wrmsle      :", test_wrmsle)
    print("runtime_seconds  :", runtime_seconds)
    print("output_dir       :", output_dir.resolve())

    if args.smoke:
        print(
            "STATUS           : "
            "SMOKE TEST ONLY — NOT A SCIENTIFIC RESULT"
        )

    print("=" * 72)


if __name__ == "__main__":
    main()