#!/usr/bin/env python3
"""
Train a baseline DeepESD model for NZ precipitation (RCM Emulator experiment).

Pure PyTorch training script for the ICTP summer school exercise.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import xarray as xr
from torch.utils.data import DataLoader, Dataset

from model import DeepESD


class EmulationDataset(Dataset):
    """PyTorch dataset wrapping predictor/predictand arrays."""

    def __init__(self, x_data: np.ndarray, y_data: np.ndarray) -> None:
        self.x_data = torch.from_numpy(x_data).float()
        self.y_data = torch.from_numpy(y_data).float()

    def __len__(self) -> int:
        return len(self.x_data)

    def __getitem__(self, idx: int):
        return self.x_data[idx], self.y_data[idx]


def load_training_data(data_root: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    """Load and standardize training predictors and precipitation target."""
    predictors_path = (
        data_root / "train" / "Emulator_hist_future" / "predictors"
        / "ACCESS-CM2_1961-1980_2080-2099.nc"
    )
    target_path = (
        data_root / "train" / "Emulator_hist_future" / "target"
        / "pr_tasmax_ACCESS-CM2_1961-1980_2080-2099.nc"
    )

    predictors = xr.open_dataset(predictors_path)
    target = xr.open_dataset(target_path)[["pr"]]

    mean_train = predictors.mean("time")
    std_train = predictors.std("time").where(lambda da: da != 0, other=1.0)
    x_stand = (predictors - mean_train) / std_train

    x_arr = x_stand.to_array().transpose("time", "variable", "lat", "lon").values
    y_stack = target.stack(gridpoint=("lat", "lon"))
    y_arr = y_stack["pr"].values

    stats = {
        "predictor_mean": mean_train,
        "predictor_std": std_train,
        "n_predictors": x_arr.shape[1],
        "n_outputs": y_arr.shape[1],
    }
    predictors.close()
    target.close()
    return x_arr, y_arr, stats


def _validate_model_name(name: str) -> str:
    """Reject empty names and path separators so each run maps to one folder."""
    if not name or name in {".", ".."} or "/" in name or "\\" in name:
        raise SystemExit(
            "Invalid --model-name: use a plain name without path separators "
            "(e.g. baseline_cnn or deepesd_v2)."
        )
    return name


def main() -> None:
    parser = argparse.ArgumentParser(description="Train baseline DeepESD for precipitation.")
    parser.add_argument(
        "--data-root",
        default="$WORK/NZ_domain_student",
        help="Path to NZ domain student data root (contains train/ and test/).",
    )
    parser.add_argument(
        "--model-name",
        required=True,
        help="Name for this trained model (creates outputs/<model-name>/).",
    )
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate.")
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Parent directory for named model folders (default: outputs).",
    )
    args = parser.parse_args()

    model_name = _validate_model_name(args.model_name)
    data_root = Path(os.path.expandvars(args.data_root)).expanduser()
    output_dir = Path(os.path.expandvars(args.output_dir)).expanduser() / model_name
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_arr, y_arr, stats = load_training_data(data_root)

    dataset = EmulationDataset(x_arr, y_arr)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    model = DeepESD(
        n_predictors=stats["n_predictors"],
        n_outputs=stats["n_outputs"],
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()

    print(f"Training on {device} for {args.epochs} epochs...")
    for epoch in range(args.epochs):
        epoch_loss = 0.0
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = loss_fn(outputs, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * batch_x.size(0)
        print(f"Epoch {epoch + 1}/{args.epochs} - loss: {epoch_loss / len(dataset):.6f}")

    model_path = output_dir / "model.pt"
    stats_path = output_dir / "predictor_stats.nc"
    torch.save(model.state_dict(), model_path)

    stats_ds = xr.Dataset({
        "predictor_mean": stats["predictor_mean"].to_array().rename({"variable": "predictor"}),
        "predictor_std": stats["predictor_std"].to_array().rename({"variable": "predictor"}),
    })
    stats_ds.to_netcdf(stats_path)

    meta = {
        "model_name": model_name,
        "model_path": str(model_path),
        "stats_path": str(stats_path),
        "n_predictors": stats["n_predictors"],
        "n_outputs": stats["n_outputs"],
        "grid_shape": [128, 128],
    }
    (output_dir / "training_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved model '{model_name}' under {output_dir}")
    print(f"  weights: {model_path}")
    print(f"  stats:   {stats_path}")


if __name__ == "__main__":
    main()
