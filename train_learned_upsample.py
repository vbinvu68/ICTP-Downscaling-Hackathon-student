#!/usr/bin/env python3
"""
Training script for DeepESDLearnedUpsample: DeepESD with a learned
(ConvTranspose2d-based) upsampling path instead of the baseline's
flatten-to-dense output layer.

This is a SEPARATE, self-contained script from train.py by design, since
DeepESDLearnedUpsample outputs a spatial (128, 128) map directly rather than
a flattened (16384,) vector like DeepESD does -- the target data therefore
needs to stay as a spatial map instead of being flattened via
`target.stack(gridpoint=...)`, which is what train.py's load_training_data
does. Everything else (predictor loading, orography coarsening, train/val
split, standardization) mirrors train.py's load_training_data exactly, so
results are directly comparable.

If this variant does not pan out, delete this file; nothing else in the
repo depends on it.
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

from model import DeepESDLearnedUpsample
from train import load_static_orography, _validate_model_name


class EmulationDatasetSpatial(Dataset):
    """Like train.py's EmulationDataset, but targets stay as (lat, lon) maps
    instead of being flattened to a single gridpoint vector."""

    def __init__(self, x_data: np.ndarray, y_data: np.ndarray) -> None:
        self.x_data = torch.from_numpy(x_data).float()
        self.y_data = torch.from_numpy(y_data).float()  # (N, lat, lon)

    def __len__(self) -> int:
        return len(self.x_data)

    def __getitem__(self, idx: int):
        return self.x_data[idx], self.y_data[idx]


def load_training_data_spatial(
    data_root: Path,
    val_fraction: float = 0.2,
    use_orography: bool = True,
    orography_coarsen_method: str = "max",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Same as train.py's load_training_data, except the target arrays keep
    their native (time, lat, lon) spatial shape instead of being flattened
    to (time, gridpoint) -- required for DeepESDLearnedUpsample, which
    outputs a spatial map directly rather than a flat vector.
    """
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

    orog_coarse = (
        load_static_orography(data_root, predictors, coarsen_method=orography_coarsen_method)
        if use_orography
        else None
    )
    if orog_coarse is not None:
        orog_broadcast = orog_coarse.broadcast_like(predictors["time"])
        predictors = predictors.assign(orog=orog_broadcast)

    n_time = predictors.sizes["time"]
    n_val = int(round(n_time * val_fraction))
    n_train = n_time - n_val
    if n_train <= 0 or n_val <= 0:
        raise ValueError(
            f"val_fraction={val_fraction} leaves an empty split for "
            f"n_time={n_time} (n_train={n_train}, n_val={n_val})."
        )

    predictors_train = predictors.isel(time=slice(0, n_train))
    predictors_val = predictors.isel(time=slice(n_train, None))
    target_train = target.isel(time=slice(0, n_train))
    target_val = target.isel(time=slice(n_train, None))

    mean_train = predictors_train.mean("time")
    std_train = predictors_train.std("time").where(lambda da: da != 0, other=1.0)

    def _standardize_to_array(ds: xr.Dataset) -> np.ndarray:
        x_stand = (ds - mean_train) / std_train
        return x_stand.to_array().transpose("time", "variable", "lat", "lon").values

    def _target_to_array(ds: xr.Dataset) -> np.ndarray:
        # Kept as (time, lat, lon) -- NOT flattened -- since
        # DeepESDLearnedUpsample outputs a spatial map directly.
        return ds["pr"].values

    x_train = _standardize_to_array(predictors_train)
    x_val = _standardize_to_array(predictors_val)
    y_train = _target_to_array(target_train)
    y_val = _target_to_array(target_val)

    stats = {
        "predictor_mean": mean_train,
        "predictor_std": std_train,
        "n_predictors": x_train.shape[1],
        "used_orography": orog_coarse is not None,
        "orography_coarsen_method": orography_coarsen_method,
        "n_train": n_train,
        "n_val": n_val,
    }
    predictors.close()
    target.close()
    return x_train, y_train, x_val, y_val, stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train DeepESDLearnedUpsample (learned ConvTranspose2d upsampling path)."
    )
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
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate.")
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.2,
        help="Fraction of timesteps (from the end) held out for validation (default: 0.2).",
    )
    parser.add_argument(
        "--no-orography",
        action="store_true",
        help="Disable the orography input channel.",
    )
    parser.add_argument(
        "--orography-coarsen-method",
        choices=["mean", "max"],
        default="max",
        help="How to coarsen orography to 16x16 ('max' matches the best result found so far).",
    )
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
    x_train, y_train, x_val, y_val, stats = load_training_data_spatial(
        data_root,
        val_fraction=args.val_fraction,
        use_orography=not args.no_orography,
        orography_coarsen_method=args.orography_coarsen_method,
    )
    print(
        f"Loaded {x_train.shape[1]} predictor channels "
        f"(orography included: {stats['used_orography']}, "
        f"coarsen method: {stats['orography_coarsen_method']})"
    )
    print(f"Train timesteps: {stats['n_train']}, validation timesteps: {stats['n_val']}")

    train_dataset = EmulationDatasetSpatial(x_train, y_train)
    val_dataset = EmulationDatasetSpatial(x_val, y_val)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    model = DeepESDLearnedUpsample(n_predictors=stats["n_predictors"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()

    print(f"Training on {device} for {args.epochs} epochs...")
    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = loss_fn(outputs, batch_y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * batch_x.size(0)
        train_loss /= len(train_dataset)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)
                outputs = model(batch_x)
                loss = loss_fn(outputs, batch_y)
                val_loss += loss.item() * batch_x.size(0)
        val_loss /= len(val_dataset)

        print(
            f"Epoch {epoch + 1}/{args.epochs} - "
            f"train_loss: {train_loss:.6f} - val_loss: {val_loss:.6f}"
        )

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
        "model_class": "DeepESDLearnedUpsample",
        "model_path": str(model_path),
        "stats_path": str(stats_path),
        "n_predictors": stats["n_predictors"],
        "grid_shape": [128, 128],
        "used_orography": stats["used_orography"],
        "orography_coarsen_method": stats["orography_coarsen_method"],
        "n_train": stats["n_train"],
        "n_val": stats["n_val"],
        "final_train_loss": train_loss,
        "final_val_loss": val_loss,
    }
    (output_dir / "training_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved model '{model_name}' under {output_dir}")
    print(f"  weights: {model_path}")
    print(f"  stats:   {stats_path}")


if __name__ == "__main__":
    main()
