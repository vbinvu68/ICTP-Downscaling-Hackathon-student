#!/usr/bin/env python3
"""
Experimental training script for DeepESDOrogUpsample: injects full-resolution
(128x128) orography near the output stage, instead of coarsening it to 16x16
like the standard --model-name workflow in train.py does.

This is a SEPARATE, self-contained script from train.py by design: it is an
independent experiment, not a replacement for the working orography
pipeline. It shares only load_static_orography() (for reading the raw
128x128 elevation field, without the coarsening step) and does not touch or
depend on anything else in train.py.

If this experiment does not pan out, delete this file; nothing else in the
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

from model import DeepESDOrogUpsample
from train import load_static_orography, _validate_model_name


class EmulationDatasetWithOrog(Dataset):
    """Dataset yielding (predictors, orography, target) triples.

    Orography is a single static field shared by every sample; it is stored
    once and returned unchanged for every index rather than duplicated in
    memory per-sample.
    """

    def __init__(self, x_data: np.ndarray, orog_data: np.ndarray, y_data: np.ndarray) -> None:
        self.x_data = torch.from_numpy(x_data).float()
        # Shape (1, 128, 128): a single channel, stored once.
        self.orog = torch.from_numpy(orog_data).float().unsqueeze(0)
        self.y_data = torch.from_numpy(y_data).float()

    def __len__(self) -> int:
        return len(self.x_data)

    def __getitem__(self, idx: int):
        return self.x_data[idx], self.orog, self.y_data[idx]


def load_training_data_hires_orog(
    data_root: Path, val_fraction: float = 0.2
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Load predictors/target for DeepESDOrogUpsample.

    Unlike train.py's load_training_data, orography here is kept at its
    native 128x128 resolution (no coarsening) and is standardized
    separately, since it is injected inside the model near the output
    stage rather than concatenated with the 16x16 atmospheric predictors.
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

    static_path = (
        data_root / "train" / "Emulator_hist_future" / "predictors" / "Static_fields.nc"
    )
    if not static_path.exists():
        raise SystemExit(
            f"Static_fields.nc not found at {static_path}; this script requires "
            "full-resolution orography and has no baseline fallback (use train.py "
            "with --no-orography for a model that doesn't need it)."
        )
    with xr.open_dataset(static_path) as static_ds:
        orog_hires = static_ds["orog"].load()  # (lat=128, lon=128), no time dimension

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
        return ds["pr"].values  # (time, lat=128, lon=128) -- kept as a spatial map,
        # not flattened, since DeepESDOrogUpsample outputs a spatial map directly.

    x_train = _standardize_to_array(predictors_train)
    x_val = _standardize_to_array(predictors_val)
    y_train = _target_to_array(target_train)
    y_val = _target_to_array(target_val)

    # Standardize orography using its own spatial mean/std (it has no time
    # dimension, so this is a single scalar mean/std over the 128x128 field,
    # not a per-pixel standardization -- keeps its relative spatial pattern
    # intact while putting it on a similar numeric scale to the other
    # standardized inputs).
    orog_mean = float(orog_hires.mean())
    orog_std = float(orog_hires.std())
    if orog_std == 0:
        orog_std = 1.0
    orog_stand = ((orog_hires - orog_mean) / orog_std).values  # (128, 128)

    stats = {
        "predictor_mean": mean_train,
        "predictor_std": std_train,
        "orog_mean": orog_mean,
        "orog_std": orog_std,
        "n_predictors": x_train.shape[1],
        "n_train": n_train,
        "n_val": n_val,
    }
    predictors.close()
    target.close()
    return x_train, orog_stand, y_train, x_val, y_val, stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train DeepESDOrogUpsample (full-res orography injected near output)."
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
    x_train, orog_stand, y_train, x_val, y_val, stats = load_training_data_hires_orog(
        data_root, val_fraction=args.val_fraction
    )
    print(
        f"Loaded {x_train.shape[1]} atmospheric predictor channels "
        f"+ 1 full-resolution (128x128) orography channel."
    )
    print(f"Train timesteps: {stats['n_train']}, validation timesteps: {stats['n_val']}")

    train_dataset = EmulationDatasetWithOrog(x_train, orog_stand, y_train)
    val_dataset = EmulationDatasetWithOrog(x_val, orog_stand, y_val)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    model = DeepESDOrogUpsample(n_predictors=stats["n_predictors"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()

    print(f"Training on {device} for {args.epochs} epochs...")
    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        for batch_x, batch_orog, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_orog = batch_orog.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            outputs = model(batch_x, batch_orog)
            loss = loss_fn(outputs, batch_y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * batch_x.size(0)
        train_loss /= len(train_dataset)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch_x, batch_orog, batch_y in val_loader:
                batch_x = batch_x.to(device)
                batch_orog = batch_orog.to(device)
                batch_y = batch_y.to(device)
                outputs = model(batch_x, batch_orog)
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
    stats_ds.attrs["orog_mean"] = stats["orog_mean"]
    stats_ds.attrs["orog_std"] = stats["orog_std"]
    stats_ds.to_netcdf(stats_path)

    meta = {
        "model_name": model_name,
        "model_class": "DeepESDOrogUpsample",
        "model_path": str(model_path),
        "stats_path": str(stats_path),
        "n_predictors": stats["n_predictors"],
        "grid_shape": [128, 128],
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
