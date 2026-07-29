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


def load_static_orography(
    data_root: Path, predictors: xr.Dataset, coarsen_method: str = "mean"
) -> xr.DataArray | None:
    """Load high-res orography and coarsen it to the 16x16 predictor grid.

    Static_fields.nc holds `orog` on the 128x128 target grid (not the 16x16
    predictor grid), so we block-reduce it down to 16x16 by the same factor
    as the coarse predictors before it can be used as an extra input channel.
    Returns None if the file is missing (orography is documented as optional).

    `coarsen_method` controls how each 8x8 block of high-res elevation is
    reduced to one coarse value:
      - "mean" (default): block-average. Smooths out peaks/valleys, giving
        each coarse cell a representative average elevation.
      - "max": block-maximum. Preserves the highest point in each block,
        which may better signal "this coarse cell contains a mountain" for
        orographic precipitation than a smoothed-out average would.
    """
    static_path = (
        data_root / "train" / "Emulator_hist_future" / "predictors" / "Static_fields.nc"
    )
    if not static_path.exists():
        print(f"Static_fields.nc not found at {static_path}; skipping orography channel.")
        return None

    with xr.open_dataset(static_path) as static_ds:
        orog = static_ds["orog"].load()

    n_lat_target, n_lon_target = orog.sizes["lat"], orog.sizes["lon"]
    n_lat_pred, n_lon_pred = predictors.sizes["lat"], predictors.sizes["lon"]
    if n_lat_target % n_lat_pred != 0 or n_lon_target % n_lon_pred != 0:
        raise ValueError(
            f"orog grid ({n_lat_target}x{n_lon_target}) is not an integer multiple "
            f"of the predictor grid ({n_lat_pred}x{n_lon_pred}); cannot block-reduce."
        )
    lat_factor = n_lat_target // n_lat_pred
    lon_factor = n_lon_target // n_lon_pred

    coarsen_obj = orog.coarsen(lat=lat_factor, lon=lon_factor, boundary="trim")
    if coarsen_method == "mean":
        orog_coarse = coarsen_obj.mean()
    elif coarsen_method == "max":
        orog_coarse = coarsen_obj.max()
    else:
        raise ValueError(f"Unknown coarsen_method: {coarsen_method!r} (use 'mean' or 'max').")

    # Re-attach the predictor grid's own lat/lon coordinates so this array
    # aligns exactly with the other predictor variables (avoids float
    # coordinate mismatches between the two source grids).
    orog_coarse = orog_coarse.assign_coords(lat=predictors["lat"], lon=predictors["lon"])
    orog_coarse.name = "orog"
    return orog_coarse


def load_training_data(
    data_root: Path,
    val_fraction: float = 0.2,
    use_orography: bool = True,
    orography_coarsen_method: str = "mean",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Load predictors/target and split chronologically into train/val.

    The split is time-based (last `val_fraction` of timesteps held out as
    validation) rather than random, since these are daily time series and a
    random shuffle would leak information between adjacent, highly
    correlated days. Standardization statistics (mean/std) are computed from
    the training portion only, so the validation set never leaks into the
    normalization used at inference time.

    Set `use_orography=False` to skip the orography channel entirely (e.g.
    for an apples-to-apples baseline comparison against a model that has it).
    `orography_coarsen_method` is passed through to `load_static_orography`
    ("mean" or "max").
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
        # Orography has no time dimension; broadcast it to match the
        # time-varying predictors so it can be concatenated as one more
        # variable in the same Dataset.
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

    # Stats from the training split only -- avoids validation-set leakage
    # into normalization, and matches what make_submission.py will use at
    # inference time (stats saved from a train.py run).
    mean_train = predictors_train.mean("time")
    std_train = predictors_train.std("time").where(lambda da: da != 0, other=1.0)

    def _standardize_to_array(ds: xr.Dataset) -> np.ndarray:
        x_stand = (ds - mean_train) / std_train
        return x_stand.to_array().transpose("time", "variable", "lat", "lon").values

    def _target_to_array(ds: xr.Dataset) -> np.ndarray:
        return ds.stack(gridpoint=("lat", "lon"))["pr"].values

    x_train = _standardize_to_array(predictors_train)
    x_val = _standardize_to_array(predictors_val)
    y_train = _target_to_array(target_train)
    y_val = _target_to_array(target_val)

    stats = {
        "predictor_mean": mean_train,
        "predictor_std": std_train,
        "n_predictors": x_train.shape[1],
        "n_outputs": y_train.shape[1],
        "used_orography": orog_coarse is not None,
        "n_train": n_train,
        "n_val": n_val,
    }
    predictors.close()
    target.close()
    return x_train, y_train, x_val, y_val, stats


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
        "--val-fraction",
        type=float,
        default=0.2,
        help="Fraction of timesteps (from the end) held out for validation (default: 0.2).",
    )
    parser.add_argument(
        "--no-orography",
        action="store_true",
        help="Disable the orography input channel, even if Static_fields.nc is available "
        "(useful for an apples-to-apples baseline comparison).",
    )
    parser.add_argument(
        "--orography-coarsen-method",
        choices=["mean", "max"],
        default="mean",
        help="How to reduce each 8x8 block of high-res elevation to one coarse value: "
        "'mean' (default, smooths peaks) or 'max' (preserves the highest point per block).",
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
    x_train, y_train, x_val, y_val, stats = load_training_data(
        data_root,
        val_fraction=args.val_fraction,
        use_orography=not args.no_orography,
        orography_coarsen_method=args.orography_coarsen_method,
    )
    print(
        f"Loaded {x_train.shape[1]} predictor channels "
        f"(orography included: {stats['used_orography']})"
    )
    print(f"Train timesteps: {stats['n_train']}, validation timesteps: {stats['n_val']}")

    train_dataset = EmulationDataset(x_train, y_train)
    val_dataset = EmulationDataset(x_val, y_val)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    model = DeepESD(
        n_predictors=stats["n_predictors"],
        n_outputs=stats["n_outputs"],
    ).to(device)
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
        "model_path": str(model_path),
        "stats_path": str(stats_path),
        "n_predictors": stats["n_predictors"],
        "n_outputs": stats["n_outputs"],
        "grid_shape": [128, 128],
        "used_orography": stats["used_orography"],
        "orography_coarsen_method": args.orography_coarsen_method,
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
