#!/usr/bin/env python3
"""
Generate a single-NetCDF submission for Perfect Interpolation (2041-2060).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import xarray as xr

from model import DeepESD


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a precipitation submission NetCDF.")
    parser.add_argument(
        "--data-root",
        default="/leonardo/home/userexternal/jgonzal4/NZ_domain_student",
        help="Path to NZ domain student data root.",
    )
    parser.add_argument("--model-dir", default="outputs", help="Directory with model.pt and stats.")
    parser.add_argument("--team-name", required=True, help="Team name (used for output filename).")
    parser.add_argument("--output-dir", default="submissions", help="Directory for submission file.")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    model_dir = Path(args.model_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((model_dir / "training_meta.json").read_text())
    stats = xr.open_dataset(model_dir / "predictor_stats.nc")

    predictors_path = (
        data_root / "test" / "mid_century" / "predictors" / "perfect"
        / "ACCESS-CM2_2041-2060.nc"
    )
    reference_path = (
        data_root / "train" / "Emulator_hist_future" / "target"
        / "pr_tasmax_ACCESS-CM2_1961-1980_2080-2099.nc"
    )

    predictors = xr.open_dataset(predictors_path)
    reference = xr.open_dataset(reference_path)

    mean = stats["predictor_mean"].to_dataset(dim="predictor")
    std = stats["predictor_std"].to_dataset(dim="predictor")
    std = std.where(std != 0, other=1.0)
    x_stand = (predictors - mean) / std
    x_arr = x_stand.to_array().transpose("time", "variable", "lat", "lon").values

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DeepESD(
        n_predictors=int(meta["n_predictors"]),
        n_outputs=int(meta["n_outputs"]),
    ).to(device)
    model.load_state_dict(torch.load(model_dir / "model.pt", map_location=device))
    model.eval()

    preds = []
    batch_size = 64
    with torch.no_grad():
        for start in range(0, len(x_arr), batch_size):
            batch = torch.from_numpy(x_arr[start:start + batch_size]).float().to(device)
            outputs = model(batch).cpu().numpy()
            preds.append(outputs)
    y_pred = np.concatenate(preds, axis=0)
    y_pred = np.clip(y_pred, 0.0, None)

    grid_shape = meta["grid_shape"]
    pr_field = y_pred.reshape(len(predictors["time"]), grid_shape[0], grid_shape[1])

    submission = xr.Dataset(
        {
            "pr": (("time", "lat", "lon"), pr_field.astype(np.float64)),
        },
        coords={
            "time": predictors["time"],
            "lat": reference["lat"],
            "lon": reference["lon"],
        },
        attrs={
            "title": "ICTP Summer School submission",
            "team_name": args.team_name,
            "experiment": "Emulator_hist_future",
            "evaluation_experiment": "Perfect_interpolation",
            "variable": "pr",
            "units": "mm/day",
        },
    )

    out_path = output_dir / f"{args.team_name}.nc"
    submission.to_netcdf(out_path)
    print(f"Wrote submission to {out_path}")

    predictors.close()
    reference.close()
    stats.close()


if __name__ == "__main__":
    main()
