#!/usr/bin/env python3
"""
Validate a student submission NetCDF before sending it to the organizers.

Standalone checker — does not depend on the professor evaluation package.
Reference lat/lon are taken from the training target under --data-root.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

import numpy as np
import xarray as xr

VARIABLE = "pr"
EXPECTED_TIME_STEPS = 7300
SPATIAL_SHAPE = (128, 128)
TRAIN_TARGET_REL = Path(
    "train/Emulator_hist_future/target/pr_tasmax_ACCESS-CM2_1961-1980_2080-2099.nc"
)


class IssueSeverity(str, Enum):
    ERROR = "error"
    WARNING = "warning"


@dataclass
class ValidationIssue:
    code: str
    message: str
    severity: IssueSeverity = IssueSeverity.ERROR


@dataclass
class SubmissionValidationReport:
    submission_path: Path
    team_name: str
    is_valid: bool
    issues: list[ValidationIssue] = field(default_factory=list)

    @property
    def error_count(self) -> int:
        return sum(1 for issue in self.issues if issue.severity == IssueSeverity.ERROR)

    @property
    def warning_count(self) -> int:
        return sum(1 for issue in self.issues if issue.severity == IssueSeverity.WARNING)


def load_reference_grid(data_root: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load lat/lon from the training target (student-facing data)."""
    path = data_root / TRAIN_TARGET_REL
    if not path.exists():
        raise FileNotFoundError(f"Training target not found: {path}")
    with xr.open_dataset(path) as ds:
        return ds["lat"].values.copy(), ds["lon"].values.copy()


def validate(submission_path: str | Path, data_root: Path) -> SubmissionValidationReport:
    """Validate a submission file against the hackathon format."""
    path = Path(submission_path).expanduser().resolve()
    team_name = path.stem
    issues: list[ValidationIssue] = []

    if not path.exists():
        issues.append(ValidationIssue(
            code="FILE_NOT_FOUND",
            message=f"Submission file not found: {path}",
        ))
        return SubmissionValidationReport(path, team_name, False, issues)

    if path.suffix.lower() != ".nc":
        issues.append(ValidationIssue(
            code="INVALID_EXTENSION",
            message="Submission must be a NetCDF file (.nc).",
        ))

    try:
        ds = xr.open_dataset(path)
    except Exception as exc:
        issues.append(ValidationIssue(
            code="UNREADABLE_NETCDF",
            message=f"Could not open NetCDF: {exc}",
        ))
        return SubmissionValidationReport(path, team_name, False, issues)

    try:
        if VARIABLE not in ds:
            issues.append(ValidationIssue(
                code="MISSING_VARIABLE",
                message=f"Required variable '{VARIABLE}' not found.",
            ))
        else:
            da = ds[VARIABLE]
            for dim in ("time", "lat", "lon"):
                if dim not in da.dims:
                    issues.append(ValidationIssue(
                        code="INVALID_DIMENSIONS",
                        message=(
                            f"Variable '{VARIABLE}' must have dims (time, lat, lon); "
                            f"missing '{dim}'."
                        ),
                    ))

            if "time" in da.dims and da.sizes.get("time", 0) == 0:
                issues.append(ValidationIssue(
                    code="EMPTY_TIME",
                    message="Time dimension is empty.",
                ))
            elif da.sizes.get("time", 0) != EXPECTED_TIME_STEPS:
                issues.append(ValidationIssue(
                    code="TIME_LENGTH_MISMATCH",
                    message=(
                        f"Expected {EXPECTED_TIME_STEPS} time steps, "
                        f"found {da.sizes.get('time', 0)}."
                    ),
                ))

            expected_lat, expected_lon = SPATIAL_SHAPE
            if da.sizes.get("lat", 0) != expected_lat or da.sizes.get("lon", 0) != expected_lon:
                issues.append(ValidationIssue(
                    code="SPATIAL_SHAPE_MISMATCH",
                    message=(
                        f"Expected spatial shape ({expected_lat}, {expected_lon}), "
                        f"found ({da.sizes.get('lat', 0)}, {da.sizes.get('lon', 0)})."
                    ),
                ))

            if "lat" not in ds.coords or "lon" not in ds.coords:
                issues.append(ValidationIssue(
                    code="MISSING_COORDS",
                    message="Submission must include lat and lon coordinates.",
                    severity=IssueSeverity.WARNING,
                ))
            else:
                try:
                    ref_lat, ref_lon = load_reference_grid(data_root)
                    lat_close = np.allclose(ds["lat"].values, ref_lat, atol=1e-3)
                    lon_close = np.allclose(ds["lon"].values, ref_lon, atol=1e-3)
                    if not lat_close or not lon_close:
                        issues.append(ValidationIssue(
                            code="COORD_MISMATCH",
                            message="lat/lon coordinates do not match the reference grid.",
                        ))
                except FileNotFoundError as exc:
                    issues.append(ValidationIssue(
                        code="REFERENCE_UNAVAILABLE",
                        message=f"{exc}; skipping coordinate check.",
                        severity=IssueSeverity.WARNING,
                    ))

            try:
                sample = float(da.isel(time=0, lat=0, lon=0).values)
                if not np.isfinite(sample):
                    issues.append(ValidationIssue(
                        code="NON_FINITE_DATA",
                        message="Submission contains non-finite values at sample location.",
                        severity=IssueSeverity.WARNING,
                    ))
            except Exception as exc:
                issues.append(ValidationIssue(
                    code="DATA_READ_ERROR",
                    message=f"Could not read sample value: {exc}",
                ))

            arr = da.values
            if np.all(~np.isfinite(arr)):
                issues.append(ValidationIssue(
                    code="ALL_NAN",
                    message="Submission variable is entirely non-finite.",
                ))

            finite = arr[np.isfinite(arr)]
            if finite.size > 0:
                if finite.min() < -1.0:
                    issues.append(ValidationIssue(
                        code="IMPLAUSIBLE_VALUES",
                        message=(
                            f"Minimum precipitation value ({finite.min():.2f}) is implausible."
                        ),
                        severity=IssueSeverity.WARNING,
                    ))
                if finite.max() > 2000.0:
                    issues.append(ValidationIssue(
                        code="IMPLAUSIBLE_VALUES",
                        message=(
                            f"Maximum precipitation value ({finite.max():.2f}) is implausible."
                        ),
                        severity=IssueSeverity.WARNING,
                    ))
    finally:
        ds.close()

    error_count = sum(1 for issue in issues if issue.severity == IssueSeverity.ERROR)
    return SubmissionValidationReport(path, team_name, error_count == 0, issues)


def format_report(report: SubmissionValidationReport) -> str:
    """Return a human-readable validation report."""
    lines = [
        f"Submission: {report.submission_path.name}",
        f"Team: {report.team_name}",
        f"Status: {'VALID' if report.is_valid else 'INVALID'}",
        f"Errors: {report.error_count}, Warnings: {report.warning_count}",
    ]
    if report.issues:
        lines.append("Issues:")
        for issue in report.issues:
            lines.append(f"  [{issue.severity.value.upper()}] {issue.code}: {issue.message}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate a submission NetCDF file before sending it to the organizers.",
    )
    parser.add_argument("submission", help="Path to submission NetCDF.")
    parser.add_argument(
        "--data-root",
        default="$WORK/NZ_domain_student",
        help="Path to NZ domain student data root (used for reference lat/lon from training target).",
    )
    args = parser.parse_args()

    submission = Path(os.path.expandvars(args.submission)).expanduser()
    data_root = Path(os.path.expandvars(args.data_root)).expanduser()
    report = validate(submission, data_root)
    print(format_report(report))
    sys.exit(0 if report.is_valid else 1)


if __name__ == "__main__":
    main()
