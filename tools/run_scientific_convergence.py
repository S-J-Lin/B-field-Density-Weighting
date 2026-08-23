#!/usr/bin/env python3
"""Benchmark polarization-angle convergence against high-resolution maps.

The study varies x resolution, y resolution, LOS resolution, map field of
view, and LOS extent.  Reference Q/U are interpolated onto each candidate's
native pixel centers before axial PA statistics are calculated.  No magnetic
field or production forward-model code is modified.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import gc
import io
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

PACKAGE_DIR = Path(__file__).resolve().parents[1]
if str(PACKAGE_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGE_DIR))

import package_Bfield_DensityWeight as dw


def _base_config() -> dw.ModelConfig:
    """Scientifically representative HOPS-370-like thin-emission setup."""
    return dw.ModelConfig(
        quick_test=False,
        nx=96,
        ny=96,
        n_los=320,
        map_half_size_au=1600.0,
        los_half_size_au=2000.0,
        polaris_center_sampling=True,
        radiative_transfer_mode="thin",
        observing_frequency_hz=None,
        observing_wavelength_m=1.0e-3,
        torus_r_distance=100.0,
        ratio=0.7,
        misalignment_angle_deg=30.0,
        q=1.02,
        inclination_deg=74.0,
        position_angle_deg=0.0,
        viewing_angle_deg=0.0,
        postprocess_rotation_deg=0.0,
        postprocess_nx=None,
        postprocess_ny=None,
        beam_sigma_x_pixels=None,
        beam_sigma_y_pixels=None,
    )


def _run(config: dw.ModelConfig) -> tuple[dict, float]:
    start = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        result = dw.compute_polarization_maps(config, return_stages=True)
    runtime = time.perf_counter() - start
    native = result["native"]
    maps = {name: np.asarray(native[name], dtype=np.float64) for name in ("I", "Q", "U")}
    maps["x"] = np.asarray(result["x_sky"], dtype=np.float64)
    maps["y"] = np.asarray(result["y_sky"], dtype=np.float64)
    return maps, runtime


def _metrics(candidate: dict, reference: dict, low_p_fraction: float) -> dict:
    points = np.stack(
        np.meshgrid(candidate["x"], candidate["y"], indexing="ij"), axis=-1
    ).reshape(-1, 2)
    ref_values = {}
    for name in ("I", "Q", "U"):
        interpolator = RegularGridInterpolator(
            (reference["x"], reference["y"]),
            reference[name],
            bounds_error=False,
            fill_value=np.nan,
        )
        ref_values[name] = interpolator(points).reshape(candidate[name].shape)

    candidate_p = np.hypot(candidate["Q"], candidate["U"])
    reference_p = np.hypot(ref_values["Q"], ref_values["U"])
    valid = (
        np.isfinite(candidate["Q"])
        & np.isfinite(candidate["U"])
        & np.isfinite(ref_values["Q"])
        & np.isfinite(ref_values["U"])
        & (candidate_p > low_p_fraction*np.nanmax(candidate_p))
        & (reference_p > low_p_fraction*np.nanmax(reference_p))
    )
    candidate_pa = 0.5*np.arctan2(candidate["U"], candidate["Q"])
    reference_pa = 0.5*np.arctan2(ref_values["U"], ref_values["Q"])
    residual = np.abs(np.rad2deg(dw.axial_pa_difference(candidate_pa, reference_pa)))[valid]
    candidate_qu = np.stack([candidate["Q"], candidate["U"]], axis=-1)[valid]
    reference_qu = np.stack([ref_values["Q"], ref_values["U"]], axis=-1)[valid]
    denominator = float(np.sum(candidate_qu*candidate_qu))
    scale = float(np.sum(candidate_qu*reference_qu)/denominator) if denominator > 0 else np.nan
    qu_relative_rms = float(
        np.sqrt(np.mean((scale*candidate_qu-reference_qu)**2))
        / max(np.sqrt(np.mean(reference_qu**2)), np.finfo(float).tiny)
    )
    return {
        "valid_pixels": int(valid.sum()),
        "median_abs_pa_deg": float(np.median(residual)),
        "p90_abs_pa_deg": float(np.percentile(residual, 90.0)),
        "max_abs_pa_deg": float(np.max(residual)),
        "best_qu_scale": scale,
        "qu_relative_rms": qu_relative_rms,
    }


def run_study(low_p_fraction: float = 1.0e-3) -> dict:
    base = _base_config()
    references: dict[str, tuple[dw.ModelConfig, dict, float]] = {}
    rows = []

    reference_configs = {
        "grid": base,
        "map_half": replace(base, nx=112, ny=112, map_half_size_au=2000.0),
        "los_half": replace(base, n_los=384, los_half_size_au=2400.0),
    }
    for category, config in reference_configs.items():
        maps, runtime = _run(config)
        references[category] = (config, maps, runtime)

    candidates = []
    for nx in (48, 64, 80):
        candidates.append(("nx", f"nx={nx}", replace(base, nx=nx), "grid"))
    for ny in (48, 64, 80):
        candidates.append(("ny", f"ny={ny}", replace(base, ny=ny), "grid"))
    for n_los in (80, 120, 160, 200, 240):
        candidates.append(("n_los", f"n_los={n_los}", replace(base, n_los=n_los), "grid"))
    candidates.append((
        "production", "100x100x200",
        replace(base, nx=100, ny=100, n_los=200),
        "grid",
    ))
    for nx, ny, n_los in ((64, 64, 120), (80, 80, 160), (80, 80, 200)):
        candidates.append((
            "mcmc", f"{nx}x{ny}x{n_los}",
            replace(base, nx=nx, ny=ny, n_los=n_los),
            "grid",
        ))

    # Hold physical pixel size close to the broad reference while changing FOV.
    for half_size, pixels in ((1200.0, 67), (1600.0, 90)):
        candidates.append((
            "map_half", f"map_half={half_size:g}",
            replace(base, nx=pixels, ny=pixels, map_half_size_au=half_size),
            "map_half",
        ))

    # Hold LOS sample width at 12.5 au while changing the integrated extent.
    for half_size, samples in ((1000.0, 160), (1500.0, 240), (2000.0, 320)):
        candidates.append((
            "los_half", f"los_half={half_size:g}",
            replace(base, n_los=samples, los_half_size_au=half_size),
            "los_half",
        ))

    for category, setting, config, reference_name in candidates:
        maps, runtime = _run(config)
        metrics = _metrics(maps, references[reference_name][1], low_p_fraction)
        rows.append({
            "category": category,
            "setting": setting,
            "nx": config.nx,
            "ny": config.ny,
            "n_los": config.n_los,
            "map_half_au": config.map_half_size_au,
            "los_half_au": config.los_half_size_au,
            "runtime_s": runtime,
            "reference": reference_name,
            **metrics,
        })
        del maps
        gc.collect()

    for name, (config, _, runtime) in references.items():
        rows.append({
            "category": name,
            "setting": "REFERENCE",
            "nx": config.nx,
            "ny": config.ny,
            "n_los": config.n_los,
            "map_half_au": config.map_half_size_au,
            "los_half_au": config.los_half_size_au,
            "runtime_s": runtime,
            "reference": name,
            "valid_pixels": config.nx*config.ny,
            "median_abs_pa_deg": 0.0,
            "p90_abs_pa_deg": 0.0,
            "max_abs_pa_deg": 0.0,
            "best_qu_scale": 1.0,
            "qu_relative_rms": 0.0,
        })
    return {
        "description": "HOPS-370-like thin-emission scientific convergence study",
        "low_p_fraction": low_p_fraction,
        "base_config": asdict(base),
        "rows": rows,
    }


def _print_table(report: dict) -> None:
    print("category  setting             grid          runtime  medianPA  p90PA   maxPA   QU-rms")
    for row in report["rows"]:
        grid = f'{row["nx"]}x{row["ny"]}x{row["n_los"]}'
        print(
            f'{row["category"]:<9} {row["setting"]:<19} {grid:<13} '
            f'{row["runtime_s"]:7.3f}s {row["median_abs_pa_deg"]:8.3f} '
            f'{row["p90_abs_pa_deg"]:7.3f} {row["max_abs_pa_deg"]:7.2f} '
            f'{row["qu_relative_rms"]:7.4f}'
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--low-p-fraction", type=float, default=1.0e-3)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    report = run_study(args.low_p_fraction)
    _print_table(report)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.csv is not None:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(report["rows"][0]))
            writer.writeheader()
            writer.writerows(report["rows"])


if __name__ == "__main__":
    main()
