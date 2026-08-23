#!/usr/bin/env python3
"""Performance and numerical-equivalence benchmark for local MCMC maps."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

PACKAGE_DIR = Path(__file__).resolve().parents[1]
if str(PACKAGE_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGE_DIR))

import package_Bfield_DensityWeight as dw


def representative_config() -> dw.ModelConfig:
    sigma_major = (0.888/0.08)/(2.0*np.sqrt(2.0*np.log(2.0)))
    sigma_minor = (0.645/0.08)/(2.0*np.sqrt(2.0*np.log(2.0)))
    return dw.ModelConfig(
        quick_test=False,
        nx=100,
        ny=100,
        n_los=200,
        map_half_size_au=1600.0,
        los_half_size_au=2000.0,
        polaris_center_sampling=True,
        observing_frequency_hz=None,
        observing_wavelength_m=1.0e-3,
        torus_r_distance=100.0,
        ratio=0.7,
        misalignment_angle_deg=30.0,
        q=1.02,
        inclination_deg=74.0,
        p0=0.15,
        postprocess_rotation_deg=116.0,
        postprocess_rotation_order=5,
        beam_sigma_x_pixels=float(sigma_major),
        beam_sigma_y_pixels=float(sigma_minor),
        beam_position_angle_deg=-67.0397+90.0,
    )


def _evaluate(config: dw.ModelConfig, context=None) -> dict:
    return dw.compute_polarization_maps(
        config,
        return_stages=True,
        prepared_context=context,
        verbose=False,
    )


def _pa_log_likelihood(processed: dict) -> float:
    """Existing axial Gaussian equation on a deterministic fixed data mask."""
    observed = np.full(processed["PA_B"].shape, np.deg2rad(17.0))
    sigma = np.full(observed.shape, np.deg2rad(5.0))
    mask = (
        np.isfinite(observed)
        & np.isfinite(processed["PA_B"])
        & np.isfinite(sigma)
        & (sigma > 0.0)
        & np.isfinite(processed["I"])
        & (processed["I"] > 0.0)
    )
    difference = (observed[mask]-processed["PA_B"][mask]+np.pi/2.0) % np.pi-np.pi/2.0
    return -0.5*float(np.sum((difference/sigma[mask])**2))


def _array_differences(original: dict, optimized: dict) -> dict:
    result = {}
    for name in ("I", "Q", "U", "PA_E", "PA_B"):
        first = np.asarray(original["processed"][name], dtype=np.float64)
        second = np.asarray(optimized["processed"][name], dtype=np.float64)
        difference = np.abs(first-second)
        result[f"max_abs_{name}"] = float(np.nanmax(difference))
        scale = max(float(np.nanmax(np.abs(first))), np.finfo(float).tiny)
        result[f"max_relative_{name}"] = float(np.nanmax(difference)/scale)
    result["abs_log_likelihood"] = abs(
        _pa_log_likelihood(original["processed"])
        - _pa_log_likelihood(optimized["processed"])
    )
    return result


def _context_bytes(context: dw.PreparedPolarizationContext) -> int:
    arrays = (
        context.x_sky, context.y_sky, context.z_los,
        context.x_model, context.y_model, context.z_model,
        context.rho, context.valid_density, context.observer_matrix,
    )
    if context.bnu is not None:
        arrays += (context.bnu,)
    return int(sum(array.nbytes for array in arrays))


def benchmark(repeats: int = 9) -> dict:
    base = representative_config()
    start = time.perf_counter()
    context = dw.prepare_polarization_context(base)
    preparation_runtime = time.perf_counter()-start
    rows = []
    for mode in ("density_weighted", "thin", "rt_weighted", "scalar", "linear_rt"):
        config = replace(base, radiative_transfer_mode=mode)
        # Warm imports, FFT setup, and allocator pools before paired timings.
        _evaluate(config)
        _evaluate(config, context)
        original_times = []
        optimized_times = []
        original = optimized = None
        for index in range(repeats):
            # Alternate order to reduce systematic allocator/thermal bias.
            if index % 2 == 0:
                start = time.perf_counter(); original = _evaluate(config); original_times.append(time.perf_counter()-start)
                start = time.perf_counter(); optimized = _evaluate(config, context); optimized_times.append(time.perf_counter()-start)
            else:
                start = time.perf_counter(); optimized = _evaluate(config, context); optimized_times.append(time.perf_counter()-start)
                start = time.perf_counter(); original = _evaluate(config); original_times.append(time.perf_counter()-start)
        original_median = float(np.median(original_times))
        optimized_median = float(np.median(optimized_times))
        rows.append({
            "mode": mode,
            "original_runtime_s": original_median,
            "optimized_runtime_s": optimized_median,
            "speedup": original_median/optimized_median,
            "original_evaluations_per_s": 1.0/original_median,
            "optimized_evaluations_per_s": 1.0/optimized_median,
            **_array_differences(original, optimized),
        })
    return {
        "grid": [base.nx, base.ny, base.n_los],
        "repeats": repeats,
        "preparation_runtime_s": preparation_runtime,
        "prepared_context_bytes": _context_bytes(context),
        "prepared_context_mib": _context_bytes(context)/1024.0**2,
        "rows": rows,
    }


def _print_report(report: dict) -> None:
    print(
        f'prepared context: {report["preparation_runtime_s"]:.3f} s once, '
        f'{report["prepared_context_mib"]:.1f} MiB read-only per worker'
    )
    print("mode              original   optimized  speedup  eval/s before->after  max|dPA|  |dlogL|")
    for row in report["rows"]:
        max_pa = max(row["max_abs_PA_E"], row["max_abs_PA_B"])
        print(
            f'{row["mode"]:<17} {row["original_runtime_s"]:8.4f}s '
            f'{row["optimized_runtime_s"]:8.4f}s {row["speedup"]:7.2f}x '
            f'{row["original_evaluations_per_s"]:6.2f}->{row["optimized_evaluations_per_s"]:6.2f} '
            f'{max_pa:9.3e} {row["abs_log_likelihood"]:8.2e}'
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if args.repeats < 3:
        raise ValueError("--repeats must be at least 3")
    report = benchmark(args.repeats)
    _print_report(report)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
