#!/usr/bin/env python3
"""Compare continuous uniform and exported POLARIS-cell ray sampling."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parents[1]
if str(PACKAGE_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGE_DIR))

import package_Bfield_DensityWeight as dw
from polaris_sampling import (
    comparison_metrics,
    integrate_continuous_uniform_map,
    integrate_continuous_uniform_ray,
    integrate_piecewise_cell_map,
    integrate_piecewise_cell_ray,
    load_native_iqu,
    load_sampling_data,
    read_polaris_fits_pixel,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--diagnostics", type=Path, default=Path("diagnostics"))
    parser.add_argument("--polaris-fits", type=Path)
    parser.add_argument("--all-rays", type=Path, help="ragged all-rays NPZ from exporter")
    parser.add_argument("--native-iqu", type=Path, help="native x_y I/Q/U NPZ from exporter")
    parser.add_argument("--n-los", type=int, default=200)
    parser.add_argument("--output-maps", type=Path)
    parser.add_argument("--torus-r", type=float)
    parser.add_argument("--ratio", type=float)
    parser.add_argument("--misalignment", type=float)
    parser.add_argument("--q", type=float)
    parser.add_argument("--density-field", choices=("gas_mass_density_kg_m-3", "dust_mass_density_kg_m-3"), default="dust_mass_density_kg_m-3")
    args = parser.parse_args()
    stem = args.diagnostics / "hops370_fixed_sampling"
    data = load_sampling_data(
        f"{stem}_metadata.json", f"{stem}_grid_cells.npz", f"{stem}_detector.npz"
    )
    metadata_parameters = data.metadata.get("magnetic_model_parameters", {})
    torus_r = args.torus_r if args.torus_r is not None else metadata_parameters.get("torus_r")
    ratio = args.ratio if args.ratio is not None else metadata_parameters.get("ratio")
    misalignment = args.misalignment if args.misalignment is not None else metadata_parameters.get("misalignment")
    q = args.q if args.q is not None else metadata_parameters.get("q")
    # Backward-compatible defaults for the already supplied fixed export,
    # whose older metadata predates magnetic_model_parameters.
    torus_r = 100.0 if torus_r is None else float(torus_r)
    ratio = 0.7 if ratio is None else float(ratio)
    misalignment = 30.0 if misalignment is None else float(misalignment)
    q = 1.02 if q is None else float(q)
    config = dw.ModelConfig(
        radiative_transfer_mode="thin",
        observing_frequency_hz=None,
        observing_wavelength_m=float(data.detector["actual_single_wavelength_m"]),
        torus_r_distance=torus_r,
        ratio=ratio,
        misalignment_angle_deg=misalignment,
        q=q,
    )
    piecewise = integrate_piecewise_cell_ray(
        data, f"{stem}_ray_x0049_y0049.csv", config, args.density_field
    )
    uniform = integrate_continuous_uniform_ray(
        data, f"{stem}_uniform_n200_ray_x0049_y0049.csv", config, args.density_field
    )
    report = {
        "metadata": data.metadata,
        "identity_convention": "No flip, rotation, or Q/U sign correction applied.",
        "analytical_field_parameters": {
            "torus_r": torus_r,
            "ratio": ratio,
            "misalignment": misalignment,
            "q": q,
            "warning": "These parameters are not present in metadata and must match the exported fixed grid.",
        },
        "density_field": args.density_field,
        "uniform_final_IQU": uniform["final_IQU"].tolist(),
        "piecewise_final_IQU": piecewise["final_IQU"].tolist(),
        "uniform_vs_piecewise": comparison_metrics(
            uniform["final_IQU"], piecewise["final_IQU"]
        ),
    }
    if args.polaris_fits is not None:
        native = read_polaris_fits_pixel(args.polaris_fits, 49, 49)
        report["polaris_native_pixel_IQU"] = native.tolist()
        report["uniform_vs_polaris"] = comparison_metrics(uniform["final_IQU"], native)
        report["piecewise_vs_polaris"] = comparison_metrics(piecewise["final_IQU"], native)
    else:
        report["polaris_native_comparison"] = (
            "Not run: no corresponding POLARIS FITS exists in the supplied diagnostics."
        )
    all_rays_path = args.all_rays or Path(f"{stem}_all_rays.npz")
    native_iqu_path = args.native_iqu or Path(f"{stem}_polaris_native_iqu.npz")
    if all_rays_path.exists():
        uniform_map = integrate_continuous_uniform_map(
            data, all_rays_path, config, args.n_los, args.density_field
        )
        piecewise_map = integrate_piecewise_cell_map(
            data, all_rays_path, config, args.density_field
        )
        report["full_map_uniform_vs_piecewise"] = comparison_metrics(
            uniform_map, piecewise_map
        )
        if native_iqu_path.exists():
            native_map = load_native_iqu(native_iqu_path)
            if native_map.shape != uniform_map.shape:
                raise ValueError(
                    f"native map shape {native_map.shape} != sampling map {uniform_map.shape}"
                )
            report["full_map_uniform_vs_polaris"] = comparison_metrics(
                uniform_map, native_map
            )
            report["full_map_piecewise_vs_polaris"] = comparison_metrics(
                piecewise_map, native_map
            )
        else:
            native_map = None
            report["full_map_polaris_comparison"] = (
                f"Not run: native I/Q/U export not found at {native_iqu_path}"
            )
        if args.output_maps is not None:
            args.output_maps.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "continuous_uniform_IQU": uniform_map,
                "polaris_piecewise_cell_IQU": piecewise_map,
                "array_order": "x_y_stokes",
            }
            if native_map is not None:
                payload["polaris_native_IQU"] = native_map
            import numpy as np
            np.savez_compressed(args.output_maps, **payload)
    else:
        report["full_map_comparison"] = (
            f"Not run: all-rays export not found at {all_rays_path}"
        )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
