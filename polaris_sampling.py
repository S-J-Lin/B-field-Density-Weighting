"""Reproduce optically-thin Stokes sampling from exported POLARIS diagnostics.

No spatial flip, detector rotation, or Stokes-sign correction is applied here.
Stored POLARIS cell vectors are projected directly on the exported detector
``ex``, ``ey``, and ``ez`` basis.
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

import package_Bfield_DensityWeight as dw


KG_M3_TO_G_CM3 = 1.0e-3
M_TO_CM = 100.0
M_TO_AU = 1.0 / 1.495978707e11
RAY_NAME = re.compile(r"ray_x(?P<x>\d+)_y(?P<y>\d+)\.csv$")


@dataclass(frozen=True)
class SamplingData:
    metadata: dict
    grid: dict[str, np.ndarray]
    detector: dict[str, np.ndarray]


def load_sampling_data(
    metadata_path: str | Path,
    grid_path: str | Path,
    detector_path: str | Path,
) -> SamplingData:
    """Load metadata first, followed by the two NPZ exports."""
    with Path(metadata_path).open(encoding="utf-8") as stream:
        metadata = json.load(stream)
    if metadata.get("grid_type") != "spherical":
        raise ValueError("diagnostic grid_type must be 'spherical'")
    if metadata.get("shape_order") != ["r", "phi", "theta"]:
        raise ValueError("expected POLARIS shape_order ['r', 'phi', 'theta']")
    if metadata.get("units", {}).get("coordinates_and_path_lengths") != "m":
        raise ValueError("coordinates and path lengths must be exported in metres")
    with np.load(grid_path, allow_pickle=False) as values:
        grid = {name: values[name] for name in values.files}
    with np.load(detector_path, allow_pickle=False) as values:
        detector = {name: values[name] for name in values.files}
    return SamplingData(metadata=metadata, grid=grid, detector=detector)


def load_csv_columns(path: str | Path) -> dict[str, np.ndarray]:
    """Read a diagnostic CSV without changing its exported row order."""
    with Path(path).open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"empty sampling CSV: {path}")
    columns = {}
    for name in rows[0]:
        text = [row[name] for row in rows]
        try:
            columns[name] = np.asarray(text, dtype=np.int64)
        except ValueError:
            columns[name] = np.asarray(text, dtype=np.float64)
    return columns


def _flat_cell_indices(grid: dict[str, np.ndarray], ray: dict[str, np.ndarray]) -> np.ndarray:
    nr, nphi, ntheta = int(grid["nr"]), int(grid["nphi"]), int(grid["ntheta"])
    ir = np.asarray(ray["ir"], dtype=int)
    iphi = np.asarray(ray["iphi"], dtype=int)
    itheta = np.asarray(ray["itheta"], dtype=int)
    if np.any((ir < 0) | (ir >= nr) | (iphi < 0) | (iphi >= nphi) | (itheta < 0) | (itheta >= ntheta)):
        raise IndexError("ray CSV contains a cell index outside the exported grid")
    return (ir*nphi + iphi)*ntheta + itheta


def _emissivity_from_rho_temperature_field(
    rho_g_cm3: np.ndarray,
    temperature_k: np.ndarray,
    magnetic_xyz: np.ndarray,
    detector: dict[str, np.ndarray],
    config: dw.ModelConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply the package's native optically-thin thermal-dust convention."""
    ex = np.asarray(detector["ex"], dtype=float)
    ey = np.asarray(detector["ey"], dtype=float)
    ez = np.asarray(detector["ez"], dtype=float)
    bx = magnetic_xyz @ ex
    by = magnetic_xyz @ ey
    bz = magnetic_xyz @ ez
    magnitude2 = bx*bx + by*by + bz*bz
    sky2 = bx*bx + by*by
    valid_density = np.isfinite(rho_g_cm3) & (rho_g_cm3 > 0.0) & np.isfinite(temperature_k) & (temperature_k > 0.0)
    valid_field = np.isfinite(magnitude2) & (magnitude2 > 0.0) & (sky2 > 0.0)
    weighting = np.divide(sky2, magnitude2, out=np.zeros_like(sky2), where=valid_field)
    if not config.use_cos2_gamma:
        weighting[valid_field] = 1.0
    cos_2psi = np.divide(by*by-bx*bx, sky2, out=np.zeros_like(sky2), where=valid_field)
    sin_2psi = np.divide(-2.0*bx*by, sky2, out=np.zeros_like(sky2), where=valid_field)
    p0 = config.intrinsic_polarization_fraction if config.p0 is None else config.p0
    common = rho_g_cm3 * dw.planck_nu(dw.resolve_observing_frequency_hz(config), temperature_k)
    jI = common * config.kappa_I_cm2_g
    jP = common * config.kappa_P_cm2_g * p0 * config.f_align * weighting
    jI = np.where(valid_density, jI, 0.0)
    jQ = np.where(valid_density & valid_field, jP*cos_2psi, 0.0)
    jU = np.where(valid_density & valid_field, jP*sin_2psi, 0.0)
    return jI, jQ, jU


def integrate_piecewise_cell_ray(
    data: SamplingData,
    ray_csv_path: str | Path,
    config: dw.ModelConfig,
    density_field: str = "dust_mass_density_kg_m-3",
) -> dict:
    """Integrate exact exported traversal segments using stored cell values.

    Cell properties come only from ``grid_cells.npz``. The CSV supplies cell
    order and exact segment length; no midpoint property is evaluated.
    """
    ray = load_csv_columns(ray_csv_path)
    required = {"segment", "ir", "iphi", "itheta", "path_length_m"}
    if not required.issubset(ray):
        raise ValueError(f"piecewise ray CSV is missing {sorted(required-set(ray))}")
    if not np.array_equal(ray["segment"], np.arange(ray["segment"].size)):
        raise ValueError("piecewise segments are not in contiguous exported order")
    flat = _flat_cell_indices(data.grid, ray)
    rho = np.asarray(data.grid[density_field][flat], dtype=float) * KG_M3_TO_G_CM3
    temperature = np.asarray(data.grid["dust_temperature_K"][flat], dtype=float)
    magnetic = np.column_stack([
        data.grid["magnetic_field_x_T"][flat],
        data.grid["magnetic_field_y_T"][flat],
        data.grid["magnetic_field_z_T"][flat],
    ])
    jI, jQ, jU = _emissivity_from_rho_temperature_field(
        rho, temperature, magnetic, data.detector, config
    )
    ds_cm = np.asarray(ray["path_length_m"], dtype=float) * M_TO_CM
    increments = np.column_stack([jI*ds_cm, jQ*ds_cm, jU*ds_cm])
    return {
        "mode": "polaris_piecewise_cell",
        "cell_flat_index": flat,
        "path_length_m": ray["path_length_m"],
        "rho_g_cm3": rho,
        "temperature_K": temperature,
        "magnetic_field_T": magnetic,
        "dIQU": increments,
        "cumulative_IQU": np.cumsum(increments, axis=0),
        "final_IQU": np.sum(increments, axis=0),
    }


def integrate_continuous_uniform_ray(
    data: SamplingData,
    uniform_csv_path: str | Path,
    config: dw.ModelConfig,
    density_field: str = "dust_mass_density_kg_m-3",
) -> dict:
    """Integrate analytical rho/T/B at exported uniform sample positions."""
    ray = load_csv_columns(uniform_csv_path)
    required = {"sample", "fixed_path_length_m", "x_m", "y_m", "z_m"}
    if not required.issubset(ray):
        raise ValueError(f"uniform ray CSV is missing {sorted(required-set(ray))}")
    xyz_au = np.column_stack([ray["x_m"], ray["y_m"], ray["z_m"]]) * M_TO_AU
    rho = dw.total_density(xyz_au[:, 0], xyz_au[:, 1], xyz_au[:, 2], config).astype(float)
    if density_field == "dust_mass_density_kg_m-3":
        # The HOPS-370 export uses a spatially constant gas/dust ratio of 100.
        rho = rho / 100.0
    elif density_field != "gas_mass_density_kg_m-3":
        raise ValueError(f"unsupported density field {density_field!r}")
    bx, by, bz = dw.evaluate_magnetic_field(
        (xyz_au[:, 0], xyz_au[:, 1], xyz_au[:, 2]), config
    )
    magnetic = np.column_stack([bx, by, bz]).astype(float)
    radius_au = np.linalg.norm(xyz_au, axis=1)
    temperature = dw._temperature_on_grid(
        config, radius_au.shape, temperature_cube=None, radius_au=radius_au
    )
    jI, jQ, jU = _emissivity_from_rho_temperature_field(
        rho, temperature, magnetic, data.detector, config
    )
    ds_cm = np.asarray(ray["fixed_path_length_m"], dtype=float) * M_TO_CM
    increments = np.column_stack([jI*ds_cm, jQ*ds_cm, jU*ds_cm])
    return {
        "mode": "continuous_uniform_los",
        "xyz_au": xyz_au,
        "path_length_m": ray["fixed_path_length_m"],
        "rho_g_cm3": rho,
        "temperature_K": temperature,
        "magnetic_field_model_units": magnetic,
        "dIQU": increments,
        "cumulative_IQU": np.cumsum(increments, axis=0),
        "final_IQU": np.sum(increments, axis=0),
    }


def axial_pa_deg(stokes: np.ndarray) -> float:
    return float(np.mod(np.rad2deg(0.5*np.arctan2(stokes[2], stokes[1])), 180.0))


def comparison_metrics(
    model_iqu: np.ndarray,
    reference_iqu: np.ndarray,
    low_p_fraction: float = 1.0e-3,
) -> dict:
    """Return native-frame I/Q/U, non-negative QU scale, and axial PA residual."""
    model = np.asarray(model_iqu, dtype=float)
    reference = np.asarray(reference_iqu, dtype=float)
    model_qu, reference_qu = model[..., 1:3], reference[..., 1:3]
    model_p = np.hypot(model[..., 1], model[..., 2])
    reference_p = np.hypot(reference[..., 1], reference[..., 2])
    model_peak = float(np.nanmax(model_p))
    reference_peak = float(np.nanmax(reference_p))
    valid = (
        np.all(np.isfinite(model_qu), axis=-1)
        & np.all(np.isfinite(reference_qu), axis=-1)
        & (model_p > low_p_fraction*model_peak)
        & (reference_p > low_p_fraction*reference_peak)
    )
    selected_model_qu = model_qu[valid]
    selected_reference_qu = reference_qu[valid]
    denominator = float(np.sum(selected_model_qu*selected_model_qu))
    scale = max(0.0, float(np.sum(selected_model_qu*selected_reference_qu))/denominator) if denominator > 0.0 else np.nan
    model_pa = np.rad2deg(0.5*np.arctan2(model[..., 2], model[..., 1]))
    reference_pa = np.rad2deg(0.5*np.arctan2(reference[..., 2], reference[..., 1]))
    residual = np.where(valid, (model_pa-reference_pa+90.0) % 180.0-90.0, np.nan)
    residual_array = np.asarray(residual)
    residual_json = np.where(
        np.isfinite(residual_array), residual_array.astype(object), None
    ).tolist()
    result = {
        "model_IQU": model.tolist(),
        "reference_IQU": reference.tolist(),
        "best_non_negative_QU_scale": scale,
        "low_P_fraction": low_p_fraction,
        "valid_PA_count": int(np.count_nonzero(valid)),
        "axial_PA_residual_deg": residual_json,
    }
    finite_residual = np.abs(np.asarray(residual)[np.isfinite(residual)])
    result["median_abs_axial_PA_residual_deg"] = (
        float(np.median(finite_residual)) if finite_residual.size else None
    )
    result["p90_abs_axial_PA_residual_deg"] = (
        float(np.percentile(finite_residual, 90.0)) if finite_residual.size else None
    )
    if np.count_nonzero(valid) >= 2:
        mq, rq = selected_model_qu[:, 0], selected_reference_qu[:, 0]
        mu, ru = selected_model_qu[:, 1], selected_reference_qu[:, 1]
        correlations = (
            np.corrcoef(mq, rq)[0, 1],
            np.corrcoef(mu, ru)[0, 1],
            np.corrcoef(selected_model_qu.ravel(), selected_reference_qu.ravel())[0, 1],
        )
        result["Q_correlation"], result["U_correlation"], result["QU_correlation"] = (
            float(value) if np.isfinite(value) else None for value in correlations
        )
    else:
        result["Q_correlation"] = None
        result["U_correlation"] = None
        result["QU_correlation"] = None
    return result


def integrate_sampling_ray(
    mode: str,
    data: SamplingData,
    csv_path: str | Path,
    config: dw.ModelConfig,
    density_field: str = "dust_mass_density_kg_m-3",
) -> dict:
    """Select continuous-uniform or exact POLARIS piecewise-cell sampling."""
    normalized = mode.strip().lower().replace("-", "_")
    if normalized in {"continuous", "uniform", "continuous_uniform"}:
        return integrate_continuous_uniform_ray(
            data, csv_path, config, density_field=density_field
        )
    if normalized in {"piecewise", "polaris_grid", "polaris_piecewise_cell"}:
        return integrate_piecewise_cell_ray(
            data, csv_path, config, density_field=density_field
        )
    raise ValueError("sampling mode must be 'continuous_uniform' or 'polaris_piecewise_cell'")


def load_all_rays(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as values:
        result = {name: values[name] for name in values.files}
    # Accept both the local exporter names and the server export's concise
    # field names without changing any values or ordering.
    aliases = {
        "segment_ir": "cell_ir",
        "segment_iphi": "cell_iphi",
        "segment_itheta": "cell_itheta",
        "segment_path_length_m": "path_length_m",
        "segment_entry_distance_m": "entry_distance_m",
        "segment_exit_distance_m": "exit_distance_m",
    }
    for canonical, alternate in aliases.items():
        if canonical not in result and alternate in result:
            result[canonical] = result[alternate]
    nx, ny = int(result["nx"]), int(result["ny"])
    offsets = np.asarray(result["ray_segment_offsets"], dtype=np.int64)
    if str(result["ray_order"]) != "x_then_y":
        raise ValueError("all-rays export must use x_then_y ordering")
    if offsets.shape != (nx*ny+1,) or offsets[0] != 0 or np.any(np.diff(offsets) < 0):
        raise ValueError("invalid all-rays segment offsets")
    if offsets[-1] != np.asarray(result["segment_path_length_m"]).size:
        raise ValueError("all-rays offsets do not cover the segment arrays")
    return result


def _all_ray_flat_cells(data: SamplingData, rays: dict[str, np.ndarray]) -> np.ndarray:
    temporary = {
        "ir": rays["segment_ir"],
        "iphi": rays["segment_iphi"],
        "itheta": rays["segment_itheta"],
    }
    return _flat_cell_indices(data.grid, temporary)


def _sum_ragged(increments: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    count = offsets.size-1
    result = np.zeros((count, increments.shape[1]), dtype=np.float64)
    lengths = np.diff(offsets)
    if increments.size:
        ray_index = np.repeat(np.arange(count, dtype=np.int64), lengths)
        np.add.at(result, ray_index, increments)
    return result


def integrate_piecewise_cell_map(
    data: SamplingData,
    all_rays_path: str | Path,
    config: dw.ModelConfig,
    density_field: str = "dust_mass_density_kg_m-3",
) -> np.ndarray:
    """Build a native detector (nx,ny,3) map from stored POLARIS cells."""
    rays = load_all_rays(all_rays_path)
    flat = _all_ray_flat_cells(data, rays)
    rho = np.asarray(data.grid[density_field][flat], dtype=float)*KG_M3_TO_G_CM3
    temperature = np.asarray(data.grid["dust_temperature_K"][flat], dtype=float)
    magnetic = np.column_stack([
        data.grid["magnetic_field_x_T"][flat],
        data.grid["magnetic_field_y_T"][flat],
        data.grid["magnetic_field_z_T"][flat],
    ])
    jI, jQ, jU = _emissivity_from_rho_temperature_field(
        rho, temperature, magnetic, data.detector, config
    )
    ds_cm = np.asarray(rays["segment_path_length_m"], dtype=float)*M_TO_CM
    increments = np.column_stack([jI*ds_cm, jQ*ds_cm, jU*ds_cm])
    summed = _sum_ragged(increments, np.asarray(rays["ray_segment_offsets"], dtype=np.int64))
    return summed.reshape(int(rays["nx"]), int(rays["ny"]), 3)


def integrate_continuous_uniform_map(
    data: SamplingData,
    all_rays_path: str | Path,
    config: dw.ModelConfig,
    n_los: int = 200,
    density_field: str = "dust_mass_density_kg_m-3",
) -> np.ndarray:
    """Evaluate analytical rho/T/B at equal-width midpoints on every ray chord."""
    if n_los < 1:
        raise ValueError("n_los must be positive")
    rays = load_all_rays(all_rays_path)
    offsets = np.asarray(rays["ray_segment_offsets"], dtype=np.int64)
    starts = np.zeros(offsets.size-1, dtype=float)
    stops = np.zeros_like(starts)
    nonempty = np.diff(offsets) > 0
    first = offsets[:-1][nonempty]
    last = offsets[1:][nonempty]-1
    starts[nonempty] = rays["segment_entry_distance_m"][first]
    stops[nonempty] = rays["segment_exit_distance_m"][last]
    fractions = (np.arange(n_los, dtype=float)+0.5)/n_los
    distances = starts[:, None] + (stops-starts)[:, None]*fractions[None, :]
    origins = np.asarray(data.detector["ray_plane_origins_m"], dtype=float).reshape(-1, 3)
    direction = np.asarray(data.detector["ez"], dtype=float)
    xyz_m = origins[:, None, :] + distances[:, :, None]*direction
    xyz_au = xyz_m*M_TO_AU
    flat_xyz = xyz_au.reshape(-1, 3)
    rho = dw.total_density(flat_xyz[:, 0], flat_xyz[:, 1], flat_xyz[:, 2], config).astype(float)
    if density_field == "dust_mass_density_kg_m-3":
        rho /= 100.0
    elif density_field != "gas_mass_density_kg_m-3":
        raise ValueError(f"unsupported density field {density_field!r}")
    bx, by, bz = dw.evaluate_magnetic_field(
        (flat_xyz[:, 0], flat_xyz[:, 1], flat_xyz[:, 2]), config
    )
    magnetic = np.column_stack([bx, by, bz]).astype(float)
    radius = np.linalg.norm(flat_xyz, axis=1)
    temperature = dw._temperature_on_grid(
        config, radius.shape, temperature_cube=None, radius_au=radius
    )
    jI, jQ, jU = _emissivity_from_rho_temperature_field(
        rho, temperature, magnetic, data.detector, config
    )
    ds_cm = np.repeat((stops-starts)/n_los, n_los)*M_TO_CM
    active = np.repeat(nonempty, n_los)
    increments = np.column_stack([jI*ds_cm, jQ*ds_cm, jU*ds_cm])
    increments[~active] = 0.0
    summed = increments.reshape(-1, n_los, 3).sum(axis=1)
    return summed.reshape(int(rays["nx"]), int(rays["ny"]), 3)


def load_native_iqu(path: str | Path) -> np.ndarray:
    with np.load(path, allow_pickle=False) as values:
        if str(values["array_order"]) != "x_y":
            raise ValueError("native I/Q/U export must have x_y ordering")
        return np.stack([values["I"], values["Q"], values["U"]], axis=-1).astype(float)


def read_polaris_fits_pixel(path: str | Path, x_index: int, y_index: int) -> np.ndarray:
    """Read native I/Q/U at one zero-based detector pixel without correction."""
    from astropy.io import fits

    with fits.open(path) as hdul:
        cube = np.asarray(hdul[0].data)
    if cube.ndim == 4:
        return np.asarray(cube[:3, 0, y_index, x_index], dtype=float)
    if cube.ndim == 3:
        return np.asarray(cube[:3, y_index, x_index], dtype=float)
    raise ValueError(f"unsupported POLARIS FITS data shape {cube.shape}")
