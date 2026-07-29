"""Approximate dust-polarization map from a density field and a magnetic-field model.

This script builds a regular observer-frame image grid, inverse-rotates every
observer-frame voxel into the original model frame, evaluates a density field and
an existing magnetic-field model, rotates the magnetic field into the observer
frame, and integrates density-weighted Stokes parameters along the line of sight.

The magnetic-field model is imported from package_Bfield and evaluated through a
small compatibility wrapper so the rest of the script does not depend on the
exact function signature.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

from package_Bfield import B_field


@dataclass
class ModelConfig:
    """User-editable configuration for the approximate polarization map."""

    # Grid / image resolution
    n_grid: int = 128
    nx: int = 100
    ny: int = 100
    n_los: int = 200
    quick_test: bool = True
    quick_nx: int = 32
    quick_ny: int = 32
    quick_n_los: int = 64

    # Spatial domain in au
    model_radius_au: float = 4000.0
    map_half_size_au: float = 4000.0
    los_half_size_au: float = 4000.0

    # Density parameters
    rho0: float = 1.0
    density_power_index: float = 1.5
    density_reference_radius_au: float = 100.0
    density_inner_radius_au: float = 10.0
    density_outer_radius_au: float = 4000.0
    density_floor: float = 0.0

    # Viewing geometry
    inclination_deg: float = 0.0
    position_angle_deg: float = 0.0
    viewing_angle_deg: float = 0.0  # rotation about observer +y_sky

    # Magnetic-field model parameters used by B_field_plot_polaris_style
    mag_field_strength: float = 1.0
    torus_r_distance: float = 100.0
    ratio: float = 0
    misalignment_angle_deg: float = 0.0
    q: float = 1.05100208
    anti_rotate: bool = False

    # Polarization parameters
    intrinsic_polarization_fraction: float = 0.15
    use_cos2_gamma: bool = True
    segment_threshold: float = 1e-8

    # Plot parameters
    vector_stride: int = 6 #plot every n pixels
    vector_scale: float = 25.0 # the length of the segments
    # Display-only half-width. None shows the full calculated map.
    plot_half_size_au: Optional[float] = None

    # Output location for PNG and NPZ products.
    output_dir: str = "Bfield_DensityWeight_Output"


def rotation_matrix(
    inclination_deg: float,
    position_angle_deg: float,
    viewing_angle_deg: float = 0.0,
) -> np.ndarray:
    """Construct a rotation matrix from model frame to observer frame.

    Model-to-observer conventions adopted here:
    - with all angles zero, +x_model -> +x_sky (right),
      +y_model -> +y_sky (up), and +z_model -> +z_los (toward observer);
    - inclination = 0 deg: original +z points along the line of sight;
    - inclination = 90 deg: original +z lies in the plane of the sky;
    - position_angle follows the astronomical image convention: PA = 0 deg
      places the projected model +z axis along +y_sky (up), and PA = 90 deg
      places it along +x_sky (right).
    - viewing_angle rotates the already oriented model about observer +y_sky,
      changing the viewing azimuth in the x_sky-z_los plane.

    The matrix is applied as:
        coords_obs = Ry_sky(viewing_angle) @ Rz_los(-position_angle)
                     @ Rx_model(-inclination) @ coords_model
    """

    inc = np.deg2rad(inclination_deg)
    pa = np.deg2rad(position_angle_deg)
    view = np.deg2rad(viewing_angle_deg)
    cos_i, sin_i = np.cos(inc), np.sin(inc)
    cos_pa, sin_pa = np.cos(pa), np.sin(pa)
    cos_view, sin_view = np.cos(view), np.sin(view)

    # Active rotation about +x_model by -inclination. This keeps all-zero
    # angles equal to the identity and sends +z_model toward +y_sky as the
    # inclination increases from 0 to 90 degrees.
    rx_inclination = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, cos_i, sin_i],
            [0.0, -sin_i, cos_i],
        ],
        dtype=np.float32,
    )
    # Astronomical PA: positive angles rotate +y_sky toward +x_sky, which is
    # an active mathematical rotation of -PA about +z_los.
    rz_los = np.array(
        [
            [cos_pa, sin_pa, 0.0],
            [-sin_pa, cos_pa, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    ry_sky = np.array(
        [
            [cos_view, 0.0, sin_view],
            [0.0, 1.0, 0.0],
            [-sin_view, 0.0, cos_view],
        ],
        dtype=np.float32,
    )
    return ry_sky @ rz_los @ rx_inclination


def rotate_coordinates(x: np.ndarray, y: np.ndarray, z: np.ndarray, matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rotate coordinate arrays with a 3x3 matrix."""
    return (
        matrix[0, 0] * x + matrix[0, 1] * y + matrix[0, 2] * z,
        matrix[1, 0] * x + matrix[1, 1] * y + matrix[1, 2] * z,
        matrix[2, 0] * x + matrix[2, 1] * y + matrix[2, 2] * z,
    )


def rotate_vectors(Bx: np.ndarray, By: np.ndarray, Bz: np.ndarray, matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rotate vector components with the same rotation matrix as coordinates."""
    return (
        matrix[0, 0] * Bx + matrix[0, 1] * By + matrix[0, 2] * Bz,
        matrix[1, 0] * Bx + matrix[1, 1] * By + matrix[1, 2] * Bz,
        matrix[2, 0] * Bx + matrix[2, 1] * By + matrix[2, 2] * Bz,
    )


def evaluate_magnetic_field(position: Tuple[np.ndarray, np.ndarray, np.ndarray], config: ModelConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compatibility wrapper around the magnetic-field package function.

    The wrapper keeps the rest of the script insulated from the exact field-model
    function signature while returning three arrays with the same shape as the
    supplied coordinate grid.
    """
    field_model = B_field(
        mag_field_strength=config.mag_field_strength,
        torus_r_distance=config.torus_r_distance,
        ratio=config.ratio,
        inclination_angle=config.inclination_deg,
    )
    Bx, By, Bz = field_model.B_field_plot_polaris_style(
        position,
        r0=config.model_radius_au,
        misalignment_angle_deg=config.misalignment_angle_deg,
        q=config.q,
        anti_rotate=config.anti_rotate,
    )
    return np.asarray(Bx, dtype=np.float32), np.asarray(By, dtype=np.float32), np.asarray(Bz, dtype=np.float32)


def power_law_density(x: np.ndarray, y: np.ndarray, z: np.ndarray, config: ModelConfig) -> np.ndarray:
    """Return a simple spherical power-law density distribution.

    The structure is intentionally simple and easy to replace later with a
    flattened-envelope or Ulrich-type profile.
    """
    r = np.sqrt(x * x + y * y + z * z)
    tiny = 1e-12
    r_safe = np.maximum(r, tiny)

    # User-editable: change the density power law here.
    rho = config.rho0 * (r_safe / config.density_reference_radius_au) ** (-config.density_power_index)

    # User-editable: change the density boundaries here.
    inside_inner = r < config.density_inner_radius_au
    outside_outer = r > config.density_outer_radius_au
    rho = np.where(inside_inner | outside_outer, config.density_floor, rho)

    # Avoid division-by-zero and keep the result finite.
    rho = np.nan_to_num(rho, nan=0.0, posinf=0.0, neginf=0.0)
    return rho.astype(np.float32)


def build_observer_grid(config: ModelConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create a regular observer-frame grid and the corresponding model-frame coordinates."""
    if config.quick_test:
        nx, ny, n_los = config.quick_nx, config.quick_ny, config.quick_n_los
    else:
        nx, ny, n_los = config.nx, config.ny, config.n_los

    x_sky = np.linspace(-config.map_half_size_au, config.map_half_size_au, nx, dtype=np.float32)
    y_sky = np.linspace(-config.map_half_size_au, config.map_half_size_au, ny, dtype=np.float32)
    z_los = np.linspace(-config.los_half_size_au, config.los_half_size_au, n_los, dtype=np.float32)

    X_sky, Y_sky, Z_los = np.meshgrid(x_sky, y_sky, z_los, indexing="ij")
    matrix = rotation_matrix(
        config.inclination_deg,
        config.position_angle_deg,
        config.viewing_angle_deg,
    )
    X_model, Y_model, Z_model = rotate_coordinates(
        X_sky.astype(np.float32),
        Y_sky.astype(np.float32),
        Z_los.astype(np.float32),
        np.linalg.inv(matrix),
    )
    # Return the 1-D image/LOS axes separately from the 3-D model coordinates.
    # This is essential: ds must be a scalar spacing along z_los, not a 2-D array.
    return x_sky, y_sky, z_los, X_model, Y_model, Z_model


def compute_polarization_maps(config: ModelConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create density-weighted Stokes I, Q, U and derived polarization products."""
    print("Building observer-frame grid...")
    x_sky, y_sky, z_los, x_model, y_model, z_model = build_observer_grid(config)

    print("Evaluating density and magnetic field in the model frame...")
    rho = power_law_density(x_model, y_model, z_model, config)
    Bx_model, By_model, Bz_model = evaluate_magnetic_field((x_model, y_model, z_model), config)

    print("Rotating magnetic-field vectors into the observer frame...")
    matrix = rotation_matrix(
        config.inclination_deg,
        config.position_angle_deg,
        config.viewing_angle_deg,
    )
    Bx_obs, By_obs, Bz_obs = rotate_vectors(Bx_model, By_model, Bz_model, matrix)

    Bmag = np.sqrt(Bx_obs * Bx_obs + By_obs * By_obs + Bz_obs * Bz_obs)
    valid = np.isfinite(Bmag) & (Bmag > 0.0) & np.isfinite(rho) & (rho > 0.0)
    print(f"density min/max: {np.nanmin(rho):.3e}/{np.nanmax(rho):.3e}")
    print(f"Bmag min/max: {np.nanmin(Bmag):.3e}/{np.nanmax(Bmag):.3e}")

    bx = np.zeros_like(Bx_obs, dtype=np.float32)
    by = np.zeros_like(By_obs, dtype=np.float32)
    bz = np.zeros_like(Bz_obs, dtype=np.float32)
    bx[valid] = Bx_obs[valid] / Bmag[valid]
    by[valid] = By_obs[valid] / Bmag[valid]
    bz[valid] = Bz_obs[valid] / Bmag[valid]

    # Projected magnetic-field direction in the sky plane.
    # Zero position angle corresponds to the +x_sky direction, increasing toward +y_sky.
    bx2 = bx * bx
    by2 = by * by
    cos2_gamma = bx2 + by2
    if config.use_cos2_gamma:
        weighting = np.maximum(cos2_gamma, 0.0)
    else:
        weighting = np.ones_like(cos2_gamma, dtype=np.float32)

    denom = np.where((bx2 + by2) > 0.0, bx2 + by2, 1.0)
    # Stokes angles and plotted segments are measured counter-clockwise from
    # +x_sky. Thermal-dust E-vectors are perpendicular to projected B, hence
    # both double-angle terms are the negatives of the B-vector terms.
    cos_2psi = (by2 - bx2) / denom
    sin_2psi = (-2.0 * bx * by) / denom

    p0 = config.intrinsic_polarization_fraction
    dI = rho.astype(np.float32)
    dQ = p0 * rho * weighting * cos_2psi
    dU = p0 * rho * weighting * sin_2psi

    # Keep invalid voxels from propagating into the final maps.
    dI = np.where(valid, dI, 0.0).astype(np.float32)
    dQ = np.where(valid, dQ, 0.0).astype(np.float32)
    dU = np.where(valid, dU, 0.0).astype(np.float32)

    ds = float(z_los[1] - z_los[0]) if z_los.size > 1 else 2.0 * config.los_half_size_au
    los_axis = 2
    I = np.sum(dI, axis=los_axis, dtype=np.float32) * ds
    Q = np.sum(dQ, axis=los_axis, dtype=np.float32) * ds
    U = np.sum(dU, axis=los_axis, dtype=np.float32) * ds

    P = np.sqrt(Q * Q + U * U)
    polarization_fraction = np.zeros_like(I, dtype=np.float32)
    positive_I = I > 0.0
    polarization_fraction[positive_I] = P[positive_I] / I[positive_I]

    PA_E = 0.5 * np.arctan2(U, Q)
    PA_B = PA_E + np.pi / 2.0

    # Wrap to [-pi/2, pi/2)
    PA_B = np.mod(PA_B + np.pi / 2.0, np.pi) - np.pi / 2.0
    PA_E = np.mod(PA_E + np.pi / 2.0, np.pi) - np.pi / 2.0

    return (
        I.astype(np.float32),
        Q.astype(np.float32),
        U.astype(np.float32),
        P.astype(np.float32),
        polarization_fraction.astype(np.float32),
        PA_E.astype(np.float32),
        PA_B.astype(np.float32),
        x_sky,
        y_sky,
    )


def plot_polarization_map(I: np.ndarray, Q: np.ndarray, U: np.ndarray, PA_B: np.ndarray, x_sky: np.ndarray, y_sky: np.ndarray, config: ModelConfig, output_path: Path) -> None:
    """Plot the final polarization map with line-segment overlays."""
    I_norm = I / (np.nanmax(I) + 1e-30)
    extent = [x_sky[0], x_sky[-1], y_sky[0], y_sky[-1]]

    fig, ax = plt.subplots(figsize=(7, 7), dpi=150)
    img = ax.imshow(
        I_norm.T,
        origin="lower",
        extent=extent,
        cmap="inferno",
        aspect="equal",
        interpolation="nearest",
    )
    fig.colorbar(img, ax=ax, label="Normalized I")

    mask = np.isfinite(I) & (I > config.segment_threshold) & np.isfinite(PA_B) & np.isfinite(Q) & np.isfinite(U)
    xx, yy = np.meshgrid(x_sky, y_sky, indexing="ij")

    stride = max(1, config.vector_stride)
    x_plot = xx[::stride, ::stride]
    y_plot = yy[::stride, ::stride]
    pa_plot = PA_B[::stride, ::stride]
    mask_plot = mask[::stride, ::stride]

    plot_half_size = (
        float(config.map_half_size_au)
        if config.plot_half_size_au is None
        else float(config.plot_half_size_au)
    )
    if not np.isfinite(plot_half_size) or plot_half_size <= 0.0:
        raise ValueError("plot_half_size_au must be finite and greater than zero")
    plot_half_size = min(plot_half_size, float(config.map_half_size_au))
    mask_plot &= (np.abs(x_plot) <= plot_half_size) & (np.abs(y_plot) <= plot_half_size)

    segment_length = max(1e-6, config.vector_scale * 0.01 * (x_sky[-1] - x_sky[0]))
    for i in range(x_plot.shape[0]):
        for j in range(x_plot.shape[1]):
            if not mask_plot[i, j]:
                continue
            angle = pa_plot[i, j]
            dx = 0.5 * segment_length * np.cos(angle)
            dy = 0.5 * segment_length * np.sin(angle)
            ax.plot(
                [x_plot[i, j] - dx, x_plot[i, j] + dx],
                [y_plot[i, j] - dy, y_plot[i, j] + dy],
                color="white",
                linewidth=0.6,
                alpha=0.9,
            )

    ax.set_title(
        f"i={config.inclination_deg:.0f}°, "
        f"PA={config.position_angle_deg:.0f}°, "
        f"view={config.viewing_angle_deg:g}°, "
        f"misalign={config.misalignment_angle_deg:g}°\n"
        f"torus={config.torus_r_distance:g} au, ratio={config.ratio:g}, "
        f"q={config.q:g}, display ±{plot_half_size:g} au"
    )
    ax.set_xlabel("x_sky [au]")
    ax.set_ylabel("y_sky [au]")
    ax.set_aspect("equal")
    ax.set_xlim(-plot_half_size, plot_half_size)
    ax.set_ylim(-plot_half_size, plot_half_size)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_outputs(I: np.ndarray, Q: np.ndarray, U: np.ndarray, P: np.ndarray, polarization_fraction: np.ndarray, PA_E: np.ndarray, PA_B: np.ndarray, x_sky: np.ndarray, y_sky: np.ndarray, config: ModelConfig) -> Tuple[Path, Path]:
    """Save numerical products and a plot to disk."""
    ratio_tag = f"{config.ratio:.3f}".replace("-", "m").replace(".", "p")
    q_tag = f"{config.q:.3f}".replace("-", "m").replace(".", "p")
    view_tag = f"{config.viewing_angle_deg:03.1f}"
    plot_half_size = config.map_half_size_au if config.plot_half_size_au is None else config.plot_half_size_au
    zoom_tag = f"{plot_half_size:.1f}"
    stem = f"Bfield_torus_{config.torus_r_distance:03.0f}_misalign_{config.misalignment_angle_deg:03.0f}_ratio{ratio_tag}_q{q_tag}_i{config.inclination_deg:03.0f}_pa{config.position_angle_deg:03.0f}_view{view_tag}_zoom{zoom_tag}au"
    out_dir = Path(config.output_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / f"{stem}.npz"
    png_path = out_dir / f"{stem}.png"
    np.savez(
        npz_path,
        I=I,
        Q=Q,
        U=U,
        P=P,
        polarization_fraction=polarization_fraction,
        PA_E=PA_E,
        PA_B=PA_B,
        x_sky=x_sky,
        y_sky=y_sky,
        ratio=np.float32(config.ratio),
        q=np.float32(config.q),
        inclination_deg=np.float32(config.inclination_deg),
        position_angle_deg=np.float32(config.position_angle_deg),
        viewing_angle_deg=np.float32(config.viewing_angle_deg),
        misalignment_angle_deg=np.float32(config.misalignment_angle_deg),
        plot_half_size_au=np.float32(plot_half_size),
        coordinate_convention=np.array("x_right_y_up_z_toward_observer"),
    )
    plot_polarization_map(I, Q, U, PA_B, x_sky, y_sky, config, png_path)
    return npz_path, png_path


def run_diagnostics(config: ModelConfig) -> None:
    """Run three lightweight checks for the Stokes convention."""
    print("Running diagnostic checks...")

    # All-zero angles are exactly the identity: model x is image-right, model y
    # is image-up, and model z is +LOS (toward the observer).
    basis = np.eye(3, dtype=np.float32)
    zero_rotation = rotation_matrix(0.0, 0.0, 0.0)
    assert np.allclose(zero_rotation, basis, atol=1e-7)
    assert np.allclose(zero_rotation @ basis[:, 0], [1.0, 0.0, 0.0], atol=1e-7)
    assert np.allclose(zero_rotation @ basis[:, 1], [0.0, 1.0, 0.0], atol=1e-7)
    assert np.allclose(zero_rotation @ basis[:, 2], [0.0, 0.0, 1.0], atol=1e-7)

    # For an edge-on model, PA=0 puts model +z upward (+y_sky), while PA=90
    # puts it rightward (+x_sky).
    z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    projected_pa0 = rotation_matrix(90.0, 0.0) @ z_axis
    projected_pa90 = rotation_matrix(90.0, 90.0) @ z_axis
    assert np.allclose(projected_pa0, [0.0, 1.0, 0.0], atol=1e-6)
    assert np.allclose(projected_pa90, [1.0, 0.0, 0.0], atol=1e-6)
    # Viewing angle is an observer-frame +y_sky rotation. It leaves +y_sky
    # invariant and changes only the x_sky-z_los components.
    base = rotation_matrix(90.0, 0.0, 0.0)
    viewed = rotation_matrix(90.0, 0.0, 37.0)
    expected_view = np.array(
        [
            [np.cos(np.deg2rad(37.0)), 0.0, np.sin(np.deg2rad(37.0))],
            [0.0, 1.0, 0.0],
            [-np.sin(np.deg2rad(37.0)), 0.0, np.cos(np.deg2rad(37.0))],
        ],
        dtype=np.float32,
    )
    assert np.allclose(viewed @ base.T, expected_view, atol=1e-6)
    assert np.allclose(viewed @ z_axis, [0.0, 1.0, 0.0], atol=1e-6)

    # 1) Uniform magnetic field in the plane of the sky.
    x = np.linspace(-1.0, 1.0, 16, dtype=np.float32)
    y = np.linspace(-1.0, 1.0, 16, dtype=np.float32)
    z = np.zeros((16, 16), dtype=np.float32)
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    rho = np.ones_like(X, dtype=np.float32)
    Bx = np.ones_like(X, dtype=np.float32)
    By = np.zeros_like(X, dtype=np.float32)
    Bz = np.zeros_like(X, dtype=np.float32)
    Bmag = np.sqrt(Bx * Bx + By * By + Bz * Bz)
    bx = Bx / Bmag
    by = By / Bmag
    cos_2psi = (by * by - bx * bx) / (bx * bx + by * by + 1e-30)
    sin_2psi = (-2.0 * bx * by) / (bx * bx + by * by + 1e-30)
    Q = rho * cos_2psi
    U = rho * sin_2psi
    PA = 0.5 * np.arctan2(U, Q)
    assert np.allclose(np.abs(PA), np.pi / 2.0, atol=0.1), "Plane-of-sky uniform field should give a uniform PA."

    # A non-axis-aligned field catches an incorrect Stokes-U sign. After the
    # 90-degree E-to-B rotation, PA_B must recover the original 30-degree B PA.
    theta_b = np.deg2rad(30.0)
    bx = np.full_like(X, np.cos(theta_b))
    by = np.full_like(X, np.sin(theta_b))
    q_e = by * by - bx * bx
    u_e = -2.0 * bx * by
    pa_e = 0.5 * np.arctan2(u_e, q_e)
    pa_b = np.mod(pa_e + np.pi, np.pi) - np.pi / 2.0
    assert np.allclose(pa_b, theta_b, atol=1e-6), "PA_B must recover a 30-degree projected B field."

    # 2) Uniform magnetic field along the line of sight.
    Bx = np.zeros_like(X, dtype=np.float32)
    By = np.zeros_like(X, dtype=np.float32)
    Bz = np.ones_like(X, dtype=np.float32)
    bx = Bx / np.maximum(np.sqrt(Bx * Bx + By * By + Bz * Bz), 1e-30)
    by = By / np.maximum(np.sqrt(Bx * Bx + By * By + Bz * Bz), 1e-30)
    cos2_gamma = bx * bx + by * by
    assert np.allclose(cos2_gamma, 0.0), "Field along the LOS should give zero projected polarization weight."

    # 3) Oppositely oriented projected fields along the line of sight.
    Bx = np.array([1.0, -1.0], dtype=np.float32)
    By = np.zeros_like(Bx)
    cos_2psi = (By * By - Bx * Bx) / (Bx * Bx + By * By + 1e-30)
    sin_2psi = (-2.0 * Bx * By) / (Bx * Bx + By * By + 1e-30)
    assert np.allclose(cos_2psi, -1.0), "Opposite projected fields should retain the same PA modulo 180°"
    print("Diagnostics completed successfully.")


def main() -> None:
    """Run the quick test, compute the polarization map, and save outputs."""
    config = ModelConfig()
    print("Using a small test configuration first...")
    if config.quick_test:
        print(f"Quick-test grid: {config.quick_nx}x{config.quick_ny}x{config.quick_n_los}")
    else:
        print(f"Full grid: {config.nx}x{config.ny}x{config.n_los}")

    run_diagnostics(config)
    print("Computing polarization map...")
    I, Q, U, P, polarization_fraction, PA_E, PA_B, x_sky, y_sky = compute_polarization_maps(config)

    assert I.shape == (config.nx, config.ny) if not config.quick_test else I.shape == (config.quick_nx, config.quick_ny), "Final Stokes I map has the wrong shape"
    assert Q.shape == I.shape, "Final Stokes Q map has the wrong shape"
    assert U.shape == I.shape, "Final Stokes U map has the wrong shape"
    assert PA_B.shape == I.shape, "Final magnetic-field-angle map has the wrong shape"

    print(f"I min/max: {np.nanmin(I):.3e}/{np.nanmax(I):.3e}")
    print(f"polarization_fraction min/max: {np.nanmin(polarization_fraction):.3e}/{np.nanmax(polarization_fraction):.3e}")

    npz_path, png_path = save_outputs(I, Q, U, P, polarization_fraction, PA_E, PA_B, x_sky, y_sky, config)
    print(f"Saved numerical products to {npz_path}")
    print(f"Saved figure to {png_path}")


if __name__ == "__main__":
    main()
