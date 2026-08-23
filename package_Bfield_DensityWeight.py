"""Approximate dust-polarization map from a density field and a magnetic-field model.

This script builds a regular observer-frame image grid, inverse-rotates every
observer-frame voxel into the original model frame, evaluates a density field and
an existing magnetic-field model, rotates the magnetic field into the observer
frame, and integrates density-weighted or simplified thermal-transfer Stokes
parameters along the line of sight.

The magnetic-field model is imported from package_Bfield and evaluated through a
small compatibility wrapper so the rest of the script does not depend on the
exact function signature.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

from astroplot.polarization import plot_polarization_vectors
from astroplot.stokes import plot_stokes_product
from astroplot.style import subplots as astro_subplots
from astroplot.utils import image_extent, save_figure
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
    # POLARIS detector full width 3200 au and spherical-grid outer radius 2000 au.
    map_half_size_au: float = 1600.0
    los_half_size_au: float = 2000.0
    # Match POLARIS detector rays: samples are pixel centers, not map edges.
    polaris_center_sampling: bool = True

    # Magnetic-field reference radius r0 in
    # R_pol(r) = torus_r_distance * (r / r0)**q.
    # This is independent of the map size, LOS depth, and density boundary.
    magnetic_reference_radius_au: float = 70.0

    # HOPS-370 Ulrich rotating-collapse envelope.  Density orientation is
    # independent of the magnetic-field/observer orientation below.  A None
    # angle inherits the corresponding observer angle for backward-compatible
    # aligned models.
    density_model: str = "ulrich"
    density_inner_radius_au: float = 0.1
    density_outer_radius_au: float = 2000.0
    density_floor: float = 0.0
    density_stellar_mass_msun: float = 2.5
    density_infall_rate_msun_per_year: float = 3.2e-5
    # Match the active server HOPS-370 model (magnetic r0 remains 70 au above).
    density_centrifugal_radius_au: float = 61.9
    density_cavity_enabled: bool = True
    density_cavity_factor: float = 0.33
    density_cavity_xi: float = 1.12
    density_cavity_z0_au: float = 1.0
    # HH211 flattened power-law density:
    # rho(r,theta) = rho0 * (r/r0)**p * sin(theta)**f.
    # The published rho0 is treated as an H2 number density and converted to
    # mass density (g cm^-3) for compatibility with the thermal-transfer code.
    density_flatten_reference_number_cm3: float = 6.2e8
    density_flatten_reference_radius_au: float = 20.0
    density_flatten_power_index: float = -1.5
    density_flatten_factor_index: float = 1.0
    density_flatten_mean_molecular_weight: float = 2.8
    density_inclination_deg: Optional[float] = None
    density_position_angle_deg: Optional[float] = None
    density_viewing_angle_deg: Optional[float] = None

    # Viewing geometry: rotation of the complete model into the observer frame.
    inclination_deg: float = 0.0
    position_angle_deg: float = 0.0
    viewing_angle_deg: float = 0.0  # rotation about the original model +z axis

    # Magnetic-field model parameters used by B_field_plot_polaris_style
    # Select "polaris_style" (existing model) or "hourglass" (thesis Eq. 4.7).
    magnetic_field_model: str = "polaris_style"
    mag_field_strength: float = 1.0
    # Historical API name: this is not the radius of a toroidal-field region.
    # It is the poloidal field-line curvature scale R_pol at r=r0.
    torus_r_distance: float = 100.0
    ratio: float = 0
    # Intrinsic x-axis tilt used only by the aligned magnetic-field models.
    field_inclination_deg: float = 0.0
    misalignment_angle_deg: float = 0.0
    # Radial exponent of the poloidal curvature scale; not a density index.
    q: float = 1.05100208
    anti_rotate: bool = False

    # Greta Masters thesis Eq. (4.7) hourglass parameters. The published
    # alpha is in cm^-2; coordinates in this package remain in au.
    hourglass_alpha_cm2: float = 1.0e-33
    hourglass_core_radius_au: float = np.inf

    # Polarization parameters
    intrinsic_polarization_fraction: float = 1
    use_cos2_gamma: bool = True
    # Stokes integration mode: "density_weighted" preserves the historical
    # approximation, "thin"/"rt_weighted" add optically thin thermal
    # emissivity, "scalar" adds common extinction, and "linear_rt" adds the
    # POLARIS-like linear dichroic I<->Q/U terms without Stokes V.
    radiative_transfer_mode: str = "thin"
    # Active POLARIS detector uses its single wavelength bin at lambda_min=1 mm.
    # wavelength is optional for backward compatibility; when both are set they
    # must agree. Use observing_wavelength_m=... with frequency=None to specify
    # a wavelength directly.
    observing_frequency_hz: Optional[float] = 299.792458e9
    observing_wavelength_m: Optional[float] = None
    # Temperature model. For "power_law",
    # T(r) = temperature_reference_k * (r / temperature_reference_radius_au)
    #        ** temperature_power_law_index.
    temperature_profile: str = "power_law"
    temperature_reference_k: float = 1000.0
    temperature_reference_radius_au: float = 1.0
    temperature_power_law_index: float = -0.35
    dust_temperature_k: float = 30.0
    # Optional (nx, ny, n_los) observer-grid temperature cube.  It can also be
    # supplied directly to compute_polarization_maps(..., temperature_cube=).
    temperature_cube: Optional[np.ndarray] = None
    kappa_I_cm2_g: float = 1.0
    kappa_P_cm2_g: float = 1.0
    # Scalar extinction. None uses kappa_I_cm2_g.
    kappa_ext_cm2_g: Optional[float] = None
    # Linear dichroic extinction opacity. None uses kappa_P_cm2_g.  The local
    # coefficient is additionally reduced by p0*f_align*sin(gamma)^2, matching
    # the same effective aligned-grain fraction used by polarized emission.
    kappa_P_ext_cm2_g: Optional[float] = None
    p0: Optional[float] = None
    f_align: float = 1.0
    # Optional post-integration operations. All are applied to I/Q/U, never PA.
    # The active POLARIS fitting pipeline is rotate(order=5) -> beam ->
    # resize(order=1). Beam sigmas are in pixels of the array at convolution.
    postprocess_rotation_deg: float = 0.0
    postprocess_rotation_order: int = 5
    postprocess_resize_order: int = 1
    postprocess_sequence: str = "rotate_beam_resize"
    postprocess_nx: Optional[int] = None
    postprocess_ny: Optional[int] = None
    beam_sigma_x_pixels: Optional[float] = None
    beam_sigma_y_pixels: Optional[float] = None
    beam_position_angle_deg: float = 0.0
    # Fraction of the peak integrated intensity used for vector visibility.
    segment_threshold: float = 1e-8

    # Plot parameters
    vector_stride: int = 6 #plot every n pixels
    vector_scale: float = 5.0 # the length of the segments
    # Display-only half-width. None shows the full calculated map.
    plot_half_size_au: Optional[float] = None

    # Output location for PNG and NPZ products.
    output_dir: str = "/Users/shang-jing/Documents/Study/Python_Package/Bfield_DensityWeight_Output"


@dataclass(frozen=True)
class PreparedPolarizationContext:
    """Read-only MCMC invariants for repeated polarization evaluations.

    The context contains only quantities that are independent of the magnetic
    geometry parameters and RT coefficients.  A configuration signature is
    checked on every use so a context cannot silently be reused after changing
    observer geometry, density, temperature, wavelength, or grid sampling.
    """

    signature: tuple
    x_sky: np.ndarray
    y_sky: np.ndarray
    z_los: np.ndarray
    x_model: np.ndarray
    y_model: np.ndarray
    z_model: np.ndarray
    rho: np.ndarray
    valid_density: np.ndarray
    observer_matrix: np.ndarray
    bnu: Optional[np.ndarray]
    ds_au: float


AU_IN_CM = 1.495978707e13
PLANCK_H_CGS = 6.62607015e-27
LIGHT_SPEED_CGS = 2.99792458e10
BOLTZMANN_CGS = 1.380649e-16

# Full POLARIS evolves S=(I,Q,U,V)^T with dS/ds=j-KS. ``linear_rt`` implements
# only the analytic I/Q/U thermal subset with scalar and linear dichroic
# extinction. Circular/birefringent Q/U/V conversion and scattering remain
# deliberately unimplemented, so this description still records the boundary
# between the fast fitting approximation and the complete POLARIS matrix.
FULL_STOKES_STAGE3_DESCRIPTION = "dS/ds = j - K S for S=(I,Q,U,V), including dichroic and circular coupling"


def resolve_observing_frequency_hz(config: ModelConfig) -> float:
    """Resolve and validate the configured wavelength/frequency pair."""
    frequency = config.observing_frequency_hz
    wavelength = config.observing_wavelength_m
    if frequency is None and wavelength is None:
        raise ValueError("set observing_frequency_hz or observing_wavelength_m")
    if frequency is not None:
        frequency = float(frequency)
        if not np.isfinite(frequency) or frequency <= 0.0:
            raise ValueError("observing_frequency_hz must be finite and positive")
    if wavelength is not None:
        wavelength = float(wavelength)
        if not np.isfinite(wavelength) or wavelength <= 0.0:
            raise ValueError("observing_wavelength_m must be finite and positive")
        wavelength_frequency = (LIGHT_SPEED_CGS / 100.0) / wavelength
        if frequency is not None and not np.isclose(
            frequency, wavelength_frequency, rtol=1.0e-10, atol=0.0
        ):
            raise ValueError(
                "observing_frequency_hz and observing_wavelength_m are inconsistent: "
                f"{frequency:g} Hz versus c/lambda={wavelength_frequency:g} Hz"
            )
        frequency = wavelength_frequency
    return float(frequency)


def planck_nu(frequency_hz: float, temperature_k: np.ndarray | float) -> np.ndarray:
    """Exact Planck function B_nu in erg s^-1 cm^-2 Hz^-1 sr^-1.

    The implementation uses expm1 for accuracy in the Rayleigh-Jeans regime
    and an asymptotic zero for very large h*nu/(k*T). Temperatures must be
    finite and strictly positive wherever they are supplied.
    """
    frequency_hz = float(frequency_hz)
    if not np.isfinite(frequency_hz) or frequency_hz <= 0.0:
        raise ValueError("observing_frequency_hz must be finite and positive")
    temperature = np.asarray(temperature_k, dtype=np.float64)
    if np.any(~np.isfinite(temperature)) or np.any(temperature <= 0.0):
        raise ValueError("dust temperature must be finite and strictly positive")
    exponent = PLANCK_H_CGS * frequency_hz / (BOLTZMANN_CGS * temperature)
    denominator = np.expm1(np.minimum(exponent, 700.0))
    result = 2.0 * PLANCK_H_CGS * frequency_hz**3 / LIGHT_SPEED_CGS**2 / denominator
    return np.where(exponent > 700.0, 0.0, result)


def rotation_matrix(
    inclination_deg: float,
    position_angle_deg: float,
    viewing_angle_deg: float = 0.0,
) -> np.ndarray:
    """Construct a rotation matrix from model frame to observer frame.

    Model-to-observer conventions adopted here:
    - with all angles zero, +x_model -> +x_sky (right),
      +y_model -> +y_sky (up), and +z_model -> +z_los (toward observer);
    - inclination rotates about +x_model so model +z moves toward +y_sky;
    - viewing_angle rotates the model about its original +z/toroidal axis;
      it cannot change the direction of that +z axis itself;
    - position_angle is a final sky-plane roll about +z_los; positive angles
      follow the astronomical convention from image-up toward image-right and
      do not change the physical LOS direction.
    The transformed model +z axis (before position angle) is independent of
    viewing_angle and is exactly (0, sin(i), cos(i)).

    The matrix is applied as:
        coords_obs = Rz_los(-position_angle) @ Rx(-inclination)
                     @ Rz_model(-viewing_angle) @ coords_model
    """

    inc = np.deg2rad(inclination_deg)
    pa = np.deg2rad(position_angle_deg)
    view = np.deg2rad(viewing_angle_deg)
    cos_i, sin_i = np.cos(inc), np.sin(inc)
    cos_pa, sin_pa = np.cos(pa), np.sin(pa)
    cos_view, sin_view = np.cos(view), np.sin(view)

    rx_inclination = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, cos_i, sin_i],
            [0.0, -sin_i, cos_i],
        ],
        dtype=np.float32,
    )
    rz_viewing = np.array(
        [
            [cos_view, sin_view, 0.0],
            [-sin_view, cos_view, 0.0],
            [0.0, 0.0, 1.0],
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
    return rz_los @ rx_inclination @ rz_viewing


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
        inclination_angle=config.field_inclination_deg,
    )
    model_name = config.magnetic_field_model.strip().lower()
    if model_name == "polaris_style":
        Bx, By, Bz = field_model.B_field_plot_polaris_style(
            position,
            r0=config.magnetic_reference_radius_au,
            misalignment_angle_deg=config.misalignment_angle_deg,
            q=config.q,
            anti_rotate=config.anti_rotate,
        )
    elif model_name == "hourglass":
        Bx, By, Bz = field_model.B_field_hourglass(
            position,
            alpha_cm2=config.hourglass_alpha_cm2,
            core_radius_au=config.hourglass_core_radius_au,
            misalignment_angle_deg=config.misalignment_angle_deg,
            anti_rotate=config.anti_rotate,
        )
    elif model_name == "polaris_aligned":
        Bx, By, Bz = field_model.B_field_polaris_aligned(
            position,
            r0=config.magnetic_reference_radius_au,
            q=config.q,
            anti_rotate=config.anti_rotate,
        )
    elif model_name == "hourglass_aligned":
        Bx, By, Bz = field_model.B_field_hourglass_aligned(
            position,
            alpha_cm2=config.hourglass_alpha_cm2,
            core_radius_au=config.hourglass_core_radius_au,
            anti_rotate=config.anti_rotate,
        )
    else:
        raise ValueError(
            "magnetic_field_model must be 'polaris_style', 'hourglass', "
            "'polaris_aligned', or 'hourglass_aligned'; "
            f"received {config.magnetic_field_model!r}"
        )
    return np.asarray(Bx, dtype=np.float32), np.asarray(By, dtype=np.float32), np.asarray(Bz, dtype=np.float32)


def solve_mu0(r: np.ndarray, mu: np.ndarray, Rc: float) -> np.ndarray:
    """Solve the physical Ulrich streamline root.

    Inputs use one consistent length unit.  In the three-real-root region the
    root in the same hemisphere as ``mu`` with the largest absolute value is
    the continuous infalling-envelope branch.  The upper branch is selected
    deterministically on the exact midplane.
    """
    r, mu = np.broadcast_arrays(np.asarray(r, dtype=float), np.asarray(mu, dtype=float))
    if not np.isfinite(Rc) or Rc <= 0.0:
        raise ValueError("Rc must be finite and positive")

    s = r / float(Rc)
    p = s - 1.0
    cubic_q = -mu * s
    discriminant = (0.5 * cubic_q) ** 2 + (p / 3.0) ** 3
    root = np.full(r.shape, np.nan, dtype=float)

    one_root = discriminant >= 0.0
    sqrt_disc = np.sqrt(np.maximum(discriminant, 0.0))
    root[one_root] = (
        np.cbrt(-0.5 * cubic_q[one_root] + sqrt_disc[one_root])
        + np.cbrt(-0.5 * cubic_q[one_root] - sqrt_disc[one_root])
    )

    three_roots = ~one_root
    if np.any(three_roots):
        p3 = p[three_roots]
        amplitude = 2.0 * np.sqrt(np.maximum(-p3 / 3.0, 0.0))
        acos_arg = np.zeros_like(amplitude)
        nonzero = amplitude > 0.0
        acos_arg[nonzero] = (
            3.0 * cubic_q[three_roots][nonzero] / (2.0 * p3[nonzero])
            * np.sqrt(-3.0 / p3[nonzero])
        )
        phase = np.arccos(np.clip(acos_arg, -1.0, 1.0)) / 3.0
        candidates = np.stack(
            [amplitude * np.cos(phase - 2.0 * np.pi * k / 3.0) for k in range(3)],
            axis=0,
        )
        mu_local = mu[three_roots]
        desired_sign = np.where(mu_local < 0.0, -1.0, 1.0)
        eligible = (candidates * desired_sign[None, :]) >= -1e-12
        eligible &= np.abs(candidates) >= np.abs(mu_local)[None, :] - 1e-10
        scores = np.where(eligible, np.abs(candidates), -np.inf)
        chosen = np.argmax(scores, axis=0)
        selected = np.take_along_axis(candidates, chosen[None, :], axis=0)[0]
        selected[np.all(~eligible, axis=0)] = np.nan
        root[three_roots] = selected

    residual = root**3 + root * p + cubic_q
    valid = (
        np.isfinite(root)
        & (root >= -1.0 - 1e-9)
        & (root <= 1.0 + 1e-9)
        & (np.abs(residual) <= 1e-8 * np.maximum(1.0, s))
    )
    return np.where(valid, np.clip(root, -1.0, 1.0), np.nan)


def ulrich_density(x: np.ndarray, y: np.ndarray, z: np.ndarray, parameters: ModelConfig) -> np.ndarray:
    """Vectorized physical equivalent of ``Kawas_math.py::Urich_density``.

    The package uses au and returns g cm^-3, whereas Kawas uses SI coordinates
    and returns kg m^-3.  Both select the same continuous infalling streamline
    branch, including the upper physical branch on the exact midplane.
    """
    # Match the constants used by the current Kawas implementation, converted
    # from SI to cgs where necessary.
    au_cm = 1.495978707e13
    msun_g = 1.9884754153381438e33
    year_s = 365.25 * 24.0 * 3600.0
    gravitational_constant = 6.67430e-8

    x, y, z = np.broadcast_arrays(
        np.asarray(x, dtype=float), np.asarray(y, dtype=float), np.asarray(z, dtype=float)
    )
    r_au = np.sqrt(x*x + y*y + z*z)
    active = (
        np.isfinite(r_au)
        & (r_au >= parameters.density_inner_radius_au)
        & (r_au <= parameters.density_outer_radius_au)
        & (r_au > 0.0)
    )
    rho = np.zeros(r_au.shape, dtype=float)
    if not np.any(active):
        return rho.astype(np.float32)

    r = r_au[active]
    mu = np.clip(z[active] / r, -1.0, 1.0)
    rc_au = float(parameters.density_centrifugal_radius_au)
    mu0 = solve_mu0(r, mu, rc_au)

    ratio = np.full_like(mu, np.nan)
    regular = np.abs(mu0) > 1.0e-12
    ratio[regular] = mu[regular] / mu0[regular]
    # Outside Rc the physical exact-midplane limit has mu0=0.  This is the
    # explicit limit used by the updated Kawas function, not epsilon division.
    midplane_outer = ~regular & (r > rc_au)
    ratio[midplane_outer] = 1.0 - rc_au / r[midplane_outer]

    term1 = 1.0 + ratio
    term2 = ratio + 2.0 * mu0**2 * rc_au / r
    valid = (
        np.isfinite(term1) & np.isfinite(term2)
        & (term1 > 0.0) & (term2 > 0.0)
    )

    r_cm = r * au_cm
    stellar_mass = parameters.density_stellar_mass_msun * msun_g
    infall_rate = parameters.density_infall_rate_msun_per_year * msun_g / year_s
    prefactor = infall_rate / (
        4.0 * np.pi
        * np.sqrt(gravitational_constant * stellar_mass * r_cm**3)
    )
    local_rho = np.zeros_like(r)
    local_rho[valid] = prefactor[valid] / (
        np.sqrt(term1[valid]) * term2[valid]
    )
    local_rho[~np.isfinite(local_rho) | (local_rho < 0.0)] = 0.0
    rho[active] = local_rho
    return rho.astype(np.float32)


def cavity_mask(x: np.ndarray, y: np.ndarray, z: np.ndarray, parameters: ModelConfig) -> np.ndarray:
    """Return the bipolar HOPS-370 cavity mask in intrinsic coordinates.

    The dimensionally explicit convention is |z|/au > z0/au + (R_cyl/au)^xi;
    because inputs are in au, the numerical comparison below is in au units.
    """
    cylindrical_radius_au = np.sqrt(np.asarray(x, dtype=float)**2 + np.asarray(y, dtype=float)**2)
    return np.abs(np.asarray(z, dtype=float)) > (
        parameters.density_cavity_z0_au + cylindrical_radius_au**parameters.density_cavity_xi
    )


def flattened_power_law_density(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    parameters: ModelConfig,
) -> np.ndarray:
    """Return the HH211 flattened power-law mass density in g cm^-3.

    The intrinsic formula is

    ``rho = rho0 * (r/r0)**p * sin(theta)**f``,

    where ``theta=acos(z/r)``. ``rho0`` is configured as an H2 number density
    in cm^-3 and converted with ``rho0_mass = n0 * mu * m_H`` so this model can
    be used safely by the existing opacity and Planck-emission calculations.
    """
    x, y, z = np.broadcast_arrays(
        np.asarray(x, dtype=float),
        np.asarray(y, dtype=float),
        np.asarray(z, dtype=float),
    )
    r_au = np.sqrt(x*x + y*y + z*z)
    active = (
        np.isfinite(r_au)
        & (r_au >= float(parameters.density_inner_radius_au))
        & (r_au <= float(parameters.density_outer_radius_au))
        & (r_au > 0.0)
    )
    rho = np.zeros(r_au.shape, dtype=float)
    if not np.any(active):
        return rho.astype(np.float32)

    n0 = float(parameters.density_flatten_reference_number_cm3)
    r0_au = float(parameters.density_flatten_reference_radius_au)
    power_index = float(parameters.density_flatten_power_index)
    factor_index = float(parameters.density_flatten_factor_index)
    mean_molecular_weight = float(parameters.density_flatten_mean_molecular_weight)
    values = (n0, r0_au, power_index, factor_index, mean_molecular_weight)
    if not all(np.isfinite(value) for value in values):
        raise ValueError("all flattened-density parameters must be finite")
    if n0 < 0.0 or r0_au <= 0.0 or mean_molecular_weight <= 0.0:
        raise ValueError(
            "flattened density requires n0>=0, r0>0, and mean molecular weight>0"
        )

    radius = r_au[active]
    cos_theta = np.clip(z[active] / radius, -1.0, 1.0)
    sin_theta = np.sqrt(np.maximum(0.0, 1.0 - cos_theta*cos_theta))
    hydrogen_mass_g = 1.6735575e-24
    rho0_g_cm3 = n0 * mean_molecular_weight * hydrogen_mass_g
    local_rho = (
        rho0_g_cm3
        * (radius / r0_au) ** power_index
        * sin_theta ** factor_index
    )
    local_rho[~np.isfinite(local_rho) | (local_rho < 0.0)] = 0.0
    rho[active] = local_rho
    return rho.astype(np.float32)


def total_density(x: np.ndarray, y: np.ndarray, z: np.ndarray, parameters: ModelConfig) -> np.ndarray:
    """Return the selected intrinsic density model in g cm^-3."""
    model_name = parameters.density_model.strip().lower()
    if model_name == "ulrich":
        rho = ulrich_density(x, y, z, parameters)
    elif model_name in {"flattened_power_law", "flatten", "hh211"}:
        return flattened_power_law_density(x, y, z, parameters)
    else:
        raise ValueError(
            "density_model must be 'ulrich' or 'flattened_power_law'; "
            f"received {parameters.density_model!r}"
        )
    if parameters.density_cavity_enabled:
        if not 0.0 <= parameters.density_cavity_factor <= 1.0:
            raise ValueError("density_cavity_factor must lie in [0, 1]")
        rho = np.where(
            cavity_mask(x, y, z, parameters),
            parameters.density_cavity_factor * rho,
            rho,
        )
    return np.asarray(rho, dtype=np.float32)


def test_axisymmetry(parameters: ModelConfig, seed: int = 370, n_points: int = 2048) -> dict:
    """Validate intrinsic density invariance under rotations about +z."""
    rng = np.random.default_rng(seed)
    radius = parameters.density_outer_radius_au
    xyz = rng.uniform(-radius, radius, size=(3, n_points))
    angles = (0, 30, 60, 90, 120, 180, 270)
    report = {}
    original_setting = parameters.density_cavity_enabled
    try:
        for enabled in (False, True):
            parameters.density_cavity_enabled = enabled
            reference = total_density(*xyz, parameters)
            differences = []
            for angle_deg in angles:
                angle = np.deg2rad(angle_deg)
                xr = xyz[0] * np.cos(angle) - xyz[1] * np.sin(angle)
                yr = xyz[0] * np.sin(angle) + xyz[1] * np.cos(angle)
                rotated = total_density(xr, yr, xyz[2], parameters)
                scale = np.maximum(np.maximum(np.abs(reference), np.abs(rotated)), 1e-40)
                differences.append(np.abs(reference - rotated) / scale)
            difference = np.concatenate(differences)
            report["cavity_enabled" if enabled else "cavity_disabled"] = {
                "maximum_relative_difference": float(np.max(difference)),
                "median_relative_difference": float(np.median(difference)),
            }
    finally:
        parameters.density_cavity_enabled = original_setting
    return report


def build_observer_grid(config: ModelConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create an observer grid and magnetic-field model-frame coordinates."""
    if config.quick_test:
        nx, ny, n_los = config.quick_nx, config.quick_ny, config.quick_n_los
    else:
        nx, ny, n_los = config.nx, config.ny, config.n_los

    def sample_axis(half_size: float, count: int) -> np.ndarray:
        if count < 1:
            raise ValueError("observer-grid dimensions must be positive")
        if config.polaris_center_sampling:
            width = 2.0 * float(half_size)
            return (-half_size + (np.arange(count) + 0.5) * width / count).astype(np.float32)
        return np.linspace(-half_size, half_size, count, dtype=np.float32)

    x_sky = sample_axis(config.map_half_size_au, nx)
    y_sky = sample_axis(config.map_half_size_au, ny)
    z_los = sample_axis(config.los_half_size_au, n_los)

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


def build_density_coordinates(
    x_sky: np.ndarray,
    y_sky: np.ndarray,
    z_los: np.ndarray,
    config: ModelConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Inverse-rotate observer voxels into the independent density frame."""
    inclination = (
        config.inclination_deg
        if config.density_inclination_deg is None
        else config.density_inclination_deg
    )
    position_angle = (
        config.position_angle_deg
        if config.density_position_angle_deg is None
        else config.density_position_angle_deg
    )
    viewing_angle = (
        config.viewing_angle_deg
        if config.density_viewing_angle_deg is None
        else config.density_viewing_angle_deg
    )
    X_sky, Y_sky, Z_los = np.meshgrid(x_sky, y_sky, z_los, indexing="ij")
    density_matrix = rotation_matrix(inclination, position_angle, viewing_angle)
    return rotate_coordinates(X_sky, Y_sky, Z_los, np.linalg.inv(density_matrix))


def _temperature_on_grid(
    config: ModelConfig,
    grid_shape: Tuple[int, int, int],
    temperature_cube: Optional[np.ndarray],
    radius_au: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Return a validated observer-frame temperature cube in kelvin.

    An explicitly supplied cube has highest priority. Otherwise the configured
    constant or spherical power-law profile is evaluated. The radius floor at
    the density inner boundary prevents an unphysical zero temperature at the
    exact origin when the requested power-law index is positive.
    """
    supplied = config.temperature_cube if temperature_cube is None else temperature_cube
    if supplied is not None:
        temperature = np.asarray(supplied, dtype=np.float64)
        if temperature.shape != grid_shape:
            raise ValueError(
                f"temperature cube must have observer-grid shape {grid_shape}; "
                f"received {temperature.shape}"
            )
    else:
        profile = config.temperature_profile.strip().lower()
        if profile == "constant":
            temperature = np.full(grid_shape, config.dust_temperature_k, dtype=np.float64)
        elif profile == "power_law":
            if radius_au is None or np.shape(radius_au) != grid_shape:
                raise ValueError(
                    "power-law temperature requires radius_au with observer-grid "
                    f"shape {grid_shape}"
                )
            t0 = float(config.temperature_reference_k)
            r0 = float(config.temperature_reference_radius_au)
            exponent = float(config.temperature_power_law_index)
            if not np.isfinite(t0) or t0 <= 0.0:
                raise ValueError("temperature_reference_k must be finite and positive")
            if not np.isfinite(r0) or r0 <= 0.0:
                raise ValueError("temperature_reference_radius_au must be finite and positive")
            if not np.isfinite(exponent):
                raise ValueError("temperature_power_law_index must be finite")
            radius = np.asarray(radius_au, dtype=np.float64)
            radius_floor = max(float(config.density_inner_radius_au), np.finfo(float).tiny)
            temperature = t0 * (np.maximum(radius, radius_floor) / r0) ** exponent
        else:
            raise ValueError("temperature_profile must be 'constant' or 'power_law'")
    if np.any(~np.isfinite(temperature)) or np.any(temperature <= 0.0):
        raise ValueError("all dust temperatures must be finite and strictly positive")
    return temperature


def _validate_transfer_config(config: ModelConfig) -> str:
    mode = config.radiative_transfer_mode.strip().lower()
    aliases = {
        "optically_thin": "thin",
        "rt_weighted": "thin",
        "density": "density_weighted",
    }
    mode = aliases.get(mode, mode)
    if mode not in {"density_weighted", "thin", "scalar", "linear_rt"}:
        raise ValueError(
            "radiative_transfer_mode must be 'density_weighted', 'thin', "
            "'rt_weighted', 'scalar', or 'linear_rt'"
        )
    for name, value in (
        ("kappa_I_cm2_g", config.kappa_I_cm2_g),
        ("kappa_P_cm2_g", config.kappa_P_cm2_g),
        ("f_align", config.f_align),
    ):
        if not np.isfinite(value) or value < 0.0:
            raise ValueError(f"{name} must be finite and non-negative")
    p0 = config.intrinsic_polarization_fraction if config.p0 is None else config.p0
    if not np.isfinite(p0) or p0 < 0.0:
        raise ValueError("p0 must be finite and non-negative")
    if not 0.0 <= config.f_align <= 1.0:
        raise ValueError("f_align must lie in [0, 1]")
    kappa_ext = config.kappa_I_cm2_g if config.kappa_ext_cm2_g is None else config.kappa_ext_cm2_g
    if not np.isfinite(kappa_ext) or kappa_ext < 0.0:
        raise ValueError("kappa_ext_cm2_g must be finite and non-negative")
    kappa_P_ext = (
        config.kappa_P_cm2_g
        if config.kappa_P_ext_cm2_g is None
        else config.kappa_P_ext_cm2_g
    )
    if not np.isfinite(kappa_P_ext) or kappa_P_ext < 0.0:
        raise ValueError("kappa_P_ext_cm2_g must be finite and non-negative")
    if mode == "linear_rt" and kappa_P_ext * p0 * config.f_align > kappa_ext:
        raise ValueError(
            "linear_rt requires kappa_P_ext_cm2_g*p0*f_align <= "
            "kappa_ext_cm2_g so both normal-mode extinction coefficients "
            "remain non-negative"
        )
    return mode


_PREPARED_CONTEXT_CONFIG_FIELDS = (
    "quick_test",
    "nx",
    "ny",
    "n_los",
    "quick_nx",
    "quick_ny",
    "quick_n_los",
    "map_half_size_au",
    "los_half_size_au",
    "polaris_center_sampling",
    "density_model",
    "density_inner_radius_au",
    "density_outer_radius_au",
    "density_floor",
    "density_stellar_mass_msun",
    "density_infall_rate_msun_per_year",
    "density_centrifugal_radius_au",
    "density_cavity_enabled",
    "density_cavity_factor",
    "density_cavity_xi",
    "density_cavity_z0_au",
    "density_flatten_reference_number_cm3",
    "density_flatten_reference_radius_au",
    "density_flatten_power_index",
    "density_flatten_factor_index",
    "density_flatten_mean_molecular_weight",
    "density_inclination_deg",
    "density_position_angle_deg",
    "density_viewing_angle_deg",
    "inclination_deg",
    "position_angle_deg",
    "viewing_angle_deg",
    "temperature_profile",
    "temperature_reference_k",
    "temperature_reference_radius_au",
    "temperature_power_law_index",
    "dust_temperature_k",
)


def _prepared_context_signature(config: ModelConfig) -> tuple:
    """Return the immutable-science signature required by a prepared context."""
    values = tuple(getattr(config, name) for name in _PREPARED_CONTEXT_CONFIG_FIELDS)
    # The resolved frequency catches changes through either wavelength or
    # frequency while treating scientifically identical pairs identically.
    return values + (
        resolve_observing_frequency_hz(config),
        config.temperature_cube is None,
    )


def _read_only(array: np.ndarray) -> np.ndarray:
    """Mark a newly prepared array read-only and return it."""
    result = np.asarray(array)
    result.setflags(write=False)
    return result


def prepare_polarization_context(
    config: ModelConfig,
    temperature_cube: Optional[np.ndarray] = None,
    include_thermal: bool = True,
) -> PreparedPolarizationContext:
    """Precompute parameter-invariant grids, density, and thermal weights.

    This is an explicit cache intended for repeated MCMC evaluations.  It does
    not cache the magnetic field, its coordinate-dependent geometry, Stokes
    emissivities, RT propagation, postprocessing, or likelihood products.
    Those remain recomputed for every parameter vector.
    """
    _validate_transfer_config(config)
    if config.temperature_cube is not None:
        raise ValueError(
            "for an explicit prepared snapshot, pass temperature_cube to "
            "prepare_polarization_context() and leave config.temperature_cube=None"
        )
    x_sky, y_sky, z_los, x_model, y_model, z_model = build_observer_grid(config)
    x_density, y_density, z_density = build_density_coordinates(
        x_sky, y_sky, z_los, config
    )
    # Preserve the production density dtype exactly.  Promoting this cached
    # array would alter the historical density-weighted accumulation by a few
    # floating-point ulps even though the stored values are identical.
    rho = total_density(x_density, y_density, z_density, config)
    matrix = rotation_matrix(
        config.inclination_deg,
        config.position_angle_deg,
        config.viewing_angle_deg,
    )
    bnu = None
    if include_thermal:
        radius_au = np.sqrt(x_model*x_model + y_model*y_model + z_model*z_model)
        temperature = _temperature_on_grid(
            config, rho.shape, temperature_cube, radius_au=radius_au
        )
        bnu = planck_nu(resolve_observing_frequency_hz(config), temperature)
    ds_au = (
        float(z_los[1] - z_los[0])
        if z_los.size > 1
        else 2.0*float(config.los_half_size_au)
    )
    return PreparedPolarizationContext(
        signature=_prepared_context_signature(config),
        x_sky=_read_only(x_sky),
        y_sky=_read_only(y_sky),
        z_los=_read_only(z_los),
        x_model=_read_only(x_model),
        y_model=_read_only(y_model),
        z_model=_read_only(z_model),
        rho=_read_only(rho),
        valid_density=_read_only(np.isfinite(rho) & (rho > 0.0)),
        observer_matrix=_read_only(matrix),
        bnu=None if bnu is None else _read_only(bnu),
        ds_au=ds_au,
    )


def _validate_prepared_context(
    config: ModelConfig,
    context: PreparedPolarizationContext,
) -> None:
    if not isinstance(context, PreparedPolarizationContext):
        raise TypeError("prepared_context must be a PreparedPolarizationContext")
    if context.signature != _prepared_context_signature(config):
        raise ValueError(
            "prepared_context is stale for this grid, observer, density, "
            "temperature, or wavelength configuration"
        )


def _density_weighted_emissivity(
    rho: np.ndarray,
    p0: float,
    inclination_weight: np.ndarray,
    cos_2psi: np.ndarray,
    sin_2psi: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the historical density-weighted local Stokes approximation.

    No temperature, opacity, alignment, or extinction term is introduced here:

        j_I = rho
        j_Q = p0*rho*sin(gamma)^2*cos(2*chi_E)
        j_U = p0*rho*sin(gamma)^2*sin(2*chi_E)

    Keeping this calculation in its own helper prevents later RT changes from
    silently changing the historical baseline.
    """
    # Preserve the historical arithmetic order and native rho/angle dtypes for
    # Q/U; the caller performs the same float64 promotion used before this
    # helper was introduced. I was historically promoted immediately.
    density = np.asarray(rho)
    polarized = p0 * density * inclination_weight
    return density.astype(np.float64), polarized * cos_2psi, polarized * sin_2psi


def _thermal_stokes_emissivity(
    rho: np.ndarray,
    Bnu: np.ndarray,
    kappa_I_cm2_g: float,
    kappa_P_cm2_g: float,
    p0: float,
    f_align: float,
    inclination_weight: np.ndarray,
    cos_2psi: np.ndarray,
    sin_2psi: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the optically thin thermal source vector per unit path length.

    The implemented equations are

        j_I = rho_d*kappa_I*B_nu(T_d)
        j_Q = rho_d*kappa_P*B_nu(T_d)*p0*f_align*sin(gamma)^2*cos(2*chi_E)
        j_U = rho_d*kappa_P*B_nu(T_d)*p0*f_align*sin(gamma)^2*sin(2*chi_E).

    ``inclination_weight`` is the existing sin(gamma)^2 convention and the
    double-angle arrays retain the existing POLARIS thermal-E-vector signs.
    """
    common = np.asarray(rho, dtype=np.float64) * np.asarray(Bnu, dtype=np.float64)
    jI = common * kappa_I_cm2_g
    jP = common * kappa_P_cm2_g * p0 * f_align * inclination_weight
    return jI, jP * cos_2psi, jP * sin_2psi


def _integrate_optically_thin(
    jI: np.ndarray,
    jQ: np.ndarray,
    jU: np.ndarray,
    ds: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate an additive source vector along the final array axis."""
    return (
        np.sum(jI, axis=-1, dtype=np.float64) * ds,
        np.sum(jQ, axis=-1, dtype=np.float64) * ds,
        np.sum(jU, axis=-1, dtype=np.float64) * ds,
    )


def _integrate_scalar_transfer(
    jI: np.ndarray,
    jQ: np.ndarray,
    jU: np.ndarray,
    rho: np.ndarray,
    kappa_ext_cm2_g: float,
    ds_cm: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stage-2 scalar transfer, sampled far side -> near side (+z_los).

    The same scalar extinction attenuates I, Q, and U. This deliberately omits
    POLARIS's dichroic I<->Q/U and circular-polarization coupling.
    """
    image_shape = jI.shape[:2]
    I = np.zeros(image_shape, dtype=np.float64)
    Q = np.zeros(image_shape, dtype=np.float64)
    U = np.zeros(image_shape, dtype=np.float64)
    for index in range(jI.shape[2]):
        alpha_I = np.asarray(rho[:, :, index], dtype=np.float64) * kappa_ext_cm2_g
        delta_tau = alpha_I * ds_cm
        transmission = np.exp(-np.minimum(delta_tau, 700.0))
        thin = np.abs(delta_tau) < 1.0e-8
        source_factor = np.empty_like(alpha_I)
        nonzero = alpha_I > 0.0
        source_factor[nonzero] = -np.expm1(-delta_tau[nonzero]) / alpha_I[nonzero]
        source_factor[~nonzero] = ds_cm
        source_factor[thin] = ds_cm
        I = I * transmission + jI[:, :, index] * source_factor
        Q = Q * transmission + jQ[:, :, index] * source_factor
        U = U * transmission + jU[:, :, index] * source_factor
    return I, Q, U


def _solve_constant_source_mode(
    value: np.ndarray,
    source: np.ndarray,
    alpha: np.ndarray,
    ds_cm: float,
    _validated: bool = False,
) -> np.ndarray:
    """Solve ``dX/ds = source - alpha*X`` across one homogeneous cell.

    For constant coefficients the exact update is

        X_out = X_in*exp(-alpha*ds)
              + source*(1-exp(-alpha*ds))/alpha.

    The ``alpha -> 0`` limit is evaluated as ``X_out=X_in+source*ds``.
    Optical depths are capped only in the exponential evaluation to avoid
    floating-point underflow; the physically correct thick-limit source
    factor remains ``1/alpha``.
    """
    alpha = np.asarray(alpha, dtype=np.float64)
    if not _validated and np.any(alpha < 0.0):
        raise ValueError("normal-mode extinction coefficients must be non-negative")
    tau = alpha * float(ds_cm)
    transmission = np.exp(-np.minimum(tau, 700.0))
    source_factor = np.empty_like(alpha)
    nonzero = alpha > 0.0
    source_factor[nonzero] = -np.expm1(-tau[nonzero]) / alpha[nonzero]
    source_factor[~nonzero] = float(ds_cm)
    return value * transmission + source * source_factor


def _propagate_linear_dichroic_cell(
    I: np.ndarray,
    Q: np.ndarray,
    U: np.ndarray,
    jI: np.ndarray,
    jQ: np.ndarray,
    jU: np.ndarray,
    alpha_I: np.ndarray,
    alpha_P: np.ndarray,
    cos_2psi: np.ndarray,
    sin_2psi: np.ndarray,
    ds_cm: float,
    _validated: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Propagate I/Q/U exactly through one linearly dichroic cell.

    This is the linear-polarization subset of the POLARIS transfer equation:

        d/ds [I,Q,U]^T = [jI,jQ,jU]^T - K [I,Q,U]^T,

        K = [[alpha_I, alpha_P*c, alpha_P*s],
             [alpha_P*c, alpha_I, 0],
             [alpha_P*s, 0, alpha_I]],

    where ``c=cos(2*chi_E)`` and ``s=sin(2*chi_E)`` use the existing detector
    convention. Rotate into the cell's local polarization basis,

        Q_parallel = c*Q + s*U,
        U_perp     = -s*Q + c*U.

    The independent normal modes are then

        d(I+Q_parallel)/ds = (jI+jQ_parallel)
                             - (alpha_I+alpha_P)*(I+Q_parallel),
        d(I-Q_parallel)/ds = (jI-jQ_parallel)
                             - (alpha_I-alpha_P)*(I-Q_parallel),
        dU_perp/ds         = jU_perp - alpha_I*U_perp.

    Each scalar equation is advanced analytically, avoiding a general matrix
    ODE solver inside MCMC. Stokes V, circular conversion, and scattering are
    deliberately outside this approximation.
    """
    c = np.asarray(cos_2psi, dtype=np.float64)
    s = np.asarray(sin_2psi, dtype=np.float64)
    alpha_I = np.asarray(alpha_I, dtype=np.float64)
    alpha_P = np.asarray(alpha_P, dtype=np.float64)
    if not _validated and (np.any(alpha_P < 0.0) or np.any(alpha_P > alpha_I)):
        raise ValueError("linear dichroism requires 0 <= alpha_P <= alpha_I")

    q_parallel = c * Q + s * U
    u_perp = -s * Q + c * U
    j_parallel = c * jQ + s * jU
    j_perp = -s * jQ + c * jU

    mode_plus = _solve_constant_source_mode(
        I + q_parallel, jI + j_parallel, alpha_I + alpha_P, ds_cm,
        _validated=_validated,
    )
    mode_minus = _solve_constant_source_mode(
        I - q_parallel, jI - j_parallel, alpha_I - alpha_P, ds_cm,
        _validated=_validated,
    )
    u_perp = _solve_constant_source_mode(
        u_perp, j_perp, alpha_I, ds_cm, _validated=_validated
    )

    I_out = 0.5 * (mode_plus + mode_minus)
    q_parallel_out = 0.5 * (mode_plus - mode_minus)
    Q_out = c * q_parallel_out - s * u_perp
    U_out = s * q_parallel_out + c * u_perp
    return I_out, Q_out, U_out


def _integrate_linear_dichroic_transfer(
    jI: np.ndarray,
    jQ: np.ndarray,
    jU: np.ndarray,
    rho: np.ndarray,
    inclination_weight: np.ndarray,
    cos_2psi: np.ndarray,
    sin_2psi: np.ndarray,
    kappa_ext_cm2_g: float,
    kappa_P_ext_cm2_g: float,
    p0: float,
    f_align: float,
    ds_cm: float,
    return_history: bool = False,
) -> Tuple[np.ndarray, ...]:
    """Integrate the analytic linear-dichroic update from far to near side.

    Per cell,

        alpha_I = rho_d*kappa_ext,
        alpha_P = rho_d*kappa_P_ext*p0*f_align*sin(gamma)^2.

    The LOS is the final array axis and retains the existing negative-z to
    positive-z ordering. When requested, history has shape
    ``leading_shape + (n_los, 3)`` and stores cumulative I/Q/U.
    """
    leading_shape = jI.shape[:-1]
    I = np.zeros(leading_shape, dtype=np.float64)
    Q = np.zeros(leading_shape, dtype=np.float64)
    U = np.zeros(leading_shape, dtype=np.float64)
    history = None
    if return_history:
        history = np.empty(leading_shape + (jI.shape[-1], 3), dtype=np.float64)

    for index in range(jI.shape[-1]):
        local_rho = np.asarray(rho[..., index], dtype=np.float64)
        local_weight = np.asarray(inclination_weight[..., index], dtype=np.float64)
        alpha_I = local_rho * kappa_ext_cm2_g
        alpha_P = local_rho * kappa_P_ext_cm2_g * p0 * f_align * local_weight
        if np.any(alpha_I < 0.0) or np.any(alpha_P < 0.0) or np.any(alpha_P > alpha_I):
            raise ValueError(
                "linear dichroism requires non-negative extinction and "
                "0 <= alpha_P <= alpha_I"
            )
        I, Q, U = _propagate_linear_dichroic_cell(
            I,
            Q,
            U,
            np.asarray(jI[..., index], dtype=np.float64),
            np.asarray(jQ[..., index], dtype=np.float64),
            np.asarray(jU[..., index], dtype=np.float64),
            alpha_I,
            alpha_P,
            np.asarray(cos_2psi[..., index], dtype=np.float64),
            np.asarray(sin_2psi[..., index], dtype=np.float64),
            ds_cm,
            _validated=True,
        )
        if history is not None:
            history[..., index, 0] = I
            history[..., index, 1] = Q
            history[..., index, 2] = U

    if history is None:
        return I, Q, U
    return I, Q, U, history


@lru_cache(maxsize=16)
def _cached_gaussian_beam_kernel(
    sigma_x_pixels: float,
    sigma_y_pixels: float,
    theta_rad: float,
):
    """Build each immutable Gaussian beam kernel once per worker process."""
    from astropy.convolution import Gaussian2DKernel

    return Gaussian2DKernel(
        x_stddev=sigma_x_pixels,
        y_stddev=sigma_y_pixels,
        theta=theta_rad,
    )


def postprocess_stokes_maps(
    I: np.ndarray,
    Q: np.ndarray,
    U: np.ndarray,
    config: ModelConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Post-process integrated Stokes maps in a configured explicit sequence.

    No derived P, fraction, or PA map enters this function. Q and U are
    spatially rotated and spin-2 rotated together before separate convolution.
    ``rotate_beam_resize`` matches the audited POLARIS fitting pipeline;
    ``rotate_resize_beam`` preserves the older DW pipeline.
    """
    rotation_deg = float(config.postprocess_rotation_deg)
    target_nx = I.shape[0] if config.postprocess_nx is None else int(config.postprocess_nx)
    target_ny = I.shape[1] if config.postprocess_ny is None else int(config.postprocess_ny)
    needs_resize = (target_nx, target_ny) != I.shape
    needs_beam = config.beam_sigma_x_pixels is not None or config.beam_sigma_y_pixels is not None
    if rotation_deg == 0.0 and not needs_resize and not needs_beam:
        return I, Q, U

    from scipy.ndimage import rotate as image_rotate, zoom as image_zoom

    rotation_order = int(config.postprocess_rotation_order)
    resize_order = int(config.postprocess_resize_order)
    if rotation_order not in range(6) or resize_order not in range(6):
        raise ValueError("postprocess interpolation orders must be integers in [0, 5]")
    sequence = config.postprocess_sequence.strip().lower()
    if sequence not in {"rotate_beam_resize", "rotate_resize_beam"}:
        raise ValueError(
            "postprocess_sequence must be 'rotate_beam_resize' or "
            "'rotate_resize_beam'"
        )

    # Internal package arrays are (x,y); image libraries operate on (row=y,
    # column=x). Work in display order and transpose back at the end.
    I, Q, U = I.T, Q.T, U.T

    if rotation_deg != 0.0:
        I = image_rotate(I, rotation_deg, reshape=False, order=rotation_order, mode="nearest")
        Q_spatial = image_rotate(Q, rotation_deg, reshape=False, order=rotation_order, mode="nearest")
        U_spatial = image_rotate(U, rotation_deg, reshape=False, order=rotation_order, mode="nearest")
        angle = np.deg2rad(rotation_deg)
        # Passive image-axis convention already used by the project's MCMC.
        Q = Q_spatial * np.cos(2.0 * angle) + U_spatial * np.sin(2.0 * angle)
        U = -Q_spatial * np.sin(2.0 * angle) + U_spatial * np.cos(2.0 * angle)

    def resize_maps(
        values: Tuple[np.ndarray, np.ndarray, np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        local_I, local_Q, local_U = values
        factors = (target_ny / I.shape[0], target_nx / I.shape[1])
        # Treat the input as finite pixel cells, so resized samples and the
        # reconstructed pixel-center coordinates cover the same full extent.
        return (
            image_zoom(local_I, factors, order=resize_order, mode="nearest", grid_mode=True),
            image_zoom(local_Q, factors, order=resize_order, mode="nearest", grid_mode=True),
            image_zoom(local_U, factors, order=resize_order, mode="nearest", grid_mode=True),
        )

    def convolve_maps(
        values: Tuple[np.ndarray, np.ndarray, np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        from astropy.convolution import convolve_fft

        sx = config.beam_sigma_x_pixels
        sy = config.beam_sigma_y_pixels
        if sx is None:
            sx = sy
        if sy is None:
            sy = sx
        if sx is None or sy is None or sx <= 0.0 or sy <= 0.0:
            raise ValueError("beam sigma values must be positive when beam convolution is enabled")
        kernel = _cached_gaussian_beam_kernel(
            float(sx),
            float(sy),
            float(np.deg2rad(config.beam_position_angle_deg)),
        )
        return tuple(convolve_fft(value, kernel) for value in values)

    if sequence == "rotate_beam_resize":
        if needs_beam:
            I, Q, U = convolve_maps((I, Q, U))
        if needs_resize:
            I, Q, U = resize_maps((I, Q, U))
    else:
        if needs_resize:
            I, Q, U = resize_maps((I, Q, U))
        if needs_beam:
            I, Q, U = convolve_maps((I, Q, U))
    return np.asarray(I.T), np.asarray(Q.T), np.asarray(U.T)


def _derive_polarization_products(
    I: np.ndarray, Q: np.ndarray, U: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    P = np.hypot(Q, U)
    fraction = np.zeros_like(I, dtype=np.float64)
    positive = np.isfinite(I) & (I > 0.0)
    fraction[positive] = P[positive] / I[positive]
    PA_E = np.mod(0.5 * np.arctan2(U, Q) + np.pi / 2.0, np.pi) - np.pi / 2.0
    PA_B = np.mod(PA_E + np.pi, np.pi) - np.pi / 2.0
    return P, fraction, PA_E, PA_B


def compute_polarization_maps(
    config: ModelConfig,
    temperature_cube: Optional[np.ndarray] = None,
    return_stages: bool = False,
    prepared_context: Optional[PreparedPolarizationContext] = None,
    verbose: bool = True,
) -> Tuple[np.ndarray, ...] | dict:
    """Create Stokes maps using historical, thin, scalar, or linear transfer.

    POLARIS convention used here: observer-frame +z is the ray direction
    toward the observer; Q/U encode the thermal E-vector. Therefore
    cos(2phi)=(By^2-Bx^2)/Bsky^2 and sin(2phi)=-2BxBy/Bsky^2. All voxel
    emissivities are integrated before any image operation or PA calculation.
    """
    transfer_mode = _validate_transfer_config(config)
    if prepared_context is None:
        if verbose:
            print("Building observer-frame grid...")
        x_sky, y_sky, z_los, x_model, y_model, z_model = build_observer_grid(config)

        if verbose:
            print("Evaluating density and magnetic field in the model frame...")
        x_density, y_density, z_density = build_density_coordinates(
            x_sky, y_sky, z_los, config
        )
        rho = total_density(x_density, y_density, z_density, config)
        valid_density = np.isfinite(rho) & (rho > 0.0)
        matrix = rotation_matrix(
            config.inclination_deg,
            config.position_angle_deg,
            config.viewing_angle_deg,
        )
    else:
        if temperature_cube is not None:
            raise ValueError(
                "temperature_cube must be supplied when preparing the context, "
                "not when reusing it"
            )
        _validate_prepared_context(config, prepared_context)
        if verbose:
            print("Reusing prepared observer grid, density, and thermal weights...")
        x_sky = prepared_context.x_sky
        y_sky = prepared_context.y_sky
        z_los = prepared_context.z_los
        x_model = prepared_context.x_model
        y_model = prepared_context.y_model
        z_model = prepared_context.z_model
        rho = prepared_context.rho
        valid_density = prepared_context.valid_density
        matrix = prepared_context.observer_matrix

    if verbose:
        print("Evaluating magnetic field in the model frame...")
    Bx_model, By_model, Bz_model = evaluate_magnetic_field((x_model, y_model, z_model), config)

    if verbose:
        print("Rotating magnetic-field vectors into the observer frame...")
    Bx_obs, By_obs, Bz_obs = rotate_vectors(Bx_model, By_model, Bz_model, matrix)

    Bmag = np.sqrt(Bx_obs * Bx_obs + By_obs * By_obs + Bz_obs * Bz_obs)
    valid_field = np.isfinite(Bmag) & (Bmag > 0.0)
    valid = valid_density & valid_field
    if verbose:
        print(f"density min/max: {np.nanmin(rho):.3e}/{np.nanmax(rho):.3e}")
        print(f"Bmag min/max: {np.nanmin(Bmag):.3e}/{np.nanmax(Bmag):.3e}")

    bx = np.zeros_like(Bx_obs, dtype=np.float32)
    by = np.zeros_like(By_obs, dtype=np.float32)
    bz = np.zeros_like(Bz_obs, dtype=np.float32)
    bx[valid] = Bx_obs[valid] / Bmag[valid]
    by[valid] = By_obs[valid] / Bmag[valid]
    bz[valid] = Bz_obs[valid] / Bmag[valid]

    # Projected magnetic-field direction in the sky plane. Because +z_obs is
    # the local LOS unit vector toward the observer, this directly evaluates
    # cos^2(gamma_B)=|B_sky|^2/|B|^2 from the full local 3-D vector.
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

    p0 = config.intrinsic_polarization_fraction if config.p0 is None else config.p0
    if transfer_mode == "density_weighted":
        # Exact historical model, retained as a baseline for diagnostics.
        jI, jQ, jU = _density_weighted_emissivity(
            rho, p0, weighting, cos_2psi, sin_2psi
        )
        path_unit_cm = 1.0
    else:
        if prepared_context is None:
            radius_au = np.sqrt(x_model*x_model + y_model*y_model + z_model*z_model)
            temperature = _temperature_on_grid(
                config, rho.shape, temperature_cube, radius_au=radius_au
            )
            Bnu = planck_nu(resolve_observing_frequency_hz(config), temperature)
        else:
            if prepared_context.bnu is None:
                raise ValueError(
                    "prepared_context does not include thermal/Planck weights"
                )
            Bnu = prepared_context.bnu
        jI, jQ, jU = _thermal_stokes_emissivity(
            rho,
            Bnu,
            config.kappa_I_cm2_g,
            config.kappa_P_cm2_g,
            p0,
            config.f_align,
            weighting,
            cos_2psi,
            sin_2psi,
        )
        path_unit_cm = AU_IN_CM

    # Keep invalid voxels from propagating into the final maps.
    # Thermal total intensity does not require a non-zero magnetic vector;
    # only polarized emissivity needs a defined local field direction.
    jI = np.where(valid_density, jI, 0.0).astype(np.float64)
    jQ = np.where(valid, jQ, 0.0).astype(np.float64)
    jU = np.where(valid, jU, 0.0).astype(np.float64)

    ds_au = (
        prepared_context.ds_au
        if prepared_context is not None
        else (
            float(z_los[1] - z_los[0])
            if z_los.size > 1
            else 2.0*config.los_half_size_au
        )
    )
    ds = ds_au * path_unit_cm
    if transfer_mode == "scalar":
        kappa_ext = config.kappa_I_cm2_g if config.kappa_ext_cm2_g is None else config.kappa_ext_cm2_g
        I, Q, U = _integrate_scalar_transfer(jI, jQ, jU, rho, kappa_ext, ds)
    elif transfer_mode == "linear_rt":
        kappa_ext = (
            config.kappa_I_cm2_g
            if config.kappa_ext_cm2_g is None
            else config.kappa_ext_cm2_g
        )
        kappa_P_ext = (
            config.kappa_P_cm2_g
            if config.kappa_P_ext_cm2_g is None
            else config.kappa_P_ext_cm2_g
        )
        I, Q, U = _integrate_linear_dichroic_transfer(
            jI,
            jQ,
            jU,
            rho,
            weighting,
            cos_2psi,
            sin_2psi,
            kappa_ext,
            kappa_P_ext,
            p0,
            config.f_align,
            ds,
        )
    else:
        I, Q, U = _integrate_optically_thin(jI, jQ, jU, ds)

    # Stage ordering is deliberate: integrate first; rotate/resize/convolve
    # I,Q,U second; only then derive P, fraction, and PA.
    native_I = I.copy()
    native_Q = Q.copy()
    native_U = U.copy()
    I, Q, U = postprocess_stokes_maps(I, Q, U, config)
    if I.shape != (x_sky.size, y_sky.size):
        if config.polaris_center_sampling:
            x_sky = (-config.map_half_size_au + (np.arange(I.shape[0]) + 0.5)
                     * 2.0 * config.map_half_size_au / I.shape[0]).astype(np.float32)
            y_sky = (-config.map_half_size_au + (np.arange(I.shape[1]) + 0.5)
                     * 2.0 * config.map_half_size_au / I.shape[1]).astype(np.float32)
        else:
            x_sky = np.linspace(x_sky[0], x_sky[-1], I.shape[0], dtype=np.float32)
            y_sky = np.linspace(y_sky[0], y_sky[-1], I.shape[1], dtype=np.float32)
    P, polarization_fraction, PA_E, PA_B = _derive_polarization_products(I, Q, U)

    result = (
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
    if not return_stages:
        return result
    native_P, native_fraction, native_PA_E, native_PA_B = _derive_polarization_products(
        native_I, native_Q, native_U
    )
    return {
        "native": {
            "I": native_I.astype(np.float32),
            "Q": native_Q.astype(np.float32),
            "U": native_U.astype(np.float32),
            "P": native_P.astype(np.float32),
            "polarization_fraction": native_fraction.astype(np.float32),
            "PA_E": native_PA_E.astype(np.float32),
            "PA_B": native_PA_B.astype(np.float32),
        },
        "processed": dict(zip(
            ("I", "Q", "U", "P", "polarization_fraction", "PA_E", "PA_B"),
            result[:7],
        )),
        "x_sky": x_sky,
        "y_sky": y_sky,
    }


def axial_pa_difference(pa_a: np.ndarray, pa_b: np.ndarray) -> np.ndarray:
    """Signed axial angle difference in [-pi/2, pi/2)."""
    return (np.asarray(pa_a) - np.asarray(pa_b) + np.pi / 2.0) % np.pi - np.pi / 2.0


def load_polaris_stokes_fits(
    fits_path: str | Path,
    wavelength_index: int = 0,
    extra_index: int = 0,
) -> dict:
    """Read POLARIS I/Q/U from its (quantity,wavelength,y,x) FITS cube.

    Returned arrays use this package's internal ``(x, y)`` ordering.  No flip,
    Stokes sign change, beam convolution, or E/B conversion is applied here.
    """
    from astropy.io import fits

    path = Path(fits_path).expanduser()
    with fits.open(path, memmap=False) as hdul:
        data = np.asarray(hdul[0].data)
        header = hdul[0].header.copy()
    if data.ndim != 4 or data.shape[0] < 3:
        raise ValueError(
            "expected a POLARIS FITS cube shaped (>=3 quantities, wavelengths, y, x); "
            f"received {data.shape}"
        )
    spectral_index = int(wavelength_index)
    quantity_offset = 6 * int(extra_index)
    if quantity_offset + 2 >= data.shape[0] or not 0 <= spectral_index < data.shape[1]:
        raise IndexError("requested wavelength/extra index is outside the FITS cube")
    wavelength_key = f"WAVELENGTH{spectral_index + 1}"
    return {
        "I": np.asarray(data[quantity_offset, spectral_index], dtype=np.float64).T,
        "Q": np.asarray(data[quantity_offset + 1, spectral_index], dtype=np.float64).T,
        "U": np.asarray(data[quantity_offset + 2, spectral_index], dtype=np.float64).T,
        "wavelength_m": header.get(wavelength_key),
        "header": header,
        "path": str(path),
    }


def load_polaris_quantity_fits(
    fits_path: str | Path,
    quantity_index: int,
    wavelength_index: int = 0,
) -> dict:
    """Load one explicit POLARIS FITS quantity as internal ``(x,y)``.

    This intentionally does not guess the physical meaning of a quantity
    plane. In particular, callers must confirm from the matching POLARIS source
    and header that quantity index 4 is the intended optical-depth product.
    """
    from astropy.io import fits

    path = Path(fits_path).expanduser()
    with fits.open(path, memmap=False) as hdul:
        data = np.asarray(hdul[0].data)
        header = hdul[0].header.copy()
    quantity_index = int(quantity_index)
    wavelength_index = int(wavelength_index)
    if data.ndim != 4:
        raise ValueError(
            "expected POLARIS FITS ordering (quantity,wavelength,y,x); "
            f"received {data.shape}"
        )
    if not 0 <= quantity_index < data.shape[0]:
        raise IndexError(f"quantity_index {quantity_index} outside [0,{data.shape[0]})")
    if not 0 <= wavelength_index < data.shape[1]:
        raise IndexError(f"wavelength_index {wavelength_index} outside [0,{data.shape[1]})")
    return {
        "values": np.asarray(
            data[quantity_index, wavelength_index], dtype=np.float64
        ).T,
        "quantity_index": quantity_index,
        "wavelength_index": wavelength_index,
        "header": header,
        "path": str(path),
    }


def _map_metrics(
    candidate: dict,
    reference: dict,
    low_p_fraction: float,
    near_zero_fraction: float,
) -> dict:
    """Calculate amplitude, sign, correlation, residual, and PA diagnostics."""
    for name in ("I", "Q", "U"):
        if np.shape(candidate[name]) != np.shape(reference[name]):
            raise ValueError(f"{name} shapes differ: {np.shape(candidate[name])} and {np.shape(reference[name])}")
    finite = np.ones(np.shape(reference["I"]), dtype=bool)
    for maps in (candidate, reference):
        for name in ("I", "Q", "U"):
            finite &= np.isfinite(maps[name])
    if not np.any(finite):
        raise ValueError("candidate and reference have no mutually finite I/Q/U pixels")

    def normalized_rms(name: str) -> float:
        residual = candidate[name][finite] - reference[name][finite]
        scale = np.sqrt(np.mean(reference[name][finite] ** 2))
        return float(np.sqrt(np.mean(residual**2)) / max(scale, np.finfo(float).tiny))

    def correlation(name: str) -> float:
        a, b = candidate[name][finite], reference[name][finite]
        if a.size < 2 or np.std(a) == 0.0 or np.std(b) == 0.0:
            return float("nan")
        return float(np.corrcoef(a, b)[0, 1])

    cand_qu = np.concatenate((candidate["Q"][finite], candidate["U"][finite]))
    ref_qu = np.concatenate((reference["Q"][finite], reference["U"][finite]))
    denominator = float(np.dot(cand_qu, cand_qu))
    unconstrained_scale = float(np.dot(cand_qu, ref_qu) / denominator) if denominator > 0.0 else float("nan")
    # Keep the fitted opacity/alignment amplitude non-negative; otherwise a
    # negative scalar silently duplicates the simultaneous Q,U sign test.
    best_scale = max(0.0, unconstrained_scale) if np.isfinite(unconstrained_scale) else float("nan")
    ref_qu_rms = np.sqrt(np.mean(ref_qu**2))
    scaled_qu_residual = (
        float(np.sqrt(np.mean((best_scale * cand_qu - ref_qu) ** 2))
              / max(ref_qu_rms, np.finfo(float).tiny))
        if np.isfinite(best_scale) else float("nan")
    )
    p_candidate = np.hypot(candidate["Q"], candidate["U"])
    p_reference = np.hypot(reference["Q"], reference["U"])
    peak_candidate = max(float(np.max(p_candidate[finite])), np.finfo(float).tiny)
    peak_reference = max(float(np.max(p_reference[finite])), np.finfo(float).tiny)
    pa_candidate = 0.5 * np.arctan2(candidate["U"], candidate["Q"])
    pa_reference = 0.5 * np.arctan2(reference["U"], reference["Q"])
    pa_mask = (finite & (p_candidate >= low_p_fraction * peak_candidate)
               & (p_reference >= low_p_fraction * peak_reference))
    pa_residual = axial_pa_difference(pa_candidate, pa_reference)
    near_zero = (finite & ((p_candidate < near_zero_fraction * peak_candidate)
                           | (p_reference < near_zero_fraction * peak_reference)))
    q_sign_raw = finite & (np.signbit(candidate["Q"]) != np.signbit(reference["Q"]))
    u_sign_raw = finite & (np.signbit(candidate["U"]) != np.signbit(reference["U"]))
    # Sign comparisons at negligible P are not physically meaningful.
    q_sign = q_sign_raw & ~near_zero
    u_sign = u_sign_raw & ~near_zero
    pa_values = np.rad2deg(pa_residual[pa_mask])
    masked_pa_residual = np.where(pa_mask, pa_residual, np.nan)
    large_pa = finite & (np.abs(np.rad2deg(pa_residual)) >= 20.0)
    large_pa_count = int(np.count_nonzero(large_pa))
    large_pa_low_p_count = int(np.count_nonzero(large_pa & near_zero))
    return {
        "normalized_rms_residual": {name: normalized_rms(name) for name in ("I", "Q", "U")},
        "correlation": {"Q": correlation("Q"), "U": correlation("U")},
        "best_fit_candidate_to_reference_QU_scale": best_scale,
        "unconstrained_candidate_to_reference_QU_scale": unconstrained_scale,
        "scaled_QU_normalized_rms_residual": scaled_qu_residual,
        "Q_sign_mismatch_count": int(np.count_nonzero(q_sign)),
        "U_sign_mismatch_count": int(np.count_nonzero(u_sign)),
        "Q_sign_mismatch_count_including_near_zero_P": int(np.count_nonzero(q_sign_raw)),
        "U_sign_mismatch_count_including_near_zero_P": int(np.count_nonzero(u_sign_raw)),
        "Q_sign_mismatch_indices_xy": np.argwhere(q_sign),
        "U_sign_mismatch_indices_xy": np.argwhere(u_sign),
        "near_zero_P_count": int(np.count_nonzero(near_zero)),
        "near_zero_P_indices_xy": np.argwhere(near_zero),
        "large_PA_threshold_deg": 20.0,
        "large_PA_pixel_count": large_pa_count,
        "large_PA_in_either_map_near_zero_P_count": large_pa_low_p_count,
        "large_PA_in_either_map_near_zero_P_fraction": (
            large_pa_low_p_count / large_pa_count if large_pa_count else 0.0
        ),
        "PA_mask_pixel_count": int(np.count_nonzero(pa_mask)),
        "PA_mask_xy": pa_mask,
        "PA_axial_residual_masked_rad": masked_pa_residual,
        "PA_axial_residual_median_deg": float(np.median(pa_values)) if pa_values.size else float("nan"),
        "PA_axial_residual_mad_deg": float(np.median(np.abs(pa_values))) if pa_values.size else float("nan"),
        "PA_axial_residual_rms_deg": float(np.sqrt(np.mean(pa_values**2))) if pa_values.size else float("nan"),
    }


def _apply_convention_transform(maps: dict, transform: dict) -> dict:
    """Apply one reported convention transform to internal (x,y) maps."""
    result = {name: np.asarray(maps[name]) for name in ("I", "Q", "U")}
    if transform.get("transpose", False):
        result = {name: values.T for name, values in result.items()}
    turns = int(transform.get("rotation_90_ccw", 0)) % 4
    if turns:
        # With internal (x,y) arrays displayed as values.T and origin="lower",
        # np.rot90 on the internal axes gives the reported sky-image CCW turn.
        result = {
            name: np.rot90(values, turns, axes=(0, 1))
            for name, values in result.items()
        }
    if transform.get("flip_x", False):
        result = {name: np.flip(values, axis=0) for name, values in result.items()}
    if transform.get("flip_y", False):
        result = {name: np.flip(values, axis=1) for name, values in result.items()}
    result["Q"] = int(transform.get("Q_sign", 1)) * result["Q"]
    result["U"] = int(transform.get("U_sign", 1)) * result["U"]
    return result


def _spatial_operation_fingerprint(shape: tuple[int, int], transform: dict) -> tuple:
    """Identify a spatial operation from coordinate labels, not map values.

    Using actual floating-point Stokes data here would incorrectly merge
    distinct operations whenever the input happened to be symmetric, constant,
    or zero.  Unique integer labels make the fingerprint depend only on the
    index mapping performed by transpose/rotation/reflection.
    """
    labels = np.arange(np.prod(shape), dtype=np.int64).reshape(shape)
    labelled_maps = {name: labels for name in ("I", "Q", "U")}
    transformed = _apply_convention_transform(labelled_maps, transform)["I"]
    return transformed.shape, transformed.tobytes()


def _check_convention_transform_regression() -> None:
    """Regression checks for the internal-(x,y) transformation convention.

    A marker one pixel to +x of center must move one pixel to +y after the
    operation reported as one counter-clockwise sky-image turn.  The second
    check protects operation de-duplication from the numerical content of the
    supplied Stokes maps.
    """
    marker = np.zeros((5, 5), dtype=np.uint8)
    marker[3, 2] = 1  # +x in internal (x,y), hence right of center in marker.T
    transformed = _apply_convention_transform(
        {name: marker for name in ("I", "Q", "U")},
        {"rotation_90_ccw": 1},
    )["I"]
    expected = np.zeros_like(marker)
    expected[2, 3] = 1  # +y, hence above center with origin="lower"
    if not np.array_equal(transformed, expected):
        raise AssertionError(
            "rotation_90_ccw does not rotate the displayed sky image counter-clockwise"
        )

    identity = _spatial_operation_fingerprint((3, 5), {})
    reflected = _spatial_operation_fingerprint((3, 5), {"flip_x": True})
    if identity == reflected:
        raise AssertionError("distinct spatial index operations share a fingerprint")


def compare_stokes_with_polaris(
    python_maps: dict,
    polaris_maps: dict,
    low_p_fraction: float = 1.0e-2,
    near_zero_fraction: float = 1.0e-3,
    search_transformations: bool = True,
) -> dict:
    """Compare maps and search discrete convention transformations.

    The search tests transpose, x/y flips, spatial 90-degree rotations, and
    independent Q/U signs.  Simultaneous Q,U reversal is also the requested
    thermal E/B 90-degree conversion, so it is reported explicitly.
    """
    required = {"I", "Q", "U"}
    if not required <= python_maps.keys() or not required <= polaris_maps.keys():
        raise KeyError("both inputs must contain I, Q, and U")
    if not search_transformations:
        metrics = _map_metrics(
            python_maps, polaris_maps, low_p_fraction, near_zero_fraction
        )
        identity_transform = {
            "transpose": False,
            "rotation_90_ccw": 0,
            "flip_x": False,
            "flip_y": False,
            "Q_sign": 1,
            "U_sign": 1,
            "E_to_B_90deg": False,
            "equivalent_spatial_operations": [],
            "QU_normalized_rms_score": metrics["scaled_QU_normalized_rms_residual"],
            "metrics": metrics,
        }
        return {
            "identity": metrics,
            "best_transform": identity_transform,
            "ranked_transforms": [identity_transform],
            "transformation_search_enabled": False,
        }
    _check_convention_transform_regression()
    # Enumerate the requested notation, then collapse algebraically equivalent
    # spatial operations. On square maps the 32 labels reduce to the eight
    # unique symmetries of a square; aliases are retained for transparency.
    unique_spatial = {}
    for transpose in (False, True):
        for rotation_90 in range(4):
            for flip_x in (False, True):
                for flip_y in (False, True):
                    operation = {
                        "transpose": transpose,
                        "rotation_90_ccw": rotation_90,
                        "flip_x": flip_x,
                        "flip_y": flip_y,
                        "Q_sign": 1,
                        "U_sign": 1,
                    }
                    spatial = _apply_convention_transform(python_maps, operation)
                    if spatial["I"].shape != np.shape(polaris_maps["I"]):
                        continue
                    fingerprint = _spatial_operation_fingerprint(
                        np.shape(python_maps["I"]), operation
                    )
                    label = {key: operation[key] for key in ("transpose", "rotation_90_ccw", "flip_x", "flip_y")}
                    if fingerprint in unique_spatial:
                        unique_spatial[fingerprint]["aliases"].append(label)
                    else:
                        unique_spatial[fingerprint] = {
                            "maps": spatial,
                            "canonical": label,
                            "aliases": [label],
                        }
    trials = []
    for spatial_trial in unique_spatial.values():
        for q_sign in (1, -1):
            for u_sign in (1, -1):
                transform = dict(spatial_trial["canonical"], Q_sign=q_sign, U_sign=u_sign)
                candidate = _apply_convention_transform(python_maps, transform)
                metrics = _map_metrics(candidate, polaris_maps, low_p_fraction, near_zero_fraction)
                score = metrics["scaled_QU_normalized_rms_residual"]
                trials.append({
                    **transform,
                    "E_to_B_90deg": q_sign == -1 and u_sign == -1,
                    "equivalent_spatial_operations": spatial_trial["aliases"],
                    "QU_normalized_rms_score": score,
                    "metrics": metrics,
                })
    if not trials:
        raise ValueError("no tested spatial transformation produced the reference shape")
    trials.sort(key=lambda item: (
        not np.isfinite(item["QU_normalized_rms_score"]),
        item["QU_normalized_rms_score"] if np.isfinite(item["QU_normalized_rms_score"]) else np.inf,
    ))
    identity = None
    if np.shape(python_maps["I"]) == np.shape(polaris_maps["I"]):
        identity = _map_metrics(python_maps, polaris_maps, low_p_fraction, near_zero_fraction)
    return {"identity": identity, "best_transform": trials[0], "ranked_transforms": trials}


def _best_transform_pa_report(
    python_maps: dict,
    polaris_maps: dict,
    comparison: dict,
    low_p_fraction: float,
) -> dict:
    """Return best-transform PA residuals with independent peak-P masking."""
    candidate = _apply_convention_transform(python_maps, comparison["best_transform"])
    candidate_P = np.hypot(candidate["Q"], candidate["U"])
    reference_P = np.hypot(polaris_maps["Q"], polaris_maps["U"])
    finite = (
        np.isfinite(candidate["Q"]) & np.isfinite(candidate["U"])
        & np.isfinite(polaris_maps["Q"]) & np.isfinite(polaris_maps["U"])
    )
    if not np.any(finite):
        raise ValueError("best-transformed maps have no mutually finite Q/U pixels")
    candidate_peak = max(float(np.max(candidate_P[finite])), np.finfo(float).tiny)
    reference_peak = max(float(np.max(reference_P[finite])), np.finfo(float).tiny)
    mask = (
        finite
        & (candidate_P >= low_p_fraction * candidate_peak)
        & (reference_P >= low_p_fraction * reference_peak)
    )
    candidate_pa = 0.5 * np.arctan2(candidate["U"], candidate["Q"])
    reference_pa = 0.5 * np.arctan2(polaris_maps["U"], polaris_maps["Q"])
    residual = axial_pa_difference(candidate_pa, reference_pa)
    return {
        "rad": residual,
        "masked_rad": np.where(mask, residual, np.nan),
        "mask_xy": mask,
        "mask_pixel_count": int(np.count_nonzero(mask)),
        "candidate_peak_P": candidate_peak,
        "reference_peak_P": reference_peak,
    }


def diagnose_against_polaris_fits(
    config: ModelConfig,
    fits_path: str | Path,
    wavelength_index: int = 0,
    extra_index: int = 0,
    temperature_cube: Optional[np.ndarray] = None,
    low_p_fraction: float = 1.0e-2,
    near_zero_fraction: float = 1.0e-3,
    search_transformations: bool = True,
) -> dict:
    """Run native and post-processed comparisons against one POLARIS FITS map.

    The POLARIS map is put through the *same* spatial rotation, resize, and
    beam convolution as the Python native map.  This isolates transfer/grid
    differences from post-processing differences.  Derived P, fraction, E PA,
    and B PA are returned for both implementations at both stages.
    """
    python_stages = compute_polarization_maps(
        config, temperature_cube=temperature_cube, return_stages=True
    )
    polaris_native = load_polaris_stokes_fits(
        fits_path, wavelength_index=wavelength_index, extra_index=extra_index
    )
    python_shape = python_stages["native"]["I"].shape
    polaris_shape = polaris_native["I"].shape
    if python_shape != polaris_shape and python_shape[::-1] != polaris_shape:
        raise ValueError(
            "native shapes are neither equal nor transpose-compatible: Python "
            f"{python_shape}, POLARIS {polaris_shape}. Use matching nx/ny "
            "(and disable quick_test when appropriate)."
        )

    pol_I, pol_Q, pol_U = postprocess_stokes_maps(
        polaris_native["I"], polaris_native["Q"], polaris_native["U"], config
    )

    def products(I: np.ndarray, Q: np.ndarray, U: np.ndarray) -> dict:
        P, fraction, pa_e, pa_b = _derive_polarization_products(I, Q, U)
        return {"I": I, "Q": Q, "U": U, "P": P,
                "polarization_fraction": fraction, "PA_E": pa_e, "PA_B": pa_b}

    polaris_native_products = products(
        polaris_native["I"], polaris_native["Q"], polaris_native["U"]
    )
    polaris_processed_products = products(pol_I, pol_Q, pol_U)
    native_comparison = compare_stokes_with_polaris(
        python_stages["native"], polaris_native_products,
        low_p_fraction=low_p_fraction, near_zero_fraction=near_zero_fraction,
        search_transformations=search_transformations,
    )
    processed_comparison = compare_stokes_with_polaris(
        python_stages["processed"], polaris_processed_products,
        low_p_fraction=low_p_fraction, near_zero_fraction=near_zero_fraction,
        search_transformations=search_transformations,
    )
    native_pa_difference = (
        axial_pa_difference(python_stages["native"]["PA_E"], polaris_native_products["PA_E"])
        if python_stages["native"]["PA_E"].shape == polaris_native_products["PA_E"].shape
        else None
    )
    processed_pa_difference = (
        axial_pa_difference(python_stages["processed"]["PA_E"], polaris_processed_products["PA_E"])
        if python_stages["processed"]["PA_E"].shape == polaris_processed_products["PA_E"].shape
        else None
    )
    native_best_pa = _best_transform_pa_report(
        python_stages["native"], polaris_native_products,
        native_comparison, low_p_fraction,
    )
    processed_best_pa = _best_transform_pa_report(
        python_stages["processed"], polaris_processed_products,
        processed_comparison, low_p_fraction,
    )
    return {
        "polaris_fits_path": polaris_native["path"],
        "polaris_wavelength_m": polaris_native["wavelength_m"],
        "python": python_stages,
        "polaris": {"native": polaris_native_products, "processed": polaris_processed_products},
        "comparison": {"native": native_comparison, "processed": processed_comparison},
        "axial_PA_difference": {
            # Backward-compatible identity/unmasked arrays:
            "native_rad": native_pa_difference,
            "processed_rad": processed_pa_difference,
            # Recommended diagnostic outputs:
            "native_best_transform": native_best_pa,
            "processed_best_transform": processed_best_pa,
        },
    }


def diagnose_matching_sequence(
    config: ModelConfig,
    fits_path: str | Path,
    wavelength_index: int = 0,
    low_p_fraction: float = 1.0e-2,
    near_zero_fraction: float = 1.0e-3,
) -> dict:
    """Run the audited one-change-at-a-time POLARIS matching sequence.

    No transpose, reflection, spatial rotation search, or Q/U sign search is
    performed. Detector geometry is fixed first so every stage compares the
    same 100x100, 3200-au-wide field.
    """
    baseline = replace(
        config,
        quick_test=False,
        nx=100,
        ny=100,
        map_half_size_au=1600.0,
        los_half_size_au=2000.0,
        polaris_center_sampling=True,
    )
    configs = {}
    configs["0_original_DW"] = baseline
    configs["1_Rc61p9"] = replace(
        baseline, density_centrifugal_radius_au=61.9
    )
    configs["2_cavity"] = replace(
        configs["1_Rc61p9"],
        density_cavity_enabled=True,
        density_cavity_factor=0.33,
        density_cavity_xi=1.12,
        density_cavity_z0_au=1.0,
    )
    configs["3_lambda1mm"] = replace(
        configs["2_cavity"],
        observing_frequency_hz=299.792458e9,
        observing_wavelength_m=1.0e-3,
    )
    configs["4_POLARIS_postprocess"] = replace(
        configs["3_lambda1mm"],
        postprocess_sequence="rotate_beam_resize",
        postprocess_rotation_order=5,
        postprocess_resize_order=1,
    )

    reports = {}
    summary = {}
    for name, step_config in configs.items():
        report = diagnose_against_polaris_fits(
            step_config,
            fits_path,
            wavelength_index=wavelength_index,
            low_p_fraction=low_p_fraction,
            near_zero_fraction=near_zero_fraction,
            search_transformations=False,
        )
        reports[name] = report
        summary[name] = {
            stage: report["comparison"][stage]["identity"]
            for stage in ("native", "processed")
        }
    return {
        "configs": configs,
        "summary": summary,
        "reports": reports,
        "note": (
            "Identity convention only; no arbitrary spatial or Stokes-sign "
            "transformation was searched or applied."
        ),
    }


def diagnose_los_convergence(
    config: ModelConfig,
    n_los_values: Tuple[int, ...] = (200, 400, 800, 399, 401),
    low_p_fraction: float = 1.0e-2,
    near_zero_fraction: float = 1.0e-3,
) -> dict:
    """Compare native and processed DW maps against the largest n_los run."""
    values = tuple(dict.fromkeys(int(value) for value in n_los_values))
    if not values or any(value < 1 for value in values):
        raise ValueError("n_los_values must contain positive integers")
    maps = {}
    for value in values:
        maps[value] = compute_polarization_maps(
            replace(config, quick_test=False, n_los=value), return_stages=True
        )
    reference_n_los = max(values)
    comparisons = {}
    for value in values:
        comparisons[value] = {
            stage: _map_metrics(
                maps[value][stage], maps[reference_n_los][stage],
                low_p_fraction, near_zero_fraction,
            )
            for stage in ("native", "processed")
        }
    return {
        "reference_n_los": reference_n_los,
        "comparisons": comparisons,
        "maps": maps,
    }


def trace_dw_ray(
    config: ModelConfig,
    x_index: int,
    y_index: int,
    temperature_cube: Optional[np.ndarray] = None,
) -> dict:
    """Return per-sample and cumulative DW quantities for one observer ray.

    This diagnoses the regular-grid DW integral only. It deliberately does not
    claim to reproduce POLARIS spherical-cell traversal or segment lengths.
    """
    transfer_mode = _validate_transfer_config(config)
    x_sky, y_sky, z_los, x_model, y_model, z_model = build_observer_grid(config)
    ix, iy = int(x_index), int(y_index)
    if not 0 <= ix < x_sky.size or not 0 <= iy < y_sky.size:
        raise IndexError(
            f"ray index {(ix, iy)} outside map shape {(x_sky.size, y_sky.size)}"
        )
    x_density, y_density, z_density = build_density_coordinates(
        x_sky, y_sky, z_los, config
    )
    rho = total_density(x_density, y_density, z_density, config).astype(np.float64)
    Bx_model, By_model, Bz_model = evaluate_magnetic_field(
        (x_model, y_model, z_model), config
    )
    matrix = rotation_matrix(
        config.inclination_deg, config.position_angle_deg, config.viewing_angle_deg
    )
    Bx, By, Bz = rotate_vectors(Bx_model, By_model, Bz_model, matrix)
    Bmag = np.sqrt(Bx*Bx + By*By + Bz*Bz)
    valid_density = np.isfinite(rho) & (rho > 0.0)
    valid_field = np.isfinite(Bmag) & (Bmag > 0.0)
    valid = valid_density & valid_field
    bx = np.divide(Bx, Bmag, out=np.zeros_like(Bx, dtype=float), where=valid_field)
    by = np.divide(By, Bmag, out=np.zeros_like(By, dtype=float), where=valid_field)
    bx2, by2 = bx*bx, by*by
    sky2 = bx2 + by2
    weighting = np.maximum(sky2, 0.0) if config.use_cos2_gamma else np.ones_like(sky2)
    denominator = np.where(sky2 > 0.0, sky2, 1.0)
    cos_2psi = (by2 - bx2) / denominator
    sin_2psi = -2.0 * bx * by / denominator
    p0 = config.intrinsic_polarization_fraction if config.p0 is None else config.p0

    if transfer_mode == "density_weighted":
        temperature = np.full(rho.shape, np.nan, dtype=np.float64)
        jI, jQ, jU = _density_weighted_emissivity(
            rho, p0, weighting, cos_2psi, sin_2psi
        )
        path_unit_cm = 1.0
    else:
        radius_au = np.sqrt(x_model*x_model + y_model*y_model + z_model*z_model)
        temperature = _temperature_on_grid(
            config, rho.shape, temperature_cube, radius_au=radius_au
        )
        Bnu = planck_nu(resolve_observing_frequency_hz(config), temperature)
        jI, jQ, jU = _thermal_stokes_emissivity(
            rho,
            Bnu,
            config.kappa_I_cm2_g,
            config.kappa_P_cm2_g,
            p0,
            config.f_align,
            weighting,
            cos_2psi,
            sin_2psi,
        )
        path_unit_cm = AU_IN_CM
    jI = np.where(valid_density, jI, 0.0)
    jQ = np.where(valid, jQ, 0.0)
    jU = np.where(valid, jU, 0.0)

    ds_au_value = (
        float(z_los[1] - z_los[0]) if z_los.size > 1
        else 2.0 * float(config.los_half_size_au)
    )
    ds = ds_au_value * path_unit_cm
    ray_jI = np.asarray(jI[ix, iy], dtype=np.float64)
    ray_jQ = np.asarray(jQ[ix, iy], dtype=np.float64)
    ray_jU = np.asarray(jU[ix, iy], dtype=np.float64)
    if transfer_mode not in {"scalar", "linear_rt"}:
        dI, dQ, dU = ray_jI*ds, ray_jQ*ds, ray_jU*ds
        cumulative_I = np.cumsum(dI)
        cumulative_Q = np.cumsum(dQ)
        cumulative_U = np.cumsum(dU)
    elif transfer_mode == "scalar":
        kappa_ext = (
            config.kappa_I_cm2_g if config.kappa_ext_cm2_g is None
            else config.kappa_ext_cm2_g
        )
        dI = np.zeros(z_los.size); dQ = np.zeros(z_los.size); dU = np.zeros(z_los.size)
        cumulative_I = np.zeros(z_los.size)
        cumulative_Q = np.zeros(z_los.size)
        cumulative_U = np.zeros(z_los.size)
        state = np.zeros(3, dtype=np.float64)
        ray_rho = rho[ix, iy]
        for index in range(z_los.size):
            alpha = float(ray_rho[index]) * float(kappa_ext)
            delta_tau = alpha * ds
            transmission = np.exp(-min(delta_tau, 700.0))
            source_factor = (
                -np.expm1(-delta_tau) / alpha if alpha > 0.0 else ds
            )
            previous = state.copy()
            state = state * transmission + np.array(
                [ray_jI[index], ray_jQ[index], ray_jU[index]]
            ) * source_factor
            dI[index], dQ[index], dU[index] = state - previous
            cumulative_I[index], cumulative_Q[index], cumulative_U[index] = state
    else:
        kappa_ext = (
            config.kappa_I_cm2_g
            if config.kappa_ext_cm2_g is None
            else config.kappa_ext_cm2_g
        )
        kappa_P_ext = (
            config.kappa_P_cm2_g
            if config.kappa_P_ext_cm2_g is None
            else config.kappa_P_ext_cm2_g
        )
        _, _, _, history = _integrate_linear_dichroic_transfer(
            ray_jI,
            ray_jQ,
            ray_jU,
            rho[ix, iy],
            weighting[ix, iy],
            cos_2psi[ix, iy],
            sin_2psi[ix, iy],
            kappa_ext,
            kappa_P_ext,
            p0,
            config.f_align,
            ds,
            return_history=True,
        )
        cumulative_I = history[..., 0]
        cumulative_Q = history[..., 1]
        cumulative_U = history[..., 2]
        previous = np.vstack(
            [
                np.zeros(3, dtype=np.float64),
                history[:-1],
            ]
        )
        increments = history - previous
        dI, dQ, dU = increments[:, 0], increments[:, 1], increments[:, 2]

    misalignment = np.deg2rad(float(config.misalignment_angle_deg))
    z_poloidal = (
        y_model[ix, iy] * np.sin(misalignment)
        + z_model[ix, iy] * np.cos(misalignment)
    )
    return {
        "x_index": ix,
        "y_index": iy,
        "x_sky_au": float(x_sky[ix]),
        "y_sky_au": float(y_sky[iy]),
        "z_los_au": np.asarray(z_los, dtype=np.float64),
        "ds_au": np.full(z_los.size, ds_au_value, dtype=np.float64),
        "radius_au": np.sqrt(
            x_model[ix, iy]**2 + y_model[ix, iy]**2 + z_model[ix, iy]**2
        ),
        "rho_g_cm3": rho[ix, iy],
        "temperature_K": temperature[ix, iy],
        "Bx_observer": np.asarray(Bx[ix, iy], dtype=np.float64),
        "By_observer": np.asarray(By[ix, iy], dtype=np.float64),
        "Bz_observer": np.asarray(Bz[ix, iy], dtype=np.float64),
        "original_model_z_au": np.asarray(z_model[ix, iy], dtype=np.float64),
        "poloidal_rotated_z_au": np.asarray(z_poloidal, dtype=np.float64),
        "inside_cavity": cavity_mask(
            x_density[ix, iy], y_density[ix, iy], z_density[ix, iy], config
        ),
        "dI": dI,
        "dQ": dQ,
        "dU": dU,
        "cumulative_I": cumulative_I,
        "cumulative_Q": cumulative_Q,
        "cumulative_U": cumulative_U,
        "final_IQU": np.array(
            [cumulative_I[-1], cumulative_Q[-1], cumulative_U[-1]]
        ),
        "note": "DW regular uniform-LOS samples; not POLARIS exact spherical-cell traversal",
    }


def select_pa_diagnostic_pixels(
    dw_maps: dict,
    polaris_maps: dict,
    low_p_fraction: float = 1.0e-2,
) -> dict:
    """Select max-|axial PA residual|, its neighbors, and one control pixel."""
    for name in ("Q", "U"):
        if np.shape(dw_maps[name]) != np.shape(polaris_maps[name]):
            raise ValueError(f"{name} shapes differ")
    dw_P = np.hypot(dw_maps["Q"], dw_maps["U"])
    polaris_P = np.hypot(polaris_maps["Q"], polaris_maps["U"])
    finite = (
        np.isfinite(dw_maps["Q"]) & np.isfinite(dw_maps["U"])
        & np.isfinite(polaris_maps["Q"]) & np.isfinite(polaris_maps["U"])
    )
    if not np.any(finite):
        raise ValueError("maps have no mutually finite Q/U pixels")
    dw_peak = max(float(np.max(dw_P[finite])), np.finfo(float).tiny)
    polaris_peak = max(float(np.max(polaris_P[finite])), np.finfo(float).tiny)
    mask = (
        finite
        & (dw_P >= low_p_fraction*dw_peak)
        & (polaris_P >= low_p_fraction*polaris_peak)
    )
    if not np.any(mask):
        raise ValueError("no pixels pass the joint polarized-intensity mask")
    dw_pa = 0.5*np.arctan2(dw_maps["U"], dw_maps["Q"])
    polaris_pa = 0.5*np.arctan2(polaris_maps["U"], polaris_maps["Q"])
    residual = axial_pa_difference(dw_pa, polaris_pa)
    absolute = np.where(mask, np.abs(residual), np.nan)
    maximum = tuple(int(value) for value in np.unravel_index(np.nanargmax(absolute), absolute.shape))
    control = tuple(int(value) for value in np.unravel_index(np.nanargmin(absolute), absolute.shape))
    neighbors = []
    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        point = (maximum[0]+dx, maximum[1]+dy)
        if 0 <= point[0] < residual.shape[0] and 0 <= point[1] < residual.shape[1]:
            neighbors.append(point)
    return {
        "maximum_abs_delta_PA_xy": maximum,
        "neighbor_pixels_xy": neighbors,
        "control_pixel_xy": control,
        "axial_PA_residual_rad": residual,
        "joint_P_mask_xy": mask,
        "dw_P_over_peak": dw_P/dw_peak,
        "polaris_P_over_peak": polaris_P/polaris_peak,
    }


def compare_density_and_transfer_models(
    config: ModelConfig,
    output_path: Optional[str | Path] = None,
    temperature_cube: Optional[np.ndarray] = None,
    qu_near_zero_fraction: float = 1.0e-3,
) -> dict:
    """Plot historical density weighting against the configured RT mode.

    Returns quantitative PA/Q/U diagnostics. The comparison uses identical
    density, magnetic field, viewing geometry, and post-integration operations.
    """
    target_mode = _validate_transfer_config(config)
    if target_mode == "density_weighted":
        raise ValueError("comparison target must be 'thin' or 'scalar'")
    baseline_config = replace(config, radiative_transfer_mode="density_weighted")
    baseline = compute_polarization_maps(baseline_config)
    transfer = compute_polarization_maps(config, temperature_cube=temperature_cube)
    I0, Q0, U0, P0, f0, _, PA0 = baseline[:7]
    I1, Q1, U1, P1, f1, _, PA1 = transfer[:7]
    delta_pa = axial_pa_difference(PA1, PA0)

    p_scale = max(float(np.nanmax(P0)), float(np.nanmax(P1)), np.finfo(float).tiny)
    near_zero = (P0 <= qu_near_zero_fraction * p_scale) | (P1 <= qu_near_zero_fraction * p_scale)
    large_pa = np.abs(delta_pa) >= np.deg2rad(45.0)
    finite = np.isfinite(delta_pa)
    large_count = int(np.count_nonzero(large_pa & finite))
    coincident_count = int(np.count_nonzero(large_pa & near_zero & finite))
    fraction_near_zero = coincident_count / large_count if large_count else 0.0
    report = {
        "transfer_mode": target_mode,
        "large_pa_threshold_deg": 45.0,
        "qu_near_zero_fraction_of_peak_p": float(qu_near_zero_fraction),
        "large_pa_pixel_count": large_count,
        "large_pa_and_qu_near_zero_pixel_count": coincident_count,
        "fraction_of_large_pa_at_qu_near_zero": fraction_near_zero,
        "large_pa_differences_concentrated_at_qu_near_zero": bool(
            large_count > 0 and fraction_near_zero >= 0.5
        ),
    }
    print(
        "PA diagnostic: "
        f"{coincident_count}/{large_count} pixels with |axial delta PA| >= 45 deg "
        f"have P <= {qu_near_zero_fraction:g} of the comparison peak; "
        f"concentrated={report['large_pa_differences_concentrated_at_qu_near_zero']}"
    )

    fig, axes = astro_subplots(
        2, 7, preset="double-column", figsize=(22, 7), layout="constrained"
    )
    rows = (
        ("Density weighted", I0, Q0, U0, P0, f0, PA0),
        (target_mode.title(), I1, Q1, U1, P1, f1, PA1),
    )
    labels = ("I", "Q", "U", "Polarized intensity", "Polarization fraction", "PA_B [deg]")
    for row_index, row in enumerate(rows):
        row_name, *maps = row
        for column, (label, values) in enumerate(zip(labels, maps)):
            cmap = "twilight" if label.startswith("PA") else ("coolwarm" if label in {"Q", "U"} else "inferno")
            plotted = np.rad2deg(values) if label.startswith("PA") else values
            image = plot_stokes_product(
                axes[row_index, column],
                plotted.T,
                product="PA_B" if label.startswith("PA") else label,
                unit="deg" if label.startswith("PA") else None,
                cmap=cmap,
                colorbar=False,
                aspect="equal",
            )
            axes[row_index, column].set_title(f"{row_name}: {label}", fontsize=8)
            fig.colorbar(image, ax=axes[row_index, column], shrink=0.75)
    axes[0, 6].axis("off")
    diff_image = axes[1, 6].imshow(np.rad2deg(delta_pa).T, origin="lower", cmap="twilight", vmin=-90, vmax=90, aspect="equal")
    axes[1, 6].set_title("Axial PA difference [deg]")
    fig.colorbar(diff_image, ax=axes[1, 6], shrink=0.75)
    if output_path is not None:
        output_path = Path(output_path).expanduser()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        save_figure(fig, output_path, publication=True, close=True)
        report["plot_path"] = str(output_path)
    else:
        report["figure"] = fig
    return report


def plot_polarization_map(I: np.ndarray, Q: np.ndarray, U: np.ndarray, PA_B: np.ndarray, x_sky: np.ndarray, y_sky: np.ndarray, config: ModelConfig, output_path: Path) -> None:
    """Plot the final polarization map with line-segment overlays."""
    I_norm = I / (np.nanmax(I) + 1e-30)
    if x_sky.size == 1 or y_sky.size == 1:
        extent = [
            -float(config.map_half_size_au), float(config.map_half_size_au),
            -float(config.map_half_size_au), float(config.map_half_size_au),
        ]
    else:
        extent = image_extent(x_sky, y_sky)

    fig, ax = astro_subplots(
        preset="quick-look", figsize=(7, 7), layout="tight"
    )
    img = ax.imshow(
        I_norm.T,
        origin="lower",
        extent=extent,
        cmap="inferno",
        aspect="equal",
        interpolation="nearest",
    )
    fig.colorbar(img, ax=ax, label="Normalized I")

    peak_I = np.nanmax(I)
    intensity_threshold = (
        config.segment_threshold * peak_I
        if np.isfinite(peak_I) and peak_I > 0.0
        else np.inf
    )
    mask = np.isfinite(I) & (I > intensity_threshold) & np.isfinite(PA_B) & np.isfinite(Q) & np.isfinite(U)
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
    plot_polarization_vectors(
        ax,
        pa_plot,
        x=x_plot,
        y=y_plot,
        length=0.5 * segment_length,
        stride=1,
        mask=mask_plot,
        unit="rad",
        color="white",
        linewidth=0.6,
        alpha=0.9,
    )

    model_name = config.magnetic_field_model.strip().lower()
    is_aligned = model_name.endswith("_aligned")
    if model_name in ("hourglass", "hourglass_aligned"):
        model_description = (
            f"hourglass alpha={config.hourglass_alpha_cm2:.3e} cm^-2, "
            f"r_core={config.hourglass_core_radius_au:g} au, "
            f"ratio={config.ratio:g}, "
            + (
                f"aligned, field i={config.field_inclination_deg:g}°"
                if is_aligned
                else f"misalign={config.misalignment_angle_deg:g}°"
            )
        )
    else:
        model_description = (
            f"R_pol(r0)={config.torus_r_distance:g} au, ratio={config.ratio:g}, "
            f"q={config.q:g}, "
            + (
                f"aligned, field i={config.field_inclination_deg:g}°"
                if is_aligned
                else f"misalign={config.misalignment_angle_deg:g}°"
            )
        )
    ax.set_title(
        f"i={config.inclination_deg:.0f}°, PA={config.position_angle_deg:.0f}°, "
        f"view={config.viewing_angle_deg:g}°\n"
        f"{model_description}\n"
        f"display ±{plot_half_size:g} au"
    )
    ax.set_xlabel("x_sky [au]")
    ax.set_ylabel("y_sky [au]")
    ax.set_aspect("equal")
    ax.set_xlim(-plot_half_size, plot_half_size)
    ax.set_ylim(-plot_half_size, plot_half_size)
    save_figure(fig, output_path, publication=True, close=True)


def save_outputs(I: np.ndarray, Q: np.ndarray, U: np.ndarray, P: np.ndarray, polarization_fraction: np.ndarray, PA_E: np.ndarray, PA_B: np.ndarray, x_sky: np.ndarray, y_sky: np.ndarray, config: ModelConfig) -> Tuple[Path, Path]:
    """Save numerical products and a plot to disk."""
    ratio_tag = f"{config.ratio:.3f}".replace("-", "m").replace(".", "p")
    q_tag = f"{config.q:.3f}".replace("-", "m").replace(".", "p")
    view_tag = f"{config.viewing_angle_deg:03.1f}"
    plot_half_size = config.map_half_size_au if config.plot_half_size_au is None else config.plot_half_size_au
    zoom_tag = f"{plot_half_size:.1f}"
    model_name = config.magnetic_field_model.strip().lower()
    aligned_tag = "_aligned" if model_name.endswith("_aligned") else ""
    field_inclination_tag = f"_fieldi{config.field_inclination_deg:03.0f}" if aligned_tag else ""
    if model_name in ("hourglass", "hourglass_aligned"):
        alpha_tag = f"{config.hourglass_alpha_cm2:.3e}".replace("-", "m").replace("+", "p").replace(".", "p")
        core_tag = "inf" if np.isinf(config.hourglass_core_radius_au) else f"{config.hourglass_core_radius_au:.0f}"
        geometry_tag = "aligned" if aligned_tag else f"misalign{config.misalignment_angle_deg:03.0f}"
        stem = f"Bfield_HG{aligned_tag}_alpha{alpha_tag}_core{core_tag}au_{geometry_tag}_ratio{ratio_tag}{field_inclination_tag}_obsi{config.inclination_deg:03.0f}_view{view_tag}_zoom{zoom_tag}au"
    else:
        geometry_tag = "aligned" if aligned_tag else f"misalign_{config.misalignment_angle_deg:03.0f}"
        stem = f"Bfield_torus{aligned_tag}_{config.torus_r_distance:03.0f}_{geometry_tag}_ratio{ratio_tag}_q{q_tag}{field_inclination_tag}_obsi{config.inclination_deg:03.0f}_view{view_tag}_zoom{zoom_tag}au"
    frequency_hz = resolve_observing_frequency_hz(config)
    wavelength_mm = (LIGHT_SPEED_CGS / 100.0) / frequency_hz * 1.0e3
    density_model_name = config.density_model.strip().lower()
    if density_model_name == "ulrich":
        density_tag = (
            f"_rhoUlrich_Rc{config.density_centrifugal_radius_au:g}"
            f"_cav{int(config.density_cavity_enabled)}"
        )
    else:
        density_tag = (
            f"_rhoFlatten_n0{config.density_flatten_reference_number_cm3:g}"
            f"_r0{config.density_flatten_reference_radius_au:g}"
            f"_p{config.density_flatten_power_index:g}"
            f"_f{config.density_flatten_factor_index:g}"
        )
    matching_tag = (
        density_tag + f"_lam{wavelength_mm:g}mm"
        f"_T{config.temperature_profile}"
        f"_T0{config.temperature_reference_k:g}"
        f"_r0{config.temperature_reference_radius_au:g}"
        f"_tq{config.temperature_power_law_index:g}"
    ).replace("-", "m").replace(".", "p")
    stem += matching_tag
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
        magnetic_field_model=np.array(config.magnetic_field_model),
        hourglass_alpha_cm2=np.float64(config.hourglass_alpha_cm2),
        hourglass_core_radius_au=np.float64(config.hourglass_core_radius_au),
        magnetic_reference_radius_au=np.float32(config.magnetic_reference_radius_au),
        density_model=np.array(config.density_model),
        density_stellar_mass_msun=np.float32(config.density_stellar_mass_msun),
        density_infall_rate_msun_per_year=np.float64(config.density_infall_rate_msun_per_year),
        density_centrifugal_radius_au=np.float32(config.density_centrifugal_radius_au),
        density_inner_radius_au=np.float32(config.density_inner_radius_au),
        density_outer_radius_au=np.float32(config.density_outer_radius_au),
        density_cavity_enabled=np.bool_(config.density_cavity_enabled),
        density_cavity_factor=np.float32(config.density_cavity_factor),
        density_cavity_xi=np.float32(config.density_cavity_xi),
        density_cavity_z0_au=np.float32(config.density_cavity_z0_au),
        density_flatten_reference_number_cm3=np.float64(
            config.density_flatten_reference_number_cm3
        ),
        density_flatten_reference_radius_au=np.float64(
            config.density_flatten_reference_radius_au
        ),
        density_flatten_power_index=np.float64(config.density_flatten_power_index),
        density_flatten_factor_index=np.float64(config.density_flatten_factor_index),
        density_flatten_mean_molecular_weight=np.float64(
            config.density_flatten_mean_molecular_weight
        ),
        density_inclination_deg=np.float32(
            config.inclination_deg if config.density_inclination_deg is None
            else config.density_inclination_deg
        ),
        field_inclination_deg=np.float32(config.field_inclination_deg),
        inclination_deg=np.float32(config.inclination_deg),
        position_angle_deg=np.float32(config.position_angle_deg),
        viewing_angle_deg=np.float32(config.viewing_angle_deg),
        misalignment_angle_deg=np.float32(config.misalignment_angle_deg),
        plot_half_size_au=np.float32(plot_half_size),
        coordinate_convention=np.array("x_right_y_up_z_toward_observer"),
        radiative_transfer_mode=np.array(config.radiative_transfer_mode),
        observing_frequency_hz=np.float64(resolve_observing_frequency_hz(config)),
        observing_wavelength_m=np.float64(
            (LIGHT_SPEED_CGS / 100.0) / resolve_observing_frequency_hz(config)
        ),
        dust_temperature_k=np.float64(config.dust_temperature_k),
        temperature_profile=np.array(config.temperature_profile),
        temperature_reference_k=np.float64(config.temperature_reference_k),
        temperature_reference_radius_au=np.float64(config.temperature_reference_radius_au),
        temperature_power_law_index=np.float64(config.temperature_power_law_index),
        kappa_I_cm2_g=np.float64(config.kappa_I_cm2_g),
        kappa_P_cm2_g=np.float64(config.kappa_P_cm2_g),
        kappa_ext_cm2_g=np.float64(
            config.kappa_I_cm2_g if config.kappa_ext_cm2_g is None
            else config.kappa_ext_cm2_g
        ),
        kappa_P_ext_cm2_g=np.float64(
            config.kappa_P_cm2_g if config.kappa_P_ext_cm2_g is None
            else config.kappa_P_ext_cm2_g
        ),
        p0=np.float64(
            config.intrinsic_polarization_fraction if config.p0 is None else config.p0
        ),
        f_align=np.float64(config.f_align),
        postprocess_sequence=np.array(config.postprocess_sequence),
        postprocess_rotation_order=np.int16(config.postprocess_rotation_order),
        postprocess_resize_order=np.int16(config.postprocess_resize_order),
        stokes_convention=np.array("POLARIS_thermal_E_vector_Q_U; PA_B=PA_E+90deg"),
        ray_order=np.array("negative_z_los_far_to_positive_z_los_near"),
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

    # Viewing is about the original model +z. It changes a misaligned axis but
    # must never change the original/toroidal +z direction itself.
    z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    alpha = np.deg2rad(30.0)
    poloidal_axis = np.array([0.0, np.sin(alpha), np.cos(alpha)], dtype=np.float32)
    for inclination_deg, viewing_deg in ((37.0, 0.0), (37.0, 91.0), (74.0, 223.0)):
        matrix = rotation_matrix(inclination_deg, 0.0, viewing_deg)
        transformed_z = matrix @ z_axis
        inclination = np.deg2rad(inclination_deg)
        expected_z = np.array(
            [0.0, np.sin(inclination), np.cos(inclination)],
            dtype=np.float32,
        )
        assert np.allclose(transformed_z, expected_z, atol=1e-6)
        recovered_inclination = np.rad2deg(
            np.arccos(np.clip(transformed_z[2], -1.0, 1.0))
        )
        assert np.isclose(recovered_inclination, inclination_deg, atol=1e-5)
    poloidal_view0 = rotation_matrix(74.0, 0.0, 0.0) @ poloidal_axis
    poloidal_view90 = rotation_matrix(74.0, 0.0, 90.0) @ poloidal_axis
    assert not np.allclose(poloidal_view0, poloidal_view90, atol=1e-6)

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
    config = ModelConfig(
        radiative_transfer_mode="thin",
        observing_frequency_hz=299.792458e9,
        observing_wavelength_m=1.0e-3,
        dust_temperature_k=30.0,
        temperature_profile="power_law",
        temperature_reference_k=1000.0,
        temperature_reference_radius_au=1.0,
        temperature_power_law_index=-0.35,
        kappa_I_cm2_g=1.0,
        kappa_P_cm2_g=1.0,
        p0=0.15,
        f_align=1.0,
    )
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
