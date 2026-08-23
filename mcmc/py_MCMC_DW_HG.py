"""MCMC fit using the thesis Eq. (4.7) hourglass magnetic-field model.

The fitted parameters are log10(alpha_HG / cm^-2), toroidal/poloidal ratio,
and the 3D misalignment angle.  Only the poloidal prescription is replaced by
the hourglass equation; the original-axis toroidal field, handedness, viewing
geometry, phi branches, density weighting, and PA likelihood are retained.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

from multiprocessing import get_context
from pathlib import Path

import emcee
import numpy as np
from astropy.convolution import Gaussian2DKernel, convolve_fft
from astropy.io import fits
from emcee.backends import HDFBackend
from scipy.ndimage import rotate, zoom

import package_Bfield_DensityWeight as dw

DW_RT_MODE = os.environ.get("DW_RT_MODE", "thin").strip().lower()
DW_WAVELENGTH_M = float(os.environ.get("DW_WAVELENGTH_M", "1e-3"))
_DW_FREQUENCY_TEXT = os.environ.get("DW_FREQUENCY_HZ")
DW_FREQUENCY_HZ = (299792458.0 / DW_WAVELENGTH_M
                   if _DW_FREQUENCY_TEXT is None else float(_DW_FREQUENCY_TEXT))
DW_DUST_TEMPERATURE_K = float(os.environ.get("DW_DUST_TEMPERATURE_K", "30.0"))
DW_TEMPERATURE_PROFILE = os.environ.get("DW_TEMPERATURE_PROFILE", "power_law").strip().lower()
DW_TEMPERATURE_T0_K = float(os.environ.get("DW_TEMPERATURE_T0_K", "1000.0"))
DW_TEMPERATURE_R0_AU = float(os.environ.get("DW_TEMPERATURE_R0_AU", "1.0"))
DW_TEMPERATURE_Q = float(os.environ.get("DW_TEMPERATURE_Q", "-0.35"))
DW_KAPPA_I_CM2_G = float(os.environ.get("DW_KAPPA_I_CM2_G", "1.0"))
DW_KAPPA_P_CM2_G = float(os.environ.get("DW_KAPPA_P_CM2_G", "1.0"))
DW_P0 = float(os.environ.get("DW_P0", "0.15"))
DW_F_ALIGN = float(os.environ.get("DW_F_ALIGN", "1.0"))
_KAPPA_EXT_TEXT = os.environ.get("DW_KAPPA_EXT_CM2_G")
DW_KAPPA_EXT_CM2_G = None if _KAPPA_EXT_TEXT is None else float(_KAPPA_EXT_TEXT)
DW_RT_TAG = (
    f"rt{DW_RT_MODE}_lam{DW_WAVELENGTH_M*1e3:g}mm_nu{DW_FREQUENCY_HZ/1e9:g}GHz_T{DW_TEMPERATURE_PROFILE}"
    f"_T0{DW_TEMPERATURE_T0_K:g}K_r0{DW_TEMPERATURE_R0_AU:g}au_q{DW_TEMPERATURE_Q:g}"
    f"_kI{DW_KAPPA_I_CM2_G:g}_kP{DW_KAPPA_P_CM2_G:g}"
    f"_p0{DW_P0:g}_fa{DW_F_ALIGN:g}"
).replace("-", "m").replace(".", "p")


# Observation and image geometry
SCRIPT_DIR = Path(__file__).resolve().parent
PYTHON_FILE_DIR = SCRIPT_DIR.parent
OBSERVATION_DIR = "/Users/shang-jing/Documents/2025 Project/Orion_Bfield"
OUTPUT_DIR = str(PYTHON_FILE_DIR / "Bfield_DensityWeight_Output")
PIXEL_SCALE_ARCSEC = 0.08
HG_INCLINATION_DEG = float(os.environ.get("HG_INCLINATION_DEG", "74.0"))
HG_SKY_ROTATION_DEG = float(os.environ.get("HG_SKY_ROTATION_DEG", "-20.0"))
# Thesis r_core=0.045 pc, approximately 9282 au.  The current emitting-density
# boundary is 2000 au, so the default applies Eq. (4.7) throughout emitting gas.
HG_CORE_RADIUS_AU = float(os.environ.get("HG_CORE_RADIUS_AU", "9282.0"))

# Prior for log10(alpha_HG / cm^-2).  The thesis example uses alpha=1e-33 cm^-2.
LOG10_ALPHA_MIN = -35.0
LOG10_ALPHA_MAX = -31.0

BETA_OBS_DEG = 44.0
GAMMA_OBS_DEG = HG_INCLINATION_DEG
BETA_SIGN = +1
BETA_SIGN_LABEL = "betaPlus" if BETA_SIGN == +1 else "betaMinus"
TOR_SIGN = int(os.environ.get("TOR_SIGN", "1"))
if TOR_SIGN not in (-1, +1):
    raise ValueError("TOR_SIGN must be +1 or -1")
TOR_SIGN_LABEL = "torPlus1" if TOR_SIGN == +1 else "torMinus1"
PHI_SOLUTION_INDEX = int(os.environ.get("PHI_SOLUTION_INDEX", "0"))
if PHI_SOLUTION_INDEX not in (0, 1):
    raise ValueError("PHI_SOLUTION_INDEX must be 0 or 1")
PHI_JOB_LABEL = f"phi{PHI_SOLUTION_INDEX}"


def unit(vector):
    vector = np.asarray(vector, dtype=float)
    norm = np.linalg.norm(vector)
    if norm == 0.0:
        raise ValueError("Zero vector cannot be normalized")
    return vector / norm


def los_vector(gamma_deg, phi_deg):
    gamma = np.deg2rad(gamma_deg)
    phi = np.deg2rad(phi_deg)
    return np.array([
        np.sin(gamma) * np.cos(phi),
        np.sin(gamma) * np.sin(phi),
        np.cos(gamma),
    ])


def projected_axis(vector, los):
    los = unit(los)
    projected = vector - np.dot(vector, los) * los
    norm = np.linalg.norm(projected)
    return None if norm < 1.0e-14 else projected / norm


def signed_projected_angle_deg(v1, v2, los):
    los = unit(los)
    p1 = projected_axis(v1, los)
    p2 = projected_axis(v2, los)
    if p1 is None or p2 is None:
        return None
    cosine = np.clip(np.dot(p1, p2), -1.0, 1.0)
    sine = np.dot(los, np.cross(p1, p2))
    return np.rad2deg(np.arctan2(sine, cosine))


def solve_phi_candidates(alpha_deg, beta_deg, gamma_deg):
    """Return analytic physical-phi candidates for a +z-to-+y tilt."""
    alpha, beta, gamma = np.deg2rad([alpha_deg, beta_deg, gamma_deg])
    a = np.sin(alpha) ** 2 * (
        np.cos(beta) ** 2 * np.sin(gamma) ** 2 + np.cos(gamma) ** 2
    )
    b = (
        -2.0 * np.sin(alpha) * np.cos(alpha) * np.sin(gamma)
        * np.cos(gamma) * np.sin(beta) ** 2
    )
    c = np.cos(alpha) ** 2 * (
        np.sin(gamma) ** 2 + np.cos(beta) ** 2 * np.cos(gamma) ** 2
    ) - np.cos(beta) ** 2
    eps = 1.0e-14
    if abs(a) < eps:
        roots = [] if abs(b) < eps else [-c / b]
    else:
        discriminant = b * b - 4.0 * a * c
        if discriminant < -1.0e-12:
            return []
        root = np.sqrt(max(0.0, discriminant))
        roots = [(-b + root) / (2.0 * a), (-b - root) / (2.0 * a)]

    candidates = []
    for cosine in roots:
        if not np.isfinite(cosine) or not -1.0 - 1.0e-10 <= cosine <= 1.0 + 1.0e-10:
            continue
        angle = np.rad2deg(np.arccos(np.clip(cosine, -1.0, 1.0)))
        candidates.extend([(angle + 90.0) % 360.0, (450.0 - angle) % 360.0])
    return sorted(set(round(value, 12) for value in candidates))


def solve_phi_with_orientation(alpha_deg):
    toroidal_axis = np.array([0.0, 0.0, 1.0])
    alpha = np.deg2rad(alpha_deg)
    poloidal_axis = np.array([0.0, np.sin(alpha), np.cos(alpha)])
    target = BETA_SIGN * abs(BETA_OBS_DEG)
    accepted = []
    for phi_deg in solve_phi_candidates(alpha_deg, BETA_OBS_DEG, GAMMA_OBS_DEG):
        measured = signed_projected_angle_deg(
            toroidal_axis, poloidal_axis, los_vector(GAMMA_OBS_DEG, phi_deg)
        )
        if measured is None:
            continue
        difference = (measured - target + 90.0) % 180.0 - 90.0
        if abs(difference) <= 1.0e-6:
            accepted.append(float(phi_deg) % 360.0)
    return sorted(accepted)


def select_phi_branch(solutions):
    if PHI_SOLUTION_INDEX == 0:
        selected = [value for value in solutions if 0.0 <= value < 180.0]
    else:
        selected = [value for value in solutions if 180.0 <= value < 360.0]
    return selected[0] if len(selected) == 1 else None


def dw_angles_from_physical_phi(phi_deg):
    return GAMMA_OBS_DEG, (float(phi_deg) + 90.0) % 360.0


def rotate_polarization(Q, U, rotation_deg):
    """Spatially rotate Q/U and apply the corresponding spin-2 rotation."""
    Qs = rotate(Q, rotation_deg, reshape=False, order=5, mode="nearest")
    Us = rotate(U, rotation_deg, reshape=False, order=5, mode="nearest")
    angle = np.deg2rad(rotation_deg)
    Qr = Qs * np.cos(2.0 * angle) + Us * np.sin(2.0 * angle)
    Ur = -Qs * np.sin(2.0 * angle) + Us * np.cos(2.0 * angle)
    return Qr, Ur


def axial_difference_rad(observed, model):
    """Return a polarization-axis difference in [-pi/2, pi/2)."""
    return (observed - model + np.pi / 2.0) % np.pi - np.pi / 2.0


pixel_scale = PIXEL_SCALE_ARCSEC
fwhm_major = 0.888
fwhm_minor = 0.645
sigma_major = (fwhm_major / pixel_scale) / (2.0 * np.sqrt(2.0 * np.log(2.0)))
sigma_minor = (fwhm_minor / pixel_scale) / (2.0 * np.sqrt(2.0 * np.log(2.0)))
beam_kernel = Gaussian2DKernel(
    x_stddev=sigma_major,
    y_stddev=sigma_minor,
    theta=np.deg2rad(-67.0397 + 90.0),
)


def load_observations():
    obs_angle = fits.getdata(os.path.join(OBSERVATION_DIR, "HOPS-370_PA.fits"))[
        0, 0, 100:200, 100:200
    ]
    obs_PI = fits.getdata(os.path.join(OBSERVATION_DIR, "HOPS-370_PI.fits"))[
        0, 0, 100:200, 100:200
    ]

    obs_angle = np.mod(np.deg2rad(obs_angle), np.pi)
    sigma_angle = 0.5 * 1.37e-4 / obs_PI

    yc, xc = np.array(obs_angle.shape) // 2
    beam_major_pix = 0.888 / PIXEL_SCALE_ARCSEC * 1.5
    beam_minor_pix = 0.645 / PIXEL_SCALE_ARCSEC * 1.5
    yy, xx = np.mgrid[0 : obs_angle.shape[0], 0 : obs_angle.shape[1]]
    mask_angle = np.deg2rad(-67.0397)
    ellipse_mask = (
        ((xx - xc) * np.cos(mask_angle) + (yy - yc) * np.sin(mask_angle)) ** 2
        / (beam_minor_pix / 2.0) ** 2
        + ((xx - xc) * np.sin(mask_angle) - (yy - yc) * np.cos(mask_angle)) ** 2
        / (beam_major_pix / 2.0) ** 2
        <= 1.0
    )
    obs_angle[ellipse_mask] = np.nan
    return obs_angle, sigma_angle


OBS_ANGLE, SIGMA_ANGLE = load_observations()


def run_DW_hourglass(log10_alpha_cm2, ratio, misalignment_deg,
                     inclination_deg, viewing_angle_deg):
    """Calculate a 100x100 hourglass-poloidal plus toroidal Stokes map."""
    config = dw.ModelConfig(
        quick_test=False,
        nx=100,
        ny=100,
        n_los=200,
        polaris_center_sampling=True,
        magnetic_field_model="hourglass",
        hourglass_alpha_cm2=10.0 ** float(log10_alpha_cm2),
        hourglass_core_radius_au=HG_CORE_RADIUS_AU,
        ratio=float(ratio),
        misalignment_angle_deg=float(misalignment_deg),
        anti_rotate=(TOR_SIGN == -1),
        map_half_size_au=1600.0,
        los_half_size_au=2000.0,
        density_model="ulrich",
        density_inner_radius_au=0.1,
        density_outer_radius_au=2000.0,
        density_stellar_mass_msun=2.5,
        density_infall_rate_msun_per_year=3.2e-5,
        density_centrifugal_radius_au=61.9,
        density_cavity_enabled=True,
        density_cavity_factor=0.33,
        density_cavity_xi=1.12,
        radiative_transfer_mode=DW_RT_MODE,
        observing_frequency_hz=DW_FREQUENCY_HZ,
        observing_wavelength_m=DW_WAVELENGTH_M,
        dust_temperature_k=DW_DUST_TEMPERATURE_K,
        temperature_profile=DW_TEMPERATURE_PROFILE,
        temperature_reference_k=DW_TEMPERATURE_T0_K,
        temperature_reference_radius_au=DW_TEMPERATURE_R0_AU,
        temperature_power_law_index=DW_TEMPERATURE_Q,
        kappa_I_cm2_g=DW_KAPPA_I_CM2_G,
        kappa_P_cm2_g=DW_KAPPA_P_CM2_G,
        kappa_ext_cm2_g=DW_KAPPA_EXT_CM2_G,
        p0=DW_P0,
        f_align=DW_F_ALIGN,
        density_inclination_deg=HG_INCLINATION_DEG,
        density_position_angle_deg=0.0,
        density_viewing_angle_deg=0.0,
        plot_half_size_au=1600.0,
        inclination_deg=float(inclination_deg),
        position_angle_deg=0.0,
        viewing_angle_deg=float(viewing_angle_deg),
    )

    results = dw.compute_polarization_maps(config, verbose=False)
    I, Q, U = results[:3]
    assert I.shape == Q.shape == U.shape == (100, 100)
    return I.T, Q.T, U.T


def log_prob(params, pol_angle_obs=OBS_ANGLE, sigma_angle=SIGMA_ANGLE):
    log10_alpha_cm2, ratio, misalignment_deg = params
    if not (LOG10_ALPHA_MIN < log10_alpha_cm2 < LOG10_ALPHA_MAX):
        return -np.inf
    if not (0.0 <= ratio <= 0.8):
        return -np.inf
    if not (0.0 < misalignment_deg < 180.0):
        return -np.inf

    physical_phi = select_phi_branch(solve_phi_with_orientation(misalignment_deg))
    if physical_phi is None:
        return -np.inf
    inclination_deg, viewing_angle_deg = dw_angles_from_physical_phi(physical_phi)

    model_I, model_Q, model_U = run_DW_hourglass(
        log10_alpha_cm2,
        ratio,
        misalignment_deg,
        inclination_deg,
        viewing_angle_deg,
    )
    Q_rot, U_rot = rotate_polarization(
        model_Q, model_U, HG_SKY_ROTATION_DEG
    )
    I_rot = rotate(
        model_I,
        HG_SKY_ROTATION_DEG,
        reshape=False,
        order=5,
        mode="nearest",
    )
    I_conv = convolve_fft(I_rot, beam_kernel)
    Q_conv = convolve_fft(Q_rot, beam_kernel)
    U_conv = convolve_fft(U_rot, beam_kernel)

    zoom_factor = np.array(pol_angle_obs.shape) / np.array(Q_conv.shape, dtype=float)
    if not np.allclose(zoom_factor, 1.0):
        I_conv = zoom(I_conv, zoom=zoom_factor, order=1)
        Q_conv = zoom(Q_conv, zoom=zoom_factor, order=1)
        U_conv = zoom(U_conv, zoom=zoom_factor, order=1)

    model_pa = np.mod(
        0.5 * np.arctan2(U_conv, Q_conv) + np.pi / 2.0,
        np.pi,
    )
    valid = (
        np.isfinite(pol_angle_obs)
        & np.isfinite(model_pa)
        & np.isfinite(sigma_angle)
        & (sigma_angle > 0.0)
        & np.isfinite(I_conv)
        & (I_conv > 0.0)
    )
    if not np.any(valid):
        return -np.inf

    difference = axial_difference_rad(pol_angle_obs[valid], model_pa[valid])
    chi2 = np.sum((difference / sigma_angle[valid]) ** 2)
    return -0.5 * chi2 if np.isfinite(chi2) else -np.inf


def main():
    ndim = 3
    nwalkers = int(os.environ.get("MCMC_WALKERS", "30"))
    nsteps = int(os.environ.get("MCMC_STEPS", "2500"))
    n_processes = int(os.environ.get("MCMC_PROCESSES", "6"))
    if nwalkers < 2 * ndim or n_processes < 1 or nsteps < 1:
        raise ValueError("Require walkers >= 2*ndim, processes >= 1, and steps >= 1")

    # Generate only initial walkers for which the requested physical-phi branch
    # exists, preventing walkers from starting at log-probability=-inf.
    initial_rows = []
    while len(initial_rows) < nwalkers:
        misalignment = np.random.uniform(45.0, 130.0)
        if select_phi_branch(solve_phi_with_orientation(misalignment)) is None:
            continue
        initial_rows.append([
            np.random.uniform(-33.5, -32.5),
            np.random.uniform(0.0, 0.79),
            misalignment,
        ])
    initial_pos = np.asarray(initial_rows, dtype=float)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    geometry_tag = (
        f"ulrich_{DW_RT_TAG}_{BETA_SIGN_LABEL}_{PHI_JOB_LABEL}_{TOR_SIGN_LABEL}"
        f"_i{HG_INCLINATION_DEG:g}_skyrot{HG_SKY_ROTATION_DEG:g}"
        f"_core{HG_CORE_RADIUS_AU:g}au"
    ).replace("-", "m").replace(".", "p")
    backend_path = os.path.join(OUTPUT_DIR, f"Backend_DW_HG_{geometry_tag}.h5")
    backend = HDFBackend(backend_path)

    resume = os.environ.get("RESUME_MCMC", "0") == "1"
    if resume:
        if backend.iteration == 0:
            raise RuntimeError("RESUME_MCMC=1 but the HG backend is empty")
        initial_state = backend.get_last_sample()
    else:
        backend.reset(nwalkers, ndim)
        initial_state = initial_pos

    print("====================================")
    print("Running density-weighted hourglass MCMC")
    print("Fitting log10(alpha_HG / cm^-2), ratio, and misalignment angle")
    print(f"alpha prior: ({LOG10_ALPHA_MIN}, {LOG10_ALPHA_MAX})")
    print(f"{PHI_JOB_LABEL}, BETA_SIGN={BETA_SIGN:+d}, TOR_SIGN={TOR_SIGN:+d}")
    print(f"inclination={HG_INCLINATION_DEG:g} deg, sky rotation={HG_SKY_ROTATION_DEG:g} deg")
    print(f"core radius={HG_CORE_RADIUS_AU:g} au, processes={n_processes}")
    print(f"Backend: {backend_path}")
    print("====================================")

    ctx = get_context("spawn")
    with ctx.Pool(processes=n_processes) as pool:
        sampler = emcee.EnsembleSampler(
            nwalkers,
            ndim,
            log_prob,
            backend=backend,
            pool=pool,
        )
        sampler.run_mcmc(initial_state, nsteps, progress=True)

    total_iterations = sampler.iteration
    default_burn_in = min(800, total_iterations // 10)
    burn_in = int(os.environ.get("MCMC_BURN_IN", str(default_burn_in)))
    if not 0 <= burn_in < total_iterations:
        raise ValueError("MCMC_BURN_IN must be smaller than the stored iteration count")

    raw_samples = sampler.get_chain(discard=burn_in, flat=True)
    raw_log_prob = sampler.get_log_prob(discard=burn_in, flat=True)
    finite = np.isfinite(raw_log_prob) & np.all(np.isfinite(raw_samples), axis=1)
    samples = raw_samples[finite]
    if samples.size == 0:
        raise RuntimeError("No finite HG posterior samples remain after burn-in")

    percentiles = np.percentile(samples, [16, 50, 84], axis=0)
    median = percentiles[1]
    result_path = os.path.join(OUTPUT_DIR, f"mcmc_BestFit_results_DW_HG_{geometry_tag}.txt")
    with open(result_path, "w", encoding="utf-8") as stream:
        stream.write("Hourglass-poloidal plus original-axis toroidal DW fit\n")
        for index, name in enumerate(("log10_alpha_cm2", "ratio", "misalignment_deg")):
            stream.write(
                f"{name} = {median[index]:.8f} "
                f"(+{percentiles[2, index] - median[index]:.8f} "
                f"/ -{median[index] - percentiles[0, index]:.8f})\n"
            )
        stream.write(f"alpha_cm2 = {10.0 ** median[0]:.8e}\n")
        stream.write(f"hourglass_core_radius_au = {HG_CORE_RADIUS_AU:g}\n")
        stream.write(f"inclination_deg = {HG_INCLINATION_DEG:g}\n")
        stream.write(f"sky_rotation_deg = {HG_SKY_ROTATION_DEG:g}\n")

    chain_path = os.path.join(OUTPUT_DIR, f"mcmc_Sample_Chain_DW_HG_{geometry_tag}.txt")
    np.savetxt(
        chain_path,
        samples,
        fmt="%.8f",
        header="log10_alpha_cm2 ratio misalignment_deg",
    )
    print(f"Results saved to: {result_path}")
    print(f"Samples saved to: {chain_path}")


if __name__ == "__main__":
    main()
