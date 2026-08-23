# ================================ # ================================
# This is the script to run MCMC fitting for the density weighting model.
# The fitting is based on the observed polarization angle (PA) map.
#
# This Misaligned version fits a model in which the toroidal and poloidal
# magnetic field axes are not aligned. The script solves the observer
# viewing azimuth from the projected field geometry and then compares the
# model B-field polarization angle map against observations.
#
# Model parameters:
# 1. torus_r : poloidal field-line curvature scale at r=r0
# 2. ratio : toroidal/poloidal field strength ratio
# 3. alpha : 3D misalignment angle between toroidal and poloidal axes
# 4. q : radial exponent of the poloidal curvature scale
#              R_pol(r) = torus_r * (r / r0)**q
# ================================ # ================================

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

from astropy.io import fits
from astropy.convolution import Gaussian2DKernel, convolve_fft
from scipy.ndimage import zoom, rotate
import numpy as np
import emcee
from pathlib import Path
from emcee.backends import HDFBackend
import package_Bfield_DensityWeight as dw

SCRIPT_DIR = Path(__file__).resolve().parent
PYTHON_FILE_DIR = SCRIPT_DIR.parent
OUTPUT_DIR = PYTHON_FILE_DIR / "Bfield_DensityWeight_Output"

# Simplified POLARIS thermal-dust transfer. Override these consistently for a
# run; the settings are encoded in the backend name to prevent unsafe resume.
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


def fold_pa_rad(a):
    """
    Fold axial angle (period pi) into [0, pi/2].
    a : radians
    """
    a = np.mod(a, np.pi)
    return np.pi/2 - np.abs(a - np.pi/2)


# 你原本的 beam kernel
pixel_scale = 0.08
fwhm_major = 0.888
fwhm_minor = 0.645
sigma_major = (fwhm_major/pixel_scale)/(2*(2*np.log(2))**0.5)
sigma_minor = (fwhm_minor/pixel_scale)/(2*(2*np.log(2))**0.5)
beam_kernel = Gaussian2DKernel(x_stddev=sigma_major,
                               y_stddev=sigma_minor,
                               theta=np.deg2rad(-67.0397+90))

def rotate_polarization(Q, U, rotation_deg):
    Qs = rotate(Q, rotation_deg, reshape=False, order=5, mode='nearest')
    Us = rotate(U, rotation_deg, reshape=False, order=5, mode='nearest')
    rad = np.deg2rad(rotation_deg)
    Qr = Qs*np.cos(2*rad) + Us*np.sin(2*rad)
    Ur = -Qs*np.sin(2*rad) + Us*np.cos(2*rad)
    return Qr, Ur


# ------------------------------------------------------------
# Observational geometry constraints
#
# BETA_OBS_DEG :
#     Observed projected angle (deg) between the toroidal axis
#     and the projected poloidal axis on the plane of the sky.
#     [Basically the angle difference between rotational and JCMT axis]
#
# GAMMA_OBS_DEG :
#     Inclination of the system (deg), measured from +z toward the xy-plane.
#       0 deg  = LOS parallel to +z
#      90 deg  = LOS in the xy-plane
#
# BETA_SIGN :
#     Sign of the observed projected angle.
#     +1 : projected poloidal axis is counterclockwise from the toroidal axis.
#     -1 : projected poloidal axis is clockwise from the toroidal axis.
# ------------------------------------------------------------
BETA_OBS_DEG = 44.0 #Angle difference between the rotational axis and JCMT B-field axis
GAMMA_OBS_DEG = 74.0 #From John Tobin's paper
BETA_SIGN = +1

# Toroidal handedness used by the Kawas-style magnetic-field model.
#   TOR_SIGN=+1 -> anti_rotate=False
#   TOR_SIGN=-1 -> anti_rotate=True
TOR_SIGN = int(os.environ.get("TOR_SIGN", "1"))
if TOR_SIGN not in (-1, +1):
    raise ValueError("TOR_SIGN must be +1 or -1")
TOR_SIGN_LABEL = "torPlus1" if TOR_SIGN == +1 else "torMinus1"
BETA_SIGN_LABEL = "betaPlus" if BETA_SIGN == +1 else "betaMinus"

# Run two independent jobs by setting this environment variable:
#   PHI_SOLUTION_INDEX=0 python py_MCMC_DW.py
#   PHI_SOLUTION_INDEX=1 python py_MCMC_DW.py
#
# If the requested solution index is absent, reject that model instead of
# silently switching to a different physical branch.
PHI_SOLUTION_INDEX = int(os.environ.get("PHI_SOLUTION_INDEX", "1"))
PHI_JOB_LABEL = f"phi{PHI_SOLUTION_INDEX}"


def unit(v):
    v = np.asarray(v, dtype=float)
    norm = np.linalg.norm(v)
    if norm == 0:
        raise ValueError("Zero vector cannot be normalized.")
    return v / norm


def los_vector_zdown(gamma_deg, phi_deg):
    gamma = np.deg2rad(gamma_deg)
    phi = np.deg2rad(phi_deg)

    return np.array([
        np.sin(gamma) * np.cos(phi),
        np.sin(gamma) * np.sin(phi),
        np.cos(gamma)
    ])


def dw_angles_from_physical_phi(gamma_deg, physical_phi_deg):
    """Convert standard LOS polar/azimuth angles to DW local-z viewing.

    ``physical_phi`` is measured from +x toward +y. In the DW package,
    viewing=0 has
    the model-frame LOS projection along -y because inclination first moves
    model +z toward +y_sky.  Therefore DW viewing is phi + 90 degrees.
    """
    dw_viewing_angle_deg = (float(physical_phi_deg) + 90.0) % 360.0
    return float(gamma_deg), dw_viewing_angle_deg


def field_vectors_from_alpha(alpha_deg):
    """Return axes for a positive poloidal tilt from +z toward +y."""
    alpha = np.deg2rad(alpha_deg)

    v1 = np.array([0.0, 0.0, 1.0])
    v2 = np.array([0.0, np.sin(alpha), np.cos(alpha)])

    return v1, v2


def project_to_sky(v, n):
    n = unit(n)
    p = v - np.dot(v, n) * n
    norm = np.linalg.norm(p)

    if norm < 1e-14:
        return None

    return p / norm


def signed_projected_angle_deg(v1, v2, n):
    n = unit(n)

    p1 = project_to_sky(v1, n)
    p2 = project_to_sky(v2, n)

    if p1 is None or p2 is None:
        return None

    cosang = np.clip(np.dot(p1, p2), -1.0, 1.0)
    sinang = np.dot(n, np.cross(p1, p2))

    return np.rad2deg(np.arctan2(sinang, cosang))


def solve_phi_from_alpha_beta_gamma_zdown(alpha_deg, beta_deg, gamma_deg):
    """Solve azimuth for the y-z-plane misalignment used by the DW field.

    The analytic quadratic is expressed in an x-z-tilt reference frame.  The
    actual +z-to-+y tilt is that geometry rotated +90 degrees about +z, so the
    returned model-frame azimuths require the same +90-degree shift.
    """
    alpha = np.deg2rad(alpha_deg)
    beta = np.deg2rad(beta_deg)
    gamma = np.deg2rad(gamma_deg)

    a = (np.sin(alpha)**2) * (
        (np.cos(beta)**2) * (np.sin(gamma)**2) + (np.cos(gamma)**2)
    )
    b = (
        -2.0 * np.sin(alpha) * np.cos(alpha)
        * np.sin(gamma) * np.cos(gamma) * (np.sin(beta)**2)
    )
    c = (
        (np.cos(alpha)**2) * (
            (np.sin(gamma)**2) + (np.cos(beta)**2) * (np.cos(gamma)**2)
        )
        - (np.cos(beta)**2)
    )

    eps = 1e-14
    cosphi_candidates = []

    if abs(a) < eps:
        if abs(b) < eps:
            return []
        cosphi_candidates.append(-c / b)
    else:
        disc = b*b - 4*a*c
        if disc < -1e-12:
            return []
        disc = max(0.0, disc)
        sqrt_disc = np.sqrt(disc)
        cosphi_candidates.append((-b + sqrt_disc) / (2*a))
        cosphi_candidates.append((-b - sqrt_disc) / (2*a))

    phi_solutions = []
    for x in cosphi_candidates:
        if not np.isfinite(x):
            continue
        if x < -1.0 - 1e-10 or x > 1.0 + 1e-10:
            continue

        x = float(np.clip(x, -1.0, 1.0))
        phi0 = np.arccos(x)
        phi_solutions.append(phi0)
        phi_solutions.append((2*np.pi - phi0) % (2*np.pi))

    phi_solutions = np.array(sorted(phi_solutions))
    uniq = []

    for p in phi_solutions:
        if not uniq:
            uniq.append(float(p))
            continue

        d = abs(((p - uniq[-1] + np.pi) % (2*np.pi)) - np.pi)
        if d > 1e-10:
            uniq.append(float(p))

    phi_xz_deg = [(np.rad2deg(p) % 360.0) for p in uniq]
    return sorted([((phi_deg + 90.0) % 360.0) for phi_deg in phi_xz_deg])


def solve_phi_with_observed_orientation(alpha_deg, beta_deg, gamma_deg,
                                        beta_sign=+1, angle_tol_deg=1e-8):
    """Return phi solutions matching the signed *axial* projected angle.

    Polarization and magnetic-field position angles have period 180 degrees:
    an angle and that angle plus 180 degrees describe the same sky-plane
    axis.  The comparison must therefore be wrapped to [-90, 90), not to
    [-180, 180) as it would be for directed vectors.
    """
    v1, v2 = field_vectors_from_alpha(alpha_deg)
    phi_candidates = solve_phi_from_alpha_beta_gamma_zdown(
        alpha_deg=alpha_deg,
        beta_deg=beta_deg,
        gamma_deg=gamma_deg,
    )
    target_signed_beta = beta_sign * abs(beta_deg)
    accepted = []

    for phi_deg in phi_candidates:
        n = los_vector_zdown(gamma_deg, phi_deg)
        beta_signed = signed_projected_angle_deg(v1, v2, n)

        if beta_signed is None:
            continue

        diff = ((beta_signed - target_signed_beta + 90.0) % 180.0) - 90.0
        if abs(diff) <= angle_tol_deg:
            accepted.append(float(phi_deg) % 360.0)

    return sorted(accepted)


def select_physical_phi_branch(phi_solutions, branch_index):
    """Select a fixed physical branch without relying on list position.

    Branch 0 is the half-plane 0 <= phi < 180 degrees.  Branch 1 is the
    half-plane 180 <= phi < 360 degrees.  If the requested branch disappears
    at a projection singularity, return None instead of switching branches.
    """
    if branch_index == 0:
        candidates = [phi for phi in phi_solutions if 0.0 <= phi < 180.0]
    elif branch_index == 1:
        candidates = [phi for phi in phi_solutions if 180.0 <= phi < 360.0]
    else:
        raise ValueError("PHI_SOLUTION_INDEX must be 0 or 1")

    if len(candidates) != 1:
        return None

    return candidates[0]


def run_DW(torus_r, ratio, alpha, q, dw_inclination_deg,
           dw_viewing_angle_deg, keep=False):
    """
    Run the density-weighted polarization model entirely in memory.

    ``dw_inclination_deg`` and ``dw_viewing_angle_deg`` are already converted
    to the package convention by the caller. ``keep`` remains only for
    backward call compatibility; no temporary files are created.

    Inputs:
        torus_r (float) : poloidal field-line curvature scale at r=r0
        ratio (float) : toroidal/poloidal field strength ratio
        alpha (deg) : 3D poloidal/toroidal misalignment angle
        q : radial exponent in R_pol(r) = torus_r * (r/r0)**q
        dw_inclination_deg (deg) : DW inclination parameter
        dw_viewing_angle_deg (deg) : DW local-z viewing parameter
    Returns:
        I, Q, U : simulated local Stokes maps
    """

    config = dw.ModelConfig(
        quick_test=False,
        nx=100, ny=100, n_los=200,
        polaris_center_sampling=True,

        torus_r_distance = float(torus_r),
        ratio = float(ratio),
        misalignment_angle_deg = float(alpha),
        q = float(q),

        magnetic_reference_radius_au = 70.0,
        map_half_size_au = 1600.0, # Full width 3200 au: 100x100 at 32 au/pixel
        los_half_size_au = 2000.0,
        density_model = "ulrich",
        density_inner_radius_au = 0.1,
        density_outer_radius_au = 2000.0,
        density_stellar_mass_msun = 2.5,
        density_infall_rate_msun_per_year = 3.2e-5,
        density_centrifugal_radius_au = 61.9,
        density_cavity_enabled = True,
        density_cavity_factor = 0.33,
        density_cavity_xi = 1.12,

        radiative_transfer_mode = DW_RT_MODE,
        observing_frequency_hz = DW_FREQUENCY_HZ,
        observing_wavelength_m = DW_WAVELENGTH_M,
        dust_temperature_k = DW_DUST_TEMPERATURE_K,
        temperature_profile = DW_TEMPERATURE_PROFILE,
        temperature_reference_k = DW_TEMPERATURE_T0_K,
        temperature_reference_radius_au = DW_TEMPERATURE_R0_AU,
        temperature_power_law_index = DW_TEMPERATURE_Q,
        kappa_I_cm2_g = DW_KAPPA_I_CM2_G,
        kappa_P_cm2_g = DW_KAPPA_P_CM2_G,
        kappa_ext_cm2_g = DW_KAPPA_EXT_CM2_G,
        p0 = DW_P0,
        f_align = DW_F_ALIGN,

        # Density and magnetic-field viewing geometry are intentionally
        # independent.  HOPS-370's envelope/rotation axis has i=74 deg.
        density_inclination_deg = None,#74.0,
        density_position_angle_deg = None,#0.0,
        density_viewing_angle_deg = None,#0.0,
        plot_half_size_au = 1600.0,

        inclination_deg = float(dw_inclination_deg),
        # position_angle_deg = -20,
        viewing_angle_deg = float(dw_viewing_angle_deg),

        anti_rotate = (TOR_SIGN == -1),
        output_dir = str(OUTPUT_DIR)
    )

    # The package prints several diagnostics for interactive runs.  During
    # MCMC this function is evaluated thousands of times, so suppress those
    # messages and leave the emcee/tqdm progress bar readable.
    results = dw.compute_polarization_maps(config, verbose=False)
    I = results[0].T
    Q = results[1].T
    U = results[2].T

    return I, Q, U


obs_path = '/Users/shang-jing/Documents/2025 Project/Orion_Bfield/HOPS-370_PA.fits'
obs_angle = fits.getdata(obs_path)[0, 0, 100:200, 100:200]

obs_angle = np.deg2rad(obs_angle)
obs_angle = np.mod(obs_angle, np.pi)
# obs_angle = fold_pa_rad(obs_angle)

obs_path = '/Users/shang-jing/Documents/2025 Project/Orion_Bfield/HOPS-370_PI.fits'
obs_PI = fits.getdata(obs_path)[0, 0, 100:200, 100:200]

obs_path = '/Users/shang-jing/Documents/2025 Project/Orion_Bfield/HOPS-370_I.fits'
obs_I = fits.getdata(obs_path)[0, 0, 100:200, 100:200]

rms = 7e-4
sigma_QU = 1.37e-4
# Define uncertainties in polarization angle measurements (radians)
sigma_angle = 0.5 *sigma_QU / obs_PI
# sigma_angle = np.deg2rad(sigma_angle)

##
## Here is to mask the central region that might because of scattering
##
yc, xc = np.array(obs_angle.shape) // 2
beam_major_pix = 0.888 / 0.08 *1.5  # ~11.1 px *1.5
beam_minor_pix = 0.645 / 0.08  *1.5 # ~8.1 px *1.5
# Create elliptical mask
yy, xx = np.mgrid[0:obs_angle.shape[0], 0:obs_angle.shape[1]]
ellipse_mask = (((xx - xc) * np.cos(np.deg2rad(-67.0397)) + (yy - yc) * np.sin(np.deg2rad(-67.0397)))**2 / (beam_minor_pix / 2)**2 +
                ((xx - xc) * np.sin(np.deg2rad(-67.0397)) - (yy - yc) * np.cos(np.deg2rad(-67.0397)))**2 / (beam_major_pix / 2)**2) <= 1

# Set obs_angle to 0 where the mask is True
obs_angle[ellipse_mask] = np.nan


# Define log-probability function for MCMC
# This function evaluates how well the synthetic model matches observed data based on polarization angles
def log_prob(params, pol_angle_obs=obs_angle, sigma_angle=sigma_angle):
    torus_r, ratio, alpha, q = params

    # Define parameter bounds; parameters outside these bounds have zero probability
    if not (70 < torus_r < 850):
        return -np.inf
    if not (0.0 <= ratio <= 0.8):
        return -np.inf
    if not (0 < alpha < 180):
        return -np.inf
    if not (0.1 < q < 2):
        return -np.inf

    phi_solutions = solve_phi_with_observed_orientation(
        alpha_deg=alpha,
        beta_deg=BETA_OBS_DEG,
        gamma_deg=GAMMA_OBS_DEG,
        beta_sign=BETA_SIGN,
    )

    physical_phi = select_physical_phi_branch(
        phi_solutions,
        PHI_SOLUTION_INDEX,
    )
    if physical_phi is None:
        return -np.inf
    dw_inclination_deg, dw_viewing_angle_deg = dw_angles_from_physical_phi(
        GAMMA_OBS_DEG,
        physical_phi,
    )

    model_I, model_Q, model_U = run_DW(
        torus_r, ratio, alpha, q,
        dw_inclination_deg, dw_viewing_angle_deg,
    )
    # Match the audited POLARIS fitting pipeline: rotate(order=5), beam, resize(order=1).
    Q_rot, U_rot = rotate_polarization(model_Q, model_U, -20) # -20 deg is the position angle of the disk (in python coordinate system)
    I_rot = rotate(model_I, -20, reshape=False, order=5, mode='nearest')
    I_conv = convolve_fft(I_rot, beam_kernel)
    Q_conv = convolve_fft(Q_rot, beam_kernel)
    U_conv = convolve_fft(U_rot, beam_kernel)
    zoom_factor = np.array(obs_angle.shape) / np.array(Q_conv.shape).astype(float)
    I_zoom = zoom(I_conv, zoom=zoom_factor, order=1)
    Q_zoom = zoom(Q_conv, zoom=zoom_factor, order=1)
    U_zoom = zoom(U_conv, zoom=zoom_factor, order=1)
    P_zoom = np.sqrt(Q_zoom**2 + U_zoom**2)
    # valid_mask_zoom = P_zoom > P_threshold  # Optionally re-threshold here

    model_pa_resized = np.rad2deg(0.5 * np.arctan2(U_zoom, Q_zoom))
    # model_pa_resized = np.where(valid_mask_zoom, model_pa_resized, np.nan)
    model_pa_resized = np.mod(model_pa_resized + 90, 180)  # B-field angle
    model_pa_resized = np.deg2rad(model_pa_resized)
    mask = (np.isfinite(pol_angle_obs) & np.isfinite(model_pa_resized)
            & np.isfinite(sigma_angle) & (sigma_angle > 0)
            & np.isfinite(I_zoom) & (I_zoom > 0))
    model_pa_resized = np.where(np.isnan(pol_angle_obs), np.nan, model_pa_resized)
    # model_pa_resized = fold_pa_rad(model_pa_resized)
    # Compute angular difference (observed vs. model), wrapping angles to [-pi, pi]
    # π 週期的角差：回傳區間 [-π/2, π/2)
    def diff_axial(a, b):
        d = a - b
        return (d + np.pi/2) % np.pi - np.pi/2
        # 等價寫法： return 0.5*np.arctan2(np.sin(2*d), np.cos(2*d))
    angle_diff = diff_axial(pol_angle_obs[mask], model_pa_resized[mask])

    # Calculate chi-square statistic based on polarization angle difference
    chi2 = np.sum((angle_diff)**2 / sigma_angle[mask]**2)
    # chi2 = np.sum((angle_diff)**2)

    # Return log-likelihood
    return -0.5 * chi2

def main():
    """Run the MCMC driver safely with macOS multiprocessing."""
    from multiprocessing import get_context

    ndim = 4
    nwalkers = 50
    nsteps = 2500
    n_processes = int(os.environ.get("MCMC_PROCESSES", "6"))
    if n_processes < 1:
        raise ValueError("MCMC_PROCESSES must be at least 1")

    initial_pos = np.column_stack([
        np.random.uniform(71, 100, nwalkers),
        np.random.uniform(0, 0.79, nwalkers),
        np.random.uniform(45, 130, nwalkers),
        np.random.uniform(0.5, 3, nwalkers),
    ])

    output_dir = str(OUTPUT_DIR)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    # Encode every discrete geometry choice in the filename so incompatible
    # chains can never be resumed accidentally.
    geometry_tag = (
        f"ulrich_{DW_RT_TAG}_{BETA_SIGN_LABEL}_{PHI_JOB_LABEL}_{TOR_SIGN_LABEL}"
    )
    backend_path = os.path.join(
        output_dir, f"Backend_DW_misaligned_{geometry_tag}.h5"
    )
    backend = HDFBackend(backend_path)

    resume_mcmc = os.environ.get("RESUME_MCMC", "0") == "1"
    if resume_mcmc:
        if backend.iteration == 0:
            raise RuntimeError(
                "RESUME_MCMC=1 but the geometry-tagged backend is empty"
            )
        mcmc_initial_state = backend.get_last_sample()
    else:
        backend.reset(nwalkers, ndim)
        mcmc_initial_state = initial_pos

    print("====================================")
    print(f"Running MCMC for polarization angle fitting ({PHI_JOB_LABEL})...")
    print(f"BETA_SIGN={BETA_SIGN:+d}, TOR_SIGN={TOR_SIGN:+d}")
    print(f"macOS multiprocessing: spawn, processes={n_processes}")
    print(f"Backend: {backend_path}")
    print("====================================")

    try:
        import tqdm  # noqa: F401
        show_progress = os.environ.get("MCMC_PROGRESS", "1") == "1"
    except ImportError:
        show_progress = False
        print("tqdm is not installed; continuing without a progress bar.")

    ctx = get_context("spawn")
    with ctx.Pool(processes=n_processes) as pool:
        sampler = emcee.EnsembleSampler(
            nwalkers=nwalkers,
            ndim=ndim,
            log_prob_fn=log_prob,
            backend=backend,
            pool=pool,
        )
        sampler.run_mcmc(
            initial_state=mcmc_initial_state,
            nsteps=nsteps,
            progress=show_progress,
        )

    total_iterations = sampler.iteration
    default_burn_in = min(800, total_iterations // 10)
    burn_in = int(os.environ.get("MCMC_BURN_IN", str(default_burn_in)))
    if not 0 <= burn_in < total_iterations:
        raise ValueError(
            f"MCMC_BURN_IN must satisfy 0 <= burn-in < {total_iterations}; "
            f"received {burn_in}"
        )
    print(f"Using burn-in={burn_in} from {total_iterations} stored steps.")
    raw_samples = sampler.get_chain(discard=burn_in, flat=True)
    raw_log_prob = sampler.get_log_prob(discard=burn_in, flat=True)
    valid_posterior = np.isfinite(raw_log_prob) & np.all(
        np.isfinite(raw_samples), axis=1
    )
    samples = raw_samples[valid_posterior]
    n_rejected = int(raw_samples.shape[0] - samples.shape[0])
    print(
        f"Posterior filtering: kept {samples.shape[0]} finite samples; "
        f"removed {n_rejected} samples with non-finite parameters/log-probability."
    )
    if samples.size == 0:
        raise RuntimeError(
            "No finite posterior samples remain after burn-in. Check the "
            "likelihood, priors, initial walkers, or reduce MCMC_BURN_IN."
        )
    percentiles = np.percentile(samples, [16, 50, 84], axis=0)
    param_names = ["torus_r", "ratio", "alpha", "q"]
    median = percentiles[1]
    lower = median - percentiles[0]
    upper = percentiles[2] - median

    output_file = os.path.join(
        output_dir, f"mcmc_BestFit_results_DW_misaligned_{geometry_tag}.txt"
    )
    with open(output_file, "w") as f:
        f.write("-----------------------------------------------------\n")
        f.write("MCMC Fitting Results for POLARIS Polarization Model\n")
        f.write("torus_r = poloidal curvature scale R_pol(r0), not a toroidal-region radius\n")
        f.write("q = radial exponent in R_pol(r) = torus_r * (r/r0)^q\n")
        f.write("-----------------------------------------------------\n")
        for i, name in enumerate(param_names):
            f.write(
                f"{name:12s} = {median[i]:.8f} "
                f"(+{upper[i]:.8f} / -{lower[i]:.8f})\n"
            )

    samples_output_file = os.path.join(
        output_dir, f"mcmc_Sample_Chain_DW_misaligned_{geometry_tag}.txt"
    )
    np.savetxt(
        samples_output_file,
        samples,
        fmt="%.6f",
        header="torus_r   ratio   alpha   q",
    )
    print(f"Results saved to: {output_file}")
    print(f"Samples saved to: {samples_output_file}")


if __name__ == "__main__":
    main()
