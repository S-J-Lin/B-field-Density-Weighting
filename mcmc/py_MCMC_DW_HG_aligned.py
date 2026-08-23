"""Aligned hourglass+poloidal/toroidal density-weighted MCMC fit.

Fit parameters: log10(alpha_HG/cm^-2), toroidal/poloidal ratio, and the
inclination of their shared +z axis.  The shared axis tilts in the model y-z
plane.  There is no misalignment angle and no physical-phi branch.
"""

import os
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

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


SCRIPT_DIR = Path(__file__).resolve().parent
PYTHON_FILE_DIR = SCRIPT_DIR.parent
OBSERVATION_DIR = Path("/Users/shang-jing/Documents/2025 Project/Orion_Bfield")
OUTPUT_DIR = PYTHON_FILE_DIR / "Bfield_DensityWeight_Output"
PIXEL_SCALE_ARCSEC = 0.08
SKY_ROTATION_DEG = float(os.environ.get("DW_SKY_ROTATION_DEG", "116.0"))
OBSERVER_INCLINATION_DEG = float(os.environ.get("DW_OBSERVER_INCLINATION_DEG", "74.0"))
HG_CORE_RADIUS_AU = float(os.environ.get("HG_CORE_RADIUS_AU", "9282.0"))
LOG10_ALPHA_MIN, LOG10_ALPHA_MAX = -35.0, -30.0

TOR_SIGN = int(os.environ.get("TOR_SIGN", "1"))
if TOR_SIGN not in (-1, 1):
    raise ValueError("TOR_SIGN must be +1 or -1")
TOR_SIGN_LABEL = "torPlus1" if TOR_SIGN == 1 else "torMinus1"

sigma_major = (0.888 / PIXEL_SCALE_ARCSEC) / (2.0 * np.sqrt(2.0 * np.log(2.0)))
sigma_minor = (0.645 / PIXEL_SCALE_ARCSEC) / (2.0 * np.sqrt(2.0 * np.log(2.0)))
BEAM_KERNEL = Gaussian2DKernel(
    x_stddev=sigma_major,
    y_stddev=sigma_minor,
    theta=np.deg2rad(-67.0397 + 90.0),
)


def rotate_polarization(Q, U, rotation_deg):
    Qs = rotate(Q, rotation_deg, reshape=False, order=5, mode="nearest")
    Us = rotate(U, rotation_deg, reshape=False, order=5, mode="nearest")
    angle = np.deg2rad(rotation_deg)
    return (
        Qs * np.cos(2.0 * angle) + Us * np.sin(2.0 * angle),
        -Qs * np.sin(2.0 * angle) + Us * np.cos(2.0 * angle),
    )


def axial_difference_rad(a, b):
    return (a - b + np.pi / 2.0) % np.pi - np.pi / 2.0


def load_observations():
    angle = fits.getdata(OBSERVATION_DIR / "HOPS-370_PA.fits")[0, 0, 100:200, 100:200]
    polarized_intensity = fits.getdata(OBSERVATION_DIR / "HOPS-370_PI.fits")[0, 0, 100:200, 100:200]
    angle = np.mod(np.deg2rad(angle), np.pi)
    uncertainty = 0.5 * 1.37e-4 / polarized_intensity
    yc, xc = np.array(angle.shape) // 2
    yy, xx = np.mgrid[0:angle.shape[0], 0:angle.shape[1]]
    mask_angle = np.deg2rad(-67.0397)
    major = 0.888 / PIXEL_SCALE_ARCSEC * 1.5
    minor = 0.645 / PIXEL_SCALE_ARCSEC * 1.5
    central_mask = (
        ((xx-xc)*np.cos(mask_angle)+(yy-yc)*np.sin(mask_angle))**2/(minor/2.0)**2
        + ((xx-xc)*np.sin(mask_angle)-(yy-yc)*np.cos(mask_angle))**2/(major/2.0)**2
        <= 1.0
    )
    angle[central_mask] = np.nan
    return angle, uncertainty


OBS_ANGLE, SIGMA_ANGLE = load_observations()
_PREPARED_CONTEXT = None


def build_model_config(log10_alpha_cm2=-33.0, ratio=0.0, inclination_deg=74.0):
    """Build the unchanged aligned-hourglass forward-model configuration."""
    return dw.ModelConfig(
        quick_test=False,
        nx=100, ny=100, n_los=200,
        polaris_center_sampling=True,
        magnetic_field_model="hourglass_aligned",
        hourglass_alpha_cm2=10.0 ** float(log10_alpha_cm2),
        hourglass_core_radius_au=HG_CORE_RADIUS_AU,
        ratio=float(ratio),
        misalignment_angle_deg=0.0,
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
        density_inclination_deg=None,#OBSERVER_INCLINATION_DEG,
        density_position_angle_deg=None,#0.0,
        density_viewing_angle_deg=None,#0.0,
        plot_half_size_au=1600.0,
        field_inclination_deg=float(inclination_deg),
        inclination_deg=OBSERVER_INCLINATION_DEG,
        position_angle_deg=0.0,
        viewing_angle_deg=0.0,
    )


def prepare_worker_context():
    """Prepare fixed grid, density, and thermal weights once per spawn worker."""
    global _PREPARED_CONTEXT
    if _PREPARED_CONTEXT is None:
        _PREPARED_CONTEXT = dw.prepare_polarization_context(build_model_config())


def run_DW_hourglass_aligned(log10_alpha_cm2, ratio, inclination_deg):
    """Return display-oriented (y,x) Stokes arrays for the aligned model."""
    config = build_model_config(log10_alpha_cm2, ratio, inclination_deg)
    results = dw.compute_polarization_maps(
        config,
        prepared_context=_PREPARED_CONTEXT,
        verbose=False,
    )
    I, Q, U = results[:3]
    assert I.shape == Q.shape == U.shape == (100, 100)
    return I.T, Q.T, U.T


def log_prob(params, observed_angle=OBS_ANGLE, sigma_angle=SIGMA_ANGLE):
    log10_alpha_cm2, ratio, inclination_deg = params
    if not LOG10_ALPHA_MIN < log10_alpha_cm2 < LOG10_ALPHA_MAX:
        return -np.inf
    if not 0.0 <= ratio <= 0.8:
        return -np.inf
    if not 0.0 < inclination_deg < 180.0:
        return -np.inf

    model_I, model_Q, model_U = run_DW_hourglass_aligned(*params)
    Q_rot, U_rot = rotate_polarization(model_Q, model_U, SKY_ROTATION_DEG)
    I_rot = rotate(model_I, SKY_ROTATION_DEG, reshape=False, order=5, mode="nearest")
    I_conv = convolve_fft(I_rot, BEAM_KERNEL)
    Q_conv = convolve_fft(Q_rot, BEAM_KERNEL)
    U_conv = convolve_fft(U_rot, BEAM_KERNEL)
    factor = np.array(observed_angle.shape) / np.array(Q_conv.shape, dtype=float)
    if not np.allclose(factor, 1.0):
        I_conv = zoom(I_conv, factor, order=1)
        Q_conv = zoom(Q_conv, factor, order=1)
        U_conv = zoom(U_conv, factor, order=1)
    model_pa = np.mod(0.5 * np.arctan2(U_conv, Q_conv) + np.pi/2.0, np.pi)
    valid = (np.isfinite(observed_angle) & np.isfinite(model_pa)
             & np.isfinite(sigma_angle) & (sigma_angle > 0.0)
             & np.isfinite(I_conv) & (I_conv > 0.0))
    if not np.any(valid):
        return -np.inf
    difference = axial_difference_rad(observed_angle[valid], model_pa[valid])
    chi2 = np.sum((difference / sigma_angle[valid])**2)
    return -0.5 * chi2 if np.isfinite(chi2) else -np.inf


def main():
    ndim = 3
    nwalkers = int(os.environ.get("MCMC_WALKERS", "40"))
    nsteps = int(os.environ.get("MCMC_STEPS", "2500"))
    n_processes = int(os.environ.get("MCMC_PROCESSES", "6"))
    if nwalkers < 2*ndim or nsteps < 1 or n_processes < 1:
        raise ValueError("Require walkers >= 2*ndim, steps >= 1, and processes >= 1")
    initial_state = np.column_stack([
        np.random.uniform(-33.5, -32.5, nwalkers),
        np.random.uniform(0.0, 0.79, nwalkers),
        np.random.uniform(20.0, 160.0, nwalkers),
    ])
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"ulrich_{DW_RT_TAG}_{TOR_SIGN_LABEL}_skyrot{SKY_ROTATION_DEG:g}_obsi{OBSERVER_INCLINATION_DEG:g}_core{HG_CORE_RADIUS_AU:g}au".replace("-", "m").replace(".", "p")
    backend_path = OUTPUT_DIR / f"Backend_DW_HG_aligned_{tag}.h5"
    backend = HDFBackend(str(backend_path))
    resume = os.environ.get("RESUME_MCMC", "0") == "1"
    if resume:
        if backend.iteration == 0:
            raise RuntimeError("RESUME_MCMC=1 but the aligned-HG backend is empty")
        initial_state = backend.get_last_sample()
    else:
        backend.reset(nwalkers, ndim)
    print("Aligned hourglass DW fit: log10_alpha_cm2, ratio, field_inclination_deg")
    print("The fitted inclination tilts the field; observer inclination is fixed separately.")
    print(f"observer inclination={OBSERVER_INCLINATION_DEG:g}°")
    print(f"TOR_SIGN={TOR_SIGN:+d}, sky rotation={SKY_ROTATION_DEG:g}, backend={backend_path}")
    with get_context("spawn").Pool(
        n_processes,
        initializer=prepare_worker_context,
    ) as pool:
        sampler = emcee.EnsembleSampler(nwalkers, ndim, log_prob,
                                        backend=backend, pool=pool)
        sampler.run_mcmc(initial_state, nsteps, progress=True)
    burn = int(os.environ.get("MCMC_BURN_IN", str(min(800, sampler.iteration//10))))
    if not 0 <= burn < sampler.iteration:
        raise ValueError("MCMC_BURN_IN must be below the stored iteration count")
    samples = sampler.get_chain(discard=burn, flat=True)
    probabilities = sampler.get_log_prob(discard=burn, flat=True)
    samples = samples[np.isfinite(probabilities) & np.all(np.isfinite(samples), axis=1)]
    if samples.size == 0:
        raise RuntimeError("No finite posterior samples remain")
    p = np.percentile(samples, [16, 50, 84], axis=0)
    result_path = OUTPUT_DIR / f"mcmc_BestFit_results_DW_HG_aligned_{tag}.txt"
    with result_path.open("w", encoding="utf-8") as stream:
        stream.write("Aligned hourglass+poloidal/toroidal DW fit\n")
        for index, name in enumerate(("log10_alpha_cm2", "ratio", "field_inclination_deg")):
            stream.write(f"{name} = {p[1,index]:.8f} (+{p[2,index]-p[1,index]:.8f} / -{p[1,index]-p[0,index]:.8f})\n")
        stream.write(f"alpha_cm2 = {10.0**p[1,0]:.8e}\n")
    np.savetxt(OUTPUT_DIR / f"mcmc_Sample_Chain_DW_HG_aligned_{tag}.txt", samples,
               header="log10_alpha_cm2 ratio field_inclination_deg")
    print(f"Results saved to {result_path}")


if __name__ == "__main__":
    main()
