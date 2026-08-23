"""Fast local polarization MCMC using the simplified in-memory RT model.

This is the local counterpart of ``server_mpi_aligned``.  It deliberately
keeps the same parameter priors, observation mask, axial-PA likelihood, sky
rotation, and beam convention, but replaces the external POLARIS subprocess
with :func:`package_Bfield_DensityWeight.compute_polarization_maps`.

The observer grid, density, temperature/Planck weights, and beam kernel are
prepared once per process.  Only magnetic geometry, Stokes emissivity/transfer,
and the unchanged likelihood are evaluated for every MCMC sample.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
from dataclasses import asdict, replace
from pathlib import Path
from typing import Optional, Sequence

import emcee
import numpy as np
from astropy.io import fits

import package_Bfield_DensityWeight as dw


PIXEL_SCALE_ARCSEC = 0.08
FWHM_MAJOR_ARCSEC = 0.888
FWHM_MINOR_ARCSEC = 0.645
BEAM_POSITION_ANGLE_DEG = -67.0397 + 90.0
SKY_ROTATION_DEG = 116.0

FIELD_MODEL = os.environ.get("FIELD_MODEL", "poloidal").strip().lower()
if FIELD_MODEL not in {"poloidal", "hourglass"}:
    raise ValueError("FIELD_MODEL must be 'poloidal' or 'hourglass'")

MODEL_SPECS = {
    "poloidal": {
        "ndim": 4,
        "param_names": ("torus_r", "ratio", "inclination", "q"),
    },
    "hourglass": {
        "ndim": 3,
        "param_names": ("log10_alpha_HG", "ratio", "inclination"),
    },
}

_BASE_CONFIG: Optional[dw.ModelConfig] = None
_PREPARED_CONTEXT: Optional[dw.PreparedPolarizationContext] = None
_OBSERVED_ANGLE: Optional[np.ndarray] = None
_SIGMA_ANGLE: Optional[np.ndarray] = None


def _beam_sigma_pixels(fwhm_arcsec: float) -> float:
    """Convert a Gaussian FWHM to sigma in native 0.08-arcsec pixels."""
    return (fwhm_arcsec / PIXEL_SCALE_ARCSEC) / (
        2.0 * np.sqrt(2.0 * np.log(2.0))
    )


def build_base_config(
    field_model: str = FIELD_MODEL,
    rt_mode: Optional[str] = None,
) -> dw.ModelConfig:
    """Return the fixed local forward-model configuration used by MCMC.

    Environment variables allow grid and RT selection without changing source:
    ``LOCAL_RT_MODE``, ``LOCAL_NX``, ``LOCAL_NY``, and ``LOCAL_N_LOS``.
    Grid resolution is never changed automatically as a speed shortcut.
    """
    model = field_model.strip().lower()
    if model not in MODEL_SPECS:
        raise ValueError("field_model must be 'poloidal' or 'hourglass'")
    mode = (rt_mode or os.environ.get("LOCAL_RT_MODE", "thin")).strip().lower()
    return dw.ModelConfig(
        quick_test=False,
        nx=int(os.environ.get("LOCAL_NX", "100")),
        ny=int(os.environ.get("LOCAL_NY", "100")),
        n_los=int(os.environ.get("LOCAL_N_LOS", "200")),
        map_half_size_au=1600.0,
        los_half_size_au=2000.0,
        polaris_center_sampling=True,
        magnetic_field_model=(
            "polaris_aligned" if model == "poloidal" else "hourglass_aligned"
        ),
        inclination_deg=74.0,
        radiative_transfer_mode=mode,
        observing_frequency_hz=None,
        observing_wavelength_m=1.0e-3,
        temperature_profile="power_law",
        temperature_reference_k=1000.0,
        temperature_reference_radius_au=1.0,
        temperature_power_law_index=-0.35,
        kappa_I_cm2_g=1.0,
        kappa_P_cm2_g=1.0,
        p0=0.15,
        f_align=1.0,
        postprocess_rotation_deg=SKY_ROTATION_DEG,
        postprocess_rotation_order=5,
        postprocess_resize_order=1,
        postprocess_sequence="rotate_beam_resize",
        postprocess_nx=100,
        postprocess_ny=100,
        beam_sigma_x_pixels=_beam_sigma_pixels(FWHM_MAJOR_ARCSEC),
        beam_sigma_y_pixels=_beam_sigma_pixels(FWHM_MINOR_ARCSEC),
        beam_position_angle_deg=BEAM_POSITION_ANGLE_DEG,
    )


def load_observations(observation_dir: str | os.PathLike[str]) -> tuple[np.ndarray, np.ndarray]:
    """Load the same 100x100 PA cutout, uncertainty, and central mask as before."""
    directory = Path(observation_dir)
    angle = np.mod(
        np.deg2rad(fits.getdata(directory / "HOPS-370_PA.fits")[0, 0, 100:200, 100:200]),
        np.pi,
    )
    polarized_intensity = fits.getdata(
        directory / "HOPS-370_PI.fits"
    )[0, 0, 100:200, 100:200]
    sigma_angle = 0.5 * 1.37e-4 / polarized_intensity

    yc, xc = np.asarray(angle.shape) // 2
    yy, xx = np.mgrid[: angle.shape[0], : angle.shape[1]]
    theta = np.deg2rad(-67.0397)
    major = 0.888 / PIXEL_SCALE_ARCSEC * 1.5
    minor = 0.645 / PIXEL_SCALE_ARCSEC * 1.5
    ellipse = (
        ((xx-xc)*np.cos(theta)+(yy-yc)*np.sin(theta))**2/(minor/2.0)**2
        + ((xx-xc)*np.sin(theta)-(yy-yc)*np.cos(theta))**2/(major/2.0)**2
    ) <= 1.0
    angle[ellipse] = np.nan
    return angle, sigma_angle


def inside_prior(params: Sequence[float], field_model: str = FIELD_MODEL) -> bool:
    """Use exactly the parameter bounds of the existing aligned fit."""
    values = np.asarray(params, dtype=float)
    model = field_model.strip().lower()
    if values.shape != (MODEL_SPECS[model]["ndim"],):
        return False
    if model == "poloidal":
        torus_r, ratio, inclination, q = values
        return bool(
            70.0 < torus_r < 500.0
            and 0.0 <= ratio <= 0.8
            and -90.0 < inclination < 90.0
            and 0.1 < q < 2.0
        )
    log10_alpha_hg, ratio, inclination = values
    return bool(
        -35.0 < log10_alpha_hg < -30.0
        and 0.0 <= ratio <= 0.8
        and 0.0 < inclination < 180.0
    )


def config_for_params(
    base_config: dw.ModelConfig,
    params: Sequence[float],
    field_model: str = FIELD_MODEL,
) -> dw.ModelConfig:
    """Insert only the sampled magnetic-field parameters into the fixed model."""
    model = field_model.strip().lower()
    if not inside_prior(params, model):
        raise ValueError("parameter vector is outside the configured prior")
    if model == "poloidal":
        torus_r, ratio, inclination, q = map(float, params)
        return replace(
            base_config,
            torus_r_distance=torus_r,
            ratio=ratio,
            field_inclination_deg=inclination,
            q=q,
        )
    log10_alpha_hg, ratio, inclination = map(float, params)
    return replace(
        base_config,
        hourglass_alpha_cm2=10.0**log10_alpha_hg,
        ratio=ratio,
        field_inclination_deg=inclination,
    )


def axial_pa_log_likelihood(
    model_pa: np.ndarray,
    model_I: np.ndarray,
    observed_angle: np.ndarray,
    sigma_angle: np.ndarray,
) -> float:
    """Evaluate the unchanged Gaussian likelihood for an axial PA residual."""
    if model_pa.shape != observed_angle.shape or model_I.shape != observed_angle.shape:
        raise ValueError("model and observed maps must have identical shapes")
    mask = (
        np.isfinite(observed_angle)
        & np.isfinite(model_pa)
        & np.isfinite(sigma_angle)
        & (sigma_angle > 0.0)
        & np.isfinite(model_I)
        & (model_I > 0.0)
    )
    if not np.any(mask):
        return -np.inf
    difference = (
        observed_angle[mask] - model_pa[mask] + np.pi/2.0
    ) % np.pi - np.pi/2.0
    return -0.5 * float(np.sum((difference / sigma_angle[mask])**2))


def evaluate_log_prob(
    params: Sequence[float],
    base_config: dw.ModelConfig,
    context: dw.PreparedPolarizationContext,
    observed_angle: np.ndarray,
    sigma_angle: np.ndarray,
    field_model: str = FIELD_MODEL,
) -> float:
    """Evaluate one in-memory local likelihood using a prepared context."""
    if not inside_prior(params, field_model):
        return -np.inf
    config = config_for_params(base_config, params, field_model)
    I, _, _, _, _, _, PA_B, _, _ = dw.compute_polarization_maps(
        config,
        prepared_context=context,
        verbose=False,
    )
    # The local package intentionally stores maps as (x, y), while FITS images
    # and the observational mask are (row=y, column=x).  This adapter transpose
    # preserves both conventions and is essential even for square 100x100 maps.
    return axial_pa_log_likelihood(
        PA_B.T,
        I.T,
        observed_angle,
        sigma_angle,
    )


def initialize_worker(
    base_config: dw.ModelConfig,
    observed_angle: np.ndarray,
    sigma_angle: np.ndarray,
) -> None:
    """Build immutable model data once in each long-lived MCMC worker."""
    global _BASE_CONFIG, _PREPARED_CONTEXT, _OBSERVED_ANGLE, _SIGMA_ANGLE
    _BASE_CONFIG = base_config
    _OBSERVED_ANGLE = np.asarray(observed_angle)
    _SIGMA_ANGLE = np.asarray(sigma_angle)
    if _PREPARED_CONTEXT is None:
        _PREPARED_CONTEXT = dw.prepare_polarization_context(base_config)


def log_prob(params: Sequence[float]) -> float:
    """emcee-compatible worker function; tasks serialize only the parameters."""
    if any(value is None for value in (
        _BASE_CONFIG, _PREPARED_CONTEXT, _OBSERVED_ANGLE, _SIGMA_ANGLE
    )):
        raise RuntimeError("initialize_worker() must be called before log_prob()")
    return evaluate_log_prob(
        params,
        _BASE_CONFIG,
        _PREPARED_CONTEXT,
        _OBSERVED_ANGLE,
        _SIGMA_ANGLE,
        FIELD_MODEL,
    )


def initial_positions(rng: np.random.Generator, nwalkers: int) -> np.ndarray:
    """Match the initial walker distributions of the existing fit."""
    if FIELD_MODEL == "poloidal":
        return np.column_stack([
            rng.uniform(71.0, 100.0, nwalkers),
            rng.uniform(0.0, 0.4, nwalkers),
            rng.uniform(-40.0, 10.0, nwalkers),
            rng.uniform(0.5, 1.5, nwalkers),
        ])
    return np.column_stack([
        rng.uniform(-33.5, -32.5, nwalkers),
        rng.uniform(0.0, 0.79, nwalkers),
        rng.uniform(20.0, 160.0, nwalkers),
    ])


def main() -> None:
    observation_dir = os.environ.get(
        "HOPS370_OBSERVATION_DIR",
        "/data/calvinlin/2025/Orion_Bfield/ALMA_Data/ImagingFile/HOPS-370/Pol_Map",
    )
    observed_angle, sigma_angle = load_observations(observation_dir)
    base_config = build_base_config()
    ndim = MODEL_SPECS[FIELD_MODEL]["ndim"]
    nwalkers = int(os.environ.get("MCMC_NWALKERS", "25"))
    nsteps = int(os.environ.get("MCMC_NSTEPS", "5000"))
    processes = int(os.environ.get("MCMC_PROCESSES", "1"))
    if nwalkers < 2*ndim:
        raise ValueError("MCMC_NWALKERS must be at least 2*ndim")
    if processes < 1:
        raise ValueError("MCMC_PROCESSES must be positive")

    output_dir = Path(os.environ.get("LOCAL_MCMC_OUTPUT_DIR", "Local_MCMC_Output"))
    output_dir.mkdir(parents=True, exist_ok=True)
    backend_path = output_dir / f"Backend_{FIELD_MODEL}_local.h5"
    backend = emcee.backends.HDFBackend(backend_path)
    resume = os.environ.get("RESUME_MCMC", "0") == "1"
    if resume:
        if backend.iteration == 0:
            raise RuntimeError("RESUME_MCMC=1 but backend is empty")
        initial_state = backend.get_last_sample()
    else:
        backend.reset(nwalkers, ndim)
        seed = int(os.environ.get("MCMC_SEED", "370"))
        initial_state = initial_positions(np.random.default_rng(seed), nwalkers)

    # Initialize the parent first.  With fork, workers inherit the large
    # read-only arrays through copy-on-write; with spawn, the initializer builds
    # one private context per long-lived worker rather than per likelihood.
    initialize_worker(base_config, observed_angle, sigma_angle)
    provenance = {
        "field_model": FIELD_MODEL,
        "parameter_names": MODEL_SPECS[FIELD_MODEL]["param_names"],
        "base_config": asdict(base_config),
        "observation_dir": str(observation_dir),
    }
    # No arrays are present in the standard base config used here.
    with (output_dir / f"config_{FIELD_MODEL}_local.json").open("w") as stream:
        json.dump(provenance, stream, indent=2)

    print(
        f"Local {FIELD_MODEL} MCMC: walkers={nwalkers}, steps={nsteps}, "
        f"processes={processes}, RT={base_config.radiative_transfer_mode}",
        flush=True,
    )
    pool = None
    try:
        if processes > 1:
            start_method = os.environ.get(
                "MCMC_START_METHOD", "fork" if os.name == "posix" else "spawn"
            )
            context = mp.get_context(start_method)
            pool = context.Pool(
                processes,
                initializer=initialize_worker,
                initargs=(base_config, observed_angle, sigma_angle),
            )
        sampler = emcee.EnsembleSampler(
            nwalkers,
            ndim,
            log_prob,
            backend=backend,
            pool=pool,
        )
        sampler.run_mcmc(initial_state, nsteps, progress=True)
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    burn_in = int(os.environ.get("MCMC_BURN_IN", "300"))
    if not 0 <= burn_in < sampler.iteration:
        raise ValueError("MCMC_BURN_IN must be smaller than stored iterations")
    samples = sampler.get_chain(discard=burn_in, flat=True)
    percentiles = np.percentile(samples, [16, 50, 84], axis=0)
    names = MODEL_SPECS[FIELD_MODEL]["param_names"]
    result_path = output_dir / f"mcmc_BestFit_results_{FIELD_MODEL}_local.txt"
    with result_path.open("w") as stream:
        stream.write(f"Local {FIELD_MODEL} polarization MCMC\n")
        stream.write(f"RT mode: {base_config.radiative_transfer_mode}\n")
        for index, name in enumerate(names):
            median = percentiles[1, index]
            stream.write(
                f"{name:<18s} = {median:.8f} "
                f"(+{percentiles[2,index]-median:.8f} / "
                f"-{median-percentiles[0,index]:.8f})\n"
            )
    np.savetxt(
        output_dir / f"mcmc_Sample_Chain_{FIELD_MODEL}_local.txt",
        samples,
        fmt="%.8e",
        header=" ".join(names),
    )
    print(f"Done. Results: {result_path}", flush=True)


if __name__ == "__main__":
    main()
