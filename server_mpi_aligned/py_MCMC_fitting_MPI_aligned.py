"""Run aligned poloidal or hourglass POLARIS MCMC with schwimmbad MPIPool."""

from __future__ import annotations

import os

import emcee
import numpy as np
from astropy.io import fits
from emcee.backends import HDFBackend
from mpi4py import MPI
from schwimmbad import MPIPool

from py_package_fitting_polaris_model import (
    FIELD_MODEL,
    MODEL_SPECS,
    PROJECT_DIR,
    log_prob,
)


OBSERVATION_DIR = os.environ.get(
    "HOPS370_OBSERVATION_DIR",
    "/data/calvinlin/2025/Orion_Bfield/ALMA_Data/ImagingFile/HOPS-370/Pol_Map",
)


def load_observations():
    pa_path = os.path.join(OBSERVATION_DIR, "HOPS-370_PA.fits")
    pi_path = os.path.join(OBSERVATION_DIR, "HOPS-370_PI.fits")
    angle = np.mod(np.deg2rad(fits.getdata(pa_path)[0, 0, 100:200, 100:200]), np.pi)
    polarized_intensity = fits.getdata(pi_path)[0, 0, 100:200, 100:200]

    sigma_qu = 1.37e-4
    # Standard high-S/N polarization-angle uncertainty in radians.
    sigma_angle = 0.5 * sigma_qu / polarized_intensity

    yc, xc = np.asarray(angle.shape)//2
    yy, xx = np.mgrid[:angle.shape[0], :angle.shape[1]]
    theta = np.deg2rad(-67.0397)
    major = 0.888/0.08*1.5
    minor = 0.645/0.08*1.5
    ellipse = (
        ((xx-xc)*np.cos(theta)+(yy-yc)*np.sin(theta))**2/(minor/2.0)**2
        + ((xx-xc)*np.sin(theta)-(yy-yc)*np.cos(theta))**2/(major/2.0)**2
    ) <= 1.0
    angle[ellipse] = np.nan
    return angle, sigma_angle


def initial_positions(rng, nwalkers):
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


def main():
    pool = MPIPool()
    rank = MPI.COMM_WORLD.Get_rank()
    size = MPI.COMM_WORLD.Get_size()
    print("MPI rank/size: {}/{}".format(rank, size), flush=True)
    if not pool.is_master():
        pool.wait()
        return

    try:
        observed_angle, sigma_angle = load_observations()
        ndim = MODEL_SPECS[FIELD_MODEL]["ndim"]
        param_names = MODEL_SPECS[FIELD_MODEL]["param_names"]
        nwalkers = int(os.environ.get("MCMC_NWALKERS", "25"))
        nsteps = int(os.environ.get("MCMC_NSTEPS", "5000"))
        if nwalkers < 2*ndim:
            raise ValueError("MCMC_NWALKERS must be at least 2*ndim")

        output_dir = os.path.join(PROJECT_DIR, "Mag")
        os.makedirs(output_dir, exist_ok=True)
        backend_path = os.path.join(
            output_dir, "Backend_{}_aligned_260807.h5".format(FIELD_MODEL)
        )
        backend = HDFBackend(backend_path)
        resume = os.environ.get("RESUME_MCMC", "0") == "1"
        if resume:
            if backend.iteration == 0:
                raise RuntimeError("RESUME_MCMC=1 but backend is empty")
            initial_state = backend.get_last_sample()
        else:
            backend.reset(nwalkers, ndim)
            seed = int(os.environ.get("MCMC_SEED", "370"))
            initial_state = initial_positions(np.random.default_rng(seed), nwalkers)

        print("="*60, flush=True)
        print("Aligned {} MCMC".format(FIELD_MODEL), flush=True)
        print("parameters: {}".format(", ".join(param_names)), flush=True)
        print("walkers={}, steps={}, MPI ranks={}".format(nwalkers, nsteps, size), flush=True)
        print("backend: {}".format(backend_path), flush=True)
        print("="*60, flush=True)

        sampler = emcee.EnsembleSampler(
            nwalkers, ndim, log_prob,
            args=(observed_angle, sigma_angle),
            backend=backend,
            pool=pool,
        )
        sampler.run_mcmc(initial_state, nsteps, progress=True)

        burn_in = int(os.environ.get("MCMC_BURN_IN", "300"))
        if not 0 <= burn_in < sampler.iteration:
            raise ValueError("MCMC_BURN_IN must be smaller than stored iterations")
        samples = sampler.get_chain(discard=burn_in, flat=True)
        percentiles = np.percentile(samples, [16, 50, 84], axis=0)
        median = percentiles[1]
        lower = median-percentiles[0]
        upper = percentiles[2]-median

        result_path = os.path.join(
            output_dir, "mcmc_BestFit_results_{}_aligned.txt".format(FIELD_MODEL)
        )
        with open(result_path, "w") as stream:
            stream.write("Aligned {} POLARIS MCMC\n".format(FIELD_MODEL))
            stream.write("MPI ranks: {}\n".format(size))
            for index, name in enumerate(param_names):
                stream.write(
                    "{:<18s} = {:.8f} (+{:.8f} / -{:.8f})\n".format(
                        name, median[index], upper[index], lower[index]
                    )
                )
        chain_path = os.path.join(
            output_dir, "mcmc_Sample_Chain_{}_aligned.txt".format(FIELD_MODEL)
        )
        np.savetxt(chain_path, samples, fmt="%.8e", header=" ".join(param_names))

        print("Results: {}".format(result_path), flush=True)
        print("Samples: {}".format(chain_path), flush=True)
        print("Done.", flush=True)
    finally:
        pool.close()


if __name__ == "__main__":
    main()
