"""Aligned POLARIS forward models for MPI/emcee fitting.

Select one model before launching MPI:

    FIELD_MODEL=poloidal  # parameters: torus_r, ratio, inclination, q
    FIELD_MODEL=hourglass # parameters: log10_alpha_HG, ratio, inclination
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import uuid

import numpy as np
from astropy.convolution import Gaussian2DKernel, convolve_fft
from astropy.io import fits
from scipy.ndimage import rotate, zoom


PIXEL_SCALE = 0.08
FWHM_MAJOR = 0.888
FWHM_MINOR = 0.645
SIGMA_MAJOR = (FWHM_MAJOR / PIXEL_SCALE) / (2.0 * np.sqrt(2.0 * np.log(2.0)))
SIGMA_MINOR = (FWHM_MINOR / PIXEL_SCALE) / (2.0 * np.sqrt(2.0 * np.log(2.0)))
BEAM_KERNEL = Gaussian2DKernel(
    x_stddev=SIGMA_MAJOR,
    y_stddev=SIGMA_MINOR,
    theta=np.deg2rad(-67.0397 + 90.0),
)

BASE_DIR = os.environ.get("POLARIS_BASE_DIR", "/data/calvinlin/Polaris/POLARIS")
PROJECT_NAME = os.environ.get("POLARIS_PROJECT_NAME", "HOPS-370")
PROJECT_DIR = os.path.join(BASE_DIR, "projects", PROJECT_NAME)
TMP_BASE = os.environ.get(
    "POLARIS_TMP_BASE", os.path.join(BASE_DIR, "projects", "TMP_file")
)
os.makedirs(TMP_BASE, exist_ok=True)

FIELD_MODEL = os.environ.get("FIELD_MODEL", "poloidal").strip().lower()
if FIELD_MODEL not in {"poloidal", "hourglass"}:
    raise ValueError("FIELD_MODEL must be 'poloidal' or 'hourglass'")

POLOIDAL_GEOMETRY = os.environ.get(
    "POLARIS_POLOIDAL_GEOMETRY", "pol_tol_aligned"
)
HOURGLASS_GEOMETRY = os.environ.get(
    "POLARIS_HOURGLASS_GEOMETRY", "HG_aligned"
)
SKY_ROTATION_DEG = float(os.environ.get("POLARIS_SKY_ROTATION_DEG", "116.0"))
OBSERVER_INCLINATION_DEG = {
    "poloidal": float(os.environ.get("POLOIDAL_OBSERVER_INCLINATION_DEG", "74.0")),
    "hourglass": float(os.environ.get("HOURGLASS_OBSERVER_INCLINATION_DEG", "74.0")),
}

MODEL_SPECS = {
    "poloidal": {
        "ndim": 4,
        "param_names": ("torus_r", "ratio", "inclination", "q"),
        "geometry": POLOIDAL_GEOMETRY,
    },
    "hourglass": {
        "ndim": 3,
        "param_names": ("log10_alpha_HG", "ratio", "inclination"),
        "geometry": HOURGLASS_GEOMETRY,
    },
}


def rotate_polarization(Q, U, rotation_deg):
    """Spatially rotate maps and transform Stokes Q/U in the same frame."""
    Qs = rotate(Q, rotation_deg, reshape=False, order=5, mode="nearest")
    Us = rotate(U, rotation_deg, reshape=False, order=5, mode="nearest")
    angle = np.deg2rad(rotation_deg)
    return (
        Qs * np.cos(2.0 * angle) + Us * np.sin(2.0 * angle),
        -Qs * np.sin(2.0 * angle) + Us * np.cos(2.0 * angle),
    )


def _generator_parameters(params):
    if FIELD_MODEL == "poloidal":
        torus_r, ratio, inclination, q = map(float, params)
        alpha_hg = 1.0e-33  # unused by the poloidal geometry
    else:
        log10_alpha_hg, ratio, inclination = map(float, params)
        alpha_hg = 10.0 ** log10_alpha_hg
        torus_r = 100.0  # unused placeholder required by the generator interface
        q = 1.0          # unused placeholder required by the generator interface
    return torus_r, ratio, inclination, q, alpha_hg


def _inside_prior(params):
    if FIELD_MODEL == "poloidal":
        torus_r, ratio, inclination, q = params
        return (
            70.0 < torus_r < 500.0
            and 0.0 <= ratio <= 0.8
            and -90.0 < inclination < 90.0
            and 0.1 < q < 2.0
        )
    log10_alpha_hg, ratio, inclination = params
    return (
        -35.0 < log10_alpha_hg < -30.0
        and 0.0 <= ratio <= 0.8
        and 0.0 < inclination < 180.0
    )


def _read_polaris_iqu(fits_file):
    """Read native I/Q/U directly from FITS or FITS.GZ into memory."""
    path = fits_file if os.path.exists(fits_file) else fits_file + ".gz"
    if not os.path.exists(path):
        raise FileNotFoundError("POLARIS detector output not found: {}[.gz]".format(fits_file))
    with fits.open(path) as hdul:
        image = hdul[0].data
        return image[0, 0].copy(), image[1, 0].copy(), image[2, 0].copy()


def run_polaris(params, keep=False):
    """Generate one isolated grid, run POLARIS, and return native I/Q/U."""
    torus_r, ratio, inclination, q, alpha_hg = _generator_parameters(params)
    worker_id = uuid.uuid4().hex[:12]
    work_dir = os.path.join(TMP_BASE, "fit_" + worker_id)
    shared_subdir = os.path.join(PROJECT_DIR, ".mpigen_" + worker_id)
    dat_name = "{}_Mag_{}.dat".format(PROJECT_NAME, worker_id)
    dat_rel = os.path.join(".mpigen_" + worker_id, dat_name)

    try:
        if os.path.exists(work_dir):
            shutil.rmtree(work_dir, ignore_errors=True)
        os.makedirs(shared_subdir, exist_ok=False)
        ignore = shutil.ignore_patterns(
            "Mag*", "*.dat", "tmp_*", ".mpigen_*", "*.fits*", "*.gz",
            "Model*", "test*", "*.ipynb"
        )
        shutil.copytree(PROJECT_DIR, work_dir, ignore=ignore)

        subprocess.run(
            [
                "polaris-gen", PROJECT_NAME, dat_rel,
                "--n_r", "75", "--n_th", "70", "--n_ph", "70",
                "--inner_radius", "0.1AU", "--outer_radius", "2000AU",
                "--extra",
                "torus_r", str(torus_r),
                "alpha_HG", str(alpha_hg),
                "toroidal_ratio", str(ratio),
                "mag_field_strength", "1e-7",
                "mag_field_geometry", MODEL_SPECS[FIELD_MODEL]["geometry"],
                "q", str(q),
                "incl", str(inclination),
                "r0", "70",
                "tor_signed", "1",
            ],
            cwd=work_dir,
            check=True,
        )

        dat_src = os.path.join(PROJECT_DIR, dat_rel)
        dat_dst = os.path.join(work_dir, dat_name)
        shutil.copy2(dat_src, dat_dst)
        # The generated grid is now private to this evaluation. Remove the
        # generator staging directory immediately instead of retaining it
        # while POLARIS performs the radiative-transfer calculation.
        shutil.rmtree(shared_subdir, ignore_errors=True)

        cmd_file = os.path.join(work_dir, "POLARIS_{}_Bfield.cmd".format(PROJECT_NAME))
        with open(cmd_file, "r") as stream:
            lines = stream.readlines()
        output_path = os.path.join(work_dir, PROJECT_NAME, "Mag") + os.sep
        rewritten = []
        for line in lines:
            if "<path_grid>" in line:
                line = re.sub(r'(<path_grid>\s+)"[^"]+"', r'\1"{}"'.format(dat_dst), line)
            elif "<path_out>" in line:
                line = re.sub(r'(<path_out>\s+)"[^"]+"', r'\1"{}"'.format(output_path), line)
            elif "<detector_dust" in line:
                # Match the fixed observer inclination used by the local
                # aligned DW fit while leaving detector alpha2 untouched.
                parts = line.split("#", 1)
                tokens = parts[0].split()
                comment = "#" + parts[1] if len(parts) == 2 else ""
                if len(tokens) < 10 or tokens[0] != "<detector_dust":
                    raise ValueError("unexpected detector_dust line: {}".format(line))
                float(tokens[8])
                float(tokens[9])
                tokens[8] = "{:.8g}".format(OBSERVER_INCLINATION_DEG[FIELD_MODEL])
                line = "\t" + " ".join(tokens) + (" " + comment if comment else "\n")
            rewritten.append(line)
        with open(cmd_file, "w") as stream:
            stream.writelines(rewritten)

        subprocess.run(
            [os.path.join(BASE_DIR, "bin", "polaris"), cmd_file],
            cwd=work_dir,
            check=True,
        )
        fits_file = os.path.join(
            work_dir, PROJECT_NAME, "Mag", "data", "polaris_detector_nr0001.fits"
        )
        # Astropy reads gzip-compressed FITS directly. Avoid an extra subprocess
        # and a decompressed temporary file inside every likelihood evaluation.
        return _read_polaris_iqu(fits_file)
    finally:
        shutil.rmtree(shared_subdir, ignore_errors=True)
        if not keep:
            shutil.rmtree(work_dir, ignore_errors=True)


def log_prob(params, pol_angle_obs, sigma_angle):
    params = np.asarray(params, dtype=float)
    if params.shape != (MODEL_SPECS[FIELD_MODEL]["ndim"],) or not _inside_prior(params):
        return -np.inf

    model_I, model_Q, model_U = run_polaris(params)
    Q_rot, U_rot = rotate_polarization(model_Q, model_U, SKY_ROTATION_DEG)
    I_rot = rotate(model_I, SKY_ROTATION_DEG, reshape=False, order=5, mode="nearest")
    I_processed = convolve_fft(I_rot, BEAM_KERNEL)
    Q_processed = convolve_fft(Q_rot, BEAM_KERNEL)
    U_processed = convolve_fft(U_rot, BEAM_KERNEL)

    if Q_processed.shape != pol_angle_obs.shape:
        factor = np.asarray(pol_angle_obs.shape, dtype=float) / np.asarray(Q_processed.shape)
        I_processed = zoom(I_processed, zoom=factor, order=1)
        Q_processed = zoom(Q_processed, zoom=factor, order=1)
        U_processed = zoom(U_processed, zoom=factor, order=1)

    model_pa = np.mod(
        0.5 * np.arctan2(U_processed, Q_processed) + np.pi/2.0, np.pi
    )
    mask = (
        np.isfinite(pol_angle_obs)
        & np.isfinite(model_pa)
        & np.isfinite(sigma_angle)
        & (sigma_angle > 0.0)
        & np.isfinite(I_processed)
        & (I_processed > 0.0)
    )
    if not np.any(mask):
        return -np.inf
    difference = (pol_angle_obs[mask] - model_pa[mask] + np.pi/2.0) % np.pi - np.pi/2.0
    return -0.5 * float(np.sum((difference / sigma_angle[mask])**2))
