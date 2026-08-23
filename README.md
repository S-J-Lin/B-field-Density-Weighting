# Protostellar magnetic-field polarization models

This repository develops and validates magnetic-field models and approximate
dust-polarization forward models for protostellar envelopes, with HOPS-370 as
the current fitting target. It contains two distinct fitting paths:

- a fast local NumPy/SciPy radiative-transfer approximation; and
- an external POLARIS model evaluated through MPI and `emcee`.

These are related but not interchangeable forward models. Results from one
should not be described as results from the other.

## Reusable publication plotting

The new [`astroplot`](astroplot/README.md) package standardizes figure styles,
FITS/WCS images, beam ellipses, physical scale bars, polarization vectors,
axial-PA residual diagnostics, Stokes panels, MCMC diagnostics, multi-panel
layouts, colorbars, and publication-safe output. It preserves the existing
POLARIS thermal E-vector convention and does not alter forward-model science.

Synthetic usage examples are in [`examples/`](examples/).

## Current repository map

| Path | Role |
|---|---|
| `package_Bfield.py` | Active poloidal, hourglass, and toroidal magnetic-field equations. |
| `package_Bfield_DensityWeight.py` | Active local density, Stokes integration, post-processing, diagnostics, plotting, and map-output code. |
| `local_mcmc.py` | Fast local HOPS-370 MCMC using the in-memory model. |
| `mcmc/` | Original aligned and misaligned DW/HG local MCMC entry points. |
| `polaris_sampling.py` | Reconstructs Stokes sampling from exported POLARIS cells and rays. |
| `server_mpi_aligned/` | External-POLARIS MPI MCMC and its forward-model adapter. |
| `tools/` | Sampling comparison, convergence, and performance diagnostics. |
| `tests/` | Scientific-invariant and numerical-equivalence tests. |
| `diagnostics/` | POLARIS reference exports plus generated comparison products. Some files are test fixtures. |
| `Bfield_DensityWeight_Output/` | Generated local NPZ maps and PNG figures. |
| `magnetic_field_examples/` | Generated figures and a convergence table referenced by documentation. |
| `analysis_docs/` and top-level `*.md` | Scientific background, audit, and performance notes. |
| `migration_backup_20260729/` through `migration_backup_20260731/` | Historical snapshots. They are not active imports. |
| `outputs/` | A generated ALMA candidate workbook and inspection images; its relationship to the polarization package needs confirmation. |
| `tmp/` | Downloaded paper sources and workbook-building scratch material; not part of the executable package. |

See `CLEANUP_REPORT.md` for the detailed inventory, duplicate analysis, and
the proposed staged directory migration.

## Python environment and dependencies

The core package metadata declares Python 3.9 or newer with NumPy,
Matplotlib, SciPy, and Astropy. The local MCMC additionally requires `emcee`,
which is currently not declared in `pyproject.toml`.

The external-POLARIS workflow additionally requires:

- `emcee`, `mpi4py`, and `schwimmbad`;
- an MPI launcher such as `mpiexec`;
- the `polaris-gen` command;
- a built POLARIS executable and a compatible POLARIS project directory.

Use a scientific Python environment rather than macOS system Python. On the
machine audited on 2026-08-23, `/Users/shang-jing/anaconda3/bin/python` ran the
suite successfully, while `/usr/bin/python3` did not contain NumPy.

For the declared core dependencies:

```bash
python -m pip install -e .
```

For local MCMC work, also install `emcee`. Server dependencies should be kept
in a dedicated POLARIS/MPI environment so their compiled libraries match the
MPI installation.

## Workflow entry point

`scripts/run_workflow.py` is a thin dispatcher. It does not implement or alter
scientific calculations; it invokes the existing scripts from the repository
root. Inspect commands before running them with `--dry-run`:

```bash
python scripts/run_workflow.py --help
python scripts/run_workflow.py --dry-run tests
```

### 1. Generate a local polarization map

Inputs and configuration:

- No external data are required.
- The active configuration is the `ModelConfig` constructed in
  `package_Bfield_DensityWeight.py::main`.
- The current default is a quick `32 x 32 x 64` run.

Run:

```bash
python scripts/run_workflow.py model
```

Expected outputs are one NPZ product and one PNG figure in
`Bfield_DensityWeight_Output/`. The code currently embeds an absolute output
path in `ModelConfig`; make that path configurable only in a separately tested
change.

### 2. Run the fast local HOPS-370 MCMC

Required inputs:

- `HOPS-370_PA.fits`
- `HOPS-370_PI.fits`

Place both in one observation directory and point
`HOPS370_OBSERVATION_DIR` to it. The script reads the `[100:200, 100:200]`
cutout from each FITS cube and applies the current central mask.

Configuration is via environment variables. A documented template is in
`configs/hops370.env.example`.

Example short smoke run:

```bash
export HOPS370_OBSERVATION_DIR=/absolute/path/to/HOPS-370/Pol_Map
export LOCAL_MCMC_OUTPUT_DIR=outputs/mcmc/local
export MCMC_NWALKERS=10
export MCMC_NSTEPS=20
export MCMC_BURN_IN=5
python scripts/run_workflow.py local-mcmc
```

Production defaults are 25 walkers and 5000 steps. Expected outputs include an
HDF backend, configuration JSON, best-fit summary, and flattened sample chain.
Do not set `RESUME_MCMC=1` after changing data, code, priors, grid, beam, or RT
configuration: the current backend has no provenance compatibility check.

### 3. Run the external-POLARIS MPI MCMC

Required inputs and configuration:

- the same two HOPS-370 observational FITS files;
- a working POLARIS installation under `POLARIS_BASE_DIR`;
- a POLARIS project named by `POLARIS_PROJECT_NAME` containing its command
  template and generator inputs;
- a writable `POLARIS_TMP_BASE` visible to all MPI workers.

Example command construction:

```bash
export HOPS370_OBSERVATION_DIR=/absolute/path/to/HOPS-370/Pol_Map
export POLARIS_BASE_DIR=/absolute/path/to/POLARIS
export POLARIS_PROJECT_NAME=HOPS-370
python scripts/run_workflow.py --dry-run polaris-mpi --ranks 8
python scripts/run_workflow.py polaris-mpi --ranks 8
```

Outputs are written under
`$POLARIS_BASE_DIR/projects/$POLARIS_PROJECT_NAME/Mag/`, not under this
repository's `outputs/` directory.

### 4. Compare local and exported POLARIS sampling

The checked-in command expects the fixed export files beginning with
`diagnostics/hops370_fixed_sampling`. It prints a JSON report and can
optionally save comparison maps.

```bash
python scripts/run_workflow.py sampling -- \
  --output-maps outputs/diagnostics/hops370_sampling_comparison_maps.npz
```

The `--` separates dispatcher arguments from arguments passed to the existing
tool.

### 5. Scientific tests and diagnostics

Run the complete test suite:

```bash
python scripts/run_workflow.py tests
```

Run the resolution/extent convergence study:

```bash
python scripts/run_workflow.py convergence -- \
  --json outputs/diagnostics/convergence.json \
  --csv outputs/diagnostics/convergence.csv
```

Run the prepared-context performance benchmark:

```bash
python scripts/run_workflow.py benchmark -- --repeats 9 \
  --json outputs/diagnostics/performance.json
```

## Scientific and data conventions

- Internal map arrays use `(x, y)` order; FITS image planes arrive as `(y, x)`
  and are transposed by the audited loaders.
- The identity observer frame maps model `(x, y, z)` to
  `(x_sky, y_sky, z_los)`.
- Line-of-sight samples run from negative/far to positive/near `z_los`.
- Stokes Q/U follow the repository's POLARIS thermal E-vector convention;
  inferred magnetic-field PA is the E-vector PA rotated by 90 degrees modulo
  180 degrees.
- `quick_test=True` uses `quick_nx`, `quick_ny`, and `quick_n_los` and ignores
  the production dimensions.
- `density_weighted`, `thin`, `scalar`, and `linear_rt` are different transfer
  approximations. Record the selected mode with every result.
- Preserve NPZ metadata, configuration JSON, random seed, observation paths,
  environment, and code revision with every production result.

## Reproducibility status

On 2026-08-23, the Anaconda environment ran 50 tests successfully with two
expected failures that document the known undefined-polarization-angle issue.
One optional compressed-FITS equivalence test is skipped when its large local
POLARIS fixture is not checked out.
A NumPy binary-ABI warning was emitted while importing a compiled dependency;
production environments should use mutually compatible NumPy/Astropy/SciPy
builds.

Important unresolved items:

- `MAGNETIC_FIELD_MODEL.md` documents `analytic_magnetic_field.py`, but that
  source file and its example-generation source are absent. Only compiled
  cache files remain. Do not claim that documented model is reproducible from
  this repository until the source is recovered.
- The primary HOPS-370 observation FITS files are external and are not present
  here.
- The package metadata does not yet express local-MCMC or MPI/POLARIS optional
  dependencies.
- The external-POLARIS backend and the local backend do not verify provenance
  before resume.

For detailed scientific caveats, read `SCIENTIFIC_AUDIT.md`,
`RADIATIVE_TRANSFER.md`, and `PERFORMANCE_OPTIMIZATION.md` before a production
fit.
