# Local polarization MCMC performance optimization

Date: 2026-08-23

## Scope and scientific constraints

The optimized path preserves grid resolution, magnetic and density equations,
coordinate transformations, LOS order, Stokes signs, E/B PA conversion,
postprocessing order, masks, priors, and likelihood.  It is an explicit opt-in
prepared context; the original uncached call remains available.

The repository's `server_mpi_aligned` MCMC is a separate path that launches an
external POLARIS process on every evaluation.  POLARIS is not installed in the
local audit environment, so its solver/generator runtime could not be measured.
The Python-only server rotation, beam, mask, and likelihood cost about 0.0073 s
per 100x100 evaluation and is not its expected bottleneck.

## Baseline profile

Representative case: 100x100x200, 1 mm, HOPS-370-like field and density,
116-degree Stokes-aware image rotation, and fixed elliptical beam.

For an uncached thin evaluation, the main cumulative costs were approximately:

| Component | Baseline time |
|---|---:|
| Density, Ulrich root, cavity | 0.117 s |
| Magnetic-field construction | 0.063 s |
| Observer/density coordinates and rotations | 0.027 s |
| Temperature and Planck factor | 0.027 s |
| Thermal Stokes construction and additive LOS sum | about 0.02 s |
| Image rotation and beam | 0.008 s |

For `linear_rt`, exact ordered cell propagation added about 0.093 s; the 200
cell updates and 600 scalar normal-mode solutions dominated that term.

## Implemented optimizations

1. `prepare_polarization_context()` computes fixed observer/model grids,
   density, density-valid mask, observer matrix, Planck factors, and LOS spacing
   once per worker.
2. Every reuse validates a signature covering grid sampling, observer geometry,
   density, temperature, and wavelength. Stale contexts raise instead of
   silently returning an old model.
3. Context arrays are read-only and preserve the production dtype exactly.
4. Magnetic fields, Stokes emissivities, RT integration, postprocessing, and PA
   remain per-evaluation calculations.
5. The fixed Gaussian beam object is cached per process. Q/U are still
   convolved separately in Stokes space.
6. `verbose=False` suppresses per-evaluation console output and avoids min/max
   scans used only for diagnostics.
7. `linear_rt` retains the exact ordered normal-mode recurrence; redundant
   per-normal-mode coefficient validation is consolidated at each cell.
8. Server POLARIS FITS.GZ output is read directly with Astropy instead of
   running `gunzip` and creating another temporary file.

## End-to-end benchmark

Nine paired/interleaved repeats after warm-up:

| Mode | Original | Prepared | Speedup | Throughput before -> after |
|---|---:|---:|---:|---:|
| `density_weighted` | 0.2171 s | 0.1025 s | 2.12x | 4.61 -> 9.76 eval/s |
| `thin` | 0.2729 s | 0.1154 s | 2.36x | 3.66 -> 8.66 eval/s |
| `rt_weighted` | 0.2844 s | 0.1155 s | 2.46x | 3.52 -> 8.65 eval/s |
| `scalar` | 0.2776 s | 0.1391 s | 2.00x | 3.60 -> 7.19 eval/s |
| `linear_rt` | 0.3567 s | 0.1948 s | 1.83x | 2.80 -> 5.13 eval/s |

Context preparation was 0.171 s once. It is amortized after roughly two
likelihood evaluations.

## Numerical equivalence

For every mode, including the `rt_weighted` alias, the paired 100x100x200
benchmark found:

- maximum absolute difference in processed I, Q, U: exactly 0;
- maximum absolute difference in E- and B-vector PA: exactly 0;
- absolute difference in the existing axial Gaussian log-likelihood: exactly 0.

Equivalence tests also vary `torus_r_distance`, `ratio`, misalignment, `q`, and
`anti_rotate` while reusing the fixed context. Stale grid/density/temperature/
wavelength configurations are rejected.

Direct compressed FITS reading and the previous gunzip/read path returned
bitwise-identical I/Q/U. On the supplied 100x100 file, the I/O stage changed
from 0.00825 s to 0.00349 s (2.36x), although external POLARIS runtime will
normally dwarf this saving.

## Memory

- Prepared context: 47.7 MiB of persistent read-only arrays per 100x100x200
  worker.
- Uncached thin peak traced allocation: about 303.3 MiB.
- Prepared thin incremental peak: about 209.9 MiB; including the persistent
  context gives about 257.6 MiB, roughly 15% below the uncached peak.
- No dtype was lowered and no mutable work buffer is shared between evaluations.

On a fork-based pool, preparing before the fork can share read-only pages via
copy-on-write. On spawn-based pools, build one context in each worker initializer.
Do not serialize the 47.7 MiB context with every likelihood task.

Pickle measurements support that design: a parameter vector serialized in about
7 microseconds, the existing 100x100 observation/sigma pair in about 22
microseconds (0.153 MiB), but the prepared context produced a 47.7 MiB message
and required about 7 milliseconds before inter-process transport. The context
therefore belongs in worker-local initialized state, not in each task payload.

## Usage

```python
context = prepare_polarization_context(base_config)

def log_prob(parameters):
    step_config = config_from_parameters(parameters)
    maps = compute_polarization_maps(
        step_config,
        prepared_context=context,
        verbose=False,
    )
    return unchanged_likelihood(maps)
```

Only magnetic/RT/postprocessing parameters may change while reusing that
context. A change to observer geometry, density, temperature, wavelength, or
grid sampling raises a stale-context error and requires preparation again.

### Ready-to-run local MCMC

`local_mcmc.py` connects this prepared path to `emcee`. It preserves the
existing aligned-fit priors, HOPS-370 100x100 cutout and central mask, axial PA
likelihood, fixed 74-degree observer inclination, 116-degree Stokes/image
rotation, and elliptical beam. At the likelihood boundary it explicitly
transposes the package's internal `(x, y)` arrays into FITS `(row=y,
column=x)` order.

```bash
HOPS370_OBSERVATION_DIR=/path/to/Pol_Map \
FIELD_MODEL=poloidal \
LOCAL_RT_MODE=thin \
MCMC_PROCESSES=4 \
MCMC_NWALKERS=25 \
MCMC_NSTEPS=5000 \
python local_mcmc.py
```

`LOCAL_RT_MODE` accepts `density_weighted`, `thin`, `rt_weighted`, `scalar`,
or `linear_rt`. Production grid defaults remain 100x100x200; explicit controls
are `LOCAL_NX`, `LOCAL_NY`, and `LOCAL_N_LOS`. Each long-lived worker prepares
the fixed context only once. POSIX defaults to `fork` for copy-on-write sharing;
set `MCMC_START_METHOD=spawn` if the production host requires it.

### Existing DW MCMC scripts outside this package directory

The production local fits under `Python File/DW MCMC` were audited separately.
The two aligned scripts now create one prepared context in each long-lived
`spawn` worker:

- `py_MCMC_DW_aligned.py`
- `py_MCMC_DW_HG_aligned.py`

Warm 100x100x200 `thin` benchmarks gave 0.2645 -> 0.1123 s (2.36x) for the
POLARIS-style aligned model and 0.2053 -> 0.0846 s (2.43x) for the aligned
hourglass model. I/Q/U arrays were bitwise identical and each complete PA
log-likelihood had exactly zero numerical difference.

The two misaligned scripts cannot reuse the full prepared context because each
sample changes the observer inclination/viewing transform. They retain the
required per-sample geometry reconstruction. Safe overhead reductions were
still applied: observations and uncertainties are worker globals instead of
per-task arguments, diagnostic output is disabled directly, and the unused
per-likelihood temporary-directory create/delete cycle was removed from
`py_MCMC_DW.py`.

## Multiprocessing and remaining bottlenecks

- The local NumPy build uses OpenBLAS/OpenMP with up to three threads and no
  explicit thread caps were set in the audited shell. For a process pool,
  benchmark `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, and
  `MKL_NUM_THREADS=1` to avoid oversubscription. No default was changed because
  equivalence and throughput must be checked on the production host.
- The supplied POLARIS command requests 16 threads per evaluation. MPI ranks
  times 16 must not exceed the allocated cores unless deliberate oversubscription
  has been benchmarked.
- The external server path copies a project, generates a grid, runs POLARIS,
  and writes FITS for every sample. Persistent-worker templates or reduced
  copying may help, but were not changed without a server-side profile.
- After preparation, magnetic-field construction is the dominant `thin`
  component (about 0.055-0.060 s). It depends on fitted parameters and was not
  cached or approximated.
- Ordered `linear_rt` propagation remains its largest additional cost, about
  0.076 s in the profiled prepared run. Pixels are vectorized; the LOS recurrence
  cannot be removed without changing the transfer equation.
- Beam/rotation remains about 0.006-0.008 s and does not justify replacing the
  validated implementation with a different convolution algorithm.

## Validation commands

```bash
python -m unittest discover -s tests -v
python tools/benchmark_polarization_performance.py --repeats 9
```

Final suite result: 42 tests run successfully, with the two pre-existing
scientific expected failures for undefined PA at zero polarization.
