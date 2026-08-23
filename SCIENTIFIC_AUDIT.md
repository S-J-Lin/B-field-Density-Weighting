# Scientific audit of the polarization and fitting repository

Date: 2026-08-23

## Scope

This audit follows the local polarization path in
`package_Bfield_DensityWeight.py`, the magnetic-field implementations in
`package_Bfield.py`, POLARIS sampling diagnostics, and the external-POLARIS
MPI/MCMC path in `server_mpi_aligned/`.  It does not alter any magnetic-field
equation or the historical `density_weighted` implementation.

## Ranked findings

### Confirmed, high impact

1. **Undefined polarization angles are represented as finite angles.**
   `_derive_polarization_products` evaluates `atan2(0, 0)` and returns finite
   E- and B-vector PAs when `Q=U=0`.  The server likelihood likewise accepts
   `I>0, Q=U=0` because its mask contains no model polarized-intensity test.
   Two expected-failure regression tests demonstrate this behavior.

2. **MCMC resume has no configuration provenance check.**
   The backend filename distinguishes only `FIELD_MODEL`.  `RESUME_MCMC=1`
   appends to the stored chain without verifying observation paths, beam,
   sky rotation, generator geometry, POLARIS command, priors, or code version.
   Changing any of those can silently combine samples from different target
   distributions.

3. **The local simplified RT model and server MCMC are separate forward
   models.**  The local MCMC-suitable `thin/scalar/linear_rt` routines are not
   called by `server_mpi_aligned`; that code launches the external POLARIS
   executable for every likelihood evaluation.  Local RT improvements therefore
   do not propagate into that existing server fit.

### Confirmed, medium impact or configuration hazards

4. **`ModelConfig.n_grid` is unused.**  Scientific resolution is controlled by
   `nx`, `ny`, and `n_los`, or by `quick_nx`, `quick_ny`, and `quick_n_los` when
   `quick_test=True`.

5. **`quick_test=True` overrides production dimensions.**  This is documented
   behavior and now tested, but can make an apparent `nx/ny/n_los` convergence
   change a no-op if quick mode is not explicitly disabled.

6. **PA convergence does not imply I/Q/U convergence.**  The benchmark finds
   sub-degree robust PA convergence at relatively low resolution, while Q/U
   relative RMS is non-monotonic because narrow high-density and cancellation
   regions are sensitive to sampling phase.  A PA-only production choice must
   not be reused automatically for intensity or polarization-fraction fitting.

### Suspicious but not confirmed as wrong

7. The non-circular beam PA conversion is internally consistent between the
   local and server pipelines, but its absolute astronomical sign has not been
   validated against the observation FITS WCS and a known oriented source.

8. The server's shape-mismatch branch uses `scipy.ndimage.zoom` with its older
   pixel-center convention, while the local audited path uses `grid_mode=True`.
   The branch is inactive when both maps are 100x100, but can introduce a
   half-pixel registration difference at other resolutions.

9. The PA likelihood treats beam-correlated pixels as independent and uses the
   high-S/N Gaussian approximation `sigma_PA = 0.5 sigma_QU/P`.  This can make
   posterior intervals too narrow and is least reliable at low polarized S/N.

10. `FIELD_MODEL`, geometry choices, beam constants, and sky rotation are
    import-time globals.  This is deterministic within one MPI launch, but
    changing environment variables in a persistent interpreter does not update
    the imported model.

11. The test environment emitted a NumPy binary-ABI warning while importing a
    compiled dependency.  All calculations completed, but the production MCMC
    environment should use mutually compatible NumPy/Astropy/SciPy builds.

## Validated conventions and operations

- Identity frame maps model `(x,y,z)` to observer `(x_sky,y_sky,z_los)`.
- The LOS samples increase from negative/far `z_los` to positive/near `z_los`.
- Center-sampled path widths sum to the exact configured LOS domain.
- FITS `(y,x)` maps are transposed once into internal `(x,y)` order.
- Uniform fields recover 0, 45, 90, 135, and 180 degree axial B PAs.
- Thermal E and inferred B PAs differ by exactly 90 degrees modulo 180.
- The existing Q/U signs are correct for analytic projected fields.
- Uniform density renormalization does not change PA.
- Pure hourglass and pure toroidal synthetic cases satisfy their mirror and
  180-degree rotational symmetries.
- `density_weighted` and `thin` are invariant to LOS reversal.
- A uniform-source scalar slab is order independent and analytic.
- `linear_rt` is order dependent for differently oriented, moderately thick
  layers, as required.
- Q and U are rotated and beam-convolved before PA is derived.
- Local and server spin-2 spatial-rotation implementations agree exactly.
- Nearly LOS fields remain finite and strongly depolarized; density outside the
  configured boundary is zero; repeated local runs are deterministic.

## Test suite

Run:

```bash
python -m unittest discover -s tests -v
```

Result on the audited environment: **32 tests run, 30 pass, 2 expected
failures**.  Both expected failures document the same confirmed undefined-PA
bug at the map-product and MCMC-likelihood levels.

The new tests are in `tests/test_scientific_validation.py`.  The pre-existing
eight analytic RT tests remain in `tests/test_radiative_transfer.py`.

## Convergence benchmark

Run:

```bash
python tools/run_scientific_convergence.py
```

The table below uses a joint `P > 10^-3 peak(P)` mask and compares interpolated
Q/U and axial PA against category-specific high-resolution references.

| Grid or extent | Runtime | Median abs PA | p90 abs PA | Max abs PA |
|---|---:|---:|---:|---:|
| 64x64x120 | 0.077 s | 0.024 deg | 0.294 deg | 34.76 deg |
| 80x80x160 | 0.147 s | 0.020 deg | 0.229 deg | 14.89 deg |
| 80x80x200 | 0.164 s | 0.018 deg | 0.197 deg | 41.01 deg |
| 100x100x200 | 0.254 s | 0.017 deg | 0.181 deg | 25.21 deg |
| 96x96x320 reference | 0.536 s | 0 | 0 | 0 |
| LOS half-size 1000 au | 0.228 s | 0.606 deg | 6.545 deg | 89.93 deg |
| LOS half-size 1500 au | 0.325 s | 0.018 deg | 1.680 deg | 78.96 deg |
| LOS half-size 2000 au | 0.402 s | 0.000 deg | 0.000 deg | 0.00 deg |

The very large maxima occur in localized low-polarization/cancellation pixels
and should not be used alone as the production criterion.  They reinforce the
need for a scientifically explicit polarized-intensity mask.

## Production recommendation

For local PA-only MCMC, use **80x80x160** as the minimum fast grid after first
confirming that Q/U are postprocessed onto the observation grid.  It was about
3.6 times faster than the 96x96x320 reference with p90 PA error about 0.23 deg.

For the safer default, especially when matching a native 100x100 observation,
use **100x100x200**, `map_half_size_au=1600`, and
`los_half_size_au=2000`.  Do not reduce the LOS half-size to 1000 au.  If I, P,
or polarization fraction enter the likelihood, perform a separate amplitude
convergence study before using either recommendation.

## Changes made

- Added `tests/test_scientific_validation.py`.
- Added `tools/run_scientific_convergence.py`.
- Added `tests/test_performance_equivalence.py` and
  `tools/benchmark_polarization_performance.py`.
- Added an explicit, signature-validated `PreparedPolarizationContext` for
  repeated MCMC evaluations and a small per-worker beam-kernel cache.  This is
  a performance-only path; the uncached path remains available.
- Added this audit report.
- No magnetic-field equation, coordinate convention, Stokes/PA convention,
  likelihood, mask, RT equation, or historical `density_weighted` formula was
  changed.

## Proposed fixes, not implemented

1. Define an explicit model-P validity policy before changing PA products or
   likelihood masks.  A parameter-dependent mask can itself bias an MCMC, so a
   fixed data mask plus a documented model-P rejection/likelihood treatment is
   preferable to silently dropping pixels.
2. Store and verify a configuration/code/observation fingerprint in every HDF
   backend before allowing resume.
3. Make the server resize convention match the local pixel-cell convention and
   validate it with a non-square registration test before using non-100x100
   models.
4. Validate the absolute beam PA sign with a WCS-aware synthetic elliptical
   source before changing the existing convention.
