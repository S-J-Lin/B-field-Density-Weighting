# Repository cleanup report

Audit date: 2026-08-23

## Scope and safeguards

The entire directory under `Python_Package/` was inventoried, including hidden
files, generated products, compiled caches, dated migration backups, diagnostic
data, and downloaded literature sources. Active Python, test, configuration,
shell, JavaScript, TeX, and Markdown files were inspected. Content hashes were
computed for exact duplicate detection, and historical Python snapshots were
compared with the active modules.

No pre-existing file was deleted, moved, renamed, or overwritten. No scientific
equation, numerical parameter, likelihood, mask, coordinate convention, or
output was changed. The only implemented changes are additive documentation, a
conservative ignore file, an environment template, and a dispatcher that calls
existing scripts unchanged.

The directory is not currently a Git repository, so there was no tracked-state
history available for determining authorship or revision chronology. File
timestamps and names therefore support, but do not prove, supersession.

## Inventory summary

The repository is approximately 190 MB. Its largest top-level areas are:

| Area | Approximate size | Classification |
|---|---:|---|
| `tmp/` | 109 MB | Downloaded papers, extracted publication source, queries, and scratch workbook code. |
| `diagnostics/` | 74 MB | POLARIS model/grid exports, ray samples, FITS outputs, reports, and comparison maps. |
| `Bfield_DensityWeight_Output/` | 1.8 MB | Generated local model NPZ and PNG products. |
| `outputs/` | 1.8 MB | Generated ALMA workbook and visual inspection products. |
| `magnetic_field_examples/` | 1.3 MB | Generated figures and convergence CSV. |
| all dated migration backups | about 312 KB | Historical/legacy source snapshots. |
| active root Python modules | about 160 KB | Magnetic-field, local RT, sampling, and MCMC source. |

File types include 29 Python source files, 24 Python bytecode files, 86 PDFs,
78 PNGs, 32 TeX files, 7 NPZ archives, 4 data grids, 4 CSVs, 3 TOML files, and
several FITS/GZip/TAR/JSON products.

### Source code and model generation

- `package_Bfield.py` is the active magnetic-field implementation.
- `package_Bfield_DensityWeight.py` is the active local density, transfer,
  post-processing, plotting, diagnostic, and output implementation.
- `polaris_sampling.py` reconstructs Stokes products from POLARIS grid/ray
  exports.
- `server_mpi_aligned/py_package_fitting_polaris_model.py` creates isolated
  POLARIS runs and evaluates the server likelihood.

### Fitting scripts

- `local_mcmc.py`: local in-memory approximation with optional multiprocessing.
- `server_mpi_aligned/py_MCMC_fitting_MPI_aligned.py`: external POLARIS fit with
  `schwimmbad.MPIPool`.

### Plotting and analysis

- Plot generation is embedded in `package_Bfield_DensityWeight.py`.
- `tools/compare_polaris_sampling.py` performs ray/map comparisons.
- `tools/run_scientific_convergence.py` evaluates grid and extent convergence.
- `tools/benchmark_polarization_performance.py` benchmarks cached versus
  uncached evaluation.
- `tests/` contains analytic RT, scientific-invariant, local-MCMC, and
  performance-equivalence checks.

### Preprocessing and observational inputs

Observation loading, cutout selection, uncertainty calculation, and central
masking are duplicated inside the two MCMC drivers. The primary files
`HOPS-370_PA.fits` and `HOPS-370_PI.fits` are external and absent from this
directory. The FITS and grid files under `diagnostics/` are POLARIS reference
products, not the primary observational data.

### Configuration

- `pyproject.toml` declares the two core modules and four core dependencies.
- Scientific configuration is mostly encoded in `ModelConfig` defaults or
  environment variables read by the MCMC scripts.
- `package_Bfield_DensityWeight.ModelConfig.output_dir` contains an absolute
  user-specific path.
- `server_mpi_aligned` contains server-specific absolute default paths.
- `configs/hops370.env.example` now documents the existing environment
  interface without changing it.

### Model outputs, MCMC outputs, figures, and logs

- Local model maps: `Bfield_DensityWeight_Output/*.npz` and `*.png`.
- Expected local MCMC products: HDF backend, JSON configuration, text summary,
  and text sample chain under `Local_MCMC_Output/` unless overridden.
- Expected POLARIS MCMC products: the external project `Mag/` directory.
- Diagnostic products: `diagnostics/hops370_sampling_report.json`, comparison
  NPZ, POLARIS FITS products, time log, and dust-mixture tables.
- Example figures: `magnetic_field_examples/*.png`.
- ALMA workbook outputs: UUID-named folder under `outputs/`.
- No general top-level `logs/` directory currently exists.

### Temporary and archived material

- `__pycache__/` directories and all `*.pyc` files are generated caches.
- `.DS_Store` files are operating-system metadata.
- `tmp/pdfs/` contains two paper downloads, source TAR archives, extracted TeX,
  and 80+ publication figures/PDFs.
- `tmp/alma_workbook/` contains a one-off JavaScript builder and an empty
  `node_modules/` directory.
- `migration_backup_20260729/`, `migration_backup_20260730/`, and
  `migration_backup_20260731/` are explicit legacy snapshots.

## Duplicate and superseded-script analysis

### Exact duplicates

The following files have identical SHA-256 content:

1. `migration_backup_20260729/Bfield_package.py`
2. `migration_backup_20260729/Bfield_package.removed_from_python_file.py`
3. `migration_backup_20260731/package_Bfield.before_original_z_flip.py`

These are the same 147-line historical magnetic-field module under three
names. Keep one canonical historical copy after provenance review; the other
two are candidates for a manifest-backed archive or removal.

Two additional exact-duplicate pairs exist:

- `migration_backup_20260729/py_Bfield_DensityWeight.py` and
  `migration_backup_20260729/py_Bfield_DensityWeight.removed_from_python_file.py`;
- `migration_backup_20260729/pyproject.toml` and
  `migration_backup_20260729/old_pyproject.removed_from_python_file.toml`.

### Near-duplicate historical sequence

The 11 files named
`package_Bfield_DensityWeight.before_*.py` plus
`py_Bfield_DensityWeight.py` are successive snapshots of the same map-making
script. Their names record changes to Stokes signs, astronomical PA, output
filenames, plot zoom, identity axes, viewing angle, and inclination/viewing
conventions. They range from 422 to 535 lines, whereas the active
`package_Bfield_DensityWeight.py` is 2759 lines and includes later density,
thermal-transfer, diagnostic, FITS comparison, and performance work.

The active file is the likely current version because it is newer, is imported
by all current tests and local MCMC code, and contains the superset of active
APIs. The dated versions should not be merged into it automatically. Consolidate
them later into `archive/migrations/2026-07/` with a manifest explaining their
chronology and hashes.

`migration_backup_20260729/Bfield_package.before_prune.py` is a larger 513-line
ancestor containing both `B_field` and `HourglassFieldModel`. The current
`package_Bfield.py` is newer and is the module imported by active code. Because
the removed class may contain historically meaningful equations, archive it;
do not treat it as a disposable duplicate.

### Current scripts with copied logic

The two current MCMC paths are not duplicates: one evaluates the local
approximation and one launches POLARIS. They do, however, copy several reusable
utilities:

- loading the HOPS-370 PA and PI FITS cutouts;
- calculating `sigma_angle = 0.5 * 1.37e-4 / PI`;
- constructing the same central elliptical mask;
- model parameter names and dimensions;
- parameter priors and random-walker initialization ranges;
- axial 180-degree PA residual and Gaussian log likelihood;
- burn-in percentile summaries and chain text export;
- MCMC environment-variable parsing.

The local/server Stokes-rotation and beam-processing logic also overlaps with
`package_Bfield_DensityWeight.postprocess_stokes_maps`, while convergence and
benchmark tools each define representative configurations and fixed PA metrics.

Recommended future extraction, without changing equations:

- `src/bfield_tools/observations.py` for FITS loading and the fixed data mask;
- `src/bfield_tools/likelihood.py` for axial residual and likelihood helpers;
- `src/bfield_tools/mcmc_config.py` for parameter specs, priors, initialization,
  and provenance serialization;
- retain separate local and POLARIS forward-model adapters.

Before extraction, add cross-path equivalence tests for every shared helper and
record the current masks and initial distributions as fixtures.

## Generated files that should not live beside source

### Safe to remove after user confirmation

No files were removed. The following are reproducible or system-generated and
are the strongest deletion candidates:

- both `.DS_Store` files;
- all `__pycache__/` directories and 24 `*.pyc` files, except first preserve or
  recover any compiled-only source listed under manual review;
- the empty `tmp/alma_workbook/node_modules/` directory;
- one copy of
  `diagnostics/hops370_fixed_run/output/data/polaris_detector_nr0001.fits` or
  `.fits.gz`: decompression produces the exact same SHA-256 content;
- regenerated JSON/NPZ comparison products when their generating command and
  input hashes have been recorded.

### Safe to archive after user confirmation

- all three dated `migration_backup_*` directories, preserving a hash manifest;
- `tmp/pdfs/` as literature provenance, preferably outside the software source
  tree or in a reference-data archive;
- historical local NPZ/PNG map outputs once their configuration and source
  revision are captured;
- the generated ALMA workbook bundle if it belongs to a separate research task.

### Files that should remain available as fixtures or provenance

Do not broadly ignore or delete all NPZ, FITS, PNG, or DAT files. In particular,
`tests/test_scientific_validation.py` reads the fixed POLARIS FITS product, and
the sampling tool depends on the fixed metadata, detector, grid-cell, ray, and
all-rays exports. Large fixture storage or a data registry is preferable to
silent removal.

The new `.gitignore` therefore ignores known regenerated directories and
products, but leaves reference exports under `diagnostics/` visible.

## Inconsistent and unclear naming

### Recommended renames (not performed)

| Current | Recommended | Reason |
|---|---|---|
| `package_Bfield.py` | `src/bfield_tools/magnetic_field.py` | PEP 8 naming and clear purpose. |
| `package_Bfield_DensityWeight.py` | `src/bfield_tools/polarization_model.py` | The file now covers far more than density weighting. |
| `B_field` | `MagneticFieldModel` | Class naming and meaning. Keep an alias during migration. |
| `local_mcmc.py` | `scripts/fit_local_mcmc.py` | Explicit action and workflow. |
| `py_MCMC_fitting_MPI_aligned.py` | `scripts/fit_polaris_mpi.py` | Removes redundant prefixes and identifies backend. |
| `py_package_fitting_polaris_model.py` | `src/bfield_tools/polaris_backend.py` | Describes its adapter role. |
| `Bfield_DensityWeight_Output/` | `outputs/maps/local/` | Separates generated results from source. |
| UUID directory under `outputs/` | a dated/descriptive run name plus manifest | Current name does not communicate purpose. |
| `migration_backup_*` | `archive/migrations/YYYY-MM-DD/` | One consistent archive hierarchy. |
| `tmp/pdfs/` | `references/literature/` or external archive | The contents are literature sources, not short-lived runtime temp files. |

Do not rename APIs or modules until imports, scripts, tests, documentation, and
external user code have a compatibility period.

### Unclear files requiring manual review

1. `MAGNETIC_FIELD_MODEL.md` describes and imports
   `analytic_magnetic_field.py`, but no source file exists. Compiled caches for
   `analytic_magnetic_field`, `make_magnetic_field_examples`,
   `test_analytic_magnetic_field`, and `test_package_Bfield_aligned` remain.
   Recover their source from version control, another machine, or a trusted
   archive before deleting those bytecode files.
2. Compiled-only `py_MCMC_DW_aligned` and `py_MCMC_DW_HG_aligned` caches may be
   predecessors of `local_mcmc.py`; their provenance is unknown.
3. The `outputs/01a02dee-.../` ALMA workbook, `tmp/alma_workbook/`, and
   `tmp/pdfs/` appear to form a literature/catalog subproject rather than the
   polarization package. Confirm whether they should become `research/alma_catalog/`
   or a separate repository.
4. `analysis_docs/.deep_research/report-source.md` is hidden application
   provenance. Decide whether it is required for the visible report.
5. `diagnostics/hops370_fixed_run/POLARIS_HOPS-370_Bfield.cmd` embeds paths from
   another machine. Treat it as provenance, not a portable runnable config.
6. `ModelConfig.n_grid` is documented by the scientific audit as unused.
   Deprecate only after checking external callers.

## Reproducibility and execution findings

- The active code has usable entry points, but they were scattered and partly
  undocumented. `scripts/run_workflow.py` now exposes them without changing
  their implementation.
- The local model's primary configuration is still constructed inside
  `package_Bfield_DensityWeight.py::main`; it has no CLI or external config.
- The local and server MCMC scripts use environment variables, including
  user/server-specific default paths.
- `pyproject.toml` omits `emcee`, and does not define optional dependency groups
  or console scripts. Add `[project.optional-dependencies]` and
  `[project.scripts]` only after choosing stable module names.
- Resume mode does not verify the data/configuration/code identity of an
  existing HDF backend.
- Primary observational FITS files are not present or checksummed here.
- The Anaconda environment ran 42 tests with two expected failures. The system
  Python failed at import because NumPy was absent.
- A binary-ABI warning appeared in the successful environment, so an exported
  lock file alone is insufficient; validate compiled dependency compatibility.

## Proposed long-term layout

This layout is derived from the actual workflows. It is a proposal only; no
existing content was moved.

```text
project/
├── README.md
├── pyproject.toml
├── configs/
│   ├── local_model/
│   ├── local_mcmc/
│   └── polaris/
├── src/bfield_tools/
│   ├── magnetic_field.py
│   ├── density.py
│   ├── radiative_transfer.py
│   ├── postprocess.py
│   ├── observations.py
│   ├── likelihood.py
│   ├── local_backend.py
│   └── polaris_sampling.py
├── scripts/
│   ├── run_workflow.py
│   ├── fit_local_mcmc.py
│   ├── fit_polaris_mpi.py
│   ├── compare_polaris_sampling.py
│   ├── run_scientific_convergence.py
│   └── benchmark_polarization_performance.py
├── tests/
│   ├── unit/
│   ├── scientific/
│   └── fixtures/
├── data/
│   ├── README.md
│   ├── observations/          # external or data-managed, not ordinary Git
│   └── reference/polaris/     # immutable, checksummed diagnostic fixtures
├── docs/
│   ├── model/
│   ├── validation/
│   ├── performance/
│   └── literature/
├── outputs/                   # ignored; one manifest per run
│   ├── maps/
│   ├── mcmc/
│   ├── diagnostics/
│   └── figures/
├── logs/                      # ignored
├── research/alma_catalog/     # if confirmed as part of this repository
└── archive/migrations/        # immutable historical snapshots + hash manifest
```

The large active `package_Bfield_DensityWeight.py` should be split only after
its public interfaces and scientific invariants are frozen in tests. Moving it
first and refactoring it simultaneously would make scientific review harder.

## Recommended directory moves (not performed)

1. Consolidate `migration_backup_*` under `archive/migrations/`, preserving
   original names, timestamps, and SHA-256 hashes.
2. Move top-level scientific documents into `docs/` only after fixing all
   cross-references.
3. Separate immutable diagnostic inputs from regenerated diagnostic outputs.
4. Route local maps and MCMC chains into descriptive run directories under
   `outputs/`, each with a configuration/provenance manifest.
5. Move downloaded literature source out of `tmp/` into a deliberate reference
   archive or external data store.
6. Decide whether the ALMA catalog workbook is a subproject or separate
   repository before moving it.
7. Adopt a `src/` package layout only with compatibility imports for existing
   notebooks and server scripts.

## Staged implementation recommendation

### Stage 0: completed, additive only

- add top-level README;
- add cleanup report;
- add conservative `.gitignore`;
- add environment-variable example;
- add workflow dispatcher;
- leave all existing content untouched.

### Stage 1: provenance before movement

- initialize or identify the correct Git repository;
- recover missing compiled-only source;
- checksum observational and diagnostic inputs;
- write one machine-readable manifest per existing output run;
- decide whether ALMA catalog/literature material is in scope.

### Stage 2: reviewed archival cleanup

- remove caches and system metadata;
- deduplicate exact historical copies while retaining a hash manifest;
- consolidate dated backups into the archive;
- separate generated diagnostic output from immutable fixtures.

### Stage 3: packaging and configuration

- add optional dependency groups for `mcmc`, `server`, and `dev`;
- replace absolute defaults with explicit config/CLI paths;
- add stable console entry points;
- record environment and provenance fingerprints in MCMC backends.

### Stage 4: no-equation utility extraction

- extract observation loading, masks, axial residuals, priors, and summaries;
- verify local/server equivalence tests before switching callers;
- retain compatibility wrappers and compare outputs byte-for-byte where
  practical.

### Stage 5: scientific refactoring, separately approved

- split density, transfer, magnetic-field, and post-processing modules;
- address known undefined-PA and resume-provenance issues under explicit
  scientific review;
- do not combine this stage with file moves or historical cleanup.
