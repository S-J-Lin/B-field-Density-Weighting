# B-field Density Weighting

Fast synthetic dust-polarization maps from configurable three-dimensional
density, temperature, and magnetic-field models. The package integrates Stokes
`I`, `Q`, and `U` along an observer-frame line of sight and returns 2D maps of
`I`, `Q`, `U`, polarized intensity, polarization fraction, electric-vector PA,
and magnetic-field PA.

This is a lightweight model for rapid exploration and MCMC fitting. It is not a
complete replacement for POLARIS: the regular observer grid, simplified dust
coefficients, and optional scalar attenuation do not reproduce POLARIS's
spherical-cell traversal or full 4x4 polarized transfer.

## Modules

- `package_Bfield.py`: POLARIS-style and hourglass poloidal+toroidal fields,
  including aligned and misaligned variants.
- `package_Bfield_DensityWeight.py`: Ulrich density, cavity, temperature,
  observer transformations, Stokes integration, postprocessing, plotting,
  NPZ output, and POLARIS FITS diagnostics.
- `RADIATIVE_TRANSFER.md`: implemented transfer modes and Stokes conventions.

## Installation

```bash
git clone https://github.com/S-J-Lin/B-field-Density-Weighting.git
cd B-field-Density-Weighting
python -m pip install -e .
```

## Basic use

```python
import package_Bfield_DensityWeight as dw

config = dw.ModelConfig(
    quick_test=False,
    nx=100,
    ny=100,
    n_los=200,
    map_half_size_au=1600.0,
    los_half_size_au=2000.0,
    magnetic_field_model="polaris_style",
    torus_r_distance=100.0,
    magnetic_reference_radius_au=70.0,
    ratio=0.7,
    misalignment_angle_deg=30.0,
    q=1.02,
    inclination_deg=60.0,
    position_angle_deg=0.0,
    viewing_angle_deg=0.0,
)

results = dw.compute_polarization_maps(config)
npz_path, png_path = dw.save_outputs(*results, config)
```

The return order is:

```python
I, Q, U, P, polarization_fraction, PA_E, PA_B, x_sky, y_sky = results
```

`I`, `Q`, `U`, `P`, `polarization_fraction`, `PA_E`, and `PA_B` have shape
`(nx, ny)`. The 3D observer grid has shape `(nx, ny, n_los)`, so image
resolution and LOS sampling are independent.

## Magnetic-field models

Choose one of:

```python
config.magnetic_field_model = "polaris_style"      # misaligned power-law
config.magnetic_field_model = "hourglass"          # misaligned hourglass
config.magnetic_field_model = "polaris_aligned"    # common field axis
config.magnetic_field_model = "hourglass_aligned"  # common field axis
```

For the hourglass model:

```python
config.hourglass_alpha_cm2 = 1.0e-33
config.hourglass_core_radius_au = 9282.0  # np.inf applies it everywhere
```

`ratio` controls the toroidal-to-poloidal amplitude. `anti_rotate=True`
reverses only the toroidal handedness.

## Density and temperature

The current defaults match the audited HOPS-370 setup:

- Ulrich rotating-collapse envelope
- inner/outer radii: `0.1` and `2000 au`
- centrifugal radius: `61.9 au`
- bipolar cavity enabled with factor `0.33`, `xi=1.12`, and `z0=1 au`
- `T(r) = 1000 (r / 1 au)^-0.35 K`
- wavelength `1.0 mm` (`299.792458 GHz`)

Density orientation inherits the observer geometry when these are `None`:

```python
config.density_inclination_deg = None
config.density_position_angle_deg = None
config.density_viewing_angle_deg = None
```

A supplied temperature cube must have shape `(nx, ny, n_los)`:

```python
results = dw.compute_polarization_maps(config, temperature_cube=temperature)
```

## Transfer modes

```python
config.radiative_transfer_mode = "density_weighted"  # historical rho weighting
config.radiative_transfer_mode = "thin"              # rho kappa B_nu(T)
config.radiative_transfer_mode = "scalar"            # common scalar attenuation
```

The full 4x4 polarized Stokes propagation matrix is not implemented. See
`RADIATIVE_TRANSFER.md` for equations and limitations.

## Coordinate and Stokes conventions

- Internal images use `(x, y)` array ordering; display with `values.T` in
  `imshow`.
- `+x_sky` points right, `+y_sky` points up, and `+z_los` points toward the
  observer.
- `inclination_deg=0` places the original `+z` axis along the LOS.
- `position_angle_deg` rotates in the plane of the sky.
- `viewing_angle_deg` rotates about the original model `+z` axis before the
  inclination transform.
- Q/U encode the thermal E-vector; `PA_B = PA_E + 90 deg` modulo 180 degrees.

Use pixel-center sampling compatible with the POLARIS detector via:

```python
config.polaris_center_sampling = True
```

## Native and processed stages

```python
stages = dw.compute_polarization_maps(config, return_stages=True)
native = stages["native"]
processed = stages["processed"]
```

`native` is immediately after LOS integration. `processed` is after optional
rotation, beam convolution, and resizing. I/Q/U are processed separately; P
and PA are calculated afterward.

## Compare with POLARIS FITS

```python
report = dw.diagnose_against_polaris_fits(
    config,
    "polaris_detector_nr0001.fits",
    wavelength_index=0,
    search_transformations=False,
)
```

Available diagnostics include normalized I/Q/U residuals, Q/U correlations,
non-negative common amplitude fitting, axial PA residuals with independent
low-P masks, LOS convergence, and per-ray DW contribution tables. Convention
transformation searches are diagnostic only and should not be used to force a
physical match.

## Output files

`save_outputs()` writes a PNG and an NPZ. The NPZ includes the full numerical
maps, sky axes, model parameters, transfer settings, coordinate convention,
and ray-order metadata. Display zoom affects only the PNG and does not crop the
saved numerical maps.

Generated output, caches, and local environments are excluded by `.gitignore`.
