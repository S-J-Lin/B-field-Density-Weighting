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

### POLARIS-style power-law poloidal model

The POLARIS-related models (`polaris_style` and `polaris_aligned`) use the
historically named `torus_r_distance`. In the implementation this parameter is
the poloidal field-line curvature scale, not the outer radius of a region that
contains toroidal field. Its radius-dependent value is

```math
R_{\rm pol}(r) = R_{\rm torus}
\left(\frac{r}{r_0}\right)^q,
\qquad
r = \sqrt{x'^2+y'^2+z'^2},
\qquad
R_{\rm cyl}=\sqrt{x'^2+y'^2}.
```

Here `R_torus = torus_r_distance`, `r0 = magnetic_reference_radius_au`, and
`q` controls how the curvature scale changes with spherical radius. The local
poloidal angle used by the code is

```math
\theta =
\begin{cases}
\mathrm{atan2}(z', R_{\rm pol}-R_{\rm cyl}),
    & R_{\rm cyl}>R_{\rm pol},\\
\mathrm{atan2}(z', R_{\rm cyl}-R_{\rm pol}),
    & R_{\rm cyl}\le R_{\rm pol},
\end{cases}
```

with

```math
\mathbf B_{\rm pol}' = B_0
\left(-\sin\theta\frac{x'}{R_{\rm cyl}},
      -\sin\theta\frac{y'}{R_{\rm cyl}},
       \cos\theta\right).
```

### Hourglass poloidal model

The hourglass models replace only the poloidal component with

```math
\mathbf B_{\rm HG}' = B_0
\left(\alpha x'z'e^{-\alpha z'^2},
      \alpha y'z'e^{-\alpha z'^2},
      1\right).
```

The configured `hourglass_alpha_cm2` is converted internally from `cm^-2` to
`au^-2`. If `hourglass_core_radius_au` is finite, the code uses the hourglass
formula inside that spherical radius and the uniform poloidal field
`B_pol' = B0 (0, 0, 1)` outside it.

```python
config.hourglass_alpha_cm2 = 1.0e-33
config.hourglass_core_radius_au = 9282.0  # np.inf applies it everywhere
```

### Shared toroidal component

Both poloidal families add the same toroidal component:

```math
\mathbf B_{\rm tor} = B_0\,f_{\rm tor}
\left(-\sin\phi,\cos\phi,0\right)\,s(z),
```

where `f_tor = ratio`, `phi = atan2(y,x)`, and the midplane sign is
`s(z)=+1` for `z>=0` and `s(z)=-1` for `z<0`. In the misaligned models this
toroidal component and its flip plane use the original model `z` axis. In the
aligned models they use the shared rotated axis (`z_rot`).

`anti_rotate=True` reverses only this toroidal component; it does not reverse
or otherwise change the poloidal field.

### Aligned versus misaligned parameters

The distinction concerns the relationship between the poloidal and toroidal
axes, not whether the final model is viewed at an inclination.

| Model | Axis geometry | MCMC-varying magnetic/view parameters |
|---|---|---|
| `polaris_style` | Poloidal axis tilted by `misalignment_angle_deg`; toroidal axis remains original `+z` | `torus_r_distance`, `ratio`, `misalignment_angle_deg`, `q`, observer `inclination_deg`, observer `viewing_angle_deg` |
| `hourglass` | Hourglass poloidal axis tilted by `misalignment_angle_deg`; toroidal axis remains original `+z` | `log10(hourglass_alpha_cm2)`, `ratio`, `misalignment_angle_deg`, observer `inclination_deg`, observer `viewing_angle_deg` |
| `polaris_aligned` | Poloidal and toroidal components share the axis set by `field_inclination_deg` | `torus_r_distance`, `ratio`, `field_inclination_deg`, `q` |
| `hourglass_aligned` | Hourglass poloidal and toroidal components share the axis set by `field_inclination_deg` | `log10(hourglass_alpha_cm2)`, `ratio`, `field_inclination_deg` |

For the aligned models, `misalignment_angle_deg` is fixed to zero and no
physical-phi solution is needed. In the current aligned MCMC scripts the
observer orientation is fixed separately while `field_inclination_deg` is
fitted. In the misaligned scripts, `inclination_deg` and `viewing_angle_deg`
describe the observer transformation of the complete model. These two
inclination parameters must not be treated as interchangeable.

Example parameters:

```python
config.torus_r_distance = 100.0
config.magnetic_reference_radius_au = 70.0
config.ratio = 0.7
config.q = 1.02
config.misalignment_angle_deg = 30.0
```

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

### HH211 flattened power-law density

Select the HH211-style density with:

```python
config.density_model = "flattened_power_law"  # aliases: "flatten", "hh211"
```

The implemented intrinsic profile is

```math
\rho(r,\theta)=\rho_0
\left(\frac{r}{r_0}\right)^p
\sin^f\!\theta.
```

The reference value is configured as an H2 number density `n0` in `cm^-3` and
converted internally to the mass density required by the thermal-transfer code:

```math
\rho_0=n_0\,\mu\,m_{\rm H}.
```

The HH211 parameters supplied with this implementation are:

```python
config.density_inner_radius_au = 0.1
config.density_outer_radius_au = 1881.0
config.density_flatten_reference_number_cm3 = 6.2e8
config.density_flatten_reference_radius_au = 20.0
config.density_flatten_power_index = -1.5
config.density_flatten_factor_index = 1.0
config.density_flatten_mean_molecular_weight = 2.8
config.density_cavity_enabled = False
```

At `r=r0` in the equatorial plane, these values give
`rho0 = 2.905296e-15 g cm^-3`. The profile is zero outside the configured
inner/outer boundaries. Magnetic-field selection is independent of density
selection, so this density can be combined with any of the four field models.

A supplied temperature cube must have shape `(nx, ny, n_los)`:

```python
results = dw.compute_polarization_maps(config, temperature_cube=temperature)
```

## Transfer modes

> **Testing-stage warning:** The radiative-transfer approximation is still
> being validated and should not be treated as a fully realistic or fully
> POLARIS-equivalent calculation. In current comparisons with POLARIS, some
> fitted parameter values differ by approximately 20–40%. The discrepancy is
> model- and configuration-dependent; it is not a universal uncertainty bound.
> Results should therefore be checked against a full radiative-transfer model
> before physical interpretation or publication.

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
