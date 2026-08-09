# Simplified thermal-dust radiative transfer

> **Testing-stage warning:** This implementation is still under validation and
> does not yet reproduce every part of the physical treatment used by a full
> radiative-transfer code. In current comparisons with POLARIS, some fitted
> parameter values differ by approximately 20–40%. The size and direction of
> the discrepancy depend on the model and configuration, so this range must not
> be interpreted as a universal error bar. Use the implementation for testing
> and rapid model exploration, and validate scientific results against POLARIS
> or another full radiative-transfer calculation.

`package_Bfield_DensityWeight.py` provides three integration modes while using
the same density, magnetic field, and viewing transformations.

```python
import package_Bfield_DensityWeight as dw

config = dw.ModelConfig(
    quick_test=False,
    nx=100,
    ny=100,
    n_los=200,
    radiative_transfer_mode="thin",  # density_weighted, thin, or scalar
    observing_frequency_hz=299.792458e9,  # 1.0 mm
    observing_wavelength_m=1.0e-3,
    temperature_profile="power_law",
    temperature_reference_k=1000.0,
    temperature_reference_radius_au=1.0,
    temperature_power_law_index=-0.35,
    kappa_I_cm2_g=1.0,
    kappa_P_cm2_g=1.0,
    p0=0.15,
    f_align=1.0,
)

results = dw.compute_polarization_maps(config)
I, Q, U, P, polarization_fraction, PA_E, PA_B, x_sky, y_sky = results
```

`kappa_I_cm2_g` and `kappa_P_cm2_g` are mass opacities and the Ulrich model
returns mass density in g cm^-3. LOS cell widths are converted from au to cm.
`p0` is an explicit intrinsic polarization efficiency and `f_align` is the
alignment efficiency. Thus the implemented polarized coefficient is
`kappa_P * p0 * f_align`. Set `p0=1` if a supplied `kappa_P` already includes
the full intrinsic polarization efficiency.

## Spatially varying temperature

Supply an observer-grid cube with shape `(nx, ny, n_los)`:

```python
temperature = ...  # kelvin, shape (100, 100, 200)
results = dw.compute_polarization_maps(config, temperature_cube=temperature)
```

All values must be finite and positive. The code evaluates the full frequency
Planck function `B_nu(T)` in cgs units.

## Scalar optical depth

```python
config.radiative_transfer_mode = "scalar"
config.kappa_ext_cm2_g = 1.0  # None uses kappa_I_cm2_g
results = dw.compute_polarization_maps(config)
```

Cells are traversed from negative `z_los` to positive `z_los`, i.e. far side
to near side toward the observer. The same scalar attenuation is applied to
I, Q, and U. This is not full polarized transfer.

## POLARIS Stokes convention

The observer basis is `(x_sky, y_sky, z_los)`, with `+z_los` toward the
observer. Thermal Q/U encode the E-vector:

```text
cos(2 phi) = (By^2 - Bx^2) / (Bx^2 + By^2)
sin(2 phi) = -2 Bx By / (Bx^2 + By^2)
PA_E = 0.5 atan2(U,Q)
PA_B = PA_E + 90 degrees  (axial modulo 180 degrees)
```

Consequently B along +x gives Q<0, B along +y gives Q>0, and B at +45 degrees
gives U<0.

## Post-integration image operations

Optional rotation, resizing, and beam convolution are configured using
`postprocess_rotation_deg`, `postprocess_nx/ny`, and
`beam_sigma_x/y_pixels`. These operations are applied only after LOS
integration. I, Q, and U are processed separately; P, fraction, and PA are
derived afterward. The audited POLARIS fitting order is selected with
`postprocess_sequence="rotate_beam_resize"`,
`postprocess_rotation_order=5`, and `postprocess_resize_order=1`. The older DW
order remains available as `postprocess_sequence="rotate_resize_beam"`.

## Diagnostic comparison

```python
report = dw.compare_density_and_transfer_models(
    config,
    output_path="density_vs_thin.png",
    temperature_cube=temperature,
)
print(report)
```

The figure compares I, Q, U, polarized intensity, polarization fraction, and
PA_B, and shows the axial PA difference. The report counts large PA differences
that coincide with near-zero polarized intensity, where PA is ill-defined.

## POLARIS matching diagnostics

The active audited server setup uses `Rc=61.9 au`, the HOPS-370 cavity,
`lambda=1 mm`, a 100x100 detector covering 3200 au, and the spherical
temperature power law. These are now the package defaults.

Run the identity-convention one-change sequence (no flip/rotation/sign search):

```python
report = dw.diagnose_matching_sequence(config, "polaris_detector.fits")
metrics = report["summary"]
```

Run uniform-LOS convergence separately:

```python
convergence = dw.diagnose_los_convergence(
    config, n_los_values=(200, 400, 800, 399, 401)
)
```

Select the maximum valid PA-residual pixel and inspect its DW ray:

```python
pixels = dw.select_pa_diagnostic_pixels(dw_maps, polaris_maps)
ix, iy = pixels["maximum_abs_delta_PA_xy"]
ray = dw.trace_dw_ray(config, ix, iy)
```

Load an explicit FITS quantity plane after confirming its meaning from the
matching POLARIS source/header:

```python
tau = dw.load_polaris_quantity_fits(
    "polaris_detector.fits", quantity_index=4
)["values"]
```

`trace_dw_ray` reports the regular DW samples only. It does not fabricate
POLARIS spherical-cell boundaries or exact ray segment lengths.

## Stage 3 (not implemented)

Full POLARIS transfer evolves `(I,Q,U,V)` through `dS/ds = j - K S`. The
off-diagonal propagation matrix contains linear dichroic I-to-Q/U coupling and
circular/birefringent Q/U-to-V coupling. It requires the corresponding dust
coefficients and a matrix ODE or exponential solver; scalar attenuation is not
equivalent to this calculation.
