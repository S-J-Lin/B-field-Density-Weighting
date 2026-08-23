# Simplified thermal-dust radiative transfer

`package_Bfield_DensityWeight.py` provides four distinct line-of-sight Stokes
calculations while using exactly the same density model, magnetic-field model,
coordinate transformations, and observer convention.

```python
import package_Bfield_DensityWeight as dw

config = dw.ModelConfig(
    quick_test=False,
    nx=100,
    ny=100,
    n_los=200,
    radiative_transfer_mode="thin",
    observing_wavelength_m=1.0e-3,
    observing_frequency_hz=None,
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
```

## Mode switch

`radiative_transfer_mode` accepts:

- `"density_weighted"`: unchanged historical approximation;
- `"thin"`: optically thin thermal-emissivity weighting;
- `"rt_weighted"`: alias for `"thin"`;
- `"scalar"`: thermal emissivity with identical scalar extinction of I/Q/U;
- `"linear_rt"`: thermal emissivity with scalar and linear dichroic extinction.

The default `"thin"` mode is recommended for MCMC when optical depth is small.
`"linear_rt"` is intended for moderately optically thick sightlines or for
testing the importance of dichroic foreground propagation.

## Unchanged Stokes and coordinate convention

The observer basis is `(x_sky, y_sky, z_los)`, with `+z_los` pointing toward
the observer. Cells are traversed from negative to positive `z_los`, from the
far side to the near side. The implementation retains

```text
sin(gamma)^2 = (Bx^2 + By^2) / |B|^2
cos(2 chi_E) = (By^2 - Bx^2) / (Bx^2 + By^2)
sin(2 chi_E) = -2 Bx By / (Bx^2 + By^2)
PA_E = 0.5 atan2(U,Q)
PA_B = PA_E + 90 degrees  (axial modulo 180 degrees)
```

Thus projected B along +x gives Q<0, projected B along +y gives Q>0, and
projected B at +45 degrees gives U<0. The magnetic-field functions and all
coordinate rotations are shared unchanged by every transfer mode.

## Historical density weighting

The `density_weighted` mode deliberately contains no Planck, opacity,
alignment, or extinction term:

```text
j_I = rho
j_Q = p0 * rho * sin(gamma)^2 * cos(2 chi_E)
j_U = p0 * rho * sin(gamma)^2 * sin(2 chi_E)

I = sum_i j_I,i * Delta_s_i
Q = sum_i j_Q,i * Delta_s_i
U = sum_i j_U,i * Delta_s_i
```

Its units are arbitrary. It remains the exact historical baseline for angle
and morphology comparisons.

## Optically thin thermal emission

Both `thin` and `rt_weighted` use

```text
j_I = rho_d * kappa_I * B_nu(T_d)
j_Q = rho_d * kappa_P * B_nu(T_d) * p0 * f_align
      * sin(gamma)^2 * cos(2 chi_E)
j_U = rho_d * kappa_P * B_nu(T_d) * p0 * f_align
      * sin(gamma)^2 * sin(2 chi_E)

(I,Q,U) = sum_i (j_I,j_Q,j_U)_i * Delta_s_i.
```

`B_nu` is the exact Planck function

```text
B_nu(T) = 2 h nu^3 / [c^2 (exp(h nu / k_B T) - 1)].
```

Density is in g cm^-3, opacity is cm^2 g^-1, and LOS widths are converted from
au to cm. A spatially constant opacity or `p0` changes amplitudes but not PA.
Spatial temperature, inclination, or alignment variations can change PA by
reweighting differently oriented cells.

## Scalar optical depth

`scalar` solves the same independent equation for each of I, Q, and U:

```text
dX/ds = j_X - alpha_I X,
alpha_I = rho_d * kappa_ext.
```

For constant coefficients within a cell,

```text
X_out = X_in exp(-alpha_I Delta_s)
      + j_X [1-exp(-alpha_I Delta_s)] / alpha_I.
```

The zero-opacity limit is `X_out=X_in+j_X Delta_s`.
`kappa_ext_cm2_g=None` uses `kappa_I_cm2_g`. Common scalar attenuation changes
the relative visibility of far and near structures, but it does not contain
dichroic I-to-Q/U conversion.

## Linear dichroic transfer

`linear_rt` implements the I/Q/U subset of the POLARIS propagation matrix:

```text
d/ds [I,Q,U]^T = [j_I,j_Q,j_U]^T - K [I,Q,U]^T,

K = [[alpha_I, alpha_P c, alpha_P s],
     [alpha_P c, alpha_I, 0],
     [alpha_P s, 0, alpha_I]],

c = cos(2 chi_E),
s = sin(2 chi_E),
alpha_I = rho_d * kappa_ext,
alpha_P = rho_d * kappa_P_ext * p0 * f_align * sin(gamma)^2.
```

`kappa_P_ext_cm2_g=None` uses `kappa_P_cm2_g`. At the intended long
wavelengths this treats polarized extinction as absorption-dominated. The code
requires

```text
kappa_P_ext * p0 * f_align <= kappa_ext
```

so both normal-mode extinction coefficients remain non-negative.

For each cell, Q/U are rotated into the local projected-field basis:

```text
Q_parallel = c Q + s U
U_perp = -s Q + c U.
```

The matrix then separates exactly into

```text
d(I+Q_parallel)/ds = (j_I+j_Q_parallel)
                     - (alpha_I+alpha_P)(I+Q_parallel)

d(I-Q_parallel)/ds = (j_I-j_Q_parallel)
                     - (alpha_I-alpha_P)(I-Q_parallel)

dU_perp/ds = j_U_perp - alpha_I U_perp.
```

Each mode uses the analytic constant-cell solution and is rotated back to
detector Q/U. This includes foreground attenuation, differential extinction,
I<->Q/U conversion, and changing projected field orientation from cell to
cell. It avoids a matrix exponential or numerical ODE solver and retains
O(nx * ny * n_los) scaling.

## Parameter meanings

- `kappa_I_cm2_g`: total thermal-emission absorption opacity used in `j_I`;
- `kappa_P_cm2_g`: polarized thermal-emission opacity used in `j_Q/j_U`;
- `kappa_ext_cm2_g`: scalar propagation opacity; `None` uses `kappa_I_cm2_g`;
- `kappa_P_ext_cm2_g`: differential linear-extinction opacity; `None` uses
  `kappa_P_cm2_g`;
- `p0`: intrinsic polarization efficiency; if `None`, uses
  `intrinsic_polarization_fraction`;
- `f_align`: aligned-grain efficiency in [0,1];
- `use_cos2_gamma`: enables the existing `sin(gamma)^2` projection factor;
- `temperature_cube`: optional observer-grid temperature cube in kelvin;
- `observing_frequency_hz` / `observing_wavelength_m`: one may be set, or both
  may be supplied if mutually consistent.

If `kappa_P_cm2_g` already includes the complete intrinsic polarization
efficiency, use `p0=1` and `f_align=1` to avoid applying it twice.

## Spatially varying temperature

Supply an observer-grid cube with shape `(nx, ny, n_los)`:

```python
temperature = ...  # kelvin
results = dw.compute_polarization_maps(config, temperature_cube=temperature)
```

Otherwise `temperature_profile="constant"` uses `dust_temperature_k`, while
`temperature_profile="power_law"` evaluates

```text
T(r) = T0 * (r/r0)^q_T.
```

All supplied temperatures must be finite and positive.

## Post-integration operations

Spatial rotation, beam convolution, and resizing are applied to I, Q, and U
only after LOS transfer. P, fraction, and PA are derived afterward. Never
convolve or interpolate PA directly. `postprocess_sequence="rotate_beam_resize"`
matches the audited fitting pipeline; `"rotate_resize_beam"` retains the older
sequence.

## Tests

Run the analytic suite with an environment containing NumPy:

```bash
python -m unittest discover -s tests -v
```

The tests cover the zero-opacity thin limit, density/thin PA equivalence under
uniform thermal weighting, scalar and dichroic analytic slabs, the
`I+/-Q_parallel` normal modes, layer-order effects at moderate optical depth,
the `rt_weighted` alias, and the existing Q/U and E/B conventions.

## Repeated-evaluation performance

For local MCMC, prepare parameter-invariant geometry, density, and thermal
weights once per worker:

```python
context = dw.prepare_polarization_context(config)

def model_for_parameters(step_config):
    return dw.compute_polarization_maps(
        step_config,
        prepared_context=context,
        verbose=False,
    )
```

The context deliberately does **not** cache the magnetic field, Stokes source
terms, RT integration, LOS state, postprocessing, or likelihood. Magnetic
parameters such as `torus_r_distance`, `ratio`, `field_inclination_deg`,
`misalignment_angle_deg`, `q`, and `anti_rotate` may change between calls.
Changing the grid, observer transform, density, temperature, or wavelength
invalidates the signature and raises an error instead of silently reusing stale
arrays.

For a fixed supplied temperature cube, pass it when preparing the snapshot:

```python
context = dw.prepare_polarization_context(config, temperature_cube=fixed_T)
```

Leave `config.temperature_cube=None` when using this explicit snapshot. Each
100x100x200 context occupies about 48 MiB. With process-based MCMC, construct it
once in each worker initializer, or before `fork` when copy-on-write sharing is
available; do not pass it as an argument with every likelihood task.

Run the numerical-equivalence and performance benchmark with:

```bash
python tools/benchmark_polarization_performance.py --repeats 5
```

## Deliberately omitted POLARIS physics

This implementation does not include:

- Stokes V;
- circular birefringence or Q/U/V conversion;
- polarized scattering;
- stochastic heating;
- integration over grain size or composition;
- a Monte Carlo dust-temperature or alignment calculation;
- arbitrary within-cell gradients.

These omissions keep the calculation suitable for MCMC. `linear_rt` should be
described as the linear-dichroic thermal subset of POLARIS, not as a complete
POLARIS replacement.
