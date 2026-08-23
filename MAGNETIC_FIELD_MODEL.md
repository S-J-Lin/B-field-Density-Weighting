# Analytic magnetic-field models for protostellar polarization

## Recommendation

Use the **algebraic flux-function hourglass plus a smooth axisymmetric toroid**
implemented in `analytic_magnetic_field.py`.  It is analytic, exactly
divergence-free, finite everywhere, inexpensive on NumPy grids, independently
orients the poloidal and rotation axes, and has algebraic rather than abruptly
straight outer field lines.  It is a new phenomenological prescription, not a
magnetostatic or force-free equilibrium.  That distinction matters: it is an
efficient morphology model for polarization fitting, not a dynamical solution.

## Candidate comparison

| Model | Natural coordinates and definition | Solenoidal? | Regularity | Main controls | Assessment for fitting |
|---|---|---:|---|---|---|
| Unit-tangent parabolas | Cylindrical; prescribe field lines such as `z=z0+C R^2` and normalize their tangents | Usually no: an arbitrary magnitude violates flux conservation | Axis can require special handling | `C` controls one curvature scale | Very fast, but rigid outer shape and no guaranteed divergence control |
| Generalized parabolic flux surfaces | Cylindrical; set `Psi=Psi[R/(1+(|z|/h)^n)]`, then differentiate | Yes if smooth `Psi` is used | `abs(z)` or non-even powers can create a midplane cusp | `h,n`, flux profile | Flexible and fast, but careful smoothing is essential |
| Ewertowski--Basu current/vector-potential expansion | Cylindrical; an azimuthal vector potential expanded in Bessel modes for an equatorially concentrated current | Yes | Smooth for a smooth current; finite cylindrical fitting domain | current width, radial domain, mode coefficients, background field | Physically motivated hourglass and excellent benchmark; Bessel sums and correlated coefficients are slower for MCMC ([paper](https://arxiv.org/abs/1302.6913)) |
| Gaussian flux-function hourglass | Cylindrical; `Psi=(B0/2)R^2/[1+p exp(-s/2)]` | Yes | Entirely smooth and finite | `p, Rp, Zp` | Very fast, but becomes exponentially straight outside the pinch region |
| **Algebraic flux-function hourglass (recommended)** | Cylindrical in the poloidal frame; equations below | **Yes** | **Smooth and finite everywhere** | `B0,p,Rp,Zp,m` | Fastest flexible option here; curved tails, simple priors, robust rotations |
| Grad--Shafranov / self-similar field | Spherical or cylindrical; e.g. `Psi=r^nu f(theta)` from an equilibrium or similarity ODE | Yes | Frequently singular at the origin and requires tabulated angular functions | similarity index, mass-to-flux/support parameters | More physical, but costlier and less phenomenologically independent; magnetized collapse/toroid models naturally generate pinching ([Galli--Shu record](https://cir.nii.ac.jp/crid/1363951794207927424), [collapse example](https://arxiv.org/abs/astro-ph/0311376)) |
| Regularized split-monopole plus background | Spherical; construct a softened radial flux and add uniform `Bz` | Yes when built from a flux function/vector potential | Softening removes the origin singularity but changes the physical solution | split flux, softening radius, background | Strong central pinch, but tends toward radial topology and can imprint excessive central curvature |
| Lundquist / force-free helix | Cylindrical; `BR=0`, `Bphi=B0 J1(alpha R)`, `Bz=B0 J0(alpha R)` | Yes and force-free | Regular on-axis; oscillatory at large radius | `B0,alpha`, boundary radius | Elegant helix but not an hourglass and has no natural midplane reversal ([summary](https://www.maths.dur.ac.uk/users/anthony.yeates/posts/winding-lundquist.html)) |
| Phenomenological helical field | Any flux-function poloid plus axisymmetric `Bphi(R,z)` | Yes | Regular if `Bphi=O(R)` on-axis | all poloidal controls plus toroidal envelope | This is the recommended composite; generally not force-free, which is acceptable for an envelope morphology model |

The Ewertowski--Basu construction is the strongest standard alternative: it
derives a smooth hourglass from currents concentrated near, but not restricted
to, the equatorial plane.  The proposed algebraic model trades that explicit
current interpretation for fewer parameters and faster repeated evaluation.

## Recommended formulation and derivation

### 1. Poloidal field in its intrinsic frame

Let `(R,phi,z)` be cylindrical coordinates around the poloidal axis and define

```text
s = R^2/Rp^2 + z^2/Zp^2
G = (1+s)^(-m/2)
F = 1/(1+p G)
Psi(R,z) = (B0/2) R^2 F(R,z).
```

`Psi` is the poloidal magnetic-flux function and is equivalent to choosing the
regular vector potential `A_phi=Psi/R`.  The field is

```text
B_R = -(1/R) dPsi/dz = -(B0/2) R F_z
B_z =  (1/R) dPsi/dR = B0 [F + (R/2) F_R]
B_phi = 0,
```

where

```text
F_R = [p m R/Rp^2] (1+s)^(-m/2-1)/(1+pG)^2
F_z = [p m z/Zp^2] (1+s)^(-m/2-1)/(1+pG)^2.
```

Above the midplane, `F_z>0`, hence `B_R<0`: field lines bend toward the axis as
they approach `z=0`.  Below it the sign reverses.  The five parameters are:

- `B0`: asymptotic outer poloidal field strength.
- `p>=0`: pinch contrast; the axial central field is `B0/(1+p)`.
- `Rp`: cylindrical extent of the pinched region.
- `Zp`: vertical extent/aspect ratio of the pinched region.
- `m>0`: algebraic decay index. Small `m` leaves curved outer tails; large `m`
  localizes the curvature.

Solenoidality follows identically wherever mixed derivatives commute:

```text
div(B_pol) = (1/R)d(R B_R)/dR + dB_z/dz
           = -(1/R)d^2 Psi/(dR dz) + (1/R)d^2 Psi/(dz dR) = 0.
```

Near the axis, `Psi=O(R^2)`, `B_R=O(R)`, and `A_phi=O(R)`.  At the origin,
`B=(0,0,B0/(1+p))`.  Thus there is no division by zero or hidden axial
singularity.  The implementation directly evaluates `B_R/R`, avoiding even a
removable numerical `0/0`.

### 2. Toroidal field in the rotation frame

Around the independently specified rotation axis, use

```text
B_phi = B0 f_tor sqrt(e) (R/Rt) exp[-R^2/(2 Rt^2)]
        tanh(z/Hrev) exp[-z^2/(2 Zt^2)],
B_R = B_z = 0.
```

- `f_tor` is the characteristic toroidal amplitude relative to outer `B0`.
- `Rt` is the radius of the radial maximum before the vertical factor is
  applied.
- `Zt` is the vertical decay scale.
- `Hrev` is the thickness of the smooth reversal layer.  For a physically thin
  reversal choose it small but resolve it with several grid cells.

Because the field is axisymmetric and purely azimuthal,
`div(B_tor)=(1/R)dB_phi/dphi=0`.  Its `R` factor makes it finite and single-valued
on the axis; `tanh` makes it smooth, odd in `z`, and exactly zero at the
midplane.  The maximum is near—not at—the center, as regularity requires.

### 3. Misalignment and vector addition

Let `Qp` rotate local `+z` onto the poloidal axis and `Qr` rotate local `+z`
onto the rotation axis.  For a global position `x`,

```text
x_p = Qp^T x;  B_pol_global(x) = Qp B_pol_local(x_p)
x_r = Qr^T x;  B_tor_global(x) = Qr B_tor_local(x_r)
B_total = B_pol_global + B_tor_global.
```

Rigid rotations preserve divergence, and divergence is linear, so the total is
exactly solenoidal for any 3-D misalignment.  The helper
`axis_from_misalignment(angle, azimuth, rotation_axis)` supplies both the
misalignment angle and its otherwise necessary azimuth about the rotation axis.
Observer inclination and sky position angle occur only in `observer_rotation`;
they never enter the intrinsic field equations.

## Numerical verification

The supplied script evaluated a demanding case with `p=4`, `Rp=300`, `Zp=450`,
`f_tor=0.8`, and a 37-degree poloidal tilt at a nonzero tilt azimuth.  Central
finite differences were measured away from the outer two cells and normalized
as `(div B) Rp/Bmax`.

| Grid | Spacing | RMS normalized divergence | Maximum normalized divergence |
|---:|---:|---:|---:|
| 25^3 | 75.0 | 3.124e-3 | 1.305e-2 |
| 49^3 | 37.5 | 7.352e-4 | 3.431e-3 |
| 97^3 | 18.75 | 1.761e-4 | 8.617e-4 |

Halving the spacing reduces RMS error by factors 4.25 and 4.17, as expected for
the second-order diagnostic.  The nonzero values are discretization error, not
analytic monopoles.  The exact values are saved in
`magnetic_field_examples/divergence_convergence.csv`.

## Python use

```python
import numpy as np
from analytic_magnetic_field import (
    MagneticFieldParameters, PoloidalParameters, ToroidalParameters,
    axis_from_misalignment, total_magnetic_field,
)

rotation_axis = (0.0, 0.0, 1.0)
poloidal_axis = axis_from_misalignment(
    angle_deg=30.0, azimuth_deg=20.0, rotation_axis=rotation_axis
)
params = MagneticFieldParameters(
    poloidal=PoloidalParameters(
        B0=1.0, pinch_strength=3.0, pinch_radius=300.0,
        pinch_height=400.0, curvature_index=2.0,
    ),
    toroidal=ToroidalParameters(
        f_tor=0.6, radial_scale=200.0,
        vertical_scale=350.0, reversal_height=25.0,
    ),
    poloidal_axis=tuple(poloidal_axis),
    rotation_axis=rotation_axis,
)

x = np.linspace(-1000, 1000, 128)
points = np.stack(np.meshgrid(x, x, x, indexing="ij"), axis=-1)
B = total_magnetic_field(points, params)  # shape (128,128,128,3)
```

The module also exposes the requested modular functions:
`poloidal_field`, `toroidal_field`, `rotate_field_to_global_frame`, and
`total_magnetic_field`.  Inputs may be an `(...,3)` array or an `(x,y,z)` tuple.

## Degeneracies and fitting strategy

- **Pinch strength--pinch radius:** stronger localized pinching can resemble
  weaker broader pinching over a finite map.  Use maps extending beyond `Rp` or
  a prior tied to an independently estimated envelope radius.
- **Pinch radius--curvature index:** both control how quickly the field becomes
  outer-field dominated.  `Rp` shifts the turnover; `m` changes the tail slope.
  Fit both only if the data span inner and outer regimes.
- **`Rp`--`Zp`:** a projected aspect ratio can trade against observer
  inclination.  Retaining an explicit `Zp` is useful, but apply a moderately
  informative aspect-ratio prior.
- **Toroidal ratio--toroidal radius:** unresolved data mostly constrain an
  integrated toroidal contribution, so a high narrow component can mimic a low
  broad one.  Beam convolution strengthens this degeneracy.
- **Toroidal ratio--reversal height:** if the reversal layer is unresolved,
  `Hrev` has little independent information.  Fix it below the beam scale but
  above roughly two grid cells rather than sampling it freely.
- **Toroidal ratio--misalignment:** both can rotate projected polarization
  angles and create asymmetry.  Toroidal winding is odd across the rotation
  midplane; misalignment produces a coherent geometric tilt.  Fit both sides of
  the source jointly to exploit that parity difference.
- **Tilt angle--tilt azimuth--view geometry:** a 3-D angle alone does not specify
  a direction.  The tilt azimuth and observer orientation must be separate
  nuisance parameters; do not absorb them into intrinsic morphology.
- **Field sign and 180-degree polarization ambiguity:** dust polarization does
  not determine the vector sign, so opposite polarity/winding combinations can
  be observationally identical without Zeeman or Faraday information.

For an initial MCMC, fit `p, Rp, m, f_tor, Rt`, and the two tilt angles; fix or
tightly constrain `Zp/Rp`, `Zt/Rt`, and `Hrev` until the data justify releasing
them.  Compute Stokes parameters from the full 3-D vectors, convolve before
comparison, and report posterior correlations rather than only marginal errors.
