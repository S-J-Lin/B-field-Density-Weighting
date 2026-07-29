# B-field Density Weighting

Fast, approximate dust-polarization maps from a three-dimensional density
distribution and magnetic-field model. The calculation assumes optically thin
emission and integrates density-weighted Stokes parameters along a regular
observer-frame line of sight.

This is intended for rapid model exploration. It is not a replacement for a
full POLARIS radiative-transfer calculation.

## Included modules

- `package_Bfield.py`: poloidal/toroidal magnetic-field models.
- `package_Bfield_DensityWeight.py`: observer-frame sampling, density model,
  Stokes integration, plotting, diagnostics, and NPZ/PNG output.

The default field used by the density-weighting module is
`B_field_plot_polaris_style`.

## Installation

Clone the repository and install it in editable mode:

```bash
git clone https://github.com/S-J-Lin/B-field-Density-Weighting.git
cd B-field-Density-Weighting
python -m pip install -e .
```

Editable installation means changes to the two Python modules are immediately
available without reinstalling.

## Quick diagnostic run

```bash
python -m package_Bfield_DensityWeight
```

The module runs lightweight convention tests before calculating a map. Its
default `quick_test=True` setting uses the smaller quick-test grid configured in
`ModelConfig`.

## Generate a 100 x 100 map

```python
import package_Bfield_DensityWeight as dw

config = dw.ModelConfig(
    quick_test=False,
    nx=100,
    ny=100,
    n_los=200,

    model_radius_au=4000.0,
    map_half_size_au=4000.0,
    los_half_size_au=4000.0,
    density_outer_radius_au=4000.0,

    # The numerical grid remains +/-4000 au; the PNG displays +/-3200 au.
    plot_half_size_au=3200.0,

    inclination_deg=90.0,
    position_angle_deg=0.0,
    viewing_angle_deg=0.0,

    ratio=0.0,
    misalignment_angle_deg=0.0,
    q=1.05100208,

    vector_stride=3,
    vector_scale=5.0,
)

results = dw.compute_polarization_maps(config)
npz_path, png_path = dw.save_outputs(*results, config)

print(npz_path)
print(png_path)
```

The final products `I`, `Q`, `U`, `P`, `polarization_fraction`, `PA_E`, and
`PA_B` have shape `(nx, ny)`. The line-of-sight resolution is independently
controlled by `n_los`.

## Viewing-angle conventions

The observer frame is:

- `x_sky`: image horizontal direction.
- `y_sky`: image vertical/up direction.
- `z_los`: line-of-sight direction; positive points toward the observer.

With every angle set to zero, model and observer coordinates are identical:
`+x_model` points right, `+y_model` points up, and `+z_model` points toward the
observer. Angles are then applied as follows:

- `inclination_deg=0`: the original model `+z` axis is along the line of sight.
- `inclination_deg=90`: the original model `+z` axis is in the plane of the sky.
- `position_angle_deg`: rotation about `z_los`. At an inclination of 90 degrees,
  PA=0 places the model `+z` axis along `+y_sky` (up), and PA=90 places it
  along `+x_sky` (right). Positive PA runs from image-up toward image-right.
- `viewing_angle_deg`: rotation about observer-frame `+y_sky`.
- `misalignment_angle_deg`: internal poloidal-field tilt used by the magnetic
  model; it is not an observer rotation.

The model-to-observer rotation order is:

```text
R_observer = Ry_sky(viewing_angle)
             @ Rz_los(-position_angle)
             @ Rx_model(-inclination)
```

Positive inclination moves the original model `+z` axis toward `+y_sky` when
PA and viewing angle are zero. Negative inclination moves it toward
`-y_sky`.

### Misalignment and inclination degeneracy

`B_field_plot_polaris_style` applies `misalignment_angle_deg` to the poloidal
field internally about the model x axis. With `position_angle_deg=0` and
`viewing_angle_deg=0`, positive misalignment and positive inclination act in
the same rotational direction on the poloidal component. For a purely
poloidal model (`ratio=0`), the observable poloidal tilt is therefore:

```text
effective_poloidal_tilt = misalignment_angle_deg + inclination_deg
```

For example, these configurations produce the same polarization map up to
floating-point error when the density is spherically symmetric:

```text
misalignment=30 deg, inclination=60 deg
misalignment= 0 deg, inclination=90 deg
```

This degeneracy generally does not hold when `ratio > 0`. In the current
POLARIS-style implementation, misalignment tilts only the poloidal component,
while inclination rotates the complete poloidal+toroidal field into the
observer frame. Polarization position angles also have the usual 180-degree
ambiguity.

## Magnetic-field parameters

```python
from package_Bfield import B_field

field = B_field(
    mag_field_strength=1.0,
    torus_r_distance=100.0,
    ratio=0.5,
    inclination_angle=0.0,
)

Bx, By, Bz = field.B_field_plot_polaris_style(
    position=(x, y, z),
    r0=4000.0,
    misalignment_angle_deg=0.0,
    q=1.05100208,
    anti_rotate=False,
)
```

`ratio` is the toroidal-to-poloidal field ratio. Setting `ratio=0` produces a
purely poloidal field.

## NPZ products

Each saved NPZ contains:

- `I`, `Q`, `U`, `P`
- `polarization_fraction`
- `PA_E`, `PA_B` in radians
- `x_sky`, `y_sky` in au
- `ratio`, `q`, `inclination_deg`, `position_angle_deg`,
  `viewing_angle_deg`, `misalignment_angle_deg`, and `plot_half_size_au`
- `coordinate_convention`, currently `x_right_y_up_z_toward_observer`

The NPZ keeps the complete numerical map even when `plot_half_size_au` crops the
displayed PNG.

## Plot an NPZ in Jupyter without saving

```python
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

data = np.load("path/to/output.npz")
I, Q, U = data["I"], data["Q"], data["U"]
PA_B = data["PA_B"]
x_sky, y_sky = data["x_sky"], data["y_sky"]

stride = 3
vector_scale = 5.0
half_size = float(data["plot_half_size_au"])
I_norm = I / np.nanmax(I)

fig, ax = plt.subplots(figsize=(8, 8))
image = ax.imshow(
    I_norm.T,
    origin="lower",
    extent=[x_sky[0], x_sky[-1], y_sky[0], y_sky[-1]],
    cmap="inferno",
    aspect="equal",
)

xx, yy = np.meshgrid(x_sky, y_sky, indexing="ij")
xp, yp = xx[::stride, ::stride], yy[::stride, ::stride]
angle = PA_B[::stride, ::stride]
valid = (
    np.isfinite(angle)
    & (I[::stride, ::stride] > 1e-8)
    & (np.abs(xp) <= half_size)
    & (np.abs(yp) <= half_size)
)

length = vector_scale * 0.01 * (x_sky[-1] - x_sky[0])
dx = 0.5 * length * np.cos(angle)
dy = 0.5 * length * np.sin(angle)
start = np.column_stack([xp[valid] - dx[valid], yp[valid] - dy[valid]])
end = np.column_stack([xp[valid] + dx[valid], yp[valid] + dy[valid]])
ax.add_collection(LineCollection(np.stack([start, end], axis=1), colors="white"))

ax.set(xlim=(-half_size, half_size), ylim=(-half_size, half_size),
       xlabel="x_sky [au]", ylabel="y_sky [au]")
fig.colorbar(image, ax=ax, label="Normalized I")
plt.show()
```

The transpose in `I_norm.T` converts the internal `(x, y)` array convention to
the `(row=y, column=x)` convention expected by `imshow`.

## Approximation limitations

The current calculation does not include optical depth, dust-temperature
weighting, wavelength-dependent opacity, radiative-alignment torques,
density-dependent grain alignment, or beam convolution.
