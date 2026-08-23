# astroplot

`astroplot` collects the plotting patterns repeated across the magnetic-field,
POLARIS, ALMA, and MCMC research scripts in this Study directory. It changes
presentation only. Forward models, Stokes integration, beam convolution,
likelihoods, debiasing choices, and uncertainty calculations remain in the
science code that owns them.

## Patterns found in the existing scripts

- FITS images are displayed with `origin="lower"`; intensity and PI commonly
  use `inferno`, Q/U use a diverging map, and axial PA maps use `twilight`.
- ALMA maps use WCSAxes when possible, with a pixel-coordinate fallback in
  exploratory plots.
- Intensity contours often use fixed noise multiples such as
  `[3, 9, 27, 81, 243] * rms`.
- Polarization directions are centered, headless line segments sampled every
  N pixels. Existing notebook `length` values are half-lengths.
- Angles increase counter-clockwise from image +x. Q/U encode the thermal
  E-vector; inferred B-field PA is E PA + 90 degrees modulo 180 degrees.
- Model arrays are `(x, y)` and are transposed before FITS/imshow display,
  whose indexing is `(row=y, column=x)`.
- Central source masks are rotated ellipses derived from the synthesized beam.
- Beam ellipses appear in a lower corner; compact colorbars appear on the right
  or top; most image panels are square and equal-aspect.
- MCMC work repeats walker traces, burn-in markers, 16/50/84 percentiles,
  posterior histograms, and optional corner plots.
- Publication rasters had mixed DPI values (90–200), motivating a 300-dpi
  minimum in `save_figure(..., publication=True)`.

## Installation

From `Python_Package`:

```bash
python -m pip install -e .
```

The package uses only the repository's existing core dependencies: NumPy,
Matplotlib, and Astropy. `corner` is imported only when `corner_plot` is used.

## Figure styles and output

```python
import matplotlib.pyplot as plt
from astroplot import style_context, save_figure

with style_context("single-column"):
    fig, ax = plt.subplots(constrained_layout=True)
    ax.plot(x, y)
    save_figure(fig, "figure_1", publication=True)
```

Available presets are `single-column`, `double-column`, `presentation`, and
`quick-look`. A filename without an extension produces PDF and 300-dpi PNG in
publication mode. A suffixed filename produces that format. Low-DPI
publication rasters raise an error instead of being written accidentally.

## FITS/WCS images, contours, beam, and scale bar

```python
from astroplot import add_beam, add_scale_bar, plot_fits_image
from astroplot.colorbar import add_colorbar
from astroplot.fits import load_fits_image

data, header, wcs = load_fits_image("continuum.fits", plane=(0, 0))
fig, ax, image = plot_fits_image(
    data=data,
    header=header,
    wcs=wcs,
    stretch="asinh",
    percentiles=(1, 99.7),
    contours=data,
    contour_levels=[3*rms, 9*rms, 27*rms],
)
add_beam(ax, header=header, wcs=wcs, location="lower left")
add_scale_bar(ax, 500, distance_pc=400, wcs=wcs)
add_colorbar(fig, image, ax=ax, label=r"$I_\nu$ [Jy beam$^{-1}$]")
```

Use `stretch="linear"`, `"log"`, or `"asinh"`. Crops are pixel bounds
`(x_min, x_max, y_min, y_max)`. Source markers can be pixel coordinates or
world coordinates through the `markers` argument.

## Repository-convention polarization vectors

```python
from astroplot.polarization import (
    elliptical_mask,
    plot_polarization_vectors,
    polarization_products,
    vector_mask,
)

products = polarization_products(I, Q, U, pa_unit="deg")
central = elliptical_mask(I.shape, major=beam_major_pix,
                          minor=beam_minor_pix, pa_deg=beam_pa_deg)
mask = vector_mask(
    products["PA_B"], intensity=I, threshold=3*rms,
    polarized_intensity=products["PI"], pi_threshold=3*sigma_pi,
    central_mask=central,
)
plot_polarization_vectors(
    ax, products["PA_B"], stride=5, length=3,
    mask=mask, unit="deg", linewidth=1.0,
)
```

Set `fixed_length=False, weights=products["PI"]` for PI-weighted lengths.
`plot_field_quiver` provides a headless quiver alternative. Both accept masks
that can combine finite values, central/beam exclusions, and I/PI thresholds.

## Axial PA residuals

```python
from astroplot.residuals import (
    pa_residual, residual_diagnostic_figure, residual_statistics,
)

delta_pa = pa_residual(PA_model, PA_obs, unit="deg", mask=valid)
stats = residual_statistics(delta_pa)
fig, axes, delta_pa, stats = residual_diagnostic_figure(
    PA_model, PA_obs, intensity=I,
    polarized_intensity=PI, mask=valid,
)
```

The residual is exactly:

```python
((PA_model - PA_obs + 90) % 180) - 90
```

The module also provides histograms, radial profiles, and residual-vs-I or
residual-vs-PI panels.

## Stokes, layouts, and MCMC

```python
from astroplot.stokes import stokes_figure
fig, axes, products = stokes_figure(I, Q, U,
    products=("I", "PI", "PA_B"), pa_unit="deg")
```

`astroplot.layouts` provides observation/model/residual and general comparison
grids for wavelengths, models, and aligned/misaligned cases. `astroplot.mcmc`
provides walker traces, posterior histograms, percentile summaries, best-fit
markers, LaTeX labels, burn-in markers, and an optional `corner_plot` wrapper.

Runnable synthetic examples are in `examples/`.

## Migrated plotting code

Three representative existing paths now use this package:

1. `compare_density_and_transfer_models` uses the shared multi-panel style and
   Stokes display helper.
2. `plot_polarization_map` uses the shared centered-vector implementation and
   publication-safe saving.
3. `Python File/py_model_degeneracy.py` uses the shared double-column style and
   colorbar placement.

The first two retain the active model's original array transposes, masks,
thresholds, vector endpoints, map limits, and labels.
