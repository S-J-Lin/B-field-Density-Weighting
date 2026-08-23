"""FITS/WCS image loading and display helpers."""

from __future__ import annotations

from pathlib import Path

import matplotlib.colors as colors
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits as astropy_fits
from astropy.visualization import AsinhStretch, ImageNormalize
from astropy.wcs import WCS

from .style import get_preset
from .utils import finite_percentiles


def load_fits_image(source, *, ext=0, plane=None, squeeze: bool = True):
    """Return a 2-D FITS image, header, and celestial WCS."""

    if isinstance(source, (str, Path)):
        data, header = astropy_fits.getdata(Path(source).expanduser(), ext=ext, header=True)
    elif hasattr(source, "data") and hasattr(source, "header"):
        data, header = source.data, source.header
    else:
        raise TypeError("source must be a FITS path or HDU")
    values = np.asarray(data)
    if plane is not None:
        values = values[plane]
    elif squeeze:
        values = np.squeeze(values)
    if values.ndim != 2:
        raise ValueError(f"expected a 2-D image after selection; got shape {values.shape}")
    wcs = WCS(header).celestial
    return values, header, wcs


def image_normalization(data, *, stretch="linear", percentiles=(1.0, 99.0), vmin=None, vmax=None):
    low, high = finite_percentiles(data, percentiles)
    low = low if vmin is None else float(vmin)
    high = high if vmax is None else float(vmax)
    name = stretch.strip().lower()
    if name == "linear":
        return colors.Normalize(vmin=low, vmax=high)
    if name == "log":
        finite_positive = np.asarray(data)[np.isfinite(data) & (np.asarray(data) > 0)]
        if finite_positive.size == 0:
            raise ValueError("log normalization requires positive finite data")
        low = max(low, float(np.min(finite_positive)))
        if high <= low:
            high = float(np.max(finite_positive))
        if high <= low:
            high = low * (1.0 + 1e-6)
        return colors.LogNorm(vmin=low, vmax=high)
    if name == "asinh":
        return ImageNormalize(vmin=low, vmax=high, stretch=AsinhStretch())
    raise ValueError("stretch must be 'linear', 'log', or 'asinh'")


def crop_image(data, wcs=None, crop=None):
    """Crop with ``(x_min, x_max, y_min, y_max)`` pixel bounds."""

    if crop is None:
        return np.asarray(data), wcs
    x0, x1, y0, y1 = (int(value) for value in crop)
    cut = np.asarray(data)[y0:y1, x0:x1]
    return cut, wcs.slice((slice(y0, y1), slice(x0, x1))) if wcs is not None else None


def plot_fits_image(
    source=None,
    *,
    data=None,
    header=None,
    wcs=None,
    ax=None,
    use_wcs: bool = True,
    crop=None,
    stretch="linear",
    percentiles=(1.0, 99.0),
    vmin=None,
    vmax=None,
    cmap="inferno",
    contours=None,
    contour_levels=None,
    contour_kwargs=None,
    markers=None,
    preset="single-column",
    figsize=None,
    origin="lower",
    **imshow_kwargs,
):
    """Display a FITS or array image with WCSAxes or pixel-coordinate fallback."""

    if source is not None:
        data, header, loaded_wcs = load_fits_image(source)
        if wcs is None:
            wcs = loaded_wcs
    elif data is None:
        raise ValueError("provide source or data")
    elif wcs is None and header is not None:
        wcs = WCS(header).celestial
    values, display_wcs = crop_image(data, wcs, crop)
    if ax is None:
        resolved = get_preset(preset)
        fig = plt.figure(figsize=figsize or resolved.figsize, dpi=resolved.dpi, constrained_layout=resolved.layout == "constrained")
        ax = fig.add_subplot(111, projection=display_wcs if use_wcs and display_wcs is not None else None)
    else:
        fig = ax.figure
    norm = image_normalization(values, stretch=stretch, percentiles=percentiles, vmin=vmin, vmax=vmax)
    image = ax.imshow(values, origin=origin, cmap=cmap, norm=norm, **imshow_kwargs)
    if display_wcs is not None and use_wcs and hasattr(ax, "coords"):
        ax.coords[0].set_axislabel("Right Ascension")
        ax.coords[1].set_axislabel("Declination")
    else:
        ax.set_xlabel("Pixel x")
        ax.set_ylabel("Pixel y")
    if contours is not None:
        options = dict(colors="white", linewidths=0.8, alpha=0.7)
        options.update(contour_kwargs or {})
        contour_values, _ = crop_image(contours, None, crop)
        ax.contour(contour_values, levels=contour_levels, origin=origin, **options)
    for marker in markers or []:
        options = dict(marker="+", color="white", linestyle="none", markersize=8)
        options.update(marker)
        x, y = options.pop("x"), options.pop("y")
        transform = options.pop("transform", None)
        if transform == "world" and hasattr(ax, "get_transform"):
            options["transform"] = ax.get_transform("world")
        elif crop is not None:
            x, y = np.asarray(x) - crop[0], np.asarray(y) - crop[2]
        ax.plot(x, y, **options)
    return fig, ax, image
