"""General plotting utilities, including publication-safe figure output."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np


VECTOR_FORMATS = {".pdf", ".svg", ".eps"}
RASTER_FORMATS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def finite_percentiles(data, percentiles: tuple[float, float] = (1.0, 99.0)) -> tuple[float, float]:
    values = np.asarray(data)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise ValueError("data contain no finite values")
    low, high = np.nanpercentile(finite, percentiles)
    if not low < high:
        pad = max(abs(float(low)) * 1e-6, np.finfo(float).eps)
        low, high = low - pad, high + pad
    return float(low), float(high)


def save_figure(
    fig,
    filename: str | Path,
    *,
    publication: bool = True,
    dpi: int | None = None,
    transparent: bool = False,
    formats: Iterable[str] | None = None,
    close: bool = False,
    **savefig_kwargs,
) -> list[Path]:
    """Save a figure without silently producing a low-resolution raster.

    If ``filename`` has no suffix, publication mode writes PDF and a 300-dpi
    PNG; quick-look mode writes one PNG. Vector formats ignore the DPI except
    for rasterized artists embedded in the file.
    """

    import matplotlib.pyplot as plt

    path = Path(filename).expanduser()
    requested = list(formats) if formats is not None else None
    if path.suffix:
        targets = [path]
    else:
        requested = requested or (["pdf", "png"] if publication else ["png"])
        targets = [path.with_suffix("." + fmt.lstrip(".")) for fmt in requested]
    output_dpi = int(dpi if dpi is not None else (300 if publication else 150))
    if publication and output_dpi < 300 and any(p.suffix.lower() in RASTER_FORMATS for p in targets):
        raise ValueError("publication raster output must use at least 300 dpi")
    written: list[Path] = []
    for target in targets:
        target.parent.mkdir(parents=True, exist_ok=True)
        kwargs = dict(bbox_inches="tight", transparent=transparent)
        kwargs.update(savefig_kwargs)
        if target.suffix.lower() in RASTER_FORMATS or target.suffix.lower() in VECTOR_FORMATS:
            kwargs.setdefault("dpi", output_dpi)
        fig.savefig(target, **kwargs)
        written.append(target)
    if close:
        plt.close(fig)
    return written


def image_extent(x, y) -> list[float]:
    """Return pixel-edge extent for arrays of x and y pixel centers."""

    def edges(axis):
        values = np.asarray(axis, dtype=float)
        if values.ndim != 1 or values.size == 0:
            raise ValueError("coordinate arrays must be non-empty and one-dimensional")
        if values.size == 1:
            return values[0] - 0.5, values[0] + 0.5
        spacing = float(np.median(np.diff(values)))
        return values[0] - 0.5 * spacing, values[-1] + 0.5 * spacing

    x0, x1 = edges(x)
    y0, y1 = edges(y)
    return [float(x0), float(x1), float(y0), float(y1)]
