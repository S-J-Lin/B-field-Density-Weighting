"""Axial polarization-angle residual analysis and plots."""

from __future__ import annotations

import numpy as np

from .polarization import axial_pa_difference


def pa_residual(pa_model, pa_obs, *, unit: str = "deg", mask=None):
    """Compute ``((model - observation + 90) % 180) - 90``."""

    residual = axial_pa_difference(pa_model, pa_obs, unit=unit)
    valid = np.isfinite(pa_model) & np.isfinite(pa_obs)
    if mask is not None:
        valid &= np.asarray(mask, dtype=bool)
    return np.where(valid, residual, np.nan)


def residual_statistics(residual, *, mask=None) -> dict[str, float | int]:
    values = np.asarray(residual, dtype=float)
    valid = np.isfinite(values)
    if mask is not None:
        valid &= np.asarray(mask, dtype=bool)
    sample = values[valid]
    if sample.size == 0:
        return {name: np.nan for name in ("mean", "median", "std", "rms", "mae", "p16", "p84")} | {"count": 0}
    return {
        "count": int(sample.size),
        "mean": float(np.mean(sample)),
        "median": float(np.median(sample)),
        "std": float(np.std(sample)),
        "rms": float(np.sqrt(np.mean(sample**2))),
        "mae": float(np.mean(np.abs(sample))),
        "p16": float(np.percentile(sample, 16)),
        "p84": float(np.percentile(sample, 84)),
    }


def radial_profile(residual, *, center=None, radius=None, bins=10, statistic="median", mask=None):
    values = np.asarray(residual, dtype=float)
    ny, nx = values.shape
    cy, cx = ((ny - 1) / 2.0, (nx - 1) / 2.0) if center is None else center
    yy, xx = np.mgrid[:ny, :nx]
    radii = np.hypot(xx - cx, yy - cy) if radius is None else np.asarray(radius)
    valid = np.isfinite(values) & np.isfinite(radii)
    if mask is not None:
        valid &= np.asarray(mask, dtype=bool)
    if not np.any(valid):
        count = int(bins) if np.isscalar(bins) else max(0, len(bins) - 1)
        return np.full(count, np.nan), np.full(count, np.nan), np.zeros(count, dtype=int)
    edges = np.linspace(0.0, float(np.nanmax(radii[valid])), int(bins) + 1) if np.isscalar(bins) else np.asarray(bins, dtype=float)
    centers = 0.5 * (edges[:-1] + edges[1:])
    result = np.full(centers.shape, np.nan)
    count = np.zeros(centers.shape, dtype=int)
    for index in range(centers.size):
        selected = valid & (radii >= edges[index]) & (radii < edges[index + 1])
        sample = values[selected]
        count[index] = sample.size
        if sample.size:
            if statistic == "median":
                result[index] = np.median(sample)
            elif statistic == "mean":
                result[index] = np.mean(sample)
            elif statistic == "rms":
                result[index] = np.sqrt(np.mean(sample**2))
            elif statistic == "mae":
                result[index] = np.mean(np.abs(sample))
            else:
                raise ValueError("statistic must be median, mean, rms, or mae")
    return centers, result, count


def plot_residual_map(ax, residual, *, unit="deg", cmap="twilight", vlim=None, colorbar=False, **kwargs):
    limit = (90.0 if unit == "deg" else np.pi / 2.0) if vlim is None else float(vlim)
    image = ax.imshow(residual, origin="lower", cmap=cmap, vmin=-limit, vmax=limit, **kwargs)
    if colorbar:
        ax.figure.colorbar(image, ax=ax, label=f"$\\Delta$PA [{unit}]")
    return image


def plot_residual_histogram(ax, residual, *, bins=30, mask=None, unit="deg", **kwargs):
    values = np.asarray(residual)
    valid = np.isfinite(values)
    if mask is not None:
        valid &= np.asarray(mask, dtype=bool)
    defaults = dict(histtype="stepfilled", alpha=0.7)
    defaults.update(kwargs)
    result = ax.hist(values[valid], bins=bins, **defaults)
    ax.set_xlabel(f"$\\Delta$PA [{unit}]")
    ax.set_ylabel("Pixels")
    return result


def plot_residual_profile(ax, residual, *, bins=10, radius=None, center=None, unit="deg", statistic="median", mask=None, **kwargs):
    radii, profile, count = radial_profile(residual, bins=bins, radius=radius, center=center, statistic=statistic, mask=mask)
    line = ax.plot(radii, profile, **kwargs)
    ax.set_xlabel("Radius [pixel]" if radius is None else "Radius")
    ax.set_ylabel(f"{statistic} $\\Delta$PA [{unit}]")
    return line, (radii, profile, count)


def plot_residual_correlation(ax, residual, quantity, *, quantity_label="Intensity", unit="deg", mask=None, **kwargs):
    residual, quantity = np.asarray(residual), np.asarray(quantity)
    valid = np.isfinite(residual) & np.isfinite(quantity)
    if mask is not None:
        valid &= np.asarray(mask, dtype=bool)
    defaults = dict(s=8, alpha=0.5, rasterized=True)
    defaults.update(kwargs)
    artist = ax.scatter(quantity[valid], residual[valid], **defaults)
    ax.set_xlabel(quantity_label)
    ax.set_ylabel(f"$\\Delta$PA [{unit}]")
    return artist


def residual_diagnostic_figure(pa_model, pa_obs, *, intensity=None, polarized_intensity=None, unit="deg", mask=None, bins=30):
    import matplotlib.pyplot as plt

    residual = pa_residual(pa_model, pa_obs, unit=unit, mask=mask)
    columns = 2 + int(intensity is not None) + int(polarized_intensity is not None)
    fig, axes = plt.subplots(1, columns, figsize=(3.5 * columns, 3.2), constrained_layout=True)
    image = plot_residual_map(axes[0], residual, unit=unit)
    fig.colorbar(image, ax=axes[0], label=f"$\\Delta$PA [{unit}]")
    plot_residual_histogram(axes[1], residual, bins=bins, unit=unit)
    index = 2
    if intensity is not None:
        plot_residual_correlation(axes[index], residual, intensity, quantity_label="Stokes I", unit=unit, mask=mask)
        index += 1
    if polarized_intensity is not None:
        plot_residual_correlation(axes[index], residual, polarized_intensity, quantity_label="Polarized intensity", unit=unit, mask=mask)
    return fig, axes, residual, residual_statistics(residual)
