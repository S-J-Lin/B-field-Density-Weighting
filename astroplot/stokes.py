"""Consistent plotting of Stokes and derived polarization products."""

from __future__ import annotations

import numpy as np

from .polarization import polarization_products


PRODUCT_LABELS = {
    "I": "Stokes I",
    "Q": "Stokes Q",
    "U": "Stokes U",
    "PI": "Polarized intensity",
    "polarization_fraction": "Polarization fraction",
    "PA_E": "E-vector PA",
    "PA_B": "B-field PA",
}


def plot_stokes_product(ax, values, *, product="I", unit=None, colorbar=True, cmap=None, **kwargs):
    name = product
    if cmap is None:
        cmap = "twilight" if name.startswith("PA") else "coolwarm" if name in {"Q", "U"} else "inferno"
    if name.startswith("PA"):
        kwargs.setdefault("vmin", -90 if unit != "rad" else -np.pi / 2)
        kwargs.setdefault("vmax", 90 if unit != "rad" else np.pi / 2)
    image = ax.imshow(values, origin="lower", cmap=cmap, **kwargs)
    ax.set_title(PRODUCT_LABELS.get(name, name))
    if colorbar:
        label = PRODUCT_LABELS.get(name, name)
        if name.startswith("PA") and unit:
            label += f" [{unit}]"
        ax.figure.colorbar(image, ax=ax, shrink=0.82, label=label)
    return image


def stokes_figure(i, q, u, *, products=("I", "PI", "PA_B"), pa_unit="deg", signed_pa=True, figsize=None):
    import matplotlib.pyplot as plt

    maps = polarization_products(i, q, u, pa_unit=pa_unit, signed_pa=signed_pa)
    fig, axes = plt.subplots(1, len(products), figsize=figsize or (3.8 * len(products), 3.4), constrained_layout=True, squeeze=False)
    for ax, name in zip(axes[0], products):
        plot_stokes_product(ax, maps[name], product=name, unit=pa_unit)
    return fig, axes[0], maps
