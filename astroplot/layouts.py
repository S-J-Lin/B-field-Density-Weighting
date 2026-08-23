"""Common astronomy multi-panel layouts."""

from __future__ import annotations

import numpy as np

from .residuals import plot_residual_map
from .style import subplots


def panel_grid(nrows, ncols, *, preset="double-column", figsize=None, sharex=False, sharey=False, layout="constrained", **kwargs):
    return subplots(nrows, ncols, preset=preset, figsize=figsize, sharex=sharex, sharey=sharey, layout=layout, squeeze=False, **kwargs)


def observation_model_residual(observation, model, *, residual=None, residual_kind="difference", cmap="inferno", residual_cmap="coolwarm", titles=("Observation", "Model", "Residual"), shared_scale=True, figsize=(10.0, 3.2)):
    import matplotlib.pyplot as plt

    observation, model = np.asarray(observation), np.asarray(model)
    if residual is None:
        residual = model - observation
    fig, axes = plt.subplots(1, 3, figsize=figsize, sharex=True, sharey=True, constrained_layout=True)
    scale = {}
    if shared_scale:
        scale = {"vmin": np.nanmin([observation, model]), "vmax": np.nanmax([observation, model])}
    images = [
        axes[0].imshow(observation, origin="lower", cmap=cmap, **scale),
        axes[1].imshow(model, origin="lower", cmap=cmap, **scale),
    ]
    if residual_kind == "pa":
        images.append(plot_residual_map(axes[2], residual))
    else:
        limit = np.nanmax(np.abs(residual))
        images.append(axes[2].imshow(residual, origin="lower", cmap=residual_cmap, vmin=-limit, vmax=limit))
    for ax, title in zip(axes, titles):
        ax.set_title(title)
    return fig, axes, images


def comparison_grid(maps, *, row_labels=None, column_labels=None, cmap="inferno", figsize=None, share_scale_by_column=False):
    values = np.asarray(maps)
    if values.ndim != 4:
        raise ValueError("maps must have shape (row, column, y, x)")
    nrows, ncols = values.shape[:2]
    fig, axes = panel_grid(nrows, ncols, figsize=figsize or (3.2 * ncols, 3.0 * nrows), sharex=True, sharey=True)
    images = []
    for row in range(nrows):
        for col in range(ncols):
            scale = {}
            if share_scale_by_column:
                scale = {"vmin": np.nanmin(values[:, col]), "vmax": np.nanmax(values[:, col])}
            images.append(axes[row, col].imshow(values[row, col], origin="lower", cmap=cmap, **scale))
            if row == 0 and column_labels:
                axes[row, col].set_title(column_labels[col])
            if col == 0 and row_labels:
                axes[row, col].set_ylabel(row_labels[row])
    return fig, axes, images
