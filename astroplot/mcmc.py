"""Small plotting wrappers for emcee-style chains and posterior samples."""

from __future__ import annotations

import numpy as np


def percentile_summary(samples, *, percentiles=(16.0, 50.0, 84.0), labels=None):
    values = np.asarray(samples)
    if values.ndim != 2:
        raise ValueError("samples must have shape (sample, parameter)")
    if len(percentiles) != 3:
        raise ValueError("percentiles must contain lower, median, and upper values")
    quantiles = np.percentile(values, percentiles, axis=0)
    names = labels or [f"parameter_{index}" for index in range(values.shape[1])]
    return {
        name: {
            "p16": float(quantiles[0, index]),
            "median": float(quantiles[1, index]),
            "p84": float(quantiles[2, index]),
            "minus": float(quantiles[1, index] - quantiles[0, index]),
            "plus": float(quantiles[2, index] - quantiles[1, index]),
        }
        for index, name in enumerate(names)
    }


def plot_walkers(chain, *, labels=None, burn_in=None, axes=None, color="black", alpha=0.25, linewidth=0.5):
    import matplotlib.pyplot as plt

    values = np.asarray(chain)
    if values.ndim != 3:
        raise ValueError("chain must have shape (step, walker, parameter)")
    nsteps, _, ndim = values.shape
    names = labels or [f"$\\theta_{index}$" for index in range(ndim)]
    if axes is None:
        fig, axes = plt.subplots(ndim, 1, figsize=(7, 1.8 * ndim), sharex=True, constrained_layout=True, squeeze=False)
        axes = axes[:, 0]
    else:
        axes = np.atleast_1d(axes)
        fig = axes[0].figure
    steps = np.arange(nsteps)
    for index, ax in enumerate(axes):
        ax.plot(steps, values[:, :, index], color=color, alpha=alpha, linewidth=linewidth)
        if burn_in is not None:
            ax.axvline(burn_in, color="tab:red", linestyle="--", linewidth=1)
        ax.set_ylabel(names[index])
    axes[-1].set_xlabel("Step")
    return fig, axes


def plot_posterior_histograms(samples, *, labels=None, best_fit=None, bins=40, axes=None):
    import matplotlib.pyplot as plt

    values = np.asarray(samples)
    ndim = values.shape[1]
    names = labels or [f"$\\theta_{index}$" for index in range(ndim)]
    if axes is None:
        fig, axes = plt.subplots(1, ndim, figsize=(3.2 * ndim, 2.8), constrained_layout=True, squeeze=False)
        axes = axes[0]
    else:
        axes = np.atleast_1d(axes)
        fig = axes[0].figure
    summaries = percentile_summary(values, labels=names)
    for index, (ax, name) in enumerate(zip(axes, names)):
        ax.hist(values[:, index], bins=bins, histtype="stepfilled", alpha=0.65)
        ax.axvline(summaries[name]["median"], color="black", linewidth=1)
        if best_fit is not None:
            ax.axvline(best_fit[index], color="tab:red", linestyle="--", linewidth=1)
        ax.set_xlabel(name)
        ax.set_ylabel("Samples")
    return fig, axes, summaries


def corner_plot(samples, *, labels=None, best_fit=None, truths=None, **kwargs):
    """Call the optional ``corner`` package without making it a core dependency."""

    try:
        import corner
    except ImportError as error:
        raise ImportError("corner plots require the optional 'corner' package") from error
    markers = truths if truths is not None else best_fit
    return corner.corner(np.asarray(samples), labels=labels, truths=markers, **kwargs)
