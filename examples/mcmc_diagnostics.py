"""Synthetic walker, posterior, and summary example."""

import numpy as np

from astroplot.mcmc import plot_posterior_histograms, plot_walkers
from astroplot.utils import save_figure


def main():
    rng = np.random.default_rng(7)
    chain = np.cumsum(rng.normal(scale=0.05, size=(500, 24, 3)), axis=0)
    labels = [r"$R_{\rm tor}$", r"$B_\phi/B_p$", r"$q$"]
    fig, _ = plot_walkers(chain, labels=labels, burn_in=150)
    save_figure(fig, "walker_traces", publication=True)
    samples = chain[150:].reshape(-1, 3)
    fig, _, summary = plot_posterior_histograms(samples, labels=labels)
    save_figure(fig, "posterior_histograms", publication=True)
    print(summary)


if __name__ == "__main__":
    main()
