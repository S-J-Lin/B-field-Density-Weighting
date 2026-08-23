"""Synthetic I/PI/B-field example using the repository PA convention."""

import matplotlib.pyplot as plt
import numpy as np

from astroplot.colorbar import add_colorbar
from astroplot.polarization import plot_polarization_vectors, polarization_products, vector_mask
from astroplot.style import style_context
from astroplot.utils import save_figure


def main():
    y, x = np.mgrid[-1:1:100j, -1:1:100j]
    intensity = np.exp(-4 * (x*x + y*y))
    pa_b = np.arctan2(y, x) / 2.0
    pa_e = pa_b - np.pi / 2.0
    q = 0.08 * intensity * np.cos(2 * pa_e)
    u = 0.08 * intensity * np.sin(2 * pa_e)
    products = polarization_products(intensity, q, u)
    mask = vector_mask(products["PA_B"], intensity=intensity, threshold=0.05)

    with style_context("single-column"):
        fig, ax = plt.subplots(constrained_layout=True)
        image = ax.imshow(intensity, origin="lower", cmap="inferno")
        ax.contour(intensity, levels=[0.1, 0.3, 0.6], colors="white", linewidths=0.5)
        plot_polarization_vectors(
            ax, products["PA_B"], length=2.5, stride=6, mask=mask,
            unit="rad", linewidth=0.8,
        )
        add_colorbar(fig, image, ax=ax, label="Normalized Stokes I")
        ax.set_xlabel("Pixel x")
        ax.set_ylabel("Pixel y")
        save_figure(fig, "polarization_map", publication=True)


if __name__ == "__main__":
    main()
