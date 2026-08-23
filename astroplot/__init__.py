"""Reusable publication-quality astronomy plotting utilities."""

from .beam import Beam, add_beam, add_scale_bar
from .colorbar import add_colorbar, add_shared_colorbar
from .fits import image_normalization, load_fits_image, plot_fits_image
from .polarization import (
    axial_pa_difference,
    elliptical_mask,
    plot_field_quiver,
    plot_polarization_vectors,
    polarization_products,
    polarization_segments,
    stokes_to_pa,
    vector_mask,
    wrap_pa,
)
from .residuals import pa_residual, residual_statistics
from .style import PRESETS, FigurePreset, configure, style_context, subplots
from .utils import save_figure

__all__ = [
    "Beam", "FigurePreset", "PRESETS", "add_beam", "add_colorbar",
    "add_scale_bar", "add_shared_colorbar", "axial_pa_difference", "configure",
    "elliptical_mask", "image_normalization", "load_fits_image", "pa_residual",
    "plot_field_quiver", "plot_fits_image", "plot_polarization_vectors",
    "polarization_products", "polarization_segments", "residual_statistics",
    "save_figure", "stokes_to_pa", "style_context", "subplots", "vector_mask",
    "wrap_pa",
]
