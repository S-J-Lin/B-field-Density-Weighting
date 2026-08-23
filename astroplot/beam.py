"""Synthesized-beam and astronomical scale-bar helpers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import astropy.units as u
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
from matplotlib.patches import Ellipse


@dataclass(frozen=True)
class Beam:
    major_arcsec: float
    minor_arcsec: float
    pa_deg: float

    @classmethod
    def from_header(cls, header):
        missing = [key for key in ("BMAJ", "BMIN") if key not in header]
        if missing:
            raise KeyError(f"FITS header is missing beam keyword(s): {', '.join(missing)}")
        return cls(float(header["BMAJ"]) * 3600.0, float(header["BMIN"]) * 3600.0, float(header.get("BPA", 0.0)))


def pixel_scale_arcsec(*, header=None, wcs=None, pixel_scale=None) -> tuple[float, float]:
    if pixel_scale is not None:
        values = np.atleast_1d(pixel_scale).astype(float)
        return (float(values[0]), float(values[-1]))
    celestial = wcs.celestial if wcs is not None else WCS(header).celestial if header is not None else None
    if celestial is None:
        raise ValueError("provide pixel_scale, wcs, or header")
    scales = np.abs(proj_plane_pixel_scales(celestial)) * 3600.0
    return float(scales[0]), float(scales[1])


def add_beam(
    ax,
    beam: Beam | None = None,
    *,
    header=None,
    wcs=None,
    pixel_scale=None,
    location: str = "lower left",
    pad_fraction: float = 0.06,
    facecolor="white",
    edgecolor=None,
    linewidth: float = 0.8,
    zorder: int = 10,
):
    """Add a BMAJ/BMIN/BPA ellipse in data-pixel coordinates."""

    resolved = beam or Beam.from_header(header)
    sx, sy = pixel_scale_arcsec(header=header, wcs=wcs, pixel_scale=pixel_scale)
    xmin, xmax = sorted(ax.get_xlim())
    ymin, ymax = sorted(ax.get_ylim())
    width = resolved.major_arcsec / np.sqrt(sx * sy)
    height = resolved.minor_arcsec / np.sqrt(sx * sy)
    angle = 90.0 - resolved.pa_deg
    if wcs is not None:
        celestial = wcs.celestial
        cx, cy = (xmin + xmax) / 2.0, (ymin + ymax) / 2.0
        center_world = celestial.pixel_to_world(cx, cy)
        major_world = center_world.directional_offset_by(
            resolved.pa_deg * u.deg, 0.5 * resolved.major_arcsec * u.arcsec
        )
        minor_world = center_world.directional_offset_by(
            (resolved.pa_deg + 90.0) * u.deg,
            0.5 * resolved.minor_arcsec * u.arcsec,
        )
        major_x, major_y = celestial.world_to_pixel(major_world)
        minor_x, minor_y = celestial.world_to_pixel(minor_world)
        width = 2.0 * np.hypot(major_x - cx, major_y - cy)
        height = 2.0 * np.hypot(minor_x - cx, minor_y - cy)
        angle = np.rad2deg(np.arctan2(major_y - cy, major_x - cx))
    pad_x, pad_y = pad_fraction * (xmax - xmin), pad_fraction * (ymax - ymin)
    locations = {
        "lower left": (xmin + pad_x + width / 2, ymin + pad_y + height / 2),
        "lower right": (xmax - pad_x - width / 2, ymin + pad_y + height / 2),
    }
    if location not in locations:
        raise ValueError("location must be 'lower left' or 'lower right'")
    patch = Ellipse(locations[location], width=width, height=height, angle=angle, facecolor=facecolor, edgecolor=edgecolor or facecolor, linewidth=linewidth, zorder=zorder)
    ax.add_patch(patch)
    return patch


def add_scale_bar(
    ax,
    length_au: float,
    distance_pc: float,
    *,
    header=None,
    wcs=None,
    pixel_scale=None,
    location: str = "lower right",
    label: str | None = None,
    color="white",
    linewidth: float = 2.0,
    pad_fraction: float = 0.07,
    text_offset_fraction: float = 0.025,
):
    """Add a physical scale bar using 1 arcsec = distance_pc au."""

    if length_au <= 0 or distance_pc <= 0:
        raise ValueError("length_au and distance_pc must be positive")
    sx, _ = pixel_scale_arcsec(header=header, wcs=wcs, pixel_scale=pixel_scale)
    length_pixels = (float(length_au) / float(distance_pc)) / sx
    xmin, xmax = sorted(ax.get_xlim())
    ymin, ymax = sorted(ax.get_ylim())
    pad_x, pad_y = pad_fraction * (xmax - xmin), pad_fraction * (ymax - ymin)
    if location == "lower right":
        x1, x0 = xmax - pad_x, xmax - pad_x - length_pixels
    elif location == "lower left":
        x0, x1 = xmin + pad_x, xmin + pad_x + length_pixels
    else:
        raise ValueError("location must be 'lower left' or 'lower right'")
    y = ymin + pad_y
    line = ax.plot([x0, x1], [y, y], color=color, linewidth=linewidth, solid_capstyle="butt", zorder=10)[0]
    text = ax.text((x0 + x1) / 2, y + text_offset_fraction * (ymax - ymin), label or f"{length_au:g} au", color=color, ha="center", va="bottom", zorder=10)
    return line, text
