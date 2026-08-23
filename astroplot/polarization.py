"""Polarization-angle, masking, vector, and quiver helpers.

Angles increase counter-clockwise from image +x. The default Stokes convention
matches this repository: Q/U encode the thermal E-vector and the inferred
magnetic field is the axial E-vector direction plus 90 degrees.
"""

from __future__ import annotations

import numpy as np
from matplotlib.collections import LineCollection


def wrap_pa(angle, *, unit: str = "deg", signed: bool = False):
    """Wrap an axial angle to [0, 180) or [-90, 90) (radian equivalents)."""

    period = 180.0 if unit == "deg" else np.pi if unit == "rad" else None
    if period is None:
        raise ValueError("unit must be 'deg' or 'rad'")
    values = np.asarray(angle)
    if signed:
        return (values + period / 2.0) % period - period / 2.0
    return values % period


def axial_pa_difference(pa_model, pa_obs, *, unit: str = "deg"):
    """Return ``model - observation`` on the shortest axial interval."""

    period = 180.0 if unit == "deg" else np.pi if unit == "rad" else None
    if period is None:
        raise ValueError("unit must be 'deg' or 'rad'")
    return (np.asarray(pa_model) - np.asarray(pa_obs) + period / 2.0) % period - period / 2.0


def stokes_to_pa(
    q,
    u,
    *,
    field: str = "E",
    unit: str = "rad",
    signed: bool = True,
):
    """Convert Q/U to repository-convention E- or inferred B-field PA."""

    pa = 0.5 * np.arctan2(np.asarray(u), np.asarray(q))
    field_name = field.strip().upper()
    if field_name in {"B", "BFIELD", "B-FIELD"}:
        pa = pa + np.pi / 2.0
    elif field_name != "E":
        raise ValueError("field must be 'E' or 'B'")
    if unit == "deg":
        pa = np.rad2deg(pa)
    elif unit != "rad":
        raise ValueError("unit must be 'deg' or 'rad'")
    return wrap_pa(pa, unit=unit, signed=signed)


def polarization_products(i, q, u, *, pa_unit: str = "rad", signed_pa: bool = True):
    """Derive PI, fraction, E PA, and B PA without debiasing or other physics."""

    i_arr, q_arr, u_arr = (np.asarray(value) for value in (i, q, u))
    pi = np.hypot(q_arr, u_arr)
    fraction = np.zeros_like(i_arr, dtype=float)
    valid_i = np.isfinite(i_arr) & (i_arr > 0)
    fraction[valid_i] = pi[valid_i] / i_arr[valid_i]
    return {
        "I": i_arr,
        "Q": q_arr,
        "U": u_arr,
        "PI": pi,
        "polarization_fraction": fraction,
        "PA_E": stokes_to_pa(q_arr, u_arr, field="E", unit=pa_unit, signed=signed_pa),
        "PA_B": stokes_to_pa(q_arr, u_arr, field="B", unit=pa_unit, signed=signed_pa),
    }


def elliptical_mask(shape, *, center=None, major: float, minor: float, pa_deg: float = 0.0):
    """Return a rotated ellipse mask in pixel coordinates."""

    ny, nx = shape
    cy, cx = ((ny - 1) / 2.0, (nx - 1) / 2.0) if center is None else center
    yy, xx = np.mgrid[:ny, :nx]
    theta = np.deg2rad(pa_deg)
    xr = (xx - cx) * np.cos(theta) + (yy - cy) * np.sin(theta)
    yr = (xx - cx) * np.sin(theta) - (yy - cy) * np.cos(theta)
    return xr**2 / (minor / 2.0) ** 2 + yr**2 / (major / 2.0) ** 2 <= 1.0


def vector_mask(
    angle,
    *,
    intensity=None,
    polarized_intensity=None,
    threshold: float | None = None,
    pi_threshold: float | None = None,
    mask=None,
    central_mask=None,
):
    valid = np.isfinite(angle)
    if intensity is not None:
        intensity = np.asarray(intensity)
        valid &= np.isfinite(intensity)
        if threshold is not None:
            valid &= intensity >= threshold
    if polarized_intensity is not None:
        polarized_intensity = np.asarray(polarized_intensity)
        valid &= np.isfinite(polarized_intensity)
        if pi_threshold is not None:
            valid &= polarized_intensity >= pi_threshold
    if mask is not None:
        valid &= np.asarray(mask, dtype=bool)
    if central_mask is not None:
        valid &= ~np.asarray(central_mask, dtype=bool)
    return valid


def polarization_segments(
    angle,
    *,
    x=None,
    y=None,
    length: float = 3.0,
    weights=None,
    fixed_length: bool = True,
    stride: int = 1,
    mask=None,
    unit: str = "deg",
):
    """Create centered axial line segments; ``length`` is the half-length.

    With ``fixed_length=False``, lengths are scaled by finite non-negative
    weights divided by their maximum, reproducing PI-weighted vector plots.
    """

    angles = np.asarray(angle)
    if angles.ndim != 2:
        raise ValueError("angle must be a two-dimensional map")
    ny, nx = angles.shape
    if x is None or y is None:
        yy, xx = np.mgrid[:ny, :nx]
    else:
        xx, yy = np.broadcast_arrays(np.asarray(x), np.asarray(y))
        if xx.shape != angles.shape:
            raise ValueError("x and y coordinates must match angle shape")
    step = max(1, int(stride))
    a = angles[::step, ::step]
    xp, yp = xx[::step, ::step], yy[::step, ::step]
    valid = np.isfinite(a)
    if mask is not None:
        valid &= np.asarray(mask, dtype=bool)[::step, ::step]
    if unit == "deg":
        radians = np.deg2rad(a)
    elif unit == "rad":
        radians = a
    else:
        raise ValueError("unit must be 'deg' or 'rad'")
    lengths = np.full(a.shape, float(length))
    if not fixed_length:
        if weights is None:
            raise ValueError("weights are required for variable-length vectors")
        sampled = np.asarray(weights, dtype=float)[::step, ::step]
        valid &= np.isfinite(sampled) & (sampled >= 0)
        peak = np.nanmax(sampled[valid]) if np.any(valid) else 0.0
        lengths = float(length) * sampled / peak if peak > 0 else np.zeros_like(sampled)
    dx, dy = lengths * np.cos(radians), lengths * np.sin(radians)
    start = np.stack((xp - dx, yp - dy), axis=-1)
    end = np.stack((xp + dx, yp + dy), axis=-1)
    segments = np.stack((start, end), axis=-2)
    return segments[valid]


def plot_polarization_vectors(
    ax,
    angle,
    *,
    color="white",
    linewidth: float = 1.0,
    alpha: float = 1.0,
    **segment_kwargs,
):
    segments = polarization_segments(angle, **segment_kwargs)
    collection = LineCollection(segments, colors=color, linewidths=linewidth, alpha=alpha)
    ax.add_collection(collection)
    return collection


def plot_field_quiver(
    ax,
    angle,
    *,
    x=None,
    y=None,
    stride: int = 1,
    mask=None,
    unit: str = "deg",
    **kwargs,
):
    """Plot modulo-180 field directions as headless quiver vectors."""

    angles = wrap_pa(angle, unit=unit)
    radians = np.deg2rad(angles) if unit == "deg" else angles
    ny, nx = angles.shape
    if x is None or y is None:
        yy, xx = np.mgrid[:ny, :nx]
    else:
        xx, yy = np.broadcast_arrays(np.asarray(x), np.asarray(y))
    step = max(1, int(stride))
    valid = np.isfinite(radians)
    if mask is not None:
        valid &= np.asarray(mask, dtype=bool)
    sl = np.s_[::step, ::step]
    keep = valid[sl]
    defaults = dict(angles="xy", scale_units="xy", scale=1, pivot="middle", headlength=0, headwidth=0, headaxislength=0)
    defaults.update(kwargs)
    return ax.quiver(xx[sl][keep], yy[sl][keep], np.cos(radians[sl])[keep], np.sin(radians[sl])[keep], **defaults)
