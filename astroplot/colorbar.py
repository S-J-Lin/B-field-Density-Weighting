"""Standard colorbar placement and formatting."""

from __future__ import annotations

import matplotlib.axes as maxes
from matplotlib.ticker import ScalarFormatter
from mpl_toolkits.axes_grid1 import make_axes_locatable


def add_colorbar(
    fig,
    mappable,
    *,
    ax=None,
    location: str = "right",
    size: str = "4%",
    pad: float | str = 0.05,
    label: str | None = None,
    scientific: bool = False,
    **kwargs,
):
    """Add a consistently sized right/left/top/bottom colorbar."""

    if ax is None:
        ax = mappable.axes
    if location not in {"right", "left", "top", "bottom"}:
        raise ValueError("unsupported colorbar location")
    divider = make_axes_locatable(ax)
    # Force a plain Matplotlib axis. Without this, WCSAxes can propagate its
    # celestial coordinate machinery into the appended colorbar axis.
    cax = divider.append_axes(location, size=size, pad=pad, axes_class=maxes.Axes)
    orientation = "vertical" if location in {"right", "left"} else "horizontal"
    colorbar = fig.colorbar(mappable, cax=cax, orientation=orientation, **kwargs)
    if location == "top":
        cax.xaxis.set_ticks_position("top")
        cax.xaxis.set_label_position("top")
    elif location == "left":
        cax.yaxis.set_ticks_position("left")
        cax.yaxis.set_label_position("left")
    if label:
        colorbar.set_label(label)
    if scientific:
        formatter = ScalarFormatter(useMathText=True)
        formatter.set_powerlimits((-2, 3))
        colorbar.formatter = formatter
        colorbar.update_ticks()
    return colorbar


def add_shared_colorbar(fig, mappable, axes, *, label=None, location="right", pad=0.02, fraction=0.05, **kwargs):
    colorbar = fig.colorbar(mappable, ax=list(axes), location=location, pad=pad, fraction=fraction, **kwargs)
    if label:
        colorbar.set_label(label)
    return colorbar
