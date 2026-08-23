"""Publication figure styles used across the astronomy plotting helpers."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, Mapping

import matplotlib as mpl
import matplotlib.pyplot as plt


@dataclass(frozen=True)
class FigurePreset:
    """A named collection of figure dimensions and Matplotlib settings."""

    name: str
    figsize: tuple[float, float]
    dpi: int
    save_dpi: int
    font_size: float
    label_size: float
    title_size: float
    tick_size: float
    line_width: float
    tick_width: float
    major_tick_size: float
    minor_tick_size: float
    layout: str = "constrained"

    def rc(self) -> dict[str, object]:
        return {
            "figure.figsize": self.figsize,
            "figure.dpi": self.dpi,
            "savefig.dpi": self.save_dpi,
            "font.size": self.font_size,
            "axes.labelsize": self.label_size,
            "axes.titlesize": self.title_size,
            "axes.linewidth": self.line_width,
            "xtick.labelsize": self.tick_size,
            "ytick.labelsize": self.tick_size,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.width": self.tick_width,
            "ytick.major.width": self.tick_width,
            "xtick.minor.width": self.tick_width,
            "ytick.minor.width": self.tick_width,
            "xtick.major.size": self.major_tick_size,
            "ytick.major.size": self.major_tick_size,
            "xtick.minor.size": self.minor_tick_size,
            "ytick.minor.size": self.minor_tick_size,
            "xtick.minor.visible": True,
            "ytick.minor.visible": True,
            "xtick.top": True,
            "ytick.right": True,
            "mathtext.fontset": "stix",
            "font.family": "serif",
            "savefig.bbox": "tight",
        }


PRESETS: dict[str, FigurePreset] = {
    "single-column": FigurePreset(
        "single-column", (3.5, 3.2), 150, 300, 9, 9, 10, 8, 0.8, 0.8, 4, 2
    ),
    "double-column": FigurePreset(
        "double-column", (7.2, 4.8), 150, 300, 10, 10, 11, 9, 0.9, 0.9, 4.5, 2.5
    ),
    "presentation": FigurePreset(
        "presentation", (10.0, 6.0), 120, 200, 16, 18, 20, 14, 1.3, 1.2, 7, 4
    ),
    "quick-look": FigurePreset(
        "quick-look", (6.0, 5.0), 100, 120, 10, 11, 12, 9, 0.8, 0.8, 4, 2,
        layout="tight",
    ),
}


def get_preset(preset: str | FigurePreset = "single-column") -> FigurePreset:
    if isinstance(preset, FigurePreset):
        return preset
    key = preset.strip().lower().replace("_", "-")
    if key not in PRESETS:
        raise ValueError(f"unknown figure preset {preset!r}; choose from {sorted(PRESETS)}")
    return PRESETS[key]


def configure(
    preset: str | FigurePreset = "single-column",
    *,
    overrides: Mapping[str, object] | None = None,
) -> FigurePreset:
    """Apply a preset globally and return its resolved configuration."""

    resolved = get_preset(preset)
    rc = resolved.rc()
    if overrides:
        rc.update(overrides)
    mpl.rcParams.update(rc)
    return resolved


@contextmanager
def style_context(
    preset: str | FigurePreset = "single-column",
    *,
    overrides: Mapping[str, object] | None = None,
) -> Iterator[FigurePreset]:
    """Temporarily apply an astroplot style without changing global state."""

    resolved = get_preset(preset)
    rc = resolved.rc()
    if overrides:
        rc.update(overrides)
    with mpl.rc_context(rc):
        yield resolved


def subplots(
    nrows: int = 1,
    ncols: int = 1,
    *,
    preset: str | FigurePreset = "single-column",
    figsize: tuple[float, float] | None = None,
    layout: str | None = None,
    **kwargs,
):
    """Create styled subplots with deliberate layout handling."""

    resolved = get_preset(preset)
    chosen_layout = resolved.layout if layout is None else layout
    if chosen_layout not in {"constrained", "tight", "none", None}:
        raise ValueError("layout must be 'constrained', 'tight', or 'none'")
    with mpl.rc_context(resolved.rc()):
        if chosen_layout == "constrained":
            kwargs.setdefault("constrained_layout", True)
        fig, axes = plt.subplots(
            nrows, ncols, figsize=figsize or resolved.figsize, dpi=resolved.dpi, **kwargs
        )
        if chosen_layout == "tight":
            fig.set_tight_layout(True)
    return fig, axes
