"""Minimal FITS/WCS image example; replace the path with a science FITS file."""

from astroplot.beam import add_beam, add_scale_bar
from astroplot.colorbar import add_colorbar
from astroplot.fits import load_fits_image, plot_fits_image
from astroplot.utils import save_figure


def plot_file(path, distance_pc):
    data, header, wcs = load_fits_image(path)
    fig, ax, image = plot_fits_image(
        data=data,
        header=header,
        wcs=wcs,
        stretch="asinh",
        percentiles=(1, 99.7),
        cmap="inferno",
    )
    add_colorbar(fig, image, ax=ax, label="Intensity", scientific=True)
    add_beam(ax, header=header, wcs=wcs)
    add_scale_bar(ax, 500, distance_pc, wcs=wcs, label="500 au")
    return fig


if __name__ == "__main__":
    raise SystemExit("Import plot_file(path, distance_pc) and pass a FITS image with beam keywords.")
