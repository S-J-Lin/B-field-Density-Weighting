"""Magnetic-field models used by the polarization and plotting scripts."""

import numpy as np


class B_field:
    """Poloidal/toroidal magnetic-field models on NumPy coordinate grids."""

    def __init__(self, mag_field_strength, torus_r_distance, ratio, inclination_angle):
        self.mag_field_strength = mag_field_strength
        self.torus_r_distance = torus_r_distance
        self.ratio = ratio
        # Kept for compatibility with existing callers. Viewing rotations are
        # handled outside these field-model methods.
        self.inclination_angle = inclination_angle


    def B_field_plot(self, position, r0, q=1.05100208):
        """Return the aligned poloidal+toroidal field components."""
        x, y, z = position
        r_cylindrical = np.sqrt(x**2 + y**2)
        torus_r_dynamic = self.torus_r_distance * (
            np.sqrt(z**2 + r_cylindrical**2) / r0
        ) ** q
        theta = np.where(
            r_cylindrical > torus_r_dynamic,
            np.arctan2(z, torus_r_dynamic - r_cylindrical),
            np.arctan2(z, r_cylindrical - torus_r_dynamic),
        )

        with np.errstate(divide="ignore", invalid="ignore"):
            bx_pol = -self.mag_field_strength * np.sin(theta) * (x / r_cylindrical)
            by_pol = -self.mag_field_strength * np.sin(theta) * (y / r_cylindrical)
        bz_pol = self.mag_field_strength * np.cos(theta)
        bx_pol = np.nan_to_num(bx_pol)
        by_pol = np.nan_to_num(by_pol)

        phi = np.arctan2(y, x)
        flip = np.sign(z)
        bx_tor = self.mag_field_strength * self.ratio * -np.sin(phi) * flip
        by_tor = self.mag_field_strength * self.ratio * np.cos(phi) * flip

        return bx_pol + bx_tor, by_pol + by_tor, bz_pol


    def B_field_plot_missalign_PolTor(
        self,
        position,
        r0,
        misalignment_angle_deg=0,
        q=1.05100208,
        tilt_toroidal=True,
    ):
        """Return a field whose toroidal axis may be tilted about +y."""
        x, y, z = position
        angle = np.deg2rad(misalignment_angle_deg)
        cos_t, sin_t = np.cos(angle), np.sin(angle)

        r_cyl = np.sqrt(x**2 + y**2)
        torus_r_dynamic = self.torus_r_distance * (
            np.sqrt(z**2 + r_cyl**2) / r0
        ) ** q
        theta = np.where(
            r_cyl > torus_r_dynamic,
            np.arctan2(z, torus_r_dynamic - r_cyl),
            np.arctan2(z, r_cyl - torus_r_dynamic),
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            bx_pol = -self.mag_field_strength * np.sin(theta) * (x / r_cyl)
            by_pol = -self.mag_field_strength * np.sin(theta) * (y / r_cyl)
        bz_pol = self.mag_field_strength * np.cos(theta)
        bx_pol = np.nan_to_num(bx_pol)
        by_pol = np.nan_to_num(by_pol)

        if tilt_toroidal:
            x_tor = x * cos_t + z * sin_t
            y_tor = y
            z_tor = -x * sin_t + z * cos_t
            phi_tilt = np.arctan2(y_tor, x_tor)
            bx_tilt = self.mag_field_strength * self.ratio * -np.sin(phi_tilt)
            by_tilt = self.mag_field_strength * self.ratio * np.cos(phi_tilt)
            flip = np.sign(z_tor)
            bx_tilt *= flip
            by_tilt *= flip
            bx_tor = bx_tilt * cos_t
            by_tor = by_tilt
            bz_tor = bx_tilt * sin_t
        else:
            phi = np.arctan2(y, x)
            flip = np.sign(z)
            bx_tor = self.mag_field_strength * self.ratio * -np.sin(phi) * flip
            by_tor = self.mag_field_strength * self.ratio * np.cos(phi) * flip
            bz_tor = np.zeros_like(bx_tor)

        return bx_pol + bx_tor, by_pol + by_tor, bz_pol + bz_tor


    def B_field_plot_polaris_style(
        self,
        position,
        r0,
        misalignment_angle_deg=0,
        q=1.05100208,
        anti_rotate=False,
    ):
        """Return the POLARIS-style misaligned poloidal+toroidal field.

        The poloidal frame is tilted about +x and rotated back to the world
        frame. The toroidal component remains on the original axis and flips
        sign using the tilted-frame z coordinate.
        """
        x, y, z = position
        angle = np.deg2rad(misalignment_angle_deg)
        cos_i, sin_i = np.cos(angle), np.sin(angle)

        x_rot = x
        y_rot = y * cos_i - z * sin_i
        z_rot = y * sin_i + z * cos_i
        r_cyl = np.sqrt(x_rot**2 + y_rot**2)
        torus_r_dynamic = self.torus_r_distance * (
            np.sqrt(z_rot**2 + r_cyl**2) / r0
        ) ** q
        theta = np.where(
            r_cyl > torus_r_dynamic,
            np.arctan2(z_rot, torus_r_dynamic - r_cyl),
            np.arctan2(z_rot, r_cyl - torus_r_dynamic),
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            bx_pol = -self.mag_field_strength * np.sin(theta) * (x_rot / r_cyl)
            by_pol = -self.mag_field_strength * np.sin(theta) * (y_rot / r_cyl)
        bz_pol = self.mag_field_strength * np.cos(theta)
        bx_pol = np.nan_to_num(bx_pol)
        by_pol = np.nan_to_num(by_pol)

        bx_pol_world = bx_pol
        by_pol_world = by_pol * cos_i + bz_pol * sin_i
        bz_pol_world = -by_pol * sin_i + bz_pol * cos_i

        phi = np.arctan2(y, x)
        flip = np.sign(z_rot)
        bx_tor = self.mag_field_strength * self.ratio * -np.sin(phi) * flip
        by_tor = self.mag_field_strength * self.ratio * np.cos(phi) * flip
        if anti_rotate:
            bx_tor = -bx_tor
            by_tor = -by_tor

        return bx_pol_world + bx_tor, by_pol_world + by_tor, bz_pol_world
