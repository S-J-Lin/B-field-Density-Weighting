"""Magnetic-field models used by the polarization and plotting scripts."""

import numpy as np


class B_field:
    """Poloidal/toroidal magnetic-field models on NumPy coordinate grids."""

    def __init__(self, mag_field_strength, torus_r_distance, ratio, inclination_angle):
        self.mag_field_strength = mag_field_strength
        # Historical API name. This is the poloidal field-line curvature
        # scale at r=r0, not the radius of a toroidal-field region.
        self.torus_r_distance = torus_r_distance
        self.ratio = ratio
        # Kept for compatibility with existing callers. Viewing rotations are
        # handled outside these field-model methods.
        self.inclination_angle = inclination_angle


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
        frame. The toroidal component remains about the original +z axis, so
        its sign reversal is also defined by the original z=0 midplane. This
        matches ``B_field_misaligned_PolTor`` in ``Kawas_math.py``.

        ``torus_r_distance`` is the historical name of the poloidal curvature
        scale at ``r0``. Its radial evolution is
        ``R_pol(r) = torus_r_distance * (r/r0)**q``; ``q`` is not a density
        power-law index.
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
        # The toroidal field is defined in the original frame, so its reversal
        # plane must use original z rather than the tilted poloidal z_rot.
        # Assign +1 at z=0 to avoid an artificial zero-strength toroidal sheet
        # caused by np.sign(0) == 0.
        flip = np.where(z < 0.0, -1.0, 1.0)
        bx_tor = self.mag_field_strength * self.ratio * -np.sin(phi) * flip
        by_tor = self.mag_field_strength * self.ratio * np.cos(phi) * flip
        if anti_rotate:
            bx_tor = -bx_tor
            by_tor = -by_tor

        return bx_pol_world + bx_tor, by_pol_world + by_tor, bz_pol_world


    def B_field_hourglass(
        self,
        position,
        alpha_cm2=1.0e-33,
        core_radius_au=np.inf,
        misalignment_angle_deg=0.0,
        anti_rotate=False,
    ):
        """Return an hourglass-poloidal plus original-axis toroidal field.

        The model is

        ``Bx = alpha*x*z*exp(-alpha*z**2)``,
        ``By = alpha*y*z*exp(-alpha*z**2)``, and ``Bz = 1``.

        Greta Masters thesis Eq. (4.7) supplies the poloidal component.  As in
        ``B_field_plot_polaris_style``, that component is evaluated in a frame
        tilted about original +x and then rotated back, while the toroidal
        component remains around original +z and flips across original z=0.
        ``self.ratio`` is the toroidal/poloidal amplitude ratio.

        The thesis gives ``alpha`` in cm^-2, whereas package coordinates use
        au, so conversion to au^-2 is performed internally. Beyond spherical
        ``core_radius_au`` the poloidal component becomes the uniform field
        from Eq. (4.8); the toroidal component is retained there, matching the
        additive POLARIS-style construction.
        """
        x, y, z = (np.asarray(component) for component in position)
        alpha_cm2 = float(alpha_cm2)
        core_radius_au = float(core_radius_au)
        if not np.isfinite(alpha_cm2) or alpha_cm2 < 0.0:
            raise ValueError("alpha_cm2 must be finite and non-negative")
        if np.isnan(core_radius_au) or core_radius_au <= 0.0:
            raise ValueError("core_radius_au must be positive or np.inf")

        angle = np.deg2rad(float(misalignment_angle_deg))
        cos_i, sin_i = np.cos(angle), np.sin(angle)
        x_rot = x
        y_rot = y * cos_i - z * sin_i
        z_rot = y * sin_i + z * cos_i

        au_in_cm = 1.495978707e13
        alpha_au2 = alpha_cm2 * au_in_cm**2
        exponential = np.exp(-alpha_au2 * z_rot**2)
        scale = self.mag_field_strength
        bx_pol = scale * alpha_au2 * x_rot * z_rot * exponential
        by_pol = scale * alpha_au2 * y_rot * z_rot * exponential
        bz_pol = np.full(
            np.broadcast(x, y, z).shape,
            scale,
            dtype=np.result_type(x, y, z, float),
        )

        if np.isfinite(core_radius_au):
            radius = np.sqrt(x_rot**2 + y_rot**2 + z_rot**2)
            outside = radius > core_radius_au
            bx_pol = np.where(outside, 0.0, bx_pol)
            by_pol = np.where(outside, 0.0, by_pol)
            bz_pol = np.where(outside, scale, bz_pol)

        bx_pol_world = bx_pol
        by_pol_world = by_pol * cos_i + bz_pol * sin_i
        bz_pol_world = -by_pol * sin_i + bz_pol * cos_i

        phi = np.arctan2(y, x)
        flip = np.where(z < 0.0, -1.0, 1.0)
        bx_tor = scale * self.ratio * -np.sin(phi) * flip
        by_tor = scale * self.ratio * np.cos(phi) * flip
        if anti_rotate:
            bx_tor = -bx_tor
            by_tor = -by_tor

        return bx_pol_world + bx_tor, by_pol_world + by_tor, bz_pol_world


    def B_field_polaris_aligned(
        self,
        position,
        r0,
        q=1.05100208,
        anti_rotate=False,
    ):
        """Return the inclination-aware aligned power-law field."""
        return self.B_field_plaw_incl(
            position,
            pol_mag_field_strength=self.mag_field_strength,
            torus_r_distance=self.torus_r_distance,
            ratio=self.ratio,
            r0=r0,
            q=q,
            inclination_angle=self.inclination_angle,
            anti_rotate=anti_rotate,
        )


    def B_field_plaw_incl(
        self,
        position,
        pol_mag_field_strength,
        torus_r_distance,
        ratio,
        r0,
        q,
        inclination_angle,
        anti_rotate=False,
    ):
        """Return a power-law poloidal+toroidal field with inclination.

        Coordinates are rotated about the x-axis before the field is
        evaluated, and the resulting vector is rotated back afterward.
        ``inclination_angle`` is specified in degrees, consistent with the
        configuration used by the map-making code.
        """
        x, y, z = (np.asarray(component) for component in position)

        inclination = np.deg2rad(float(inclination_angle))
        cos_i, sin_i = np.cos(inclination), np.sin(inclination)
        x_rot = x
        y_rot = y * cos_i - z * sin_i
        z_rot = y * sin_i + z * cos_i

        r_cylindrical = np.sqrt(x_rot**2 + y_rot**2)
        torus_r_dynamic = torus_r_distance * (
            np.sqrt(z_rot**2 + r_cylindrical**2) / r0
        ) ** q
        theta = np.where(
            r_cylindrical > torus_r_dynamic,
            np.arctan2(z_rot, torus_r_dynamic - r_cylindrical),
            np.arctan2(z_rot, r_cylindrical - torus_r_dynamic),
        )

        with np.errstate(divide="ignore", invalid="ignore"):
            bx_pol = -pol_mag_field_strength * np.sin(theta) * (
                x_rot / r_cylindrical
            )
            by_pol = -pol_mag_field_strength * np.sin(theta) * (
                y_rot / r_cylindrical
            )
        bz_pol = pol_mag_field_strength * np.cos(theta)
        bx_pol = np.nan_to_num(bx_pol)
        by_pol = np.nan_to_num(by_pol)

        phi_rot = np.arctan2(y_rot, x_rot)
        # Both components share the inclined axis, so the toroidal reversal
        # plane is the rotated midplane z_rot = 0.
        flip = np.where(z_rot < 0.0, -1.0, 1.0)
        bx_tor = pol_mag_field_strength * ratio * -np.sin(phi_rot) * flip
        by_tor = pol_mag_field_strength * ratio * np.cos(phi_rot) * flip
        if anti_rotate:
            bx_tor = -bx_tor
            by_tor = -by_tor

        bx_rot = bx_pol + bx_tor
        by_rot = by_pol + by_tor
        bz_rot = bz_pol

        bx = bx_rot
        by = by_rot * cos_i + bz_rot * sin_i
        bz = -by_rot * sin_i + bz_rot * cos_i
        return bx, by, bz


    def B_field_hourglass_aligned(
        self,
        position,
        alpha_cm2=1.0e-33,
        core_radius_au=np.inf,
        anti_rotate=False,
    ):
        """Return the inclination-aware aligned hourglass field."""
        return self.B_field_hourglass_incl(
            position,
            alpha_cm2=alpha_cm2,
            core_radius_au=core_radius_au,
            inclination_angle=self.inclination_angle,
            anti_rotate=anti_rotate,
        )


    def B_field_hourglass_incl(
        self,
        position,
        alpha_cm2=1.0e-33,
        core_radius_au=np.inf,
        inclination_angle=0.0,
        anti_rotate=False,
    ):
        """Return an inclined hourglass-poloidal plus toroidal field.

        This follows the same coordinate/vector rotation convention as
        :meth:`B_field_plaw_incl`, replacing only the power-law poloidal
        geometry with the Greta Masters thesis hourglass field.
        """
        x, y, z = (np.asarray(component) for component in position)
        alpha_cm2 = float(alpha_cm2)
        core_radius_au = float(core_radius_au)
        if not np.isfinite(alpha_cm2) or alpha_cm2 < 0.0:
            raise ValueError("alpha_cm2 must be finite and non-negative")
        if np.isnan(core_radius_au) or core_radius_au <= 0.0:
            raise ValueError("core_radius_au must be positive or np.inf")

        inclination = np.deg2rad(float(inclination_angle))
        cos_i, sin_i = np.cos(inclination), np.sin(inclination)
        x_rot = x
        y_rot = y * cos_i - z * sin_i
        z_rot = y * sin_i + z * cos_i

        au_in_cm = 1.495978707e13
        alpha_au2 = alpha_cm2 * au_in_cm**2
        exponential = np.exp(-alpha_au2 * z_rot**2)
        scale = self.mag_field_strength
        bx_pol = scale * alpha_au2 * x_rot * z_rot * exponential
        by_pol = scale * alpha_au2 * y_rot * z_rot * exponential
        bz_pol = np.full(
            np.broadcast(x, y, z).shape,
            scale,
            dtype=np.result_type(x, y, z, float),
        )

        if np.isfinite(core_radius_au):
            radius = np.sqrt(x_rot**2 + y_rot**2 + z_rot**2)
            outside = radius > core_radius_au
            bx_pol = np.where(outside, 0.0, bx_pol)
            by_pol = np.where(outside, 0.0, by_pol)
            bz_pol = np.where(outside, scale, bz_pol)

        phi_rot = np.arctan2(y_rot, x_rot)
        # Both components share the inclined axis, so the toroidal reversal
        # plane is the rotated midplane z_rot = 0.
        flip = np.where(z_rot < 0.0, -1.0, 1.0)
        bx_tor = scale * self.ratio * -np.sin(phi_rot) * flip
        by_tor = scale * self.ratio * np.cos(phi_rot) * flip
        if anti_rotate:
            bx_tor = -bx_tor
            by_tor = -by_tor

        bx_rot = bx_pol + bx_tor
        by_rot = by_pol + by_tor
        bz_rot = bz_pol

        bx = bx_rot
        by = by_rot * cos_i + bz_rot * sin_i
        bz = -by_rot * sin_i + bz_rot * cos_i
        return bx, by, bz
