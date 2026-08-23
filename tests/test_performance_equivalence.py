"""Numerical-equivalence guards for the explicit MCMC prepared context."""

from __future__ import annotations

import unittest
from dataclasses import replace

import numpy as np

import package_Bfield_DensityWeight as dw


def representative_config(**changes) -> dw.ModelConfig:
    values = dict(
        quick_test=False,
        nx=13,
        ny=11,
        n_los=17,
        map_half_size_au=800.0,
        los_half_size_au=1200.0,
        polaris_center_sampling=True,
        observing_frequency_hz=None,
        observing_wavelength_m=1.0e-3,
        temperature_profile="power_law",
        torus_r_distance=100.0,
        ratio=0.6,
        misalignment_angle_deg=30.0,
        q=1.02,
        inclination_deg=74.0,
        p0=0.15,
        postprocess_rotation_deg=23.0,
        postprocess_rotation_order=5,
        beam_sigma_x_pixels=1.7,
        beam_sigma_y_pixels=1.1,
        beam_position_angle_deg=31.0,
    )
    values.update(changes)
    return dw.ModelConfig(**values)


def fixed_pa_log_likelihood(maps: dict) -> float:
    """Use the repository's existing axial Gaussian PA likelihood equation."""
    observed = np.full(maps["PA_B"].shape, np.deg2rad(17.0))
    sigma = np.full(observed.shape, np.deg2rad(5.0))
    mask = (
        np.isfinite(observed)
        & np.isfinite(maps["PA_B"])
        & np.isfinite(sigma)
        & (sigma > 0.0)
        & np.isfinite(maps["I"])
        & (maps["I"] > 0.0)
    )
    difference = (observed[mask]-maps["PA_B"][mask]+np.pi/2.0) % np.pi-np.pi/2.0
    return -0.5*float(np.sum((difference/sigma[mask])**2))


class PreparedContextEquivalenceTests(unittest.TestCase):
    def test_all_rt_modes_preserve_scientific_outputs_and_likelihood(self) -> None:
        base = representative_config(radiative_transfer_mode="thin")
        context = dw.prepare_polarization_context(base)
        for mode in ("density_weighted", "thin", "rt_weighted", "scalar", "linear_rt"):
            with self.subTest(mode=mode):
                config = replace(base, radiative_transfer_mode=mode)
                original = dw.compute_polarization_maps(
                    config, return_stages=True, verbose=False
                )
                optimized = dw.compute_polarization_maps(
                    config,
                    return_stages=True,
                    prepared_context=context,
                    verbose=False,
                )
                for stage in ("native", "processed"):
                    for name in ("I", "Q", "U", "P", "polarization_fraction", "PA_E", "PA_B"):
                        np.testing.assert_allclose(
                            optimized[stage][name],
                            original[stage][name],
                            rtol=2.0e-7,
                            atol=2.0e-7,
                            equal_nan=True,
                        )
                self.assertAlmostEqual(
                    fixed_pa_log_likelihood(optimized["processed"]),
                    fixed_pa_log_likelihood(original["processed"]),
                    places=11,
                )

    def test_magnetic_mcmc_parameters_may_change_without_repreparing(self) -> None:
        base = representative_config()
        context = dw.prepare_polarization_context(base)
        changed = replace(
            base,
            torus_r_distance=173.0,
            ratio=0.31,
            misalignment_angle_deg=41.0,
            q=0.88,
            anti_rotate=True,
        )
        original = dw.compute_polarization_maps(changed, return_stages=True, verbose=False)
        optimized = dw.compute_polarization_maps(
            changed, return_stages=True, prepared_context=context, verbose=False
        )
        for name in ("I", "Q", "U", "PA_E", "PA_B"):
            np.testing.assert_allclose(
                optimized["processed"][name],
                original["processed"][name],
                rtol=2.0e-7,
                atol=2.0e-7,
                equal_nan=True,
            )

    def test_stale_context_is_rejected_for_every_cached_science_category(self) -> None:
        base = representative_config()
        context = dw.prepare_polarization_context(base)
        changed_configs = (
            replace(base, n_los=19),
            replace(base, map_half_size_au=900.0),
            replace(base, inclination_deg=70.0),
            replace(base, density_centrifugal_radius_au=80.0),
            replace(base, temperature_reference_k=900.0),
            replace(base, observing_wavelength_m=1.1e-3),
        )
        for changed in changed_configs:
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                dw.compute_polarization_maps(
                    changed, prepared_context=context, verbose=False
                )

    def test_prepared_arrays_are_read_only(self) -> None:
        context = dw.prepare_polarization_context(representative_config())
        for name in (
            "x_sky", "y_sky", "z_los", "x_model", "y_model", "z_model",
            "rho", "valid_density", "observer_matrix", "bnu",
        ):
            self.assertFalse(getattr(context, name).flags.writeable)

    def test_fixed_beam_kernel_is_cached_per_worker(self) -> None:
        dw._cached_gaussian_beam_kernel.cache_clear()
        first = dw._cached_gaussian_beam_kernel(2.0, 1.0, 0.3)
        second = dw._cached_gaussian_beam_kernel(2.0, 1.0, 0.3)
        self.assertIs(first, second)
        info = dw._cached_gaussian_beam_kernel.cache_info()
        self.assertEqual(info.misses, 1)
        self.assertEqual(info.hits, 1)


if __name__ == "__main__":
    unittest.main()
