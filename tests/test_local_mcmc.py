"""Scientific and cache-equivalence tests for the local MCMC adapter."""

from __future__ import annotations

import unittest
from dataclasses import replace

import numpy as np

import local_mcmc as lm
import package_Bfield_DensityWeight as dw


class LocalMCMCTests(unittest.TestCase):
    def small_config(self, mode="thin") -> dw.ModelConfig:
        return replace(
            lm.build_base_config("poloidal", mode),
            nx=9,
            ny=7,
            n_los=11,
            postprocess_nx=9,
            postprocess_ny=7,
            beam_sigma_x_pixels=None,
            beam_sigma_y_pixels=None,
            postprocess_rotation_deg=0.0,
        )

    def test_parameter_mapping_changes_only_magnetic_parameters(self) -> None:
        base = self.small_config()
        changed = lm.config_for_params(base, (120.0, 0.3, -20.0, 0.9), "poloidal")
        self.assertEqual(changed.torus_r_distance, 120.0)
        self.assertEqual(changed.ratio, 0.3)
        self.assertEqual(changed.field_inclination_deg, -20.0)
        self.assertEqual(changed.q, 0.9)
        fixed = set(vars(base)) - {
            "torus_r_distance", "ratio", "field_inclination_deg", "q"
        }
        for name in fixed:
            self.assertEqual(getattr(changed, name), getattr(base, name))

    def test_cached_and_uncached_local_likelihood_are_identical(self) -> None:
        base = self.small_config()
        params = (100.0, 0.25, -15.0, 1.05)
        config = lm.config_for_params(base, params, "poloidal")
        context = dw.prepare_polarization_context(base)
        cached = dw.compute_polarization_maps(
            config, prepared_context=context, verbose=False
        )
        uncached = dw.compute_polarization_maps(config, verbose=False)
        for cached_map, uncached_map in zip(cached[:7], uncached[:7]):
            np.testing.assert_array_equal(cached_map, uncached_map)

        observed = np.mod(cached[6].T + 0.03, np.pi)
        sigma = np.full(observed.shape, 0.1)
        expected = lm.axial_pa_log_likelihood(
            uncached[6].T, uncached[0].T, observed, sigma
        )
        actual = lm.evaluate_log_prob(
            params, base, context, observed, sigma, "poloidal"
        )
        self.assertEqual(actual, expected)

    def test_axial_likelihood_wraps_across_zero_and_180_degrees(self) -> None:
        observed = np.deg2rad(np.array([[179.0]]))
        model = np.deg2rad(np.array([[1.0]]))
        sigma = np.deg2rad(np.array([[2.0]]))
        value = lm.axial_pa_log_likelihood(model, np.ones((1, 1)), observed, sigma)
        self.assertAlmostEqual(value, -0.5, places=12)

    def test_hourglass_parameter_mapping(self) -> None:
        base = self.small_config()
        base = replace(base, magnetic_field_model="hourglass_aligned")
        changed = lm.config_for_params(base, (-33.0, 0.4, 70.0), "hourglass")
        self.assertEqual(changed.hourglass_alpha_cm2, 1.0e-33)
        self.assertEqual(changed.ratio, 0.4)
        self.assertEqual(changed.field_inclination_deg, 70.0)


if __name__ == "__main__":
    unittest.main()
