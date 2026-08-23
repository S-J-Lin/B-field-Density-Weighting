"""Mathematical and non-regression tests for reusable plotting utilities."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

import package_Bfield_DensityWeight as dw
from astroplot.polarization import (
    axial_pa_difference,
    polarization_segments,
    stokes_to_pa,
    wrap_pa,
)
from astroplot.residuals import pa_residual, residual_statistics
from astroplot.utils import save_figure


class PolarizationMathTests(unittest.TestCase):
    def test_degree_wrapping_is_axial(self) -> None:
        values = np.array([-181.0, -90.0, -1.0, 0.0, 179.0, 180.0, 359.0])
        np.testing.assert_allclose(
            wrap_pa(values, unit="deg"),
            [179.0, 90.0, 179.0, 0.0, 179.0, 0.0, 179.0],
        )
        np.testing.assert_allclose(
            wrap_pa(values, unit="deg", signed=True),
            [-1.0, -90.0, -1.0, 0.0, -1.0, 0.0, -1.0],
        )

    def test_axial_difference_crosses_180_boundary(self) -> None:
        result = axial_pa_difference(np.array([1.0, 179.0]), np.array([179.0, 1.0]))
        np.testing.assert_allclose(result, [2.0, -2.0])

    def test_stokes_conversion_matches_active_repository_convention(self) -> None:
        rng = np.random.default_rng(20260823)
        q = rng.normal(size=(7, 5))
        u = rng.normal(size=(7, 5))
        expected_e = np.mod(0.5 * np.arctan2(u, q) + np.pi / 2.0, np.pi) - np.pi / 2.0
        expected_b = np.mod(expected_e + np.pi, np.pi) - np.pi / 2.0
        np.testing.assert_allclose(stokes_to_pa(q, u, field="E"), expected_e)
        np.testing.assert_allclose(
            axial_pa_difference(stokes_to_pa(q, u, field="B"), expected_b, unit="rad"),
            0.0,
            atol=2e-15,
        )

    def test_stokes_conversion_matches_forward_model_private_helper(self) -> None:
        rng = np.random.default_rng(17)
        i = np.ones((4, 3))
        q, u = rng.normal(size=(2, 4, 3))
        _, _, legacy_e, legacy_b = dw._derive_polarization_products(i, q, u)
        np.testing.assert_array_equal(stokes_to_pa(q, u, field="E"), legacy_e)
        np.testing.assert_allclose(
            axial_pa_difference(stokes_to_pa(q, u, field="B"), legacy_b, unit="rad"),
            0.0,
            atol=2e-15,
        )

    def test_fixed_segments_preserve_notebook_half_length_convention(self) -> None:
        angles = np.array([[0.0, 90.0]])
        segments = polarization_segments(angles, length=2.0, unit="deg")
        expected = np.array([
            [[-2.0, 0.0], [2.0, 0.0]],
            [[1.0, -2.0], [1.0, 2.0]],
        ])
        np.testing.assert_allclose(segments, expected, atol=1e-15)

    def test_pi_weighted_segments_scale_by_peak(self) -> None:
        segments = polarization_segments(
            np.zeros((1, 2)), length=4.0, weights=np.array([[1.0, 2.0]]),
            fixed_length=False, unit="deg",
        )
        half_lengths = (segments[:, 1, 0] - segments[:, 0, 0]) / 2.0
        np.testing.assert_allclose(half_lengths, [2.0, 4.0])


class ResidualAndSavingTests(unittest.TestCase):
    def test_residual_uses_requested_formula(self) -> None:
        model = np.array([0.0, 1.0, 179.0, 90.0])
        observed = np.array([0.0, 179.0, 1.0, 0.0])
        expected = ((model - observed + 90.0) % 180.0) - 90.0
        np.testing.assert_array_equal(pa_residual(model, observed), expected)
        self.assertEqual(residual_statistics(expected)["count"], 4)

    def test_publication_png_rejects_low_dpi(self) -> None:
        import matplotlib.pyplot as plt

        fig, _ = plt.subplots()
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                save_figure(fig, Path(directory) / "figure.png", publication=True, dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    unittest.main()
