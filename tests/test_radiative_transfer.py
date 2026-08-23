"""Analytic tests for the simplified POLARIS-like LOS Stokes transfer."""

from __future__ import annotations

import unittest

import numpy as np

import package_Bfield_DensityWeight as dw


class RadiativeTransferTests(unittest.TestCase):
    def test_rt_weighted_alias_resolves_to_thin(self) -> None:
        config = dw.ModelConfig(radiative_transfer_mode="rt_weighted")
        self.assertEqual(dw._validate_transfer_config(config), "thin")

    def test_zero_extinction_linear_rt_equals_thin_sum(self) -> None:
        jI = np.array([1.0, 2.0, 0.5])
        jQ = np.array([0.2, -0.1, 0.3])
        jU = np.array([-0.4, 0.25, 0.1])
        rho = np.array([2.0, 3.0, 4.0])
        weight = np.ones(3)
        cos_2psi = np.array([1.0, 0.0, -1.0])
        sin_2psi = np.array([0.0, 1.0, 0.0])
        ds = 0.7

        expected = dw._integrate_optically_thin(jI, jQ, jU, ds)
        actual = dw._integrate_linear_dichroic_transfer(
            jI,
            jQ,
            jU,
            rho,
            weight,
            cos_2psi,
            sin_2psi,
            kappa_ext_cm2_g=0.0,
            kappa_P_ext_cm2_g=0.0,
            p0=0.2,
            f_align=1.0,
            ds_cm=ds,
        )
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1.0e-14)

    def test_density_and_thin_have_same_pa_for_uniform_thermal_weight(self) -> None:
        rho = np.array([1.0, 3.0, 2.0, 4.0])
        weight = np.array([1.0, 0.8, 0.6, 1.0])
        angles = np.deg2rad(np.array([90.0, 110.0, 75.0, 100.0]))
        cos_2psi = np.cos(2.0 * angles)
        sin_2psi = np.sin(2.0 * angles)
        p0 = 0.15

        density_j = dw._density_weighted_emissivity(
            rho, p0, weight, cos_2psi, sin_2psi
        )
        thin_j = dw._thermal_stokes_emissivity(
            rho,
            np.full_like(rho, 5.0),
            kappa_I_cm2_g=2.0,
            kappa_P_cm2_g=0.7,
            p0=p0,
            f_align=1.0,
            inclination_weight=weight,
            cos_2psi=cos_2psi,
            sin_2psi=sin_2psi,
        )
        density_stokes = dw._integrate_optically_thin(*density_j, ds=2.0)
        thin_stokes = dw._integrate_optically_thin(*thin_j, ds=7.0)
        density_pa = 0.5 * np.arctan2(density_stokes[2], density_stokes[1])
        thin_pa = 0.5 * np.arctan2(thin_stokes[2], thin_stokes[1])
        self.assertAlmostEqual(float(dw.axial_pa_difference(density_pa, thin_pa)), 0.0, places=13)

    def test_scalar_transfer_matches_isothermal_slab(self) -> None:
        n_cells = 8
        ds = 0.25
        rho = np.full((1, 1, n_cells), 2.0)
        kappa = 0.3
        alpha = 2.0 * kappa
        source_function = 4.5
        jI = np.full_like(rho, alpha * source_function)
        zeros = np.zeros_like(rho)

        I, Q, U = dw._integrate_scalar_transfer(jI, zeros, zeros, rho, kappa, ds)
        expected = source_function * (1.0 - np.exp(-alpha * n_cells * ds))
        np.testing.assert_allclose(I, expected, rtol=1.0e-13, atol=1.0e-14)
        np.testing.assert_array_equal(Q, 0.0)
        np.testing.assert_array_equal(U, 0.0)

    def test_single_cell_normal_modes_match_analytic_solution(self) -> None:
        alpha_I = np.array(0.7)
        alpha_P = np.array(0.2)
        jI = np.array(0.9)
        jQ = np.array(0.1)
        jU = np.array(0.05)
        ds = 1.3

        I, Q, U = dw._propagate_linear_dichroic_cell(
            np.array(0.0),
            np.array(0.0),
            np.array(0.0),
            jI,
            jQ,
            jU,
            alpha_I,
            alpha_P,
            np.array(1.0),
            np.array(0.0),
            ds,
        )
        plus = (jI + jQ) * (1.0 - np.exp(-(alpha_I + alpha_P) * ds)) / (alpha_I + alpha_P)
        minus = (jI - jQ) * (1.0 - np.exp(-(alpha_I - alpha_P) * ds)) / (alpha_I - alpha_P)
        expected_I = 0.5 * (plus + minus)
        expected_Q = 0.5 * (plus - minus)
        expected_U = jU * (1.0 - np.exp(-alpha_I * ds)) / alpha_I
        np.testing.assert_allclose((I, Q, U), (expected_I, expected_Q, expected_U), rtol=1.0e-13)

    def test_isothermal_dichroic_slab_at_moderate_optical_depth(self) -> None:
        n_cells = 6
        ds = 0.4
        rho = np.ones(n_cells)
        weight = np.ones(n_cells)
        cos_2psi = np.ones(n_cells)
        sin_2psi = np.zeros(n_cells)
        kappa_I = 0.8
        kappa_P = 0.2
        source_function = 2.5
        jI = np.full(n_cells, kappa_I * source_function)
        jQ = np.full(n_cells, kappa_P * source_function)
        jU = np.zeros(n_cells)

        I, Q, U = dw._integrate_linear_dichroic_transfer(
            jI, jQ, jU, rho, weight, cos_2psi, sin_2psi,
            kappa_I, kappa_P, 1.0, 1.0, ds,
        )
        length = n_cells * ds
        plus = source_function * (1.0 - np.exp(-(kappa_I + kappa_P) * length))
        minus = source_function * (1.0 - np.exp(-(kappa_I - kappa_P) * length))
        np.testing.assert_allclose(I, 0.5 * (plus + minus), rtol=1.0e-13)
        np.testing.assert_allclose(Q, 0.5 * (plus - minus), rtol=1.0e-13)
        np.testing.assert_allclose(U, 0.0, atol=1.0e-14)

    def test_layer_order_only_matters_with_optical_depth(self) -> None:
        rho = np.ones(2)
        weight = np.ones(2)
        cos_2psi = np.array([1.0, 0.0])
        sin_2psi = np.array([0.0, 1.0])
        kappa_I = 0.8
        kappa_P = 0.4
        source_function = 2.0
        jI = np.full(2, kappa_I * source_function)
        jQ = kappa_P * source_function * cos_2psi
        jU = kappa_P * source_function * sin_2psi

        thin_forward = dw._integrate_optically_thin(jI, jQ, jU, 1.0)
        thin_reverse = dw._integrate_optically_thin(jI[::-1], jQ[::-1], jU[::-1], 1.0)
        np.testing.assert_allclose(thin_forward, thin_reverse, rtol=0.0, atol=0.0)

        thick_forward = dw._integrate_linear_dichroic_transfer(
            jI, jQ, jU, rho, weight, cos_2psi, sin_2psi,
            kappa_I, kappa_P, 1.0, 1.0, 1.0,
        )
        thick_reverse = dw._integrate_linear_dichroic_transfer(
            jI[::-1], jQ[::-1], jU[::-1], rho[::-1], weight[::-1],
            cos_2psi[::-1], sin_2psi[::-1],
            kappa_I, kappa_P, 1.0, 1.0, 1.0,
        )
        pa_forward = 0.5 * np.arctan2(thick_forward[2], thick_forward[1])
        pa_reverse = 0.5 * np.arctan2(thick_reverse[2], thick_reverse[1])
        self.assertGreater(abs(float(dw.axial_pa_difference(pa_forward, pa_reverse))), 1.0e-2)

    def test_existing_stokes_and_e_to_b_conventions(self) -> None:
        # Projected B along +x: thermal E is along +y, so Q<0 and PA_B=0.
        jI, jQ, jU = dw._density_weighted_emissivity(
            np.array([1.0]),
            1.0,
            np.array([1.0]),
            np.array([-1.0]),
            np.array([0.0]),
        )
        I, Q, U = dw._integrate_optically_thin(jI, jQ, jU, 1.0)
        _, _, pa_e, pa_b = dw._derive_polarization_products(
            np.array(I), np.array(Q), np.array(U)
        )
        self.assertLess(float(Q), 0.0)
        self.assertAlmostEqual(abs(float(pa_e)), np.pi / 2.0, places=13)
        self.assertAlmostEqual(float(pa_b), 0.0, places=13)

        # Projected B at +45 degrees retains the existing POLARIS U<0 sign.
        _, q45, u45 = dw._density_weighted_emissivity(
            np.array([1.0]),
            1.0,
            np.array([1.0]),
            np.array([0.0]),
            np.array([-1.0]),
        )
        self.assertAlmostEqual(float(q45[0]), 0.0, places=13)
        self.assertLess(float(u45[0]), 0.0)


if __name__ == "__main__":
    unittest.main()
