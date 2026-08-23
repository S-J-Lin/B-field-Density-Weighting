"""Scientific validation tests for polarization maps and fitting conventions.

These tests intentionally exercise scientific invariants rather than code style.
The production magnetic-field equations are never patched or rewritten; where a
uniform field is required analytically, the map maker's field evaluator is
temporarily replaced only inside that test.
"""

from __future__ import annotations

import contextlib
import importlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import package_Bfield_DensityWeight as dw


def axial_difference_deg(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Return signed axial differences in degrees in [-90, 90)."""
    return np.rad2deg(dw.axial_pa_difference(first, second))


def compact_config(**changes) -> dw.ModelConfig:
    """Small deterministic map configuration for scientific unit tests."""
    values = dict(
        quick_test=False,
        nx=9,
        ny=7,
        n_los=11,
        map_half_size_au=4.5,
        los_half_size_au=5.5,
        polaris_center_sampling=True,
        radiative_transfer_mode="thin",
        temperature_profile="constant",
        dust_temperature_k=30.0,
        postprocess_rotation_deg=0.0,
        postprocess_nx=None,
        postprocess_ny=None,
        beam_sigma_x_pixels=None,
        beam_sigma_y_pixels=None,
    )
    values.update(changes)
    return dw.ModelConfig(**values)


def run_uniform_map(
    angle_deg: float,
    density_scale: float = 1.0,
    bz: float = 0.0,
    **config_changes,
) -> dict:
    """Run the complete map path with an analytic spatially uniform field."""
    config = compact_config(**config_changes)
    angle = np.deg2rad(angle_deg)

    def density(x, y, z, parameters):
        return np.full(np.broadcast(x, y, z).shape, density_scale, dtype=float)

    def field(position, parameters):
        shape = np.broadcast(*position).shape
        return (
            np.full(shape, np.cos(angle), dtype=np.float32),
            np.full(shape, np.sin(angle), dtype=np.float32),
            np.full(shape, bz, dtype=np.float32),
        )

    with mock.patch.object(dw, "total_density", side_effect=density), mock.patch.object(
        dw, "evaluate_magnetic_field", side_effect=field
    ), contextlib.redirect_stdout(io.StringIO()):
        return dw.compute_polarization_maps(config, return_stages=True)


class UniformFieldAndConventionTests(unittest.TestCase):
    def test_uniform_field_has_uniform_pa(self) -> None:
        result = run_uniform_map(31.0)
        pa = result["native"]["PA_B"]
        self.assertLess(float(np.max(np.abs(axial_difference_deg(pa, np.deg2rad(31.0))))), 2e-5)

    def test_density_normalization_does_not_change_pa(self) -> None:
        low = run_uniform_map(31.0, density_scale=1.0e-20)["native"]["PA_B"]
        high = run_uniform_map(31.0, density_scale=7.3e-17)["native"]["PA_B"]
        np.testing.assert_allclose(axial_difference_deg(low, high), 0.0, atol=1e-10)

    def test_known_field_rotations_are_recovered_axially(self) -> None:
        for angle in (0.0, 45.0, 90.0, 135.0, 180.0):
            with self.subTest(angle=angle):
                pa = run_uniform_map(angle)["native"]["PA_B"]
                expected = np.deg2rad(angle % 180.0)
                np.testing.assert_allclose(
                    axial_difference_deg(pa, expected), 0.0, atol=2e-5
                )

    def test_e_and_b_pa_differ_by_exactly_90_degrees(self) -> None:
        result = run_uniform_map(23.0)["native"]
        difference = np.abs(axial_difference_deg(result["PA_B"], result["PA_E"]))
        np.testing.assert_allclose(difference, 90.0, atol=2e-5)

    def test_analytic_q_u_signs(self) -> None:
        expected = {
            0.0: (-1, 0),
            45.0: (0, -1),
            90.0: (1, 0),
            135.0: (0, 1),
        }
        for angle, (q_sign, u_sign) in expected.items():
            with self.subTest(angle=angle):
                maps = run_uniform_map(angle)["native"]
                q_value = float(np.mean(maps["Q"]))
                u_value = float(np.mean(maps["U"]))
                scale = max(abs(q_value), abs(u_value), np.finfo(float).tiny)
                if q_sign:
                    self.assertEqual(int(np.sign(q_value)), q_sign)
                else:
                    self.assertLess(abs(q_value), 2e-6 * scale)
                if u_sign:
                    self.assertEqual(int(np.sign(u_value)), u_sign)
                else:
                    self.assertLess(abs(u_value), 2e-6 * scale)


class CoordinateAndSamplingTests(unittest.TestCase):
    def test_identity_observer_basis_and_los_direction(self) -> None:
        np.testing.assert_allclose(dw.rotation_matrix(0.0, 0.0, 0.0), np.eye(3), atol=1e-7)
        config = compact_config(n_los=8)
        _, _, z, x_model, y_model, z_model = dw.build_observer_grid(config)
        self.assertTrue(np.all(np.diff(z) > 0.0))
        np.testing.assert_allclose(z_model[0, 0], z)
        self.assertTrue(np.allclose(x_model[:, :, 0], x_model[:, :, -1]))
        self.assertTrue(np.allclose(y_model[:, :, 0], y_model[:, :, -1]))

    def test_center_sampled_path_length_is_exact_domain_width(self) -> None:
        for count in (1, 2, 7, 64):
            config = compact_config(n_los=count, los_half_size_au=17.0)
            _, _, z, *_ = dw.build_observer_grid(config)
            ds = float(z[1] - z[0]) if count > 1 else 34.0
            self.assertAlmostEqual(ds * count, 34.0, places=5)

    def test_position_angle_does_not_change_los_axis(self) -> None:
        z_axis = np.array([0.0, 0.0, 1.0])
        for pa in (0.0, 45.0, 135.0):
            transformed = dw.rotation_matrix(37.0, pa, 81.0) @ z_axis
            self.assertAlmostEqual(float(np.linalg.norm(transformed)), 1.0, places=6)
            self.assertAlmostEqual(float(transformed[2]), np.cos(np.deg2rad(37.0)), places=6)

    def test_quick_mode_explicitly_overrides_production_dimensions(self) -> None:
        config = dw.ModelConfig(
            quick_test=True,
            nx=100,
            ny=90,
            n_los=200,
            quick_nx=5,
            quick_ny=7,
            quick_n_los=9,
        )
        x, y, z, *_ = dw.build_observer_grid(config)
        self.assertEqual((x.size, y.size, z.size), (5, 7, 9))

    def test_fits_loader_transposes_y_x_to_internal_x_y(self) -> None:
        try:
            from astropy.io import fits
        except ImportError:  # pragma: no cover - declared project dependency
            self.skipTest("astropy unavailable")
        cube = np.zeros((6, 1, 3, 5), dtype=float)
        cube[0, 0] = np.arange(15).reshape(3, 5)
        cube[1, 0] = cube[0, 0] + 100.0
        cube[2, 0] = cube[0, 0] + 200.0
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "map.fits"
            fits.PrimaryHDU(cube).writeto(path)
            loaded = dw.load_polaris_stokes_fits(path)
        self.assertEqual(loaded["I"].shape, (5, 3))
        np.testing.assert_array_equal(loaded["I"], cube[0, 0].T)
        np.testing.assert_array_equal(loaded["Q"], cube[1, 0].T)
        np.testing.assert_array_equal(loaded["U"], cube[2, 0].T)


class SymmetryTests(unittest.TestCase):
    def test_pure_hourglass_expected_mirror_symmetry(self) -> None:
        config = compact_config(
            nx=21,
            ny=21,
            n_los=31,
            map_half_size_au=600.0,
            los_half_size_au=600.0,
            magnetic_field_model="hourglass",
            hourglass_alpha_cm2=1.0e-33,
            ratio=0.0,
            inclination_deg=90.0,
        )

        def uniform_density(x, y, z, parameters):
            return np.ones(np.broadcast(x, y, z).shape)

        with mock.patch.object(dw, "total_density", side_effect=uniform_density), contextlib.redirect_stdout(io.StringIO()):
            result = dw.compute_polarization_maps(config, return_stages=True)["native"]
        q, u = result["Q"], result["U"]
        q_scale = float(np.max(np.abs(q)))
        u_scale = float(np.max(np.abs(u)))
        np.testing.assert_allclose(q, np.flip(q, axis=0), rtol=2e-5, atol=2e-5*q_scale)
        np.testing.assert_allclose(q, np.flip(q, axis=1), rtol=2e-5, atol=2e-5*q_scale)
        np.testing.assert_allclose(u, -np.flip(u, axis=0), rtol=2e-5, atol=2e-5*u_scale)
        np.testing.assert_allclose(u, -np.flip(u, axis=1), rtol=2e-5, atol=2e-5*u_scale)

    def test_pure_toroidal_expected_symmetry(self) -> None:
        axis = np.linspace(-5.0, 5.0, 41)
        x, y = np.meshgrid(axis, axis, indexing="ij")
        radius2 = x*x + y*y
        bx = np.divide(-y, np.sqrt(radius2), out=np.zeros_like(x), where=radius2 > 0.0)
        by = np.divide(x, np.sqrt(radius2), out=np.zeros_like(y), where=radius2 > 0.0)
        q = by*by - bx*bx
        u = -2.0*bx*by
        np.testing.assert_allclose(q, np.flip(q, axis=0), atol=1e-14)
        np.testing.assert_allclose(q, np.flip(q, axis=1), atol=1e-14)
        np.testing.assert_allclose(u, -np.flip(u, axis=0), atol=1e-14)
        np.testing.assert_allclose(u, -np.flip(u, axis=1), atol=1e-14)
        np.testing.assert_allclose(q, np.flip(np.flip(q, 0), 1), atol=1e-14)
        np.testing.assert_allclose(u, np.flip(np.flip(u, 0), 1), atol=1e-14)


class LosAndTransferTests(unittest.TestCase):
    def test_additive_modes_are_exactly_order_independent(self) -> None:
        rng = np.random.default_rng(370)
        for mode in ("density_weighted", "thin"):
            values = rng.normal(size=(3, 4, 17))
            forward = dw._integrate_optically_thin(*values, ds=0.37)
            reverse = dw._integrate_optically_thin(
                values[0, ..., ::-1], values[1, ..., ::-1], values[2, ..., ::-1], ds=0.37
            )
            for first, second in zip(forward, reverse):
                np.testing.assert_allclose(first, second, rtol=1e-14, atol=1e-14)

    def test_scalar_uniform_source_slab_is_order_independent(self) -> None:
        rho = np.array([0.2, 0.8, 1.1, 0.4])[None, None, :]
        kappa = 0.7
        source = np.array([3.0, -0.4, 0.2])
        j = tuple(rho*kappa*component for component in source)
        forward = dw._integrate_scalar_transfer(*j, rho, kappa, 0.6)
        reverse = dw._integrate_scalar_transfer(
            j[0][..., ::-1], j[1][..., ::-1], j[2][..., ::-1],
            rho[..., ::-1], kappa, 0.6
        )
        np.testing.assert_allclose(forward, reverse, rtol=1e-13, atol=1e-14)

    def test_linear_rt_changes_with_layer_order_at_moderate_depth(self) -> None:
        rho = np.ones(2)
        weight = np.ones(2)
        c = np.array([1.0, 0.0])
        s = np.array([0.0, 1.0])
        jI = np.ones(2)
        jQ = 0.3*c
        jU = 0.3*s
        args = (rho, weight, c, s, 0.8, 0.3, 1.0, 1.0, 1.0)
        forward = dw._integrate_linear_dichroic_transfer(jI, jQ, jU, *args)
        reverse = dw._integrate_linear_dichroic_transfer(
            jI[::-1], jQ[::-1], jU[::-1],
            rho[::-1], weight[::-1], c[::-1], s[::-1], 0.8, 0.3, 1.0, 1.0, 1.0,
        )
        pa_forward = 0.5*np.arctan2(forward[2], forward[1])
        pa_reverse = 0.5*np.arctan2(reverse[2], reverse[1])
        self.assertGreater(abs(float(axial_difference_deg(pa_forward, pa_reverse))), 0.1)


class BeamAndImageProcessingTests(unittest.TestCase):
    def test_beam_is_applied_to_stokes_before_pa(self) -> None:
        shape = (33, 33)
        I = np.ones(shape)
        Q = np.zeros(shape)
        U = np.zeros(shape)
        Q[12, 16] = 1.0
        U[20, 16] = 1.0
        config = compact_config(
            beam_sigma_x_pixels=2.0,
            beam_sigma_y_pixels=2.0,
        )
        out_i, out_q, out_u = dw.postprocess_stokes_maps(I, Q, U, config)
        _, _, pa_e, _ = dw._derive_polarization_products(out_i, out_q, out_u)
        expected = 0.5*np.arctan2(out_u, out_q)
        np.testing.assert_allclose(dw.axial_pa_difference(pa_e, expected), 0.0, atol=1e-14)

    def test_uniform_pa_survives_rotation_beam_and_resize(self) -> None:
        shape = (31, 27)
        angle = np.deg2rad(17.0)
        I = np.ones(shape)
        Q = np.full(shape, np.cos(2.0*angle))
        U = np.full(shape, np.sin(2.0*angle))
        config = compact_config(
            postprocess_rotation_deg=23.0,
            postprocess_nx=23,
            postprocess_ny=19,
            beam_sigma_x_pixels=2.5,
            beam_sigma_y_pixels=1.2,
            beam_position_angle_deg=31.0,
        )
        _, q, u = dw.postprocess_stokes_maps(I, Q, U, config)
        output_pa = 0.5*np.arctan2(u, q)
        expected = angle - np.deg2rad(23.0)
        np.testing.assert_allclose(axial_difference_deg(output_pa, expected), 0.0, atol=2e-10)


class NumericalEdgeTests(unittest.TestCase):
    def test_nearly_los_field_is_finite_and_strongly_depolarized(self) -> None:
        result = run_uniform_map(37.0, bz=1.0e12)["native"]
        for name in ("I", "Q", "U", "P", "polarization_fraction"):
            self.assertTrue(np.all(np.isfinite(result[name])))
        self.assertLess(float(np.max(result["polarization_fraction"])), 1e-20)

    def test_zero_density_produces_exact_zero_stokes(self) -> None:
        result = run_uniform_map(20.0, density_scale=0.0)["native"]
        for name in ("I", "Q", "U", "P", "polarization_fraction"):
            np.testing.assert_array_equal(result[name], 0.0)

    def test_density_is_zero_outside_configured_boundary(self) -> None:
        config = compact_config(density_outer_radius_au=10.0)
        rho = dw.total_density(
            np.array([0.0, 11.0, 30.0]),
            np.zeros(3),
            np.zeros(3),
            config,
        )
        np.testing.assert_array_equal(rho[1:], 0.0)

    @unittest.expectedFailure
    def test_zero_polarization_has_undefined_pa(self) -> None:
        """Known scientific bug: current code returns finite PA for Q=U=0."""
        _, _, pa_e, pa_b = dw._derive_polarization_products(
            np.ones((2, 2)), np.zeros((2, 2)), np.zeros((2, 2))
        )
        self.assertTrue(np.all(np.isnan(pa_e)))
        self.assertTrue(np.all(np.isnan(pa_b)))


class DeterminismAndFittingRiskTests(unittest.TestCase):
    def test_local_forward_model_is_deterministic(self) -> None:
        first = run_uniform_map(28.0)["native"]
        second = run_uniform_map(28.0)["native"]
        for name in ("I", "Q", "U", "PA_E", "PA_B"):
            np.testing.assert_array_equal(first[name], second[name])

    def test_local_and_server_stokes_rotation_conventions_match(self) -> None:
        import shutil
        module, temporary, old_path, old_tmp = self._load_fitting_module()
        try:
            rng = np.random.default_rng(370)
            i_xy = rng.normal(size=(17, 13))
            q_xy = rng.normal(size=(17, 13))
            u_xy = rng.normal(size=(17, 13))
            angle = 37.0
            config = compact_config(postprocess_rotation_deg=angle)
            local = dw.postprocess_stokes_maps(i_xy, q_xy, u_xy, config)
            server_q_yx, server_u_yx = module.rotate_polarization(
                q_xy.T, u_xy.T, angle
            )
            from scipy.ndimage import rotate
            server_i_yx = rotate(
                i_xy.T, angle, reshape=False, order=5, mode="nearest"
            )
            np.testing.assert_allclose(local[0], server_i_yx.T, rtol=0.0, atol=0.0)
            np.testing.assert_allclose(local[1], server_q_yx.T, rtol=0.0, atol=0.0)
            np.testing.assert_allclose(local[2], server_u_yx.T, rtol=0.0, atol=0.0)
        finally:
            shutil.rmtree(temporary, ignore_errors=True)
            sys.path[:] = old_path
            if old_tmp is None:
                os.environ.pop("POLARIS_TMP_BASE", None)
            else:
                os.environ["POLARIS_TMP_BASE"] = old_tmp

    def test_server_compressed_fits_reader_is_numerically_identical(self) -> None:
        import shutil
        module, temporary, old_path, old_tmp = self._load_fitting_module()
        try:
            data_dir = (
                Path(__file__).resolve().parents[1]
                / "diagnostics" / "hops370_fixed_run" / "output" / "data"
            )
            if not (
                (data_dir / "polaris_detector_nr0001.fits").exists()
                and (data_dir / "polaris_detector_nr0001.fits.gz").exists()
            ):
                self.skipTest("optional compressed/uncompressed POLARIS FITS fixture absent")
            uncompressed = module._read_polaris_iqu(
                str(data_dir / "polaris_detector_nr0001.fits")
            )
            compressed = module._read_polaris_iqu(
                str(data_dir / "polaris_detector_nr0001.fits.gz")
            )
            for first, second in zip(uncompressed, compressed):
                np.testing.assert_array_equal(first, second)
        finally:
            shutil.rmtree(temporary, ignore_errors=True)
            sys.path[:] = old_path
            if old_tmp is None:
                os.environ.pop("POLARIS_TMP_BASE", None)
            else:
                os.environ["POLARIS_TMP_BASE"] = old_tmp

    @staticmethod
    def _load_fitting_module():
        server_dir = Path(__file__).resolve().parents[1] / "server_mpi_aligned"
        old_path = list(sys.path)
        old_tmp = os.environ.get("POLARIS_TMP_BASE")
        temporary = tempfile.mkdtemp(prefix="polaris-fitting-test-")
        try:
            os.environ["POLARIS_TMP_BASE"] = temporary
            sys.path.insert(0, str(server_dir))
            sys.modules.pop("py_package_fitting_polaris_model", None)
            return importlib.import_module("py_package_fitting_polaris_model"), temporary, old_path, old_tmp
        except Exception:
            import shutil
            shutil.rmtree(temporary, ignore_errors=True)
            sys.path[:] = old_path
            if old_tmp is None:
                os.environ.pop("POLARIS_TMP_BASE", None)
            else:
                os.environ["POLARIS_TMP_BASE"] = old_tmp
            raise

    @unittest.expectedFailure
    def test_mcmc_rejects_undefined_model_pa(self) -> None:
        """Known fitting bug: I>0 and Q=U=0 currently yield finite likelihood."""
        import shutil
        module, temporary, old_path, old_tmp = self._load_fitting_module()
        try:
            params = np.array([100.0, 0.2, 0.0, 1.0])
            observed = np.zeros((5, 5))
            sigma = np.ones((5, 5))
            with mock.patch.object(
                module,
                "run_polaris",
                return_value=(np.ones((5, 5)), np.zeros((5, 5)), np.zeros((5, 5))),
            ):
                value = module.log_prob(params, observed, sigma)
            self.assertEqual(value, -np.inf)
        finally:
            shutil.rmtree(temporary, ignore_errors=True)
            sys.path[:] = old_path
            if old_tmp is None:
                os.environ.pop("POLARIS_TMP_BASE", None)
            else:
                os.environ["POLARIS_TMP_BASE"] = old_tmp


if __name__ == "__main__":
    unittest.main()
