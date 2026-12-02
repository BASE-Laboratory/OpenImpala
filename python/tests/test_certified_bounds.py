"""Tests for v5.3.0 certified greyscale transport bounds [J^-, J^+] across C++ and pure-Python."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import openimpala as oi
from openimpala import _certify as py_cert


def test_separable_gaussian_bin_operator_adjoint_and_row_sum() -> None:
    """1-D and 3-D separable blur+bin operators preserve unit row mass and exact transpose."""
    ops = [py_cert.build_gaussian_bin_matrix_1d(8, refinement=2, psf_sigma_fine=1.3) for _ in range(3)]
    for mat in ops:
        np.testing.assert_allclose(mat.sum(axis=1), 1.0, rtol=0.0, atol=1e-14)
        assert np.all(mat >= 0.0)

    sop = py_cert.SeparableOperator3D(ops)
    rng = np.random.default_rng(42)
    x = rng.uniform(0.0, 1.0, size=sop.fine_shape).ravel()
    y = rng.normal(size=sop.coarse_shape).ravel()
    lhs = float(y @ sop.fwd(x))
    rhs = float(sop.adj(y) @ x)
    assert abs(lhs - rhs) / max(1.0, abs(lhs)) < 1e-14


@pytest.mark.parametrize("endpoint", ["lower", "upper"])
@pytest.mark.parametrize("use_hypre", [False, True])
def test_cpp_vs_fo3d_variational_primal_gradient_and_slack_parity(
    endpoint: str, use_hypre: bool
) -> None:
    """C++ VariationalNetworkObjective matches reference EdgeNet/lower_obj/upper_obj to <1e-9."""
    oi.Session.ensure_active()
    if oi.Session._pure_python:
        pytest.skip("C++ _core backend not active in pure-Python test run")

    rng = np.random.default_rng(1234)
    shape = (10, 12, 14)
    theta = rng.uniform(0.05, 0.95, size=shape)
    s1, s2 = 1.0, 1.0e-2

    grid = py_cert.Grid3D(shape)
    net = py_cert.EdgeNet(grid)
    if endpoint == "lower":
        ref_val, ref_grad, ref_res = py_cert.lower_obj(net, theta.ravel(), s1, s2, tol=1e-13)
    else:
        ref_val, ref_grad, ref_res = py_cert.upper_obj(net, theta.ravel(), s1, s2, tol=1e-13)

    cpp_out = oi._core.eval_variational_endpoint(
        theta,
        endpoint=endpoint,
        dir=oi._core.Direction.Z,
        s1=s1,
        s2=s2,
        inner_tol=1e-13,
        inner_maxiter=400,
        use_hypre=use_hypre,
        max_grid_size=8,
    )
    assert abs(cpp_out["j_uniform"] - grid.J_uniform) < 1e-14
    assert abs(cpp_out["objective"] - ref_val) / abs(ref_val) < 1e-10
    np.testing.assert_allclose(
        cpp_out["grad"], ref_grad.reshape(shape), rtol=1e-9, atol=1e-11
    )
    assert cpp_out["cert_err"] >= 0.0
    assert cpp_out["cert_err"] < 1e-9 * abs(ref_val)
    assert float(ref_res.cert_err) >= 0.0


def test_certify_bounds_encloses_synthetic_twins_and_matches_backends(tmp_path: Path) -> None:
    """openimpala.certify_bounds encloses Specimens A, B, C across MLMG, HYPRE, and pure-Python."""
    fine_n = 16
    k = 2
    # Specimen A: wide resolved channel along Z (y, x in [4, 12))
    chi_a = np.zeros((fine_n, fine_n, fine_n), dtype=np.float64)
    chi_a[:, 4:12, 4:12] = 1.0
    # Specimen B: severed by 2-voxel barrier so coarse measurement sees clear blockage
    chi_b = chi_a.copy()
    chi_b[6:10, :, :] = 0.0
    # Specimen C: narrow 2x2 neck across z = 7..8
    chi_c = chi_a.copy()
    chi_c[7:9, :, :] = 0.0
    chi_c[7:9, 7:9, 7:9] = 1.0

    ops = [py_cert.build_gaussian_bin_matrix_1d(fine_n // k, k, psf_sigma_fine=0.6) for _ in range(3)]
    sop = py_cert.SeparableOperator3D(ops)
    u_a = sop.fwd(chi_a.ravel()).reshape((fine_n // k,) * 3)
    u_b = sop.fwd(chi_b.ravel()).reshape((fine_n // k,) * 3)
    u_c = sop.fwd(chi_c.ravel()).reshape((fine_n // k,) * 3)

    true_a = oi.tortuosity(chi_a.astype(np.int32), phase=1, direction="z", voxel_size=1.0)
    j_true_a = float(true_a.effective_diffusivity)

    # 1. Strictly insulating solid (sigma_ratio = 0.0) on Specimen A & Specimen B
    res_a = oi.certify_bounds(
        u_a,
        eps=0.02,
        direction="z",
        refinement=k,
        psf_sigma_fine=0.6,
        sigma_ratio=0.0,
        max_fista_iters=45,
        check_every=15,
    )
    assert 0.0 < res_a.j_lower <= j_true_a + 1e-7
    assert j_true_a <= res_a.j_upper + 1e-7
    assert res_a.tortuosity_interval[1] is not None

    res_b = oi.certify_bounds(
        u_b,
        eps=0.04,
        direction="z",
        refinement=k,
        psf_sigma_fine=0.6,
        sigma_ratio=0.0,
        max_fista_iters=45,
        check_every=15,
    )
    assert res_b.j_lower == 0.0
    assert res_b.tortuosity_interval[1] is None

    # 2. Two-phase continuous contrast (sigma_ratio = 0.02) on Specimen C: C++ vs pure-Python parity
    grid = py_cert.Grid3D((fine_n, fine_n, fine_n))
    net = py_cert.EdgeNet(grid)
    j_ext_c, _, _ = py_cert.lower_obj(net, chi_c.ravel(), 1.0, 0.02, tol=1e-12)
    j_true_c = j_ext_c / grid.J_uniform

    res_c_default = oi.certify_bounds(
        u_c,
        eps=0.04,
        direction="z",
        refinement=k,
        psf_sigma_fine=0.6,
        sigma_ratio=0.02,
        max_fista_iters=60,
        check_every=20,
        return_fields=True,
    )
    res_c_pure = oi.certify_bounds(
        u_c,
        eps=0.04,
        direction="z",
        refinement=k,
        psf_sigma_fine=0.6,
        sigma_ratio=0.02,
        max_fista_iters=60,
        check_every=20,
        solver="pure",
    )
    assert 0.0 < res_c_default.j_lower <= j_true_c + 1e-7
    assert j_true_c <= res_c_default.j_upper + 1e-7
    assert abs(res_c_default.j_lower - res_c_pure.j_lower) < 5e-3
    assert abs(res_c_default.j_upper - res_c_pure.j_upper) < 5e-3
    assert res_c_default.theta_lower is not None
    assert res_c_default.theta_lower.shape == (fine_n, fine_n, fine_n)

    # Check JSON dictionary contract
    as_dict = res_c_default.to_dict()
    assert as_dict["J_lower"] == pytest.approx(res_c_default.j_lower)
    assert as_dict["J_upper"] == pytest.approx(res_c_default.j_upper)
    assert as_dict["fine_grid"] == [fine_n, fine_n, fine_n]

    # Check uint8 TIFF greyscale file loading
    tifffile = pytest.importorskip("tifffile")
    tif_path = tmp_path / "u_c_uint8.tif"
    tifffile.imwrite(tif_path, np.rint(u_c * 255.0).astype(np.uint8))
    res_tif = oi.certify_bounds(
        tif_path,
        eps=0.045,
        direction="z",
        refinement=k,
        psf_sigma_fine=0.6,
        sigma_ratio=0.02,
        max_fista_iters=40,
        check_every=20,
    )
    assert res_tif.j_lower <= j_true_c <= res_tif.j_upper
