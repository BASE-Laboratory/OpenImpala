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
    assert res_tif.feasible is True
    assert res_tif.j_lower <= j_true_c <= res_tif.j_upper


def test_infeasible_eps_flags_infeasible_instead_of_clamping() -> None:
    """Inconsistent (u, eps) under Gaussian PSF reports feasible=False and null JSON bounds."""
    idx = np.indices((8, 8, 8)).sum(axis=0)
    u_checker = (idx % 2 == 0).astype(np.float64)

    for solver_name in ("mlmg", "pure"):
        res = oi.certify_bounds(
            u_checker,
            eps=0.002,
            direction="z",
            refinement=1,
            psf_sigma_fine=1.5,
            sigma_ratio=0.01,
            solver=solver_name,
            max_fista_iters=20,
        )
        assert res.feasible is False
        assert res.feasibility_violation > 0.05
        assert np.isnan(res.j_lower)
        assert np.isnan(res.j_upper)
        payload = res.to_dict()
        assert payload["feasible"] is False
        assert payload["J_lower"] is None
        assert payload["J_upper"] is None
        assert payload["phi_bounds"] == [None, None]
        assert payload["tortuosity_interval"] == [None, None]


def test_anisotropic_voxel_size_and_volume_protocol_parity() -> None:
    """Anisotropic voxel_size=(dz, dy, dx) matches FD gradients, C++ vs pure, and VolumeProtocol."""
    rng = np.random.default_rng(2026)
    shape = (8, 9, 10)
    vz = (0.5, 2.0, 1.25)
    theta = rng.uniform(0.1, 0.9, size=shape)
    delta = rng.normal(size=shape)

    # 1. Finite-difference gradient check on anisotropic Grid3D / EdgeNet
    grid = py_cert.Grid3D(shape, spacing=vz)
    net = py_cert.EdgeNet(grid)
    h = 1e-6
    for fn in (py_cert.lower_obj, py_cert.upper_obj):
        val0, g0, _ = fn(net, theta.ravel(), 1.0, 0.03, tol=1e-13)
        vp, _, _ = fn(net, (theta + h * delta).ravel(), 1.0, 0.03, tol=1e-13)
        vm, _, _ = fn(net, (theta - h * delta).ravel(), 1.0, 0.03, tol=1e-13)
        fd = (vp - vm) / (2.0 * h)
        an = float(g0 @ delta.ravel())
        assert abs(fd - an) / max(1.0, abs(an)) < 1e-6

        if not oi.Session._pure_python:
            ep_name = "lower" if fn is py_cert.lower_obj else "upper"
            cpp_ev = oi._core.eval_variational_endpoint(
                theta,
                endpoint=ep_name,
                dir=oi._core.Direction.Z,
                s1=1.0,
                s2=0.03,
                inner_tol=1e-13,
                inner_maxiter=400,
                use_hypre=False,
                max_grid_size=8,
                voxel_size_zyx=vz,
            )
            assert abs(cpp_ev["objective"] - val0) / abs(val0) < 1e-10
            np.testing.assert_allclose(
                cpp_ev["grad"], g0.reshape(shape), rtol=1e-9, atol=1e-11
            )

    # 2. Anisotropic certify_bounds parity across directions + VolumeProtocol calibration
    chi = np.zeros((8, 8, 8), dtype=np.float64)
    chi[:4, :4, :] = 1.0
    chi[3:, 3:6, :] = 1.0  # bent channel sensitive to transverse dy/dz aspect ratio

    class _CalibratedVol:
        def __init__(self, arr: np.ndarray, sp: tuple[float, float, float] | None):
            self.data = arr
            self._sp = sp

        def spacing_in(self, unit: str) -> tuple[float, float, float]:
            if self._sp is None or unit != "m":
                raise ValueError("uncalibrated voxel units")
            return self._sp

    with pytest.raises(oi.UnitCalibrationError):
        oi.certify_bounds(_CalibratedVol(chi, None), eps=0.05, direction="y")

    res_vol = oi.certify_bounds(
        _CalibratedVol(chi, (0.5e-6, 2.0e-6, 1.0e-6)),
        eps=0.05,
        direction="y",
        sigma_ratio=0.02,
        max_fista_iters=45,
        check_every=15,
    )
    res_pure = oi.certify_bounds(
        chi,
        eps=0.05,
        direction="y",
        voxel_size=(0.5e-6, 2.0e-6, 1.0e-6),
        sigma_ratio=0.02,
        solver="pure",
        max_fista_iters=45,
        check_every=15,
    )
    assert res_vol.feasible is True
    assert abs(res_vol.j_lower - res_pure.j_lower) < 5e-3
    assert abs(res_vol.j_upper - res_pure.j_upper) < 5e-3


def test_sigma_ratio_zero_unconverged_and_dmp_slack_safety() -> None:
    """sigma_ratio=0 returns 0.0 if inner solver fails to converge and encloses true binary J."""
    n = 12
    u = np.zeros((n, n, n), dtype=np.float64)
    # Serpentine forced-conducting path along Z
    u[:7, 2:4, 2:4] = 1.0
    u[5:7, 2:9, 2:4] = 1.0
    u[5:, 7:9, 2:4] = 1.0

    true_res = oi.tortuosity(
        u.astype(np.int32),
        phase=1,
        direction="z",
        bc_inlet_outlet="DirichletHalfCellFace",
    )
    j_true = float(true_res.effective_diffusivity)

    res_unconv = oi.certify_bounds(
        u,
        eps=0.05,
        direction="z",
        sigma_ratio=0.0,
        inner_tol=1e-12,
        inner_maxiter=1,
        compute_upper=False,
        solver="pure",
    )
    assert res_unconv.j_lower == 0.0

    res_conv = oi.certify_bounds(
        u,
        eps=0.05,
        direction="z",
        sigma_ratio=0.0,
        inner_tol=1e-12,
        inner_maxiter=300,
        compute_upper=False,
    )
    assert 0.0 < res_conv.j_lower <= j_true + 1e-9
    assert res_conv.inexact_solver_slack[0] >= 0.0


def test_diffusion_cli_greyscale_raw_threshold_and_phase0_alignment(tmp_path: Path) -> None:
    """Diffusion CLI maps raw uint8 threshold_val=90, aligns phase_id=0, and reports infeasibility."""
    import json
    import os
    import shutil
    import subprocess

    tifffile = pytest.importorskip("tifffile")
    repo_root = Path(__file__).resolve().parents[2]
    candidates: list[Path] = []
    env_bin = os.environ.get("OPENIMPALA_DIFFUSION_BIN")
    if env_bin:
        candidates.append(Path(env_bin))
    candidates.extend(
        [
            repo_root / "cmake_build_cov" / "src" / "Diffusion",
            repo_root / "cmake_build" / "src" / "Diffusion",
            repo_root / "build" / "src" / "Diffusion",
            Path("/tmp/oi-cmake-build/src/Diffusion"),
        ]
    )
    diff_bin = next((p for p in candidates if p.exists()), None)
    if diff_bin is None:
        found = shutil.which("Diffusion")
        if found is None:
            pytest.skip("Compiled Diffusion CLI binary not present")
        diff_bin = Path(found)

    # 1. Feasible dark conducting pore channel (raw = 10 <= 90 -> phase 0) inside bright solid (raw = 240)
    vol_u8 = np.full((8, 8, 8), 240, dtype=np.uint8)
    vol_u8[:, 2:6, 2:6] = 10
    tif_path = tmp_path / "dark_pore_u8.tif"
    tifffile.imwrite(tif_path, vol_u8)
    out_dir = tmp_path / "results_cli"

    cmd = [
        str(diff_bin),
        f"data_path={tmp_path}",
        "filename=dark_pore_u8.tif",
        f"results_path={out_dir}",
        "calculation_method=flow_through",
        "direction=Z",
        "solver_type=MLMG",
        "phase_id=0",
        "threshold_val=90",
        "tortuosity.bc_inlet_outlet=half_cell_face",
        "cert.enable=1",
        "cert.eps=0.06",
        "cert.sigma_ratio=0.0",
        "cert.voxel_size=1.0 1.0 1.0",
        "cert.max_fista_iters=35",
        "cert.check_every=35",
        "verbose=1",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr + "\n" + proc.stdout

    jdata = json.loads((out_dir / "results.json").read_text())
    z_res = jdata["openimpala"]["results"]["Z"]
    seg_deff = float(z_res["segmented_point_estimate"]["Deff_ratio"])
    cb = z_res["certified_bounds"]
    assert cb["feasible"] is True
    assert seg_deff == pytest.approx(0.25, abs=1e-6)
    assert 0.20 < float(cb["J_lower"]) <= seg_deff + 1e-6
    assert seg_deff <= float(cb["J_upper"]) + 1e-6

    # 2. Infeasible error budget via Diffusion CLI (checkerboard under psf_sigma_fine=1.5, eps=0.002)
    idx = np.indices((8, 8, 8)).sum(axis=0)
    chk_u8 = np.where(idx % 2 == 0, 255, 0).astype(np.uint8)
    chk_path = tmp_path / "checker_u8.tif"
    tifffile.imwrite(chk_path, chk_u8)
    out_infeas = tmp_path / "results_infeas"

    cmd_infeas = [
        str(diff_bin),
        f"data_path={tmp_path}",
        "filename=checker_u8.tif",
        f"results_path={out_infeas}",
        "calculation_method=flow_through",
        "direction=Z",
        "solver_type=MLMG",
        "phase_id=1",
        "threshold_val=127",
        "cert.eps=0.002",
        "cert.psf_sigma_fine=1.5",
        "cert.sigma_ratio=0.01",
        "cert.max_fista_iters=15",
        "verbose=1",
    ]
    proc2 = subprocess.run(cmd_infeas, capture_output=True, text=True, check=False)
    assert proc2.returncode == 0, proc2.stderr + "\n" + proc2.stdout
    cb_infeas = json.loads((out_infeas / "results.json").read_text())["openimpala"]["results"]["Z"][
        "certified_bounds"
    ]
    assert cb_infeas["feasible"] is False
    assert cb_infeas["J_lower"] is None
    assert cb_infeas["J_upper"] is None


def test_python_cli_certify_subcommand(tmp_path: Path) -> None:
    """openimpala certify CLI subcommand writes valid JSON certified_bounds and exit codes."""
    import json
    from openimpala.cli import main as cli_main

    vol = np.zeros((8, 8, 8), dtype=np.float64)
    vol[:, 2:6, 2:6] = 1.0
    npy_path = tmp_path / "chan.npy"
    out_json = tmp_path / "cert_out.json"
    np.save(npy_path, vol)

    rc = cli_main(
        [
            "certify",
            str(npy_path),
            "--eps",
            "0.05",
            "--direction",
            "z",
            "--voxel-size",
            "1.0",
            "1.0",
            "1.0",
            "--sigma-ratio",
            "0.0",
            "--max-fista-iters",
            "25",
            "--check-every",
            "25",
            "--output",
            str(out_json),
        ]
    )
    assert rc == 0
    payload = json.loads(out_json.read_text())
    cb = payload["certified_bounds"]
    assert payload["direction"] == "Z"
    assert cb["feasible"] is True
    assert 0.20 < float(cb["J_lower"]) <= 0.25 + 1e-6
    assert 0.25 <= float(cb["J_upper"]) + 1e-6

    # Check HTML repr and interval/width properties on feasible & infeasible results
    res_ok = oi.certify_bounds(vol, eps=0.05, direction="z", sigma_ratio=0.0, max_fista_iters=20)
    assert res_ok.interval == (res_ok.j_lower, res_ok.j_upper)
    assert res_ok.width == pytest.approx(res_ok.j_upper - res_ok.j_lower)
    assert "<table>" in res_ok._repr_html_()

    idx = np.indices((8, 8, 8)).sum(axis=0)
    chk = (idx % 2 == 0).astype(np.float64)
    chk_npy = tmp_path / "chk.npy"
    np.save(chk_npy, chk)
    rc_infeas = cli_main(
        [
            "certify",
            str(chk_npy),
            "--eps",
            "0.002",
            "--psf-sigma-fine",
            "1.5",
            "--output",
            str(tmp_path / "infeas.json"),
        ]
    )
    assert rc_infeas == 2
    res_bad = oi.certify_bounds(chk, eps=0.002, psf_sigma_fine=1.5, max_fista_iters=15)
    assert "False" in res_bad._repr_html_()



