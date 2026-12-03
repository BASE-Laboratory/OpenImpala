"""Tests for OpenImpala v5.5.0:
1. Binary parity (`d_low=1e-6`) and `bulk_tortuosity` vs percolating `tortuosity`.
2. Exact chain-rule zero-gradient clipping outside `[0, 1]` and `strict_bounds=True`.
3. `ElectrodeTortuosity` `source_mode="interface_area"` vs `"pore_volume"` and direct
   cross-validation against the AC transmission-line EIS limit of Nguyen et al. (2020)
   / `TauFactor` `ElectrodeSolver`.
4. Voxelwise `eps_I` certified bounds, Danskin subgradients (`certify_bounds_gradient`),
   and `.uncertainty_attribution` active ROI steering across C++ and pure-Python backends.
5. Real `torch.autograd.gradcheck` on `torch_effective_diffusivity`,
   `torch_bulk_tortuosity`, `torch_certified_lower_bound`, and `torch_certified_bounds`.
"""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

import openimpala as oi


def _has_compiled_core() -> bool:
    ok, _ = oi.session._probe_core()
    return ok and oi.session._requested_backend() != "pure"


# ============================================================================
# 1. Binary parity (d_low=1e-6) & bulk_tortuosity vs percolating tortuosity
# ============================================================================


@pytest.mark.parametrize("solver", ["pure", "mlmg"])
def test_bulk_tortuosity_vs_percolating_tortuosity_and_binary_parity(solver: str) -> None:
    if solver != "pure" and not _has_compiled_core():
        pytest.skip("Compiled _core backend not available")

    # Binary 10^3 volume: straight Z channel block PLUS an isolated closed pocket
    vol = np.zeros((10, 10, 10), dtype=np.int32)
    vol[:, :5, :5] = 1  # percolating Z channels: 10 * 25 = 250 voxels (active_vf = 0.25)
    vol[2:6, 7:9, 7:9] = 1  # isolated pocket: 4 * 4 = 16 voxels (total vf = 0.266)

    with oi.Session():
        res_tau = oi.tortuosity(vol, phase=1, direction="z", solver=solver)
        res_grad = oi.tortuosity_gradient(
            vol.astype(np.float64), direction="z", solver=solver
        )

    assert res_grad.d_low == pytest.approx(1.0e-6)
    assert res_tau.volume_fraction == pytest.approx(0.266, abs=1e-12)
    assert res_tau.active_volume_fraction == pytest.approx(0.250, abs=1e-12)

    # Percolating tortuosity on straight channels is 1.0, whereas bulk_tortuosity
    # accounts for the non-conducting isolated pocket (0.266 / 0.250 = 1.064 > 1.0)
    assert res_tau.tortuosity == pytest.approx(1.0, rel=1e-6)
    assert res_tau.bulk_tortuosity == pytest.approx(0.266 / 0.250, rel=1e-6)
    assert res_tau.bulk_tortuosity > res_tau.tortuosity

    # Differentiable sensitivity at default d_low=1e-6 matches D_eff and bulk_tortuosity!
    assert res_grad.effective_diffusivity == pytest.approx(
        res_tau.effective_diffusivity, rel=5e-5
    )
    assert res_grad.bulk_tortuosity == pytest.approx(res_tau.bulk_tortuosity, rel=5e-5)
    assert res_grad.tortuosity == pytest.approx(res_grad.bulk_tortuosity, rel=1e-15)
    assert np.array_equal(res_grad.grad_bulk_tortuosity, res_grad.d_tau_d_theta)
    d = res_grad.to_dict()
    assert d["bulk_tortuosity"] == pytest.approx(res_grad.bulk_tortuosity)


# ============================================================================
# 2. Out-of-box [0, 1] clipping exact zero gradient & strict_bounds
# ============================================================================


@pytest.mark.parametrize("solver", ["pure", "mlmg", "hypre"])
@pytest.mark.parametrize("interp", ["linear", "harmonic", "simp"])
def test_out_of_box_clipping_returns_exact_zero_gradients(solver: str, interp: str) -> None:
    if solver != "pure" and not _has_compiled_core():
        pytest.skip("Compiled _core backend not available")

    rng = np.random.default_rng(5501)
    theta = rng.uniform(0.2, 0.8, size=(6, 6, 6))
    theta[0, :, :] = 1.30  # strictly > 1
    theta[1, :, :] = -0.25  # strictly < 0
    out_mask = (theta < 0.0) | (theta > 1.0)
    in_mask = ~out_mask

    with oi.Session():
        res_raw = oi.tortuosity_gradient(
            theta, direction="z", interpolation=interp, solver=solver
        )
        res_clip = oi.tortuosity_gradient(
            np.clip(theta, 0.0, 1.0), direction="z", interpolation=interp, solver=solver
        )

    assert res_raw.effective_diffusivity == pytest.approx(
        res_clip.effective_diffusivity, rel=1e-12
    )
    assert res_raw.bulk_tortuosity == pytest.approx(res_clip.bulk_tortuosity, rel=1e-12)
    assert np.all(res_raw.d_deff_d_theta[out_mask] == 0.0)
    assert np.all(res_raw.d_tau_d_theta[out_mask] == 0.0)
    assert np.linalg.norm(res_raw.d_deff_d_theta[in_mask]) > 0.0

    # Verify uniform out-of-box field theta == 1.3 gives identically zero gradient everywhere
    with oi.Session():
        res_hi = oi.tortuosity_gradient(
            np.full((5, 5, 5), 1.3, dtype=np.float64),
            direction="z",
            interpolation=interp,
            solver=solver,
        )
    assert res_hi.effective_diffusivity == pytest.approx(1.0, rel=1e-11)
    assert np.max(np.abs(res_hi.d_deff_d_theta)) == 0.0
    assert np.max(np.abs(res_hi.d_tau_d_theta)) == 0.0


def test_strict_bounds_raises_on_out_of_box_inputs() -> None:
    bad = np.full((4, 4, 4), 0.5, dtype=np.float64)
    bad[0, 0, 0] = 1.05
    with oi.Session():
        with pytest.raises(ValueError, match="strict_bounds=True"):
            oi.tortuosity_gradient(bad, solver="pure", strict_bounds=True)
        with pytest.raises(ValueError, match="strict_bounds=True"):
            oi.certify_bounds(bad, solver="pure", strict_bounds=True)


# ============================================================================
# 3. ElectrodeTortuosity source_mode="interface_area" & TauFactor EIS validation
# ============================================================================


def _taufactor_ac_impedance_tortuosity_z(
    binary_zyx: np.ndarray,
    *,
    inlet: str = "lo",
    omega_dimless: float = 1.0e-5,
) -> float:
    """Reference AC transmission-line symmetric-cell EIS solver (Nguyen et al. 2020).

    Follows ``TauFactor``'s ``ElectrodeSolver`` formulation on isotropic unit voxels:
    each open pore cell ``p`` has local double-layer capacitance proportional to its
    number of solid-neighbour faces ``S_p in {0..6}`` (``reac_nn`` in ``TauFactor``),
    half-cell Dirichlet ``phi = 1`` at the open separator plane, and blocking Neumann on
    all other boundaries.  Evaluates ``Re(Z_sim(omega)) / Re(Z_ideal(omega))`` in the
    low-frequency Warburg/blocking limit ``omega -> 0``.
    """
    from scipy.ndimage import generate_binary_structure, label

    cond = binary_zyx != 0
    nz, ny, nx = cond.shape
    labeled, _ = label(cond, structure=generate_binary_structure(3, 1))
    sep_slice = labeled[0, :, :] if inlet == "lo" else labeled[-1, :, :]
    open_ids = np.unique(sep_slice)
    open_ids = open_ids[open_ids > 0]
    open_mask = np.isin(labeled, open_ids)

    # Count reactive solid faces S_p in {0..6} around each open pore voxel
    solid = ~cond
    s_faces = np.zeros_like(binary_zyx, dtype=np.float64)
    s_faces[1:, :, :] += solid[:-1, :, :]
    s_faces[:-1, :, :] += solid[1:, :, :]
    s_faces[:, 1:, :] += solid[:, :-1, :]
    s_faces[:, :-1, :] += solid[:, 1:, :]
    s_faces[:, :, 1:] += solid[:, :, :-1]
    s_faces[:, :, :-1] += solid[:, :, 1:]
    s_open = s_faces[open_mask]

    idx_map = np.full(cond.shape, -1, dtype=np.int64)
    n_open = int(np.sum(open_mask))
    idx_map[open_mask] = np.arange(n_open, dtype=np.int64)

    rows_i: list[np.ndarray] = []
    rows_j: list[np.ndarray] = []
    for axis in range(3):
        sl0 = [slice(None)] * 3
        sl1 = [slice(None)] * 3
        sl0[axis] = slice(0, cond.shape[axis] - 1)
        sl1[axis] = slice(1, cond.shape[axis])
        both = open_mask[tuple(sl0)] & open_mask[tuple(sl1)]
        p0 = idx_map[tuple(sl0)][both]
        p1 = idx_map[tuple(sl1)][both]
        rows_i.append(p0)
        rows_j.append(p1)

    ei = np.concatenate(rows_i)
    ej = np.concatenate(rows_j)
    m = len(ei)
    inc = sp.coo_matrix(
        (
            np.r_[np.ones(m), -np.ones(m)],
            (np.r_[np.arange(m), np.arange(m)], np.r_[ei, ej]),
        ),
        shape=(m, n_open),
    ).tocsr()
    lap = (inc.T @ inc).tocsr().astype(np.complex128)

    sep_plane = open_mask[0, :, :] if inlet == "lo" else open_mask[-1, :, :]
    sep_nodes = (idx_map[0, :, :] if inlet == "lo" else idx_map[-1, :, :])[sep_plane]

    # Total AC susceptance j * omega * C_tot matched between 3-D electrode and 1-D ideal reference:
    # Solve in terms of potential drop psi = 1 - phi (psi = 0 at separator face):
    #   (L + diag(j*omega*c_p) + 2*I_sep) psi = j*omega*c_p,   I = sum_{sep} 2 * psi_sep
    # which avoids float64 catastrophic cancellation in (1 - phi) as omega -> 0.
    eps_open = float(n_open) / float(nz * ny * nx)
    c_tot_faces = float(np.sum(s_open))
    j_omega_c_tot = 1j * omega_dimless * float(n_open) / float(nz * nz * nz)
    j_omega_c = j_omega_c_tot * (s_open / c_tot_faces)

    diag_add = j_omega_c.copy()
    np.add.at(diag_add, sep_nodes, 2.0 + 0.0j)
    rhs = j_omega_c.copy()

    mat = (lap + sp.diags(diag_add)).tocsc()
    psi = spsolve(mat, rhs)
    i_sim = np.sum(2.0 * psi[sep_nodes])
    z_sim = 1.0 / i_sim

    # Discrete 1-D ideal straight-channel reference with identical open porosity & C_tot
    c_1d_per_cell = 1j * omega_dimless / float(nz * nz * nz)
    i1d = np.arange(nz - 1)
    inc1 = sp.coo_matrix(
        (np.r_[np.ones(nz - 1), -np.ones(nz - 1)], (np.r_[i1d, i1d], np.r_[i1d, i1d + 1])),
        shape=(nz - 1, nz),
    ).tocsr()
    d1 = np.full(nz, c_1d_per_cell, dtype=np.complex128)
    rhs1 = np.full(nz, c_1d_per_cell, dtype=np.complex128)
    d1[0] += 2.0
    psi_1d = spsolve((inc1.T @ inc1 + sp.diags(d1)).tocsc(), rhs1)
    i_1d = float(ny * nx) * eps_open * 2.0 * psi_1d[0]
    z_ideal = 1.0 / i_1d

    return float(np.real(z_sim) / np.real(z_ideal))


def test_electrode_tortuosity_interface_area_matches_taufactor_eis_and_bilayer(tmp_path) -> None:
    # 1. Analytical separator + porous cathode bilayer:
    #    z < 32: 100% open electrolyte (zero solid walls)
    #    z >= 32: 50% porosity symmetric Z-channels [1,0,0,1,1,0,0,1] along X so EVERY
    #    pore voxel has identically 1 solid X-face!
    bilayer = np.zeros((64, 8, 8), dtype=np.int32)
    bilayer[:32, :, :] = 1
    bilayer[32:, :, [0, 3, 4, 7]] = 1
    vz = (1.0, 0.25, 0.25)  # (dz, dy, dx) matching C++ 4:1 aspect benchmark

    solvers = ["pure"] + (["mlmg"] if _has_compiled_core() else [])
    with oi.Session():
        for sv in solvers:
            r_vol_lo = oi.electrode_tortuosity(
                bilayer, phase=1, direction="z", inlet="lo", source_mode="pore_volume",
                voxel_size=vz, solver=sv
            )
            r_surf_lo = oi.electrode_tortuosity(
                bilayer, phase=1, direction="z", inlet="lo", source_mode="interface_area",
                voxel_size=vz, solver=sv
            )
            r_surf_hi = oi.electrode_tortuosity(
                bilayer, phase=1, direction="z", inlet="hi", source_mode="interface_area",
                voxel_size=vz, solver=sv
            )
            assert r_vol_lo.source_mode == "pore_volume"
            assert r_surf_lo.source_mode == "interface_area"
            assert r_vol_lo.tortuosity == pytest.approx(0.625, abs=5e-3)
            assert r_surf_lo.tortuosity == pytest.approx(1.875, abs=2.0e-2)
            assert r_surf_hi.tortuosity == pytest.approx(0.750, abs=1.5e-2)
            assert r_surf_lo.to_dict()["source_mode"] == "interface_area"

        # 2. Direct cross-validation against TauFactor's AC transmission-line EIS limit
        #    on a heterogeneous 3-D microstructure with dead-end pores and graded wall area
        micro = np.zeros((16, 10, 10), dtype=np.int32)
        micro[:8, :6, :6] = 1  # coarse pore trunk near lo separator (low surface area/volume)
        micro[8:, :6:2, :6] = 1  # fine lamellar pores near collector (high surface area/volume)
        micro[12:15, 1, 6:9] = 1  # dead-end side pocket attached near collector

        for inlet in ("lo", "hi"):
            tau_tf = _taufactor_ac_impedance_tortuosity_z(micro, inlet=inlet, omega_dimless=1e-5)
            r_pure_surf = oi.electrode_tortuosity(
                micro, phase=1, direction="z", inlet=inlet, source_mode="interface_area",
                solver="pure", mlmg_eps=1e-12
            )
            r_pure_vol = oi.electrode_tortuosity(
                micro, phase=1, direction="z", inlet=inlet, source_mode="pore_volume",
                solver="pure", mlmg_eps=1e-12
            )
            assert r_pure_surf.tortuosity == pytest.approx(tau_tf, rel=1e-6)
            assert abs(r_pure_surf.tortuosity - r_pure_vol.tortuosity) > 0.05
            if _has_compiled_core():
                r_cpp_surf = oi.electrode_tortuosity(
                    micro, phase=1, direction="z", inlet=inlet, source_mode="interface_area",
                    solver="mlmg", mlmg_eps=1e-12
                )
                assert r_cpp_surf.tortuosity == pytest.approx(tau_tf, rel=1e-6)

        # 3. PyBaMM & CLI integration for electrode_source_mode
        p_vol = oi.to_pybamm_parameters(
            micro, electrolyte_phase=1, solid_phase=0, electrode="positive", direction="z",
            tortuosity_mode="electrode", inlet="lo", electrode_source_mode="pore_volume",
            solver="pure"
        )
        p_surf = oi.to_pybamm_parameters(
            micro, electrolyte_phase=1, solid_phase=0, electrode="positive", direction="z",
            tortuosity_mode="electrode", inlet="lo", electrode_source_mode="interface_area",
            solver="pure"
        )
        assert (
            p_surf["Positive electrode Bruggeman coefficient (electrolyte)"]
            != p_vol["Positive electrode Bruggeman coefficient (electrolyte)"]
        )

    npy_path = tmp_path / "micro.npy"
    out_json = tmp_path / "analyze_surf.json"
    np.save(npy_path, (1 - micro).astype(np.uint8))  # phase 0 = pore
    from openimpala.cli import main as cli_main

    rc = cli_main(
        [
            "analyze",
            str(npy_path),
            "--phase",
            "0",
            "--direction",
            "z",
            "--solver",
            "pure",
            "--electrode-tortuosity",
            "--inlet",
            "lo",
            "--electrode-source-mode",
            "interface_area",
            "--output",
            str(out_json),
        ]
    )
    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["electrode_tortuosity"]["source_mode"] == "interface_area"


# ============================================================================
# 4. Voxelwise eps + Danskin certified sensitivities & uncertainty attribution
# ============================================================================


def test_certified_bounds_voxelwise_eps_danskin_and_active_steering() -> None:
    rng = np.random.default_rng(5504)
    u0 = rng.uniform(0.30, 0.75, size=(3, 3, 3))
    # Construct a throat plane at z=1 with higher local observation uncertainty
    u0[1, :, :] = 0.35
    eps0 = np.full((3, 3, 3), 0.03, dtype=np.float64)
    eps0[1, :, :] = 0.09  # high uncertainty on the bottleneck plane!

    solvers = ["pure"] + (["mlmg", "hypre"] if _has_compiled_core() else [])
    results: dict[str, oi.CertifiedBoundsResult] = {}

    with oi.Session():
        for sv in solvers:
            results[sv] = oi.certify_bounds_gradient(
                u0,
                eps=eps0,
                direction="z",
                psf_sigma_fine=0.4,
                sigma_ratio=0.05,
                max_fista_iters=260,
                rtol=1e-8,
                check_every=25,
                inner_tol=1e-12,
                solver=sv,
            )

    ref = results["pure"]
    assert ref.feasible
    assert ref.eps == pytest.approx(float(np.mean(eps0)))
    assert ref.eps_map is not None and np.allclose(ref.eps_map, eps0)
    assert ref.grad_j_lower_u is not None and ref.grad_j_lower_eps is not None
    assert ref.grad_j_upper_u is not None and ref.grad_j_upper_eps is not None
    assert np.all(ref.grad_j_lower_eps <= 1e-15)
    assert np.all(ref.grad_j_upper_eps >= -1e-15)
    attr = ref.uncertainty_attribution
    assert attr is not None and np.all(attr >= -1e-15)
    # Bottleneck plane z=1 should carry higher mean attribution than non-bottleneck planes
    assert float(np.mean(attr[1, :, :])) > float(np.mean(attr[2, :, :]))

    for sv in solvers:
        if sv == "pure":
            continue
        r_sv = results[sv]
        assert r_sv.j_lower == pytest.approx(ref.j_lower, rel=2e-4)
        assert r_sv.j_upper == pytest.approx(ref.j_upper, rel=2e-4)
        np.testing.assert_allclose(r_sv.grad_j_lower_u, ref.grad_j_lower_u, rtol=2e-2, atol=2e-3)
        np.testing.assert_allclose(
            r_sv.grad_j_lower_eps, ref.grad_j_lower_eps, rtol=2e-2, atol=2e-3
        )
        np.testing.assert_allclose(r_sv.grad_j_upper_u, ref.grad_j_upper_u, rtol=2e-2, atol=2e-3)
        np.testing.assert_allclose(
            r_sv.grad_j_upper_eps, ref.grad_j_upper_eps, rtol=2e-2, atol=2e-3
        )

    # Global convex lower-supporting hyperplane check at finite perturbation (u1, eps1)
    eta_u = rng.standard_normal(u0.shape)
    eta_e = rng.standard_normal(eps0.shape)
    u1 = np.clip(u0 + 0.03 * eta_u, 0.12, 0.88)
    eps1 = np.clip(eps0 + 0.01 * eta_e, 0.01, 0.12)
    with oi.Session():
        res1 = oi.certify_bounds(
            u1,
            eps=eps1,
            direction="z",
            psf_sigma_fine=0.4,
            sigma_ratio=0.05,
            max_fista_iters=260,
            rtol=1e-8,
            check_every=25,
            inner_tol=1e-12,
            solver="pure",
        )
        # Central finite-difference directional derivative check
        h = 1.0e-4
        rp = oi.certify_bounds(
            u0 + h * eta_u,
            eps=eps0 + h * eta_e,
            direction="z",
            psf_sigma_fine=0.4,
            sigma_ratio=0.05,
            max_fista_iters=260,
            rtol=1e-8,
            check_every=25,
            inner_tol=1e-12,
            solver="pure",
        )
        rm = oi.certify_bounds(
            u0 - h * eta_u,
            eps=eps0 - h * eta_e,
            direction="z",
            psf_sigma_fine=0.4,
            sigma_ratio=0.05,
            max_fista_iters=260,
            rtol=1e-8,
            check_every=25,
            inner_tol=1e-12,
            solver="pure",
        )

    supp_lo = (
        ref.j_lower
        + float(np.sum(ref.grad_j_lower_u * (u1 - u0)))
        + float(np.sum(ref.grad_j_lower_eps * (eps1 - eps0)))
    )
    assert res1.primal_lower >= supp_lo - 1e-7

    fd_lo = (rp.j_lower - rm.j_lower) / (2.0 * h)
    dk_lo = float(np.sum(ref.grad_j_lower_u * eta_u) + np.sum(ref.grad_j_lower_eps * eta_e))
    assert dk_lo == pytest.approx(fd_lo, rel=5e-3, abs=2e-4)

    fd_hi = (rp.j_upper - rm.j_upper) / (2.0 * h)
    dk_hi = float(np.sum(ref.grad_j_upper_u * eta_u) + np.sum(ref.grad_j_upper_eps * eta_e))
    assert dk_hi == pytest.approx(fd_hi, rel=5e-3, abs=2e-4)

    # Active ROI steering check: spending the same uncertainty-reduction budget on top-5
    # high-attribution voxels shrinks bracket width much more than bottom-5 voxels!
    flat_order = np.argsort(attr.ravel())
    eps_top = eps0.ravel().copy()
    eps_bot = eps0.ravel().copy()
    budget = 0.02
    eps_top[flat_order[-5:]] = np.maximum(0.0, eps_top[flat_order[-5:]] - budget)
    eps_bot[flat_order[:5]] = np.maximum(0.0, eps_bot[flat_order[:5]] - budget)
    with oi.Session():
        r_top = oi.certify_bounds(
            u0, eps=eps_top.reshape(u0.shape), direction="z", psf_sigma_fine=0.4,
            sigma_ratio=0.05, max_fista_iters=200, rtol=1e-6, solver="pure"
        )
        r_bot = oi.certify_bounds(
            u0, eps=eps_bot.reshape(u0.shape), direction="z", psf_sigma_fine=0.4,
            sigma_ratio=0.05, max_fista_iters=200, rtol=1e-6, solver="pure"
        )
    assert r_top.width < r_bot.width

    # VolumeSet .uncertainties with eps="auto"
    mock_vs = SimpleNamespace(
        primary=SimpleNamespace(data=u0, spacing_in=lambda unit: (1e-6, 1e-6, 1e-6)),
        uncertainties={"eps": SimpleNamespace(data=eps0)},
    )
    with oi.Session():
        r_auto = oi.certify_bounds(
            mock_vs, eps="auto", direction="z", psf_sigma_fine=0.4,
            sigma_ratio=0.05, max_fista_iters=100, rtol=1e-4, solver="pure"
        )
    assert r_auto.eps == pytest.approx(float(np.mean(eps0)))


# ============================================================================
# 5. Real PyTorch torch.autograd.gradcheck on point & certified primitives
# ============================================================================


def test_real_pytorch_gradcheck_point_and_certified() -> None:
    torch = pytest.importorskip("torch")

    rng = np.random.default_rng(5505)
    th_np = rng.uniform(0.25, 0.80, size=(3, 3, 3))
    th_np[0, 0, 0] = 1.25  # out-of-box clamped voxel -> exact 0 gradient!

    solvers = ["pure"] + (["mlmg"] if _has_compiled_core() else [])
    with oi.Session():
        for sv in solvers:
            th_t = torch.tensor(th_np, dtype=torch.float64, requires_grad=True)
            assert torch.autograd.gradcheck(
                lambda x: oi.torch_effective_diffusivity(
                    x, direction="z", d_high=1.2, d_low=0.05, interpolation="simp",
                    simp_power=2.5, solver=sv, inner_tol=1e-12
                ),
                (th_t,),
                eps=1e-6,
                atol=1e-5,
                rtol=1e-4,
            )
            assert torch.autograd.gradcheck(
                lambda x: oi.torch_bulk_tortuosity(
                    x, direction="x", d_high=1.0, d_low=0.05, interpolation="linear",
                    solver=sv, inner_tol=1e-12
                ),
                (th_t,),
                eps=1e-6,
                atol=1e-5,
                rtol=1e-4,
            )

        # Real torch.autograd.gradcheck on Danskin certified lower & upper bounds
        # differentiating simultaneously w.r.t. BOTH 3-D greyscale u AND 3-D voxelwise eps!
        u_np = rng.uniform(0.32, 0.72, size=(2, 2, 2))
        eps_np = rng.uniform(0.035, 0.065, size=(2, 2, 2))
        u_t = torch.tensor(u_np, dtype=torch.float64, requires_grad=True)
        eps_t = torch.tensor(eps_np, dtype=torch.float64, requires_grad=True)

        assert torch.autograd.gradcheck(
            lambda u_in, e_in: oi.torch_certified_lower_bound(
                u_in,
                e_in,
                direction="z",
                psf_sigma_fine=0.35,
                sigma_ratio=0.08,
                max_fista_iters=300,
                rtol=1e-8,
                check_every=25,
                inner_tol=1e-12,
                solver="pure",
            ),
            (u_t, eps_t),
            eps=1e-4,
            atol=5e-4,
            rtol=8e-3,
        )

        def _weighted_bounds_sum(u_in, e_in):
            j_lo, j_hi = oi.torch_certified_bounds(
                u_in,
                e_in,
                direction="z",
                psf_sigma_fine=0.35,
                sigma_ratio=0.08,
                max_fista_iters=300,
                rtol=1e-8,
                check_every=25,
                inner_tol=1e-12,
                solver="pure",
            )
            return 1.3 * j_hi - 0.7 * j_lo

        assert torch.autograd.gradcheck(
            _weighted_bounds_sum,
            (u_t, eps_t),
            eps=1e-4,
            atol=6e-4,
            rtol=1e-2,
        )

        # Verify batched 5-D (B, 1, Nz, Ny, Nx) + scalar 0-D eps tensor backward
        u_5d = torch.tensor(
            np.stack([u_np, np.flip(u_np, axis=0)], axis=0)[:, None, ...],
            dtype=torch.float64,
            requires_grad=True,
        )
        eps_0d = torch.tensor(0.05, dtype=torch.float64, requires_grad=True)
        j_lo_b, j_hi_b = oi.torch_certified_bounds(
            u_5d,
            eps_0d,
            direction="z",
            psf_sigma_fine=0.35,
            sigma_ratio=0.08,
            max_fista_iters=200,
            rtol=1e-6,
            solver="mlmg" if _has_compiled_core() else "pure",
        )
        assert j_lo_b.shape == (2,) and j_hi_b.shape == (2,)
        width_loss = (j_hi_b - j_lo_b).sum()
        width_loss.backward()
        assert u_5d.grad is not None and u_5d.grad.shape == (2, 1, 2, 2, 2)
        assert eps_0d.grad is not None and float(eps_0d.grad.item()) > 0.0

        # sigma_ratio == 0 guard on differentiable certified bounds
        with pytest.raises(ValueError, match="sigma_ratio > 0"):
            oi.torch_certified_lower_bound(u_t, 0.05, sigma_ratio=0.0, solver="pure")


def test_v550_autograd_clean_error_when_torch_missing(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(ImportError, match="openimpala.autograd requires PyTorch"):
        oi.torch_bulk_tortuosity(np.ones((4, 4, 4)))
    with pytest.raises(ImportError, match="openimpala.autograd requires PyTorch"):
        oi.torch_certified_lower_bound(np.ones((4, 4, 4)))
    with pytest.raises(ImportError, match="openimpala.autograd requires PyTorch"):
        oi.torch_certified_bounds(np.ones((4, 4, 4)))
