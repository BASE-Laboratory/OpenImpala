"""Pure-Python variational greyscale transport bounds [J^-, J^+] (numpy + scipy only).

Implements the exact first-order FISTA + L-BFGS-B separable dual-certificate
algorithm matching ``src/props/CertifiedBounds.cpp`` and ``fo3d.py`` without
requiring ``highspy``, ``pyamg``, or ``basecoat`` at runtime.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from scipy.optimize import minimize
import scipy.sparse as sp
from scipy.sparse.linalg import cg, spsolve


class _Res(float):
    """Relative linear-solve residual carrying an exact a posteriori certificate slack."""

    cert_err: float = 0.0


def _reflect_index(idx: int, n: int) -> int:
    if n <= 1:
        return 0
    while idx < 0 or idx >= n:
        if idx < 0:
            idx = -idx - 1
        else:
            idx = 2 * n - 1 - idx
    return idx


def build_gaussian_bin_matrix_1d(
    n_coarse: int,
    refinement: int = 1,
    psf_sigma_fine: float = 0.0,
    truncate: float = 4.0,
) -> np.ndarray:
    """Build exact 1-D folded reflective-Gaussian + k-cell block-averaging matrix."""
    if n_coarse <= 0 or refinement <= 0:
        raise ValueError("n_coarse and refinement must be positive integers")
    n_fine = n_coarse * refinement
    if psf_sigma_fine > 0.0:
        lw = int(truncate * psf_sigma_fine + 0.5)
        offsets = np.arange(-lw, lw + 1, dtype=np.float64)
        weights = np.exp(-0.5 * (offsets / psf_sigma_fine) ** 2)
        weights /= np.sum(weights)
    else:
        lw = 0
        weights = np.array([1.0], dtype=np.float64)

    mat = np.zeros((n_coarse, n_fine), dtype=np.float64)
    inv_k = 1.0 / float(refinement)
    for ic in range(n_coarse):
        for sub in range(refinement):
            ifine = ic * refinement + sub
            for r in range(-lw, lw + 1):
                j = _reflect_index(ifine + r, n_fine)
                mat[ic, j] += weights[r + lw] * inv_k
    return mat


class Grid3D:
    """3-D finite-volume cell-centred resistor network with flow along axis 0."""

    def __init__(
        self,
        shape: tuple[int, int, int],
        spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    ) -> None:
        n0, n1, n2 = int(shape[0]), int(shape[1]), int(shape[2])
        h0, h1, h2 = float(spacing[0]), float(spacing[1]), float(spacing[2])
        if not (h0 > 0.0 and h1 > 0.0 and h2 > 0.0):
            raise ValueError(f"Grid3D spacing must be positive, got {spacing!r}")
        self.shape = (n0, n1, n2)
        self.spacing = (h0, h1, h2)
        self.n = n0 * n1 * n2
        self.J_uniform = float(n1 * n2) / float(n0)
        idx = np.arange(self.n, dtype=np.int64).reshape(shape)
        e0 = np.column_stack([idx[:-1, :, :].ravel(), idx[1:, :, :].ravel()])
        e1 = np.column_stack([idx[:, :-1, :].ravel(), idx[:, 1:, :].ravel()])
        e2 = np.column_stack([idx[:, :, :-1].ravel(), idx[:, :, 1:].ravel()])
        self.edges = np.vstack([e0, e1, e2])
        self.edge_weights = np.concatenate(
            [
                np.ones(len(e0), dtype=np.float64),
                np.full(len(e1), (h0 / h1) ** 2, dtype=np.float64),
                np.full(len(e2), (h0 / h2) ** 2, dtype=np.float64),
            ]
        )
        self.top = idx[0, :, :].ravel()
        self.bot = idx[-1, :, :].ravel()


class SeparableOperator3D:
    """Kronecker product A = A_0 (x) A_1 (x) A_2 and exact transpose A^T."""

    def __init__(self, ops: list[np.ndarray]) -> None:
        self.ops = [np.asarray(op, dtype=np.float64) for op in ops]
        self.opsT = [op.T.copy() for op in self.ops]
        self.coarse_shape = tuple(op.shape[0] for op in self.ops)
        self.fine_shape = tuple(op.shape[1] for op in self.ops)

    def fwd(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64).reshape(self.fine_shape)
        for ax, mat in enumerate(self.ops):
            arr = np.moveaxis(np.tensordot(mat, arr, axes=([1], [ax])), 0, ax)
        return arr.ravel()

    def adj(self, y: np.ndarray) -> np.ndarray:
        arr = np.asarray(y, dtype=np.float64).reshape(self.coarse_shape)
        for ax, mat_t in enumerate(self.opsT):
            arr = np.moveaxis(np.tensordot(mat_t, arr, axes=([1], [ax])), 0, ax)
        return arr.ravel()


class EdgeNet:
    """Matrix-free / sparse 7-point harmonic-mean network solver on Grid3D."""

    def __init__(self, grid: Grid3D, pcg_maxiter: int = 400) -> None:
        self.g = grid
        self.i = grid.edges[:, 0]
        self.j = grid.edges[:, 1]
        self.w = grid.edge_weights
        self.T = grid.top
        self.B = grid.bot
        self.n = grid.n
        self.n0 = grid.shape[0]
        self.pcg_maxiter = pcg_maxiter
        m = len(self.i)
        self.Inc = sp.coo_matrix(
            (
                np.r_[np.ones(m), -np.ones(m)],
                (np.r_[np.arange(m), np.arange(m)], np.r_[self.i, self.j]),
            ),
            shape=(m, self.n),
        ).tocsr()
        self._v: np.ndarray | None = None
        self.last_r_vec: np.ndarray = np.zeros(self.n, dtype=np.float64)

    def solve(
        self,
        g_int: np.ndarray,
        g_T: np.ndarray,
        g_B: np.ndarray,
        tol: float = 1e-11,
        force_pcg: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, float, _Res]:
        n = self.n
        L = (self.Inc.T @ sp.diags(g_int) @ self.Inc).tocsr()
        d = np.zeros(n, dtype=np.float64)
        rhs = np.zeros(n, dtype=np.float64)
        np.add.at(d, self.T, g_T)
        np.add.at(d, self.B, g_B)
        np.add.at(rhs, self.T, g_T)
        L = (L + sp.diags(d)).tocsr()
        if n <= 8192 and not force_pcg:
            v = spsolve(L.tocsc(), rhs)
        else:
            diag_inv = 1.0 / np.maximum(L.diagonal(), 1e-30)
            M = sp.diags(diag_inv)
            x0 = self._v if self._v is not None and self._v.shape == rhs.shape else None
            v, _ = cg(L, rhs, x0=x0, rtol=tol, atol=0.0, maxiter=max(1, self.pcg_maxiter), M=M)
        self._v = v
        dv = self.Inc @ v
        J = float(
            np.sum(g_int * dv**2)
            + np.sum(g_T * (1.0 - v[self.T]) ** 2)
            + np.sum(g_B * v[self.B] ** 2)
        )
        r_vec = L @ v - rhs
        rhs_norm = float(np.linalg.norm(rhs))
        res = _Res(float(np.linalg.norm(r_vec)) / rhs_norm if rhs_norm > 0.0 else 0.0)
        self.last_r_vec = r_vec
        return v, dv, J, res


def lower_obj(
    net: EdgeNet,
    th: np.ndarray,
    s1: float,
    s2: float,
    tol: float = 1e-11,
    force_pcg: bool = False,
) -> tuple[float, np.ndarray, _Res]:
    th_c = np.clip(th, 0.0, 1.0)
    rho = th_c / s1 + (1.0 - th_c) / s2
    drho = 1.0 / s1 - 1.0 / s2
    r0 = 0.5 * (rho[net.i] + rho[net.j])
    g0 = 1.0 / r0
    g_T = 2.0 / rho[net.T]
    g_B = 2.0 / rho[net.B]
    v, dv, J, res = net.solve(net.w * g0, g_T, g_B, tol=tol, force_pcg=force_pcg)
    w = net.w * ((g0 * dv) ** 2) * 0.5 * drho
    grad = -(np.bincount(net.i, w, net.n) + np.bincount(net.j, w, net.n))
    grad -= np.bincount(net.T, (g_T * (1.0 - v[net.T])) ** 2 * 0.5 * drho, net.n)
    grad -= np.bincount(net.B, (g_B * v[net.B]) ** 2 * 0.5 * drho, net.n)
    rv = net.last_r_vec
    v_opt = (rv < 0.0).astype(np.float64)
    res.cert_err = max(0.0, -2.0 * float(rv @ (v_opt - v)))
    return J, grad, res


def upper_obj(
    net: EdgeNet,
    th: np.ndarray,
    s1: float,
    s2: float,
    tol: float = 1e-11,
    force_pcg: bool = False,
) -> tuple[float, np.ndarray, _Res]:
    th_c = np.clip(th, 0.0, 1.0)
    a = s2 + (s1 - s2) * th_c
    R0 = 0.5 / a[net.i] + 0.5 / a[net.j]
    g0 = 1.0 / R0
    g_T = 2.0 * a[net.T]
    g_B = 2.0 * a[net.B]
    v, dv, J, res = net.solve(net.w * g0, g_T, g_B, tol=tol, force_pcg=force_pcg)
    q_w2 = net.w * ((g0 * dv / J) ** 2)
    qT = g_T * (1.0 - v[net.T]) / J
    qB = g_B * v[net.B] / J
    dR = -(s1 - s2) * 0.5 / (a**2)
    grad = (np.bincount(net.i, q_w2, net.n) + np.bincount(net.j, q_w2, net.n)) * dR
    grad += np.bincount(net.T, qT**2, net.n) * dR + np.bincount(net.B, qB**2, net.n) * dR
    amin = float(np.min(a))
    lam_min = 4.0 * amin * (np.sin(np.pi / (2.0 * net.n0)) ** 2)
    rv = net.last_r_vec
    eta_E = float(rv @ rv) / max(lam_min, 1e-300)
    if amin <= 0.0 or eta_E >= 0.5 * J:
        res.cert_err = np.inf
    else:
        J_lo = J - eta_E
        dg_J = 2.0 * abs(s1 - s2) / amin * np.sqrt(J * eta_E)
        res.cert_err = float(dg_J / (J_lo**2) + np.sum(np.abs(grad)) * ((J / J_lo) ** 2 - 1.0))
    return 1.0 / J, grad, res


def _proj_separable_polytope(
    sop: SeparableOperator3D,
    x0: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    y0: np.ndarray | None = None,
    maxiter: int = 70,
) -> tuple[np.ndarray, np.ndarray]:
    m = len(lo)
    u0 = np.zeros(2 * m) if y0 is None else np.r_[np.maximum(y0, 0.0), np.maximum(-y0, 0.0)]

    def fg(u: np.ndarray) -> tuple[float, np.ndarray]:
        y = u[:m] - u[m:]
        aty = sop.adj(y)
        s = np.clip(x0 + aty, 0.0, 1.0)
        As = sop.fwd(s)
        dual = float(0.5 * np.sum((s - x0) ** 2) - aty @ s + u[:m] @ lo - u[m:] @ hi)
        return -dual, np.r_[-(lo - As), -(As - hi)]

    res = minimize(
        fg,
        u0,
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.0, None)] * (2 * m),
        options={"maxiter": maxiter, "ftol": 1e-14, "gtol": 1e-10},
    )
    y = res.x[:m] - res.x[m:]
    return np.clip(x0 + sop.adj(y), 0.0, 1.0), y


def _eval_farkas_normalized_dual(
    sop: SeparableOperator3D,
    y: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
) -> float:
    y_inf = float(np.max(np.abs(y))) if y.size > 0 else 0.0
    if not (y_inf > 0.0 and np.isfinite(y_inf)):
        return 0.0
    scale = 1.0 / max(y_inf, 1.0)
    aty = sop.adj(y)
    best_d0 = 0.0
    for sgn in (scale, -scale):
        sy = sgn * y
        val = float(
            np.sum(np.minimum(-sgn * aty, 0.0))
            + np.maximum(sy, 0.0) @ lo
            + np.minimum(sy, 0.0) @ hi
        )
        if val > best_d0:
            best_d0 = val
    return best_d0


def _separable_exact_dual_lb(
    sop: SeparableOperator3D,
    c: np.ndarray,
    th: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    y_init: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    m = len(lo)
    c_max = float(np.max(np.abs(c))) if c.size > 0 else 0.0
    c_scale = c_max if c_max > 0.0 else (1.0 / max(1, len(th)))
    y = np.zeros(m) if y_init is None else y_init.copy()
    best_lb = -np.inf
    best_y = y.copy()
    for tau in (3e-3 * c_scale, 3e-4 * c_scale, 3e-5 * c_scale, 3e-6 * c_scale):
        u0 = np.r_[np.maximum(y, 0.0), np.maximum(-y, 0.0)]

        def fg(u: np.ndarray) -> tuple[float, np.ndarray]:
            yy = u[:m] - u[m:]
            rc = c - sop.adj(yy)
            s = np.clip(th - rc / tau, 0.0, 1.0)
            As = sop.fwd(s)
            dual = float(rc @ s + 0.5 * tau * np.sum((s - th) ** 2) + u[:m] @ lo - u[m:] @ hi)
            return -dual, np.r_[-(lo - As), -(As - hi)]

        res = minimize(
            fg,
            u0,
            jac=True,
            method="L-BFGS-B",
            bounds=[(0.0, None)] * (2 * m),
            options={"maxiter": 140, "ftol": 1e-14, "gtol": 1e-10},
        )
        y = res.x[:m] - res.x[m:]
        for sign_y in (y, -y):
            rc = c - sop.adj(sign_y)
            exact_lb = float(
                np.sum(np.minimum(rc, 0.0))
                + np.maximum(sign_y, 0.0) @ lo
                + np.minimum(sign_y, 0.0) @ hi
            )
            if exact_lb > best_lb:
                best_lb = exact_lb
                best_y = sign_y.copy()
    return best_lb, best_y


def fista_separable(
    obj: Any,
    sop: SeparableOperator3D,
    u: np.ndarray,
    eps: float | np.ndarray,
    th0: np.ndarray,
    iters: int = 120,
    rtol: float = 1e-2,
    check_every: int = 20,
    time_limit: float = 1e9,
) -> dict[str, Any]:
    t0 = time.time()
    lo, hi = u - eps, u + eps
    th, y_proj = _proj_separable_polytope(sop, np.clip(th0, 0.0, 1.0), lo, hi)
    z = th.copy()
    t_fista = 1.0
    y_lb = None
    best_y = np.zeros_like(u, dtype=np.float64)
    f_z, grad_z, res_z = obj(z)
    f_th = f_z
    best_f, best_th, best_g, best_res = f_z, th.copy(), grad_z.copy(), res_z
    L = max(float(np.linalg.norm(grad_z)) / np.sqrt(len(th)) * 4.0, 1e-5)
    best_lb = -np.inf
    best_uncorr, best_cert_err, best_rel_res = -np.inf, 0.0, float(best_res)
    hist: list[tuple[int, float, float, float, float, float]] = []
    iters_done = 0

    if iters <= 0:
        lp_lb, y_lb = _separable_exact_dual_lb(sop, best_g, best_th, lo, hi, None)
        solver_err = float(getattr(best_res, "cert_err", 0.0))
        best_uncorr = best_f + (lp_lb - float(best_g @ best_th))
        best_lb = best_uncorr - solver_err
        best_cert_err = solver_err
        best_rel_res = float(best_res)
        best_y = y_lb.copy()

    for k in range(iters):
        iters_done = k + 1
        for _ in range(15):
            th_new, y_proj = _proj_separable_polytope(
                sop, z - grad_z / L, lo, hi, y_proj, maxiter=60
            )
            dz = th_new - z
            f_new, g_new, r_new = obj(th_new)
            if f_new <= f_z + float(grad_z @ dz) + 0.5 * L * float(dz @ dz) + 1e-12:
                break
            L *= 2.0

        As_new = sop.fwd(th_new)
        feas_violation = max(0.0, float(np.max(lo - As_new)), float(np.max(As_new - hi)))
        if feas_violation > 1e-5:
            th_new, y_proj = _proj_separable_polytope(sop, th_new, lo, hi, y_proj, maxiter=150)
            f_new, g_new, r_new = obj(th_new)

        if f_new < best_f:
            best_f, best_th, best_g, best_res = f_new, th_new.copy(), g_new.copy(), r_new

        if f_new > f_th:
            t_next = 1.0
            z = th_new.copy()
            f_z, grad_z = f_new, g_new
        else:
            t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_fista**2))
            beta = (t_fista - 1.0) / t_next
            z = np.clip(th_new + beta * (th_new - th), 0.0, 1.0)
            f_z, grad_z, _ = obj(z)

        th, f_th, t_fista = th_new, f_new, t_next
        L *= 0.9

        is_check = (
            ((k + 1) % max(1, check_every) == 0)
            or (k == iters - 1)
            or (time.time() - t0 > time_limit)
        )
        if is_check:
            lp_lb, y_lb = _separable_exact_dual_lb(sop, best_g, best_th, lo, hi, y_lb)
            solver_err = float(getattr(best_res, "cert_err", 0.0))
            uncorr = best_f + (lp_lb - float(best_g @ best_th))
            cert = uncorr - solver_err
            if cert >= best_lb:
                best_lb = cert
                best_uncorr = uncorr
                best_cert_err = solver_err
                best_rel_res = float(best_res)
                best_y = y_lb.copy()
            gap = (best_f - best_lb) / max(abs(best_f), 1e-12)
            hist.append((k + 1, best_f, best_lb, gap, float(best_res), time.time() - t0))
            if gap <= rtol or time.time() - t0 > time_limit:
                break

    return {
        "theta": best_th,
        "y_lb": best_y,
        "f": best_f,
        "lb": best_lb,
        "dual_lb_uncorrected": best_uncorr,
        "pcg_cert_err": best_cert_err,
        "pcg_rel_residual": best_rel_res,
        "iters": iters_done,
        "hist": hist,
        "secs": time.time() - t0,
    }


def _build_forced_conducting_mask_3d(
    sop: SeparableOperator3D, lo_coarse: np.ndarray
) -> np.ndarray:
    """Return binary fine mask (fine_shape) of cells forced to chi_j = 1 by u - eps."""
    lo_3d = lo_coarse.reshape(sop.coarse_shape)
    forced = np.zeros(sop.fine_shape, dtype=np.int32)
    nz_0 = [np.flatnonzero(sop.opsT[0][i] > 0.0) for i in range(sop.fine_shape[0])]
    nz_1 = [np.flatnonzero(sop.opsT[1][j] > 0.0) for j in range(sop.fine_shape[1])]
    nz_2 = [np.flatnonzero(sop.opsT[2][k] > 0.0) for k in range(sop.fine_shape[2])]
    if not np.any(lo_3d > 0.0):
        return forced
    for i in range(sop.fine_shape[0]):
        ic_arr = nz_0[i]
        wx_arr = sop.opsT[0][i, ic_arr]
        for j in range(sop.fine_shape[1]):
            jc_arr = nz_1[j]
            wxy = np.outer(wx_arr, sop.opsT[1][j, jc_arr])
            for k in range(sop.fine_shape[2]):
                kc_arr = nz_2[k]
                a_ijk = wxy[:, :, None] * sop.opsT[2][k, kc_arr][None, None, :]
                req = 1.0 - lo_3d[np.ix_(ic_arr, jc_arr, kc_arr)] + 1.0e-14
                if np.any(a_ijk > req):
                    forced[i, j, k] = 1
    return forced


def _solve_active_subgraph_lower(
    grid: Grid3D,
    active_mask_perm: np.ndarray,
    s1: float,
    inner_tol: float,
    inner_maxiter: int,
) -> tuple[bool, float, float, float]:
    """Solve active percolating subgraph on Grid3D and return (converged, E_act, cert_err, rel_res)."""
    act_flat = np.asarray(active_mask_perm, dtype=np.int32).ravel() != 0
    act_nodes = np.flatnonzero(act_flat)
    n_act = len(act_nodes)
    if n_act == 0:
        return False, 0.0, 0.0, 0.0

    node_to_sub = np.full(grid.n, -1, dtype=np.int64)
    node_to_sub[act_nodes] = np.arange(n_act, dtype=np.int64)

    ei = grid.edges[:, 0]
    ej = grid.edges[:, 1]
    both_act = act_flat[ei] & act_flat[ej]
    sub_i = node_to_sub[ei[both_act]]
    sub_j = node_to_sub[ej[both_act]]
    g_int = grid.edge_weights[both_act] * s1
    m_sub = len(sub_i)

    inc = sp.coo_matrix(
        (
            np.r_[np.ones(m_sub), -np.ones(m_sub)],
            (np.r_[np.arange(m_sub), np.arange(m_sub)], np.r_[sub_i, sub_j]),
        ),
        shape=(m_sub, n_act),
    ).tocsr()
    L_act = (inc.T @ sp.diags(g_int) @ inc).tocsr()

    top_act = node_to_sub[grid.top[act_flat[grid.top]]]
    bot_act = node_to_sub[grid.bot[act_flat[grid.bot]]]
    gT = 2.0 * s1
    gB = 2.0 * s1

    diag_add = np.zeros(n_act, dtype=np.float64)
    rhs = np.zeros(n_act, dtype=np.float64)
    np.add.at(diag_add, top_act, gT)
    np.add.at(diag_add, bot_act, gB)
    np.add.at(rhs, top_act, gT)
    L_act = (L_act + sp.diags(diag_add)).tocsr()

    rhs_norm = float(np.linalg.norm(rhs))
    if rhs_norm <= 0.0:
        return False, 0.0, 0.0, 0.0

    if n_act <= 8192 and inner_maxiter >= 50:
        v = spsolve(L_act.tocsc(), rhs)
        r_vec = L_act @ v - rhs
        rel_res = float(np.linalg.norm(r_vec)) / rhs_norm
        converged = bool(np.all(np.isfinite(v)) and rel_res <= max(inner_tol * 100.0, 1e-6))
    else:
        diag_inv = 1.0 / np.maximum(L_act.diagonal(), 1e-30)
        M = sp.diags(diag_inv)
        v, info = cg(L_act, rhs, rtol=inner_tol, atol=0.0, maxiter=max(1, inner_maxiter), M=M)
        r_vec = L_act @ v - rhs
        rel_res = float(np.linalg.norm(r_vec)) / rhs_norm
        converged = bool(info == 0 and np.all(np.isfinite(v)) and rel_res <= max(inner_tol * 10.0, 1e-6))

    dv = inc @ v
    E_act = float(
        np.sum(g_int * (dv**2))
        + gT * np.sum((1.0 - v[top_act]) ** 2)
        + gB * np.sum(v[bot_act] ** 2)
    )
    v_opt = (r_vec < 0.0).astype(np.float64)
    cert_err = max(0.0, -2.0 * float(r_vec @ (v_opt - v)))
    return converged, E_act, cert_err, rel_res


def solve_certified_bounds(
    u_zyx: np.ndarray,
    *,
    direction: int = 0,
    eps: float | np.ndarray = 0.05,
    refinement: int = 1,
    psf_sigma_fine: float = 0.0,
    psf_truncate: float = 4.0,
    s1: float = 1.0,
    sigma_ratio: float = 1.0e-3,
    upper_reg_ratio: float = 1.0e-4,
    max_fista_iters: int = 120,
    rtol: float = 1e-2,
    check_every: int = 20,
    inner_tol: float = 1e-11,
    inner_maxiter: int = 400,
    time_limit: float = 1e9,
    compute_lower: bool = True,
    compute_upper: bool = True,
    return_fields: bool = False,
    return_sensitivities: bool = False,
    voxel_size: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> dict[str, Any]:
    """Pure-Python certified greyscale bounds [J^-, J^+] on a (nz, ny, nx) array in [0, 1].

    ``direction`` uses NumPy axis convention: 0 -> Z, 1 -> Y, 2 -> X.
    ``voxel_size`` is ordered ``(dz, dy, dx)``.
    """
    u_arr = np.asarray(u_zyx, dtype=np.float64)
    if u_arr.ndim != 3:
        raise ValueError(f"Expected 3-D greyscale volume, got {u_arr.ndim}-D")
    if direction not in (0, 1, 2):
        raise ValueError(f"Invalid NumPy axis direction {direction}")
    vz_zyx = (float(voxel_size[0]), float(voxel_size[1]), float(voxel_size[2]))
    if not all(np.isfinite(v) and v > 0.0 for v in vz_zyx):
        raise ValueError(f"voxel_size must be positive finite (dz, dy, dx), got {voxel_size!r}")

    eps_raw = np.asarray(eps, dtype=np.float64)
    if eps_raw.ndim == 0:
        eps_scalar = float(eps_raw)
        if not (np.isfinite(eps_scalar) and eps_scalar >= 0.0):
            raise ValueError(f"eps must be finite and >= 0, got {eps!r}")
        eps_perm_flat: float | np.ndarray = eps_scalar
        eps_effective = eps_scalar
        eps_max = eps_scalar
    else:
        if eps_raw.shape != u_arr.shape:
            raise ValueError(
                f"Voxelwise eps shape {eps_raw.shape} must match u shape {u_arr.shape}"
            )
        if not (np.all(np.isfinite(eps_raw)) and np.all(eps_raw >= 0.0)):
            raise ValueError("Voxelwise eps entries must all be finite and >= 0")
        eps_perm = np.moveaxis(eps_raw, direction, 0) if direction != 0 else eps_raw
        eps_perm_flat = eps_perm.ravel()
        eps_effective = float(np.mean(eps_perm_flat)) if eps_perm_flat.size > 0 else 0.0
        eps_max = float(np.max(eps_perm_flat)) if eps_perm_flat.size > 0 else 0.0

    perm_axes = [direction] + [ax for ax in (0, 1, 2) if ax != direction]
    vz_perm = (vz_zyx[perm_axes[0]], vz_zyx[perm_axes[1]], vz_zyx[perm_axes[2]])

    u_perm = np.moveaxis(u_arr, direction, 0) if direction != 0 else u_arr
    c_shape = u_perm.shape
    ops = [
        build_gaussian_bin_matrix_1d(nc, refinement, psf_sigma_fine, psf_truncate)
        for nc in c_shape
    ]
    sop = SeparableOperator3D(ops)
    grid = Grid3D(sop.fine_shape, spacing=vz_perm)
    norm_scale = grid.J_uniform * s1

    u_flat = u_perm.ravel()
    lo = u_flat - eps_perm_flat
    hi = u_flat + eps_perm_flat
    th_mid = np.full(grid.n, float(np.clip(np.mean(u_flat), 0.05, 0.95)), dtype=np.float64)

    th_feas, y_feas = _proj_separable_polytope(sop, th_mid, lo, hi, maxiter=150)
    As_feas = sop.fwd(th_feas)
    feas_viol = max(0.0, float(np.max(lo - As_feas)), float(np.max(As_feas - hi)))
    farkas_d0 = _eval_farkas_normalized_dual(sop, y_feas, lo, hi)
    if feas_viol > 1e-6 and farkas_d0 <= 1e-10:
        _, y_farkas = _separable_exact_dual_lb(
            sop, np.zeros(grid.n, dtype=np.float64), th_feas, lo, hi, y_feas
        )
        farkas_d0 = max(farkas_d0, _eval_farkas_normalized_dual(sop, y_farkas, lo, hi))

    lb_pos, y_phi_pos = _separable_exact_dual_lb(
        sop, np.full(grid.n, 1.0 / grid.n), th_mid, lo, hi
    )
    lb_neg, y_phi_neg = _separable_exact_dual_lb(
        sop, np.full(grid.n, -1.0 / grid.n), th_mid, lo, hi
    )

    lower_dict: dict[str, Any] = {
        "primal_value": 0.0,
        "certified": 0.0,
        "extensive_primal": 0.0,
        "extensive_certified": 0.0,
        "dual_lb_uncorrected": 0.0,
        "solver_cert_err": 0.0,
        "solver_rel_residual": 0.0,
        "fista_iters": 0,
        "elapsed_s": 0.0,
        "history": [],
    }
    upper_dict: dict[str, Any] = dict(lower_dict)
    theta_lo_arr: np.ndarray | None = None
    theta_hi_arr: np.ndarray | None = None

    def _to_zyx(coarse_flat: np.ndarray) -> np.ndarray:
        arr_3d = coarse_flat.reshape(c_shape)
        return np.ascontiguousarray(np.moveaxis(arr_3d, 0, direction)) if direction != 0 else arr_3d

    def _infeasible_return() -> dict[str, Any]:
        for d_ep in (lower_dict, upper_dict):
            d_ep["primal_value"] = np.nan
            d_ep["certified"] = np.nan
            d_ep["extensive_primal"] = np.nan
            d_ep["extensive_certified"] = np.nan
        infeas_out: dict[str, Any] = {
            "feasible": False,
            "feasibility_violation": feas_viol,
            "eps": eps_effective,
            "j_lower": np.nan,
            "j_upper": np.nan,
            "phi_min": np.nan,
            "phi_max": np.nan,
            "tau_lower": np.nan,
            "tau_upper_finite": False,
            "tau_upper": None,
            "j_uniform": grid.J_uniform,
            "delta_truncation": 0.0,
            "lower": lower_dict,
            "upper": upper_dict,
        }
        if return_fields:
            infeas_out["theta_lower"] = theta_lo_arr
            infeas_out["theta_upper"] = theta_hi_arr
        if return_sensitivities:
            nan_c = np.full(u_arr.shape, np.nan, dtype=np.float64)
            infeas_out["d_j_lower_d_u"] = nan_c.copy() if compute_lower else None
            infeas_out["d_j_lower_d_eps"] = nan_c.copy() if compute_lower else None
            infeas_out["d_j_upper_d_u"] = nan_c.copy() if compute_upper else None
            infeas_out["d_j_upper_d_eps"] = nan_c.copy() if compute_upper else None
        return infeas_out

    dual_infeasible = (
        (farkas_d0 > 1e-10)
        or (lb_pos > -lb_neg + 1e-7)
        or (lb_pos > 1.0 + 1e-7)
        or (-lb_neg < -1e-7)
    )
    primal_infeasible = feas_viol > max(1e-3, 0.25 * eps_max + 1e-5)
    if dual_infeasible or primal_infeasible:
        return _infeasible_return()

    phi_min = float(np.clip(lb_pos, 0.0, 1.0))
    phi_max = float(np.clip(-lb_neg, 0.0, 1.0))

    s2_phys = sigma_ratio * s1
    s2_upper = s2_phys if s2_phys > 0.0 else max(upper_reg_ratio, 1e-6) * s1

    d_j_lo_u: np.ndarray | None = (
        np.zeros(u_arr.shape, dtype=np.float64) if (return_sensitivities and compute_lower) else None
    )
    d_j_lo_eps: np.ndarray | None = (
        np.zeros(u_arr.shape, dtype=np.float64) if (return_sensitivities and compute_lower) else None
    )
    d_j_up_u: np.ndarray | None = (
        np.zeros(u_arr.shape, dtype=np.float64) if (return_sensitivities and compute_upper) else None
    )
    d_j_up_eps: np.ndarray | None = (
        np.zeros(u_arr.shape, dtype=np.float64) if (return_sensitivities and compute_upper) else None
    )

    if compute_lower:
        if s2_phys > 0.0:
            net_lo = EdgeNet(grid, pcg_maxiter=inner_maxiter)
            rho_at_min = phi_min / s1 + (1.0 - phi_min) / s2_phys
            rho_at_max = phi_max / s1 + (1.0 - phi_max) / s2_phys
            rho_max = max(rho_at_min, rho_at_max)
            reuss_lb = grid.J_uniform / rho_max
            r_lo = fista_separable(
                lambda t: lower_obj(net_lo, t, s1, s2_phys, tol=inner_tol),
                sop,
                u_flat,
                eps_perm_flat,
                th_mid,
                iters=max_fista_iters,
                rtol=rtol,
                check_every=check_every,
                time_limit=time_limit,
            )
            fista_ext_lo = float(r_lo["lb"])
            ext_cert_lo = max(fista_ext_lo, reuss_lb)
            raw_j_lo = ext_cert_lo / norm_scale
            lower_dict = {
                "primal_value": float(r_lo["f"]) / norm_scale,
                "certified": float(np.clip(raw_j_lo, 0.0, 1.0)),
                "extensive_primal": float(r_lo["f"]),
                "extensive_certified": ext_cert_lo,
                "dual_lb_uncorrected": float(r_lo["dual_lb_uncorrected"]),
                "solver_cert_err": float(r_lo["pcg_cert_err"]),
                "solver_rel_residual": float(r_lo["pcg_rel_residual"]),
                "fista_iters": int(r_lo["iters"]),
                "elapsed_s": float(r_lo["secs"]),
                "history": list(r_lo["hist"]),
            }
            if return_fields:
                th_3d = r_lo["theta"].reshape(sop.fine_shape)
                theta_lo_arr = np.moveaxis(th_3d, 0, direction) if direction != 0 else th_3d
            if return_sensitivities and 0.0 < raw_j_lo < 1.0:
                if fista_ext_lo >= reuss_lb:
                    y_lo = np.asarray(r_lo["y_lb"], dtype=np.float64)
                    inv_ns = 1.0 / norm_scale
                    d_j_lo_u = _to_zyx(inv_ns * y_lo)
                    d_j_lo_eps = _to_zyx(-inv_ns * np.abs(y_lo))
                else:
                    dj_dphi = -((1.0 / s1) - (1.0 / s2_phys)) / (s1 * (rho_max**2))
                    if rho_at_min >= rho_at_max:
                        if 0.0 < lb_pos < 1.0:
                            d_j_lo_u = _to_zyx(dj_dphi * y_phi_pos)
                            d_j_lo_eps = _to_zyx(-dj_dphi * np.abs(y_phi_pos))
                    else:
                        if 0.0 < -lb_neg < 1.0:
                            d_j_lo_u = _to_zyx(-dj_dphi * y_phi_neg)
                            d_j_lo_eps = _to_zyx(dj_dphi * np.abs(y_phi_neg))
        else:
            from . import _solver as pure_solver

            t_lo0 = time.time()
            forced = _build_forced_conducting_mask_3d(sop, lo)
            forced_zyx = np.moveaxis(forced, 0, direction) if direction != 0 else forced
            if return_fields:
                theta_lo_arr = forced_zyx.astype(np.float64)
            percolates, active_vf, active_mask_zyx = pure_solver.percolation_check(
                forced_zyx, phase=1, direction=direction
            )
            if percolates and active_vf > 0.0:
                active_perm = (
                    np.moveaxis(active_mask_zyx, direction, 0)
                    if direction != 0
                    else active_mask_zyx
                )
                conv_b, e_act, cert_err_b, rel_res_b = _solve_active_subgraph_lower(
                    grid, active_perm, s1, inner_tol, inner_maxiter
                )
                lower_dict["solver_cert_err"] = cert_err_b
                lower_dict["solver_rel_residual"] = rel_res_b
                lower_dict["fista_iters"] = 1
                if conv_b:
                    ext_cert_b = max(0.0, e_act - cert_err_b)
                    lower_dict.update(
                        {
                            "primal_value": e_act / norm_scale,
                            "certified": float(np.clip(ext_cert_b / norm_scale, 0.0, 1.0)),
                            "extensive_primal": e_act,
                            "extensive_certified": ext_cert_b,
                            "dual_lb_uncorrected": e_act,
                        }
                    )
                lower_dict["elapsed_s"] = time.time() - t_lo0
            else:
                lower_dict["elapsed_s"] = time.time() - t_lo0

    if compute_upper:
        net_up = EdgeNet(grid, pcg_maxiter=inner_maxiter)
        a_at_min = s2_upper + (s1 - s2_upper) * phi_min
        a_at_max = s2_upper + (s1 - s2_upper) * phi_max
        a_max = max(a_at_min, a_at_max)
        voigt_inv_lb = 1.0 / (grid.J_uniform * max(a_max, 1e-30))
        r_up = fista_separable(
            lambda t: upper_obj(net_up, t, s1, s2_upper, tol=inner_tol),
            sop,
            u_flat,
            eps_perm_flat,
            th_mid,
            iters=max_fista_iters,
            rtol=rtol,
            check_every=check_every,
            time_limit=time_limit,
        )
        fista_ext_inv = float(r_up["lb"])
        cert_inv = max(fista_ext_inv, voigt_inv_lb)
        ext_primal_hi = 1.0 / float(r_up["f"]) if float(r_up["f"]) > 0.0 else 0.0
        ext_cert_hi = 1.0 / cert_inv if cert_inv > 0.0 else np.inf
        raw_j_up = ext_cert_hi / norm_scale
        cert_hi_norm = float(np.clip(raw_j_up, 0.0, 1.0))
        if compute_lower and lower_dict["certified"] > cert_hi_norm + 1e-6:
            return _infeasible_return()
        clamped_to_lower = bool(compute_lower and lower_dict["certified"] > cert_hi_norm)
        if clamped_to_lower:
            cert_hi_norm = lower_dict["certified"]
        upper_dict = {
            "primal_value": ext_primal_hi / norm_scale,
            "certified": cert_hi_norm,
            "extensive_primal": ext_primal_hi,
            "extensive_certified": ext_cert_hi,
            "dual_lb_uncorrected": float(r_up["dual_lb_uncorrected"]),
            "solver_cert_err": float(r_up["pcg_cert_err"]),
            "solver_rel_residual": float(r_up["pcg_rel_residual"]),
            "fista_iters": int(r_up["iters"]),
            "elapsed_s": float(r_up["secs"]),
            "history": list(r_up["hist"]),
        }
        if return_fields:
            th_3d = r_up["theta"].reshape(sop.fine_shape)
            theta_hi_arr = np.moveaxis(th_3d, 0, direction) if direction != 0 else th_3d
        if (
            return_sensitivities
            and cert_inv > 0.0
            and 0.0 < raw_j_up < 1.0
            and not clamped_to_lower
        ):
            if fista_ext_inv >= voigt_inv_lb:
                y_up = np.asarray(r_up["y_lb"], dtype=np.float64)
                pos_scale = norm_scale * (raw_j_up**2)
                d_j_up_u = _to_zyx(-pos_scale * y_up)
                d_j_up_eps = _to_zyx(pos_scale * np.abs(y_up))
            else:
                dj_dphi = (s1 - s2_upper) / s1
                if a_at_max >= a_at_min:
                    if 0.0 < -lb_neg < 1.0:
                        d_j_up_u = _to_zyx(-dj_dphi * y_phi_neg)
                        d_j_up_eps = _to_zyx(dj_dphi * np.abs(y_phi_neg))
                else:
                    if 0.0 < lb_pos < 1.0:
                        d_j_up_u = _to_zyx(dj_dphi * y_phi_pos)
                        d_j_up_eps = _to_zyx(-dj_dphi * np.abs(y_phi_pos))

    j_lo = lower_dict["certified"]
    j_hi = upper_dict["certified"] if compute_upper else 1.0
    tau_lo = max(1.0, phi_min / j_hi) if j_hi > 0.0 else np.inf
    if j_lo > 0.0:
        tau_hi_finite = True
        tau_hi: float | None = max(tau_lo, phi_max / j_lo)
    else:
        tau_hi_finite = False
        tau_hi = None

    out: dict[str, Any] = {
        "feasible": True,
        "feasibility_violation": feas_viol,
        "eps": eps_effective,
        "j_lower": j_lo,
        "j_upper": j_hi,
        "phi_min": phi_min,
        "phi_max": phi_max,
        "tau_lower": tau_lo,
        "tau_upper_finite": tau_hi_finite,
        "tau_upper": tau_hi,
        "j_uniform": grid.J_uniform,
        "delta_truncation": 0.0,
        "lower": lower_dict,
        "upper": upper_dict,
    }
    if return_fields:
        out["theta_lower"] = theta_lo_arr
        out["theta_upper"] = theta_hi_arr
    if return_sensitivities:
        out["d_j_lower_d_u"] = d_j_lo_u
        out["d_j_lower_d_eps"] = d_j_lo_eps
        out["d_j_upper_d_u"] = d_j_up_u
        out["d_j_upper_d_eps"] = d_j_up_eps
    return out


def eval_sensitivity_pure(
    theta_zyx: np.ndarray,
    direction: int = 0,
    d_high: float = 1.0,
    d_low: float = 1.0e-6,
    interpolation: str = "linear",
    simp_power: float = 3.0,
    inner_tol: float = 1.0e-11,
    inner_maxiter: int = 400,
    return_potential: bool = False,
    voxel_size_zyx: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> dict[str, Any]:
    """Pure-Python exact discrete self-adjoint Fréchet sensitivity along NumPy axis *direction*."""
    th_arr = np.asarray(theta_zyx, dtype=np.float64)
    if th_arr.ndim != 3:
        raise ValueError(f"Expected 3-D array (nz, ny, nx), got shape {th_arr.shape}")
    if not (d_high > 0.0 and d_low > 0.0):
        raise ValueError(f"d_high and d_low must be > 0, got d_high={d_high}, d_low={d_low}")
    if simp_power < 1.0:
        raise ValueError(f"simp_power must be >= 1.0, got {simp_power}")
    if any(float(h) <= 0.0 for h in voxel_size_zyx):
        raise ValueError(f"voxel_size_zyx entries must be > 0, got {voxel_size_zyx!r}")

    interp_key = interpolation.strip().lower()
    if interp_key in ("linear", "voigt"):
        interp_key = "linear"
    elif interp_key in ("harmonic", "reuss"):
        interp_key = "harmonic"
    elif interp_key != "simp":
        raise ValueError(
            f"interpolation must be 'linear', 'harmonic', or 'simp', got {interpolation!r}"
        )

    if direction != 0:
        th_ord = np.ascontiguousarray(np.moveaxis(th_arr, direction, 0))
        axes_perm = [direction] + [ax for ax in range(3) if ax != direction]
        sp_ord = (
            float(voxel_size_zyx[axes_perm[0]]),
            float(voxel_size_zyx[axes_perm[1]]),
            float(voxel_size_zyx[axes_perm[2]]),
        )
    else:
        th_ord = np.ascontiguousarray(th_arr)
        sp_ord = (
            float(voxel_size_zyx[0]),
            float(voxel_size_zyx[1]),
            float(voxel_size_zyx[2]),
        )

    grid = Grid3D(th_ord.shape, spacing=sp_ord)
    net = EdgeNet(grid, pcg_maxiter=inner_maxiter)

    d_scale = max(float(d_high), float(d_low))
    s1 = float(d_high) / d_scale
    s0 = float(d_low) / d_scale

    th_raw = th_ord.ravel()
    in_box = (th_raw >= 0.0) & (th_raw <= 1.0)
    th_c = np.clip(th_raw, 0.0, 1.0)
    mean_theta = float(np.mean(th_c)) if th_c.size > 0 else 0.0

    if interp_key == "linear":
        dc = s0 + (s1 - s0) * th_c
        ddc = np.full_like(th_c, s1 - s0)
    elif interp_key == "harmonic":
        rho = th_c / s1 + (1.0 - th_c) / s0
        dc = 1.0 / rho
        ddc = -(dc**2) * ((1.0 / s1) - (1.0 / s0))
    else:
        if simp_power == 1.0:
            dc = s0 + (s1 - s0) * th_c
            ddc = np.full_like(th_c, s1 - s0)
        else:
            pos = th_c > 0.0
            th_pm1 = np.zeros_like(th_c)
            th_pm1[pos] = np.power(th_c[pos], simp_power - 1.0)
            dc = s0 + (s1 - s0) * (th_pm1 * th_c)
            ddc = simp_power * (s1 - s0) * th_pm1

    ddc = np.where(in_box, ddc, 0.0)

    g0 = 2.0 * dc[net.i] * dc[net.j] / np.maximum(dc[net.i] + dc[net.j], 1e-300)
    g_T = 2.0 * dc[net.T]
    g_B = 2.0 * dc[net.B]

    v, dv, j_tilde, res = net.solve(net.w * g0, g_T, g_B, tol=inner_tol)

    q_edge2 = net.w * ((g0 * dv) ** 2)
    q2 = np.bincount(net.i, q_edge2, net.n) + np.bincount(net.j, q_edge2, net.n)
    q2 += np.bincount(net.T, (g_T * (1.0 - v[net.T])) ** 2, net.n)
    q2 += np.bincount(net.B, (g_B * v[net.B]) ** 2, net.n)

    deff_scale = d_scale / grid.J_uniform
    g_deff_flat = deff_scale * (0.5 * q2 / (dc**2)) * ddc
    deff = d_scale * (j_tilde / grid.J_uniform)
    tau = float(d_high) * mean_theta / deff if deff > 0.0 else float("inf")

    inv_nvox = 1.0 / float(net.n) if net.n > 0 else 0.0
    if deff > 0.0:
        d_mean_th = np.where(in_box, inv_nvox, 0.0)
        g_tau_flat = (float(d_high) / deff) * (d_mean_th - (mean_theta / deff) * g_deff_flat)
    else:
        g_tau_flat = np.zeros_like(g_deff_flat)

    g_deff_3d = g_deff_flat.reshape(th_ord.shape)
    g_tau_3d = g_tau_flat.reshape(th_ord.shape)
    if direction != 0:
        g_deff_3d = np.ascontiguousarray(np.moveaxis(g_deff_3d, 0, direction))
        g_tau_3d = np.ascontiguousarray(np.moveaxis(g_tau_3d, 0, direction))

    out_dict: dict[str, Any] = {
        "effective_diffusivity": float(deff),
        "tortuosity": float(tau),
        "mean_theta": mean_theta,
        "dirichlet_energy": float(d_scale * j_tilde),
        "rel_residual": float(res),
        "iterations": 1,
        "converged": float(res) <= max(1e-6, 100.0 * inner_tol),
        "d_deff_d_theta": g_deff_3d,
        "d_tau_d_theta": g_tau_3d,
    }
    if return_potential:
        v_3d = v.reshape(th_ord.shape)
        if direction != 0:
            v_3d = np.ascontiguousarray(np.moveaxis(v_3d, 0, direction))
        out_dict["potential_field"] = v_3d
    return out_dict

