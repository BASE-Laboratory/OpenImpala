"""Pure-Python transport and microstructure solvers using NumPy / SciPy (or CuPy).

This module provides a drop-in pure-Python backend for OpenImpala's high-level API,
enabling ``pip install openimpala`` to work out-of-the-box on macOS, Windows,
Linux ARM64, and new Python versions without requiring AMReX, HYPRE, or MPI.
GPU acceleration is used automatically when CuPy is installed.

Supported features (matching the C++ backend):
  * Volume fraction and 6-connected percolation checks (single- and multi-phase)
  * Steady-state tortuosity and effective diffusivity (anisotropic voxels,
    multi-phase harmonic-mean conductances, 3-D potential field output)
  * Homogenised 3x3 effective diffusivity tensor D_eff (periodic cell problems)
  * Specific surface area (voxel and physical units, Cauchy-Crofton 2/3 correction)
  * Connected-component labeling and equivalent-sphere particle size distribution
  * Through-thickness volume-fraction profiles
  * Representative Elementary Volume (REV) convergence studies
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Mapping, Optional, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Backend detection: prefer CuPy (GPU), fall back to SciPy (CPU)
# ---------------------------------------------------------------------------

_USE_CUPY = False
try:
    import cupy as cp
    import cupyx.scipy.sparse as cusp
    import cupyx.scipy.sparse.linalg as cusp_linalg

    # Verify a GPU is actually available
    cp.cuda.runtime.getDeviceCount()
    _USE_CUPY = True
except Exception:
    cp = None

import scipy.ndimage as ndimage
import scipy.sparse as sp
from scipy.sparse import csgraph as sp_csgraph
import scipy.sparse.linalg as sp_linalg


def _xp():
    """Return the active array module (cupy or numpy)."""
    return cp if _USE_CUPY else np


def backend_name() -> str:
    """Return a human-readable name for the active compute backend."""
    if _USE_CUPY:
        dev = cp.cuda.runtime.getDeviceProperties(cp.cuda.runtime.getDevice())
        name = dev["name"].decode() if isinstance(dev["name"], bytes) else dev["name"]
        return f"CuPy (GPU: {name})"
    return "SciPy (CPU)"


def _build_phase_diff_field(
    data: np.ndarray,
    phase_diffusivities: Mapping[int, float],
) -> np.ndarray:
    """Map integer phase IDs in *data* to non-negative float64 diffusivities."""
    diff = np.zeros(data.shape, dtype=np.float64)
    for pid, val in phase_diffusivities.items():
        d_val = float(val)
        if d_val < 0.0:
            raise ValueError(f"Diffusivity for phase {pid} must be >= 0, got {d_val}")
        if d_val > 0.0:
            diff[data == int(pid)] = d_val
    return diff


# ---------------------------------------------------------------------------
# Volume fraction
# ---------------------------------------------------------------------------

def volume_fraction(data: np.ndarray, phase: int = 0) -> tuple[int, int, float]:
    """Return (phase_count, total_count, fraction) for *phase*."""
    mask = data == phase
    pc = int(np.count_nonzero(mask))
    tc = int(data.size)
    return pc, tc, pc / tc if tc > 0 else 0.0


# ---------------------------------------------------------------------------
# Percolation check (6-connected flood fill)
# ---------------------------------------------------------------------------

def percolation_check(
    data: np.ndarray,
    phase: int = 0,
    direction: int = 0,
    phase_diffusivities: Optional[Mapping[int, float]] = None,
) -> tuple[bool, float, np.ndarray]:
    """Check if conducting cells percolate along NumPy axis *direction* (0=z, 1=y, 2=x).

    Returns (percolates, active_vf, active_mask).
    The active_mask marks cells reachable from BOTH inlet and outlet.
    """
    if phase_diffusivities:
        conducting_mask = np.zeros(data.shape, dtype=bool)
        for pid, val in phase_diffusivities.items():
            if float(val) > 0.0:
                conducting_mask |= data == int(pid)
    else:
        conducting_mask = data == phase

    # Label connected components using 6-connectivity (faces only)
    struct = ndimage.generate_binary_structure(3, 1)
    labels, num_features = ndimage.label(conducting_mask, structure=struct)

    if num_features == 0:
        return False, 0.0, np.zeros_like(data, dtype=np.int32)

    inlet_slice = [slice(None)] * 3
    inlet_slice[direction] = 0
    outlet_slice = [slice(None)] * 3
    outlet_slice[direction] = data.shape[direction] - 1

    inlet_labels = set(labels[tuple(inlet_slice)].ravel()) - {0}
    outlet_labels = set(labels[tuple(outlet_slice)].ravel()) - {0}
    active_labels = inlet_labels & outlet_labels

    if not active_labels:
        return False, 0.0, np.zeros_like(data, dtype=np.int32)

    active_mask = np.isin(labels, list(active_labels)).astype(np.int32)
    active_vf = float(np.count_nonzero(active_mask)) / float(data.size)
    return True, active_vf, active_mask


# ---------------------------------------------------------------------------
# Sparse matrix assembly (7-point stencil, harmonic-mean face coefficients)
# ---------------------------------------------------------------------------

def _build_laplacian(
    active_mask: np.ndarray,
    diff_coeff: np.ndarray,
    direction: int,
    dx: tuple[float, float, float],
    vlo: float = 0.0,
    vhi: float = 1.0,
    bc_inlet_outlet: str = "DirichletExternal",
):
    """Assemble the sparse linear system Ax = b for steady-state flow-through diffusion.

    Parameters
    ----------
    active_mask : (Nz, Ny, Nx) int32 — 1 for active cells, 0 for inactive
    diff_coeff  : (Nz, Ny, Nx) float  — diffusion coefficient per cell
    direction   : NumPy axis index (0=z, 1=y, 2=x)
    dx          : grid spacing (dz, dy, dx) matching array axis order
    vlo, vhi    : Dirichlet BC values at inlet/outlet
    bc_inlet_outlet : 'DirichletExternal' | 'DirichletHalfCellFace' | 'DirichletCellCenter'
    """
    shape = active_mask.shape  # (Nz, Ny, Nx)
    N = int(np.prod(shape))

    mask_flat = active_mask.ravel()
    diff_flat = diff_coeff.ravel()

    strides = [shape[1] * shape[2], shape[2], 1]
    dxinv2 = [1.0 / (dx[d] * dx[d]) for d in range(3)]

    d_max = float(np.max(diff_flat)) if N > 0 else 1.0
    d_scale = d_max if d_max > 0.0 else 1.0
    pin_diag = d_scale * max(dxinv2)

    neighbors = []
    for axis in range(3):
        neighbors.append((axis, -1, -strides[axis]))
        neighbors.append((axis, +1, +strides[axis]))

    rows = []
    cols = []
    vals = []
    rhs = np.zeros(N, dtype=np.float64)

    indices = np.arange(N)
    i3d = np.unravel_index(indices, shape)
    is_active = mask_flat == 1

    is_inlet = np.zeros(N, dtype=bool)
    is_outlet = np.zeros(N, dtype=bool)
    is_inlet[is_active] = i3d[direction][is_active] == 0
    is_outlet[is_active] = i3d[direction][is_active] == shape[direction] - 1

    cell_center_bc = bc_inlet_outlet == "DirichletCellCenter"
    is_pinned_bnd = (is_inlet | is_outlet) if cell_center_bc else np.zeros(N, dtype=bool)
    pinned_val = np.zeros(N, dtype=np.float64)
    if cell_center_bc:
        pinned_val[is_inlet] = vlo
        pinned_val[is_outlet] = vhi

    # Inactive cells: scale-matched diagonal pin, rhs = 0
    inactive_idx = indices[~is_active]
    rows.append(inactive_idx)
    cols.append(inactive_idx)
    vals.append(np.full(len(inactive_idx), pin_diag, dtype=np.float64))

    if cell_center_bc and np.any(is_pinned_bnd):
        bnd_idx = indices[is_pinned_bnd]
        rows.append(bnd_idx)
        cols.append(bnd_idx)
        vals.append(np.full(len(bnd_idx), pin_diag, dtype=np.float64))
        rhs[bnd_idx] = pin_diag * pinned_val[bnd_idx]

    free_active_mask = is_active & (~is_pinned_bnd)
    active_idx = indices[free_active_mask]
    if len(active_idx) > 0:
        D_center = diff_flat[active_idx]
        diag = np.zeros_like(D_center, dtype=np.float64)
        if not cell_center_bc:
            for boundary, value in ((is_inlet, vlo), (is_outlet, vhi)):
                weight = 2.0 * diff_flat[boundary] * dxinv2[direction]
                diag[boundary[active_idx]] += weight
                rhs[boundary] += weight * value

        for axis, delta, stride in neighbors:
            nbr_idx = active_idx + stride
            coord = i3d[axis][active_idx] + delta

            in_bounds = (coord >= 0) & (coord < shape[axis])
            valid_nbr = nbr_idx[in_bounds]

            nbr_active = np.zeros(len(active_idx), dtype=bool)
            nbr_active[in_bounds] = mask_flat[valid_nbr] == 1

            coupled = nbr_active
            coupled_idx = active_idx[coupled]
            coupled_nbr = active_idx[coupled] + stride
            D_c = D_center[coupled]
            D_n = diff_flat[coupled_nbr]

            denom = D_c + D_n
            D_face = np.where(denom > 0.0, 2.0 * D_c * D_n / denom, 0.0)
            coeff = -D_face * dxinv2[axis]

            diag[coupled] -= coeff
            if cell_center_bc:
                nbr_is_pinned = is_pinned_bnd[coupled_nbr]
                if np.any(nbr_is_pinned):
                    np.add.at(
                        rhs,
                        coupled_idx[nbr_is_pinned],
                        -coeff[nbr_is_pinned] * pinned_val[coupled_nbr[nbr_is_pinned]],
                    )
                free_pair = ~nbr_is_pinned
                rows.append(coupled_idx[free_pair])
                cols.append(coupled_nbr[free_pair])
                vals.append(coeff[free_pair])
            else:
                rows.append(coupled_idx)
                cols.append(coupled_nbr)
                vals.append(coeff)

        rows.append(active_idx)
        cols.append(active_idx)
        vals.append(diag)

    all_rows = np.concatenate(rows)
    all_cols = np.concatenate(cols)
    all_vals = np.concatenate(vals)

    A = sp.coo_matrix((all_vals, (all_rows, all_cols)), shape=(N, N)).tocsr()
    return A, rhs


# ---------------------------------------------------------------------------
# Flux computation
# ---------------------------------------------------------------------------

def _compute_flux(
    solution: np.ndarray,
    active_mask: np.ndarray,
    diff_coeff: np.ndarray,
    direction: int,
    dx: tuple[float, float, float],
    bc_inlet_outlet: str = "DirichletExternal",
) -> tuple[float, float, float]:
    """Compute inlet flux, outlet flux, and D_eff from the solved potential."""
    shape = active_mask.shape  # (Nz, Ny, Nx)
    sol = solution.reshape(shape)

    perp_axes = [a for a in range(3) if a != direction]
    cross_area = dx[perp_axes[0]] * dx[perp_axes[1]]
    L = shape[direction] * dx[direction]

    n_planes = shape[direction] - 1
    plane_fluxes = np.zeros(n_planes, dtype=np.float64)

    for p in range(n_planes):
        left_sl = [slice(None)] * 3
        left_sl[direction] = p
        right_sl = [slice(None)] * 3
        right_sl[direction] = p + 1

        left_sl_t = tuple(left_sl)
        right_sl_t = tuple(right_sl)

        mask_l = active_mask[left_sl_t]
        mask_r = active_mask[right_sl_t]
        both_active = (mask_l == 1) & (mask_r == 1)
        if not np.any(both_active):
            continue

        D_l = diff_coeff[left_sl_t][both_active]
        D_r = diff_coeff[right_sl_t][both_active]
        denom = D_l + D_r
        D_face = np.where(denom > 0.0, 2.0 * D_l * D_r / denom, 0.0)

        grad = (sol[right_sl_t][both_active] - sol[left_sl_t][both_active]) / dx[direction]
        plane_fluxes[p] = np.sum(-D_face * grad * cross_area)

    if bc_inlet_outlet == "DirichletCellCenter" and n_planes > 0:
        flux_in = float(plane_fluxes[0])
        flux_out = float(plane_fluxes[-1])
    else:
        conductance = 2.0 * active_mask * diff_coeff * cross_area / dx[direction]
        flux_in = -float(np.sum(np.take(conductance * sol, 0, axis=direction)))
        flux_out = -float(np.sum(np.take(conductance * (1.0 - sol), -1, axis=direction)))

    if n_planes > 0:
        avg_flux = float(np.mean(np.abs(plane_fluxes)))
    else:
        avg_flux = 0.5 * (abs(flux_in) + abs(flux_out))

    total_cross_area = 1.0
    for a in perp_axes:
        total_cross_area *= shape[a] * dx[a]

    vlo, vhi = 0.0, 1.0
    grad_imposed = abs(vhi - vlo) / L

    if total_cross_area * grad_imposed > 0.0:
        D_eff = avg_flux / (total_cross_area * grad_imposed)
    else:
        D_eff = 0.0

    return float(flux_in), float(flux_out), float(D_eff)


def _compute_cell_flux_field(
    solution: np.ndarray,
    active_mask: np.ndarray,
    diff_coeff: np.ndarray,
    direction: int,
    dx: tuple[float, float, float],
    vlo: float = 0.0,
    vhi: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute cell-centred 3-D flux vector (Jz, Jy, Jx) and magnitude |J| on active voxels."""
    shape = active_mask.shape  # (Nz, Ny, Nx)
    sol = solution.reshape(shape)
    act = active_mask == 1
    flux_zyx = np.zeros(shape + (3,), dtype=np.float64)

    for ax in range(3):
        h_ax = float(dx[ax])
        n_ax = shape[ax]
        j_minus = np.zeros(shape, dtype=np.float64)
        j_plus = np.zeros(shape, dtype=np.float64)

        if n_ax > 1:
            lo_sl = [slice(None)] * 3
            hi_sl = [slice(None)] * 3
            lo_sl[ax] = slice(0, n_ax - 1)
            hi_sl[ax] = slice(1, n_ax)
            lo_t = tuple(lo_sl)
            hi_t = tuple(hi_sl)

            both = act[lo_t] & act[hi_t]
            d_lo = diff_coeff[lo_t]
            d_hi = diff_coeff[hi_t]
            denom = np.where(both & ((d_lo + d_hi) > 0.0), d_lo + d_hi, 1.0)
            d_face = np.where(both & ((d_lo + d_hi) > 0.0), 2.0 * d_lo * d_hi / denom, 0.0)
            j_int = np.where(both, -d_face * (sol[hi_t] - sol[lo_t]) / h_ax, 0.0)

            j_plus[lo_t] = j_int
            j_minus[hi_t] = j_int

        if ax == direction:
            b0_sl = [slice(None)] * 3
            b0_sl[ax] = 0
            b0_t = tuple(b0_sl)
            j_minus[b0_t] = np.where(
                act[b0_t], -2.0 * diff_coeff[b0_t] * (sol[b0_t] - vlo) / h_ax, 0.0
            )

            b1_sl = [slice(None)] * 3
            b1_sl[ax] = n_ax - 1
            b1_t = tuple(b1_sl)
            j_plus[b1_t] = np.where(
                act[b1_t], -2.0 * diff_coeff[b1_t] * (vhi - sol[b1_t]) / h_ax, 0.0
            )

        flux_zyx[..., ax] = np.where(act, 0.5 * (j_minus + j_plus), 0.0)

    flux_mag = np.linalg.norm(flux_zyx, axis=-1)
    return flux_zyx, flux_mag


def _solve_spd_cg(
    A_sp: sp.csr_matrix,
    rhs: np.ndarray,
    x0: np.ndarray,
    tol: float,
    maxiter: int,
) -> tuple[np.ndarray, bool, int, float]:
    """Solve SPD system A_sp x = rhs via Jacobi-preconditioned CG."""
    rhs_norm = float(np.linalg.norm(rhs))
    if rhs_norm == 0.0:
        return np.zeros_like(rhs), True, 0, 0.0

    if _USE_CUPY:
        A_gpu = cusp.csr_matrix(A_sp)
        rhs_gpu = cp.asarray(rhs)
        x0_gpu = cp.asarray(x0)
        diag_gpu = A_gpu.diagonal()
        inv_diag_gpu = cp.where(cp.abs(diag_gpu) > 0.0, 1.0 / diag_gpu, 1.0)
        M_gpu = cusp.diags(inv_diag_gpu)
        try:
            solution_gpu, info = cusp_linalg.cg(
                A_gpu, rhs_gpu, x0=x0_gpu, M=M_gpu, rtol=tol, maxiter=maxiter
            )
        except TypeError:
            solution_gpu, info = cusp_linalg.cg(
                A_gpu, rhs_gpu, x0=x0_gpu, M=M_gpu, tol=tol, maxiter=maxiter
            )
        solution = cp.asnumpy(solution_gpu)
        converged = info == 0
        iterations = maxiter if not converged else -1
        res = cp.asnumpy(rhs_gpu - A_gpu @ solution_gpu)
        residual_norm = float(np.linalg.norm(res) / max(rhs_norm, 1e-300))
        return solution, converged, iterations, residual_norm

    diag = A_sp.diagonal()
    inv_diag = np.where(np.abs(diag) > 0.0, 1.0 / diag, 1.0)
    M = sp.diags(inv_diag)

    iter_count = [0]

    def _callback(_xk):
        iter_count[0] += 1

    try:
        solution, info = sp_linalg.cg(
            A_sp, rhs, x0=x0, M=M, rtol=tol, atol=0.0, maxiter=maxiter, callback=_callback
        )
    except TypeError:
        solution, info = sp_linalg.cg(
            A_sp, rhs, x0=x0, M=M, tol=tol, maxiter=maxiter, callback=_callback
        )
    converged = info == 0
    iterations = iter_count[0]
    res = rhs - A_sp @ solution
    residual_norm = float(np.linalg.norm(res) / max(rhs_norm, 1e-300))
    return solution, converged, iterations, residual_norm


# ---------------------------------------------------------------------------
# Main tortuosity solver entry point
# ---------------------------------------------------------------------------

def solve_tortuosity(
    data: np.ndarray,
    phase: int = 0,
    direction: int = 0,
    tol: float = 1e-9,
    maxiter: int = 2000,
    voxel_size: tuple[float, float, float] = (1.0, 1.0, 1.0),
    phase_diffusivities: Optional[Mapping[int, float]] = None,
    return_field: bool = True,
    return_flux: bool = False,
    bc_inlet_outlet: str = "DirichletExternal",
) -> dict:
    """Compute tortuosity and effective diffusivity along NumPy axis *direction* (0=z, 1=y, 2=x)."""
    data = np.ascontiguousarray(data, dtype=np.int32)
    if data.ndim != 3:
        raise ValueError(f"Expected 3-D array, got shape {data.shape}")

    dx = (float(voxel_size[0]), float(voxel_size[1]), float(voxel_size[2]))
    if any(h <= 0.0 for h in dx):
        raise ValueError(f"voxel_size components must all be > 0, got {dx}")

    shape = data.shape  # (Nz, Ny, Nx)

    percolates, active_vf, active_mask = percolation_check(
        data, phase, direction, phase_diffusivities=phase_diffusivities
    )
    if not percolates:
        from .exceptions import PercolationError

        dir_names = {0: "z", 1: "y", 2: "x"}
        if phase_diffusivities:
            raise PercolationError(
                f"Conducting phases do not percolate in the {dir_names[direction]} direction. "
                f"The solver cannot converge when conducting phases are "
                f"disconnected between the inlet and outlet faces."
            )
        raise PercolationError(
            f"Phase {phase} does not percolate in the {dir_names[direction]} direction. "
            f"The solver cannot converge when the conducting phase is "
            f"disconnected between the inlet and outlet faces."
        )

    if phase_diffusivities:
        raw_diff = _build_phase_diff_field(data, phase_diffusivities)
        diff_coeff = np.where(active_mask == 1, raw_diff, 0.0)
    else:
        diff_coeff = np.where(active_mask == 1, 1.0, 0.0)

    A_sp, rhs = _build_laplacian(
        active_mask, diff_coeff, direction, dx, bc_inlet_outlet=bc_inlet_outlet
    )

    coords = (np.arange(shape[direction], dtype=np.float64) + 0.5) / max(shape[direction], 1)
    bcast_shape = [1, 1, 1]
    bcast_shape[direction] = shape[direction]
    tile_shape = list(shape)
    tile_shape[direction] = 1
    x0 = np.tile(coords.reshape(bcast_shape), tile_shape).ravel()
    x0[active_mask.ravel() == 0] = 0.0

    solution, converged, iterations, residual_norm = _solve_spd_cg(
        A_sp, rhs, x0, tol=tol, maxiter=maxiter
    )

    flux_in, flux_out, D_eff = _compute_flux(
        solution, active_mask, diff_coeff, direction, dx, bc_inlet_outlet=bc_inlet_outlet
    )

    d_scale = float(np.max(diff_coeff))
    d_ref = float(max(phase_diffusivities.values())) if phase_diffusivities else 1.0
    if d_ref <= 0.0:
        d_ref = 1.0
    if D_eff > 1e-15 * max(d_scale, 1e-300):
        tau = (active_vf * d_ref) / D_eff
    else:
        tau = float("inf")

    solution_field = solution.reshape(shape).copy() if return_field else None
    flux_field_arr: Optional[np.ndarray] = None
    flux_mag_arr: Optional[np.ndarray] = None
    if return_flux:
        flux_field_arr, flux_mag_arr = _compute_cell_flux_field(
            solution, active_mask, diff_coeff, direction, dx
        )

    return {
        "tortuosity": tau,
        "effective_diffusivity": D_eff,
        "solver_converged": converged,
        "iterations": iterations,
        "residual_norm": residual_norm,
        "flux_in": flux_in,
        "flux_out": flux_out,
        "active_volume_fraction": active_vf,
        "solution_field": solution_field,
        "flux_field": flux_field_arr,
        "flux_magnitude": flux_mag_arr,
        "backend": backend_name(),
    }


# ---------------------------------------------------------------------------
# Periodic homogenization 3x3 D_eff tensor solver
# ---------------------------------------------------------------------------

def _build_cell_problem_operator(
    active_mask: np.ndarray,
    diff_coeff: np.ndarray,
    voxel_size: tuple[float, float, float],
) -> tuple[sp.csr_matrix, list[np.ndarray], np.ndarray]:
    """Assemble the SPD conservative finite-volume periodic cell-problem matrix.

    Solves ``-div(D (e_k + grad chi_k)) = 0`` on the periodic 3-torus with
    harmonic-mean face conductances ``D_{i+1/2}`` between active neighbours and
    zero-flux insulating faces wherever either side has ``D == 0``.
    """
    shape = active_mask.shape  # (Nz, Ny, Nx)
    N = int(np.prod(shape))
    idx_grid = np.arange(N, dtype=np.int64).reshape(shape)

    is_active_3d = active_mask == 1
    active_idx = idx_grid[is_active_3d]
    inactive_idx = idx_grid[~is_active_3d]

    d_max = float(np.max(diff_coeff)) if N > 0 else 1.0
    d_scale = d_max if d_max > 0.0 else 1.0
    inv_h2_sum = sum(1.0 / (h * h) for h in voxel_size)
    pin_scale = d_scale * inv_h2_sum

    # Precompute +d face harmonic diffusivities D_{i+1/2}^{(d)} for d_xyz = 0(X), 1(Y), 2(Z)
    d_face_plus: list[np.ndarray] = []
    for d_xyz in range(3):
        ax = 2 - d_xyz
        d_nbr = np.roll(diff_coeff, -1, axis=ax)
        both = is_active_3d & np.roll(is_active_3d, -1, axis=ax)
        denom = np.where(both, diff_coeff + d_nbr, 1.0)
        d_face_plus.append(np.where(both, 2.0 * diff_coeff * d_nbr / denom, 0.0))

    pin_indices = np.empty(0, dtype=np.int64)

    if len(active_idx) > 0:
        off_rows_list: list[np.ndarray] = []
        off_cols_list: list[np.ndarray] = []
        off_vals_list: list[np.ndarray] = []
        diag = np.zeros(N, dtype=np.float64)

        for d_xyz in range(3):
            ax = 2 - d_xyz
            inv_h2 = 1.0 / (voxel_size[ax] * voxel_size[ax])
            dp = d_face_plus[d_xyz]
            dm = np.roll(dp, 1, axis=ax)
            p_idx = np.roll(idx_grid, -1, axis=ax)
            m_idx = np.roll(idx_grid, 1, axis=ax)

            has_p = dp > 0.0
            if np.any(has_p):
                off_rows_list.append(idx_grid[has_p])
                off_cols_list.append(p_idx[has_p])
                off_vals_list.append(-dp[has_p] * inv_h2)

            has_m = dm > 0.0
            if np.any(has_m):
                off_rows_list.append(idx_grid[has_m])
                off_cols_list.append(m_idx[has_m])
                off_vals_list.append(-dm[has_m] * inv_h2)

            diag += ((dp + dm) * inv_h2).ravel()

        if len(off_rows_list) > 0:
            off_r = np.concatenate(off_rows_list)
            off_c = np.concatenate(off_cols_list)
            off_v = np.concatenate(off_vals_list)

            # Symmetrically pin the first active cell of EVERY periodic connected
            # component to chi = 0 so every component is strictly SPD with zero
            # artificial diagonal perturbation.
            adj = sp.coo_matrix(
                (np.ones(len(off_r), dtype=np.int8), (off_r, off_c)), shape=(N, N)
            )
            _, comp_labels = sp_csgraph.connected_components(adj, directed=False)
            _, first_pos = np.unique(comp_labels[active_idx], return_index=True)
            pin_indices = active_idx[first_pos]

            is_pinned = np.zeros(N, dtype=bool)
            is_pinned[pin_indices] = True
            keep = (~is_pinned[off_r]) & (~is_pinned[off_c])

            diag_vals = diag.copy()
            diag_vals[inactive_idx] = pin_scale
            diag_vals[pin_indices] = pin_scale

            all_rows = np.concatenate([np.arange(N, dtype=np.int64), off_r[keep]])
            all_cols = np.concatenate([np.arange(N, dtype=np.int64), off_c[keep]])
            all_vals = np.concatenate([diag_vals, off_v[keep]])
        else:
            # All active cells are isolated singletons with no conducting faces
            pin_indices = active_idx
            all_rows = np.arange(N, dtype=np.int64)
            all_cols = np.arange(N, dtype=np.int64)
            all_vals = np.full(N, pin_scale, dtype=np.float64)
    else:
        all_rows = inactive_idx
        all_cols = inactive_idx
        all_vals = np.full(len(inactive_idx), pin_scale, dtype=np.float64)

    A = sp.coo_matrix((all_vals, (all_rows, all_cols)), shape=(N, N)).tocsr()
    return A, d_face_plus, pin_indices


def solve_effective_diffusivity(
    data: np.ndarray,
    phase: int = 1,
    voxel_size: tuple[float, float, float] = (1.0, 1.0, 1.0),
    phase_diffusivities: Optional[Mapping[int, float]] = None,
    tol: float = 1e-9,
    maxiter: int = 2000,
    return_chi: bool = False,
) -> dict:
    """Solve the 3 periodic cell problems and return the 3x3 D_eff tensor in (X, Y, Z) order."""
    data = np.ascontiguousarray(data, dtype=np.int32)
    if data.ndim != 3:
        raise ValueError(f"Expected 3-D array, got shape {data.shape}")

    vz = (float(voxel_size[0]), float(voxel_size[1]), float(voxel_size[2]))
    if any(h <= 0.0 for h in vz):
        raise ValueError(f"voxel_size components must all be > 0, got {vz}")

    shape = data.shape
    N = int(data.size)

    if phase_diffusivities:
        diff_coeff = _build_phase_diff_field(data, phase_diffusivities)
        active_mask = (diff_coeff > 0.0).astype(np.int32)
    else:
        active_mask = (data == phase).astype(np.int32)
        diff_coeff = active_mask.astype(np.float64)

    active_count = int(np.count_nonzero(active_mask))
    active_vf = float(active_count) / float(N) if N > 0 else 0.0

    if active_count == 0:
        out = {
            "tensor": np.zeros((3, 3), dtype=np.float64),
            "active_volume_fraction": 0.0,
            "converged": True,
            "iterations": (0, 0, 0),
            "residuals": (0.0, 0.0, 0.0),
        }
        if return_chi:
            zeros = np.zeros(shape, dtype=np.float64)
            out["chi"] = {"x": zeros.copy(), "y": zeros.copy(), "z": zeros.copy()}
        return out

    A_sp, d_face_plus, pin_indices = _build_cell_problem_operator(active_mask, diff_coeff, vz)

    chi_fields: list[np.ndarray] = []
    dir_iters: list[int] = []
    dir_res: list[float] = []
    all_converged = True
    x0_zero = np.zeros(N, dtype=np.float64)

    for dir_k_xyz in range(3):
        ax_k = 2 - dir_k_xyz
        dp_k = d_face_plus[dir_k_xyz]
        dm_k = np.roll(dp_k, 1, axis=ax_k)
        rhs = ((dp_k - dm_k) / vz[ax_k]).ravel()
        if len(pin_indices) > 0:
            rhs[pin_indices] = 0.0

        rhs_norm = float(np.linalg.norm(rhs))
        if rhs_norm == 0.0:
            chi_fields.append(np.zeros(shape, dtype=np.float64))
            dir_iters.append(0)
            dir_res.append(0.0)
            continue

        sol, conv, iters, res_norm = _solve_spd_cg(
            A_sp, rhs, x0_zero, tol=tol, maxiter=maxiter
        )
        conv = conv or res_norm <= tol * 10.0
        all_converged = all_converged and conv
        chi_fields.append(sol.reshape(shape))
        dir_iters.append(iters)
        dir_res.append(res_norm)

    tensor = np.full((3, 3), np.nan, dtype=np.float64)
    if all_converged and N > 0:
        for r in range(3):
            ax_r = 2 - r
            h_r = vz[ax_r]
            dp_r = d_face_plus[r]
            for c in range(3):
                chi_c = chi_fields[c]
                dchi_face = (np.roll(chi_c, -1, axis=ax_r) - chi_c) / h_r
                delta_rc = 1.0 if r == c else 0.0
                tensor[r, c] = float(np.sum(dp_r * (delta_rc + dchi_face))) / float(N)

    out = {
        "tensor": tensor,
        "active_volume_fraction": active_vf,
        "converged": all_converged,
        "iterations": (dir_iters[0], dir_iters[1], dir_iters[2]),
        "residuals": (dir_res[0], dir_res[1], dir_res[2]),
    }
    if return_chi:
        out["chi"] = {
            "x": chi_fields[0].copy(),
            "y": chi_fields[1].copy(),
            "z": chi_fields[2].copy(),
        }
    return out


# ---------------------------------------------------------------------------
# Microstructural metrics (pure-Python parity with C++ SpecificSurfaceArea,
# ConnectedComponents, ParticleSizeDistribution, ThroughThicknessProfile, REV)
# ---------------------------------------------------------------------------

def specific_surface_area(
    data: np.ndarray,
    phase_a: int = 0,
    phase_b: int = 1,
    voxel_size: tuple[float, float, float] = (1.0, 1.0, 1.0),
    boundary_padding: int = 0,
    active_mask: Optional[np.ndarray] = None,
    active_phase: Optional[int] = None,
) -> dict:
    """Compute interface face counts and specific surface area between *phase_a* and *phase_b*."""
    data = np.ascontiguousarray(data, dtype=np.int32)
    if data.ndim != 3:
        raise ValueError(f"Expected 3-D array, got shape {data.shape}")
    if boundary_padding < 0:
        raise ValueError(f"boundary_padding must be >= 0, got {boundary_padding}")

    dz, dy, dx = float(voxel_size[0]), float(voxel_size[1]), float(voxel_size[2])
    if dz <= 0.0 or dy <= 0.0 or dx <= 0.0:
        raise ValueError(f"voxel_size components must all be > 0, got {voxel_size}")

    eff_act_phase = int(phase_a) if active_phase is None else int(active_phase)
    if active_mask is not None and eff_act_phase not in (int(phase_a), int(phase_b)):
        raise ValueError(
            f"active_phase must equal phase_a ({phase_a}) or phase_b ({phase_b}), got {eff_act_phase}"
        )

    if boundary_padding > 0:
        p = int(boundary_padding)
        if any(s <= 2 * p for s in data.shape):
            raise ValueError(
                f"boundary_padding={p} is too large for array of shape {data.shape}"
            )
        sub = data[p:-p, p:-p, p:-p]
        sub_act = active_mask[p:-p, p:-p, p:-p] if active_mask is not None else None
    else:
        sub = data
        sub_act = active_mask

    total_count = int(sub.size)

    def _count_axis(
        a: np.ndarray,
        b: np.ndarray,
        act_a: Optional[np.ndarray],
        act_b: Optional[np.ndarray],
    ) -> int:
        if act_a is None or act_b is None:
            return int(
                np.count_nonzero(
                    ((a == phase_a) & (b == phase_b)) | ((a == phase_b) & (b == phase_a))
                )
            )
        cond_ab = (a == phase_a) & (b == phase_b) & (
            (act_a != 0) if eff_act_phase == phase_a else (act_b != 0)
        )
        cond_ba = (a == phase_b) & (b == phase_a) & (
            (act_a != 0) if eff_act_phase == phase_b else (act_b != 0)
        )
        return int(np.count_nonzero(cond_ab | cond_ba))

    fx = (
        _count_axis(
            sub[:, :, :-1],
            sub[:, :, 1:],
            sub_act[:, :, :-1] if sub_act is not None else None,
            sub_act[:, :, 1:] if sub_act is not None else None,
        )
        if sub.shape[2] > 1
        else 0
    )
    fy = (
        _count_axis(
            sub[:, :-1, :],
            sub[:, 1:, :],
            sub_act[:, :-1, :] if sub_act is not None else None,
            sub_act[:, 1:, :] if sub_act is not None else None,
        )
        if sub.shape[1] > 1
        else 0
    )
    fz = (
        _count_axis(
            sub[:-1, :, :],
            sub[1:, :, :],
            sub_act[:-1, :, :] if sub_act is not None else None,
            sub_act[1:, :, :] if sub_act is not None else None,
        )
        if sub.shape[0] > 1
        else 0
    )
    face_count = fx + fy + fz

    if total_count > 0:
        ssa_voxel = float(face_count) / float(total_count)
        ssa_physical = (fx / dx + fy / dy + fz / dz) / float(total_count)
    else:
        ssa_voxel = 0.0
        ssa_physical = 0.0

    return {
        "face_count": face_count,
        "face_counts_xyz": (fx, fy, fz),
        "total_count": total_count,
        "ssa_voxel": ssa_voxel,
        "ssa_voxel_corrected": (2.0 / 3.0) * ssa_voxel,
        "ssa": ssa_physical,
        "ssa_corrected": (2.0 / 3.0) * ssa_physical,
    }


def connected_components(
    data: np.ndarray,
    phase: int = 1,
    return_labels: bool = False,
) -> tuple[int, np.ndarray, Optional[np.ndarray]]:
    """Label 6-connected components of *phase* and return (num_components, volumes, labels)."""
    data = np.ascontiguousarray(data, dtype=np.int32)
    if data.ndim != 3:
        raise ValueError(f"Expected 3-D array, got shape {data.shape}")

    struct = ndimage.generate_binary_structure(3, 1)
    labels, num_comp = ndimage.label(data == phase, structure=struct)
    if num_comp > 0:
        volumes = np.bincount(labels.ravel())[1 : num_comp + 1].astype(np.int64)
    else:
        volumes = np.zeros(0, dtype=np.int64)
    label_arr = labels.astype(np.int32) if return_labels else None
    return int(num_comp), volumes, label_arr


def particle_size_distribution(
    data: np.ndarray,
    phase: int = 1,
    voxel_size: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> dict:
    """Compute equivalent-sphere radii R = (3V / (4*pi))^(1/3) for 6-connected components."""
    dz, dy, dx = float(voxel_size[0]), float(voxel_size[1]), float(voxel_size[2])
    if dz <= 0.0 or dy <= 0.0 or dx <= 0.0:
        raise ValueError(f"voxel_size components must all be > 0, got {voxel_size}")

    num_particles, volumes_vox, _ = connected_components(data, phase=phase, return_labels=False)
    cell_vol = dz * dy * dx
    length_scale = cell_vol ** (1.0 / 3.0)

    if num_particles > 0:
        radii_vox = ((3.0 * volumes_vox.astype(np.float64)) / (4.0 * np.pi)) ** (1.0 / 3.0)
        radii_phys = radii_vox * length_scale
        mean_radius_vox = float(np.mean(radii_vox))
        mean_radius_phys = float(np.mean(radii_phys))
    else:
        radii_vox = np.zeros(0, dtype=np.float64)
        radii_phys = np.zeros(0, dtype=np.float64)
        mean_radius_vox = 0.0
        mean_radius_phys = 0.0

    return {
        "num_particles": num_particles,
        "volumes_voxels": volumes_vox,
        "volumes": volumes_vox.astype(np.float64) * cell_vol,
        "radii_voxels": radii_vox,
        "radii": radii_phys,
        "mean_radius_voxels": mean_radius_vox,
        "mean_radius": mean_radius_phys,
    }


def through_thickness_profile(
    data: np.ndarray,
    phase: int = 1,
    direction_xyz: int = 0,
    voxel_size: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-slice volume fraction profile along *direction_xyz* (0=X, 1=Y, 2=Z)."""
    data = np.ascontiguousarray(data, dtype=np.int32)
    if data.ndim != 3:
        raise ValueError(f"Expected 3-D array, got shape {data.shape}")

    ax = 2 - direction_xyz
    perp_axes = tuple(a for a in range(3) if a != ax)
    profile = np.mean(data == phase, axis=perp_axes, dtype=np.float64)
    h = float(voxel_size[ax])
    positions = (np.arange(data.shape[ax], dtype=np.float64) + 0.5) * h
    return profile, positions


def rev_study(
    data: np.ndarray,
    sizes: Sequence[int],
    num_samples: int = 3,
    phase: int = 1,
    voxel_size: tuple[float, float, float] = (1.0, 1.0, 1.0),
    csv_path: Optional[str] = None,
    seed: int = 42,
    resume: bool = False,
) -> list[dict]:
    """Run an REV convergence study in pure Python and optionally write CSV matching REVStudy.cpp."""
    data = np.ascontiguousarray(data, dtype=np.int32)
    if data.ndim != 3:
        raise ValueError(f"Expected 3-D array, got shape {data.shape}")

    nz, ny, nx = data.shape
    rng = np.random.default_rng(seed)
    records: list[dict] = []
    cached_by_key: dict[tuple[int, int], dict] = {}

    if csv_path is not None:
        out_path = Path(csv_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if resume and out_path.is_file():
            with open(out_path, "r", newline="") as f_in:
                reader = csv.DictReader(f_in)
                for row in reader:
                    try:
                        s_no = int(row["SampleNo"])
                        t_sz = int(row["REV_Size_Target"])
                        dxx = float(row["D_xx"])
                        dyy = float(row["D_yy"])
                        dzz = float(row["D_zz"])
                        dxy = float(row["D_xy"])
                        dxz = float(row["D_xz"])
                        dyz = float(row["D_yz"])
                        D_mat = np.array(
                            [[dxx, dxy, dxz], [dxy, dyy, dyz], [dxz, dyz, dzz]],
                            dtype=np.float64,
                        )
                        cached_by_key[(s_no, t_sz)] = {
                            "sample": s_no,
                            "seed_xyz": (
                                int(row["SeedX"]),
                                int(row["SeedY"]),
                                int(row["SeedZ"]),
                            ),
                            "target_size": t_sz,
                            "actual_size_xyz": (
                                int(row["ActualSizeX"]),
                                int(row["ActualSizeY"]),
                                int(row["ActualSizeZ"]),
                            ),
                            "D_xx": dxx,
                            "D_yy": dyy,
                            "D_zz": dzz,
                            "D_xy": dxy,
                            "D_xz": dxz,
                            "D_yz": dyz,
                            "tensor": D_mat,
                        }
                    except (KeyError, ValueError):
                        continue
    else:
        out_path = None

    for target in sizes:
        t = int(target)
        if t <= 0:
            continue
        act_x = min(t, nx)
        act_y = min(t, ny)
        act_z = min(t, nz)
        for s_idx in range(1, int(num_samples) + 1):
            sx = int(rng.integers(0, nx - act_x + 1)) if nx > act_x else 0
            sy = int(rng.integers(0, ny - act_y + 1)) if ny > act_y else 0
            sz = int(rng.integers(0, nz - act_z + 1)) if nz > act_z else 0
            cached = cached_by_key.get((s_idx, t))
            if cached is not None:
                records.append(cached)
                continue
            sub = data[sz : sz + act_z, sy : sy + act_y, sx : sx + act_x]
            eff = solve_effective_diffusivity(sub, phase=phase, voxel_size=voxel_size)
            D = eff["tensor"]
            records.append(
                {
                    "sample": s_idx,
                    "seed_xyz": (sx, sy, sz),
                    "target_size": t,
                    "actual_size_xyz": (act_x, act_y, act_z),
                    "D_xx": float(D[0, 0]),
                    "D_yy": float(D[1, 1]),
                    "D_zz": float(D[2, 2]),
                    "D_xy": float(D[0, 1]),
                    "D_xz": float(D[0, 2]),
                    "D_yz": float(D[1, 2]),
                    "tensor": D.copy(),
                }
            )

    if out_path is not None:
        with open(out_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "SampleNo",
                    "SeedX",
                    "SeedY",
                    "SeedZ",
                    "REV_Size_Target",
                    "ActualSizeX",
                    "ActualSizeY",
                    "ActualSizeZ",
                    "D_xx",
                    "D_yy",
                    "D_zz",
                    "D_xy",
                    "D_xz",
                    "D_yz",
                ]
            )
            for r in records:
                sx, sy, sz = r["seed_xyz"]
                ax_x, ax_y, ax_z = r["actual_size_xyz"]
                writer.writerow(
                    [
                        r["sample"],
                        sx,
                        sy,
                        sz,
                        r["target_size"],
                        ax_x,
                        ax_y,
                        ax_z,
                        f"{r['D_xx']:.8e}",
                        f"{r['D_yy']:.8e}",
                        f"{r['D_zz']:.8e}",
                        f"{r['D_xy']:.8e}",
                        f"{r['D_xz']:.8e}",
                        f"{r['D_yz']:.8e}",
                    ]
                )

    return records


# ---------------------------------------------------------------------------
# Blocking-electrode / reaction-source tortuosity (symmetric-cell EIS / TLM)
# ---------------------------------------------------------------------------


def solve_electrode_tortuosity(
    data: np.ndarray,
    phase: int = 0,
    direction: int = 0,
    inlet_is_lo: bool = True,
    tol: float = 1e-9,
    maxiter: int = 2000,
    voxel_size: tuple[float, float, float] = (1.0, 1.0, 1.0),
    phase_diffusivities: Optional[Mapping[int, float]] = None,
    return_field: bool = True,
    source_mode: str = "pore_volume",
) -> dict:
    """Compute blocking-electrode / reaction-source tortuosity along NumPy axis *direction*.

    Models symmetric-cell EIS / uniform volumetric or interfacial reaction with half-cell
    Dirichlet ``u = 0`` at the open separator face (index ``0`` when ``inlet_is_lo=True``,
    else ``shape[direction] - 1``) and zero-flux Neumann on the blocking collector and
    lateral faces, evaluated over the 6-connected cluster reachable from the separator face.
    """
    data = np.ascontiguousarray(data, dtype=np.int32)
    if data.ndim != 3:
        raise ValueError(f"Expected 3-D array, got shape {data.shape}")

    sm_key = source_mode.strip().lower()
    if sm_key in ("pore_volume", "volume", "volumetric"):
        sm_key = "pore_volume"
    elif sm_key in ("interface_area", "interface", "surface_area", "surface"):
        sm_key = "interface_area"
    else:
        raise ValueError(
            f"source_mode must be 'pore_volume' or 'interface_area', got {source_mode!r}"
        )

    dx = (float(voxel_size[0]), float(voxel_size[1]), float(voxel_size[2]))
    if any(h <= 0.0 for h in dx):
        raise ValueError(f"voxel_size components must all be > 0, got {dx}")

    shape = data.shape  # (Nz, Ny, Nx)
    n_tot = int(data.size)

    if phase_diffusivities:
        raw_diff = _build_phase_diff_field(data, phase_diffusivities)
        conducting_mask = raw_diff > 0.0
    else:
        conducting_mask = data == int(phase)
        raw_diff = conducting_mask.astype(np.float64)

    total_vf = float(np.count_nonzero(conducting_mask)) / float(n_tot) if n_tot > 0 else 0.0

    struct = ndimage.generate_binary_structure(3, 1)
    labels, num_features = ndimage.label(conducting_mask, structure=struct)

    if num_features == 0:
        return {
            "tortuosity": float("inf"),
            "effective_diffusivity": 0.0,
            "open_volume_fraction": 0.0,
            "through_volume_fraction": 0.0,
            "dead_end_volume_fraction": 0.0,
            "total_volume_fraction": total_vf,
            "source_mode": sm_key,
            "solver_converged": True,
            "iterations": 0,
            "residual_norm": 0.0,
            "solution_field": np.zeros(shape, dtype=np.float64) if return_field else None,
            "backend": backend_name(),
        }

    sep_idx = 0 if inlet_is_lo else (shape[direction] - 1)
    cc_idx = (shape[direction] - 1) if inlet_is_lo else 0

    sep_slice = [slice(None)] * 3
    sep_slice[direction] = sep_idx
    cc_slice = [slice(None)] * 3
    cc_slice[direction] = cc_idx

    sep_labels = set(labels[tuple(sep_slice)].ravel()) - {0}
    cc_labels = set(labels[tuple(cc_slice)].ravel()) - {0}
    thru_labels = sep_labels & cc_labels

    if not sep_labels:
        return {
            "tortuosity": float("inf"),
            "effective_diffusivity": 0.0,
            "open_volume_fraction": 0.0,
            "through_volume_fraction": 0.0,
            "dead_end_volume_fraction": 0.0,
            "total_volume_fraction": total_vf,
            "source_mode": sm_key,
            "solver_converged": True,
            "iterations": 0,
            "residual_norm": 0.0,
            "solution_field": np.zeros(shape, dtype=np.float64) if return_field else None,
            "backend": backend_name(),
        }

    open_mask = np.isin(labels, list(sep_labels)).astype(np.int32)
    open_cells = int(np.count_nonzero(open_mask))
    open_vf = float(open_cells) / float(n_tot)
    through_cells = int(np.count_nonzero(np.isin(labels, list(thru_labels)))) if thru_labels else 0
    through_vf = float(through_cells) / float(n_tot)
    dead_end_vf = max(0.0, open_vf - through_vf)

    h_dir = dx[direction]
    h_nd = [dx[ax] / h_dir for ax in range(3)]
    vol_nd = h_nd[0] * h_nd[1] * h_nd[2]
    face_area_nd = [vol_nd / h_nd[ax] for ax in range(3)]
    dxinv2_nd = [(h_dir / dx[ax]) ** 2 for ax in range(3)]
    n_dir = shape[direction]
    src_nd = 1.0 / float(n_dir * n_dir)

    mask_flat = open_mask.ravel()
    cond_flat = conducting_mask.ravel()
    indices = np.arange(n_tot)
    i3d = np.unravel_index(indices, shape)
    is_active = mask_flat == 1
    active_idx = indices[is_active]
    strides = [shape[1] * shape[2], shape[2], 1]

    if sm_key == "pore_volume":
        w_active = np.ones(len(active_idx), dtype=np.float64)
    else:
        w_raw = np.zeros(len(active_idx), dtype=np.float64)
        for axis in range(3):
            for delta, stride in ((-1, -strides[axis]), (+1, +strides[axis])):
                coord = i3d[axis][active_idx] + delta
                in_bounds = (coord >= 0) & (coord < shape[axis])
                valid_nbr = active_idx[in_bounds] + stride
                is_solid_nbr = np.zeros(len(active_idx), dtype=bool)
                is_solid_nbr[in_bounds] = ~cond_flat[valid_nbr]
                w_raw[is_solid_nbr] += face_area_nd[axis]
        sum_w = float(np.sum(w_raw))
        if not (sum_w > 0.0):
            return {
                "tortuosity": float("inf"),
                "effective_diffusivity": 0.0,
                "open_volume_fraction": open_vf,
                "through_volume_fraction": through_vf,
                "dead_end_volume_fraction": dead_end_vf,
                "total_volume_fraction": total_vf,
                "source_mode": sm_key,
                "solver_converged": True,
                "iterations": 0,
                "residual_norm": 0.0,
                "solution_field": np.zeros(shape, dtype=np.float64) if return_field else None,
                "backend": backend_name(),
            }
        w_active = w_raw * (float(open_cells) / sum_w)

    diff_coeff = np.where(open_mask == 1, raw_diff, 0.0)
    d_scale = float(np.max(diff_coeff))
    if d_scale <= 0.0:
        d_scale = 1.0
    diff_nd = (diff_coeff / d_scale).ravel()

    rows = []
    cols = []
    vals = []
    rhs = np.zeros(n_tot, dtype=np.float64)

    inactive_idx = indices[~is_active]
    if len(inactive_idx) > 0:
        rows.append(inactive_idx)
        cols.append(inactive_idx)
        vals.append(np.full(len(inactive_idx), src_nd, dtype=np.float64))

    rhs[active_idx] = src_nd * w_active
    d_center = diff_nd[active_idx]
    diag = np.zeros_like(d_center, dtype=np.float64)

    is_sep = i3d[direction][active_idx] == sep_idx
    if np.any(is_sep):
        diag[is_sep] += 2.0 * d_center[is_sep] * dxinv2_nd[direction]

    for axis in range(3):
        for delta, stride in ((-1, -strides[axis]), (+1, +strides[axis])):
            nbr_idx = active_idx + stride
            coord = i3d[axis][active_idx] + delta
            in_bounds = (coord >= 0) & (coord < shape[axis])
            valid_nbr = nbr_idx[in_bounds]
            nbr_active = np.zeros(len(active_idx), dtype=bool)
            nbr_active[in_bounds] = mask_flat[valid_nbr] == 1

            coupled_idx = active_idx[nbr_active]
            coupled_nbr = coupled_idx + stride
            d_c = d_center[nbr_active]
            d_n = diff_nd[coupled_nbr]
            denom = d_c + d_n
            d_face = np.where(denom > 0.0, 2.0 * d_c * d_n / denom, 0.0)
            coeff = -d_face * dxinv2_nd[axis]

            diag[nbr_active] -= coeff
            rows.append(coupled_idx)
            cols.append(coupled_nbr)
            vals.append(coeff)

    rows.append(active_idx)
    cols.append(active_idx)
    vals.append(diag)

    A_sp = sp.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_tot, n_tot),
    ).tocsr()

    if n_tot <= 4096 and not _USE_CUPY:
        solution = sp_linalg.spsolve(A_sp.tocsc(), rhs)
        r_vec = A_sp @ solution - rhs
        rhs_norm = float(np.linalg.norm(rhs))
        residual_norm = float(np.linalg.norm(r_vec)) / rhs_norm if rhs_norm > 0.0 else 0.0
        converged = residual_norm <= max(1e-6, 100.0 * tol)
        iterations = 1
    else:
        x0 = np.zeros(n_tot, dtype=np.float64)
        solution, converged, iterations, residual_norm = _solve_spd_cg(
            A_sp, rhs, x0, tol=tol, maxiter=maxiter
        )

    mean_u = float(np.sum(w_active * solution[is_active])) / float(open_cells)
    u_1d_disc = (1.0 / 3.0) + (1.0 / (6.0 * float(n_dir * n_dir)))
    d_ref = float(max(phase_diffusivities.values())) if phase_diffusivities else 1.0
    if d_ref <= 0.0:
        d_ref = 1.0

    if mean_u > 0.0 and np.isfinite(mean_u):
        deff = d_scale * open_vf * (u_1d_disc / mean_u)
        tau = (d_ref / d_scale) * (mean_u / u_1d_disc)
    else:
        deff = 0.0
        tau = float("inf")

    return {
        "tortuosity": float(tau),
        "effective_diffusivity": float(deff),
        "open_volume_fraction": open_vf,
        "through_volume_fraction": through_vf,
        "dead_end_volume_fraction": dead_end_vf,
        "total_volume_fraction": total_vf,
        "source_mode": sm_key,
        "solver_converged": bool(converged),
        "iterations": int(iterations),
        "residual_norm": float(residual_norm),
        "solution_field": solution.reshape(shape).copy() if return_field else None,
        "backend": backend_name(),
    }

