"""Optional zero-runtime-dependency PyTorch ``torch.autograd`` bridge for OpenImpala.

Exposes two families of physics-exact differentiable 3-D transport primitives:

1. **Point-estimate variational transport** (:func:`torch_effective_diffusivity`,
   :func:`torch_bulk_tortuosity`, :func:`torch_tortuosity`): wraps
   :func:`openimpala.tortuosity_gradient` using exact discrete self-adjointness of
   the 7-point harmonic-mean finite-volume Dirichlet energy (one PDE solve gives the
   full 3-D gradient).
2. **Certified greyscale transport bounds** (:func:`torch_certified_lower_bound`,
   :func:`torch_certified_bounds`): wraps :func:`openimpala.certify_bounds` using
   Danskin's envelope theorem applied to the certified FISTA / volume-fraction dual
   multipliers, providing subgradients with respect to **both** the greyscale field
   ``u`` (for certified worst-case inverse design maximising ``J^-``) and scalar or
   voxelwise observation uncertainty ``eps`` (for active beamline ROI / dose steering
   minimising ``J^+ - J^-``).

Notes on Execution Model
------------------------
- ``torch`` is imported lazily on function invocation only; importing ``openimpala``
  or ``openimpala.autograd`` never requires PyTorch to be installed.
- Batched inputs ``(B, Nz, Ny, Nx)`` and ``(B, 1, Nz, Ny, Nx)`` iterate serially over
  the batch dimension ``B``.  GPU ``torch.Tensor`` inputs are transferred to contiguous
  CPU ``float64`` host buffers for the AMReX / SciPy solve and gradients are returned on
  the input tensor's original ``device`` and ``dtype``.
"""

from __future__ import annotations

from typing import Any, Optional, Union

import numpy as np

from .facade import VoxelSizeArg, certify_bounds, tortuosity_gradient


def _require_torch() -> Any:
    """Lazily import ``torch`` or raise an actionable ``ImportError``."""
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "openimpala.autograd requires PyTorch. Install it via "
            "`pip install torch` or `pip install 'openimpala[torch]'`."
        ) from exc
    return torch


def _validate_volume_tensor(torch: Any, tensor: Any, name: str) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"Expected a torch.Tensor for {name}, got {type(tensor).__name__}")
    if tensor.ndim not in (3, 4, 5):
        raise ValueError(
            f"Expected 3-D (Nz, Ny, Nx), 4-D (B, Nz, Ny, Nx), or 5-D (B, 1, Nz, Ny, Nx) "
            f"tensor for {name}, got shape {tuple(tensor.shape)}"
        )
    if tensor.ndim == 5 and tensor.shape[1] != 1:
        raise ValueError(
            f"5-D tensor input for {name} must have singleton channel dimension C=1, "
            f"got shape {tuple(tensor.shape)}"
        )


def _tensor_to_batch_zyx(torch: Any, tensor: Any) -> np.ndarray:
    t_cpu = tensor.detach().to(device="cpu", dtype=torch.float64).contiguous()
    if tensor.ndim == 3:
        return t_cpu.numpy()[np.newaxis, ...]
    if tensor.ndim == 4:
        return t_cpu.numpy()
    return t_cpu.squeeze(1).numpy()


def _scale_batch_grad_to_input(
    torch: Any,
    grad_batch_np: np.ndarray,
    grad_output: Any,
    orig_ndim: int,
    target_device: Any,
    target_dtype: Any,
) -> Any:
    g_field = torch.as_tensor(grad_batch_np, device=target_device, dtype=target_dtype)
    g_out = grad_output.to(device=target_device, dtype=target_dtype)
    if orig_ndim == 3:
        return g_out * g_field[0]
    if orig_ndim == 4:
        return g_out.reshape(-1, 1, 1, 1) * g_field
    return g_out.reshape(-1, 1, 1, 1, 1) * g_field.unsqueeze(1)


def _eval_batch_sensitivity(
    theta_np: np.ndarray,
    *,
    quantity: str,
    direction: str,
    d_high: float,
    d_low: float,
    interpolation: str,
    simp_power: float,
    voxel_size: Optional[VoxelSizeArg],
    solver: str,
    inner_tol: float,
    inner_maxiter: int,
    strict_bounds: bool,
    max_grid_size: Union[int, str],
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate scalar values and voxelwise gradients on ``(N_batch, Nz, Ny, Nx)``."""
    b_size = theta_np.shape[0]
    vals = np.empty((b_size,), dtype=np.float64)
    grads = np.empty_like(theta_np, dtype=np.float64)
    for b_idx in range(b_size):
        res = tortuosity_gradient(
            theta_np[b_idx],
            direction=direction,
            d_high=d_high,
            d_low=d_low,
            interpolation=interpolation,
            simp_power=simp_power,
            voxel_size=voxel_size,
            solver=solver,
            inner_tol=inner_tol,
            inner_maxiter=inner_maxiter,
            return_potential=False,
            strict_bounds=strict_bounds,
            max_grid_size=max_grid_size,
        )
        if quantity == "deff":
            vals[b_idx] = res.effective_diffusivity
            grads[b_idx] = res.d_deff_d_theta
        else:
            vals[b_idx] = res.bulk_tortuosity
            grads[b_idx] = res.grad_bulk_tortuosity
    return vals, grads


def _apply_differentiable_transport(
    theta: Any,
    *,
    quantity: str,
    direction: str,
    d_high: float,
    d_low: float,
    interpolation: str,
    simp_power: float,
    voxel_size: Optional[VoxelSizeArg],
    solver: str,
    inner_tol: float,
    inner_maxiter: int,
    strict_bounds: bool,
    max_grid_size: Union[int, str],
) -> Any:
    torch = _require_torch()
    _validate_volume_tensor(torch, theta, "theta")

    class _TransportAutogradFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, th_in: Any) -> Any:
            orig_ndim = th_in.ndim
            batch_np = _tensor_to_batch_zyx(torch, th_in)

            vals_np, grads_np = _eval_batch_sensitivity(
                batch_np,
                quantity=quantity,
                direction=direction,
                d_high=d_high,
                d_low=d_low,
                interpolation=interpolation,
                simp_power=simp_power,
                voxel_size=voxel_size,
                solver=solver,
                inner_tol=inner_tol,
                inner_maxiter=inner_maxiter,
                strict_bounds=strict_bounds,
                max_grid_size=max_grid_size,
            )

            ctx.orig_ndim = orig_ndim
            ctx.in_device = th_in.device
            ctx.in_dtype = th_in.dtype
            ctx.grad_np = grads_np

            if orig_ndim == 3:
                return torch.tensor(vals_np[0], device=th_in.device, dtype=th_in.dtype)
            return torch.as_tensor(vals_np, device=th_in.device, dtype=th_in.dtype)

        @staticmethod
        def backward(ctx: Any, grad_output: Any) -> Any:
            return _scale_batch_grad_to_input(
                torch,
                ctx.grad_np,
                grad_output,
                ctx.orig_ndim,
                ctx.in_device,
                ctx.in_dtype,
            )

    return _TransportAutogradFn.apply(theta)


def torch_effective_diffusivity(
    theta: Any,
    *,
    direction: str = "z",
    d_high: float = 1.0,
    d_low: float = 1.0e-6,
    interpolation: str = "linear",
    simp_power: float = 3.0,
    voxel_size: Optional[VoxelSizeArg] = None,
    solver: str = "mlmg",
    inner_tol: float = 1.0e-11,
    inner_maxiter: int = 200,
    strict_bounds: bool = False,
    max_grid_size: Union[int, str] = "auto",
) -> Any:
    """Differentiable PyTorch effective diffusivity ``D_eff(theta)``.

    Uses exact discrete self-adjointness of the 7-point harmonic-mean finite-volume
    Dirichlet energy (one PDE solve per volume; zero adjoint overhead).  Supports
    3-D ``(Nz, Ny, Nx)`` (returns scalar tensor) as well as batched 4-D
    ``(B, Nz, Ny, Nx)`` and 5-D ``(B, 1, Nz, Ny, Nx)`` tensors (returns ``(B,)``).
    Batches iterate serially on CPU host buffers and return tensors on ``theta.device``.
    """
    return _apply_differentiable_transport(
        theta,
        quantity="deff",
        direction=direction,
        d_high=d_high,
        d_low=d_low,
        interpolation=interpolation,
        simp_power=simp_power,
        voxel_size=voxel_size,
        solver=solver,
        inner_tol=inner_tol,
        inner_maxiter=inner_maxiter,
        strict_bounds=strict_bounds,
        max_grid_size=max_grid_size,
    )


def torch_bulk_tortuosity(
    theta: Any,
    *,
    direction: str = "z",
    d_high: float = 1.0,
    d_low: float = 1.0e-6,
    interpolation: str = "linear",
    simp_power: float = 3.0,
    voxel_size: Optional[VoxelSizeArg] = None,
    solver: str = "mlmg",
    inner_tol: float = 1.0e-11,
    inner_maxiter: int = 200,
    strict_bounds: bool = False,
    max_grid_size: Union[int, str] = "auto",
) -> Any:
    """Differentiable PyTorch bulk-porosity tortuosity ``d_high * mean(theta) / D_eff(theta)``.

    Matches :attr:`openimpala.TortuosityResult.bulk_tortuosity` on binary masks (with
    default ``d_low=1e-6``).  Note that :func:`openimpala.tortuosity` reports
    ``.tortuosity`` normalised by the percolating ``active_volume_fraction`` (a discrete
    topological filter with zero gradient almost everywhere), whereas ``torch_bulk_tortuosity``
    normalises by the differentiable bulk volume fraction ``mean(clip(theta, 0, 1))``.

    Entries outside ``[0, 1]`` receive exact chain-rule zero gradient (or raise
    ``ValueError`` if ``strict_bounds=True``).  Supports 3-D ``(Nz, Ny, Nx)``, 4-D
    ``(B, Nz, Ny, Nx)``, and 5-D ``(B, 1, Nz, Ny, Nx)`` tensors.
    """
    return _apply_differentiable_transport(
        theta,
        quantity="tau",
        direction=direction,
        d_high=d_high,
        d_low=d_low,
        interpolation=interpolation,
        simp_power=simp_power,
        voxel_size=voxel_size,
        solver=solver,
        inner_tol=inner_tol,
        inner_maxiter=inner_maxiter,
        strict_bounds=strict_bounds,
        max_grid_size=max_grid_size,
    )


def torch_tortuosity(
    theta: Any,
    *,
    direction: str = "z",
    d_high: float = 1.0,
    d_low: float = 1.0e-6,
    interpolation: str = "linear",
    simp_power: float = 3.0,
    voxel_size: Optional[VoxelSizeArg] = None,
    solver: str = "mlmg",
    inner_tol: float = 1.0e-11,
    inner_maxiter: int = 200,
    strict_bounds: bool = False,
    max_grid_size: Union[int, str] = "auto",
) -> Any:
    """Alias for :func:`torch_bulk_tortuosity` (``d_high * mean(theta) / D_eff(theta)``).

    Prefer :func:`torch_bulk_tortuosity` in new inverse-design pipelines to distinguish
    differentiable bulk-porosity tortuosity (``TortuosityResult.bulk_tortuosity``) from
    percolating-cluster tortuosity (``TortuosityResult.tortuosity``).
    """
    return torch_bulk_tortuosity(
        theta,
        direction=direction,
        d_high=d_high,
        d_low=d_low,
        interpolation=interpolation,
        simp_power=simp_power,
        voxel_size=voxel_size,
        solver=solver,
        inner_tol=inner_tol,
        inner_maxiter=inner_maxiter,
        strict_bounds=strict_bounds,
        max_grid_size=max_grid_size,
    )


def _prepare_eps_batch(
    torch: Any,
    eps: Any,
    u_tensor: Any,
    b_size: int,
    coarse_shape: tuple[int, int, int],
) -> tuple[bool, list[Union[float, np.ndarray]], Optional[tuple[int, ...]]]:
    """Coerce ``eps`` (float, ndarray, or Tensor) into per-batch ``certify_bounds`` inputs."""
    if isinstance(eps, torch.Tensor):
        eps_cpu = eps.detach().to(device="cpu", dtype=torch.float64).contiguous()
        eps_shape = tuple(eps.shape)
        if eps.ndim == 0:
            val = float(eps_cpu.item())
            return True, [val for _ in range(b_size)], eps_shape
        if eps.ndim == 1 and u_tensor.ndim in (4, 5) and eps.shape[0] == b_size:
            vals = eps_cpu.numpy()
            return True, [float(vals[i]) for i in range(b_size)], eps_shape
        if eps.ndim == 3 and eps_shape == coarse_shape:
            arr = eps_cpu.numpy()
            return True, [arr for _ in range(b_size)], eps_shape
        if eps_shape == tuple(u_tensor.shape):
            batch_eps = _tensor_to_batch_zyx(torch, eps)
            return True, [batch_eps[i] for i in range(b_size)], eps_shape
        raise ValueError(
            f"eps Tensor shape {eps_shape} is incompatible with u shape {tuple(u_tensor.shape)}; "
            f"expected scalar (), ({b_size},), {coarse_shape}, or {tuple(u_tensor.shape)}."
        )

    if isinstance(eps, (int, float, np.integer, np.floating)):
        return False, [float(eps) for _ in range(b_size)], None

    eps_arr = np.asarray(eps, dtype=np.float64)
    if eps_arr.ndim == 0:
        return False, [float(eps_arr) for _ in range(b_size)], None
    if eps_arr.shape == coarse_shape:
        return False, [eps_arr for _ in range(b_size)], None
    if eps_arr.shape == (b_size, *coarse_shape):
        return False, [eps_arr[i] for i in range(b_size)], None
    raise ValueError(
        f"eps array shape {eps_arr.shape} is incompatible with u shape {tuple(u_tensor.shape)}."
    )


def _reduce_eps_grad(
    torch: Any,
    grad_eps_batch_np: np.ndarray,
    grad_output: Any,
    u_ndim: int,
    eps_shape: tuple[int, ...],
    eps_device: Any,
    eps_dtype: Any,
) -> Any:
    """Project voxelwise ``(B, Nz, Ny, Nx)`` ``eps`` sensitivities onto ``eps_shape``."""
    g_eps = torch.as_tensor(grad_eps_batch_np, device=eps_device, dtype=eps_dtype)
    g_out = grad_output.to(device=eps_device, dtype=eps_dtype)
    if u_ndim == 3:
        weighted = g_out * g_eps[0]
        if len(eps_shape) == 0:
            return weighted.sum()
        return weighted

    weighted_b = g_out.reshape(-1, 1, 1, 1) * g_eps
    if len(eps_shape) == 0:
        return weighted_b.sum()
    if len(eps_shape) == 1:
        return weighted_b.sum(dim=(1, 2, 3))
    if len(eps_shape) == 3:
        return weighted_b.sum(dim=0)
    if len(eps_shape) == 4:
        return weighted_b
    return weighted_b.unsqueeze(1)


def _apply_certified_bounds_autograd(
    u: Any,
    eps: Any,
    *,
    both_bounds: bool,
    direction: str,
    voxel_size: Optional[VoxelSizeArg],
    refinement: int,
    psf_sigma_fine: float,
    psf_truncate: float,
    s1: float,
    sigma_ratio: float,
    upper_reg_ratio: float,
    max_fista_iters: int,
    rtol: float,
    check_every: int,
    inner_tol: float,
    inner_maxiter: int,
    solver: str,
    strict_bounds: bool,
    max_grid_size: Union[int, str],
) -> Any:
    torch = _require_torch()
    _validate_volume_tensor(torch, u, "u")
    if sigma_ratio <= 0.0:
        raise ValueError(
            f"Differentiable certified lower bounds require sigma_ratio > 0 "
            f"(e.g. 1e-3 or 1e-6) so the FISTA dual multipliers are continuously "
            f"well-defined, got sigma_ratio={sigma_ratio}."
        )

    orig_ndim = u.ndim
    coarse_shape = (
        (int(u.shape[0]), int(u.shape[1]), int(u.shape[2]))
        if orig_ndim == 3
        else (
            (int(u.shape[1]), int(u.shape[2]), int(u.shape[3]))
            if orig_ndim == 4
            else (int(u.shape[2]), int(u.shape[3]), int(u.shape[4]))
        )
    )
    b_size = 1 if orig_ndim == 3 else int(u.shape[0])
    eps_is_tensor, eps_per_batch, eps_shape = _prepare_eps_batch(
        torch, eps, u, b_size, coarse_shape
    )

    def _run_batch(u_batch_np: np.ndarray, eps_list: list[Union[float, np.ndarray]]):
        j_lo_vals = np.empty((b_size,), dtype=np.float64)
        j_hi_vals = np.empty((b_size,), dtype=np.float64)
        g_lo_u = np.empty_like(u_batch_np, dtype=np.float64)
        g_lo_eps = np.empty_like(u_batch_np, dtype=np.float64)
        g_hi_u = np.empty_like(u_batch_np, dtype=np.float64) if both_bounds else None
        g_hi_eps = np.empty_like(u_batch_np, dtype=np.float64) if both_bounds else None

        for b_idx in range(b_size):
            res = certify_bounds(
                u_batch_np[b_idx],
                eps=eps_list[b_idx],
                direction=direction,
                voxel_size=voxel_size,
                refinement=refinement,
                psf_sigma_fine=psf_sigma_fine,
                psf_truncate=psf_truncate,
                s1=s1,
                sigma_ratio=sigma_ratio,
                upper_reg_ratio=upper_reg_ratio,
                max_fista_iters=max_fista_iters,
                rtol=rtol,
                check_every=check_every,
                inner_tol=inner_tol,
                inner_maxiter=inner_maxiter,
                solver=solver,
                compute_lower=True,
                compute_upper=both_bounds,
                return_fields=False,
                return_sensitivities=True,
                strict_bounds=strict_bounds,
                max_grid_size=max_grid_size,
            )
            j_lo_vals[b_idx] = res.j_lower
            g_lo_u[b_idx] = res.grad_j_lower_u
            g_lo_eps[b_idx] = res.grad_j_lower_eps
            if both_bounds and g_hi_u is not None and g_hi_eps is not None:
                j_hi_vals[b_idx] = res.j_upper
                g_hi_u[b_idx] = res.grad_j_upper_u
                g_hi_eps[b_idx] = res.grad_j_upper_eps
        return j_lo_vals, j_hi_vals, g_lo_u, g_lo_eps, g_hi_u, g_hi_eps

    if not both_bounds:

        class _CertLowerAutogradFn(torch.autograd.Function):
            @staticmethod
            def forward(ctx: Any, u_in: Any, *eps_args: Any) -> Any:
                u_batch_np = _tensor_to_batch_zyx(torch, u_in)
                cur_eps_list = eps_per_batch
                if eps_args:
                    _, cur_eps_list, _ = _prepare_eps_batch(
                        torch, eps_args[0], u_in, b_size, coarse_shape
                    )
                j_lo_vals, _, g_lo_u, g_lo_eps, _, _ = _run_batch(u_batch_np, cur_eps_list)
                ctx.orig_ndim = orig_ndim
                ctx.u_device = u_in.device
                ctx.u_dtype = u_in.dtype
                ctx.g_lo_u = g_lo_u
                ctx.g_lo_eps = g_lo_eps
                ctx.has_eps_tensor = bool(eps_args)
                if eps_args:
                    ctx.eps_shape = tuple(eps_args[0].shape)
                    ctx.eps_device = eps_args[0].device
                    ctx.eps_dtype = eps_args[0].dtype
                if orig_ndim == 3:
                    return torch.tensor(j_lo_vals[0], device=u_in.device, dtype=u_in.dtype)
                return torch.as_tensor(j_lo_vals, device=u_in.device, dtype=u_in.dtype)

            @staticmethod
            def backward(ctx: Any, grad_output: Any) -> Any:
                grad_u = _scale_batch_grad_to_input(
                    torch,
                    ctx.g_lo_u,
                    grad_output,
                    ctx.orig_ndim,
                    ctx.u_device,
                    ctx.u_dtype,
                )
                if not ctx.has_eps_tensor:
                    return grad_u
                grad_eps = _reduce_eps_grad(
                    torch,
                    ctx.g_lo_eps,
                    grad_output,
                    ctx.orig_ndim,
                    ctx.eps_shape,
                    ctx.eps_device,
                    ctx.eps_dtype,
                )
                return grad_u, grad_eps

        return _CertLowerAutogradFn.apply(u, eps) if eps_is_tensor else _CertLowerAutogradFn.apply(u)

    class _CertBoundsPairAutogradFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, u_in: Any, *eps_args: Any) -> Any:
            u_batch_np = _tensor_to_batch_zyx(torch, u_in)
            cur_eps_list = eps_per_batch
            if eps_args:
                _, cur_eps_list, _ = _prepare_eps_batch(
                    torch, eps_args[0], u_in, b_size, coarse_shape
                )
            j_lo_vals, j_hi_vals, g_lo_u, g_lo_eps, g_hi_u, g_hi_eps = _run_batch(
                u_batch_np, cur_eps_list
            )
            ctx.orig_ndim = orig_ndim
            ctx.u_device = u_in.device
            ctx.u_dtype = u_in.dtype
            ctx.g_lo_u = g_lo_u
            ctx.g_lo_eps = g_lo_eps
            ctx.g_hi_u = g_hi_u
            ctx.g_hi_eps = g_hi_eps
            ctx.has_eps_tensor = bool(eps_args)
            if eps_args:
                ctx.eps_shape = tuple(eps_args[0].shape)
                ctx.eps_device = eps_args[0].device
                ctx.eps_dtype = eps_args[0].dtype
            if orig_ndim == 3:
                return (
                    torch.tensor(j_lo_vals[0], device=u_in.device, dtype=u_in.dtype),
                    torch.tensor(j_hi_vals[0], device=u_in.device, dtype=u_in.dtype),
                )
            return (
                torch.as_tensor(j_lo_vals, device=u_in.device, dtype=u_in.dtype),
                torch.as_tensor(j_hi_vals, device=u_in.device, dtype=u_in.dtype),
            )

        @staticmethod
        def backward(ctx: Any, grad_lo: Any, grad_hi: Any) -> Any:
            grad_u = _scale_batch_grad_to_input(
                torch, ctx.g_lo_u, grad_lo, ctx.orig_ndim, ctx.u_device, ctx.u_dtype
            ) + _scale_batch_grad_to_input(
                torch, ctx.g_hi_u, grad_hi, ctx.orig_ndim, ctx.u_device, ctx.u_dtype
            )
            if not ctx.has_eps_tensor:
                return grad_u
            grad_eps = _reduce_eps_grad(
                torch,
                ctx.g_lo_eps,
                grad_lo,
                ctx.orig_ndim,
                ctx.eps_shape,
                ctx.eps_device,
                ctx.eps_dtype,
            ) + _reduce_eps_grad(
                torch,
                ctx.g_hi_eps,
                grad_hi,
                ctx.orig_ndim,
                ctx.eps_shape,
                ctx.eps_device,
                ctx.eps_dtype,
            )
            return grad_u, grad_eps

    return (
        _CertBoundsPairAutogradFn.apply(u, eps)
        if eps_is_tensor
        else _CertBoundsPairAutogradFn.apply(u)
    )


def torch_certified_lower_bound(
    u: Any,
    eps: Any = 0.05,
    *,
    direction: str = "z",
    voxel_size: Optional[VoxelSizeArg] = None,
    refinement: int = 1,
    psf_sigma_fine: float = 0.0,
    psf_truncate: float = 4.0,
    s1: float = 1.0,
    sigma_ratio: float = 1.0e-3,
    upper_reg_ratio: float = 1.0e-4,
    max_fista_iters: int = 200,
    rtol: float = 1.0e-4,
    check_every: int = 20,
    inner_tol: float = 1.0e-11,
    inner_maxiter: int = 200,
    solver: str = "mlmg",
    strict_bounds: bool = False,
    max_grid_size: Union[int, str] = "auto",
) -> Any:
    """Differentiable PyTorch certified lower bound ``J^-(u, eps) <= D_eff / D_0``.

    Computes the certified worst-case normalised effective diffusivity lower bound over
    ``|A theta - u|_I <= eps_I`` and backpropagates exact Danskin / envelope subgradients
    with respect to **both** ``u`` and (when ``eps`` is a ``torch.Tensor``) ``eps``.
    Maximising ``torch_certified_lower_bound(u, eps)`` performs **certified inverse
    microstructure design** robust to imaging blur and observation/fabrication tolerances.
    """
    return _apply_certified_bounds_autograd(
        u,
        eps,
        both_bounds=False,
        direction=direction,
        voxel_size=voxel_size,
        refinement=refinement,
        psf_sigma_fine=psf_sigma_fine,
        psf_truncate=psf_truncate,
        s1=s1,
        sigma_ratio=sigma_ratio,
        upper_reg_ratio=upper_reg_ratio,
        max_fista_iters=max_fista_iters,
        rtol=rtol,
        check_every=check_every,
        inner_tol=inner_tol,
        inner_maxiter=inner_maxiter,
        solver=solver,
        strict_bounds=strict_bounds,
        max_grid_size=max_grid_size,
    )


def torch_certified_bounds(
    u: Any,
    eps: Any = 0.05,
    *,
    direction: str = "z",
    voxel_size: Optional[VoxelSizeArg] = None,
    refinement: int = 1,
    psf_sigma_fine: float = 0.0,
    psf_truncate: float = 4.0,
    s1: float = 1.0,
    sigma_ratio: float = 1.0e-3,
    upper_reg_ratio: float = 1.0e-4,
    max_fista_iters: int = 200,
    rtol: float = 1.0e-4,
    check_every: int = 20,
    inner_tol: float = 1.0e-11,
    inner_maxiter: int = 200,
    solver: str = "mlmg",
    strict_bounds: bool = False,
    max_grid_size: Union[int, str] = "auto",
) -> tuple[Any, Any]:
    """Differentiable PyTorch certified interval ``(J^-(u, eps), J^+(u, eps))``.

    Returns ``(j_lower, j_upper)`` differentiable with respect to both ``u`` and
    spatial/scalar ``torch.Tensor`` ``eps``.  Backpropagating ``(j_upper - j_lower)``
    with respect to voxelwise ``eps`` yields the exact non-negative certificate-width
    attribution ``d(J^+ - J^-) / d(eps_I) >= 0`` for active ROI / dose steering.
    """
    return _apply_certified_bounds_autograd(
        u,
        eps,
        both_bounds=True,
        direction=direction,
        voxel_size=voxel_size,
        refinement=refinement,
        psf_sigma_fine=psf_sigma_fine,
        psf_truncate=psf_truncate,
        s1=s1,
        sigma_ratio=sigma_ratio,
        upper_reg_ratio=upper_reg_ratio,
        max_fista_iters=max_fista_iters,
        rtol=rtol,
        check_every=check_every,
        inner_tol=inner_tol,
        inner_maxiter=inner_maxiter,
        solver=solver,
        strict_bounds=strict_bounds,
        max_grid_size=max_grid_size,
    )


__all__ = [
    "torch_bulk_tortuosity",
    "torch_certified_bounds",
    "torch_certified_lower_bound",
    "torch_effective_diffusivity",
    "torch_tortuosity",
]
