"""Optional zero-runtime-dependency PyTorch ``torch.autograd`` bridge for OpenImpala.

Wraps OpenImpala's exact discrete self-adjoint Fréchet sensitivity solver
(:func:`openimpala.tortuosity_gradient`) as first-class differentiable PyTorch
operations so generative microstructure models (e.g. diffusion models, VAEs, neural
fields) and inverse topology optimisers can backpropagate physics-exact effective
diffusivity or tortuosity losses directly through 3-D voxel grids.

``torch`` is imported lazily on function invocation only; importing ``openimpala``
or ``openimpala.autograd`` never requires PyTorch to be installed.
"""

from __future__ import annotations

from typing import Any, Optional, Union

import numpy as np

from .facade import VoxelSizeArg, tortuosity_gradient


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
            max_grid_size=max_grid_size,
        )
        if quantity == "deff":
            vals[b_idx] = res.effective_diffusivity
            grads[b_idx] = res.d_deff_d_theta
        else:
            vals[b_idx] = res.tortuosity
            grads[b_idx] = res.d_tau_d_theta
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
    max_grid_size: Union[int, str],
) -> Any:
    torch = _require_torch()
    if not isinstance(theta, torch.Tensor):
        raise TypeError(f"Expected a torch.Tensor for theta, got {type(theta).__name__}")
    if theta.ndim not in (3, 4, 5):
        raise ValueError(
            f"Expected 3-D (Nz, Ny, Nx), 4-D (B, Nz, Ny, Nx), or 5-D (B, 1, Nz, Ny, Nx) "
            f"tensor, got shape {tuple(theta.shape)}"
        )
    if theta.ndim == 5 and theta.shape[1] != 1:
        raise ValueError(
            f"5-D tensor input must have singleton channel dimension C=1, got shape {tuple(theta.shape)}"
        )

    class _TransportAutogradFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, th_in: Any) -> Any:
            orig_ndim = th_in.ndim
            orig_shape = tuple(th_in.shape)
            th_cpu = th_in.detach().to(device="cpu", dtype=torch.float64).contiguous()
            if orig_ndim == 3:
                batch_np = th_cpu.numpy()[np.newaxis, ...]
            elif orig_ndim == 4:
                batch_np = th_cpu.numpy()
            else:
                batch_np = th_cpu.squeeze(1).numpy()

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
                max_grid_size=max_grid_size,
            )

            ctx.orig_ndim = orig_ndim
            ctx.orig_shape = orig_shape
            ctx.grad_np = grads_np

            if orig_ndim == 3:
                return torch.tensor(vals_np[0], device=th_in.device, dtype=th_in.dtype)
            return torch.as_tensor(vals_np, device=th_in.device, dtype=th_in.dtype)

        @staticmethod
        def backward(ctx: Any, grad_output: Any) -> Any:
            g_field = torch.as_tensor(
                ctx.grad_np, device=grad_output.device, dtype=grad_output.dtype
            )
            if ctx.orig_ndim == 3:
                return grad_output * g_field[0]
            if ctx.orig_ndim == 4:
                return grad_output.reshape(-1, 1, 1, 1) * g_field
            return (grad_output.reshape(-1, 1, 1, 1, 1)) * g_field.unsqueeze(1)

    return _TransportAutogradFn.apply(theta)


def torch_effective_diffusivity(
    theta: Any,
    *,
    direction: str = "z",
    d_high: float = 1.0,
    d_low: float = 1.0e-3,
    interpolation: str = "linear",
    simp_power: float = 3.0,
    voxel_size: Optional[VoxelSizeArg] = None,
    solver: str = "mlmg",
    inner_tol: float = 1.0e-11,
    inner_maxiter: int = 200,
    max_grid_size: Union[int, str] = "auto",
) -> Any:
    """Differentiable PyTorch effective diffusivity ``D_eff(theta)``.

    Supports 3-D ``(Nz, Ny, Nx)`` (returns scalar tensor) as well as batched 4-D
    ``(B, Nz, Ny, Nx)`` and 5-D ``(B, 1, Nz, Ny, Nx)`` tensors (returns ``(B,)``).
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
        max_grid_size=max_grid_size,
    )


def torch_tortuosity(
    theta: Any,
    *,
    direction: str = "z",
    d_high: float = 1.0,
    d_low: float = 1.0e-3,
    interpolation: str = "linear",
    simp_power: float = 3.0,
    voxel_size: Optional[VoxelSizeArg] = None,
    solver: str = "mlmg",
    inner_tol: float = 1.0e-11,
    inner_maxiter: int = 200,
    max_grid_size: Union[int, str] = "auto",
) -> Any:
    """Differentiable PyTorch tortuosity ``tau(theta) = d_high * mean(theta) / D_eff(theta)``.

    Supports 3-D ``(Nz, Ny, Nx)`` (returns scalar tensor) as well as batched 4-D
    ``(B, Nz, Ny, Nx)`` and 5-D ``(B, 1, Nz, Ny, Nx)`` tensors (returns ``(B,)``).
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
        max_grid_size=max_grid_size,
    )


__all__ = [
    "torch_effective_diffusivity",
    "torch_tortuosity",
]
