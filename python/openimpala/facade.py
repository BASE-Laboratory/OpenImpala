"""High-level, NumPy-native facade for OpenImpala workflows.

These functions accept plain ``numpy.ndarray`` inputs (or ``VoxelImage`` handles)
and return rich Python dataclasses, hiding all AMReX boilerplate from users.

When the compiled C++ backend (``_core``) is unavailable, all high-level analysis
functions transparently fall back to the pure-Python solver (NumPy / SciPy / CuPy).
"""

from __future__ import annotations

import csv
import dataclasses
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

import numpy as np

from .exceptions import ConvergenceError, PercolationError, UnitCalibrationError
from .protocol import VolumeProtocol
from .session import Session, _has_core

VoxelSizeArg = Union[float, int, Sequence[float]]
DataInputArg = Union[np.ndarray, str, os.PathLike, "VoxelImage", VolumeProtocol, Any]


# ---------------------------------------------------------------------------
# Return dataclasses
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class VolumeFractionResult:
    """Result of a volume-fraction calculation."""

    phase_count: int
    total_count: int
    fraction: float

    def _repr_html_(self) -> str:
        pct = self.fraction * 100.0
        return (
            "<table>"
            "<tr><th>Metric</th><th>Value</th></tr>"
            f"<tr><td>Phase count</td><td>{self.phase_count:,}</td></tr>"
            f"<tr><td>Total count</td><td>{self.total_count:,}</td></tr>"
            f"<tr><td>Volume fraction</td><td>{self.fraction:.6f} ({pct:.2f}%)</td></tr>"
            "</table>"
        )


@dataclasses.dataclass
class PercolationResult:
    """Result of a percolation check."""

    percolates: bool
    active_volume_fraction: float
    direction: str

    def _repr_html_(self) -> str:
        status = "Yes" if self.percolates else "No"
        return (
            "<table>"
            "<tr><th>Metric</th><th>Value</th></tr>"
            f"<tr><td>Direction</td><td>{self.direction}</td></tr>"
            f"<tr><td>Percolates</td><td>{status}</td></tr>"
            f"<tr><td>Active VF</td><td>{self.active_volume_fraction:.6f}</td></tr>"
            "</table>"
        )


@dataclasses.dataclass
class TortuosityResult:
    """Result of a tortuosity / multi-phase steady-state transport calculation."""

    tortuosity: float
    solver_converged: bool
    iterations: int
    residual_norm: float
    flux_in: float
    flux_out: float
    active_volume_fraction: float
    solution_field: "np.ndarray | None" = None
    effective_diffusivity: Optional[float] = None
    plotfile_path: Optional[str] = None
    flux_field: Optional[np.ndarray] = None
    flux_magnitude: Optional[np.ndarray] = None
    volume_fraction: Optional[float] = None

    def _deff_ratio(self) -> float:
        if self.tortuosity > 0.0 and np.isfinite(self.tortuosity):
            return float(self.active_volume_fraction) / float(self.tortuosity)
        if self.effective_diffusivity is not None and np.isfinite(self.effective_diffusivity):
            return float(self.effective_diffusivity)
        return 0.0

    @property
    def bulk_tortuosity(self) -> Optional[float]:
        """Apparent tortuosity w.r.t. total geometric volume fraction ``eps_total / (D_eff / D_0)``.

        Unlike :attr:`tortuosity` (which divides by ``active_volume_fraction`` on the
        percolating cluster), ``bulk_tortuosity`` uses total conducting phase fraction
        and therefore matches :attr:`TortuositySensitivityResult.bulk_tortuosity` on
        segmented binary fields when ``d_low -> 0``.
        """
        vf_tot = self.volume_fraction
        if vf_tot is None:
            return None
        deff = self._deff_ratio()
        if deff > 0.0 and np.isfinite(deff):
            return float(vf_tot) / deff
        return float("inf")

    @property
    def macmullin_number(self) -> float:
        """MacMullin number ``N_M = tau / eps_active = (D_eff / D_0)^(-1)``."""
        deff = self._deff_ratio()
        if deff > 0.0 and np.isfinite(deff):
            return 1.0 / deff
        return float("inf")

    @property
    def bruggeman_exponent(self) -> Optional[float]:
        """Fitted Bruggeman exponent ``b`` defined by ``D_eff / D_0 = eps_active ** b``.

        Returns ``None`` when ``active_volume_fraction`` is not strictly in ``(0, 1)``
        or when ``D_eff <= 0``.
        """
        import math

        deff = self._deff_ratio()
        eps = float(self.active_volume_fraction)
        if 0.0 < eps < 1.0 and deff > 0.0 and np.isfinite(deff):
            return float(math.log(deff) / math.log(eps))
        return None

    def _repr_html_(self) -> str:
        status = "converged" if self.solver_converged else "NOT converged"
        deff_row = (
            f"<tr><td>Effective diffusivity</td><td>{self.effective_diffusivity:.6e}</td></tr>"
            if self.effective_diffusivity is not None
            else ""
        )
        nm_val = self.macmullin_number
        nm_row = (
            f"<tr><td>MacMullin number</td><td>{nm_val:.6f}</td></tr>"
            if np.isfinite(nm_val)
            else ""
        )
        b_val = self.bruggeman_exponent
        b_row = (
            f"<tr><td>Bruggeman exponent</td><td>{b_val:.6f}</td></tr>"
            if b_val is not None
            else ""
        )
        jmax_row = (
            f"<tr><td>Peak |J|</td><td>{float(np.max(self.flux_magnitude)):.6e}</td></tr>"
            if self.flux_magnitude is not None and self.flux_magnitude.size > 0
            else ""
        )
        return (
            "<table>"
            "<tr><th>Metric</th><th>Value</th></tr>"
            f"<tr><td>Tortuosity</td><td>{self.tortuosity:.6f}</td></tr>"
            f"{deff_row}"
            f"{nm_row}"
            f"{b_row}"
            f"<tr><td>Solver status</td><td>{status}</td></tr>"
            f"<tr><td>Iterations</td><td>{self.iterations}</td></tr>"
            f"<tr><td>Residual norm</td><td>{self.residual_norm:.2e}</td></tr>"
            f"<tr><td>Flux in</td><td>{self.flux_in:.6e}</td></tr>"
            f"<tr><td>Flux out</td><td>{self.flux_out:.6e}</td></tr>"
            f"{jmax_row}"
            f"<tr><td>Active VF</td><td>{self.active_volume_fraction:.6f}</td></tr>"
            "</table>"
        )


@dataclasses.dataclass
class EffectiveDiffusivityResult:
    """Result of a 3-D periodic homogenisation effective-diffusivity tensor calculation.

    ``tensor`` is a ``(3, 3)`` ``float64`` NumPy array ordered ``(x, y, z)``:
    ``tensor[0, 0] = D_xx``, ``tensor[1, 1] = D_yy``, ``tensor[2, 2] = D_zz``,
    ``tensor[0, 1] = D_xy``, etc.
    """

    tensor: np.ndarray
    active_volume_fraction: float
    solver_converged: bool
    iterations: tuple[int, int, int]
    residuals: tuple[float, float, float]
    corrector_fields: Optional[dict[str, np.ndarray]] = None
    plotfile_paths: Optional[dict[str, str]] = None

    @property
    def D_eff(self) -> np.ndarray:
        """Alias for ``tensor`` (the symmetric ``(3, 3)`` effective diffusivity tensor)."""
        return self.tensor

    @property
    def diagonal(self) -> tuple[float, float, float]:
        """Principal diagonal entries ``(D_xx, D_yy, D_zz)``."""
        return (
            float(self.tensor[0, 0]),
            float(self.tensor[1, 1]),
            float(self.tensor[2, 2]),
        )

    def _repr_html_(self) -> str:
        dxx, dyy, dzz = self.diagonal
        return (
            "<table>"
            "<tr><th>Component</th><th>Value</th></tr>"
            f"<tr><td>D_xx</td><td>{dxx:.6e}</td></tr>"
            f"<tr><td>D_yy</td><td>{dyy:.6e}</td></tr>"
            f"<tr><td>D_zz</td><td>{dzz:.6e}</td></tr>"
            f"<tr><td>D_xy</td><td>{float(self.tensor[0, 1]):.6e}</td></tr>"
            f"<tr><td>D_xz</td><td>{float(self.tensor[0, 2]):.6e}</td></tr>"
            f"<tr><td>D_yz</td><td>{float(self.tensor[1, 2]):.6e}</td></tr>"
            f"<tr><td>Active VF</td><td>{self.active_volume_fraction:.6f}</td></tr>"
            "</table>"
        )


@dataclasses.dataclass
class SpecificSurfaceAreaResult:
    """Result of an interfacial specific surface area calculation."""

    ssa: float
    ssa_corrected: float
    ssa_voxel: float
    ssa_voxel_corrected: float
    face_count: int
    total_count: int
    face_counts_xyz: tuple[int, int, int]

    def _repr_html_(self) -> str:
        fx, fy, fz = self.face_counts_xyz
        return (
            "<table>"
            "<tr><th>Metric</th><th>Value</th></tr>"
            f"<tr><td>SSA (raw)</td><td>{self.ssa:.6e}</td></tr>"
            f"<tr><td>SSA (2/3 Cauchy–Crofton)</td><td>{self.ssa_corrected:.6e}</td></tr>"
            f"<tr><td>SSA (voxel⁻¹)</td><td>{self.ssa_voxel:.6f}</td></tr>"
            f"<tr><td>Interfacial faces (x, y, z)</td><td>{self.face_count:,} ({fx:,}, {fy:,}, {fz:,})</td></tr>"
            f"<tr><td>Evaluated voxels</td><td>{self.total_count:,}</td></tr>"
            "</table>"
        )


@dataclasses.dataclass
class ConnectedComponentsResult:
    """Result of 6-connected component labeling."""

    num_components: int
    volumes: np.ndarray
    labels: Optional[np.ndarray] = None

    def _repr_html_(self) -> str:
        largest = int(np.max(self.volumes)) if self.volumes.size > 0 else 0
        median = float(np.median(self.volumes)) if self.volumes.size > 0 else 0.0
        return (
            "<table>"
            "<tr><th>Metric</th><th>Value</th></tr>"
            f"<tr><td>Connected components</td><td>{self.num_components:,}</td></tr>"
            f"<tr><td>Largest volume (voxels)</td><td>{largest:,}</td></tr>"
            f"<tr><td>Median volume (voxels)</td><td>{median:.1f}</td></tr>"
            "</table>"
        )


@dataclasses.dataclass
class ParticleSizeDistributionResult:
    """Result of equivalent-sphere particle size distribution analysis."""

    num_particles: int
    mean_radius: float
    radii: np.ndarray
    volumes: np.ndarray
    radii_voxels: np.ndarray
    volumes_voxels: np.ndarray

    def _repr_html_(self) -> str:
        if self.radii.size > 0:
            p10, p50, p90 = np.percentile(self.radii, [10, 50, 90])
            pct_rows = (
                f"<tr><td>R10 / R50 / R90</td>"
                f"<td>{p10:.4g} / {p50:.4g} / {p90:.4g}</td></tr>"
            )
        else:
            pct_rows = ""
        return (
            "<table>"
            "<tr><th>Metric</th><th>Value</th></tr>"
            f"<tr><td>Particles</td><td>{self.num_particles:,}</td></tr>"
            f"<tr><td>Mean radius</td><td>{self.mean_radius:.6g}</td></tr>"
            f"{pct_rows}"
            "</table>"
        )


@dataclasses.dataclass
class ThroughThicknessResult:
    """Result of a slice-by-slice through-thickness volume fraction profile."""

    direction: str
    num_slices: int
    profile: np.ndarray
    positions: np.ndarray

    def _repr_html_(self) -> str:
        p_min = float(np.min(self.profile)) if self.profile.size > 0 else 0.0
        p_mean = float(np.mean(self.profile)) if self.profile.size > 0 else 0.0
        p_max = float(np.max(self.profile)) if self.profile.size > 0 else 0.0
        return (
            "<table>"
            "<tr><th>Metric</th><th>Value</th></tr>"
            f"<tr><td>Direction</td><td>{self.direction}</td></tr>"
            f"<tr><td>Slices</td><td>{self.num_slices}</td></tr>"
            f"<tr><td>Profile (min / mean / max)</td><td>{p_min:.4f} / {p_mean:.4f} / {p_max:.4f}</td></tr>"
            "</table>"
        )


@dataclasses.dataclass
class REVStudyResult:
    """Result of a Representative Elementary Volume (REV) convergence study."""

    sizes: list[int]
    samples: list[dict]
    mean_diagonal: dict[int, np.ndarray]
    std_diagonal: dict[int, np.ndarray]
    csv_path: Optional[str] = None

    def _repr_html_(self) -> str:
        rows = [
            "<table>",
            "<tr><th>Window L</th><th>Mean D_xx</th><th>Mean D_yy</th><th>Mean D_zz</th><th>Mean ± SD (trace/3)</th></tr>",
        ]
        for sz in self.sizes:
            m = self.mean_diagonal[sz]
            s = self.std_diagonal[sz]
            m_iso = float(np.mean(m))
            s_iso = float(np.mean(s))
            rows.append(
                f"<tr><td>{sz}</td>"
                f"<td>{m[0]:.5f}</td><td>{m[1]:.5f}</td><td>{m[2]:.5f}</td>"
                f"<td>{m_iso:.5f} ± {s_iso:.5f}</td></tr>"
            )
        rows.append("</table>")
        return "".join(rows)


# ---------------------------------------------------------------------------
# Backend detection & input normalisation helpers
# ---------------------------------------------------------------------------

def _is_pure_python() -> bool:
    """Return True if we should use the pure-Python solver backend."""
    return Session._pure_python


def _get_core():
    """Import and return the _core C extension (lazy, cached by Python)."""
    from . import _load_core

    return _load_core()


_DIR_MAP = {"x": 0, "y": 1, "z": 2}
_DIR_NAMES = {0: "x", 1: "y", 2: "z"}


def _normalize_voxel_size(voxel_size: Optional[VoxelSizeArg]) -> tuple[float, float, float]:
    """Normalise scalar or 3-element ``voxel_size`` into ``(dz, dy, dx)`` positive floats."""
    if voxel_size is None:
        return (1.0, 1.0, 1.0)
    if isinstance(voxel_size, (int, float, np.floating, np.integer)):
        v = float(voxel_size)
        if not np.isfinite(v) or v <= 0.0:
            raise ValueError(f"voxel_size must be a finite positive number, got {voxel_size!r}")
        return (v, v, v)
    try:
        seq = tuple(float(x) for x in voxel_size)
    except TypeError as exc:
        raise TypeError(
            "voxel_size must be a positive float or a 3-tuple (dz, dy, dx)"
        ) from exc
    if len(seq) != 3 or any((not np.isfinite(v) or v <= 0.0) for v in seq):
        raise ValueError(
            f"voxel_size must have 3 positive finite entries (dz, dy, dx), got {voxel_size!r}"
        )
    return (seq[0], seq[1], seq[2])


def _normalize_phase_diffusivities(
    phase_diffusivities: Optional[Mapping[int, float]],
) -> dict[int, float]:
    """Validate and normalise ``phase_diffusivities`` into ``dict[int, float]``."""
    if phase_diffusivities is None:
        return {}
    if not isinstance(phase_diffusivities, Mapping) or len(phase_diffusivities) == 0:
        raise ValueError("phase_diffusivities must be a non-empty mapping {phase_id: coeff}")
    out: dict[int, float] = {}
    for k, v in phase_diffusivities.items():
        pid = int(k)
        coeff = float(v)
        if not np.isfinite(coeff) or coeff < 0.0:
            raise ValueError(
                f"Diffusivity for phase {pid} must be finite and >= 0, got {v!r}"
            )
        out[pid] = coeff
    return out


def _parse_direction_int(d) -> int:
    """Parse a direction to an integer (0=x, 1=y, 2=z)."""
    if isinstance(d, int):
        if d in (0, 1, 2):
            return d
        raise ValueError(f"Unknown direction '{d}'. Use 'x', 'y', or 'z'.")
    if isinstance(d, str):
        key = d.strip().lower()
        if key in _DIR_MAP:
            return _DIR_MAP[key]
    try:
        return {"X": 0, "Y": 1, "Z": 2}[str(d).split(".")[-1]]
    except (KeyError, AttributeError):
        pass
    raise ValueError(f"Unknown direction '{d}'. Use 'x', 'y', or 'z'.")


def _parse_direction(d):
    """Parse a direction string ('x', 'y', 'z') or Direction enum value."""
    _core = _get_core()
    if isinstance(d, _core.Direction):
        return d
    direction_map = {"x": _core.Direction.X, "y": _core.Direction.Y, "z": _core.Direction.Z}
    key = d.strip().lower()
    if key not in direction_map:
        raise ValueError(f"Unknown direction '{d}'. Use 'x', 'y', or 'z'.")
    return direction_map[key]


def _ensure_initialized():
    """Ensure a Session is active (auto-starting one for interactive/notebook use)."""
    Session.ensure_active()
    if _is_pure_python():
        return
    _core = _get_core()
    if not _core.amrex_initialized():
        raise RuntimeError(
            "OpenImpala AMReX runtime is not initialized. Wrap MPI scripts in:\n\n"
            "with openimpala.Session():\n"
            "    openimpala.volume_fraction(...)"
        )


def _parse_solver(s):
    """Parse a solver string or SolverType enum value."""
    _core = _get_core()
    if isinstance(s, _core.SolverType):
        return s
    key = s.strip().lower() if isinstance(s, str) else s
    if isinstance(key, str) and key in ("mlmg", "auto"):
        return "mlmg"
    solver_map = {
        "jacobi": _core.SolverType.Jacobi,
        "gmres": _core.SolverType.GMRES,
        "flexgmres": _core.SolverType.FlexGMRES,
        "pcg": _core.SolverType.PCG,
        "bicgstab": _core.SolverType.BiCGSTAB,
        "smg": _core.SolverType.SMG,
        "pfmg": _core.SolverType.PFMG,
        "hypre": _core.SolverType.FlexGMRES,
    }
    if not isinstance(key, str) or key not in solver_map:
        raise ValueError(
            f"Unknown solver '{s}'. Options: {list(solver_map) + ['mlmg', 'auto']}"
        )
    return solver_map[key]


def _parse_hypre_solver(s):
    """Parse a HYPRE SolverType for homogenization / REV cell problems."""
    _core = _get_core()
    if isinstance(s, _core.SolverType):
        return s
    key = s.strip().lower() if isinstance(s, str) else s
    if isinstance(key, str) and key in ("auto", "hypre", "flexgmres"):
        return _core.SolverType.FlexGMRES
    solver_map = {
        "jacobi": _core.SolverType.Jacobi,
        "gmres": _core.SolverType.GMRES,
        "pcg": _core.SolverType.PCG,
        "bicgstab": _core.SolverType.BiCGSTAB,
        "smg": _core.SolverType.SMG,
        "pfmg": _core.SolverType.PFMG,
    }
    if not isinstance(key, str) or key not in solver_map:
        raise ValueError(
            f"Unknown homogenization solver '{s}'. Options: {list(solver_map) + ['flexgmres', 'auto']}"
        )
    return solver_map[key]


_KRYLOV_SOLVERS = {"pcg", "gmres", "flexgmres", "bicgstab"}


def _parse_preconditioner(p):
    """Parse a preconditioner string or PrecondType enum value."""
    _core = _get_core()
    if isinstance(p, _core.PrecondType):
        return p
    precond_map = {
        "smg": _core.PrecondType.SMG,
        "pfmg": _core.PrecondType.PFMG,
    }
    key = p.strip().lower()
    if key not in precond_map:
        raise ValueError(f"Unknown preconditioner '{p}'. Options: {list(precond_map)}")
    return precond_map[key]


def _normalize_mlmg_precision(p) -> str:
    """Validate an MLMG precision string or enum and return 'float64', 'float32', or 'mixed'."""
    if isinstance(p, str):
        key = p.strip().lower()
        alias_map = {
            "float64": "float64",
            "double": "float64",
            "fp64": "float64",
            "float32": "float32",
            "single": "float32",
            "fp32": "float32",
            "mixed": "mixed",
        }
        if key in alias_map:
            return alias_map[key]
        raise ValueError(
            f"Unknown mlmg_precision '{p}'. Options: ['float64', 'float32', 'mixed']"
        )
    name = str(p).split(".")[-1].lower()
    if name in ("float64", "float32", "mixed"):
        return name
    raise ValueError(
        f"Unknown mlmg_precision '{p}'. Options: ['float64', 'float32', 'mixed']"
    )


def _parse_mlmg_precision(p):
    """Convert a precision string or enum to ``_core.MLMGPrecision``."""
    _core = _get_core()
    if isinstance(p, _core.MLMGPrecision):
        return p
    norm = _normalize_mlmg_precision(p)
    return {
        "float64": _core.MLMGPrecision.Float64,
        "float32": _core.MLMGPrecision.Float32,
        "mixed": _core.MLMGPrecision.Mixed,
    }[norm]


def _normalize_bc_inlet_outlet(bc: object) -> str:
    """Normalize inlet/outlet BC name to canonical C++ BCType string."""
    raw = str(bc).split(".")[-1].strip().lower()
    alias_map = {
        "dirichletexternal": "DirichletExternal",
        "dirichlet_external": "DirichletExternal",
        "dirichlet": "DirichletExternal",
        "dirichlethalfcellface": "DirichletHalfCellFace",
        "dirichlet_half_cell_face": "DirichletHalfCellFace",
        "dirichlet_half_cell": "DirichletHalfCellFace",
        "halfcell": "DirichletHalfCellFace",
        "half_cell": "DirichletHalfCellFace",
        "dirichletcellcenter": "DirichletCellCenter",
        "dirichlet_cell_center": "DirichletCellCenter",
        "dirichletcellcentre": "DirichletCellCenter",
        "dirichlet_cell_centre": "DirichletCellCenter",
        "cellcenter": "DirichletCellCenter",
        "cell_center": "DirichletCellCenter",
        "dirichletphaseboundary": "DirichletPhaseBoundary",
        "dirichlet_phase_boundary": "DirichletPhaseBoundary",
        "phaseboundary": "DirichletPhaseBoundary",
    }
    if raw in alias_map:
        return alias_map[raw]
    raise ValueError(
        f"Unknown bc_inlet_outlet '{bc}'. Valid options: "
        "['DirichletExternal', 'DirichletHalfCellFace', 'DirichletCellCenter', 'DirichletPhaseBoundary']"
    )


def _parse_bc_inlet_outlet(bc: object):
    """Convert bc_inlet_outlet string or enum to ``_core.BCType``."""
    _core = _get_core()
    if isinstance(bc, _core.BCType):
        return bc
    norm = _normalize_bc_inlet_outlet(bc)
    return getattr(_core.BCType, norm)


def _auto_grid_size(shape: tuple[int, ...]) -> int:
    """Pick a good AMReX max_grid_size based on domain dimensions and MPI ranks."""
    n_max = max(shape)
    n_ranks = 1
    if not _is_pure_python():
        try:
            n_ranks = _get_core().mpi_ranks()
        except Exception:
            n_ranks = 1

    if n_ranks <= 1:
        return max(16, min(256, int(n_max)))

    n_min = min(shape)
    total_voxels = int(np.prod(shape))
    mgs = 16
    for candidate in (128, 64, 32, 16):
        if n_min >= candidate and (total_voxels // (candidate**3)) >= n_ranks:
            mgs = candidate
            break
    return mgs


def _is_zarr_path(p: Path) -> bool:
    """Return True if *p* looks like a Zarr directory store."""
    if p.suffix.lower() == ".zarr":
        return True
    if p.is_dir():
        return any((p / marker).exists() for marker in (".zgroup", ".zarray", "zarr.json"))
    return False


def _coerce_phase_array(arr: np.ndarray, *, source_desc: str = "input") -> np.ndarray:
    """Convert *arr* to C-contiguous ``int32`` phase IDs, rejecting unsegmented floats."""
    if np.issubdtype(arr.dtype, np.floating):
        if not np.all(np.isfinite(arr)) or not np.array_equal(arr, np.trunc(arr)):
            raise ValueError(
                f"Expected integer phase IDs in {source_desc}, but got floating-point "
                f"grayscale values (dtype={arr.dtype}). Segment the volume first with "
                f"oi.read_image(..., threshold='otsu') or oi.binarize_otsu(...)."
            )
    return np.ascontiguousarray(arr, dtype=np.int32)


def _unwrap_external_volume(
    data: object,
    voxel_size: Optional[VoxelSizeArg],
) -> tuple[Optional[np.ndarray], Optional[VoxelSizeArg], str]:
    """Extract ``(ndarray, inferred_voxel_size, source_desc)`` from upstream ecosystem objects.

    Supports:
    - :class:`~openimpala.VolumeProtocol` and ``VolumeSet``-like containers (e.g.
      ``basecoat.Volume`` / ``basecoat.VolumeSet``), defaulting spacing to SI metres
      via ``spacing_in("m")`` and raising :class:`~openimpala.UnitCalibrationError`
      when uncalibrated unless *voxel_size* is supplied explicitly.
    - STFC Core Imaging Library (CIL) ``ImageData`` (``.as_array()`` +
      ``.geometry.voxel_size_z/y/x``).
    - ``xarray.DataArray`` (``.values`` + uniform ``coords`` spacing).
    - In-memory 3-D array/dataset handles (e.g. ``zarr.Array``, ``h5py.Dataset``).
    """
    from ._io import PureVoxelImage

    if isinstance(data, (np.ndarray, str, os.PathLike, PureVoxelImage)):
        return None, voxel_size, "NumPy array"

    # 0. VolumeSet-like container (image + labels mapping, e.g. basecoat.VolumeSet)
    target: object = data
    desc_prefix = type(data).__name__
    labels_attr = getattr(data, "labels", None)
    if hasattr(data, "image") and isinstance(labels_attr, Mapping):
        if "phase" in labels_attr:
            target = labels_attr["phase"]
            desc_prefix = f"{type(data).__name__}.labels['phase']"
        elif len(labels_attr) == 1:
            sole_k = next(iter(labels_attr.keys()))
            target = labels_attr[sole_k]
            desc_prefix = f"{type(data).__name__}.labels[{sole_k!r}]"
        else:
            target = getattr(data, "image")
            desc_prefix = f"{type(data).__name__}.image"

    # 1. Structural VolumeProtocol (e.g. basecoat.Volume — zero runtime basecoat import)
    spacing_fn = getattr(target, "spacing_in", None)
    if callable(spacing_fn) and hasattr(target, "data"):
        arr = np.asarray(getattr(target, "data"))
        if voxel_size is not None:
            return arr, voxel_size, desc_prefix
        try:
            sp_m = tuple(float(v) for v in spacing_fn("m"))
        except UnitCalibrationError:
            raise
        except Exception as exc:
            raise UnitCalibrationError(
                f"{desc_prefix} is uncalibrated ({exc}); calibrate the volume with "
                f"physical length units or pass voxel_size=... explicitly."
            ) from exc
        if len(sp_m) != 3 or any((not math.isfinite(v) or v <= 0.0) for v in sp_m):
            raise UnitCalibrationError(
                f"{desc_prefix}.spacing_in('m') must return 3 positive finite spacings "
                f"(dz, dy, dx), got {sp_m!r}."
            )
        return arr, (sp_m[0], sp_m[1], sp_m[2]), desc_prefix

    # 2. STFC Core Imaging Library (CIL) ImageData / AcquisitionData
    as_array_fn = getattr(data, "as_array", None)
    if callable(as_array_fn):
        arr = np.asarray(as_array_fn())
        eff_vz = voxel_size
        geom = getattr(data, "geometry", None)
        if eff_vz is None and geom is not None:
            vz_attrs = (
                getattr(geom, "voxel_size_z", None),
                getattr(geom, "voxel_size_y", None),
                getattr(geom, "voxel_size_x", None),
            )
            if all(v is not None for v in vz_attrs):
                try:
                    cand = (float(vz_attrs[0]), float(vz_attrs[1]), float(vz_attrs[2]))
                    if all(np.isfinite(c) and c > 0.0 for c in cand):
                        eff_vz = cand
                except (TypeError, ValueError):
                    pass
        return arr, eff_vz, f"CIL {type(data).__name__}"

    # 3. xarray.DataArray (dims + coords + values)
    if hasattr(data, "dims") and hasattr(data, "coords") and hasattr(data, "values"):
        arr = np.asarray(getattr(data, "values"))
        eff_vz = voxel_size
        dims = getattr(data, "dims")
        coords = getattr(data, "coords")
        if eff_vz is None and isinstance(dims, tuple) and len(dims) == 3:
            spacings: list[float] = []
            for dname in dims:
                if dname in coords:
                    cvals = np.asarray(coords[dname])
                    if cvals.ndim == 1 and cvals.size >= 2 and np.issubdtype(cvals.dtype, np.number):
                        step = abs(float(cvals[1]) - float(cvals[0]))
                        if np.isfinite(step) and step > 0.0:
                            spacings.append(step)
            if len(spacings) == 3:
                eff_vz = (spacings[0], spacings[1], spacings[2])
        return arr, eff_vz, f"{type(data).__name__}"

    # 4. Generic 3-D array-protocol or sliceable dataset (zarr.Array, h5py.Dataset, etc.)
    if hasattr(data, "__array__") or (
        hasattr(data, "shape") and hasattr(data, "dtype") and hasattr(data, "__getitem__")
    ):
        try:
            arr = np.asarray(data[...]) if not hasattr(data, "__array__") else np.asarray(data)
            return arr, voxel_size, f"{type(data).__name__}"
        except Exception:
            pass

    return None, voxel_size, "input"


def _read_zarr_for_phase_solver(
    p: Path,
) -> tuple[np.ndarray, Optional[tuple[float, float, float]]]:
    """Read segmented phase IDs from *p*, selecting ``labels/phase`` lazily when root ``0`` is float grayscale."""
    from ._io import _peek_zarr_default_label_key, read_zarr_volume

    default_label_key = _peek_zarr_default_label_key(p)
    return read_zarr_volume(p, label_key=default_label_key, threshold=None)


def _resolve_pure_input(
    data: DataInputArg,
    voxel_size: Optional[VoxelSizeArg] = None,
) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Resolve *data* into ``(arr_int32, (dz, dy, dx))`` for the pure-Python backend."""
    from ._io import PureVoxelImage

    if isinstance(data, (str, os.PathLike)):
        p = Path(data)
        if p.suffix.lower() == ".npy":
            raw_arr = np.load(p)
            if raw_arr.ndim != 3:
                raise ValueError(f"Expected a 3-D array in '{p}', got shape {raw_arr.shape}")
            return (
                _coerce_phase_array(raw_arr, source_desc=f"'{p}'"),
                _normalize_voxel_size(voxel_size),
            )
        if _is_zarr_path(p):
            zarr_arr, meta_vz = _read_zarr_for_phase_solver(p)
            vz = (
                _normalize_voxel_size(voxel_size)
                if voxel_size is not None
                else (meta_vz if meta_vz is not None else (1.0, 1.0, 1.0))
            )
            return _coerce_phase_array(zarr_arr, source_desc=f"'{p}'"), vz
        _, img = read_image(p, voxel_size=voxel_size)
        return np.asarray(img, dtype=np.int32), img.voxel_size

    if isinstance(data, PureVoxelImage):
        vz = data.voxel_size if voxel_size is None else _normalize_voxel_size(voxel_size)
        return np.asarray(data, dtype=np.int32), vz

    if hasattr(data, "to_numpy") and hasattr(data, "cell_size_xyz"):
        dx, dy, dz = data.cell_size_xyz
        vz = (
            (float(dz), float(dy), float(dx))
            if voxel_size is None
            else _normalize_voxel_size(voxel_size)
        )
        return np.asarray(data.to_numpy(), dtype=np.int32), vz

    ext_arr, ext_vz, ext_desc = _unwrap_external_volume(data, voxel_size)
    if ext_arr is not None:
        if ext_arr.ndim != 3:
            raise ValueError(f"Expected a 3-D volume from {ext_desc}, got shape {ext_arr.shape}")
        return _coerce_phase_array(ext_arr, source_desc=ext_desc), _normalize_voxel_size(ext_vz)

    if not isinstance(data, np.ndarray):
        raise TypeError("data must be a 3-D NumPy array, VoxelImage, VolumeProtocol/CIL/xarray volume, or file path")
    if data.ndim != 3:
        raise ValueError(f"Expected a 3-D array, got shape {data.shape}")
    return _coerce_phase_array(data, source_desc="NumPy array"), _normalize_voxel_size(voxel_size)


def _numpy_to_voxelimage(
    data: DataInputArg,
    max_grid_size: Union[int, str] = "auto",
    voxel_size: Optional[VoxelSizeArg] = None,
):
    """Convert a 3-D NumPy array, path, VolumeProtocol/CIL/xarray volume, or VoxelImage into a C++ VoxelImage."""
    from ._io import PureVoxelImage

    _core = _get_core()

    if isinstance(data, _core.VoxelImage):
        if voxel_size is None:
            return data
        dz, dy, dx = _normalize_voxel_size(voxel_size)
        return data.with_voxel_size(dx=dx, dy=dy, dz=dz)

    src_desc = "NumPy array"
    if isinstance(data, (str, os.PathLike)):
        p = Path(data)
        src_desc = f"'{p}'"
        if p.suffix.lower() == ".npy":
            data = np.load(p)
        elif _is_zarr_path(p):
            zarr_arr, meta_vz = _read_zarr_for_phase_solver(p)
            data = zarr_arr
            if voxel_size is None and meta_vz is not None:
                voxel_size = meta_vz
        else:
            _, img = read_image(p, voxel_size=voxel_size, max_grid_size=max_grid_size)
            return img

    if isinstance(data, PureVoxelImage):
        vz = data.voxel_size if voxel_size is None else _normalize_voxel_size(voxel_size)
        data = data.to_numpy()
        voxel_size = vz

    if not isinstance(data, np.ndarray):
        ext_arr, ext_vz, ext_desc = _unwrap_external_volume(data, voxel_size)
        if ext_arr is not None:
            data = ext_arr
            voxel_size = ext_vz
            src_desc = ext_desc

    if not isinstance(data, np.ndarray):
        raise TypeError("data must be a 3-D NumPy array, VoxelImage, VolumeProtocol/CIL/xarray volume, or file path")

    if data.ndim != 3:
        raise ValueError(f"Expected a 3-D array, got shape {data.shape}")

    if isinstance(max_grid_size, str) and max_grid_size.lower() == "auto":
        max_grid_size = _auto_grid_size(data.shape)

    dz, dy, dx = _normalize_voxel_size(voxel_size)
    arr = _coerce_phase_array(data, source_desc=src_desc)
    return _core.VoxelImage.from_numpy(arr, max_grid_size, dx=dx, dy=dy, dz=dz)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def volume_fraction(
    data: DataInputArg,
    phase: int,
    *,
    max_grid_size: Union[int, str] = "auto",
) -> VolumeFractionResult:
    """Compute the volume fraction of *phase* in a 3-D NumPy array, VoxelImage, or file."""
    _ensure_initialized()

    if _is_pure_python():
        from . import _solver

        arr, _ = _resolve_pure_input(data)
        pc, tc, frac = _solver.volume_fraction(arr, phase)
        return VolumeFractionResult(phase_count=pc, total_count=tc, fraction=frac)

    _core = _get_core()
    img = _numpy_to_voxelimage(data, max_grid_size)
    vf = _core.VolumeFraction(img, phase, 0)
    pc, tc = vf.value()
    frac = pc / tc if tc > 0 else 0.0
    return VolumeFractionResult(phase_count=pc, total_count=tc, fraction=frac)


def percolation_check(
    data: DataInputArg,
    phase: int,
    direction: Union[str, "Direction"] = "x",
    *,
    max_grid_size: Union[int, str] = "auto",
    verbose: int = 0,
) -> PercolationResult:
    """Check whether *phase* percolates across the domain in *direction*."""
    _ensure_initialized()

    if _is_pure_python():
        from . import _solver

        arr, _ = _resolve_pure_input(data)
        d = _parse_direction_int(direction)
        percolates, active_vf, _ = _solver.percolation_check(arr, phase, 2 - d)
        return PercolationResult(
            percolates=percolates,
            active_volume_fraction=active_vf,
            direction=_DIR_NAMES[d].upper(),
        )

    _core = _get_core()
    d = _parse_direction(direction)
    img = _numpy_to_voxelimage(data, max_grid_size)
    pc = _core.PercolationCheck(img, phase, d, verbose)
    return PercolationResult(
        percolates=pc.percolates,
        active_volume_fraction=pc.active_volume_fraction,
        direction=_core.PercolationCheck.direction_string(d),
    )


def tortuosity(
    data: DataInputArg,
    phase: Optional[int] = None,
    direction: Union[str, "Direction"] = "x",
    solver: Union[str, "SolverType"] = "auto",
    *,
    voxel_size: Optional[VoxelSizeArg] = None,
    phase_diffusivities: Optional[Mapping[int, float]] = None,
    bc_inlet_outlet: Union[str, "BCType"] = "DirichletExternal",
    return_field: bool = False,
    return_flux: bool = False,
    write_plotfile: bool = False,
    plotfile_nfiles: Optional[int] = None,
    preconditioner: Union[str, "PrecondType"] = "smg",
    max_grid_size: Union[int, str] = "auto",
    results_path: str = ".",
    verbose: int = 0,
    mlmg_eps: Optional[float] = None,
    mlmg_maxiter: Optional[int] = None,
    mlmg_max_coarsening_level: Optional[int] = None,
    mlmg_precision: Union[str, "MLMGPrecision"] = "float64",
    hypre_eps: Optional[float] = None,
    hypre_maxiter: Optional[int] = None,
) -> TortuosityResult:
    """Compute steady-state tortuosity and effective diffusivity along *direction*."""
    phase_map = _normalize_phase_diffusivities(phase_diffusivities)
    if phase is None and not phase_map:
        raise TypeError(
            "tortuosity() missing required argument: 'phase' "
            "(pass e.g. phase=0 or phase=1, or specify phase_diffusivities={...})"
        )
    _normalize_mlmg_precision(mlmg_precision)
    bc_norm = _normalize_bc_inlet_outlet(bc_inlet_outlet)
    if plotfile_nfiles is not None and int(plotfile_nfiles) <= 0:
        raise ValueError(f"plotfile_nfiles must be > 0, got {plotfile_nfiles}")
    eff_phase = int(phase) if phase is not None else int(next(iter(phase_map)))
    _ensure_initialized()

    solver_is_pure = isinstance(solver, str) and solver.strip().lower() in (
        "pure",
        "pure-python",
        "pure_python",
        "scipy",
    )
    if _is_pure_python() or solver_is_pure:
        from . import _solver
        from ._io import write_amrex_plotfile

        if bc_norm == "DirichletPhaseBoundary":
            raise ValueError(
                "DirichletPhaseBoundary requires the compiled C++/HYPRE backend."
            )
        arr, vz = _resolve_pure_input(data, voxel_size=voxel_size)
        d = _parse_direction_int(direction)
        need_field = bool(return_field or write_plotfile)
        tol_py = float(hypre_eps if hypre_eps is not None else (mlmg_eps if mlmg_eps is not None else 1e-9))
        maxiter_py = int(hypre_maxiter if hypre_maxiter is not None else (mlmg_maxiter if mlmg_maxiter is not None else 2000))
        result = _solver.solve_tortuosity(
            arr,
            phase=eff_phase,
            direction=2 - d,
            tol=tol_py,
            maxiter=maxiter_py,
            voxel_size=vz,
            phase_diffusivities=phase_map if phase_map else None,
            return_field=need_field,
            return_flux=bool(return_flux),
            bc_inlet_outlet=bc_norm,
        )
        if not result["solver_converged"]:
            raise ConvergenceError(
                f"Solver did not converge after {result['iterations']} "
                f"iterations (residual={result['residual_norm']:.2e})"
            )
        plt_path: Optional[str] = None
        if write_plotfile:
            _, _, active_mask = _solver.percolation_check(
                arr, eff_phase, 2 - d, phase_diffusivities=phase_map if phase_map else None
            )
            is_mlmg = isinstance(solver, str) and solver.strip().lower() in ("auto", "mlmg")
            subdir = f"tortuosity_mlmg_{d}" if is_mlmg else f"tortuosity_solution_{d}"
            plot_fields: dict[str, np.ndarray] = {
                "solution_potential": result["solution_field"],
                "phase_id": arr.astype(np.float64),
                "active_mask": active_mask.astype(np.float64),
            }
            if return_flux and result["flux_field"] is not None:
                f_zyx = result["flux_field"]
                plot_fields["flux_x"] = f_zyx[..., 2]
                plot_fields["flux_y"] = f_zyx[..., 1]
                plot_fields["flux_z"] = f_zyx[..., 0]
                plot_fields["flux_magnitude"] = result["flux_magnitude"]
            out_dir = write_amrex_plotfile(
                Path(results_path) / subdir,
                plot_fields,
                voxel_size=vz,
            )
            plt_path = str(out_dir)

        if phase_map:
            vf_pure = float(
                np.mean(
                    np.isin(arr, [pid for pid, coeff in phase_map.items() if coeff > 0.0])
                )
            )
        else:
            vf_pure = float(np.mean(arr == eff_phase))

        return TortuosityResult(
            tortuosity=result["tortuosity"],
            solver_converged=result["solver_converged"],
            iterations=result["iterations"],
            residual_norm=result["residual_norm"],
            flux_in=result["flux_in"],
            flux_out=result["flux_out"],
            active_volume_fraction=result["active_volume_fraction"],
            solution_field=result["solution_field"] if return_field else None,
            effective_diffusivity=result["effective_diffusivity"],
            plotfile_path=plt_path,
            flux_field=result["flux_field"] if return_flux else None,
            flux_magnitude=result["flux_magnitude"] if return_flux else None,
            volume_fraction=vf_pure,
        )

    # --- C++ backend path ---
    _core = _get_core()
    if plotfile_nfiles is not None:
        _core.set_plotfile_nfiles(int(plotfile_nfiles))
    d = _parse_direction(direction)
    d_int = _parse_direction_int(direction)
    solver_is_auto = isinstance(solver, str) and solver.strip().lower() == "auto"
    if bc_norm in ("DirichletCellCenter", "DirichletPhaseBoundary"):
        if solver_is_auto:
            st = _core.SolverType.PCG
        else:
            st = _parse_solver(solver)
            if st == "mlmg":
                raise ValueError(
                    f"TortuosityMLMG implements half-cell outer-face Dirichlet BCs only; "
                    f"use solver='pcg' or 'flexgmres' for bc_inlet_outlet='{bc_norm}'."
                )
    else:
        st = _parse_solver(solver)
    img = _numpy_to_voxelimage(data, max_grid_size, voxel_size=voxel_size)

    if phase_map:
        vf_val = sum(
            _core.VolumeFraction(img, pid, 0).value_vf()
            for pid, coeff in phase_map.items()
            if coeff > 0.0
        )
    else:
        vf_val = _core.VolumeFraction(img, eff_phase, 0).value_vf()

    if vf_val <= 0.0:
        dir_name = _core.PercolationCheck.direction_string(d)
        raise PercolationError(
            f"Phase {eff_phase} does not percolate in the {dir_name} direction. "
            f"The Krylov solver cannot converge when the conducting phase is "
            f"disconnected between the inlet and outlet faces."
        )

    if write_plotfile:
        if _core.is_io_rank():
            Path(results_path).mkdir(parents=True, exist_ok=True)
        if _core.mpi_ranks() > 1:
            _core.mpi_bcast_double(0.0)

    if st == "mlmg":
        mlmg_kwargs: dict[str, Any] = {"precision": _parse_mlmg_precision(mlmg_precision)}
        if mlmg_eps is not None:
            mlmg_kwargs["eps"] = float(mlmg_eps)
        if mlmg_maxiter is not None:
            mlmg_kwargs["maxiter"] = int(mlmg_maxiter)
        if mlmg_max_coarsening_level is not None:
            mlmg_kwargs["max_coarsening_level"] = int(mlmg_max_coarsening_level)
        if phase_map:
            mlmg_kwargs["phase_coeffs"] = phase_map
        solver_obj = _core.TortuosityMLMG(
            img,
            vf_val,
            eff_phase,
            d,
            results_path,
            0.0,
            1.0,
            verbose,
            bool(write_plotfile),
            **mlmg_kwargs,
        )
        plt_subdir = f"tortuosity_mlmg_{d_int}"
    else:
        pc = _parse_preconditioner(preconditioner)
        bc_enum = _parse_bc_inlet_outlet(bc_inlet_outlet)
        solver_obj = _core.TortuosityHypre(
            img,
            vf_val,
            eff_phase,
            d,
            st,
            results_path,
            0.0,
            1.0,
            verbose,
            bool(write_plotfile),
            pc,
            phase_map,
            bc_enum,
            float(hypre_eps) if hypre_eps is not None else None,
            int(hypre_maxiter) if hypre_maxiter is not None else None,
        )
        plt_subdir = f"tortuosity_solution_{d_int}"

    if write_plotfile and return_flux:
        solver_obj.set_write_flux_field(True)

    if solver_obj.active_volume_fraction <= 0.0:
        dir_name = _core.PercolationCheck.direction_string(d)
        raise PercolationError(
            f"Phase {eff_phase} does not percolate in the {dir_name} direction. "
            f"The Krylov solver cannot converge when the conducting phase is "
            f"disconnected between the inlet and outlet faces."
        )

    try:
        tau = solver_obj.value()
    except RuntimeError as exc:
        raise ConvergenceError(str(exc)) from exc

    if not solver_obj.solver_converged:
        solver_name = "MLMG" if st == "mlmg" else "HYPRE"
        raise ConvergenceError(
            f"{solver_name} solver did not converge after {solver_obj.iterations} "
            f"iterations (residual={solver_obj.residual_norm:.2e})"
        )

    field = solver_obj.solution_field() if return_field else None
    flux_zyx_cpp: Optional[np.ndarray] = None
    flux_mag_cpp: Optional[np.ndarray] = None
    if return_flux:
        flux_zyx_cpp, flux_mag_cpp = solver_obj.flux_field()
    plt_path_cpp = str(Path(results_path) / plt_subdir) if write_plotfile else None

    return TortuosityResult(
        tortuosity=tau,
        solver_converged=solver_obj.solver_converged,
        iterations=solver_obj.iterations,
        residual_norm=solver_obj.residual_norm,
        flux_in=solver_obj.flux_in,
        flux_out=solver_obj.flux_out,
        active_volume_fraction=solver_obj.active_volume_fraction,
        solution_field=field,
        effective_diffusivity=float(solver_obj.effective_diffusivity),
        plotfile_path=plt_path_cpp,
        flux_field=flux_zyx_cpp,
        flux_magnitude=flux_mag_cpp,
        volume_fraction=float(vf_val),
    )


def tortuosity_all(
    data: DataInputArg,
    phase: Optional[int] = None,
    solver: Union[str, "SolverType"] = "auto",
    *,
    directions: Sequence[Union[str, "Direction"]] = ("x", "y", "z"),
    strict: bool = False,
    voxel_size: Optional[VoxelSizeArg] = None,
    phase_diffusivities: Optional[Mapping[int, float]] = None,
    return_field: bool = False,
    return_flux: bool = False,
    write_plotfile: bool = False,
    plotfile_nfiles: Optional[int] = None,
    preconditioner: Union[str, "PrecondType"] = "smg",
    max_grid_size: Union[int, str] = "auto",
    results_path: str = ".",
    verbose: int = 0,
    mlmg_eps: Optional[float] = None,
    mlmg_maxiter: Optional[int] = None,
    mlmg_max_coarsening_level: Optional[int] = None,
    mlmg_precision: Union[str, "MLMGPrecision"] = "float64",
) -> dict[str, Optional[TortuosityResult]]:
    """Compute steady-state tortuosity across cardinal directions ``('x', 'y', 'z')``."""
    phase_map = _normalize_phase_diffusivities(phase_diffusivities)
    if phase is None and not phase_map:
        raise TypeError(
            "tortuosity_all() missing required argument: 'phase' "
            "(pass e.g. phase=0 or phase=1, or specify phase_diffusivities={...})"
        )
    _normalize_mlmg_precision(mlmg_precision)
    _ensure_initialized()

    if _is_pure_python():
        arr, vz = _resolve_pure_input(data, voxel_size=voxel_size)
        staged: DataInputArg = arr
        effective_vz: Optional[VoxelSizeArg] = vz
    else:
        staged = _numpy_to_voxelimage(data, max_grid_size, voxel_size=voxel_size)
        effective_vz = None

    results: dict[str, Optional[TortuosityResult]] = {}
    for d in directions:
        d_int = _parse_direction_int(d)
        key = _DIR_NAMES[d_int]
        try:
            results[key] = tortuosity(
                staged,
                phase=phase,
                direction=key,
                solver=solver,
                voxel_size=effective_vz,
                phase_diffusivities=phase_diffusivities,
                return_field=return_field,
                return_flux=return_flux,
                write_plotfile=write_plotfile,
                plotfile_nfiles=plotfile_nfiles,
                preconditioner=preconditioner,
                max_grid_size=max_grid_size,
                results_path=results_path,
                verbose=verbose,
                mlmg_eps=mlmg_eps,
                mlmg_maxiter=mlmg_maxiter,
                mlmg_max_coarsening_level=mlmg_max_coarsening_level,
                mlmg_precision=mlmg_precision,
            )
        except PercolationError:
            if strict:
                raise
            results[key] = None
    return results


def effective_diffusivity(
    data: DataInputArg,
    phase: Optional[int] = None,
    *,
    voxel_size: Optional[VoxelSizeArg] = None,
    phase_diffusivities: Optional[Mapping[int, float]] = None,
    solver: Union[str, "SolverType"] = "auto",
    return_fields: bool = False,
    write_plotfile: bool = False,
    plotfile_nfiles: Optional[int] = None,
    max_grid_size: Union[int, str] = "auto",
    results_path: str = ".",
    verbose: int = 0,
    mlmg_eps: Optional[float] = None,
    mlmg_maxiter: Optional[int] = None,
    mlmg_max_coarsening_level: Optional[int] = None,
    mlmg_precision: Union[str, "MLMGPrecision"] = "float64",
) -> EffectiveDiffusivityResult:
    """Compute the full 3x3 homogenised effective-diffusivity tensor ``D_eff``."""
    phase_map = _normalize_phase_diffusivities(phase_diffusivities)
    if phase is None and not phase_map:
        raise TypeError(
            "effective_diffusivity() missing required argument: 'phase' "
            "(pass e.g. phase=0 or phase=1, or specify phase_diffusivities={...})"
        )
    _normalize_mlmg_precision(mlmg_precision)
    if plotfile_nfiles is not None and int(plotfile_nfiles) <= 0:
        raise ValueError(f"plotfile_nfiles must be > 0, got {plotfile_nfiles}")
    eff_phase = int(phase) if phase is not None else int(next(iter(phase_map)))
    _ensure_initialized()

    if _is_pure_python():
        from . import _solver
        from ._io import write_amrex_plotfile

        arr, vz = _resolve_pure_input(data, voxel_size=voxel_size)
        need_chi = bool(return_fields or write_plotfile)
        raw = _solver.solve_effective_diffusivity(
            arr,
            phase=eff_phase,
            voxel_size=vz,
            phase_diffusivities=phase_map if phase_map else None,
            return_chi=need_chi,
        )
        if not raw["converged"]:
            raise ConvergenceError(
                f"Effective diffusivity cell-problem solver failed to converge "
                f"(residuals={raw['residuals']})"
            )
        plt_paths: Optional[dict[str, str]] = None
        if write_plotfile:
            if phase_map:
                active_mask = np.isin(
                    arr, [pid for pid, coeff in phase_map.items() if coeff > 0.0]
                ).astype(np.float64)
            else:
                active_mask = (arr == eff_phase).astype(np.float64)
            chi_map = raw["chi"]
            plt_paths = {}
            for d_idx, axis_name in enumerate(("x", "y", "z")):
                out_dir = write_amrex_plotfile(
                    Path(results_path) / f"effdiff_chi_dir{d_idx}",
                    {
                        "chi_k": chi_map[axis_name],
                        "active_mask_from_solver": active_mask,
                    },
                    voxel_size=vz,
                )
                plt_paths[axis_name] = str(out_dir)

        return EffectiveDiffusivityResult(
            tensor=np.asarray(raw["tensor"], dtype=np.float64),
            active_volume_fraction=float(raw["active_volume_fraction"]),
            solver_converged=bool(raw["converged"]),
            iterations=tuple(int(i) for i in raw["iterations"]),
            residuals=tuple(float(r) for r in raw["residuals"]),
            corrector_fields=raw.get("chi") if return_fields else None,
            plotfile_paths=plt_paths,
        )

    _core = _get_core()
    if plotfile_nfiles is not None:
        _core.set_plotfile_nfiles(int(plotfile_nfiles))
    parsed_solver = _parse_solver(solver)
    use_mlmg = parsed_solver == "mlmg"
    hypre_st = _core.SolverType.FlexGMRES if use_mlmg else parsed_solver
    eff_eps = float(mlmg_eps) if mlmg_eps is not None else 1.0e-8
    eff_maxiter = int(mlmg_maxiter) if mlmg_maxiter is not None else 200
    eff_coarsen = int(mlmg_max_coarsening_level) if mlmg_max_coarsening_level is not None else 30
    eff_prec = _parse_mlmg_precision(mlmg_precision)

    img = _numpy_to_voxelimage(data, max_grid_size, voxel_size=voxel_size)
    if write_plotfile:
        if _core.is_io_rank():
            Path(results_path).mkdir(parents=True, exist_ok=True)
        if _core.mpi_ranks() > 1:
            _core.mpi_bcast_double(0.0)
    raw = _core.compute_effective_diffusivity_tensor(
        img,
        phase_id=eff_phase,
        solver_type=hypre_st,
        results_path=results_path,
        verbose=verbose,
        write_plotfile=bool(write_plotfile),
        phase_coeffs=phase_map,
        return_chi=return_fields,
        use_mlmg=use_mlmg,
        mlmg_eps=eff_eps,
        mlmg_maxiter=eff_maxiter,
        mlmg_max_coarsening_level=eff_coarsen,
        mlmg_precision=eff_prec,
    )
    if not raw["converged"]:
        solver_label = "MLMG" if use_mlmg else "HYPRE"
        raise ConvergenceError(
            f"Effective diffusivity {solver_label} cell-problem solver failed to converge "
            f"(iterations={raw['iterations']}, residuals={raw['residuals']})"
        )
    plt_paths_cpp: Optional[dict[str, str]] = None
    if write_plotfile:
        plt_paths_cpp = {
            axis_name: str(Path(results_path) / f"effdiff_chi_dir{d_idx}")
            for d_idx, axis_name in enumerate(("x", "y", "z"))
        }

    return EffectiveDiffusivityResult(
        tensor=np.asarray(raw["tensor"], dtype=np.float64),
        active_volume_fraction=float(raw["active_volume_fraction"]),
        solver_converged=bool(raw["converged"]),
        iterations=tuple(int(i) for i in raw["iterations"]),
        residuals=tuple(float(r) for r in raw["residuals"]),
        corrector_fields=dict(raw["chi"]) if return_fields else None,
        plotfile_paths=plt_paths_cpp,
    )


def specific_surface_area(
    data: DataInputArg,
    phase_a: int = 0,
    phase_b: int = 1,
    *,
    voxel_size: Optional[VoxelSizeArg] = None,
    boundary_padding: int = 0,
    active_only: bool = False,
    direction: Union[str, "Direction"] = "x",
    active_phase: Optional[int] = None,
    max_grid_size: Union[int, str] = "auto",
) -> SpecificSurfaceAreaResult:
    """Compute interfacial specific surface area between *phase_a* and *phase_b*.

    When ``active_only=True``, only interfaces whose *active_phase* side (defaults
    to *phase_a*) belongs to a 6-connected cluster percolating across *direction*
    are counted (electrochemically active interfacial surface area).
    """
    _ensure_initialized()
    if boundary_padding < 0:
        raise ValueError(f"boundary_padding must be >= 0, got {boundary_padding}")
    eff_act_phase = int(phase_a) if active_phase is None else int(active_phase)
    if eff_act_phase not in (int(phase_a), int(phase_b)):
        raise ValueError(
            f"active_phase must equal phase_a ({phase_a}) or phase_b ({phase_b}), got {eff_act_phase}"
        )
    d_int = _parse_direction_int(direction)

    if _is_pure_python():
        from . import _solver

        arr, vz = _resolve_pure_input(data, voxel_size=voxel_size)
        act_mask_np: Optional[np.ndarray] = None
        if active_only:
            _, _, act_mask_np = _solver.percolation_check(arr, eff_act_phase, 2 - d_int)
        raw = _solver.specific_surface_area(
            arr,
            phase_a=phase_a,
            phase_b=phase_b,
            voxel_size=vz,
            boundary_padding=boundary_padding,
            active_mask=act_mask_np,
            active_phase=eff_act_phase,
        )
        return SpecificSurfaceAreaResult(
            ssa=raw["ssa"],
            ssa_corrected=raw["ssa_corrected"],
            ssa_voxel=raw["ssa_voxel"],
            ssa_voxel_corrected=raw["ssa_voxel_corrected"],
            face_count=raw["face_count"],
            total_count=raw["total_count"],
            face_counts_xyz=raw["face_counts_xyz"],
        )

    _core = _get_core()
    img = _numpy_to_voxelimage(data, max_grid_size, voxel_size=voxel_size)
    dom_shape = img.shape  # (nz, ny, nx)
    if boundary_padding > 0 and any(s <= 2 * boundary_padding for s in dom_shape):
        raise ValueError(
            f"boundary_padding={boundary_padding} is too large for domain of shape {dom_shape}"
        )

    pc_obj = None
    if active_only:
        d_enum = _parse_direction(_DIR_NAMES[d_int])
        pc_obj = _core.PercolationCheck(img, eff_act_phase, d_enum, 0)

    calc = _core.SpecificSurfaceArea(
        img,
        phase_a=phase_a,
        phase_b=phase_b,
        comp=0,
        boundary_padding=boundary_padding,
        percolation=pc_obj,
        active_phase=eff_act_phase,
    )
    (fx, fy, fz), tc = calc.direction_face_counts()
    fc = int(fx + fy + fz)
    ssa_vox = float(fc) / float(tc) if tc > 0 else 0.0
    dx, dy, dz = img.cell_size_xyz
    ssa_phys = (fx / dx + fy / dy + fz / dz) / float(tc) if tc > 0 else 0.0

    return SpecificSurfaceAreaResult(
        ssa=float(ssa_phys),
        ssa_corrected=(2.0 / 3.0) * float(ssa_phys),
        ssa_voxel=ssa_vox,
        ssa_voxel_corrected=(2.0 / 3.0) * ssa_vox,
        face_count=fc,
        total_count=int(tc),
        face_counts_xyz=(int(fx), int(fy), int(fz)),
    )


def connected_components(
    data: DataInputArg,
    phase: int,
    *,
    return_labels: bool = False,
    max_grid_size: Union[int, str] = "auto",
    verbose: int = 0,
) -> ConnectedComponentsResult:
    """Label 6-connected components of *phase*."""
    _ensure_initialized()

    if _is_pure_python():
        from . import _solver

        arr, _ = _resolve_pure_input(data)
        n_comp, vols, labels = _solver.connected_components(
            arr, phase=phase, return_labels=return_labels
        )
        return ConnectedComponentsResult(
            num_components=n_comp,
            volumes=vols,
            labels=labels,
        )

    _core = _get_core()
    img = _numpy_to_voxelimage(data, max_grid_size)
    ccl = _core.ConnectedComponents(img, phase_id=phase, verbose=verbose)
    vols = np.asarray(ccl.component_volumes, dtype=np.int64)
    labels = ccl.label_field() if return_labels else None
    return ConnectedComponentsResult(
        num_components=int(ccl.num_components),
        volumes=vols,
        labels=labels,
    )


def particle_size_distribution(
    data: DataInputArg,
    phase: int,
    *,
    voxel_size: Optional[VoxelSizeArg] = None,
    max_grid_size: Union[int, str] = "auto",
    verbose: int = 0,
) -> ParticleSizeDistributionResult:
    """Compute equivalent-sphere radii ``R = (3V / (4*pi))^(1/3)`` of 6-connected components."""
    _ensure_initialized()

    if _is_pure_python():
        from . import _solver

        arr, vz = _resolve_pure_input(data, voxel_size=voxel_size)
        raw = _solver.particle_size_distribution(arr, phase=phase, voxel_size=vz)
        return ParticleSizeDistributionResult(
            num_particles=raw["num_particles"],
            mean_radius=raw["mean_radius"],
            radii=raw["radii"],
            volumes=raw["volumes"],
            radii_voxels=raw["radii_voxels"],
            volumes_voxels=raw["volumes_voxels"],
        )

    _core = _get_core()
    img = _numpy_to_voxelimage(data, max_grid_size, voxel_size=voxel_size)
    psd = _core.ParticleSizeDistribution(img, phase_id=phase, verbose=verbose)
    dx, dy, dz = img.cell_size_xyz
    cell_vol = float(dx * dy * dz)
    length_scale = cell_vol ** (1.0 / 3.0)

    radii_vox = np.asarray(psd.radii, dtype=np.float64)
    vols_vox = np.asarray(psd.volumes, dtype=np.int64)
    radii_phys = radii_vox * length_scale
    vols_phys = vols_vox.astype(np.float64) * cell_vol
    mean_r_phys = float(psd.mean_radius) * length_scale

    return ParticleSizeDistributionResult(
        num_particles=int(psd.num_particles),
        mean_radius=mean_r_phys,
        radii=radii_phys,
        volumes=vols_phys,
        radii_voxels=radii_vox,
        volumes_voxels=vols_vox,
    )


def through_thickness_profile(
    data: DataInputArg,
    phase: int,
    direction: Union[str, "Direction"] = "x",
    *,
    voxel_size: Optional[VoxelSizeArg] = None,
    max_grid_size: Union[int, str] = "auto",
) -> ThroughThicknessResult:
    """Compute slice-by-slice volume fraction profile of *phase* along *direction*."""
    _ensure_initialized()
    d_int = _parse_direction_int(direction)
    dir_label = _DIR_NAMES[d_int]

    if _is_pure_python():
        from . import _solver

        arr, vz = _resolve_pure_input(data, voxel_size=voxel_size)
        prof, pos = _solver.through_thickness_profile(
            arr, phase=phase, direction_xyz=d_int, voxel_size=vz
        )
        return ThroughThicknessResult(
            direction=dir_label,
            num_slices=int(len(prof)),
            profile=prof,
            positions=pos,
        )

    _core = _get_core()
    d_enum = _parse_direction(dir_label)
    img = _numpy_to_voxelimage(data, max_grid_size, voxel_size=voxel_size)
    ttp = _core.ThroughThicknessProfile(img, phase_id=phase, dir=d_enum, comp=0)
    prof = np.asarray(ttp.volume_fraction_profile, dtype=np.float64)
    cs_xyz = img.cell_size_xyz
    h = float(cs_xyz[d_int])
    pos = (np.arange(len(prof), dtype=np.float64) + 0.5) * h
    return ThroughThicknessResult(
        direction=dir_label,
        num_slices=int(ttp.num_slices),
        profile=prof,
        positions=pos,
    )


def _summarize_rev_records(
    records: list[dict], csv_path: Optional[str]
) -> REVStudyResult:
    seen_sizes: list[int] = []
    grouped: dict[int, list[np.ndarray]] = {}
    for rec in records:
        sz = int(rec["target_size"])
        if sz not in grouped:
            seen_sizes.append(sz)
            grouped[sz] = []
        grouped[sz].append(
            np.array([rec["D_xx"], rec["D_yy"], rec["D_zz"]], dtype=np.float64)
        )

    mean_diag: dict[int, np.ndarray] = {}
    std_diag: dict[int, np.ndarray] = {}
    for sz in seen_sizes:
        arr = np.vstack(grouped[sz])
        mean_diag[sz] = np.mean(arr, axis=0)
        std_diag[sz] = np.std(arr, axis=0)

    return REVStudyResult(
        sizes=seen_sizes,
        samples=records,
        mean_diagonal=mean_diag,
        std_diagonal=std_diag,
        csv_path=csv_path,
    )


def rev_study(
    data: DataInputArg,
    sizes: Sequence[int],
    phase: Optional[int] = None,
    *,
    num_samples: int = 3,
    voxel_size: Optional[VoxelSizeArg] = None,
    solver: Union[str, "SolverType"] = "auto",
    csv_path: Optional[str] = None,
    resume: bool = False,
    max_grid_size: Union[int, str] = "auto",
    verbose: int = 0,
    mlmg_eps: Optional[float] = None,
    mlmg_maxiter: Optional[int] = None,
    mlmg_max_coarsening_level: Optional[int] = None,
    mlmg_precision: Union[str, "MLMGPrecision"] = "float64",
) -> REVStudyResult:
    """Run a Representative Elementary Volume (REV) convergence study."""
    if phase is None:
        raise TypeError(
            "rev_study() missing required argument: 'phase' (pass e.g. phase=0 or phase=1)"
        )
    _normalize_mlmg_precision(mlmg_precision)
    eff_phase = int(phase)
    _ensure_initialized()
    size_list = [int(s) for s in sizes if int(s) > 0]
    if not size_list:
        return REVStudyResult(
            sizes=[], samples=[], mean_diagonal={}, std_diagonal={}, csv_path=csv_path
        )

    if _is_pure_python():
        from . import _solver

        arr, vz = _resolve_pure_input(data, voxel_size=voxel_size)
        records = _solver.rev_study(
            arr,
            sizes=size_list,
            num_samples=num_samples,
            phase=eff_phase,
            voxel_size=vz,
            csv_path=csv_path,
            resume=bool(resume),
        )
        return _summarize_rev_records(records, csv_path)

    _core = _get_core()
    parsed_solver = _parse_solver(solver)
    use_mlmg = parsed_solver == "mlmg"
    hypre_st = _core.SolverType.FlexGMRES if use_mlmg else parsed_solver
    eff_eps = float(mlmg_eps) if mlmg_eps is not None else 1.0e-8
    eff_maxiter = int(mlmg_maxiter) if mlmg_maxiter is not None else 200
    eff_coarsen = int(mlmg_max_coarsening_level) if mlmg_max_coarsening_level is not None else 30
    eff_prec = _parse_mlmg_precision(mlmg_precision)

    img = _numpy_to_voxelimage(data, max_grid_size, voxel_size=voxel_size)
    box_sz = 32 if isinstance(max_grid_size, str) else int(max_grid_size)

    def _parse_csv_text(csv_text: str) -> list[dict]:
        rows: list[dict] = []
        if not csv_text.strip():
            return rows
        reader = csv.DictReader(csv_text.splitlines())
        for r in reader:
            dxx = float(r["D_xx"])
            dyy = float(r["D_yy"])
            dzz = float(r["D_zz"])
            dxy = float(r["D_xy"])
            dxz = float(r["D_xz"])
            dyz = float(r["D_yz"])
            tensor = np.array(
                [[dxx, dxy, dxz], [dxy, dyy, dyz], [dxz, dyz, dzz]],
                dtype=np.float64,
            )
            rows.append(
                {
                    "sample": int(r["SampleNo"]),
                    "seed_xyz": (int(r["SeedX"]), int(r["SeedY"]), int(r["SeedZ"])),
                    "target_size": int(r["REV_Size_Target"]),
                    "actual_size_xyz": (
                        int(r["ActualSizeX"]),
                        int(r["ActualSizeY"]),
                        int(r["ActualSizeZ"]),
                    ),
                    "D_xx": dxx,
                    "D_yy": dyy,
                    "D_zz": dzz,
                    "D_xy": dxy,
                    "D_xz": dxz,
                    "D_yz": dyz,
                    "tensor": tensor,
                }
            )
        return rows

    if csv_path is not None:
        target_p = Path(csv_path)
        target_p.parent.mkdir(parents=True, exist_ok=True)
        _written, csv_content = _core.run_rev_study(
            img,
            sizes=size_list,
            num_samples=num_samples,
            phase_id=eff_phase,
            box_size=box_sz,
            solver_type=hypre_st,
            results_path=str(target_p.parent),
            csv_filename=target_p.name,
            verbose=verbose,
            write_plotfiles=False,
            use_mlmg=use_mlmg,
            mlmg_eps=eff_eps,
            mlmg_maxiter=eff_maxiter,
            mlmg_max_coarsening_level=eff_coarsen,
            mlmg_precision=eff_prec,
            resume=bool(resume),
        )
        records = _parse_csv_text(csv_content)
        return _summarize_rev_records(records, str(target_p))

    with tempfile.TemporaryDirectory() as tmpdir:
        _written, csv_content = _core.run_rev_study(
            img,
            sizes=size_list,
            num_samples=num_samples,
            phase_id=eff_phase,
            box_size=box_sz,
            solver_type=hypre_st,
            results_path=tmpdir,
            csv_filename="rev_study_Deff.csv",
            verbose=verbose,
            write_plotfiles=False,
            use_mlmg=use_mlmg,
            mlmg_eps=eff_eps,
            mlmg_maxiter=eff_maxiter,
            mlmg_max_coarsening_level=eff_coarsen,
            mlmg_precision=eff_prec,
            resume=False,
        )
        records = _parse_csv_text(csv_content)
    return _summarize_rev_records(records, None)


def _normalize_electrode_role(electrode: str) -> str:
    elec = electrode.strip().lower()
    if elec not in ("negative", "positive", "separator"):
        raise ValueError(
            f"electrode must be 'negative', 'positive', or 'separator', got {electrode!r}"
        )
    return elec


def _bruggeman_from_ratio(transport_efficiency: float, volume_fraction_val: float) -> float:
    """Compute Bruggeman exponent ``b`` from ``transport_efficiency = porosity ** b``."""
    if (
        0.0 < volume_fraction_val < 1.0
        and transport_efficiency > 0.0
        and math.isfinite(transport_efficiency)
    ):
        return float(math.log(transport_efficiency) / math.log(volume_fraction_val))
    return 0.0


def _stage_electrochem_input(
    data: DataInputArg,
    voxel_size: Optional[VoxelSizeArg] = None,
    max_grid_size: Union[int, str] = "auto",
) -> tuple[Any, tuple[int, int, int], tuple[float, float, float], bool]:
    """Stage *data* once for multi-property electrochemistry workflows.

    Returns ``(staged_img, (nz, ny, nx), (dz, dy, dx), has_physical_voxel_size)``.
    For OME-Zarr store paths with calibrated spatial units (e.g. ``'micrometer'``),
    converts physical voxel sizes to SI metres (``'m'``) when *voxel_size* is ``None``
    so ``[m]``-denominated PyBaMM / BPX outputs match in-memory ``VolumeProtocol`` inputs.
    """
    _ensure_initialized()
    eff_voxel_size = voxel_size
    zarr_calibrated_m = False
    if eff_voxel_size is None and isinstance(data, (str, os.PathLike)):
        p = Path(data)
        if _is_zarr_path(p):
            from ._io import _peek_zarr_default_label_key, _try_zarr_spacing_in_metres

            lbl = _peek_zarr_default_label_key(p)
            vz_m = _try_zarr_spacing_in_metres(p, label_key=lbl)
            if vz_m is not None:
                eff_voxel_size = vz_m
                zarr_calibrated_m = True

    if _is_pure_python():
        from ._io import PureVoxelImage

        arr, vz = _resolve_pure_input(data, voxel_size=eff_voxel_size)
        staged = PureVoxelImage(arr, dx=float(vz[2]), dy=float(vz[1]), dz=float(vz[0]))
        nz, ny, nx = (int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2]))
        has_phys = (
            (voxel_size is not None)
            or zarr_calibrated_m
            or (tuple(vz) != (1.0, 1.0, 1.0))
        )
        return staged, (nz, ny, nx), tuple(float(v) for v in vz), has_phys

    img = _numpy_to_voxelimage(data, max_grid_size=max_grid_size, voxel_size=eff_voxel_size)
    nz, ny, nx = (int(img.shape[0]), int(img.shape[1]), int(img.shape[2]))
    dx, dy, dz = img.cell_size_xyz
    vz_zyx = (float(dz), float(dy), float(dx))
    has_phys = (
        (voxel_size is not None)
        or zarr_calibrated_m
        or (vz_zyx != (1.0, 1.0, 1.0))
    )
    return img, (nz, ny, nx), vz_zyx, has_phys


def to_pybamm_parameters(
    data: DataInputArg,
    *,
    electrolyte_phase: int,
    solid_phase: Optional[int] = None,
    electrode: str = "negative",
    direction: Union[str, "Direction"] = "x",
    voxel_size: Optional[VoxelSizeArg] = None,
    solver: Union[str, "SolverType"] = "auto",
    tortuosity_mode: str = "flow_through",
    inlet: str = "lo",
    electrode_source_mode: str = "pore_volume",
) -> dict[str, float]:
    """Compute an in-memory PyBaMM parameter dictionary directly from a 3-D microstructure.

    Keys follow standard PyBaMM DFN / SPM parameter conventions (e.g. ``Chen2020``,
    ``Marquis2019``) so the returned dictionary can be passed straight to
    ``pybamm.ParameterValues(...).update(params, check_already_exists=False)``.

    Set ``tortuosity_mode="electrode"`` (with ``inlet="lo"`` or ``"hi"`` denoting the
    open separator face and ``electrode_source_mode="pore_volume" | "interface_area"``)
    to parameterise the electrolyte Bruggeman exponent from blocking-electrode /
    symmetric-cell EIS tortuosity rather than two-ended flow-through.
    """
    elec = _normalize_electrode_role(electrode)
    d_int = _parse_direction_int(direction)
    dir_name = _DIR_NAMES[d_int]
    mode_norm = tortuosity_mode.strip().lower()
    if mode_norm not in ("flow_through", "electrode"):
        raise ValueError(
            f"tortuosity_mode must be 'flow_through' or 'electrode', got {tortuosity_mode!r}"
        )

    staged, (nz, ny, nx), (dz, dy, dx), has_phys_vz = _stage_electrochem_input(
        data, voxel_size=voxel_size
    )

    vf_e = volume_fraction(staged, phase=electrolyte_phase)
    if mode_norm == "electrode":
        et_e = electrode_tortuosity(
            staged,
            phase=electrolyte_phase,
            direction=dir_name,
            inlet=inlet,
            source_mode=electrode_source_mode,
            solver="mlmg" if str(solver).strip().lower() in ("auto", "mlmg") else "pure",
        )
        te_e = et_e._deff_ratio()
    else:
        tau_e = tortuosity(staged, phase=electrolyte_phase, direction=dir_name, solver=solver)
        te_e = tau_e._deff_ratio()
    b_e = _bruggeman_from_ratio(te_e, vf_e.fraction)

    elec_cap = elec.capitalize()
    sec_prefix = "Separator" if elec == "separator" else f"{elec_cap} electrode"

    params: dict[str, float] = {
        f"{sec_prefix} porosity": float(vf_e.fraction),
        f"{sec_prefix} Bruggeman coefficient (electrolyte)": float(b_e),
    }

    shape_xyz = (nx, ny, nz)
    pitch_xyz = (dx, dy, dz)
    if has_phys_vz:
        params[f"{sec_prefix} thickness [m]"] = float(shape_xyz[d_int]) * float(pitch_xyz[d_int])

    if solid_phase is not None and elec != "separator":
        vf_s = volume_fraction(staged, phase=solid_phase)
        params[f"{sec_prefix} active material volume fraction"] = float(vf_s.fraction)

        try:
            tau_s = tortuosity(staged, phase=solid_phase, direction=dir_name, solver=solver)
        except PercolationError:
            pass
        else:
            te_s = tau_s._deff_ratio()
            if 0.0 < vf_s.fraction < 1.0 and te_s > 0.0:
                params[f"{sec_prefix} Bruggeman coefficient (electrode)"] = _bruggeman_from_ratio(
                    te_s, vf_s.fraction
                )

        if has_phys_vz:
            psd = particle_size_distribution(staged, phase=solid_phase)
            if psd.num_particles > 0:
                params[f"{elec_cap} particle radius [m]"] = float(psd.mean_radius)

    return params


def export_bpx_json(
    data: DataInputArg,
    output_path: Optional[Union[str, os.PathLike]] = None,
    *,
    electrolyte_phase: int,
    solid_phase: Optional[int] = None,
    electrode: str = "negative",
    directions: Sequence[Union[str, "Direction"]] = ("x", "y", "z"),
    compute_deff_tensor: bool = False,
    voxel_size: Optional[VoxelSizeArg] = None,
    solver: Union[str, "SolverType"] = "auto",
    sample_id: Optional[str] = None,
    provenance_uri: Optional[str] = None,
) -> dict[str, Any]:
    """Export Faraday BPX & BattINFO-aligned microstructure JSON from a 3-D volume.

    Matches the structured ``openimpala`` / ``units`` / ``bpx`` / ``provenance``
    schema emitted by C++ ``ResultsJSON.H`` across both compiled and pure-Python
    backends. If *output_path* is provided, writes pretty-printed JSON to disk
    (on rank 0 under MPI) and returns the dictionary.
    """
    from . import __version__

    elec = _normalize_electrode_role(electrode)
    if isinstance(directions, (str, bytes)):
        dir_seq: Sequence[Union[str, "Direction"]] = [directions]  # type: ignore[list-item]
    else:
        dir_seq = list(directions)
    if not dir_seq:
        raise ValueError("directions must contain at least one axis ('x', 'y', or 'z')")

    norm_dirs: list[tuple[int, str, str]] = []
    seen_dirs: set[int] = set()
    for d in dir_seq:
        d_idx = _parse_direction_int(d)
        if d_idx not in seen_dirs:
            seen_dirs.add(d_idx)
            d_low = _DIR_NAMES[d_idx]
            norm_dirs.append((d_idx, d_low, d_low.upper()))

    staged, (nz, ny, nx), (dz, dy, dx), has_phys_vz = _stage_electrochem_input(
        data, voxel_size=voxel_size
    )
    input_label = os.fspath(data) if isinstance(data, (str, os.PathLike)) else "<in-memory>"
    box_sz = _auto_grid_size((nz, ny, nx))

    vf_e = volume_fraction(staged, phase=electrolyte_phase)

    deff_ratios: dict[str, float] = {}
    per_dir_results: dict[str, dict[str, Optional[float]]] = {}
    all_converged = True
    any_percolated = False

    for _, d_low, d_up in norm_dirs:
        try:
            t_res = tortuosity(staged, phase=electrolyte_phase, direction=d_low, solver=solver)
        except PercolationError:
            deff_ratios[d_up] = 0.0
            per_dir_results[d_up] = {"Deff_ratio": 0.0, "tortuosity": None}
        else:
            any_percolated = True
            all_converged = all_converged and bool(t_res.solver_converged)
            ratio = t_res._deff_ratio()
            deff_ratios[d_up] = ratio
            tau_val = (vf_e.fraction / ratio) if ratio > 0.0 else None
            per_dir_results[d_up] = {"Deff_ratio": ratio, "tortuosity": tau_val}

    if not any_percolated:
        raise PercolationError(
            f"Electrolyte phase {electrolyte_phase} does not percolate along any requested "
            f"direction ({[u for _, _, u in norm_dirs]})."
        )

    oi_block: dict[str, Any] = {
        "version": __version__,
        "physics_type": "Diffusion",
        "input_file": str(input_label),
        "phase_id": int(electrolyte_phase),
        "solver": str(solver),
        "converged": bool(all_converged),
        "grid": {
            "nx": nx,
            "ny": ny,
            "nz": nz,
            "box_size": int(box_sz),
        },
        "volume_fraction": float(vf_e.fraction),
        "results": per_dir_results,
    }

    if compute_deff_tensor:
        deff_res = effective_diffusivity(staged, phase=electrolyte_phase, solver=solver)
        labels = ("X", "Y", "Z")
        tensor_obj: dict[str, float] = {}
        for r_i in range(3):
            for c_i in range(3):
                tensor_obj[f"{labels[r_i]}{labels[c_i]}"] = float(deff_res.tensor[r_i, c_i])
        oi_block["deff_tensor"] = tensor_obj

    # Microstructure & solid-phase properties
    primary_d_idx = norm_dirs[0][0]
    shape_xyz = (nx, ny, nz)
    pitch_xyz = (dx, dy, dz)
    n_thick = shape_xyz[primary_d_idx]
    h_thick = pitch_xyz[primary_d_idx]
    cross_vox = (nx * ny * nz) // max(n_thick, 1)

    has_solid_b = False
    solid_b = 0.0
    vf_s_val: Optional[float] = None
    psd_res: Optional[ParticleSizeDistributionResult] = None
    ms_block: dict[str, Any] = {}

    if solid_phase is not None:
        vf_s = volume_fraction(staged, phase=solid_phase)
        vf_s_val = float(vf_s.fraction)
        ssa_res = specific_surface_area(
            staged, phase_a=electrolyte_phase, phase_b=solid_phase
        )
        ms_block["specific_surface_area"] = float(ssa_res.ssa_voxel_corrected)
        ms_block["specific_surface_area_raw"] = float(ssa_res.ssa_voxel)
        ms_block["phase_volume_fractions"] = {
            str(int(electrolyte_phase)): float(vf_e.fraction),
            str(int(solid_phase)): vf_s_val,
        }
        ms_block["macro_geometry"] = {
            "thickness_voxels": float(n_thick),
            "cross_section_voxels": float(cross_vox),
            "total_volume_voxels": float(nx * ny * nz),
        }

        if elec != "separator":
            solid_ratios: list[float] = []
            for _, d_low, _ in norm_dirs:
                try:
                    t_s = tortuosity(staged, phase=solid_phase, direction=d_low, solver=solver)
                except PercolationError:
                    continue
                r_s = t_s._deff_ratio()
                if r_s > 0.0:
                    solid_ratios.append(r_s)
            if solid_ratios and 0.0 < vf_s_val < 1.0:
                mean_solid_te = float(sum(solid_ratios) / len(solid_ratios))
                solid_b = _bruggeman_from_ratio(mean_solid_te, vf_s_val)
                has_solid_b = True
                ms_block["solid_phase_bruggeman"] = solid_b

            psd_res = particle_size_distribution(staged, phase=solid_phase)
            mean_r_vox = (
                float(np.mean(psd_res.radii_voxels)) if psd_res.num_particles > 0 else 0.0
            )
            ms_block["particle_size"] = {
                "mean_radius_voxels": mean_r_vox,
                "num_particles": int(psd_res.num_particles),
                "radii_voxels": [float(r) for r in psd_res.radii_voxels],
            }

    if has_phys_vz:
        ms_block["voxel_size_m"] = float((dx * dy * dz) ** (1.0 / 3.0))

    if ms_block:
        oi_block["microstructure"] = ms_block

    # Faraday BPX block
    mean_te = float(sum(deff_ratios.values()) / len(deff_ratios))
    b_elec = _bruggeman_from_ratio(mean_te, vf_e.fraction)
    sec_name = "Separator" if elec == "separator" else f"{elec.capitalize()} electrode"

    bpx_params: dict[str, Any] = {
        "Porosity": float(vf_e.fraction),
        "Transport efficiency": mean_te,
        "Bruggeman coefficient (electrolyte)": b_elec,
    }
    if vf_s_val is not None and elec != "separator":
        bpx_params["Active material volume fraction"] = vf_s_val
    if has_solid_b:
        bpx_params["Bruggeman coefficient (electrode)"] = solid_b
    if psd_res is not None and psd_res.num_particles > 0 and has_phys_vz:
        bpx_params["Particle radius [m]"] = float(psd_res.mean_radius)
    if has_phys_vz:
        thick_key = "Thickness [m]" if elec == "separator" else "Electrode thickness [m]"
        bpx_params[thick_key] = float(n_thick) * float(h_thick)

    bpx_block: dict[str, Any] = {
        "_comment": "BPX-compatible fragment. Merge into a full BPX file for PyBaMM import.",
        "electrode": elec,
        "Parameterisation": {
            sec_name: bpx_params,
        },
    }
    if len(deff_ratios) > 1:
        bpx_block["anisotropic"] = {
            "_comment": "Per-direction values (extension, not in base BPX spec)",
            "transport_efficiency": dict(deff_ratios),
            "tortuosity": {
                d: (float(vf_e.fraction / r) if r > 0.0 else None)
                for d, r in deff_ratios.items()
            },
            "mean_tortuosity": float(vf_e.fraction / mean_te) if mean_te > 0.0 else None,
        }

    payload: dict[str, Any] = {
        "openimpala": oi_block,
        "units": {
            "volume_fraction": "1",
            "tortuosity": "1",
            "Deff_ratio": "1",
        },
        "bpx": bpx_block,
    }

    if sample_id or provenance_uri:
        prov: dict[str, str] = {}
        if sample_id:
            prov["sample_id"] = str(sample_id)
        if provenance_uri:
            prov["provenance_uri"] = str(provenance_uri)
        payload["provenance"] = prov

    if output_path is not None:
        out_p = Path(output_path)
        serialized = json.dumps(payload, indent=2) + "\n"
        if _is_pure_python():
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(serialized, encoding="utf-8")
        else:
            _core = _get_core()
            if _core.is_io_rank():
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_text(serialized, encoding="utf-8")
            if _core.mpi_ranks() > 1:
                _core.mpi_bcast_double(0.0)

    return payload


def estimate_memory(
    shape: tuple[int, ...],
    num_ranks: int = 1,
    *,
    solver: str = "hypre",
    preconditioner: str = "pfmg",
    precision: str = "float64",
    mpi_ranks: Optional[int] = None,
) -> dict:
    """Estimate peak per-rank memory usage (in bytes/MB/GB) for a 3-D transport solve.

    Uses empirically calibrated bytes-per-voxel footprints measured on the C++
    AMReX/HYPRE multigrid hierarchies across :math:`64^3`–:math:`256^3` grids:
    ``~165 B/voxel`` for single-precision ``mlmg`` (``precision='float32'``),
    ``~195 B/voxel`` for mixed-precision defect-corrected ``mlmg`` (``precision='mixed'``),
    ``~310 B/voxel`` for double-precision ``mlmg``, ``~365 B/voxel`` for ``pcg+pfmg``,
    ``~1030 B/voxel`` for ``flexgmres+pfmg``, and ``~1400 B/voxel`` with ``smg``.
    """
    ranks = max(int(mpi_ranks if mpi_ranks is not None else num_ranks), 1)
    total = int(np.prod(shape))
    per_rank = total / ranks
    s_norm = solver.strip().lower()
    p_norm = preconditioner.strip().lower()
    prec_norm = _normalize_mlmg_precision(precision)
    if s_norm in ("mlmg", "auto"):
        if prec_norm == "float32":
            bytes_per_voxel = 165
        elif prec_norm == "mixed":
            bytes_per_voxel = 195
        else:
            bytes_per_voxel = 310
    elif s_norm == "pure":
        bytes_per_voxel = 340
    elif s_norm == "smg" or p_norm == "smg":
        bytes_per_voxel = 1400 if s_norm in ("flexgmres", "gmres", "hypre") else 780
    elif s_norm in ("pcg", "pfmg", "bicgstab", "jacobi"):
        bytes_per_voxel = 365
    else:
        bytes_per_voxel = 1030
    bytes_per_rank = per_rank * bytes_per_voxel
    gb_val = round(bytes_per_rank / 1e9, 2)
    return {
        "total_voxels": total,
        "voxels_per_rank": int(per_rank),
        "bytes_per_voxel": bytes_per_voxel,
        "bytes_per_rank": int(bytes_per_rank),
        "mb_per_rank": round(bytes_per_rank / 1e6, 1),
        "gb_per_rank": gb_val,
        "per_rank_gb": gb_val,
        "num_ranks": ranks,
        "mpi_ranks": ranks,
        "solver": s_norm,
        "precision": prec_norm,
    }


def build_info() -> dict:
    """Return compile-time + runtime feature flags for the installed wheel."""
    from . import __version__
    from .session import _probe_core, _requested_backend

    req = _requested_backend()
    if req == "pure":
        core_ok = False
        core_err = "Disabled via OPENIMPALA_BACKEND=pure"
    elif _is_pure_python():
        core_ok = False
        core_err = Session._core_load_error
        if core_err is None:
            _, core_err = _probe_core()
    elif not _has_core():
        core_ok = False
        core_err = Session._core_load_error
    else:
        core_ok = True
        core_err = None

    if _is_pure_python() or not core_ok:
        try:
            import cupy  # noqa: F401

            has_cupy = True
        except ImportError:
            has_cupy = False
        return {
            "backend": "pure-python",
            "core_available": False,
            "core_load_error": core_err,
            "cuda_enabled": has_cupy,
            "hip_enabled": False,
            "gpu_enabled": has_cupy,
            "openmp_enabled": False,
            "openmp_max_threads": 1,
            "mpi_enabled": False,
            "mpi_ranks": 1,
            "mpi_rank": 0,
            "tiny_profile": False,
            "hypre_cuda": False,
            "hypre_hip": False,
            "gpu_device_count": -1,
            "version": __version__,
        }

    _core = _get_core()
    info = dict(_core.build_info())
    if info.get("cuda_enabled") and info.get("gpu_device_count") == 0:
        try:
            import cupy  # noqa: F401

            has_cupy = True
        except ImportError:
            has_cupy = False
        return {
            "backend": "pure-python",
            "core_available": False,
            "core_load_error": Session._core_load_error
            or "OpenImpala CUDA backend found no active NVIDIA GPU.",
            "cuda_enabled": has_cupy,
            "hip_enabled": False,
            "gpu_enabled": has_cupy,
            "openmp_enabled": False,
            "openmp_max_threads": 1,
            "mpi_enabled": False,
            "mpi_ranks": 1,
            "mpi_rank": 0,
            "tiny_profile": False,
            "hypre_cuda": False,
            "hypre_hip": False,
            "gpu_device_count": 0,
            "version": __version__,
        }
    if info.get("cuda_enabled"):
        info["backend"] = "cpp-cuda"
    elif info.get("hip_enabled"):
        info["backend"] = "cpp-hip"
    else:
        info["backend"] = "cpp-cpu"
    info["core_available"] = True
    info["core_load_error"] = None
    info["version"] = __version__
    return info


def _detect_file_format(path_str: str, file_format: Optional[str]) -> str:
    if file_format is not None:
        return file_format.strip().lower()
    clean = path_str.rstrip("/\\")
    lower = clean.lower()
    if lower.endswith((".tif", ".tiff")):
        return "tiff"
    if lower.endswith((".h5", ".hdf5", ".hdf")):
        return "hdf5"
    if lower.endswith(".raw"):
        return "raw"
    if lower.endswith(".dat"):
        return "dat"
    if lower.endswith(".npy"):
        return "npy"
    if lower.endswith(".zarr") or _is_zarr_path(Path(clean)):
        return "zarr"
    raise ValueError(f"Cannot auto-detect format for '{path_str}'. Set file_format explicitly.")


_NUMPY_STR_TO_RAW_ENUM: dict[str, str] = {
    "|u1": "UINT8",
    "<u1": "UINT8",
    ">u1": "UINT8",
    "|i1": "INT8",
    "<i1": "INT8",
    ">i1": "INT8",
    "<i2": "INT16_LE",
    ">i2": "INT16_BE",
    "<u2": "UINT16_LE",
    ">u2": "UINT16_BE",
    "<i4": "INT32_LE",
    ">i4": "INT32_BE",
    "<u4": "UINT32_LE",
    ">u4": "UINT32_BE",
    "<f4": "FLOAT32_LE",
    ">f4": "FLOAT32_BE",
    "<f8": "FLOAT64_LE",
    ">f8": "FLOAT64_BE",
}


def _coerce_core_raw_data_type(_core, raw_data_type):
    """Map None, string names, or NumPy dtypes to ``_core.RawDataType``."""
    if raw_data_type is None:
        return _core.RawDataType.UINT8
    if isinstance(raw_data_type, _core.RawDataType):
        return raw_data_type
    if isinstance(raw_data_type, str):
        name = raw_data_type.strip().upper()
        if name != "UNKNOWN" and hasattr(_core.RawDataType, name):
            return getattr(_core.RawDataType, name)
        try:
            dt = np.dtype(raw_data_type)
        except TypeError as exc:
            raise ValueError(f"Unsupported raw_data_type: {raw_data_type!r}") from exc
        enum_name = _NUMPY_STR_TO_RAW_ENUM.get(dt.str)
        if enum_name is not None:
            return getattr(_core.RawDataType, enum_name)
    if isinstance(raw_data_type, np.dtype):
        enum_name = _NUMPY_STR_TO_RAW_ENUM.get(raw_data_type.str)
        if enum_name is not None:
            return getattr(_core.RawDataType, enum_name)
    raise ValueError(f"Unsupported raw_data_type: {raw_data_type!r}")


def read_image(
    path: Union[str, os.PathLike],
    threshold: Union[float, str] = 0.5,
    *,
    dark_is_pore: bool = True,
    pore_value: int = 0,
    solid_value: int = 1,
    voxel_size: Optional[VoxelSizeArg] = None,
    file_format: Optional[str] = None,
    hdf5_dataset: str = "/data",
    zarr_array_path: Optional[str] = None,
    zarr_label_key: Optional[str] = None,
    zarr_level: int = 0,
    raw_width: int = 0,
    raw_height: int = 0,
    raw_depth: int = 0,
    raw_data_type=None,
    max_grid_size: Union[int, str] = "auto",
) -> tuple:
    """Read a 3-D image file and threshold it into pore and solid phase IDs.

    When *dark_is_pore* is ``True`` (default X-ray CT contrast), voxels with
    ``pixel > threshold`` map to *solid_value* (default ``1``) and ``<= threshold``
    map to *pore_value* (default ``0``).  Set ``dark_is_pore=False`` for inverted
    (bright-pore) images so ``pixel > threshold`` maps to *pore_value* (``0``).

    *threshold* may be a numeric cutoff or ``'otsu'`` to automatically determine
    the optimal global threshold via Otsu's between-class variance method.
    For OME-Zarr (``.ome.zarr`` / ``.zarr``) stores, *zarr_label_key* selects a
    pre-segmented label group under ``labels/<zarr_label_key>`` (and defaults
    automatically to ``'phase'`` when root ``0`` is floating-point grayscale and
    ``labels/phase`` exists), preserving discrete integer phase IDs directly.
    """
    _ensure_initialized()
    path_str = os.fspath(path)
    fmt = _detect_file_format(path_str, file_format)

    if isinstance(threshold, str) and threshold.strip().lower() != "otsu":
        raise ValueError(
            f"Unsupported string threshold {threshold!r}; expected a number or 'otsu'."
        )

    v_true = int(solid_value) if dark_is_pore else int(pore_value)
    v_false = int(pore_value) if dark_is_pore else int(solid_value)

    if _is_pure_python() or fmt in ("npy", "zarr"):
        from ._io import (
            PureReader,
            PureVoxelImage,
            _peek_zarr_default_label_key,
            read_dat_volume,
            read_hdf5_volume,
            read_raw_volume,
            read_tiff_volume,
            read_zarr_volume,
        )

        meta_vz: Optional[tuple[float, float, float]] = None
        eff_label_key: Optional[str] = None
        if fmt == "tiff":
            raw_vol = read_tiff_volume(path_str)
            reader = PureReader(raw_vol, kind="TiffReader")
        elif fmt == "hdf5":
            raw_vol = read_hdf5_volume(path_str, dataset=hdf5_dataset)
            reader = PureReader(raw_vol, kind="HDF5Reader")
        elif fmt == "raw":
            raw_vol = read_raw_volume(
                path_str, raw_width, raw_height, raw_depth, raw_data_type=raw_data_type
            )
            reader = PureReader(raw_vol, kind="RawReader")
        elif fmt == "dat":
            raw_vol = read_dat_volume(path_str)
            reader = PureReader(raw_vol, kind="DatReader")
        elif fmt == "npy":
            raw_vol = np.load(path_str)
            reader = PureReader(raw_vol, kind="NpyReader")
        elif fmt == "zarr":
            eff_label_key = zarr_label_key
            if (
                eff_label_key is None
                and zarr_array_path is None
                and not (isinstance(threshold, str) and threshold.strip().lower() == "otsu")
            ):
                eff_label_key = _peek_zarr_default_label_key(path_str, level=zarr_level)
            raw_vol, meta_vz = read_zarr_volume(
                path_str,
                array_path=zarr_array_path,
                label_key=eff_label_key,
                level=zarr_level,
                threshold=None,
            )
            reader = PureReader(raw_vol, kind="ZarrReader")
        else:
            raise ValueError(f"Unknown file_format '{fmt}'")

        if (
            fmt == "zarr"
            and eff_label_key is not None
            and np.issubdtype(raw_vol.dtype, np.integer)
        ):
            pure_img = PureVoxelImage(np.ascontiguousarray(raw_vol, dtype=np.int32))
        else:
            pure_img = reader.threshold(threshold, v_true, v_false)
        eff_vz = voxel_size if voxel_size is not None else meta_vz
        if eff_vz is not None:
            dz, dy, dx = _normalize_voxel_size(eff_vz)
            pure_img = pure_img.with_voxel_size(dx=dx, dy=dy, dz=dz)

        if not _is_pure_python():
            cpp_img = _numpy_to_voxelimage(pure_img, max_grid_size=max_grid_size)
            return reader, cpp_img
        return reader, pure_img

    _core = _get_core()
    core_raw_dt = _coerce_core_raw_data_type(_core, raw_data_type)

    if isinstance(threshold, str):
        from ._io import (
            calculate_otsu_threshold,
            read_dat_volume,
            read_hdf5_volume,
            read_raw_volume,
            read_tiff_volume,
        )

        # Compute Otsu threshold on the I/O rank only and broadcast to avoid
        # replicating full-volume host reads across N MPI ranks per node.
        if _core.is_io_rank():
            if fmt == "tiff":
                otsu_src = read_tiff_volume(path_str)
            elif fmt == "hdf5":
                otsu_src = read_hdf5_volume(path_str, dataset=hdf5_dataset)
            elif fmt == "raw":
                otsu_src = read_raw_volume(
                    path_str, raw_width, raw_height, raw_depth, raw_data_type=raw_data_type
                )
            elif fmt == "dat":
                otsu_src = read_dat_volume(path_str)
            else:
                raise ValueError(f"Unknown file_format '{fmt}'")
            numeric_threshold = float(calculate_otsu_threshold(otsu_src))
            del otsu_src
        else:
            numeric_threshold = 0.0
        if _core.mpi_ranks() > 1:
            numeric_threshold = float(_core.mpi_bcast_double(numeric_threshold))
    else:
        numeric_threshold = float(threshold)

    if fmt == "tiff":
        reader = _core.TiffReader(path_str)
    elif fmt == "hdf5":
        reader = _core.HDF5Reader(path_str, hdf5_dataset)
    elif fmt == "raw":
        reader = _core.RawReader(path_str, raw_width, raw_height, raw_depth, core_raw_dt)
    elif fmt == "dat":
        reader = _core.DatReader(path_str)
    else:
        raise ValueError(f"Unknown file_format '{fmt}'")

    if isinstance(max_grid_size, str) and max_grid_size.lower() == "auto":
        max_grid_size = 256 if _core.mpi_ranks() <= 1 else 64

    if fmt == "dat":
        import math

        eff_threshold: float | int = max(0, min(255, int(math.floor(numeric_threshold))))
    else:
        eff_threshold = numeric_threshold

    if (v_true, v_false) == (1, 0):
        img = reader.threshold(eff_threshold, max_grid_size)
    else:
        img = reader.threshold(eff_threshold, v_true, v_false, max_grid_size)
    if voxel_size is not None:
        dz, dy, dx = _normalize_voxel_size(voxel_size)
        img = img.with_voxel_size(dx=dx, dy=dy, dz=dz)

    return reader, img


@dataclasses.dataclass
class CertifiedBoundsResult:
    """Rigorous greyscale effective-diffusivity / conductivity bounds ``[J^-, J^+]``.

    Bounds are normalised by bulk conducting-phase diffusivity ``s1`` so
    ``0 <= j_lower <= D_eff / D_0 <= j_upper <= 1`` encloses every fine-grid
    microstructure consistent with ``|A theta - u|_I <= eps_I`` for all coarse
    voxels ``I``.  When ``return_sensitivities=True``, exact Danskin / envelope
    subgradients of ``j_lower`` and ``j_upper`` with respect to ``u`` and
    voxelwise ``eps`` are populated directly from the optimal dual multipliers.
    """

    j_lower: float
    j_upper: float
    primal_lower: float
    primal_upper: float
    phi_bounds: tuple[float, float]
    tortuosity_interval: tuple[float, Optional[float]]
    eps: float
    refinement: int
    psf_sigma_fine: float
    sigma_ratio: float
    direction: str
    coarse_shape: tuple[int, int, int]
    fine_shape: tuple[int, int, int]
    fista_iters: tuple[int, int]
    dual_gap_rel: tuple[float, float]
    inexact_solver_slack: tuple[float, float]
    j_uniform: float
    lower_details: dict[str, Any]
    upper_details: dict[str, Any]
    theta_lower: Optional[np.ndarray] = None
    theta_upper: Optional[np.ndarray] = None
    eps_map: Optional[np.ndarray] = None
    grad_j_lower_u: Optional[np.ndarray] = None
    grad_j_lower_eps: Optional[np.ndarray] = None
    grad_j_upper_u: Optional[np.ndarray] = None
    grad_j_upper_eps: Optional[np.ndarray] = None
    feasible: bool = True
    feasibility_violation: float = 0.0
    voxel_size: tuple[float, float, float] = (1.0, 1.0, 1.0)

    @property
    def interval(self) -> tuple[float, float]:
        """Certified ``(J_lower, J_upper)`` interval for ``D_eff / D_0``."""
        return (self.j_lower, self.j_upper)

    @property
    def width(self) -> float:
        """Uncertainty width ``J_upper - J_lower``."""
        return float(self.j_upper - self.j_lower)

    @property
    def uncertainty_attribution(self) -> Optional[np.ndarray]:
        """Voxelwise certificate-width sensitivity ``d(J^+ - J^-) / d(eps_I) >= 0``.

        Quantifies how much tightening local observation uncertainty ``eps_I`` at
        coarse voxel ``I`` shrinks the certified transport bracket ``J^+ - J^-``,
        enabling physics-certified active beamline ROI / dose steering.
        Returns ``None`` unless ``return_sensitivities=True`` was requested.
        """
        if self.grad_j_upper_eps is not None and self.grad_j_lower_eps is not None:
            return self.grad_j_upper_eps - self.grad_j_lower_eps
        if self.grad_j_upper_eps is not None:
            return self.grad_j_upper_eps.copy()
        if self.grad_j_lower_eps is not None:
            return -self.grad_j_lower_eps
        return None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable dictionary matching C++ ``ResultsJSON.H``."""
        ok = bool(
            self.feasible and math.isfinite(self.j_lower) and math.isfinite(self.j_upper)
        )
        if ok:
            tau_lo_j: Optional[float] = (
                float(self.tortuosity_interval[0])
                if math.isfinite(self.tortuosity_interval[0])
                else None
            )
            tau_hi_j: Optional[float] = (
                float(self.tortuosity_interval[1])
                if self.tortuosity_interval[1] is not None
                and math.isfinite(self.tortuosity_interval[1])
                else None
            )
            j_lo_j: Optional[float] = float(self.j_lower)
            j_hi_j: Optional[float] = float(self.j_upper)
            p_lo_j: Optional[float] = float(self.primal_lower)
            p_hi_j: Optional[float] = float(self.primal_upper)
            phi_j: list[Optional[float]] = [
                float(self.phi_bounds[0]),
                float(self.phi_bounds[1]),
            ]
            tau_j: list[Optional[float]] = [tau_lo_j, tau_hi_j]
        else:
            j_lo_j = None
            j_hi_j = None
            p_lo_j = None
            p_hi_j = None
            phi_j = [None, None]
            tau_j = [None, None]

        return {
            "feasible": bool(self.feasible),
            "feasibility_violation": float(self.feasibility_violation),
            "J_lower": j_lo_j,
            "J_upper": j_hi_j,
            "primal_lower": p_lo_j,
            "primal_upper": p_hi_j,
            "phi_bounds": phi_j,
            "tortuosity_interval": tau_j,
            "dual_gap_rel": {
                "lower": float(self.dual_gap_rel[0]),
                "upper": float(self.dual_gap_rel[1]),
            },
            "inexact_solver_slack": {
                "lower": float(self.inexact_solver_slack[0]),
                "upper": float(self.inexact_solver_slack[1]),
            },
            "eps": float(self.eps),
            "sigma_ratio": float(self.sigma_ratio),
            "refinement": int(self.refinement),
            "psf_sigma_fine": float(self.psf_sigma_fine),
            "fine_grid": [int(self.fine_shape[2]), int(self.fine_shape[1]), int(self.fine_shape[0])],
            "coarse_grid": [
                int(self.coarse_shape[2]),
                int(self.coarse_shape[1]),
                int(self.coarse_shape[0]),
            ],
            "fista_iters": {
                "lower": int(self.fista_iters[0]),
                "upper": int(self.fista_iters[1]),
            },
        }

    def _repr_html_(self) -> str:
        if not self.feasible:
            return (
                "<table>"
                "<tr><th>Certified Metric</th><th>Value</th></tr>"
                f"<tr><td>Feasible</td><td>False (violation={self.feasibility_violation:.4e})</td></tr>"
                f"<tr><td>Direction / eps / k</td><td>{self.direction} / {self.eps:.4g} / {self.refinement}</td></tr>"
                "</table>"
            )
        tau_hi_s = (
            f"{self.tortuosity_interval[1]:.6f}"
            if self.tortuosity_interval[1] is not None
            and math.isfinite(self.tortuosity_interval[1])
            else "&infin;"
        )
        return (
            "<table>"
            "<tr><th>Certified Metric</th><th>Value</th></tr>"
            f"<tr><td>D_eff / D_0 interval</td><td>[{self.j_lower:.6f}, {self.j_upper:.6f}]</td></tr>"
            f"<tr><td>Tortuosity interval</td><td>[{self.tortuosity_interval[0]:.6f}, {tau_hi_s}]</td></tr>"
            f"<tr><td>Volume fraction bounds</td><td>[{self.phi_bounds[0]:.6f}, {self.phi_bounds[1]:.6f}]</td></tr>"
            f"<tr><td>Direction / eps / k</td><td>{self.direction} / {self.eps:.4g} / {self.refinement}</td></tr>"
            "</table>"
        )


def _extract_greyscale_array(
    data: Any,
    *,
    voxel_size: Optional[VoxelSizeArg] = None,
    u_phase0: Optional[float] = None,
    u_phase1: Optional[float] = None,
    hdf5_dataset: str = "/data",
    zarr_array_path: Optional[str] = None,
    zarr_level: int = 0,
    clip_to_unit: bool = True,
) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Coerce greyscale input into ``(float64_zyx, (dz, dy, dx))``."""
    raw: np.ndarray
    eff_vz = voxel_size
    if isinstance(data, np.ndarray):
        raw = data
    elif isinstance(data, (str, os.PathLike)):
        p_str = os.fspath(data)
        fmt = _detect_file_format(p_str, None)
        from ._io import read_hdf5_volume, read_tiff_volume, read_zarr_volume

        if fmt == "tiff":
            raw = read_tiff_volume(p_str)
        elif fmt == "hdf5":
            raw = read_hdf5_volume(p_str, dataset=hdf5_dataset)
        elif fmt == "npy":
            raw = np.load(p_str)
        elif fmt == "zarr":
            raw, zarr_vz = read_zarr_volume(
                p_str, array_path=zarr_array_path, label_key=None, level=zarr_level, threshold=None
            )
            if eff_vz is None and zarr_vz is not None:
                eff_vz = zarr_vz
        else:
            raise ValueError(f"Unsupported greyscale path format '{fmt}' for certify_bounds.")
    else:
        target: Any = data
        desc_prefix = type(data).__name__
        if hasattr(data, "image") and hasattr(getattr(data, "image"), "data"):
            target = getattr(data, "image")
            desc_prefix = f"{type(data).__name__}.image"
        elif hasattr(data, "primary") and hasattr(data.primary, "data"):
            target = data.primary
            desc_prefix = f"{type(data).__name__}.primary"

        spacing_fn = getattr(target, "spacing_in", None)
        if callable(spacing_fn) and hasattr(target, "data"):
            raw = np.asarray(getattr(target, "data"))
            if eff_vz is None:
                try:
                    sp_m = tuple(float(v) for v in spacing_fn("m"))
                except UnitCalibrationError:
                    raise
                except Exception as exc:
                    raise UnitCalibrationError(
                        f"{desc_prefix} is uncalibrated ({exc}); calibrate the volume with "
                        f"physical length units or pass voxel_size=... explicitly."
                    ) from exc
                if len(sp_m) != 3 or any((not math.isfinite(v) or v <= 0.0) for v in sp_m):
                    raise UnitCalibrationError(
                        f"{desc_prefix}.spacing_in('m') must return 3 positive finite spacings "
                        f"(dz, dy, dx), got {sp_m!r}."
                    )
                eff_vz = (sp_m[0], sp_m[1], sp_m[2])
        elif hasattr(target, "data"):
            raw = np.asarray(target.data)
        elif hasattr(target, "to_numpy"):
            raw = np.asarray(target.to_numpy())
        else:
            raw = np.asarray(target)

    vz_norm = _normalize_voxel_size(eff_vz)

    if raw.ndim != 3:
        raise ValueError(f"certify_bounds expects a 3-D volume (nz, ny, nx), got shape {raw.shape}")

    arr_f = np.asarray(raw, dtype=np.float64)
    if u_phase0 is not None and u_phase1 is not None and abs(u_phase1 - u_phase0) > 0.0:
        scaled = (arr_f - float(u_phase0)) / (float(u_phase1) - float(u_phase0))
    elif raw.dtype == np.uint8:
        scaled = arr_f / 255.0
    elif raw.dtype == np.uint16:
        scaled = arr_f / 65535.0
    else:
        scaled = arr_f
    if clip_to_unit:
        return np.ascontiguousarray(np.clip(scaled, 0.0, 1.0), dtype=np.float64), vz_norm
    return np.ascontiguousarray(scaled, dtype=np.float64), vz_norm


def _normalize_eps_argument(
    eps: Any,
    data: Any,
    coarse_shape: tuple[int, int, int],
) -> tuple[float, Optional[np.ndarray]]:
    """Normalise scalar or 3-D voxelwise ``eps`` into ``(eps_scalar, eps_zyx_or_None)``."""
    target = eps
    if isinstance(eps, str) and eps.strip().lower() == "auto":
        uncs = getattr(data, "uncertainties", None)
        if isinstance(uncs, Mapping) and uncs:
            if "eps" in uncs:
                target = uncs["eps"]
            elif "uncertainty" in uncs:
                target = uncs["uncertainty"]
            elif len(uncs) == 1:
                target = next(iter(uncs.values()))
            else:
                raise ValueError(
                    f"eps='auto' is ambiguous for VolumeSet with uncertainties keys "
                    f"{list(uncs.keys())!r}; pass the desired uncertainty Volume/array explicitly."
                )
        elif uncs is not None and not isinstance(uncs, Mapping):
            target = uncs
        else:
            raise ValueError(
                "eps='auto' requires data with a populated .uncertainties attribute."
            )

    if hasattr(target, "data"):
        target = getattr(target, "data")
    elif hasattr(target, "to_numpy"):
        target = target.to_numpy()

    if isinstance(target, (int, float, np.integer, np.floating)):
        val = float(target)
        if not (math.isfinite(val) and val >= 0.0):
            raise ValueError(f"eps must be finite and >= 0, got {eps!r}")
        return val, None

    arr = np.asarray(target, dtype=np.float64)
    if arr.ndim == 0:
        val = float(arr)
        if not (math.isfinite(val) and val >= 0.0):
            raise ValueError(f"eps must be finite and >= 0, got {eps!r}")
        return val, None
    if arr.shape != coarse_shape:
        raise ValueError(
            f"Voxelwise eps shape {arr.shape} must match coarse volume shape {coarse_shape}"
        )
    if not (np.all(np.isfinite(arr)) and np.all(arr >= 0.0)):
        raise ValueError("Voxelwise eps entries must all be finite and >= 0")
    arr_c = np.ascontiguousarray(arr, dtype=np.float64)
    return (float(np.mean(arr_c)) if arr_c.size > 0 else 0.0), arr_c


def certify_bounds(
    data: Any,
    *,
    eps: Any = 0.05,
    direction: Union[str, "Direction"] = "z",
    voxel_size: Optional[VoxelSizeArg] = None,
    refinement: int = 1,
    psf_sigma_fine: float = 0.0,
    psf_truncate: float = 4.0,
    s1: float = 1.0,
    sigma_ratio: float = 1.0e-3,
    upper_reg_ratio: float = 1.0e-4,
    u_phase0: Optional[float] = None,
    u_phase1: Optional[float] = None,
    max_fista_iters: int = 120,
    rtol: float = 1.0e-2,
    check_every: int = 20,
    inner_tol: float = 1.0e-11,
    inner_maxiter: int = 200,
    solver: str = "mlmg",
    time_limit: float = 1.0e9,
    compute_lower: bool = True,
    compute_upper: bool = True,
    return_fields: bool = False,
    return_sensitivities: bool = False,
    strict_bounds: bool = False,
    max_grid_size: Union[int, str] = "auto",
    hdf5_dataset: str = "/data",
    zarr_array_path: Optional[str] = None,
    zarr_level: int = 0,
    verbose: int = 0,
) -> CertifiedBoundsResult:
    """Compute rigorous convex lower and upper transport bounds ``[J^-, J^+]`` from greyscale data.

    Encloses the normalised effective diffusivity ``D_eff / D_0 = J / s1`` of every fine-grid
    field ``0 <= theta <= 1`` satisfying ``|A theta - u|_I <= eps_I`` for all coarse voxels ``I``,
    where ``A`` is separable 3-D reflective Gaussian blur (``psf_sigma_fine``) followed by
    ``refinement``-cell block averaging, using adaptive-restart FISTA, exact homotopy dual
    certificates, and exact a posteriori linear-solver residual slacks.

    Parameters
    ----------
    eps : float, 3-D array-like, or ``"auto"``, default ``0.05``
        Uniform scalar ``L_inf`` error budget or spatially varying 3-D voxelwise non-negative
        error budget ``eps_I`` matching the coarse volume shape ``(nz, ny, nx)`` (e.g. conformal
        segmentation uncertainty maps from X-FUSE or ``VolumeSet.uncertainties`` via ``"auto"``).
    return_sensitivities : bool, default ``False``
        If ``True``, populate ``grad_j_lower_u``, ``grad_j_lower_eps``, ``grad_j_upper_u``,
        ``grad_j_upper_eps``, and ``.uncertainty_attribution`` using Danskin's envelope theorem
        applied to the certified FISTA / volume-fraction dual multipliers (zero extra PDE solves).
    strict_bounds : bool, default ``False``
        If ``True``, raise ``ValueError`` when normalised greyscale ``u`` falls outside ``[0, 1]``
        instead of clamping to ``[0, 1]`` (with zero chain-rule ``u``-gradient on clamped voxels).
    """
    if refinement < 1:
        raise ValueError(f"refinement must be >= 1, got {refinement}")
    if s1 <= 0.0:
        raise ValueError(f"s1 must be > 0, got {s1}")
    if sigma_ratio < 0.0:
        raise ValueError(f"sigma_ratio must be >= 0, got {sigma_ratio}")

    _ensure_initialized()
    d_int = _parse_direction_int(direction)
    dir_upper = _DIR_NAMES[d_int].upper()
    numpy_axis = 2 - d_int

    u_raw, vz_zyx = _extract_greyscale_array(
        data,
        voxel_size=voxel_size,
        u_phase0=u_phase0,
        u_phase1=u_phase1,
        hdf5_dataset=hdf5_dataset,
        zarr_array_path=zarr_array_path,
        zarr_level=zarr_level,
        clip_to_unit=False,
    )
    if not np.all(np.isfinite(u_raw)):
        raise ValueError("certify_bounds input contains non-finite (NaN or Inf) greyscale values")
    in_box_mask = (u_raw >= 0.0) & (u_raw <= 1.0)
    if strict_bounds and not bool(np.all(in_box_mask)):
        u_min, u_max = float(np.min(u_raw)), float(np.max(u_raw))
        raise ValueError(
            f"certify_bounds received greyscale values outside [0, 1] "
            f"(min={u_min:.6g}, max={u_max:.6g}) with strict_bounds=True; "
            f"map unconstrained variables through a sigmoid or clamp explicitly."
        )
    u_zyx = np.ascontiguousarray(np.clip(u_raw, 0.0, 1.0), dtype=np.float64)
    coarse_shape = (int(u_zyx.shape[0]), int(u_zyx.shape[1]), int(u_zyx.shape[2]))
    eps_scalar, eps_map_zyx = _normalize_eps_argument(eps, data, coarse_shape)
    fine_shape = (
        coarse_shape[0] * int(refinement),
        coarse_shape[1] * int(refinement),
        coarse_shape[2] * int(refinement),
    )

    solver_norm = solver.strip().lower()
    if _is_pure_python() or solver_norm in ("pure", "pure-python", "pure_python", "scipy"):
        from . import _certify

        raw_out = _certify.solve_certified_bounds(
            u_zyx,
            direction=numpy_axis,
            eps=eps_map_zyx if eps_map_zyx is not None else float(eps_scalar),
            refinement=int(refinement),
            psf_sigma_fine=float(psf_sigma_fine),
            psf_truncate=float(psf_truncate),
            s1=float(s1),
            sigma_ratio=float(sigma_ratio),
            upper_reg_ratio=float(upper_reg_ratio),
            max_fista_iters=int(max_fista_iters),
            rtol=float(rtol),
            check_every=int(check_every),
            inner_tol=float(inner_tol),
            inner_maxiter=int(inner_maxiter),
            time_limit=float(time_limit),
            compute_lower=bool(compute_lower),
            compute_upper=bool(compute_upper),
            return_fields=bool(return_fields),
            return_sensitivities=bool(return_sensitivities),
            voxel_size=vz_zyx,
        )
    else:
        _core = _get_core()
        dir_enum = getattr(_core.Direction, dir_upper)
        use_hypre = solver_norm not in ("mlmg", "auto")
        hypre_st = _core.SolverType.PCG
        if use_hypre and solver_norm not in ("hypre", "pcg"):
            hypre_st = _parse_solver_type(solver_norm)
        mgs = _auto_grid_size(coarse_shape) if isinstance(max_grid_size, str) else int(max_grid_size)
        raw_out = dict(
            _core.certify_greyscale_bounds(
                u_zyx,
                dir=dir_enum,
                eps=float(eps_scalar),
                refinement=int(refinement),
                psf_sigma_fine=float(psf_sigma_fine),
                psf_truncate=float(psf_truncate),
                s1=float(s1),
                sigma_ratio=float(sigma_ratio),
                upper_reg_ratio=float(upper_reg_ratio),
                max_fista_iters=int(max_fista_iters),
                rtol=float(rtol),
                check_every=int(check_every),
                inner_tol=float(inner_tol),
                inner_maxiter=int(inner_maxiter),
                use_hypre=bool(use_hypre),
                hypre_solver=hypre_st,
                time_limit=float(time_limit),
                compute_lower=bool(compute_lower),
                compute_upper=bool(compute_upper),
                return_fields=bool(return_fields),
                max_grid_size=int(mgs),
                verbose=int(verbose),
                voxel_size_zyx=vz_zyx,
                eps_zyx=eps_map_zyx,
                return_sensitivities=bool(return_sensitivities),
            )
        )

    lo_d = dict(raw_out["lower"])
    up_d = dict(raw_out["upper"])
    lo_hist = list(lo_d.get("history", []))
    up_hist = list(up_d.get("history", []))
    gap_lo = float(lo_hist[-1][3]) if lo_hist else 0.0
    gap_up = float(up_hist[-1][3]) if up_hist else 0.0
    is_feas = bool(raw_out.get("feasible", True))

    grad_lo_u: Optional[np.ndarray] = None
    grad_lo_eps: Optional[np.ndarray] = None
    grad_up_u: Optional[np.ndarray] = None
    grad_up_eps: Optional[np.ndarray] = None
    if return_sensitivities:
        if raw_out.get("d_j_lower_d_u") is not None:
            grad_lo_u = np.array(raw_out["d_j_lower_d_u"], dtype=np.float64, copy=True)
            if is_feas and not bool(np.all(in_box_mask)):
                grad_lo_u[~in_box_mask] = 0.0
        if raw_out.get("d_j_lower_d_eps") is not None:
            grad_lo_eps = np.asarray(raw_out["d_j_lower_d_eps"], dtype=np.float64)
        if raw_out.get("d_j_upper_d_u") is not None:
            grad_up_u = np.array(raw_out["d_j_upper_d_u"], dtype=np.float64, copy=True)
            if is_feas and not bool(np.all(in_box_mask)):
                grad_up_u[~in_box_mask] = 0.0
        if raw_out.get("d_j_upper_d_eps") is not None:
            grad_up_eps = np.asarray(raw_out["d_j_upper_d_eps"], dtype=np.float64)

    return CertifiedBoundsResult(
        j_lower=float(raw_out["j_lower"]),
        j_upper=float(raw_out["j_upper"]),
        primal_lower=float(lo_d["primal_value"]),
        primal_upper=float(up_d["primal_value"]),
        phi_bounds=(float(raw_out["phi_min"]), float(raw_out["phi_max"])),
        tortuosity_interval=(
            float(raw_out["tau_lower"]),
            float(raw_out["tau_upper"]) if raw_out["tau_upper"] is not None else None,
        ),
        eps=float(raw_out.get("eps", eps_scalar)),
        refinement=int(refinement),
        psf_sigma_fine=float(psf_sigma_fine),
        sigma_ratio=float(sigma_ratio),
        direction=dir_upper,
        coarse_shape=coarse_shape,
        fine_shape=fine_shape,
        fista_iters=(int(lo_d["fista_iters"]), int(up_d["fista_iters"])),
        dual_gap_rel=(gap_lo, gap_up),
        inexact_solver_slack=(
            float(lo_d["solver_cert_err"]),
            float(up_d["solver_cert_err"]),
        ),
        j_uniform=float(raw_out["j_uniform"]),
        lower_details=lo_d,
        upper_details=up_d,
        theta_lower=raw_out.get("theta_lower"),
        theta_upper=raw_out.get("theta_upper"),
        eps_map=eps_map_zyx,
        grad_j_lower_u=grad_lo_u,
        grad_j_lower_eps=grad_lo_eps,
        grad_j_upper_u=grad_up_u,
        grad_j_upper_eps=grad_up_eps,
        feasible=is_feas,
        feasibility_violation=float(raw_out.get("feasibility_violation", 0.0)),
        voxel_size=vz_zyx,
    )


def certify_bounds_gradient(
    data: Any,
    *,
    eps: Any = 0.05,
    direction: Union[str, "Direction"] = "z",
    voxel_size: Optional[VoxelSizeArg] = None,
    refinement: int = 1,
    psf_sigma_fine: float = 0.0,
    psf_truncate: float = 4.0,
    s1: float = 1.0,
    sigma_ratio: float = 1.0e-3,
    upper_reg_ratio: float = 1.0e-4,
    u_phase0: Optional[float] = None,
    u_phase1: Optional[float] = None,
    max_fista_iters: int = 200,
    rtol: float = 1.0e-4,
    check_every: int = 20,
    inner_tol: float = 1.0e-11,
    inner_maxiter: int = 200,
    solver: str = "mlmg",
    time_limit: float = 1.0e9,
    compute_lower: bool = True,
    compute_upper: bool = True,
    return_fields: bool = False,
    strict_bounds: bool = False,
    max_grid_size: Union[int, str] = "auto",
    hdf5_dataset: str = "/data",
    zarr_array_path: Optional[str] = None,
    zarr_level: int = 0,
    verbose: int = 0,
) -> CertifiedBoundsResult:
    """Compute certified bounds ``[J^-, J^+]`` AND exact Danskin sensitivities w.r.t. ``u`` and ``eps``.

    Convenience wrapper around :func:`certify_bounds` with ``return_sensitivities=True``
    and tighter default FISTA stopping tolerance (``rtol=1e-4``, ``max_fista_iters=200``)
    for certified inverse design (maximising ``J^-``) and active beamline uncertainty
    attribution (``.uncertainty_attribution = d(J^+ - J^-) / d(eps_I)``).
    """
    return certify_bounds(
        data,
        eps=eps,
        direction=direction,
        voxel_size=voxel_size,
        refinement=refinement,
        psf_sigma_fine=psf_sigma_fine,
        psf_truncate=psf_truncate,
        s1=s1,
        sigma_ratio=sigma_ratio,
        upper_reg_ratio=upper_reg_ratio,
        u_phase0=u_phase0,
        u_phase1=u_phase1,
        max_fista_iters=max_fista_iters,
        rtol=rtol,
        check_every=check_every,
        inner_tol=inner_tol,
        inner_maxiter=inner_maxiter,
        solver=solver,
        time_limit=time_limit,
        compute_lower=compute_lower,
        compute_upper=compute_upper,
        return_fields=return_fields,
        return_sensitivities=True,
        strict_bounds=strict_bounds,
        max_grid_size=max_grid_size,
        hdf5_dataset=hdf5_dataset,
        zarr_array_path=zarr_array_path,
        zarr_level=zarr_level,
        verbose=verbose,
    )


def _normalize_electrode_source_mode(source_mode: str) -> str:
    sm = str(source_mode).strip().lower()
    if sm in ("pore_volume", "volume", "volumetric"):
        return "pore_volume"
    if sm in ("interface_area", "interface", "surface_area", "surface"):
        return "interface_area"
    raise ValueError(
        f"source_mode must be 'pore_volume' or 'interface_area', got {source_mode!r}"
    )


@dataclasses.dataclass
class ElectrodeTortuosityResult:
    """Result of a blocking-electrode / reaction-source tortuosity calculation.

    Models symmetric-cell EIS / distributed electrochemical reaction with an open separator
    face (``inlet="lo"`` or ``"hi"``) and blocking Neumann collector & lateral faces on
    the 6-connected pore cluster reachable from the separator face alone.
    """

    tortuosity: float
    effective_diffusivity: float
    open_volume_fraction: float
    through_volume_fraction: float
    dead_end_volume_fraction: float
    total_volume_fraction: float
    inlet: str
    direction: str
    solver_converged: bool
    iterations: int
    residual_norm: float
    source_mode: str = "pore_volume"
    solution_field: Optional[np.ndarray] = None
    plotfile_path: Optional[str] = None

    def _deff_ratio(self) -> float:
        if self.tortuosity > 0.0 and math.isfinite(self.tortuosity):
            return float(self.open_volume_fraction) / float(self.tortuosity)
        return 0.0

    @property
    def macmullin_number(self) -> float:
        """Blocking-electrode MacMullin number ``N_M = tau_echem / eps_open``."""
        deff_r = self._deff_ratio()
        if deff_r > 0.0 and math.isfinite(deff_r):
            return 1.0 / deff_r
        return float("inf")

    @property
    def bruggeman_exponent(self) -> Optional[float]:
        """Fitted Bruggeman exponent ``b`` defined by ``eps_open / tau_echem = eps_open ** b``."""
        deff_r = self._deff_ratio()
        eps = float(self.open_volume_fraction)
        if 0.0 < eps < 1.0 and deff_r > 0.0 and math.isfinite(deff_r):
            return float(math.log(deff_r) / math.log(eps))
        return None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable dictionary matching C++ ``ResultsJSON.H``."""
        deff_r = self._deff_ratio()
        return {
            "inlet": self.inlet,
            "source_mode": self.source_mode,
            "Deff_ratio": float(deff_r),
            "tortuosity": float(self.tortuosity) if math.isfinite(self.tortuosity) else None,
            "effective_diffusivity": (
                float(self.effective_diffusivity)
                if math.isfinite(self.effective_diffusivity)
                else 0.0
            ),
            "open_volume_fraction": float(self.open_volume_fraction),
            "through_volume_fraction": float(self.through_volume_fraction),
            "dead_end_volume_fraction": float(self.dead_end_volume_fraction),
            "total_volume_fraction": float(self.total_volume_fraction),
            "converged": bool(self.solver_converged),
            "iterations": int(self.iterations),
            "residual_norm": float(self.residual_norm),
        }

    def _repr_html_(self) -> str:
        status = "converged" if self.solver_converged else "NOT converged"
        return (
            "<table>"
            "<tr><th>Blocking-Electrode Metric</th><th>Value</th></tr>"
            f"<tr><td>Direction / Separator / Source</td><td>{self.direction} / {self.inlet} / {self.source_mode}</td></tr>"
            f"<tr><td>Tortuosity (tau_echem)</td><td>{self.tortuosity:.6f}</td></tr>"
            f"<tr><td>Effective diffusivity</td><td>{self.effective_diffusivity:.6e}</td></tr>"
            f"<tr><td>Open / Through / Dead-end VF</td><td>{self.open_volume_fraction:.6f} / "
            f"{self.through_volume_fraction:.6f} / {self.dead_end_volume_fraction:.6f}</td></tr>"
            f"<tr><td>Solver status</td><td>{status} ({self.iterations} iters, res={self.residual_norm:.2e})</td></tr>"
            "</table>"
        )


def electrode_tortuosity(
    data: DataInputArg,
    phase: Optional[int] = None,
    direction: Union[str, "Direction"] = "z",
    *,
    inlet: str = "lo",
    source_mode: str = "pore_volume",
    voxel_size: Optional[VoxelSizeArg] = None,
    phase_diffusivities: Optional[Mapping[int, float]] = None,
    solver: str = "auto",
    mlmg_eps: float = 1.0e-9,
    mlmg_maxiter: int = 200,
    mlmg_max_coarsening_level: int = 30,
    mlmg_precision: Union[str, "MLMGPrecision"] = "float64",
    return_field: bool = True,
    write_plotfile: bool = False,
    results_path: Union[str, os.PathLike] = ".",
    max_grid_size: Union[int, str] = "auto",
    verbose: int = 0,
) -> ElectrodeTortuosityResult:
    """Compute blocking-electrode / reaction-source tortuosity along *direction*.

    Solves the steady-state reaction-diffusion / low-frequency symmetric-cell EIS
    problem with half-cell Dirichlet ``u = 0`` on the open separator face
    (``inlet="lo"`` or ``"hi"``) and zero-flux Neumann on the blocking current
    collector and pore-solid interfaces, over the 6-connected cluster reachable
    from the separator face alone (capturing blind / dead-end pores).

    Parameters
    ----------
    source_mode : ``{"pore_volume", "interface_area"}``, default ``"pore_volume"``
        Spatial reaction/capacitance source distribution across open pore voxels:

        - ``"pore_volume"``: uniform reaction rate per open pore volume (homogeneous
          electrolyte depletion / pseudohomogeneous Newman limit).
        - ``"interface_area"``: reaction/double-layer current weighted by local
          solid-pore interfacial face area, matching the ``omega -> 0`` transmission-line
          symmetric-cell EIS impedance limit of Nguyen et al. (*npj Comput. Mater.*
          6, 123, 2020) and ``TauFactor``'s ``ElectrodeSolver``.
    """
    phase_map = _normalize_phase_diffusivities(phase_diffusivities)
    if phase is None and not phase_map:
        raise TypeError(
            "electrode_tortuosity() missing required argument: 'phase' "
            "(pass e.g. phase=0 or phase=1, or specify phase_diffusivities={...})"
        )
    inlet_key = inlet.strip().lower()
    if inlet_key in ("lo", "low"):
        inlet_is_lo = True
        inlet_canon = "lo"
    elif inlet_key in ("hi", "high"):
        inlet_is_lo = False
        inlet_canon = "hi"
    else:
        raise ValueError(f"inlet must be 'lo' or 'hi', got {inlet!r}")
    sm_canon = _normalize_electrode_source_mode(source_mode)

    _normalize_mlmg_precision(mlmg_precision)
    eff_phase = int(phase) if phase is not None else int(next(iter(phase_map)))
    _ensure_initialized()

    d_int = _parse_direction_int(direction)
    dir_upper = _DIR_NAMES[d_int].upper()
    solver_norm = str(solver).strip().lower()
    if solver_norm not in ("auto", "mlmg", "pure", "pure-python", "pure_python", "scipy"):
        raise ValueError(
            f"Unsupported solver {solver!r} for electrode_tortuosity; choose 'auto', 'mlmg', or 'pure'."
        )

    if _is_pure_python() or solver_norm in ("pure", "pure-python", "pure_python", "scipy"):
        from . import _solver
        from ._io import write_amrex_plotfile

        arr, vz = _resolve_pure_input(data, voxel_size=voxel_size)
        raw = _solver.solve_electrode_tortuosity(
            arr,
            phase=eff_phase,
            direction=2 - d_int,
            inlet_is_lo=inlet_is_lo,
            tol=float(mlmg_eps),
            maxiter=max(int(mlmg_maxiter), 2000),
            voxel_size=vz,
            phase_diffusivities=phase_map if phase_map else None,
            return_field=bool(return_field or write_plotfile),
            source_mode=sm_canon,
        )
        if raw["open_volume_fraction"] <= 0.0:
            raise PercolationError(
                f"No conducting pores are reachable from the {inlet_canon} separator face "
                f"in the {_DIR_NAMES[d_int]} direction."
            )
        if not raw["solver_converged"]:
            raise ConvergenceError(
                f"ElectrodeTortuosity solver did not converge after {raw['iterations']} "
                f"iterations (residual={raw['residual_norm']:.2e})"
            )
        plt_path: Optional[str] = None
        if write_plotfile and raw["solution_field"] is not None:
            subdir = f"electrode_tortuosity_{inlet_canon}_{d_int}"
            out_dir = write_amrex_plotfile(
                Path(results_path) / subdir,
                {"reaction_potential": raw["solution_field"]},
                voxel_size=vz,
            )
            plt_path = str(out_dir)

        return ElectrodeTortuosityResult(
            tortuosity=float(raw["tortuosity"]),
            effective_diffusivity=float(raw["effective_diffusivity"]),
            open_volume_fraction=float(raw["open_volume_fraction"]),
            through_volume_fraction=float(raw["through_volume_fraction"]),
            dead_end_volume_fraction=float(raw["dead_end_volume_fraction"]),
            total_volume_fraction=float(raw["total_volume_fraction"]),
            inlet=inlet_canon,
            direction=dir_upper,
            solver_converged=bool(raw["solver_converged"]),
            iterations=int(raw["iterations"]),
            residual_norm=float(raw["residual_norm"]),
            source_mode=sm_canon,
            solution_field=raw["solution_field"] if return_field else None,
            plotfile_path=plt_path,
        )

    _core = _get_core()
    img = _numpy_to_voxelimage(data, max_grid_size, voxel_size=voxel_size)
    d_enum = _parse_direction(direction)
    prec_enum = _parse_mlmg_precision(mlmg_precision)
    res_dir = os.fspath(results_path)

    et = _core.ElectrodeTortuosity(
        img,
        vf=0.0,
        phase=eff_phase,
        dir=d_enum,
        inlet_is_lo=inlet_is_lo,
        results_path=res_dir,
        verbose=int(verbose),
        write_plotfile=bool(write_plotfile),
        eps=float(mlmg_eps),
        maxiter=int(mlmg_maxiter),
        max_coarsening_level=int(mlmg_max_coarsening_level),
        phase_coeffs=phase_map,
        precision=prec_enum,
        source_mode=sm_canon,
    )
    if float(et.open_volume_fraction) <= 0.0:
        raise PercolationError(
            f"No conducting pores are reachable from the {inlet_canon} separator face "
            f"in the {_DIR_NAMES[d_int]} direction."
        )
    tau_val = float(et.value())
    if not bool(et.solver_converged):
        raise ConvergenceError(
            f"ElectrodeTortuosity solver did not converge after {et.iterations} "
            f"iterations (residual={et.residual_norm:.2e})"
        )
    sol_arr = et.get_solution(img) if return_field else None
    plt_cpp: Optional[str] = (
        str(Path(res_dir) / f"electrode_tortuosity_{inlet_canon}_{d_int}")
        if write_plotfile
        else None
    )
    return ElectrodeTortuosityResult(
        tortuosity=tau_val,
        effective_diffusivity=float(et.effective_diffusivity),
        open_volume_fraction=float(et.open_volume_fraction),
        through_volume_fraction=float(et.through_volume_fraction),
        dead_end_volume_fraction=float(et.dead_end_volume_fraction),
        total_volume_fraction=float(et.total_volume_fraction),
        inlet=inlet_canon,
        direction=dir_upper,
        solver_converged=bool(et.solver_converged),
        iterations=int(et.iterations),
        residual_norm=float(et.residual_norm),
        source_mode=sm_canon,
        solution_field=sol_arr,
        plotfile_path=plt_cpp,
    )


def electrode_tortuosity_all(
    data: DataInputArg,
    phase: Optional[int] = None,
    *,
    inlet: str = "lo",
    source_mode: str = "pore_volume",
    voxel_size: Optional[VoxelSizeArg] = None,
    phase_diffusivities: Optional[Mapping[int, float]] = None,
    solver: str = "auto",
    mlmg_eps: float = 1.0e-9,
    mlmg_maxiter: int = 200,
    mlmg_precision: Union[str, "MLMGPrecision"] = "float64",
    return_field: bool = False,
    max_grid_size: Union[int, str] = "auto",
    verbose: int = 0,
) -> dict[str, Optional[ElectrodeTortuosityResult]]:
    """Compute blocking-electrode tortuosity along all 3 axes ``('x', 'y', 'z')``."""
    out: dict[str, Optional[ElectrodeTortuosityResult]] = {}
    for axis in ("x", "y", "z"):
        try:
            out[axis] = electrode_tortuosity(
                data,
                phase=phase,
                direction=axis,
                inlet=inlet,
                source_mode=source_mode,
                voxel_size=voxel_size,
                phase_diffusivities=phase_diffusivities,
                solver=solver,
                mlmg_eps=mlmg_eps,
                mlmg_maxiter=mlmg_maxiter,
                mlmg_precision=mlmg_precision,
                return_field=return_field,
                max_grid_size=max_grid_size,
                verbose=verbose,
            )
        except PercolationError:
            out[axis] = None
    return out


@dataclasses.dataclass
class TortuositySensitivityResult:
    """Result of an exact discrete self-adjoint Fréchet transport sensitivity solve.

    For a continuous voxelwise indicator/density field ``theta`` clipped to ``[0, 1]``
    with cellwise diffusivity ``D_p(theta_p)`` (``"linear"``, ``"harmonic"``, or ``"simp"``),
    computes ``effective_diffusivity``, bulk-porosity tortuosity
    ``bulk_tortuosity = tortuosity = d_high * mean(clip(theta, 0, 1)) / D_eff``,
    and their exact discrete voxelwise gradients ``d_deff_d_theta`` and ``d_tau_d_theta``
    in a single self-adjoint PDE solve.

    Note
    ----
    ``bulk_tortuosity`` (and its alias ``tortuosity``) normalises ``D_eff`` by the
    differentiable total volume fraction ``mean(theta)``, matching
    :attr:`TortuosityResult.bulk_tortuosity` as ``d_low -> 0`` on binary masks.
    By contrast, :attr:`TortuosityResult.tortuosity` normalises by the percolating
    volume fraction ``active_volume_fraction`` (excluding isolated pockets, which is a
    discrete topological filter with zero gradient almost everywhere).
    """

    effective_diffusivity: float
    tortuosity: float
    mean_theta: float
    d_deff_d_theta: np.ndarray
    d_tau_d_theta: np.ndarray
    direction: str
    interpolation: str
    d_high: float
    d_low: float
    simp_power: float
    solver_converged: bool
    iterations: int
    residual_norm: float
    potential_field: Optional[np.ndarray] = None

    @property
    def bulk_tortuosity(self) -> float:
        """Bulk-porosity tortuosity ``d_high * mean(theta) / D_eff`` (matches ``TortuosityResult.bulk_tortuosity``)."""
        return float(self.tortuosity)

    @property
    def grad_bulk_tortuosity(self) -> np.ndarray:
        """Exact voxelwise gradient ``d(bulk_tortuosity) / d(theta)``."""
        return self.d_tau_d_theta

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable summary dictionary."""
        return {
            "direction": self.direction,
            "interpolation": self.interpolation,
            "effective_diffusivity": float(self.effective_diffusivity),
            "bulk_tortuosity": float(self.tortuosity),
            "tortuosity": float(self.tortuosity),
            "mean_theta": float(self.mean_theta),
            "d_high": float(self.d_high),
            "d_low": float(self.d_low),
            "simp_power": float(self.simp_power),
            "converged": bool(self.solver_converged),
            "iterations": int(self.iterations),
            "residual_norm": float(self.residual_norm),
        }

    def _repr_html_(self) -> str:
        return (
            "<table>"
            "<tr><th>Sensitivity Metric</th><th>Value</th></tr>"
            f"<tr><td>Direction / Law</td><td>{self.direction} / {self.interpolation}</td></tr>"
            f"<tr><td>D_eff(theta)</td><td>{self.effective_diffusivity:.6e}</td></tr>"
            f"<tr><td>Bulk tortuosity(theta)</td><td>{self.tortuosity:.6f}</td></tr>"
            f"<tr><td>Mean theta</td><td>{self.mean_theta:.6f}</td></tr>"
            f"<tr><td>||d D_eff / d theta||_2</td><td>{float(np.linalg.norm(self.d_deff_d_theta)):.6e}</td></tr>"
            f"<tr><td>||d tau_bulk / d theta||_2</td><td>{float(np.linalg.norm(self.d_tau_d_theta)):.6e}</td></tr>"
            "</table>"
        )


def tortuosity_gradient(
    theta: Any,
    *,
    direction: Union[str, "Direction"] = "z",
    d_high: float = 1.0,
    d_low: float = 1.0e-6,
    interpolation: str = "linear",
    simp_power: float = 3.0,
    voxel_size: Optional[VoxelSizeArg] = None,
    solver: str = "mlmg",
    inner_tol: float = 1.0e-11,
    inner_maxiter: int = 200,
    return_potential: bool = False,
    strict_bounds: bool = False,
    max_grid_size: Union[int, str] = "auto",
) -> TortuositySensitivityResult:
    """Compute ``D_eff(theta)``, ``bulk_tortuosity(theta)``, and exact Fréchet gradients w.r.t. ``theta``.

    Because ``D_eff(theta)`` is the minimum of the symmetric positive-definite 7-point
    harmonic-mean finite-volume Dirichlet energy ``J(theta) = min_v E(theta, v)``,
    Danskin's theorem / discrete self-adjointness yields the exact gradient with respect
    to all ``N`` voxels from the forward potential ``v*`` alone (zero extra adjoint solve).
    Non-variational transport functionals (such as reaction-source electrode tortuosity)
    require a separate adjoint linear solve; certified greyscale lower/upper bounds use
    :func:`certify_bounds_gradient` via dual FISTA multipliers.

    Notes on Binary Parity & Box Constraints
    ----------------------------------------
    - With the default ``d_low=1e-6``, ``effective_diffusivity`` and ``bulk_tortuosity``
      match :func:`tortuosity` (and :attr:`TortuosityResult.bulk_tortuosity`) to ``~1e-5``
      on binary masks.  Note that :attr:`TortuosityResult.tortuosity` divides by the
      percolating ``active_volume_fraction`` rather than ``mean(theta)``.
    - Entries outside ``[0, 1]`` are clamped to ``[0, 1]`` with exact chain-rule zero
      derivative (both ``d_deff_d_theta`` and ``d_tau_d_theta`` equal ``0`` where
      ``theta < 0`` or ``theta > 1``), or raise ``ValueError`` if ``strict_bounds=True``.
      For unconstrained gradient-based optimisation (e.g. Adam), parameterise logits ``z``
      via ``theta = torch.sigmoid(z)``.
    """
    if not (d_high > 0.0 and d_low > 0.0):
        raise ValueError(f"d_high and d_low must be > 0, got d_high={d_high}, d_low={d_low}")
    if simp_power < 1.0:
        raise ValueError(f"simp_power must be >= 1.0, got {simp_power}")

    interp_norm = interpolation.strip().lower()
    if interp_norm in ("linear", "voigt"):
        interp_norm = "linear"
    elif interp_norm in ("harmonic", "reuss"):
        interp_norm = "harmonic"
    elif interp_norm != "simp":
        raise ValueError(
            f"interpolation must be 'linear', 'harmonic', or 'simp', got {interpolation!r}"
        )

    _ensure_initialized()
    d_int = _parse_direction_int(direction)
    dir_upper = _DIR_NAMES[d_int].upper()
    numpy_axis = 2 - d_int

    if isinstance(theta, np.ndarray) and np.issubdtype(theta.dtype, np.floating):
        if theta.ndim != 3:
            raise ValueError(f"tortuosity_gradient expects a 3-D array, got shape {theta.shape}")
        th_zyx = np.ascontiguousarray(theta, dtype=np.float64)
        vz_zyx = _normalize_voxel_size(voxel_size)
    else:
        th_zyx, vz_zyx = _extract_greyscale_array(
            theta, voxel_size=voxel_size, clip_to_unit=False
        )

    if not np.all(np.isfinite(th_zyx)):
        raise ValueError("tortuosity_gradient input contains non-finite (NaN or Inf) values")
    if strict_bounds and bool(np.any((th_zyx < 0.0) | (th_zyx > 1.0))):
        th_min, th_max = float(np.min(th_zyx)), float(np.max(th_zyx))
        raise ValueError(
            f"tortuosity_gradient received values outside [0, 1] "
            f"(min={th_min:.6g}, max={th_max:.6g}) with strict_bounds=True; "
            f"apply sigmoid(z) or clamp explicitly before calling."
        )

    solver_norm = solver.strip().lower()
    if _is_pure_python() or solver_norm in ("pure", "pure-python", "pure_python", "scipy"):
        from . import _certify

        raw_out = _certify.eval_sensitivity_pure(
            th_zyx,
            direction=numpy_axis,
            d_high=float(d_high),
            d_low=float(d_low),
            interpolation=interp_norm,
            simp_power=float(simp_power),
            inner_tol=float(inner_tol),
            inner_maxiter=max(int(inner_maxiter), 400),
            return_potential=bool(return_potential),
            voxel_size_zyx=vz_zyx,
        )
    else:
        _core = _get_core()
        dir_enum = getattr(_core.Direction, dir_upper)
        use_hypre = solver_norm not in ("mlmg", "auto")
        hypre_st = _core.SolverType.PCG
        if use_hypre and solver_norm not in ("hypre", "pcg"):
            hypre_st = _parse_solver_type(solver_norm)
        mgs = (
            _auto_grid_size(th_zyx.shape)
            if isinstance(max_grid_size, str)
            else int(max_grid_size)
        )
        raw_out = dict(
            _core.eval_tortuosity_sensitivity(
                th_zyx,
                dir=dir_enum,
                d_high=float(d_high),
                d_low=float(d_low),
                interpolation=interp_norm,
                simp_power=float(simp_power),
                inner_tol=float(inner_tol),
                inner_maxiter=int(inner_maxiter),
                use_hypre=bool(use_hypre),
                hypre_solver=hypre_st,
                return_potential=bool(return_potential),
                max_grid_size=int(mgs),
                voxel_size_zyx=vz_zyx,
            )
        )

    return TortuositySensitivityResult(
        effective_diffusivity=float(raw_out["effective_diffusivity"]),
        tortuosity=float(raw_out["tortuosity"]),
        mean_theta=float(raw_out["mean_theta"]),
        d_deff_d_theta=np.asarray(raw_out["d_deff_d_theta"], dtype=np.float64),
        d_tau_d_theta=np.asarray(raw_out["d_tau_d_theta"], dtype=np.float64),
        direction=dir_upper,
        interpolation=interp_norm,
        d_high=float(d_high),
        d_low=float(d_low),
        simp_power=float(simp_power),
        solver_converged=bool(raw_out["converged"]),
        iterations=int(raw_out["iterations"]),
        residual_norm=float(raw_out["rel_residual"]),
        potential_field=raw_out.get("potential_field"),
    )


