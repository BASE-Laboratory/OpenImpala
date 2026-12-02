#!/usr/bin/env python3
"""Independent binary forward-solver cross-validation for TomoMaths digital twins.

Reads binary ``uint8`` 3-D microstructures from ``.h5``/``.hdf5`` datasets
(e.g. ``crop_A``, ``crop_B``, ``crop_C``, ``chi_A``, ``chi_B``, ``chi_C``) or
``.tif``/``.tiff``/``.npy`` files, runs both ``TortuosityHypre`` (with explicit
``bc_inlet_outlet="DirichletHalfCellFace"``) and ``TortuosityMLMG`` (and an
optional pure-Python 7-point two-point-flux reference solver), verifies
percolation and cross-solver parity, and writes a structured JSON summary.

Usage
-----
Self-test on synthetic twins A (resolved channel), B (sub-voxel barrier, J=0),
and C (single-voxel bottleneck neck):

    python scripts/verify_tomomaths_twins.py --self-test --size 64 --output twins_report.json

Cross-validate exported HDF5 / TIFF datasets:

    python scripts/verify_tomomaths_twins.py twins_256.h5 --direction Z --output twins_256_report.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

import openimpala as oi
from openimpala import _solver as pure_solver


def build_synthetic_twins(size: int = 32) -> dict[str, np.ndarray]:
    """Generate canonical synthetic binary twins (conducting phase = 1, solid = 0).

    - ``chi_A``: Percolating cylindrical/square channel of half-width ``size // 4`` along Z.
    - ``chi_B``: Same channel severed by a 1-voxel insulating barrier at ``z = size // 2`` (``J = 0``).
    - ``chi_C``: Two wide reservoirs connected across ``z = size // 2`` by a narrow 2x2 neck.
    """
    if size < 8:
        raise ValueError(f"size must be >= 8, got {size}")
    c = size // 2
    hw = max(2, size // 4)

    chi_a = np.zeros((size, size, size), dtype=np.uint8)
    chi_a[:, c - hw : c + hw, c - hw : c + hw] = 1

    chi_b = chi_a.copy()
    chi_b[c, :, :] = 0

    chi_c = chi_a.copy()
    chi_c[c - 1 : c + 1, :, :] = 0
    chi_c[c - 1 : c + 1, c - 1 : c + 1, c - 1 : c + 1] = 1

    return {"chi_A": chi_a, "chi_B": chi_b, "chi_C": chi_c}


def load_binary_volumes(
    inputs: Sequence[Path],
    datasets: Sequence[str] | None = None,
) -> dict[str, np.ndarray]:
    """Load named 3-D binary ``uint8`` volumes from HDF5, TIFF, or NumPy files."""
    volumes: dict[str, np.ndarray] = {}
    for p in inputs:
        suf = p.suffix.lower()
        if suf in (".h5", ".hdf5"):
            import h5py

            with h5py.File(p, "r") as h5f:
                if datasets:
                    keys = list(datasets)
                else:
                    keys = []

                    def _visit(name: str, obj: Any) -> None:
                        if isinstance(obj, h5py.Dataset) and obj.ndim == 3:
                            keys.append(name)

                    h5f.visititems(_visit)
                for k in keys:
                    arr = np.asarray(h5f[k])
                    label = f"{p.stem}:{k}" if len(inputs) > 1 else k
                    volumes[label] = (arr > 0).astype(np.uint8)
        elif suf in (".tif", ".tiff"):
            import tifffile

            arr = np.asarray(tifffile.imread(p))
            volumes[p.stem] = (arr > 0).astype(np.uint8)
        elif suf == ".npy":
            arr = np.asarray(np.load(p))
            volumes[p.stem] = (arr > 0).astype(np.uint8)
        else:
            raise ValueError(f"Unsupported input format '{p}' (expected .h5, .tif, or .npy)")
    return volumes


def evaluate_binary_volume(
    arr: np.ndarray,
    *,
    phase: int = 1,
    direction: str = "Z",
    bc_inlet_outlet: str = "DirichletHalfCellFace",
    tol: float = 1e-11,
    maxiter: int = 500,
    compare_reference: bool = False,
) -> dict[str, Any]:
    """Run HYPRE, MLMG, and optional pure-Python reference solves on a binary 3-D volume."""
    if arr.ndim != 3:
        raise ValueError(f"Expected 3-D volume, got shape {arr.shape}")

    arr_i32 = np.ascontiguousarray(arr, dtype=np.int32)
    dir_upper = direction.strip().upper()
    dir_map = {"X": 0, "Y": 1, "Z": 2}
    if dir_upper not in dir_map:
        raise ValueError(f"direction must be X, Y, or Z, got {direction!r}")
    numpy_axis = 2 - dir_map[dir_upper]

    total_vf = float(np.mean(arr_i32 == phase))
    perc = oi.percolation_check(arr_i32, phase=phase, direction=dir_upper)

    entry: dict[str, Any] = {
        "shape_zyx": list(arr_i32.shape),
        "direction": dir_upper,
        "bc_inlet_outlet": bc_inlet_outlet,
        "conducting_phase": int(phase),
        "total_volume_fraction": total_vf,
        "percolates": bool(perc.percolates),
        "active_volume_fraction": float(perc.active_volume_fraction),
    }

    if not perc.percolates or perc.active_volume_fraction == 0.0:
        entry.update(
            {
                "tortuosity": None,
                "D_eff_norm": 0.0,
                "flux_in": 0.0,
                "flux_out": 0.0,
                "plane_flux_max_dev": 0.0,
                "solver_iterations": 0,
                "final_relative_residual": 0.0,
                "solvers": {
                    "hypre": {"D_eff_norm": 0.0, "percolates": False},
                    "mlmg": {"D_eff_norm": 0.0, "percolates": False},
                },
                "cross_solver_abs_diff": 0.0,
            }
        )
        return entry

    oi.Session.ensure_active()
    solvers_report: dict[str, Any] = {}
    if not oi.Session._pure_python:
        core = oi._core
        d_enum = getattr(core.Direction, dir_upper)
        bc_enum = getattr(core.BCType, bc_inlet_outlet)
        mgs = max(16, min(128, max(arr_i32.shape)))
        img = core.VoxelImage.from_numpy(arr_i32, mgs, dx=1.0, dy=1.0, dz=1.0)

        hypre = core.TortuosityHypre(
            img,
            total_vf,
            int(phase),
            d_enum,
            core.SolverType.PCG,
            ".",
            0.0,
            1.0,
            0,
            False,
            core.PrecondType.PFMG,
            {},
            bc_enum,
            float(tol),
            int(maxiter),
        )
        tau_hypre = float(hypre.value())
        deff_hypre = float(hypre.effective_diffusivity)
        solvers_report["hypre"] = {
            "active_volume_fraction": float(hypre.active_volume_fraction),
            "tortuosity": tau_hypre,
            "D_eff_norm": deff_hypre,
            "flux_in": float(hypre.flux_in),
            "flux_out": float(hypre.flux_out),
            "plane_flux_max_dev": float(hypre.plane_flux_max_deviation),
            "solver_iterations": int(hypre.iterations),
            "final_relative_residual": float(hypre.residual_norm),
        }

        mlmg = core.TortuosityMLMG(
            img,
            total_vf,
            int(phase),
            d_enum,
            ".",
            0.0,
            1.0,
            0,
            False,
            float(tol),
            int(maxiter),
            30,
            {},
            core.MLMGPrecision.Float64,
        )
        tau_mlmg = float(mlmg.value())
        deff_mlmg = float(mlmg.effective_diffusivity)
        solvers_report["mlmg"] = {
            "active_volume_fraction": float(mlmg.active_volume_fraction),
            "tortuosity": tau_mlmg,
            "D_eff_norm": deff_mlmg,
            "flux_in": float(mlmg.flux_in),
            "flux_out": float(mlmg.flux_out),
            "plane_flux_max_dev": float(mlmg.plane_flux_max_deviation),
            "solver_iterations": int(mlmg.iterations),
            "final_relative_residual": float(mlmg.residual_norm),
        }
        primary = solvers_report["hypre"]
        cross_diff = abs(deff_hypre - deff_mlmg)
    else:
        py_res = pure_solver.solve_tortuosity(
            arr_i32,
            phase=int(phase),
            direction=numpy_axis,
            tol=float(tol),
            maxiter=max(int(maxiter), 3000),
            voxel_size=(1.0, 1.0, 1.0),
            return_field=False,
            bc_inlet_outlet=bc_inlet_outlet,
        )
        solvers_report["pure_python"] = {
            "active_volume_fraction": float(py_res["active_volume_fraction"]),
            "tortuosity": float(py_res["tortuosity"]),
            "D_eff_norm": float(py_res["effective_diffusivity"]),
            "flux_in": float(py_res["flux_in"]),
            "flux_out": float(py_res["flux_out"]),
            "plane_flux_max_dev": 0.0,
            "solver_iterations": int(py_res["iterations"]),
            "final_relative_residual": float(py_res["residual_norm"]),
        }
        primary = solvers_report["pure_python"]
        cross_diff = 0.0

    if compare_reference and "pure_python" not in solvers_report:
        py_res = pure_solver.solve_tortuosity(
            arr_i32,
            phase=int(phase),
            direction=numpy_axis,
            tol=float(tol),
            maxiter=max(int(maxiter), 4000),
            voxel_size=(1.0, 1.0, 1.0),
            return_field=False,
            bc_inlet_outlet=bc_inlet_outlet,
        )
        solvers_report["reference_2pt_flux"] = {
            "active_volume_fraction": float(py_res["active_volume_fraction"]),
            "tortuosity": float(py_res["tortuosity"]),
            "D_eff_norm": float(py_res["effective_diffusivity"]),
            "flux_in": float(py_res["flux_in"]),
            "flux_out": float(py_res["flux_out"]),
            "solver_iterations": int(py_res["iterations"]),
            "final_relative_residual": float(py_res["residual_norm"]),
        }
        cross_diff = max(
            cross_diff,
            abs(primary["D_eff_norm"] - float(py_res["effective_diffusivity"])),
        )

    entry.update(
        {
            "tortuosity": primary["tortuosity"],
            "D_eff_norm": primary["D_eff_norm"],
            "flux_in": primary["flux_in"],
            "flux_out": primary["flux_out"],
            "plane_flux_max_dev": primary["plane_flux_max_dev"],
            "solver_iterations": primary["solver_iterations"],
            "final_relative_residual": primary["final_relative_residual"],
            "solvers": solvers_report,
            "cross_solver_abs_diff": float(cross_diff),
        }
    )
    return entry


def verify_volumes(
    volumes: dict[str, np.ndarray],
    *,
    phase: int = 1,
    direction: str = "Z",
    bc_inlet_outlet: str = "DirichletHalfCellFace",
    tol: float = 1e-11,
    maxiter: int = 500,
    compare_reference: bool = False,
    cross_tol: float = 1e-6,
) -> dict[str, Any]:
    """Evaluate a dictionary of named binary volumes and check cross-solver agreement."""
    results: dict[str, Any] = {}
    for name, arr in volumes.items():
        rep = evaluate_binary_volume(
            arr,
            phase=phase,
            direction=direction,
            bc_inlet_outlet=bc_inlet_outlet,
            tol=tol,
            maxiter=maxiter,
            compare_reference=compare_reference,
        )
        if rep["cross_solver_abs_diff"] > cross_tol:
            raise AssertionError(
                f"Cross-solver D_eff_norm disagreement on '{name}': "
                f"{rep['cross_solver_abs_diff']:.3e} > {cross_tol:.3e}"
            )
        results[name] = rep
    oi.Session.ensure_active()
    return {
        "openimpala_version": oi.__version__,
        "backend": "cpp" if not oi.Session._pure_python else "pure_python",
        "direction": direction.upper(),
        "bc_inlet_outlet": bc_inlet_outlet,
        "specimens": results,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="*", type=Path, help="Input .h5, .tif, or .npy files")
    parser.add_argument("--datasets", type=str, default=None, help="Comma-separated HDF5 dataset names")
    parser.add_argument("--phase", type=int, default=1, help="Conducting phase ID (default: 1)")
    parser.add_argument("--direction", type=str, default="Z", choices=["X", "Y", "Z", "x", "y", "z"])
    parser.add_argument("--bc", type=str, default="DirichletHalfCellFace")
    parser.add_argument("--tol", type=float, default=1e-11)
    parser.add_argument("--maxiter", type=int, default=500)
    parser.add_argument("--cross-tol", type=float, default=1e-6)
    parser.add_argument("--compare-reference", action="store_true")
    parser.add_argument("--self-test", action="store_true", help="Run synthetic Specimens A, B, C check")
    parser.add_argument("--size", type=int, default=32, help="Grid size for --self-test (default: 32)")
    parser.add_argument("--output", "-o", type=Path, default=None, help="Output JSON report path")
    args = parser.parse_args(argv)

    if args.self_test:
        vols = build_synthetic_twins(size=args.size)
    else:
        if not args.inputs:
            parser.error("Provide at least one input file or pass --self-test")
        ds_list = [s.strip() for s in args.datasets.split(",") if s.strip()] if args.datasets else None
        vols = load_binary_volumes(args.inputs, datasets=ds_list)

    summary = verify_volumes(
        vols,
        phase=args.phase,
        direction=args.direction.upper(),
        bc_inlet_outlet=args.bc,
        tol=args.tol,
        maxiter=args.maxiter,
        compare_reference=bool(args.compare_reference or (args.self_test and args.size <= 64)),
        cross_tol=args.cross_tol,
    )

    if args.self_test:
        spec = summary["specimens"]
        assert abs(spec["chi_A"]["D_eff_norm"] - spec["chi_A"]["active_volume_fraction"]) < 1e-9
        assert spec["chi_B"]["D_eff_norm"] == 0.0 and not spec["chi_B"]["percolates"]
        assert 0.0 < spec["chi_C"]["D_eff_norm"] < spec["chi_A"]["D_eff_norm"]

    payload = json.dumps(summary, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
