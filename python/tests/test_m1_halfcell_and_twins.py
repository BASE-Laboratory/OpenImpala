"""Milestone 1 tests: DirichletHalfCellFace vs DirichletCellCenter BCs & twin cross-validation."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

import openimpala as oi


def _load_twin_script():
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "verify_tomomaths_twins.py"
    spec = importlib.util.spec_from_file_location("verify_tomomaths_twins", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("n", [12, 16, 24])
def test_half_cell_vs_cell_center_n_invariance_uniform(n: int) -> None:
    """DirichletHalfCellFace gives exact tau=1 for any N; DirichletCellCenter gives (N-1)/N."""
    cube = np.ones((n, n, n), dtype=np.int32)

    res_half = oi.tortuosity(
        cube,
        phase=1,
        direction="z",
        solver="pcg",
        bc_inlet_outlet="DirichletHalfCellFace",
        voxel_size=1.0,
        hypre_eps=1e-12,
    )
    assert abs(res_half.tortuosity - 1.0) < 1e-10
    assert abs(res_half.effective_diffusivity - 1.0) < 1e-10

    if not oi.Session._pure_python:
        res_mlmg = oi.tortuosity(
            cube,
            phase=1,
            direction="z",
            solver="mlmg",
            bc_inlet_outlet="DirichletHalfCellFace",
            voxel_size=1.0,
            mlmg_eps=1e-12,
        )
        assert abs(res_mlmg.tortuosity - 1.0) < 1e-10
        assert abs(res_mlmg.effective_diffusivity - 1.0) < 1e-10

    res_cc = oi.tortuosity(
        cube,
        phase=1,
        direction="z",
        solver="pcg",
        bc_inlet_outlet="DirichletCellCenter",
        voxel_size=1.0,
        hypre_eps=1e-12,
    )
    expected_tau_cc = (n - 1.0) / n
    expected_deff_cc = n / (n - 1.0)
    assert abs(res_cc.tortuosity - expected_tau_cc) < 1e-9
    assert abs(res_cc.effective_diffusivity - expected_deff_cc) < 1e-9


def test_half_cell_exact_reuss_and_voigt_two_slabs() -> None:
    """Two-slab laminates match exact Reuss (series) and Voigt (parallel) on finite N=16."""
    n = 16
    d0, d1 = 1.0, 0.25
    slabs_z = np.zeros((n, n, n), dtype=np.int32)
    slabs_z[n // 2 :, :, :] = 1

    expected_reuss = 2.0 * d0 * d1 / (d0 + d1)
    expected_voigt = 0.5 * (d0 + d1)

    res_series = oi.tortuosity(
        slabs_z,
        direction="z",
        solver="pcg",
        phase_diffusivities={0: d0, 1: d1},
        bc_inlet_outlet="DirichletHalfCellFace",
        voxel_size=1.0,
        hypre_eps=1e-12,
    )
    assert abs(res_series.effective_diffusivity - expected_reuss) < 1e-10

    res_parallel = oi.tortuosity(
        slabs_z,
        direction="x",
        solver="pcg",
        phase_diffusivities={0: d0, 1: d1},
        bc_inlet_outlet="DirichletHalfCellFace",
        voxel_size=1.0,
        hypre_eps=1e-12,
    )
    assert abs(res_parallel.effective_diffusivity - expected_voigt) < 1e-10


def test_verify_tomomaths_twins_self_test_and_h5_roundtrip(tmp_path: Path) -> None:
    """Verify Specimens A, B, C cross-solver parity (<1e-8) and HDF5/TIFF CLI report output."""
    mod = _load_twin_script()
    out_json = tmp_path / "twins_self_test.json"
    rc = mod.main(["--self-test", "--size", "24", "--cross-tol", "1e-8", "--output", str(out_json)])
    assert rc == 0
    assert out_json.is_file()

    h5py = pytest.importorskip("h5py")
    h5_path = tmp_path / "twins.h5"
    twins = mod.build_synthetic_twins(size=16)
    with h5py.File(h5_path, "w") as f:
        for k, v in twins.items():
            f.create_dataset(k, data=v)

    h5_report = tmp_path / "twins_h5.json"
    rc2 = mod.main(
        [
            str(h5_path),
            "--datasets",
            "chi_A,chi_B,chi_C",
            "--compare-reference",
            "--cross-tol",
            "1e-8",
            "--output",
            str(h5_report),
        ]
    )
    assert rc2 == 0
    import json

    rep = json.loads(h5_report.read_text(encoding="utf-8"))
    assert rep["specimens"]["chi_B"]["D_eff_norm"] == 0.0
    assert rep["specimens"]["chi_C"]["D_eff_norm"] > 0.0
    assert rep["specimens"]["chi_C"]["cross_solver_abs_diff"] < 1e-8
