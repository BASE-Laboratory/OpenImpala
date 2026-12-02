"""Tests for OpenImpala v5.4.0 features:

1. Differentiable transport sensitivity (``tortuosity_gradient``) & optional
   PyTorch ``torch.autograd`` bridge (``openimpala.autograd``).
2. Blocking-electrode / reaction-source tortuosity (``electrode_tortuosity``,
   ``electrode_tortuosity_all``, ``to_pybamm_parameters(tortuosity_mode="electrode")``,
   ``openimpala analyze --electrode-tortuosity``, and ``Diffusion`` JSON output).
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from unittest import mock

import numpy as np
import pytest

import openimpala as oi
from openimpala.cli import main as cli_main


class _CalibratedVolumeStub:
    """Minimal structural VolumeProtocol object without importing basecoat."""

    def __init__(self, data: np.ndarray, spacing_m: tuple[float, float, float] | None) -> None:
        self.data = data
        self._spacing_m = spacing_m

    def spacing_in(self, unit: str) -> tuple[float, float, float]:
        assert unit == "m"
        if self._spacing_m is None:
            raise ValueError("uncalibrated voxel units")
        return self._spacing_m


@pytest.fixture(scope="module", autouse=True)
def _oi_session():
    with oi.Session():
        yield


# ===========================================================================
# 1. Differentiable Transport Sensitivity (Issue #66)
# ===========================================================================


@pytest.mark.parametrize("interpolation", ["linear", "harmonic", "simp"])
@pytest.mark.parametrize("direction", ["x", "y", "z"])
def test_tortuosity_gradient_finite_difference_and_backend_parity(
    interpolation: str, direction: str
) -> None:
    rng = np.random.default_rng(1234)
    theta = rng.uniform(0.15, 0.85, size=(6, 5, 7)).astype(np.float64)
    eta = rng.standard_normal(size=theta.shape).astype(np.float64)
    eta /= np.linalg.norm(eta)

    d_high = 2.4e-10
    d_low = 1.2e-11
    vz = (60e-9, 50e-9, 40e-9)

    res_auto = oi.tortuosity_gradient(
        theta,
        direction=direction,
        d_high=d_high,
        d_low=d_low,
        interpolation=interpolation,
        simp_power=3.0,
        voxel_size=vz,
        inner_tol=1e-13,
        return_potential=True,
    )
    res_pure = oi.tortuosity_gradient(
        theta,
        direction=direction,
        d_high=d_high,
        d_low=d_low,
        interpolation=interpolation,
        simp_power=3.0,
        voxel_size=vz,
        solver="pure",
        inner_tol=1e-13,
        return_potential=True,
    )

    assert res_auto.solver_converged
    assert res_auto.potential_field is not None
    assert res_auto.potential_field.shape == theta.shape
    assert "<table>" in res_auto._repr_html_()

    np.testing.assert_allclose(
        res_auto.effective_diffusivity, res_pure.effective_diffusivity, rtol=1e-10, atol=1e-22
    )
    np.testing.assert_allclose(res_auto.tortuosity, res_pure.tortuosity, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(
        res_auto.d_deff_d_theta, res_pure.d_deff_d_theta, rtol=1e-9, atol=1e-22
    )
    np.testing.assert_allclose(
        res_auto.d_tau_d_theta, res_pure.d_tau_d_theta, rtol=1e-9, atol=1e-11
    )

    # Central finite-difference directional derivative check
    delta = 1.0e-6
    rp = oi.tortuosity_gradient(
        theta + delta * eta,
        direction=direction,
        d_high=d_high,
        d_low=d_low,
        interpolation=interpolation,
        simp_power=3.0,
        voxel_size=vz,
        solver="pure",
        inner_tol=1e-13,
    )
    rm = oi.tortuosity_gradient(
        theta - delta * eta,
        direction=direction,
        d_high=d_high,
        d_low=d_low,
        interpolation=interpolation,
        simp_power=3.0,
        voxel_size=vz,
        solver="pure",
        inner_tol=1e-13,
    )

    fd_deff = (rp.effective_diffusivity - rm.effective_diffusivity) / (2.0 * delta)
    ad_deff = float(np.sum(res_auto.d_deff_d_theta * eta))
    np.testing.assert_allclose(ad_deff, fd_deff, rtol=1e-6, atol=1e-20)

    fd_tau = (rp.tortuosity - rm.tortuosity) / (2.0 * delta)
    ad_tau = float(np.sum(res_auto.d_tau_d_theta * eta))
    np.testing.assert_allclose(ad_tau, fd_tau, rtol=1e-6, atol=1e-10)


def test_tortuosity_gradient_hypre_protocol_and_validation() -> None:
    theta = np.full((6, 6, 6), 1.0, dtype=np.float64)
    uncal = _CalibratedVolumeStub(theta, None)
    with pytest.raises(oi.UnitCalibrationError):
        oi.tortuosity_gradient(uncal, direction="z")

    cal = _CalibratedVolumeStub(theta, (50e-9, 50e-9, 50e-9))
    res = oi.tortuosity_gradient(cal, direction="z", d_high=1.0, d_low=0.02, solver="pcg")
    assert res.effective_diffusivity == pytest.approx(1.0, rel=1e-10)
    assert res.tortuosity == pytest.approx(1.0, rel=1e-10)
    assert float(np.sum(res.d_deff_d_theta)) == pytest.approx(0.98, rel=1e-9)
    assert float(np.sum(res.d_tau_d_theta)) == pytest.approx(0.02, rel=1e-9)

    # SIMP p=1 reduces identically to linear
    res_simp1 = oi.tortuosity_gradient(
        cal, direction="z", d_high=1.0, d_low=0.02, interpolation="simp", simp_power=1.0
    )
    np.testing.assert_allclose(res_simp1.d_deff_d_theta, res.d_deff_d_theta, rtol=1e-10)

    with pytest.raises(ValueError, match="d_high and d_low"):
        oi.tortuosity_gradient(theta, d_high=0.0, d_low=0.1)
    with pytest.raises(ValueError, match="simp_power"):
        oi.tortuosity_gradient(theta, simp_power=0.5)
    with pytest.raises(ValueError, match="interpolation"):
        oi.tortuosity_gradient(theta, interpolation="cubic")
    with pytest.raises(ValueError, match="3-D"):
        oi.tortuosity_gradient(np.ones((4, 4), dtype=np.float64))


def test_autograd_zero_runtime_torch_dependency() -> None:
    # Importing openimpala.autograd must never require torch at import time
    assert hasattr(oi.autograd, "torch_effective_diffusivity")
    assert hasattr(oi.autograd, "torch_tortuosity")

    with mock.patch.dict(sys.modules, {"torch": None}):
        with pytest.raises(ImportError, match="openimpala\\[torch\\]"):
            oi.torch_effective_diffusivity(np.ones((4, 4, 4)))


def test_autograd_forward_backward_contract_without_torch() -> None:
    """Exercise every forward/backward/validation branch of autograd.py without PyTorch."""
    import types

    class _FakeTensor:
        def __init__(self, arr: np.ndarray, device: str = "cpu", dtype: str = "float64") -> None:
            self._arr = np.asarray(arr, dtype=np.float64)
            self.device = device
            self.dtype = dtype

        @property
        def ndim(self) -> int:
            return self._arr.ndim

        @property
        def shape(self) -> tuple[int, ...]:
            return self._arr.shape

        def detach(self) -> "_FakeTensor":
            return self

        def to(self, *, device: str = "cpu", dtype: str = "float64") -> "_FakeTensor":
            return _FakeTensor(self._arr, device=device, dtype=dtype)

        def contiguous(self) -> "_FakeTensor":
            return _FakeTensor(np.ascontiguousarray(self._arr), self.device, self.dtype)

        def numpy(self) -> np.ndarray:
            return self._arr

        def squeeze(self, axis: int) -> "_FakeTensor":
            return _FakeTensor(np.squeeze(self._arr, axis=axis), self.device, self.dtype)

        def unsqueeze(self, axis: int) -> "_FakeTensor":
            return _FakeTensor(np.expand_dims(self._arr, axis=axis), self.device, self.dtype)

        def reshape(self, *shape: int) -> "_FakeTensor":
            return _FakeTensor(self._arr.reshape(*shape), self.device, self.dtype)

        def __getitem__(self, idx: object) -> "_FakeTensor":
            return _FakeTensor(self._arr[idx], self.device, self.dtype)  # type: ignore[index]

        def __mul__(self, other: "_FakeTensor") -> "_FakeTensor":
            return _FakeTensor(self._arr * other._arr, self.device, self.dtype)

    last_ctx_holder: dict[str, object] = {}

    class _FakeFunction:
        @classmethod
        def apply(cls, th_in: _FakeTensor) -> _FakeTensor:
            ctx = types.SimpleNamespace()
            out = cls.forward(ctx, th_in)
            last_ctx_holder["cls"] = cls
            last_ctx_holder["ctx"] = ctx
            return out

    fake_torch = types.ModuleType("torch")
    fake_torch.Tensor = _FakeTensor  # type: ignore[attr-defined]
    fake_torch.float64 = "float64"  # type: ignore[attr-defined]
    fake_torch.autograd = types.SimpleNamespace(Function=_FakeFunction)  # type: ignore[attr-defined]
    fake_torch.tensor = lambda v, device="cpu", dtype="float64": _FakeTensor(  # type: ignore[attr-defined]
        np.asarray(v), device=device, dtype=dtype
    )
    fake_torch.as_tensor = lambda v, device="cpu", dtype="float64": _FakeTensor(  # type: ignore[attr-defined]
        np.asarray(v), device=device, dtype=dtype
    )

    rng = np.random.default_rng(99)
    th3 = rng.uniform(0.2, 0.8, size=(4, 4, 4))

    with mock.patch.dict(sys.modules, {"torch": fake_torch}):
        # Validation checks
        with pytest.raises(TypeError, match="torch.Tensor"):
            oi.torch_effective_diffusivity(th3)
        with pytest.raises(ValueError, match="Expected 3-D"):
            oi.torch_effective_diffusivity(_FakeTensor(np.ones((4, 4))))
        with pytest.raises(ValueError, match="singleton channel"):
            oi.torch_effective_diffusivity(_FakeTensor(np.ones((2, 3, 4, 4, 4))))

        # 3-D forward + backward (effective diffusivity)
        out3 = oi.torch_effective_diffusivity(_FakeTensor(th3), direction="z")
        assert out3.shape == ()
        g3 = last_ctx_holder["cls"].backward(  # type: ignore[attr-defined]
            last_ctx_holder["ctx"], _FakeTensor(np.asarray(2.5))
        )
        ref = oi.tortuosity_gradient(th3, direction="z")
        np.testing.assert_allclose(out3.numpy(), ref.effective_diffusivity, rtol=1e-12)
        np.testing.assert_allclose(g3.numpy(), 2.5 * ref.d_deff_d_theta, rtol=1e-12)

        # 4-D forward + backward (tortuosity)
        th4 = np.stack([th3, 1.0 - th3], axis=0)
        out4 = oi.torch_tortuosity(_FakeTensor(th4), direction="x", solver="pure")
        assert out4.shape == (2,)
        g4 = last_ctx_holder["cls"].backward(  # type: ignore[attr-defined]
            last_ctx_holder["ctx"], _FakeTensor(np.array([1.0, -0.5]))
        )
        assert g4.shape == (2, 4, 4, 4)

        # 5-D forward + backward
        th5 = th4[:, None, ...]
        out5 = oi.torch_tortuosity(_FakeTensor(th5), direction="y", solver="pure")
        assert out5.shape == (2,)
        g5 = last_ctx_holder["cls"].backward(  # type: ignore[attr-defined]
            last_ctx_holder["ctx"], _FakeTensor(np.array([0.3, 0.7]))
        )
        assert g5.shape == (2, 1, 4, 4, 4)


def test_autograd_pytorch_gradcheck_if_installed() -> None:
    torch = pytest.importorskip("torch")

    rng = np.random.default_rng(77)
    th_np = rng.uniform(0.2, 0.8, size=(4, 4, 4)).astype(np.float64)
    th_3d = torch.tensor(th_np, dtype=torch.float64, requires_grad=True)

    assert torch.autograd.gradcheck(
        lambda x: oi.torch_effective_diffusivity(
            x, direction="z", d_high=1.2, d_low=0.05, interpolation="simp", simp_power=3.0
        ),
        (th_3d,),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-5,
    )
    assert torch.autograd.gradcheck(
        lambda x: oi.torch_tortuosity(
            x, direction="x", d_high=1.2, d_low=0.05, interpolation="harmonic"
        ),
        (th_3d,),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-5,
    )

    # 4-D (B, Z, Y, X) and 5-D (B, 1, Z, Y, X) batch shapes
    th_5d = torch.tensor(
        np.stack([th_np, 1.0 - th_np], axis=0)[:, None, ...],
        dtype=torch.float32,
        requires_grad=True,
    )
    taus = oi.torch_tortuosity(th_5d, direction="z", solver="pure")
    assert taus.shape == (2,)
    assert taus.dtype == torch.float32
    loss = (taus[0] - 1.5) ** 2 + 0.5 * taus[1]
    loss.backward()
    assert th_5d.grad is not None
    assert th_5d.grad.shape == th_5d.shape
    assert torch.isfinite(th_5d.grad).all()


# ===========================================================================
# 2. Blocking-Electrode / Reaction-Source Tortuosity (Issue #12)
# ===========================================================================


@pytest.mark.parametrize("direction", ["x", "y", "z"])
@pytest.mark.parametrize("inlet", ["lo", "hi"])
def test_electrode_tortuosity_straight_channels_and_parity(
    direction: str, inlet: str, tmp_path: Path
) -> None:
    arr = np.zeros((8, 8, 8), dtype=np.int32)
    if direction == "z":
        arr[:, :4, :] = 1
    elif direction == "y":
        arr[:, :, :4] = 1
    else:
        arr[:4, :, :] = 1

    res_cpp = oi.electrode_tortuosity(
        arr,
        phase=1,
        direction=direction,
        inlet=inlet,
        voxel_size=(40e-9, 50e-9, 60e-9),
        write_plotfile=(direction == "z" and inlet == "lo"),
        results_path=tmp_path,
    )
    res_pure = oi.electrode_tortuosity(
        arr,
        phase=1,
        direction=direction,
        inlet=inlet,
        voxel_size=(40e-9, 50e-9, 60e-9),
        solver="pure",
    )

    assert res_cpp.tortuosity == pytest.approx(1.0, rel=1e-9, abs=1e-9)
    assert res_pure.tortuosity == pytest.approx(1.0, rel=1e-9, abs=1e-9)
    assert res_cpp.effective_diffusivity == pytest.approx(0.5, rel=1e-9)
    assert res_cpp.open_volume_fraction == pytest.approx(0.5)
    assert res_cpp.through_volume_fraction == pytest.approx(0.5)
    assert res_cpp.dead_end_volume_fraction == pytest.approx(0.0, abs=1e-12)
    assert res_cpp.macmullin_number == pytest.approx(2.0, rel=1e-9)
    assert res_cpp.bruggeman_exponent == pytest.approx(1.0, rel=1e-9)
    assert res_cpp.solution_field is not None
    np.testing.assert_allclose(res_cpp.solution_field, res_pure.solution_field, rtol=1e-7, atol=1e-9)
    assert "<table>" in res_cpp._repr_html_()
    d_json = res_cpp.to_dict()
    assert d_json["inlet"] == inlet
    assert d_json["tortuosity"] == pytest.approx(1.0, rel=1e-9)
    if direction == "z" and inlet == "lo":
        assert res_cpp.plotfile_path is not None
        assert Path(res_cpp.plotfile_path).exists()


def test_electrode_tortuosity_orientation_asymmetry_and_precisions() -> None:
    # 2-layer series slab: z < 16 has D1 = 2.0e-10, z >= 16 has D2 = 0.4e-10 (ratio 5:1)
    # Exact continuum: tau(lo) = 7/8*(1) + 1/8*(5) = 1.50; tau(hi) = 7/8*(5) + 1/8*(1) = 4.50
    arr = np.ones((32, 4, 4), dtype=np.int32)
    arr[16:, :, :] = 2
    pdiff = {1: 2.0e-10, 2: 0.4e-10}

    lo_cpp = oi.electrode_tortuosity(
        arr, direction="z", inlet="lo", phase_diffusivities=pdiff, voxel_size=1.0e-6
    )
    hi_cpp = oi.electrode_tortuosity(
        arr, direction="z", inlet="hi", phase_diffusivities=pdiff, voxel_size=1.0e-6
    )
    lo_pure = oi.electrode_tortuosity(
        arr, direction="z", inlet="lo", phase_diffusivities=pdiff, voxel_size=1.0e-6, solver="pure"
    )
    hi_pure = oi.electrode_tortuosity(
        arr, direction="z", inlet="hi", phase_diffusivities=pdiff, voxel_size=1.0e-6, solver="pure"
    )

    assert lo_cpp.tortuosity == pytest.approx(1.50, rel=5e-3)
    assert hi_cpp.tortuosity == pytest.approx(4.50, rel=5e-3)
    assert lo_cpp.tortuosity == pytest.approx(lo_pure.tortuosity, rel=1e-7)
    assert hi_cpp.tortuosity == pytest.approx(hi_pure.tortuosity, rel=1e-7)
    assert lo_cpp.effective_diffusivity == pytest.approx(2.0e-10 / lo_cpp.tortuosity, rel=1e-9)

    # Float32 and Mixed precision agreement
    lo_mix = oi.electrode_tortuosity(
        arr,
        direction="z",
        inlet="lo",
        phase_diffusivities=pdiff,
        mlmg_precision="mixed",
    )
    lo_f32 = oi.electrode_tortuosity(
        arr,
        direction="z",
        inlet="lo",
        phase_diffusivities=pdiff,
        mlmg_precision="float32",
        mlmg_eps=1e-5,
    )
    assert lo_mix.tortuosity == pytest.approx(lo_cpp.tortuosity, rel=1e-6)
    assert lo_f32.tortuosity == pytest.approx(lo_cpp.tortuosity, rel=1e-3)


def test_electrode_tortuosity_dead_end_blind_pores_pybamm_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import struct

    # 1. Trunk + collector dead-end pocket + blind separator pore -> tau_echem > tau_flow
    pocket = np.zeros((8, 8, 8), dtype=np.int32)
    pocket[:, :2, :2] = 1
    pocket[6, :4, 1:7] = 1  # Large dead-end pocket near z=L-1 (does not touch z=7)
    pocket[:3, 6:, :2] = 1  # Blind pore open at z=0 only (does not touch z=7)

    et_pk = oi.electrode_tortuosity(pocket, phase=1, direction="z", inlet="lo")
    fl_pk = oi.tortuosity(pocket, phase=1, direction="z")
    tau_flow_open_ref = et_pk.open_volume_fraction / float(fl_pk.effective_diffusivity)
    assert et_pk.dead_end_volume_fraction == pytest.approx(12.0 / 512.0)
    assert et_pk.tortuosity > tau_flow_open_ref

    # 2. Blind-only electrode (open at z=0..5, solid wall at z=6..7)
    blind = np.zeros((8, 8, 8), dtype=np.int32)
    blind[:6, :4, :4] = 1

    with pytest.raises(oi.PercolationError):
        oi.tortuosity(blind, phase=1, direction="z")

    et_blind = oi.electrode_tortuosity(blind, phase=1, direction="z", inlet="lo")
    assert np.isfinite(et_blind.tortuosity) and et_blind.tortuosity > 0.0
    assert et_blind.through_volume_fraction == 0.0
    assert et_blind.dead_end_volume_fraction == pytest.approx(et_blind.open_volume_fraction)

    with pytest.raises(oi.PercolationError):
        oi.electrode_tortuosity(blind, phase=1, direction="z", inlet="hi")

    all_res = oi.electrode_tortuosity_all(blind, phase=1, inlet="lo")
    assert all_res["z"] is not None
    assert all_res["x"] is not None

    # PyBaMM parameterisation works on blind-pore electrode with tortuosity_mode="electrode"!
    params = oi.to_pybamm_parameters(
        blind,
        electrolyte_phase=1,
        solid_phase=0,
        electrode="positive",
        direction="z",
        voxel_size=0.5e-6,
        tortuosity_mode="electrode",
        inlet="lo",
    )
    assert params["Positive electrode porosity"] == pytest.approx(float(np.mean(blind == 1)))
    assert np.isfinite(params["Positive electrode Bruggeman coefficient (electrolyte)"])
    assert params["Positive electrode thickness [m]"] == pytest.approx(8 * 0.5e-6)

    # CLI `openimpala analyze --electrode-tortuosity --inlet lo` on zero-dependency 3-D TIFF
    tif_path = tmp_path / "blind.tif"
    tif_u8 = np.where(blind == 1, 0, 255).astype("<u1")  # dark_is_pore => 0 maps to phase 0
    nz_t, ny_t, nx_t = tif_u8.shape
    chunks = [b"II" + struct.pack("<HI", 42, 8)]
    pos = 8
    for z_idx in range(nz_t):
        raw = tif_u8[z_idx].tobytes()
        pad = b"\x00" if (len(raw) % 2) else b""
        data_off = pos + 2 + 10 * 12 + 4
        next_ifd = (data_off + len(raw) + len(pad)) if z_idx < nz_t - 1 else 0
        entries = [
            (256, 4, struct.pack("<I", nx_t)),
            (257, 4, struct.pack("<I", ny_t)),
            (258, 3, struct.pack("<HH", 8, 0)),
            (259, 3, struct.pack("<HH", 1, 0)),
            (262, 3, struct.pack("<HH", 1, 0)),
            (273, 4, struct.pack("<I", data_off)),
            (277, 3, struct.pack("<HH", 1, 0)),
            (278, 4, struct.pack("<I", ny_t)),
            (279, 4, struct.pack("<I", len(raw))),
            (339, 3, struct.pack("<HH", 1, 0)),
        ]
        ifd = struct.pack("<H", len(entries))
        for tag, ftype, val4 in entries:
            ifd += struct.pack("<HHI4s", tag, ftype, 1, val4)
        ifd += struct.pack("<I", next_ifd)
        chunks.extend([ifd, raw, pad])
        pos = next_ifd
    tif_path.write_bytes(b"".join(chunks))

    capsys.readouterr()
    rc = cli_main(
        [
            "analyze",
            str(tif_path),
            "--phase",
            "0",
            "--threshold",
            "128",
            "--direction",
            "z",
            "--voxel-size",
            "0.5e-6",
            "--electrode-tortuosity",
            "--inlet",
            "lo",
        ]
    )
    assert rc == 0
    out_json = json.loads(capsys.readouterr().out)
    assert out_json["percolates"] is False
    assert out_json["tortuosity"] is None
    assert out_json["electrode_tortuosity"]["inlet"] == "lo"
    assert out_json["electrode_tortuosity"]["tortuosity"] == pytest.approx(
        et_blind.tortuosity, rel=1e-6
    )
    assert out_json["electrode_tortuosity"]["dead_end_volume_fraction"] == pytest.approx(
        et_blind.dead_end_volume_fraction, rel=1e-6
    )


def test_diffusion_binary_electrode_tortuosity_json(tmp_path: Path) -> None:
    candidates = [
        Path("/tmp/oi-cmake-build/src/Diffusion"),
        Path(__file__).resolve().parents[2] / "build" / "src" / "Diffusion",
    ]
    diff_bin = next((p for p in candidates if p.is_file()), None)
    if diff_bin is None:
        pytest.skip("Diffusion C++ executable not built in standard locations")

    # Write an 8^3 raw uint8 straight-channel volume
    arr = np.zeros((8, 8, 8), dtype=np.uint8)
    arr[:, :, :4] = 255
    raw_file = tmp_path / "chan.raw"
    arr.tofile(raw_file)

    res_dir = tmp_path / "results_et"
    proc = subprocess.run(
        [
            str(diff_bin),
            f"data_path={tmp_path}",
            "filename=chan.raw",
            f"results_path={res_dir}",
            "raw.width=8",
            "raw.height=8",
            "raw.depth=8",
            "raw.datatype=UINT8",
            "threshold_val=128",
            "phase_id=1",
            "calculation_method=flow_through",
            "direction=Z",
            "solver_type=MLMG",
            "box_size=8",
            "verbose=0",
            "tortuosity.compute_electrode=1",
            "tortuosity.inlet=lo",
            "amrex.verbose=0",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0
    rj = json.loads((res_dir / "results.json").read_text(encoding="utf-8"))
    et_block = rj["openimpala"]["results"]["Z"]["electrode_tortuosity"]
    assert et_block["inlet"] == "lo"
    assert et_block["tortuosity"] == pytest.approx(1.0, rel=1e-7)
    assert et_block["open_volume_fraction"] == pytest.approx(0.5, rel=1e-7)
