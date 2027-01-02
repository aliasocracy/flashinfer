"""Multi-ordinal CUDA device and stream scoping tests for mxfp8_bmm."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch._subclasses.functional_tensor import FunctionalTensor, FunctionalTensorMode
from torch.fx.experimental.proxy_tensor import make_fx

from b12x.gemm._shared import mxfp8_bmm


class _FakeCudaTensor:
    """CPU-backed tensor proxy reporting an arbitrary CUDA device ordinal."""

    def __init__(self, tensor: torch.Tensor, device: torch.device):
        self._t = tensor
        self.device = device

    @property
    def is_cuda(self) -> bool:
        return self.device.type == "cuda"

    @property
    def is_meta(self) -> bool:
        return False

    @property
    def dtype(self) -> torch.dtype:
        return self._t.dtype

    @property
    def shape(self):
        return self._t.shape

    @property
    def ndim(self) -> int:
        return self._t.ndim

    def stride(self, dim: int | None = None):
        return self._t.stride() if dim is None else self._t.stride(dim)

    def data_ptr(self) -> int:
        return self._t.data_ptr()


def _install_two_ordinal_env(
    monkeypatch: pytest.MonkeyPatch,
    *,
    ambient: int = 0,
    capturing_by_ordinal: dict[int, bool] | None = None,
):
    """Simulate two CUDA ordinals (0 -> 0xAAA0, 1 -> 0xBBB1) with per-ordinal capture state."""
    active = [ambient]
    streams = {0: 0xAAA0, 1: 0xBBB1}
    capturing = {0: False, 1: False}
    if capturing_by_ordinal:
        capturing.update(capturing_by_ordinal)
    entered: list[int] = []
    capture_probes: list[int] = []
    stream_probes: list[int] = []

    @contextmanager
    def fake_device(dev):
        prev = active[0]
        if isinstance(dev, int):
            idx = dev
        else:
            d = torch.device(dev)
            idx = prev if d.index is None else int(d.index)
        active[0] = idx
        entered.append(idx)
        try:
            yield
        finally:
            active[0] = prev

    def fake_is_capturing() -> bool:
        capture_probes.append(active[0])
        return capturing[active[0]]

    def fake_torch_current_stream(dev=None):
        if dev is None:
            idx = active[0]
        elif isinstance(dev, int):
            idx = dev
        else:
            d = torch.device(dev)
            idx = active[0] if d.index is None else int(d.index)
        stream_probes.append(idx)
        return SimpleNamespace(
            cuda_stream=streams[idx], device=torch.device("cuda", idx)
        )

    def fake_b12x_current_stream():
        return fake_torch_current_stream().cuda_stream

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: active[0])
    monkeypatch.setattr(torch.cuda, "device", fake_device)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", fake_is_capturing)
    monkeypatch.setattr(torch.cuda, "current_stream", fake_torch_current_stream)
    monkeypatch.setattr(mxfp8_bmm, "current_cuda_stream", fake_b12x_current_stream)
    monkeypatch.setattr(
        mxfp8_bmm,
        "_record_stream_if_needed",
        lambda *_a, **_kw: None,
    )
    return active, streams, entered, capture_probes, stream_probes, capturing


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_compile_bmm_scopes_capture_check_and_stream_both_polarities(
    monkeypatch: pytest.MonkeyPatch,
    ambient: int,
    target: int,
) -> None:
    saved_cache = dict(mxfp8_bmm._LAUNCH_CACHE)
    mxfp8_bmm._LAUNCH_CACHE.clear()
    try:
        active, streams, _, capture_probes, stream_probes, capturing = (
            _install_two_ordinal_env(
                monkeypatch,
                ambient=ambient,
                capturing_by_ordinal={ambient: True, target: False},
            )
        )
        compile_events: list[tuple[int, object]] = []

        def fake_compile(_kernel, *args, compile_spec=None):
            del compile_spec
            compile_events.append((active[0], args[-1]))
            return SimpleNamespace(__b12x_programs__=())

        monkeypatch.setattr(mxfp8_bmm, "b12x_compile", fake_compile)

        # Polarity A: ambient ordinal is capturing, target ordinal is idle -> compile succeeds on target.
        mxfp8_bmm._compile(
            b_major=mxfp8_bmm._BMajor.K,
            groups=128,
            m=1,
            n=128,
            k=512,
            device=torch.device("cuda", target),
        )
        assert capture_probes == [target]
        assert stream_probes == [target]
        assert compile_events == [(target, streams[target])]
        assert active[0] == ambient

        # Polarity B: ambient ordinal is idle, target ordinal is capturing -> compile miss must raise.
        mxfp8_bmm._LAUNCH_CACHE.clear()
        capture_probes.clear()
        stream_probes.clear()
        compile_events.clear()
        capturing[ambient] = False
        capturing[target] = True

        with pytest.raises(
            RuntimeError, match="BMM MXFP8 compile miss during CUDA-graph capture"
        ):
            mxfp8_bmm._compile(
                b_major=mxfp8_bmm._BMajor.K,
                groups=128,
                m=1,
                n=128,
                k=512,
                device=torch.device("cuda", target),
            )
        assert capture_probes == [target]
        assert compile_events == []
        assert active[0] == ambient
    finally:
        mxfp8_bmm._LAUNCH_CACHE.clear()
        mxfp8_bmm._LAUNCH_CACHE.update(saved_cache)


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_compile_mla_query_projection_scopes_capture_check_and_stream_both_polarities(
    monkeypatch: pytest.MonkeyPatch,
    ambient: int,
    target: int,
) -> None:
    saved_cache = dict(mxfp8_bmm._MLA_QUERY_LAUNCH_CACHE)
    mxfp8_bmm._MLA_QUERY_LAUNCH_CACHE.clear()
    try:
        active, streams, _, capture_probes, stream_probes, capturing = (
            _install_two_ordinal_env(
                monkeypatch,
                ambient=ambient,
                capturing_by_ordinal={ambient: True, target: False},
            )
        )
        compile_events: list[tuple[int, object]] = []

        def fake_compile(_kernel, *args, compile_spec=None):
            del compile_spec
            compile_events.append((active[0], args[-1]))
            return SimpleNamespace(__b12x_programs__=())

        monkeypatch.setattr(mxfp8_bmm, "b12x_compile", fake_compile)

        # Polarity A: ambient ordinal is capturing, target ordinal is idle -> compile succeeds on target.
        mxfp8_bmm._compile_mla_query_projection(
            b_major=mxfp8_bmm._BMajor.K,
            groups=128,
            m=1,
            n=512,
            k=192,
            output_fp8=False,
            device=torch.device("cuda", target),
        )
        assert capture_probes == [target]
        assert stream_probes == [target]
        assert compile_events == [(target, streams[target])]
        assert active[0] == ambient

        # Polarity B: ambient ordinal is idle, target ordinal is capturing -> compile miss must raise.
        mxfp8_bmm._MLA_QUERY_LAUNCH_CACHE.clear()
        capture_probes.clear()
        stream_probes.clear()
        compile_events.clear()
        capturing[ambient] = False
        capturing[target] = True

        with pytest.raises(
            RuntimeError, match="MLA query compile miss during CUDA-graph capture"
        ):
            mxfp8_bmm._compile_mla_query_projection(
                b_major=mxfp8_bmm._BMajor.K,
                groups=128,
                m=1,
                n=512,
                k=192,
                output_fp8=False,
                device=torch.device("cuda", target),
            )
        assert capture_probes == [target]
        assert compile_events == []
        assert active[0] == ambient
    finally:
        mxfp8_bmm._MLA_QUERY_LAUNCH_CACHE.clear()
        mxfp8_bmm._MLA_QUERY_LAUNCH_CACHE.update(saved_cache)


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_launch_prepared_bmm_and_mla_scope_active_device_both_polarities(
    monkeypatch: pytest.MonkeyPatch,
    ambient: int,
    target: int,
) -> None:
    active, streams, _, _, _, _ = _install_two_ordinal_env(monkeypatch, ambient=ambient)
    dev = torch.device("cuda", target)
    launches: list[tuple[int, int]] = []

    def fake_compiled(*args):
        launches.append((active[0], int(args[-1])))

    fake_launch = mxfp8_bmm._Mxfp8Launch(compiled=fake_compiled, kernel=object())

    a = _FakeCudaTensor(torch.zeros((2, 1, 64), dtype=torch.bfloat16), dev)
    b_values = _FakeCudaTensor(torch.zeros((2, 64, 64), dtype=torch.uint8), dev)
    b_scales = _FakeCudaTensor(torch.zeros((2, 64, 2), dtype=torch.uint8), dev)
    out = _FakeCudaTensor(torch.zeros((2, 1, 64), dtype=torch.bfloat16), dev)
    q_pe = _FakeCudaTensor(torch.zeros((1, 2, 64), dtype=torch.bfloat16), dev)
    out_mla = _FakeCudaTensor(torch.zeros((1, 2, 128), dtype=torch.bfloat16), dev)

    mxfp8_bmm._launch_prepared(
        a,  # type: ignore[arg-type]
        b_values,  # type: ignore[arg-type]
        b_scales,  # type: ignore[arg-type]
        out,  # type: ignore[arg-type]
        launch=fake_launch,
    )
    assert launches == [(target, streams[target])]
    assert active[0] == ambient

    launches.clear()
    mxfp8_bmm._launch_prepared(
        a,  # type: ignore[arg-type]
        b_values,  # type: ignore[arg-type]
        b_scales,  # type: ignore[arg-type]
        out,  # type: ignore[arg-type]
        launch=fake_launch,
        stream=streams[target],
    )
    assert launches == [(target, streams[target])]
    assert active[0] == ambient

    launches.clear()
    mxfp8_bmm._launch_mla_query_prepared(
        a,  # type: ignore[arg-type]
        b_values,  # type: ignore[arg-type]
        b_scales,  # type: ignore[arg-type]
        q_pe,  # type: ignore[arg-type]
        None,
        out_mla,  # type: ignore[arg-type]
        launch=fake_launch,
        output_fp8=False,
    )
    assert launches == [(target, streams[target])]
    assert active[0] == ambient


def test_mxfp8_bmm_device_scope_skips_fake_and_fx_tracing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, _, entered, _, _, _ = _install_two_ordinal_env(monkeypatch, ambient=0)
    dev1 = torch.device("cuda", 1)

    with FakeTensorMode():
        fake_cuda = torch.empty((2, 4), dtype=torch.bfloat16, device=dev1)
        with mxfp8_bmm._cuda_device_scope(dev1, fake_cuda):
            pass
        with FunctionalTensorMode():
            func_fake = FunctionalTensor.to_functional(fake_cuda)
            with mxfp8_bmm._cuda_device_scope(dev1, func_fake):
                pass

    def _traced(x: torch.Tensor) -> torch.Tensor:
        with mxfp8_bmm._cuda_device_scope(dev1):
            return x + 1

    make_fx(_traced)(torch.zeros((2,), dtype=torch.bfloat16))
    assert entered == []
