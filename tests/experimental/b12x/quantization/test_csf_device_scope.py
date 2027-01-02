"""Multi-ordinal CUDA device, stream, and capture scoping tests for CSF helpers."""

from __future__ import annotations

from contextlib import contextmanager

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch._subclasses.functional_tensor import FunctionalTensor, FunctionalTensorMode
from torch.fx.experimental.proxy_tensor import make_fx

from b12x._lib.quant import csf_encode, csf_routing, mxfp4_csf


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

    def numel(self) -> int:
        return self._t.numel()

    def element_size(self) -> int:
        return self._t.element_size()

    def is_contiguous(self) -> bool:
        return self._t.is_contiguous()

    def contiguous(self):
        return _FakeCudaTensor(self._t.contiguous(), self.device)

    def data_ptr(self) -> int:
        return self._t.data_ptr()

    def __getitem__(self, item):
        return _FakeCudaTensor(self._t[item], self.device)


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

    def fake_current_stream():
        idx = active[0]
        stream_probes.append(idx)
        return streams[idx]

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: active[0])
    monkeypatch.setattr(torch.cuda, "device", fake_device)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", fake_is_capturing)
    monkeypatch.setattr(csf_routing, "current_cuda_stream", fake_current_stream)
    monkeypatch.setattr(mxfp4_csf, "current_cuda_stream", fake_current_stream)
    return active, streams, entered, capture_probes, stream_probes, capturing


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_encode_csf_source_capture_check_scopes_to_scales_device_both_polarities(
    monkeypatch: pytest.MonkeyPatch,
    ambient: int,
    target: int,
) -> None:
    active, _, _, capture_probes, _, capturing = _install_two_ordinal_env(
        monkeypatch,
        ambient=ambient,
        capturing_by_ordinal={ambient: True, target: False},
    )
    dev = torch.device("cuda", target)
    scales = _FakeCudaTensor(torch.zeros((1, 32, 4), dtype=torch.uint8), dev)

    # Polarity A: ambient ordinal is capturing, target ordinal is idle -> must not raise capture error.
    class _ReachedKernelBody(Exception):
        pass

    def stop_at_alloc(*_args, **_kwargs):
        assert active[0] == target
        raise _ReachedKernelBody()

    monkeypatch.setattr(torch, "empty", stop_at_alloc)
    with pytest.raises(_ReachedKernelBody):
        csf_encode.encode_csf_source(scales, quantization="mxfp4")  # type: ignore[arg-type]
    assert capture_probes == [target]
    assert active[0] == ambient

    # Polarity B: ambient ordinal is idle, target ordinal is capturing -> must raise capture error.
    capture_probes.clear()
    capturing[ambient] = False
    capturing[target] = True
    with pytest.raises(RuntimeError, match="load-time operation, not graph replay"):
        csf_encode.encode_csf_source(scales, quantization="mxfp4")  # type: ignore[arg-type]
    assert capture_probes == [target]
    assert active[0] == ambient


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_csf_routing_mark_active_experts_op_scopes_to_ids_device_both_polarities(
    monkeypatch: pytest.MonkeyPatch,
    ambient: int,
    target: int,
) -> None:
    active, streams, _, _, stream_probes, _ = _install_two_ordinal_env(
        monkeypatch, ambient=ambient
    )
    dev = torch.device("cuda", target)
    ids = _FakeCudaTensor(torch.zeros((16,), dtype=torch.int32), dev)
    mask = _FakeCudaTensor(torch.zeros((8,), dtype=torch.int32), dev)
    launches: list[tuple[int, object]] = []

    def fake_program(*args):
        launches.append((active[0], args[-1]))

    handle = id(fake_program)
    csf_routing._LAUNCH_PROGRAMS[handle] = fake_program
    try:
        csf_routing._mark_active_experts_op._init_fn(
            ids,  # type: ignore[arg-type]
            mask,  # type: ignore[arg-type]
            None,
            handle,
        )
        assert stream_probes == [target]
        assert launches == [(target, streams[target])]
        assert active[0] == ambient
    finally:
        csf_routing._LAUNCH_PROGRAMS.pop(handle, None)


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_mxfp4_csf_decoder_prepare_and_decode_scope_to_target_device_both_polarities(
    monkeypatch: pytest.MonkeyPatch,
    ambient: int,
    target: int,
) -> None:
    active, streams, _, _, stream_probes, _ = _install_two_ordinal_env(
        monkeypatch, ambient=ambient
    )
    dev = torch.device("cuda", target)

    compile_events: list[tuple[str, int, object]] = []
    decode_launches: list[tuple[int, object]] = []

    def make_fake_compile(tag: str):
        def fake_compile(_kernel, *args, compile_spec=None):
            del compile_spec
            compile_events.append((tag, active[0], args[-1]))

            def fake_program(*call_args):
                decode_launches.append((active[0], call_args[-1]))

            return fake_program

        return fake_compile

    monkeypatch.setattr(mxfp4_csf, "b12x_compile", make_fake_compile("pair"))
    monkeypatch.setattr(csf_routing, "b12x_compile", make_fake_compile("routing"))
    monkeypatch.setattr(
        mxfp4_csf,
        "allocate_constant",
        lambda shape, *, dtype, device: _FakeCudaTensor(
            torch.zeros(shape, dtype=dtype), device
        ),
    )

    mxfp4_csf.compile_mxfp4_csf_pair.cache_clear()
    csf_routing.compile_csf_active_experts.cache_clear()
    try:

        def mk_batch():
            return mxfp4_csf.Mxfp4CsfBatch(
                bases=_FakeCudaTensor(torch.zeros((2, 128), dtype=torch.uint8), dev),  # type: ignore[arg-type]
                selectors=_FakeCudaTensor(
                    torch.zeros((2, 128), dtype=torch.uint8), dev
                ),  # type: ignore[arg-type]
                exceptions=_FakeCudaTensor(torch.zeros((4,), dtype=torch.uint32), dev),  # type: ignore[arg-type]
                task_offsets=_FakeCudaTensor(torch.zeros((3,), dtype=torch.int64), dev),  # type: ignore[arg-type]
                rows=128,
                columns=16,
                group_rows=128,
                compact=False,
                logical_columns=16,
            )

        first = mk_batch()
        second = mk_batch()
        out13 = _FakeCudaTensor(torch.zeros((2 * 128 * 16,), dtype=torch.uint8), dev)
        out2 = _FakeCudaTensor(torch.zeros((2 * 128 * 16,), dtype=torch.uint8), dev)

        decoder = mxfp4_csf.Mxfp4CsfDecoder.prepare(first, second, out13, out2)
        assert [ev[:2] for ev in compile_events] == [
            ("pair", target),
            ("pair", target),
            ("routing", target),
            ("routing", target),
        ]
        assert [ev[2] for ev in compile_events] == [streams[target]] * 4
        assert active[0] == ambient

        # Preparing on the other ordinal must not reuse the target ordinal's cached programs.
        other_dev = torch.device("cuda", ambient)

        def mk_other_batch():
            return mxfp4_csf.Mxfp4CsfBatch(
                bases=_FakeCudaTensor(
                    torch.zeros((2, 128), dtype=torch.uint8), other_dev
                ),  # type: ignore[arg-type]
                selectors=_FakeCudaTensor(
                    torch.zeros((2, 128), dtype=torch.uint8), other_dev
                ),  # type: ignore[arg-type]
                exceptions=_FakeCudaTensor(
                    torch.zeros((4,), dtype=torch.uint32), other_dev
                ),  # type: ignore[arg-type]
                task_offsets=_FakeCudaTensor(
                    torch.zeros((3,), dtype=torch.int64), other_dev
                ),  # type: ignore[arg-type]
                rows=128,
                columns=16,
                group_rows=128,
                compact=False,
                logical_columns=16,
            )

        other_out13 = _FakeCudaTensor(
            torch.zeros((2 * 128 * 16,), dtype=torch.uint8), other_dev
        )
        other_out2 = _FakeCudaTensor(
            torch.zeros((2 * 128 * 16,), dtype=torch.uint8), other_dev
        )
        compile_events.clear()
        other_decoder = mxfp4_csf.Mxfp4CsfDecoder.prepare(
            mk_other_batch(), mk_other_batch(), other_out13, other_out2
        )
        assert [ev[:2] for ev in compile_events] == [
            ("pair", ambient),
            ("pair", ambient),
            ("routing", ambient),
            ("routing", ambient),
        ]
        assert other_decoder.programs[0] is not decoder.programs[0]
        assert other_decoder.routing_programs[0] is not decoder.routing_programs[0]

        stream_probes.clear()
        decode_launches.clear()
        ids = _FakeCudaTensor(torch.zeros((4,), dtype=torch.int32), dev)
        decoder.decode(ids, out13, out2)
        assert stream_probes == [target]
        assert decode_launches == [(target, streams[target])]
        assert active[0] == ambient
    finally:
        mxfp4_csf.compile_mxfp4_csf_pair.cache_clear()
        csf_routing.compile_csf_active_experts.cache_clear()


def test_csf_device_scope_skips_fake_and_fx_tracing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x._lib.quant._device_scope import cuda_device_scope

    _, _, entered, _, _, _ = _install_two_ordinal_env(monkeypatch, ambient=0)
    dev1 = torch.device("cuda", 1)

    with FakeTensorMode():
        fake_cuda = torch.empty((2, 4), dtype=torch.uint8, device=dev1)
        with cuda_device_scope(dev1, fake_cuda):
            pass
        with FunctionalTensorMode():
            func_fake = FunctionalTensor.to_functional(fake_cuda)
            with cuda_device_scope(dev1, func_fake):
                pass

    def _traced(x: torch.Tensor) -> torch.Tensor:
        with cuda_device_scope(dev1):
            return x + 1

    make_fx(_traced)(torch.zeros((2,), dtype=torch.int32))
    assert entered == []
