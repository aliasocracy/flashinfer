"""Multi-GPU device-scoping regression tests for b12x._lib.quant.mxfp8_rows."""

from __future__ import annotations

from contextlib import contextmanager

import pytest
import torch

from b12x._lib.quant import mxfp8_rows as mod


class _FakeCudaTensor:
    def __init__(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        ptr: int,
    ) -> None:
        self.shape = shape
        self.ndim = len(shape)
        self.dtype = dtype
        self.device = device
        self._ptr = ptr
        self.is_cuda = device.type == "cuda"

    def is_contiguous(self) -> bool:
        return True

    def data_ptr(self) -> int:
        return self._ptr

    def numel(self) -> int:
        total = 1
        for dim in self.shape:
            total *= dim
        return total

    def element_size(self) -> int:
        return torch.empty((), dtype=self.dtype).element_size()

    def stride(self, dim: int) -> int:
        if dim == 0:
            return self.shape[1]
        return 1

    def contiguous(self) -> "_FakeCudaTensor":
        return self

    def view(self, dtype: torch.dtype) -> "_FakeCudaTensor":
        return _FakeCudaTensor(self.shape, dtype, self.device, self._ptr)


def _install_device_tracker(
    monkeypatch: pytest.MonkeyPatch,
    *,
    initial_device: int,
):
    state = {"active": initial_device}
    compile_events: list[tuple[int, object]] = []
    launch_events: list[tuple[int, object]] = []
    device_enters: list[int] = []

    @contextmanager
    def _fake_device(dev):
        ordinal = dev.index if isinstance(dev, torch.device) else int(dev)
        prev = state["active"]
        device_enters.append(ordinal)
        state["active"] = ordinal
        try:
            yield
        finally:
            state["active"] = prev

    def _fake_stream(dev=None):
        ordinal = (
            state["active"]
            if dev is None
            else (dev.index if isinstance(dev, torch.device) else int(dev))
        )
        return ("stream", ordinal)

    def _fake_compile(_kernel, *args, **_kwargs):
        compile_events.append((state["active"], args[-1]))

        def _raw(*call_args):
            launch_events.append((state["active"], call_args[-1]))

        return _raw

    monkeypatch.setattr(mod.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(mod.torch.cuda, "current_device", lambda: state["active"])
    monkeypatch.setattr(mod.torch.cuda, "device", _fake_device)
    monkeypatch.setattr(mod, "current_cuda_stream", _fake_stream)
    monkeypatch.setattr(mod, "b12x_compile", _fake_compile)
    monkeypatch.setattr(mod, "get_active_sm_count", lambda *_a, **_kw: 48)
    return state, compile_events, launch_events, device_enters


def _clear_all_caches() -> None:
    mod._get_compiled_mxfp8_rows_quant.cache_clear()
    mod._get_compiled_swiglu_mxfp8_rows_quant.cache_clear()
    mod._get_compiled_quantize_pack_ffn_shard.cache_clear()


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_quantize_mxfp8_rows_cute_scopes_compile_and_launch_to_target_device(
    monkeypatch: pytest.MonkeyPatch, ambient: int, target: int
) -> None:
    state, compile_events, launch_events, _ = _install_device_tracker(
        monkeypatch, initial_device=ambient
    )
    _clear_all_caches()
    try:
        dev = torch.device("cuda", target)
        source = _FakeCudaTensor((4, 128), torch.bfloat16, dev, 0x1000)
        values = _FakeCudaTensor((4, 128), torch.float8_e4m3fn, dev, 0x2000)
        scale_rows = _FakeCudaTensor((4, 4), torch.uint8, dev, 0x3000)
        scale_mma = _FakeCudaTensor((128, 4), torch.uint8, dev, 0x4000)

        mod.quantize_mxfp8_rows_cute(source, values, scale_rows, scale_mma)

        assert compile_events == [(target, ("stream", target))]
        assert launch_events == [(target, ("stream", target))]
        assert state["active"] == ambient
    finally:
        _clear_all_caches()


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_swiglu_quantize_mxfp8_rows_cute_scopes_compile_and_launch_to_target_device(
    monkeypatch: pytest.MonkeyPatch, ambient: int, target: int
) -> None:
    state, compile_events, launch_events, _ = _install_device_tracker(
        monkeypatch, initial_device=ambient
    )
    _clear_all_caches()
    try:
        dev = torch.device("cuda", target)
        gate_up = _FakeCudaTensor((4, 256), torch.bfloat16, dev, 0x1000)
        values = _FakeCudaTensor((4, 128), torch.float8_e4m3fn, dev, 0x2000)
        scale_rows = _FakeCudaTensor((4, 4), torch.uint8, dev, 0x3000)
        scale_mma = _FakeCudaTensor((128, 4), torch.uint8, dev, 0x4000)

        mod.swiglu_quantize_mxfp8_rows_cute(gate_up, values, scale_rows, scale_mma)

        assert compile_events == [(target, ("stream", target))]
        assert launch_events == [(target, ("stream", target))]
        assert state["active"] == ambient
    finally:
        _clear_all_caches()


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_quantize_pack_ffn_shard_cute_scopes_compile_and_launch_to_target_device(
    monkeypatch: pytest.MonkeyPatch, ambient: int, target: int
) -> None:
    state, compile_events, launch_events, _ = _install_device_tracker(
        monkeypatch, initial_device=ambient
    )
    _clear_all_caches()
    try:
        dev = torch.device("cuda", target)
        normalized = _FakeCudaTensor((4, 128), torch.bfloat16, dev, 0x1000)
        route_ids = _FakeCudaTensor((4, 2), torch.int32, dev, 0x2000)
        route_weights = _FakeCudaTensor((4, 2), torch.float32, dev, 0x3000)
        out = _FakeCudaTensor((4, 128 + 4 + 16), torch.uint8, dev, 0x4000)

        mod.quantize_pack_ffn_shard_cute(normalized, route_ids, route_weights, out)

        assert compile_events == [(target, ("stream", target))]
        assert launch_events == [(target, ("stream", target))]
        assert state["active"] == ambient
    finally:
        _clear_all_caches()


def test_default_device_ordinal_none_does_not_alias_across_active_devices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state, compile_events, launch_events, _ = _install_device_tracker(
        monkeypatch, initial_device=0
    )
    _clear_all_caches()
    try:
        f0 = mod._get_compiled_quantize_pack_ffn_shard(128, 2, device_ordinal=None)
        state["active"] = 1
        f1 = mod._get_compiled_quantize_pack_ffn_shard(128, 2, device_ordinal=None)

        assert f0 is not f1
        assert compile_events == [(0, ("stream", 0)), (1, ("stream", 1))]

        # Launching f0 while active device is 1 must still execute on device 0.
        dev0 = torch.device("cuda", 0)
        f0(
            _FakeCudaTensor((2, 128), torch.bfloat16, dev0, 0x1000),
            _FakeCudaTensor((2, 2), torch.int32, dev0, 0x2000),
            _FakeCudaTensor((2, 2), torch.float32, dev0, 0x3000),
            _FakeCudaTensor((2, 148), torch.uint8, dev0, 0x4000),
        )
        assert launch_events == [(0, ("stream", 0))]
        assert state["active"] == 1
    finally:
        _clear_all_caches()


def test_warm_cache_rejects_bool_float_and_negative_device_ordinal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_device_tracker(monkeypatch, initial_device=0)
    _clear_all_caches()
    try:
        # Warm cache for ordinal 0 and ordinal 1 first.
        mod._get_compiled_mxfp8_rows_quant(
            128, torch.bfloat16, 4, 128, "linear", device_ordinal=0
        )
        mod._get_compiled_mxfp8_rows_quant(
            128, torch.bfloat16, 4, 128, "linear", device_ordinal=1
        )
        mod._get_compiled_swiglu_mxfp8_rows_quant(
            128, 128, 4, 128, float("inf"), False, False, 1.0, 0.0, device_ordinal=0
        )
        mod._get_compiled_swiglu_mxfp8_rows_quant(
            128, 128, 4, 128, float("inf"), False, False, 1.0, 0.0, device_ordinal=1
        )
        mod._get_compiled_quantize_pack_ffn_shard(128, 2, device_ordinal=0)
        mod._get_compiled_quantize_pack_ffn_shard(128, 2, device_ordinal=1)

        for bad in (False, True, 0.0, 1.0, -1):
            with pytest.raises(ValueError, match="device_ordinal"):
                mod._get_compiled_mxfp8_rows_quant(
                    128, torch.bfloat16, 4, 128, "linear", device_ordinal=bad
                )
            with pytest.raises(ValueError, match="device_ordinal"):
                mod._get_compiled_swiglu_mxfp8_rows_quant(
                    128,
                    128,
                    4,
                    128,
                    float("inf"),
                    False,
                    False,
                    1.0,
                    0.0,
                    device_ordinal=bad,
                )
            with pytest.raises(ValueError, match="device_ordinal"):
                mod._get_compiled_quantize_pack_ffn_shard(128, 2, device_ordinal=bad)
    finally:
        _clear_all_caches()


def test_public_quantizers_reject_non_cuda_and_mismatched_devices() -> None:
    dev0 = torch.device("cuda", 0)
    dev1 = torch.device("cuda", 1)
    cpu = torch.device("cpu")

    # quantize_mxfp8_rows_cute rejects CPU and cross-GPU operands.
    with pytest.raises(ValueError, match="CUDA"):
        mod.quantize_mxfp8_rows_cute(
            _FakeCudaTensor((4, 128), torch.bfloat16, cpu, 0x1000),
            _FakeCudaTensor((4, 128), torch.float8_e4m3fn, cpu, 0x2000),
            None,
            _FakeCudaTensor((128, 4), torch.uint8, cpu, 0x4000),
        )
    with pytest.raises(ValueError, match="same device"):
        mod.quantize_mxfp8_rows_cute(
            _FakeCudaTensor((4, 128), torch.bfloat16, dev0, 0x1000),
            _FakeCudaTensor((4, 128), torch.float8_e4m3fn, dev1, 0x2000),
            None,
            _FakeCudaTensor((128, 4), torch.uint8, dev0, 0x4000),
        )
    with pytest.raises(ValueError, match="same device"):
        mod.quantize_mxfp8_rows_cute(
            _FakeCudaTensor((4, 128), torch.bfloat16, dev0, 0x1000),
            _FakeCudaTensor((4, 128), torch.float8_e4m3fn, dev0, 0x2000),
            _FakeCudaTensor((4, 4), torch.uint8, dev1, 0x3000),
            _FakeCudaTensor((128, 4), torch.uint8, dev0, 0x4000),
        )

    # swiglu_quantize_mxfp8_rows_cute rejects CPU and cross-GPU operands.
    with pytest.raises(ValueError, match="CUDA"):
        mod.swiglu_quantize_mxfp8_rows_cute(
            _FakeCudaTensor((4, 256), torch.bfloat16, cpu, 0x1000),
            _FakeCudaTensor((4, 128), torch.float8_e4m3fn, cpu, 0x2000),
            None,
            _FakeCudaTensor((128, 4), torch.uint8, cpu, 0x4000),
        )
    with pytest.raises(ValueError, match="same device"):
        mod.swiglu_quantize_mxfp8_rows_cute(
            _FakeCudaTensor((4, 256), torch.bfloat16, dev0, 0x1000),
            _FakeCudaTensor((4, 128), torch.float8_e4m3fn, dev0, 0x2000),
            None,
            _FakeCudaTensor((128, 4), torch.uint8, dev1, 0x4000),
        )


def test_tracing_skips_torch_cuda_device_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, _, launch_events, device_enters = _install_device_tracker(
        monkeypatch, initial_device=0
    )
    _clear_all_caches()
    try:
        launcher = mod._get_compiled_quantize_pack_ffn_shard(128, 2, device_ordinal=1)
        device_enters.clear()
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
        dev1 = torch.device("cuda", 1)
        launcher(
            _FakeCudaTensor((2, 128), torch.bfloat16, dev1, 0x1000),
            _FakeCudaTensor((2, 2), torch.int32, dev1, 0x2000),
            _FakeCudaTensor((2, 2), torch.float32, dev1, 0x3000),
            _FakeCudaTensor((2, 148), torch.uint8, dev1, 0x4000),
        )
        assert device_enters == []
        assert len(launch_events) == 1
    finally:
        _clear_all_caches()
