"""Multi-ordinal CUDA device and stream scoping tests for DSA indexer CuTe-DSL launchers."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch._subclasses.functional_tensor import FunctionalTensor, FunctionalTensorMode
from torch.fx.experimental.proxy_tensor import make_fx

from b12x._lib import compiler as b12x_compiler
from b12x._lib.utils import device as device_utils
from b12x.attention.dsa_indexer import (
    contiguous_kernel,
    fused_indexer,
    kernel as paged_kernel,
    tiled_topk,
)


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

    def size(self, dim: int | None = None):
        return self._t.size() if dim is None else self._t.size(dim)

    def numel(self) -> int:
        return self._t.numel()

    def element_size(self) -> int:
        return self._t.element_size()

    def is_contiguous(self) -> bool:
        return self._t.is_contiguous()

    def contiguous(self):
        return _FakeCudaTensor(self._t.contiguous(), self.device)

    def stride(self, dim: int | None = None):
        return self._t.stride() if dim is None else self._t.stride(dim)

    def data_ptr(self) -> int:
        return self._t.data_ptr()

    def untyped_storage(self):
        return self._t.untyped_storage()

    def storage_offset(self) -> int:
        return self._t.storage_offset()

    def __getitem__(self, item):
        return _FakeCudaTensor(self._t[item], self.device)

    def view(self, *args):
        return _FakeCudaTensor(self._t.view(*args), self.device)

    def reshape(self, *args):
        return _FakeCudaTensor(self._t.reshape(*args), self.device)

    def squeeze(self, *args):
        return _FakeCudaTensor(self._t.squeeze(*args), self.device)

    def unsqueeze(self, dim: int):
        return _FakeCudaTensor(self._t.unsqueeze(dim), self.device)

    def narrow(self, dim: int, start: int, length: int):
        return _FakeCudaTensor(self._t.narrow(dim, start, length), self.device)

    def zero_(self):
        self._t.zero_()
        return self

    def fill_(self, value):
        self._t.fill_(value)
        return self

    def copy_(self, src):
        self._t.copy_(src._t if isinstance(src, _FakeCudaTensor) else src)
        return self

    def as_strided(self, size, stride, storage_offset=None):
        if storage_offset is None:
            return _FakeCudaTensor(self._t.as_strided(size, stride), self.device)
        return _FakeCudaTensor(
            self._t.as_strided(size, stride, storage_offset), self.device
        )


def _install_two_ordinal_env(
    monkeypatch: pytest.MonkeyPatch,
    *modules,
    ambient: int = 0,
    patch_alloc: bool = True,
):
    """Simulate two CUDA ordinals (0 with stream 0xAAA0, 1 with stream 0xBBB1)."""
    active = [ambient]
    streams = {0: 0xAAA0, 1: 0xBBB1}
    entered: list[int] = []
    stream_probes: list[int] = []

    @contextmanager
    def fake_device(dev):
        prev = active[0]
        idx = (
            dev
            if isinstance(dev, int)
            else (dev.index if dev.index is not None else prev)
        )
        active[0] = idx
        entered.append(idx)
        try:
            yield
        finally:
            active[0] = prev

    def fake_torch_current_stream(dev=None):
        if dev is None:
            idx = active[0]
        elif isinstance(dev, int):
            idx = dev
        else:
            idx = active[0] if dev.index is None else int(dev.index)
        stream_probes.append(idx)
        return SimpleNamespace(cuda_stream=streams[idx])

    def fake_b12x_current_stream(dev=None):
        return fake_torch_current_stream(dev).cuda_stream

    orig_empty = torch.empty
    orig_zeros = torch.zeros
    orig_full = torch.full

    def fake_empty(*size, dtype=None, device=None, **kwargs):
        dev = torch.device("cpu") if device is None else torch.device(device)
        t = orig_empty(*size, dtype=dtype, device="cpu", **kwargs)
        return _FakeCudaTensor(t, dev) if dev.type == "cuda" else t

    def fake_zeros(*size, dtype=None, device=None, **kwargs):
        dev = torch.device("cpu") if device is None else torch.device(device)
        t = orig_zeros(*size, dtype=dtype, device="cpu", **kwargs)
        return _FakeCudaTensor(t, dev) if dev.type == "cuda" else t

    def fake_full(size, fill_value, *, dtype=None, device=None, **kwargs):
        dev = torch.device("cpu") if device is None else torch.device(device)
        t = orig_full(size, fill_value, dtype=dtype, device="cpu", **kwargs)
        return _FakeCudaTensor(t, dev) if dev.type == "cuda" else t

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: active[0])
    monkeypatch.setattr(torch.cuda, "device", fake_device)
    monkeypatch.setattr(torch.cuda, "current_stream", fake_torch_current_stream)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev=None: SimpleNamespace(major=12, minor=1, multi_processor_count=48),
    )
    monkeypatch.setattr(device_utils, "current_cuda_stream", fake_b12x_current_stream)
    if patch_alloc:
        monkeypatch.setattr(torch, "empty", fake_empty)
        monkeypatch.setattr(torch, "zeros", fake_zeros)
        monkeypatch.setattr(torch, "full", fake_full)
    for mod in modules:
        if hasattr(mod, "current_cuda_stream"):
            monkeypatch.setattr(mod, "current_cuda_stream", fake_b12x_current_stream)
        if hasattr(mod, "_to_kernel_tensor"):
            monkeypatch.setattr(mod, "_to_kernel_tensor", lambda t, *_a, **_kw: t)
    return active, streams, entered, stream_probes


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_paged_kernel_logits_and_tiled_logits_scope_stream_and_launch_both_polarities(
    monkeypatch: pytest.MonkeyPatch,
    ambient: int,
    target: int,
) -> None:
    active, streams, _, stream_probes = _install_two_ordinal_env(
        monkeypatch, paged_kernel, ambient=ambient
    )
    dev = torch.device("cuda", target)

    q_fp8 = _FakeCudaTensor(torch.empty((2, 2, 128), dtype=torch.float8_e4m3fn), dev)
    weights = _FakeCudaTensor(torch.empty((2, 2), dtype=torch.float32), dev)
    index_k_cache = _FakeCudaTensor(
        torch.empty((8, 64 * (128 + 4)), dtype=torch.uint8), dev
    )
    real_page_table = _FakeCudaTensor(torch.empty((2, 8), dtype=torch.int32), dev)
    seqlens = _FakeCudaTensor(torch.empty((2,), dtype=torch.int32), dev)
    active_width = _FakeCudaTensor(torch.empty((1,), dtype=torch.int32), dev)
    tile_logits = _FakeCudaTensor(torch.empty((16 * 512,), dtype=torch.float32), dev)

    launches: list[tuple[str, int, object]] = []

    def fake_b12x_launch(kernel, *, compile_spec, compile_args, runtime_args, **_kw):
        del kernel, compile_spec, compile_args
        launches.append(("b12x_launch", active[0], runtime_args[-1]))

    def fake_run_compiled(launcher, args):
        del launcher
        launches.append(("run_compiled", active[0], args[-1]))

    monkeypatch.setattr(paged_kernel, "b12x_launch", fake_b12x_launch)
    monkeypatch.setattr(b12x_compiler, "run_compiled", fake_run_compiled)
    monkeypatch.setattr(
        paged_kernel, "_should_use_schedule_single_row_kernel", lambda **_kw: False
    )
    monkeypatch.setattr(
        paged_kernel, "_should_use_schedule_multi_row_kernel", lambda **_kw: False
    )
    monkeypatch.setattr(paged_kernel, "_resolve_dsa_persistent_ctas", lambda **_kw: 16)

    paged_kernel.run_paged_logits_kernel(
        q_fp8=q_fp8,  # type: ignore[arg-type]
        weights=weights,  # type: ignore[arg-type]
        index_k_cache=index_k_cache,  # type: ignore[arg-type]
        real_page_table=real_page_table,  # type: ignore[arg-type]
        seqlens_per_query=seqlens,  # type: ignore[arg-type]
        active_width=active_width,  # type: ignore[arg-type]
        preinitialize_invalid_logits=False,
    )
    assert stream_probes == [target]
    assert launches == [("b12x_launch", target, streams[target])]
    assert active[0] == ambient

    stream_probes.clear()
    launches.clear()
    paged_kernel.run_paged_tiled_logits_kernel(
        q_fp8=q_fp8,  # type: ignore[arg-type]
        weights=weights,  # type: ignore[arg-type]
        index_k_cache=index_k_cache,  # type: ignore[arg-type]
        real_page_table=real_page_table,  # type: ignore[arg-type]
        seqlens_per_query=seqlens,  # type: ignore[arg-type]
        active_width=active_width,  # type: ignore[arg-type]
        tile_logits=tile_logits,  # type: ignore[arg-type]
        tile_block_q=16,
        preinitialize_tile_logits=False,
    )
    assert stream_probes == [target]
    assert launches == [("b12x_launch", target, streams[target])]
    assert active[0] == ambient

    # Prepared launcher path also stays scoped to the target device.
    stream_probes.clear()
    launches.clear()
    paged_kernel._run_paged_tiled_logits_kernel_common(
        q_fp8=q_fp8,  # type: ignore[arg-type]
        weights=weights,  # type: ignore[arg-type]
        index_k_cache=index_k_cache,  # type: ignore[arg-type]
        real_page_table=real_page_table,  # type: ignore[arg-type]
        seqlens_per_query=seqlens,  # type: ignore[arg-type]
        active_width=active_width,  # type: ignore[arg-type]
        tile_logits=tile_logits,  # type: ignore[arg-type]
        page_size=64,
        tile_block_q=16,
        tile_block_k=512,
        preinitialize_tile_logits=False,
        source_page_offset=0,
        output_width_tokens=None,
        supertile=False,
        launcher=object(),
    )
    assert stream_probes == [target]
    assert launches == [("run_compiled", target, streams[target])]
    assert active[0] == ambient


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_contiguous_kernel_logits_and_block_scores_scope_stream_and_launch_both_polarities(
    monkeypatch: pytest.MonkeyPatch,
    ambient: int,
    target: int,
) -> None:
    active, streams, _, stream_probes = _install_two_ordinal_env(
        monkeypatch, contiguous_kernel, ambient=ambient
    )
    dev = torch.device("cuda", target)

    q_fp8 = _FakeCudaTensor(torch.empty((2, 2, 128), dtype=torch.float8_e4m3fn), dev)
    weights = _FakeCudaTensor(torch.empty((2, 2), dtype=torch.float32), dev)
    k_quant = _FakeCudaTensor(torch.empty((128, 128), dtype=torch.float8_e4m3fn), dev)
    k_scale = _FakeCudaTensor(torch.empty((128,), dtype=torch.float32), dev)
    k_start = _FakeCudaTensor(torch.empty((2,), dtype=torch.int32), dev)
    k_end = _FakeCudaTensor(torch.empty((2,), dtype=torch.int32), dev)
    block_scores = _FakeCudaTensor(torch.empty((2, 2, 1), dtype=torch.float32), dev)

    launches: list[tuple[str, int, object]] = []

    def fake_b12x_launch(kernel, *, compile_spec, compile_args, runtime_args, **_kw):
        del kernel, compile_spec, compile_args
        launches.append(("b12x_launch", active[0], runtime_args[-1]))

    def fake_run_compiled(launcher, args):
        del launcher
        launches.append(("run_compiled", active[0], args[-1]))

    monkeypatch.setattr(contiguous_kernel, "b12x_launch", fake_b12x_launch)
    monkeypatch.setattr(b12x_compiler, "run_compiled", fake_run_compiled)

    contiguous_kernel.run_contiguous_logits_kernel(
        q_fp8=q_fp8,  # type: ignore[arg-type]
        weights=weights,  # type: ignore[arg-type]
        k_quant=k_quant,  # type: ignore[arg-type]
        k_scale=k_scale,  # type: ignore[arg-type]
        k_start=k_start,  # type: ignore[arg-type]
        k_end=k_end,  # type: ignore[arg-type]
        preinitialize_invalid_logits=False,
    )
    assert stream_probes == [target]
    assert launches == [("b12x_launch", target, streams[target])]
    assert active[0] == ambient

    stream_probes.clear()
    launches.clear()
    contiguous_kernel.run_contiguous_logits_kernel(
        q_fp8=q_fp8,  # type: ignore[arg-type]
        weights=weights,  # type: ignore[arg-type]
        k_quant=k_quant,  # type: ignore[arg-type]
        k_scale=k_scale,  # type: ignore[arg-type]
        k_start=k_start,  # type: ignore[arg-type]
        k_end=k_end,  # type: ignore[arg-type]
        preinitialize_invalid_logits=False,
        launcher=object(),
    )
    assert stream_probes == [target]
    assert launches == [("run_compiled", target, streams[target])]
    assert active[0] == ambient

    stream_probes.clear()
    launches.clear()
    contiguous_kernel.run_contiguous_block_scores_kernel(
        q_fp8=q_fp8,  # type: ignore[arg-type]
        weights=weights,  # type: ignore[arg-type]
        k_quant=k_quant,  # type: ignore[arg-type]
        k_scale=k_scale,  # type: ignore[arg-type]
        k_start=k_start,  # type: ignore[arg-type]
        k_end=k_end,  # type: ignore[arg-type]
        block_scores=block_scores,  # type: ignore[arg-type]
    )
    assert stream_probes == [target]
    assert launches == [("b12x_launch", target, streams[target])]
    assert active[0] == ambient


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_tiled_topk_and_row_topk_scope_stream_and_launch_both_polarities(
    monkeypatch: pytest.MonkeyPatch,
    ambient: int,
    target: int,
) -> None:
    active, streams, _, stream_probes = _install_two_ordinal_env(
        monkeypatch, tiled_topk, ambient=ambient
    )
    dev = torch.device("cuda", target)

    tile_logits = _FakeCudaTensor(torch.empty((16 * 256,), dtype=torch.float32), dev)
    row_logits = _FakeCudaTensor(torch.empty((2, 256), dtype=torch.float32), dev)
    lengths = _FakeCudaTensor(torch.empty((2,), dtype=torch.int32), dev)
    out_v = _FakeCudaTensor(torch.empty((2, 512), dtype=torch.float32), dev)
    out_i = _FakeCudaTensor(torch.empty((2, 512), dtype=torch.int32), dev)

    launches: list[tuple[str, int, object]] = []

    def fake_b12x_launch(kernel, *, compile_spec, compile_args, runtime_args, **_kw):
        del kernel, compile_spec, compile_args
        launches.append(("b12x_launch", active[0], runtime_args[-1]))
        return object()

    def fake_run_compiled(launcher, args):
        del launcher
        launches.append(("run_compiled", active[0], args[-1]))

    monkeypatch.setattr(tiled_topk, "b12x_launch", fake_b12x_launch)
    monkeypatch.setattr(b12x_compiler, "run_compiled", fake_run_compiled)
    monkeypatch.setattr(tiled_topk, "get_active_sm_count", lambda _dev: 48)

    tiled_topk.run_tiled_topk(
        tile_logits=tile_logits,  # type: ignore[arg-type]
        k_start=None,
        lengths=lengths,  # type: ignore[arg-type]
        topk=512,
        block_q=16,
        block_k=256,
        zero_row_start=True,
        output_values=out_v,  # type: ignore[arg-type]
        output_indices=out_i,  # type: ignore[arg-type]
        is_first=True,
    )
    assert stream_probes == [target]
    assert launches == [("b12x_launch", target, streams[target])]
    assert active[0] == ambient

    stream_probes.clear()
    launches.clear()
    tiled_topk.run_tiled_topk(
        tile_logits=tile_logits,  # type: ignore[arg-type]
        k_start=None,
        lengths=lengths,  # type: ignore[arg-type]
        topk=512,
        block_q=16,
        block_k=256,
        zero_row_start=True,
        output_values=out_v,  # type: ignore[arg-type]
        output_indices=out_i,  # type: ignore[arg-type]
        is_first=True,
        launcher=object(),
    )
    assert stream_probes == [target]
    assert launches == [("run_compiled", target, streams[target])]
    assert active[0] == ambient

    stream_probes.clear()
    launches.clear()
    tiled_topk.run_row_topk(
        row_logits=row_logits,  # type: ignore[arg-type]
        lengths=lengths,  # type: ignore[arg-type]
        topk=512,
        output_values=out_v,  # type: ignore[arg-type]
        output_indices=out_i,  # type: ignore[arg-type]
    )
    assert stream_probes == [target]
    assert launches == [("b12x_launch", target, streams[target])]
    assert active[0] == ambient

    stream_probes.clear()
    launches.clear()
    tiled_topk.run_row_topk(
        row_logits=row_logits,  # type: ignore[arg-type]
        lengths=lengths,  # type: ignore[arg-type]
        topk=512,
        output_values=out_v,  # type: ignore[arg-type]
        output_indices=out_i,  # type: ignore[arg-type]
        launcher=object(),
    )
    assert stream_probes == [target]
    assert launches == [("run_compiled", target, streams[target])]
    assert active[0] == ambient


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_fused_indexer_paged_and_mla_scope_stream_sms_and_launch_both_polarities(
    monkeypatch: pytest.MonkeyPatch,
    ambient: int,
    target: int,
) -> None:
    active, streams, _, stream_probes = _install_two_ordinal_env(
        monkeypatch, fused_indexer, ambient=ambient
    )
    dev = torch.device("cuda", target)

    q_bytes = _FakeCudaTensor(torch.empty((2, 2, 128), dtype=torch.uint8), dev)
    weights = _FakeCudaTensor(torch.empty((2, 2), dtype=torch.float32), dev)
    k_quant_p = _FakeCudaTensor(torch.empty((4, 64, 128), dtype=torch.uint8), dev)
    k_scales_p = _FakeCudaTensor(torch.empty((4, 64), dtype=torch.float32), dev)
    real_pt = _FakeCudaTensor(torch.empty((2, 4), dtype=torch.int32), dev)
    seqlens = _FakeCudaTensor(torch.empty((2,), dtype=torch.int32), dev)
    k_quant_m = _FakeCudaTensor(torch.empty((256, 128), dtype=torch.uint8), dev)
    k_scales_m = _FakeCudaTensor(torch.empty((256,), dtype=torch.float32), dev)
    k_start = _FakeCudaTensor(torch.empty((2,), dtype=torch.int32), dev)
    k_end = _FakeCudaTensor(torch.empty((2,), dtype=torch.int32), dev)

    launches: list[tuple[str, int, object]] = []
    sms_checks: list[tuple[int, object]] = []

    def fake_launch_fused(kernel, cute_args, key_tensors, policy, *, launcher=None):
        del kernel, key_tensors, policy
        kind = "prepared" if launcher is not None else "eager"
        launches.append((kind, active[0], cute_args[-1]))

    def fake_req_sms(*, rows, ctas_per_group, device, stream, owner, reserve_sms=0):
        del rows, ctas_per_group, device, owner, reserve_sms
        sms_checks.append((active[0], stream))

    monkeypatch.setattr(fused_indexer, "_launch_fused", fake_launch_fused)
    monkeypatch.setattr(
        fused_indexer, "require_fused_indexer_min_compute_sms", fake_req_sms
    )
    monkeypatch.setattr(
        fused_indexer, "effective_cooperative_sms", lambda *_a, **_kw: 48
    )

    # Prepared replay path with cooperative merge checks SM budget + launches under target.
    fused_indexer.run_fused_paged_indexer(
        q_bytes=q_bytes,  # type: ignore[arg-type]
        weights=weights,  # type: ignore[arg-type]
        k_quant_bytes=k_quant_p,  # type: ignore[arg-type]
        k_scales=k_scales_p,  # type: ignore[arg-type]
        real_page_table=real_pt,  # type: ignore[arg-type]
        seqlens=seqlens,  # type: ignore[arg-type]
        num_heads=2,
        topk=512,
        ctas_per_group=2,
        merge_threshold=0,
        launcher=object(),
    )
    assert stream_probes == [target]
    assert sms_checks == [(target, streams[target])]
    assert launches == [("prepared", target, streams[target])]
    assert active[0] == ambient

    # Eager paged path.
    stream_probes.clear()
    launches.clear()
    fused_indexer.run_fused_paged_indexer(
        q_bytes=q_bytes,  # type: ignore[arg-type]
        weights=weights,  # type: ignore[arg-type]
        k_quant_bytes=k_quant_p,  # type: ignore[arg-type]
        k_scales=k_scales_p,  # type: ignore[arg-type]
        real_page_table=real_pt,  # type: ignore[arg-type]
        seqlens=seqlens,  # type: ignore[arg-type]
        num_heads=2,
        topk=512,
        ctas_per_group=1,
        merge_threshold=0,
    )
    assert stream_probes == [target]
    assert launches == [("eager", target, streams[target])]
    assert active[0] == ambient

    # Contiguous MLA fused path.
    stream_probes.clear()
    launches.clear()
    fused_indexer.run_fused_indexer_mla(
        q_bytes=q_bytes,  # type: ignore[arg-type]
        weights=weights,  # type: ignore[arg-type]
        k_quant_bytes=k_quant_m,  # type: ignore[arg-type]
        k_scales=k_scales_m,  # type: ignore[arg-type]
        k_start=k_start,  # type: ignore[arg-type]
        k_end=k_end,  # type: ignore[arg-type]
        num_heads=2,
        topk=512,
    )
    assert stream_probes == [target]
    assert launches == [("eager", target, streams[target])]
    assert active[0] == ambient


def test_zero_arg_current_cuda_stream_monkeypatch_remains_compatible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Existing tests monkeypatch current_cuda_stream to lambda: 0; zero-arg calls must stay valid."""
    active, _, _, _ = _install_two_ordinal_env(monkeypatch, tiled_topk, fused_indexer)
    dev1 = torch.device("cuda", 1)

    seen_active: list[int] = []

    def _zero_arg_stream():
        seen_active.append(active[0])
        return 0

    monkeypatch.setattr(tiled_topk, "current_cuda_stream", _zero_arg_stream)
    monkeypatch.setattr(fused_indexer, "current_cuda_stream", _zero_arg_stream)
    monkeypatch.setattr(tiled_topk, "b12x_launch", lambda *_a, **_kw: object())
    monkeypatch.setattr(fused_indexer, "_launch_fused", lambda *_a, **_kw: None)
    monkeypatch.setattr(tiled_topk, "get_active_sm_count", lambda _dev: 48)
    monkeypatch.setattr(
        fused_indexer, "effective_cooperative_sms", lambda *_a, **_kw: 48
    )

    tiled_topk.run_row_topk(
        row_logits=_FakeCudaTensor(torch.empty((2, 256), dtype=torch.float32), dev1),  # type: ignore[arg-type]
        lengths=_FakeCudaTensor(torch.empty((2,), dtype=torch.int32), dev1),  # type: ignore[arg-type]
        topk=512,
    )
    fused_indexer.run_fused_indexer_mla(
        q_bytes=_FakeCudaTensor(torch.empty((2, 2, 128), dtype=torch.uint8), dev1),  # type: ignore[arg-type]
        weights=_FakeCudaTensor(torch.empty((2, 2), dtype=torch.float32), dev1),  # type: ignore[arg-type]
        k_quant_bytes=_FakeCudaTensor(torch.empty((256, 128), dtype=torch.uint8), dev1),  # type: ignore[arg-type]
        k_scales=_FakeCudaTensor(torch.empty((256,), dtype=torch.float32), dev1),  # type: ignore[arg-type]
        k_start=_FakeCudaTensor(torch.empty((2,), dtype=torch.int32), dev1),  # type: ignore[arg-type]
        k_end=_FakeCudaTensor(torch.empty((2,), dtype=torch.int32), dev1),  # type: ignore[arg-type]
        num_heads=2,
        topk=512,
    )
    assert seen_active == [1, 1]
    assert active[0] == 0


def test_shared_cuda_device_scope_skips_fake_and_fx_tracing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.attention.dsa_indexer._device_scope import cuda_device_scope

    _, _, entered, _ = _install_two_ordinal_env(monkeypatch, patch_alloc=False)
    dev1 = torch.device("cuda", 1)

    with FakeTensorMode():
        fake_cuda = torch.empty((2, 4), dtype=torch.int32, device=dev1)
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
