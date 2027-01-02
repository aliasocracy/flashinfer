"""Verify multi-GPU CUDA device scoping for DSA indexer capture checks and metadata prep."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch._subclasses.functional_tensor import FunctionalTensor, FunctionalTensorMode
from torch.fx.experimental.proxy_tensor import make_fx

from b12x.attention.dsa_indexer import _impl as dsa_impl
from b12x.attention.dsa_indexer import paged as dsa_paged


@dataclass
class _StubCudaTensor:
    """Minimal CUDA-tagged tensor stub that exercises device scoping on CPU-only hosts."""

    shape: tuple[int, ...]
    dtype: torch.dtype
    device: torch.device = torch.device("cuda", 1)
    _contiguous: bool = True
    _strides: tuple[int, ...] | None = None

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def numel(self) -> int:
        total = 1
        for dim in self.shape:
            total *= dim
        return total

    def is_contiguous(self) -> bool:
        return self._contiguous

    def contiguous(self) -> "_StubCudaTensor":
        return self

    def stride(self, dim: int | None = None):
        if self._strides is not None:
            strides = self._strides
        else:
            strides_list = []
            running = 1
            for size in reversed(self.shape):
                strides_list.append(running)
                running *= size
            strides = tuple(reversed(strides_list))
        return strides if dim is None else strides[dim]

    def __getitem__(self, _idx):
        return self


def _install_fake_two_gpu_cuda(monkeypatch: pytest.MonkeyPatch):
    active = [0]
    capturing = {0: False, 1: False}
    probe_devices: list[int] = []
    entered_devices: list[int] = []

    @contextmanager
    def _fake_cuda_device(dev):
        idx = dev.index if isinstance(dev, torch.device) else int(dev)
        prev = active[0]
        active[0] = idx
        entered_devices.append(idx)
        try:
            yield
        finally:
            active[0] = prev

    def _fake_is_capturing() -> bool:
        probe_devices.append(active[0])
        return capturing[active[0]]

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device", _fake_cuda_device)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", _fake_is_capturing)
    return active, capturing, probe_devices, entered_devices


def test_dsa_capture_active_scopes_to_target_device_both_polarities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    active, capturing, probe_devices, _ = _install_fake_two_gpu_cuda(monkeypatch)
    dev1 = torch.device("cuda", 1)

    assert (
        dsa_paged._is_cuda_graph_capture_active
        is dsa_impl._is_cuda_graph_capture_active
    )

    # Polarity A: ambient cuda:0 idle, target cuda:1 capturing -> True.
    capturing[0] = False
    capturing[1] = True
    assert dsa_impl._is_cuda_graph_capture_active(dev1) is True
    assert probe_devices == [1]
    assert active[0] == 0

    # Polarity B: ambient cuda:0 capturing, target cuda:1 idle -> False.
    probe_devices.clear()
    capturing[0] = True
    capturing[1] = False
    assert dsa_impl._is_cuda_graph_capture_active(dev1) is False
    assert probe_devices == [1]
    assert active[0] == 0

    # Non-CUDA device never probes CUDA capture state.
    probe_devices.clear()
    assert dsa_impl._is_cuda_graph_capture_active(torch.device("cpu")) is False
    assert probe_devices == []


def test_prepare_paged_indexer_metadata_scopes_capture_and_schedule_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    active, capturing, probe_devices, _ = _install_fake_two_gpu_cuda(monkeypatch)
    dev1 = torch.device("cuda", 1)
    page_table = _StubCudaTensor((2, 8), torch.int32, device=dev1)
    seqlens = _StubCudaTensor((2,), torch.int32, device=dev1)

    build_active_devices: list[int] = []
    fake_schedule = _StubCudaTensor((9, 2), torch.int32, device=dev1)

    def _fake_build(context_lens, page_size, num_sms=None, out=None, reserve_sms=0):
        del context_lens, page_size, num_sms, out, reserve_sms
        build_active_devices.append(active[0])
        return fake_schedule

    monkeypatch.setattr(dsa_paged, "build_paged_mqa_schedule_metadata", _fake_build)
    monkeypatch.setenv("B12X_VALIDATE_PAGED_INDEXER_CUDA_VALUES", "0")

    # Polarity A: ambient cuda:0 idle, cuda:1 capturing -> fails closed before schedule build.
    capturing[0] = False
    capturing[1] = True
    with pytest.raises(RuntimeError, match="outside CUDA graph capture"):
        dsa_paged.prepare_paged_indexer_metadata(
            real_page_table=page_table,  # type: ignore[arg-type]
            cache_seqlens_int32=seqlens,  # type: ignore[arg-type]
            build_schedule=True,
            validate_raw_lengths=True,
        )
    assert probe_devices == [1]
    assert build_active_devices == []
    assert active[0] == 0

    probe_devices.clear()
    with pytest.raises(RuntimeError, match="before CUDA graph capture"):
        dsa_paged.prepare_paged_indexer_metadata(
            real_page_table=page_table,  # type: ignore[arg-type]
            cache_seqlens_int32=seqlens,  # type: ignore[arg-type]
            build_schedule=True,
            validate_raw_lengths=False,
        )
    assert probe_devices == [1]
    assert build_active_devices == []
    assert active[0] == 0

    # Polarity B: ambient cuda:0 capturing, cuda:1 idle -> builds schedule under active device 1.
    probe_devices.clear()
    capturing[0] = True
    capturing[1] = False
    meta = dsa_paged.prepare_paged_indexer_metadata(
        real_page_table=page_table,  # type: ignore[arg-type]
        cache_seqlens_int32=seqlens,  # type: ignore[arg-type]
        build_schedule=True,
        validate_raw_lengths=True,
    )
    assert meta.schedule_metadata is fake_schedule
    assert probe_devices == [1, 1]
    assert build_active_devices == [1]
    assert active[0] == 0


def test_build_paged_mqa_schedule_metadata_scopes_cuda_builder_and_sm_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    active, _, _, _ = _install_fake_two_gpu_cuda(monkeypatch)
    dev1 = torch.device("cuda", 1)
    seqlens = _StubCudaTensor((4,), torch.int32, device=dev1)
    out = _StubCudaTensor((9, 2), torch.int32, device=dev1)

    sm_devices: list[int] = []
    builder_devices: list[int] = []

    def _fake_sms(dev, reserve_sms=0):
        del dev, reserve_sms
        sm_devices.append(active[0])
        return 8

    def _fake_builder(context_lens, *, block_kv, num_sms, pages_per_split, out):
        del context_lens, block_kv, num_sms, pages_per_split
        builder_devices.append(active[0])
        return out

    monkeypatch.setattr(dsa_impl, "effective_cooperative_sms", _fake_sms)
    monkeypatch.setattr(
        dsa_impl, "build_paged_mqa_schedule_metadata_triton", _fake_builder
    )

    result = dsa_impl.build_paged_mqa_schedule_metadata(
        seqlens,  # type: ignore[arg-type]
        block_kv=64,
        out=out,  # type: ignore[arg-type]
    )
    assert result is out
    assert builder_devices == [1]
    assert active[0] == 0

    # When num_sms is omitted and out is None, effective_cooperative_sms + allocation run on cuda:1.
    builder_devices.clear()
    alloc_devices: list[int] = []

    def _fake_empty(shape, *, dtype, device):
        del shape, dtype, device
        alloc_devices.append(active[0])
        return out

    monkeypatch.setattr(torch, "empty", _fake_empty)
    result2 = dsa_impl.build_paged_mqa_schedule_metadata(
        seqlens,  # type: ignore[arg-type]
        block_kv=64,
    )
    assert result2 is out
    assert sm_devices == [1]
    assert alloc_devices == [1]
    assert builder_devices == [1]
    assert active[0] == 0


def test_impl_scheduled_decode_and_msa_contiguous_capture_scope_both_polarities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    active, capturing, probe_devices, _ = _install_fake_two_gpu_cuda(monkeypatch)
    dev1 = torch.device("cuda", 1)

    q_fp8 = _StubCudaTensor((2, 4, 128), torch.float8_e4m3fn, device=dev1)
    weights = _StubCudaTensor((2, 4), torch.float32, device=dev1)
    index_k_cache = _StubCudaTensor((4, 64 * 132), torch.uint8, device=dev1)
    page_table = _StubCudaTensor((2, 4), torch.int32, device=dev1)
    seqlens = _StubCudaTensor((2,), torch.int32, device=dev1)
    metadata = dsa_impl.IndexerPagedDecodeMetadata(
        real_page_table=page_table,  # type: ignore[arg-type]
        cache_seqlens_int32=seqlens,  # type: ignore[arg-type]
        paged_mqa_schedule_metadata=None,
    )

    schedule_devices: list[int] = []
    fake_schedule = _StubCudaTensor((9, 2), torch.int32, device=dev1)
    fake_logits = _StubCudaTensor((2, 256), torch.float32, device=dev1)
    active_width = _StubCudaTensor((1,), torch.int32, device=dev1)

    def _fake_build(context_lens, page_size, *args, **kwargs):
        del context_lens, page_size, args, kwargs
        schedule_devices.append(active[0])
        return fake_schedule

    monkeypatch.setattr(dsa_impl, "_VALIDATE_PAGE_IDS", False)
    monkeypatch.setattr(dsa_impl, "_normalize_weights", lambda w, **_kw: w)
    monkeypatch.setattr(dsa_impl, "supports_paged_logits_kernel", lambda **_kw: True)
    monkeypatch.setattr(dsa_impl, "uses_paged_mqa_schedule", lambda **_kw: True)
    monkeypatch.setattr(dsa_impl, "build_paged_mqa_schedule_metadata", _fake_build)
    monkeypatch.setattr(dsa_impl, "run_paged_logits_kernel", lambda **_kw: fake_logits)

    # Polarity A: ambient cuda:0 idle, cuda:1 capturing -> fails closed before schedule build.
    capturing[0] = False
    capturing[1] = True
    with pytest.raises(ValueError, match="precomputed before CUDA graph capture"):
        dsa_impl.paged_decode_logits(
            q_fp8=q_fp8,  # type: ignore[arg-type]
            weights=weights,  # type: ignore[arg-type]
            index_k_cache=index_k_cache,  # type: ignore[arg-type]
            metadata=metadata,
            page_size=64,
            active_width_override=active_width,  # type: ignore[arg-type]
        )
    assert probe_devices == [1]
    assert schedule_devices == []
    assert active[0] == 0

    # Polarity B: ambient cuda:0 capturing, cuda:1 idle -> builds schedule under active device 1.
    probe_devices.clear()
    capturing[0] = True
    capturing[1] = False
    out = dsa_impl.paged_decode_logits(
        q_fp8=q_fp8,  # type: ignore[arg-type]
        weights=weights,  # type: ignore[arg-type]
        index_k_cache=index_k_cache,  # type: ignore[arg-type]
        metadata=metadata,
        page_size=64,
        active_width_override=active_width,  # type: ignore[arg-type]
    )
    assert out is fake_logits
    assert probe_devices == [1]
    assert schedule_devices == [1]
    assert active[0] == 0

    # Also verify msa_contiguous_block_scores alignment check scopes capture query to q_fp8.device.
    probe_devices.clear()
    remainder_devices: list[int] = []
    k_start = _StubCudaTensor((2,), torch.int32, device=dev1)
    k_end = _StubCudaTensor((2,), torch.int32, device=dev1)
    k_quant = _StubCudaTensor((0, 128), torch.float8_e4m3fn, device=dev1)
    k_scale = _StubCudaTensor((0,), torch.float32, device=dev1)
    q_scale = _StubCudaTensor((2, 4), torch.float32, device=dev1)
    out_scores = _StubCudaTensor((4, 2, 0), torch.float32, device=dev1)
    out_scores.fill_ = lambda _v: out_scores  # type: ignore[attr-defined]
    msa_meta = dsa_impl.IndexerContiguousMetadata(
        k_start=k_start,  # type: ignore[arg-type]
        k_end=k_end,  # type: ignore[arg-type]
    )

    def _fake_remainder(_tensor, _mod):
        remainder_devices.append(active[0])
        return torch.tensor([0, 0], dtype=torch.int32)

    monkeypatch.setattr(torch, "remainder", _fake_remainder)
    monkeypatch.setattr(dsa_impl, "_validate_msa_q_inputs", lambda **_kw: (2, 4))
    monkeypatch.setattr(
        dsa_impl, "_validate_msa_block_scores_out", lambda **_kw: out_scores
    )

    # Polarity A: cuda:1 capturing -> skips .item() alignment sync.
    capturing[0] = False
    capturing[1] = True
    dsa_impl.msa_contiguous_block_scores(
        q_fp8=q_fp8,  # type: ignore[arg-type]
        q_scale=q_scale,  # type: ignore[arg-type]
        kv_fp8=(k_quant, k_scale),  # type: ignore[arg-type]
        metadata=msa_meta,
        out=out_scores,  # type: ignore[arg-type]
    )
    assert probe_devices == [1]
    assert remainder_devices == []
    assert active[0] == 0

    # Polarity B: ambient cuda:0 capturing, cuda:1 idle -> runs alignment check under active device 1.
    probe_devices.clear()
    capturing[0] = True
    capturing[1] = False
    dsa_impl.msa_contiguous_block_scores(
        q_fp8=q_fp8,  # type: ignore[arg-type]
        q_scale=q_scale,  # type: ignore[arg-type]
        kv_fp8=(k_quant, k_scale),  # type: ignore[arg-type]
        metadata=msa_meta,
        out=out_scores,  # type: ignore[arg-type]
    )
    assert probe_devices == [1]
    assert remainder_devices == [1]
    assert active[0] == 0


def test_dsa_device_scope_and_capture_check_are_safe_under_fake_and_fx_tracing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, capturing, probe_devices, entered_devices = _install_fake_two_gpu_cuda(
        monkeypatch
    )
    capturing[0] = True
    capturing[1] = True
    dev1 = torch.device("cuda", 1)

    with FakeTensorMode():
        fake_cuda = torch.empty((2, 4), dtype=torch.int32, device=dev1)
        assert dsa_impl._is_cuda_graph_capture_active(dev1, fake_cuda) is False
        with dsa_impl._cuda_device_scope(dev1, fake_cuda):
            pass

        with FunctionalTensorMode():
            func_fake = FunctionalTensor.to_functional(fake_cuda)
            assert dsa_impl._is_cuda_graph_capture_active(dev1, func_fake) is False
            with dsa_impl._cuda_device_scope(dev1, func_fake):
                pass

    def _traced(x: torch.Tensor) -> torch.Tensor:
        assert dsa_impl._is_cuda_graph_capture_active(dev1) is False
        with dsa_impl._cuda_device_scope(dev1):
            return x + 1

    make_fx(_traced)(torch.zeros((2,), dtype=torch.int32))
    assert probe_devices == []
    assert entered_devices == []
