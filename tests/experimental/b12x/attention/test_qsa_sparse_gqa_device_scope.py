"""Multi-ordinal CUDA device and stream scoping tests for QSA sparse paged GQA."""

from __future__ import annotations

from contextlib import contextmanager

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch._subclasses.functional_tensor import FunctionalTensor, FunctionalTensorMode
from torch.fx.experimental.proxy_tensor import make_fx

from b12x.attention.paged import _selected_forward as selected_forward
from b12x.attention.qsa import _sparse_gqa as sparse_gqa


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

    def stride(self, dim: int | None = None):
        return self._t.stride() if dim is None else self._t.stride(dim)

    def data_ptr(self) -> int:
        return self._t.data_ptr()

    def __getitem__(self, item):
        return _FakeCudaTensor(self._t[item], self.device)


def _install_two_ordinal_env(
    monkeypatch: pytest.MonkeyPatch,
    *,
    ambient: int = 0,
):
    """Simulate two CUDA ordinals (0 -> 0xAAA0, 1 -> 0xBBB1)."""
    active = [ambient]
    streams = {0: 0xAAA0, 1: 0xBBB1}
    entered: list[int] = []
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

    def fake_current_stream():
        idx = active[0]
        stream_probes.append(idx)
        return streams[idx]

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: active[0])
    monkeypatch.setattr(torch.cuda, "device", fake_device)
    monkeypatch.setattr(selected_forward, "current_cuda_stream", fake_current_stream)
    monkeypatch.setattr(selected_forward, "_pointer", lambda t, *_a, **_kw: t)
    monkeypatch.setattr(selected_forward, "_fake_pointer", lambda *_a, **_kw: None)
    return active, streams, entered, stream_probes


def _make_qsa_inputs(dev: torch.device, *, rows: int = 2, splits: int = 2):
    q_heads = 16
    kv_heads = 2
    head_dim = 256
    page_size = 64
    num_pages = 4
    selection_width = 2048
    return {
        "query": _FakeCudaTensor(
            torch.zeros((rows, q_heads, head_dim), dtype=torch.bfloat16), dev
        ),
        "key_cache": _FakeCudaTensor(
            torch.zeros(
                (num_pages, page_size, kv_heads, head_dim), dtype=torch.bfloat16
            ),
            dev,
        ),
        "value_cache": _FakeCudaTensor(
            torch.zeros(
                (num_pages, page_size, kv_heads, head_dim), dtype=torch.bfloat16
            ),
            dev,
        ),
        "block_table": _FakeCudaTensor(
            torch.zeros((rows, num_pages), dtype=torch.int32), dev
        ),
        "request_ids": _FakeCudaTensor(torch.zeros((rows,), dtype=torch.int32), dev),
        "selected_positions": _FakeCudaTensor(
            torch.zeros((rows, selection_width), dtype=torch.int32), dev
        ),
        "query_positions": _FakeCudaTensor(
            torch.zeros((rows,), dtype=torch.int64), dev
        ),
        "output": _FakeCudaTensor(
            torch.zeros((rows, q_heads, head_dim), dtype=torch.bfloat16), dev
        ),
        "partial_output": _FakeCudaTensor(
            torch.zeros((rows, splits, q_heads, head_dim), dtype=torch.float32), dev
        ),
        "partial_lse": _FakeCudaTensor(
            torch.zeros((rows, splits, q_heads), dtype=torch.float32), dev
        ),
    }


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_launch_sparse_paged_gqa_prepared_direct_and_split_scope_to_target_both_polarities(
    monkeypatch: pytest.MonkeyPatch,
    ambient: int,
    target: int,
) -> None:
    active, streams, _, stream_probes = _install_two_ordinal_env(
        monkeypatch, ambient=ambient
    )
    dev = torch.device("cuda", target)
    inputs = _make_qsa_inputs(dev, rows=2, splits=2)

    launches: list[tuple[object, int, object]] = []

    def fake_run_compiled(carrier, args):
        launches.append((carrier, active[0], args[-1]))

    monkeypatch.setattr(selected_forward, "run_compiled", fake_run_compiled)
    monkeypatch.setattr(sparse_gqa, "_validate_launch", lambda **_kw: (2, 16, 256))
    monkeypatch.setattr(sparse_gqa, "_is_qwen_geometry", lambda **_kw: True)

    # Prepared direct path.
    sparse_gqa.launch_sparse_paged_gqa(
        query=inputs["query"],  # type: ignore[arg-type]
        key_cache=inputs["key_cache"],  # type: ignore[arg-type]
        value_cache=inputs["value_cache"],  # type: ignore[arg-type]
        block_table=inputs["block_table"],  # type: ignore[arg-type]
        request_ids=inputs["request_ids"],  # type: ignore[arg-type]
        selected_positions=inputs["selected_positions"],  # type: ignore[arg-type]
        query_positions=inputs["query_positions"],  # type: ignore[arg-type]
        output=inputs["output"],  # type: ignore[arg-type]
        partial_output=None,
        partial_lse=None,
        softmax_scale=0.0625,
        block_n=128,
        splits=1,
        direct=True,
        _prepared={"direct": "direct_carrier"},
    )
    assert stream_probes == [target]
    assert launches == [("direct_carrier", target, streams[target])]
    assert active[0] == ambient

    # Prepared split + merge path.
    stream_probes.clear()
    launches.clear()
    sparse_gqa.launch_sparse_paged_gqa(
        query=inputs["query"],  # type: ignore[arg-type]
        key_cache=inputs["key_cache"],  # type: ignore[arg-type]
        value_cache=inputs["value_cache"],  # type: ignore[arg-type]
        block_table=inputs["block_table"],  # type: ignore[arg-type]
        request_ids=inputs["request_ids"],  # type: ignore[arg-type]
        selected_positions=inputs["selected_positions"],  # type: ignore[arg-type]
        query_positions=inputs["query_positions"],  # type: ignore[arg-type]
        output=inputs["output"],  # type: ignore[arg-type]
        partial_output=inputs["partial_output"],  # type: ignore[arg-type]
        partial_lse=inputs["partial_lse"],  # type: ignore[arg-type]
        softmax_scale=0.0625,
        block_n=128,
        splits=2,
        direct=False,
        _prepared={"split": "split_carrier", "merge": "merge_carrier"},
    )
    assert stream_probes == [target, target]
    assert launches == [
        ("split_carrier", target, streams[target]),
        ("merge_carrier", target, streams[target]),
    ]
    assert active[0] == ambient


def test_sparse_gqa_device_scope_skips_fake_and_fx_tracing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, _, entered, _ = _install_two_ordinal_env(monkeypatch, ambient=0)
    dev1 = torch.device("cuda", 1)

    with FakeTensorMode():
        fake_cuda = torch.empty((2, 4), dtype=torch.bfloat16, device=dev1)
        with sparse_gqa._cuda_device_scope(dev1, fake_cuda):
            pass
        with FunctionalTensorMode():
            func_fake = FunctionalTensor.to_functional(fake_cuda)
            with sparse_gqa._cuda_device_scope(dev1, func_fake):
                pass

    def _traced(x: torch.Tensor) -> torch.Tensor:
        with sparse_gqa._cuda_device_scope(dev1):
            return x + 1

    make_fx(_traced)(torch.zeros((2,), dtype=torch.bfloat16))
    assert entered == []
