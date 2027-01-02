"""Multi-ordinal CUDA device and stream scoping tests for norm/mhc CuTe-DSL launchers."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch._subclasses.functional_tensor import FunctionalTensor, FunctionalTensorMode
from torch.fx.experimental.proxy_tensor import make_fx

from b12x.norm.mhc import (
    _fused_tf32 as mhc_fused_tf32,
    _kernels as mhc_kernels,
    _preparation as mhc_prep,
)
from b12x.norm.mhc._tuning import MhcConfig, MhcQuery
from b12x.preparation import FrozenMapping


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

    def detach(self):
        return self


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
    monkeypatch.setattr(mhc_kernels, "current_cuda_stream", fake_current_stream)
    monkeypatch.setattr(mhc_fused_tf32, "current_cuda_stream", fake_current_stream)
    monkeypatch.setattr(mhc_kernels, "_to_kernel_tensor", lambda t, *_a, **_kw: t)
    monkeypatch.setattr(mhc_fused_tf32, "_compact_tensor", lambda t: t)
    monkeypatch.setattr(mhc_kernels, "overlaps", lambda *_a, **_kw: False)
    return active, streams, entered, stream_probes


def _make_mhc_tensors(
    dev: torch.device,
    *,
    tokens: int = 2,
    hidden: int = 4096,
    split_k: int | None = None,
):
    if split_k is None:
        split_k = mhc_kernels._split_k_for_hidden(hidden)
    mult = mhc_kernels._MHC_MULT
    mixes = mhc_kernels._MIXES
    partials_cols = mhc_kernels._PARTIALS
    return {
        "x": _FakeCudaTensor(torch.zeros((tokens, hidden), dtype=torch.bfloat16), dev),
        "residual": _FakeCudaTensor(
            torch.zeros((tokens, mult, hidden), dtype=torch.bfloat16), dev
        ),
        "prev_post": _FakeCudaTensor(
            torch.zeros((tokens, mult), dtype=torch.float32), dev
        ),
        "prev_comb": _FakeCudaTensor(
            torch.zeros((tokens, mult, mult), dtype=torch.float32), dev
        ),
        "fn": _FakeCudaTensor(
            torch.zeros((mixes, mult * hidden), dtype=torch.float32), dev
        ),
        "fn_bf16": _FakeCudaTensor(
            torch.zeros((mixes, mult * hidden), dtype=torch.bfloat16), dev
        ),
        "partials": _FakeCudaTensor(
            torch.zeros((tokens, split_k, partials_cols), dtype=torch.float32), dev
        ),
        "out": _FakeCudaTensor(
            torch.zeros((tokens, mult, hidden), dtype=torch.bfloat16), dev
        ),
        "pre_mix": _FakeCudaTensor(
            torch.zeros((tokens, mult), dtype=torch.float32), dev
        ),
        "y": _FakeCudaTensor(torch.zeros((tokens, hidden), dtype=torch.bfloat16), dev),
        "scale": _FakeCudaTensor(torch.zeros((3,), dtype=torch.float32), dev),
        "bias": _FakeCudaTensor(torch.zeros((mixes,), dtype=torch.float32), dev),
        "post": _FakeCudaTensor(torch.zeros((tokens, mult), dtype=torch.float32), dev),
        "comb": _FakeCudaTensor(
            torch.zeros((tokens, mult, mult), dtype=torch.float32), dev
        ),
        "norm_weight": _FakeCudaTensor(
            torch.zeros((hidden,), dtype=torch.bfloat16), dev
        ),
    }


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_all_11_mhc_kernel_launchers_scope_stream_and_run_both_polarities(
    monkeypatch: pytest.MonkeyPatch,
    ambient: int,
    target: int,
) -> None:
    active, streams, _, stream_probes = _install_two_ordinal_env(
        monkeypatch, ambient=ambient
    )
    dev = torch.device("cuda", target)
    t = _make_mhc_tensors(dev)
    launches: list[tuple[int, object]] = []

    def fake_run_compiled(_prepared, args):
        launches.append((active[0], args[-1]))

    monkeypatch.setattr(mhc_kernels, "run_compiled", fake_run_compiled)
    monkeypatch.setattr(mhc_kernels, "_require_tma_aligned", lambda *_a, **_kw: None)
    prepared = object()
    native = SimpleNamespace(
        source_splits=0,
        decode_tile_n=128,
        decode_bf16x2=False,
        partials_per_cta=1,
    )

    calls = [
        (
            "collapse",
            lambda: mhc_kernels._run_mhc_collapse_launch(
                t["residual"], t["pre_mix"], t["y"], _prepared=prepared
            ),
        ),
        (
            "post_pre_partial",
            lambda: mhc_kernels._run_mhc_post_pre_partial_launch(
                x=t["x"],
                residual=t["residual"],
                prev_post=t["prev_post"],
                prev_comb=t["prev_comb"],
                fn=t["fn"],
                partials=t["partials"],
                out=t["out"],
                compute_gram=False,
                native=native,
                _prepared=prepared,
            ),
        ),
        (
            "post_pre_prefill_partial",
            lambda: mhc_kernels._run_mhc_post_pre_prefill_partial_launch(
                x=t["x"],
                residual=t["residual"],
                prev_post=t["prev_post"],
                prev_comb=t["prev_comb"],
                fn=t["fn"],
                partials=t["partials"],
                out=t["out"],
                _prepared=prepared,
            ),
        ),
        (
            "post_pre_prefill_block_m_partial",
            lambda: mhc_kernels._run_mhc_post_pre_prefill_block_m_partial_launch(
                x=t["x"],
                residual=t["residual"],
                prev_post=t["prev_post"],
                prev_comb=t["prev_comb"],
                fn=t["fn"],
                partials=t["partials"],
                out=t["out"],
                _prepared=prepared,
            ),
        ),
        (
            "post_pre_prefill_gram_unfused",
            lambda: mhc_kernels._run_mhc_post_pre_prefill_gram_launch(
                x=t["x"],
                residual=t["residual"],
                prev_post=t["prev_post"],
                prev_comb=t["prev_comb"],
                partials=t["partials"],
                out=t["out"],
                fuse_proj=False,
                _prepared=prepared,
            ),
        ),
        (
            "post_pre_prefill_gram_fused",
            lambda: mhc_kernels._run_mhc_post_pre_prefill_gram_launch(
                x=t["x"],
                residual=t["residual"],
                prev_post=t["prev_post"],
                prev_comb=t["prev_comb"],
                partials=t["partials"],
                out=t["out"],
                fn=t["fn"],
                fuse_proj=True,
                _prepared=prepared,
            ),
        ),
        (
            "pre_prefill_gram_proj",
            lambda: mhc_kernels._run_mhc_pre_prefill_gram_proj_launch(
                residual=t["residual"],
                fn=t["fn"],
                partials=t["partials"],
                out=t["out"],
                pre_mix=t["pre_mix"],
                y=t["y"],
                _prepared=prepared,
            ),
        ),
        (
            "prefill_bf16_project_tma",
            lambda: mhc_kernels._run_mhc_prefill_bf16_project_launch(
                out=t["out"],
                fn_bf16=t["fn_bf16"],
                partials=t["partials"],
                use_tma=True,
                _prepared=prepared,
            ),
        ),
        (
            "prefill_bf16_project_direct",
            lambda: mhc_kernels._run_mhc_prefill_bf16_project_launch(
                out=t["out"],
                fn_bf16=t["fn_bf16"],
                partials=t["partials"],
                use_tma=False,
                _prepared=prepared,
            ),
        ),
        (
            "prefill_tf32_project",
            lambda: mhc_kernels._run_mhc_prefill_tf32_project_launch(
                out=t["out"],
                fn=t["fn"],
                partials=t["partials"],
                tile_m=16,
                tile_n=32,
                tile_k=32,
                num_stages=2,
                num_m_warps=1,
                num_n_warps=2,
                k_splits=1,
                _prepared=prepared,
            ),
        ),
        (
            "post",
            lambda: mhc_kernels._run_mhc_post_launch(
                x=t["x"],
                residual=t["residual"],
                prev_post=t["prev_post"],
                prev_comb=t["prev_comb"],
                out=t["out"],
                _prepared=prepared,
            ),
        ),
        (
            "pre_partial",
            lambda: mhc_kernels._run_mhc_pre_partial_launch(
                residual=t["residual"],
                fn=t["fn"],
                partials=t["partials"],
                out=t["out"],
                partials_per_cta=1,
                _prepared=prepared,
            ),
        ),
        (
            "finalize_gram",
            lambda: mhc_kernels._run_mhc_finalize_gram_launch(
                residual=t["residual"],
                partials=t["partials"],
                scale=t["scale"],
                bias=t["bias"],
                y=t["y"],
                post=t["post"],
                comb=t["comb"],
                rms_eps=1e-6,
                hc_eps=1e-6,
                sinkhorn_iters=20,
                norm_weight=t["norm_weight"],
                norm_eps=1e-6,
                fuse_norm=False,
                _prepared=prepared,
            ),
        ),
    ]

    for name, invoke in calls:
        stream_probes.clear()
        launches.clear()
        invoke()
        assert stream_probes == [target], f"{name}: probed {stream_probes}"
        assert launches == [(target, streams[target])], f"{name}: launched {launches}"
        assert active[0] == ambient, f"{name}: active not restored ({active[0]})"


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_fused_tf32_launch_scopes_stream_and_run_both_polarities(
    monkeypatch: pytest.MonkeyPatch,
    ambient: int,
    target: int,
) -> None:
    active, streams, _, stream_probes = _install_two_ordinal_env(
        monkeypatch, ambient=ambient
    )
    dev = torch.device("cuda", target)
    launches: list[tuple[int, object]] = []

    def fake_run_compiled(_prepared, args):
        launches.append((active[0], args[-1]))

    monkeypatch.setattr(mhc_fused_tf32, "run_compiled", fake_run_compiled)
    operands = {
        "residual": _FakeCudaTensor(
            torch.zeros((2, 4, 512), dtype=torch.bfloat16), dev
        ),
        "out": _FakeCudaTensor(torch.zeros((2, 4, 512), dtype=torch.bfloat16), dev),
    }
    mhc_fused_tf32._launch(
        object(),
        "norm.mhc.fused_tf32",
        operands,
        _prepared=object(),
        constants=(),
    )
    assert stream_probes == [target]
    assert launches == [(target, streams[target])]
    assert active[0] == ambient


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_compile_mhc_scopes_active_device_to_ordinal_both_polarities(
    monkeypatch: pytest.MonkeyPatch,
    ambient: int,
    target: int,
) -> None:
    active, streams, _, stream_probes = _install_two_ordinal_env(
        monkeypatch, ambient=ambient
    )
    compile_events: list[tuple[int, object]] = []

    def fake_compile_entry(_kernel, *, compile_spec, compile_args, runtime_args):
        del compile_spec, compile_args
        compile_events.append((active[0], runtime_args[-1]))
        return object()

    monkeypatch.setattr(mhc_kernels, "_compile_mhc_entry", fake_compile_entry)
    mhc_prep._compile_mhc.cache_clear()
    try:
        query = MhcQuery(
            dtype="bfloat16",
            max_tokens=2,
            hidden_size=512,
            split_k=4,
            operation="collapse",
            collapse_weighted=True,
            codegen=mhc_prep._codegen_snapshot(),
        )
        config = mhc_prep.TUNING.default_config(query, None)
        native = mhc_prep._NativeLaunch(route="collapse")
        mhc_prep._compile_mhc(
            FrozenMapping(mhc_prep._compile_query(mhc_prep.TUNING.encode_query(query))),
            FrozenMapping(config.to_dict()),
            FrozenMapping(mhc_prep._native_payload(native)),
            target,
        )
        assert stream_probes == [target]
        assert compile_events == [(target, streams[target])]
        assert active[0] == ambient
    finally:
        mhc_prep._compile_mhc.cache_clear()


def test_mhc_device_scope_skips_fake_and_fx_tracing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.norm.mhc._device_scope import cuda_device_scope

    _, _, entered, _ = _install_two_ordinal_env(monkeypatch, ambient=0)
    dev1 = torch.device("cuda", 1)

    with FakeTensorMode():
        fake_cuda = torch.empty((2, 4), dtype=torch.bfloat16, device=dev1)
        with cuda_device_scope(dev1, fake_cuda):
            pass
        with FunctionalTensorMode():
            func_fake = FunctionalTensor.to_functional(fake_cuda)
            with cuda_device_scope(dev1, func_fake):
                pass

    def _traced(x: torch.Tensor) -> torch.Tensor:
        with cuda_device_scope(dev1):
            return x + 1

    make_fx(_traced)(torch.zeros((2,), dtype=torch.bfloat16))
    assert entered == []
