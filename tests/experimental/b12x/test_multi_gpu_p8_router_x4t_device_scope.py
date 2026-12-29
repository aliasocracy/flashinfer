"""Multi-GPU CUDA device and stream scoping tests for P8, split-K router, W4A16 direct launch, and X4T scale decoders."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch


class _FakeCudaTensor(torch.Tensor):
    """CPU-backed torch.Tensor subclass reporting an explicit CUDA device."""

    _fake_device: torch.device

    @staticmethod
    def from_cpu(tensor: torch.Tensor, device: torch.device) -> "_FakeCudaTensor":
        sub = torch.Tensor._make_subclass(_FakeCudaTensor, tensor)
        sub._fake_device = torch.device(device)
        return sub

    @property
    def device(self) -> torch.device:  # type: ignore[override]
        return self._fake_device

    @property
    def is_cuda(self) -> bool:
        return self._fake_device.type == "cuda"

    def view(self, *args, **kwargs):  # type: ignore[override]
        out = torch.Tensor.as_subclass(self, torch.Tensor).view(*args, **kwargs)
        return _FakeCudaTensor.from_cpu(out, self._fake_device)

    def reshape(self, *args, **kwargs):  # type: ignore[override]
        out = torch.Tensor.as_subclass(self, torch.Tensor).reshape(*args, **kwargs)
        return _FakeCudaTensor.from_cpu(out, self._fake_device)

    def narrow(self, *args, **kwargs):  # type: ignore[override]
        out = torch.Tensor.as_subclass(self, torch.Tensor).narrow(*args, **kwargs)
        return _FakeCudaTensor.from_cpu(out, self._fake_device)

    def as_strided(self, *args, **kwargs):  # type: ignore[override]
        out = torch.Tensor.as_subclass(self, torch.Tensor).as_strided(*args, **kwargs)
        return _FakeCudaTensor.from_cpu(out, self._fake_device)

    def slice_like(self, start: int, stop: int) -> "_FakeCudaTensor":
        out = torch.Tensor.as_subclass(self, torch.Tensor)[start:stop]
        return _FakeCudaTensor.from_cpu(out, self._fake_device)

    def __getitem__(self, item):  # type: ignore[override]
        out = torch.Tensor.as_subclass(self, torch.Tensor).__getitem__(item)
        if isinstance(out, torch.Tensor):
            return _FakeCudaTensor.from_cpu(out, self._fake_device)
        return out


def _aligned_fake(
    shape: tuple[int, ...], dtype: torch.dtype, device: torch.device
) -> _FakeCudaTensor:
    numel = 1
    for dim in shape:
        numel *= dim
    nbytes = max(numel * dtype.itemsize, 16)
    raw = torch.zeros(nbytes + 32, dtype=torch.uint8)
    off = (-raw.data_ptr()) % 16
    buf = raw[off : off + nbytes].view(dtype)[:numel].reshape(shape)
    return _FakeCudaTensor.from_cpu(buf, device)


def _install_two_ordinal_env(monkeypatch: pytest.MonkeyPatch, *modules):
    """Simulate two CUDA ordinals (ambient GPU 0 vs target GPU 1)."""
    active = [0]
    streams = {0: 0xAAA0, 1: 0xBBB1}

    @contextmanager
    def fake_device(dev):
        prev = active[0]
        if isinstance(dev, int):
            active[0] = dev
        else:
            d = torch.device(dev)
            active[0] = active[0] if d.index is None else int(d.index)
        try:
            yield
        finally:
            active[0] = prev

    def fake_current_cuda_stream():
        return streams[active[0]]

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: active[0])
    monkeypatch.setattr(torch.cuda, "device", fake_device)
    for mod in modules:
        if hasattr(mod, "current_cuda_stream"):
            monkeypatch.setattr(mod, "current_cuda_stream", fake_current_cuda_stream)
    return active, streams


def test_inkling2_splitk_router_scopes_stream_and_launch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.moe import _inkling2_splitk_router as mod

    active, streams = _install_two_ordinal_env(monkeypatch, mod)
    launch_events: list[tuple[int, int]] = []

    monkeypatch.setattr(
        mod,
        "run_compiled",
        lambda _compiled, args: launch_events.append((active[0], int(args[-1]))),
    )

    dev1 = torch.device("cuda", 1)
    kernel = mod.SplitKRouterGemvKernel(n=32, k=128, splits=2)
    x = _aligned_fake((2, 128), torch.bfloat16, dev1)
    w = _aligned_fake((32, 128), torch.bfloat16, dev1)
    partials = _aligned_fake((2, 2, 32), torch.float32, dev1)

    kernel.launch("compiled_router", x, w, partials)
    assert launch_events == [(1, streams[1])]
    assert active[0] == 0

    launch_events.clear()
    kernel.launch("compiled_router", x, w, partials, stream=0x9999)
    assert launch_events == [(1, 0x9999)]
    assert active[0] == 0


def test_w4a16_direct_launch_scopes_compile_and_launch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.moe._shared.kernels.w4a16.kernel import direct_launch as mod

    active, streams = _install_two_ordinal_env(monkeypatch, mod)
    compile_events: list[tuple[int, int]] = []
    launch_events: list[tuple[int, int]] = []
    require_events: list[tuple[int, object, int]] = []

    class _FakeKernel:
        def __init__(self, **_kwargs):
            self.grid_x = 16

        def configure(self, *_args, **_kwargs):
            self.grid_x = 16

    def fake_compile(_kernel, *args, **_kwargs):
        compile_events.append((active[0], int(args[-1])))

        def compiled(*call_args):
            launch_events.append((active[0], int(call_args[-1])))

        return compiled

    def fake_require(grid_x, *, device=None, stream=None, owner="", reserve_sms=0):
        require_events.append((active[0], device, int(stream)))
        return int(grid_x)

    monkeypatch.setattr(mod, "MoEMicroKernelW4A16SmallMDirect", _FakeKernel)
    monkeypatch.setattr(mod, "effective_cooperative_sms", lambda _dev, _r=0: 48)
    monkeypatch.setattr(mod, "b12x_compile", fake_compile)
    monkeypatch.setattr(mod, "require_min_compute_sms", fake_require)

    dev0 = torch.device("cuda", 0)
    dev1 = torch.device("cuda", 1)

    saved_small = dict(mod._SMALL_M_DIRECT_CACHE)
    saved_fc2 = dict(mod._FC2_DIRECT_CACHE)
    mod._SMALL_M_DIRECT_CACHE.clear()
    mod._FC2_DIRECT_CACHE.clear()
    try:
        # 1. Small-M compile + launch on GPU 1 while ambient GPU is 0.
        t_bf16 = _aligned_fake((1, 64), torch.bfloat16, dev1)
        t_u8 = _aligned_fake((64,), torch.uint8, dev1)
        t_f32 = _aligned_fake((4,), torch.float32, dev1)
        t_u32 = _aligned_fake((16,), torch.uint32, dev1)
        t_i32 = _aligned_fake((4,), torch.int32, dev1)

        mod._w4a16_small_m_direct_launch_flat(
            a_input=t_bf16,
            w13_u8=t_u8,
            w13_scale_u8=t_u8,
            w13_global_scale=t_f32,
            w2_global_scale=t_f32,
            inter_u32=t_u32,
            w2_u8=t_u8,
            w2_scale_u8=t_u8,
            topk_ids=t_i32,
            topk_weights=t_f32,
            output=t_bf16,
            barrier_count=t_i32,
            barrier_epoch=t_i32,
            m=1,
            hidden_size=64,
            intermediate_size=64,
            num_experts=8,
            topk=2,
            activation="silu",
            fast_math=False,
            scale_format="e4m3_k16",
            has_swiglu_limit=False,
            swiglu_limit_value=0.0,
            swiglu_clamp_after_silu=False,
            swiglu_alpha=1.0,
            swiglu_beta=0.0,
            w13_layout="w13",
            stream_int=streams[1],
        )
        assert compile_events == [(1, streams[1])]
        assert require_events == [(1, dev1, streams[1])]
        assert launch_events == [(1, streams[1])]
        assert active[0] == 0

        # Bare torch.device("cuda") under GPU 1 reuses GPU 1's cache entry,
        # device=None isolates GPU 0 vs GPU 1, and CPU never aliases CUDA ordinal 0.
        compile_events.clear()
        small_common = dict(
            m=1,
            hidden_size=64,
            intermediate_size=64,
            num_experts=8,
            topk=2,
            activation="silu",
            fast_math=False,
            topk_ids_dtype=torch.int32,
            scale_format="e4m3_k16",
            swiglu_limit=None,
            swiglu_clamp_after_silu=False,
            swiglu_alpha=1.0,
            swiglu_beta=0.0,
            w13_layout="w13",
        )
        with torch.cuda.device(1):
            bare_gpu1 = mod._compile_w4a16_small_m_direct(
                **small_common, device=torch.device("cuda")
            )
            none_gpu1 = mod._compile_w4a16_small_m_direct(**small_common, device=None)
        assert compile_events == []
        assert bare_gpu1 is none_gpu1

        none_gpu0 = mod._compile_w4a16_small_m_direct(**small_common, device=None)
        cpu_entry = mod._compile_w4a16_small_m_direct(
            **small_common, device=torch.device("cpu")
        )
        assert none_gpu0 is not none_gpu1
        assert cpu_entry is not none_gpu0
        assert compile_events == [(0, streams[0]), (0, streams[0])]
        assert active[0] == 0

        # Cross-device rejection for small-M direct launch (CUDA anchor + CPU anchor).
        bad_out = _aligned_fake((1, 64), torch.bfloat16, dev0)
        with pytest.raises(ValueError, match="output must be on cuda:1"):
            mod._w4a16_small_m_direct_launch_flat(
                a_input=t_bf16,
                w13_u8=t_u8,
                w13_scale_u8=t_u8,
                w13_global_scale=t_f32,
                w2_global_scale=t_f32,
                inter_u32=t_u32,
                w2_u8=t_u8,
                w2_scale_u8=t_u8,
                topk_ids=t_i32,
                topk_weights=t_f32,
                output=bad_out,
                barrier_count=t_i32,
                barrier_epoch=t_i32,
                m=1,
                hidden_size=64,
                intermediate_size=64,
                num_experts=8,
                topk=2,
                activation="silu",
                fast_math=False,
                scale_format="e4m3_k16",
                has_swiglu_limit=False,
                swiglu_limit_value=0.0,
                swiglu_clamp_after_silu=False,
                swiglu_alpha=1.0,
                swiglu_beta=0.0,
                w13_layout="w13",
                stream_int=streams[1],
            )
        cpu_in = torch.zeros((1, 64), dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="w13_u8 must be on cpu"):
            mod._w4a16_small_m_direct_launch_flat(
                a_input=cpu_in,
                w13_u8=t_u8,
                w13_scale_u8=t_u8,
                w13_global_scale=t_f32,
                w2_global_scale=t_f32,
                inter_u32=t_u32,
                w2_u8=t_u8,
                w2_scale_u8=t_u8,
                topk_ids=t_i32,
                topk_weights=t_f32,
                output=t_bf16,
                barrier_count=t_i32,
                barrier_epoch=t_i32,
                m=1,
                hidden_size=64,
                intermediate_size=64,
                num_experts=8,
                topk=2,
                activation="silu",
                fast_math=False,
                scale_format="e4m3_k16",
                has_swiglu_limit=False,
                swiglu_limit_value=0.0,
                swiglu_clamp_after_silu=False,
                swiglu_alpha=1.0,
                swiglu_beta=0.0,
                w13_layout="w13",
                stream_int=streams[1],
            )

        # 2. FC2 direct compile + launch on GPU 1 while ambient GPU is 0.
        compile_events.clear()
        launch_events.clear()
        mod._w4a16_fc2_direct_launch_flat(
            intermediate=t_bf16,
            w2_u8=t_u8,
            w2_scale_u8=t_u8,
            w2_global_scale=t_f32,
            route_ids=t_i32,
            route_weights=t_f32,
            output=t_bf16,
            barrier_count=t_i32,
            barrier_epoch=t_i32,
            m=1,
            hidden_size=64,
            intermediate_size=64,
            num_experts=8,
            stream_int=streams[1],
        )
        assert compile_events == [(1, streams[1])]
        assert launch_events == [(1, streams[1])]
        assert active[0] == 0

        # FC2 CPU entry does not alias CUDA ordinal 0.
        compile_events.clear()
        fc2_gpu0 = mod._compile_w4a16_fc2_direct(
            hidden_size=64,
            intermediate_size=64,
            num_experts=8,
            topk_ids_dtype=torch.int32,
            device=dev0,
        )
        fc2_cpu = mod._compile_w4a16_fc2_direct(
            hidden_size=64,
            intermediate_size=64,
            num_experts=8,
            topk_ids_dtype=torch.int32,
            device=torch.device("cpu"),
        )
        assert fc2_gpu0 is not fc2_cpu
        assert compile_events == [(0, streams[0]), (0, streams[0])]

        with pytest.raises(ValueError, match="output must be on cuda:1"):
            mod._w4a16_fc2_direct_launch_flat(
                intermediate=t_bf16,
                w2_u8=t_u8,
                w2_scale_u8=t_u8,
                w2_global_scale=t_f32,
                route_ids=t_i32,
                route_weights=t_f32,
                output=bad_out,
                barrier_count=t_i32,
                barrier_epoch=t_i32,
                m=1,
                hidden_size=64,
                intermediate_size=64,
                num_experts=8,
                stream_int=streams[1],
            )
        with pytest.raises(ValueError, match="w2_u8 must be on cpu"):
            mod._w4a16_fc2_direct_launch_flat(
                intermediate=cpu_in,
                w2_u8=t_u8,
                w2_scale_u8=t_u8,
                w2_global_scale=t_f32,
                route_ids=t_i32,
                route_weights=t_f32,
                output=t_bf16,
                barrier_count=t_i32,
                barrier_epoch=t_i32,
                m=1,
                hidden_size=64,
                intermediate_size=64,
                num_experts=8,
                stream_int=streams[1],
            )
    finally:
        mod._SMALL_M_DIRECT_CACHE.clear()
        mod._SMALL_M_DIRECT_CACHE.update(saved_small)
        mod._FC2_DIRECT_CACHE.clear()
        mod._FC2_DIRECT_CACHE.update(saved_fc2)


def _make_fake_x4t_batch(
    device: torch.device,
    *,
    num_experts: int = 2,
    rows: int = 64,
    columns: int = 8,
    task_rows: int = 64,
    row_rotation: int = 0,
):
    from b12x._lib.quant.x4t_scales import X4T_TILE_ROWS, X4TScaleBatch

    tile_count = rows // X4T_TILE_ROWS
    selector_bytes = (columns + 7) // 8
    tile_bytes = X4T_TILE_ROWS * (1 + selector_bytes)
    fixed = _aligned_fake((num_experts, tile_count, tile_bytes), torch.uint8, device)
    exceptions = _aligned_fake((4,), torch.uint32, device)
    exception_offsets = _aligned_fake((num_experts + 1,), torch.int64, device)
    tasks_per_expert = rows // task_rows
    task_offsets = _aligned_fake(
        (num_experts, tasks_per_expert + 1), torch.int64, device
    )
    return X4TScaleBatch(
        fixed=fixed,
        exceptions=exceptions,
        exception_offsets=exception_offsets,
        rows=rows,
        columns=columns,
        task_exception_offsets=task_offsets,
        exception_task_rows=task_rows,
        exception_row_rotation=row_rotation,
    )


def test_x4t_packed_scales_scopes_compile_cache_and_launches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x._lib.quant import x4t_packed_scales as mod

    active, streams = _install_two_ordinal_env(monkeypatch, mod)
    compile_events: list[tuple[int, int]] = []
    launch_events: list[tuple[int, int]] = []

    def fake_compile(_launch, *args, **_kwargs):
        compile_events.append((active[0], int(args[-1])))

        def compiled(*call_args):
            launch_events.append((active[0], int(call_args[-1])))

        return compiled

    monkeypatch.setattr(mod, "b12x_compile", fake_compile)

    dev0 = torch.device("cuda", 0)
    dev1 = torch.device("cuda", 1)

    mod._compiled_packed_scale.cache_clear()
    mod._compiled_packed_scale_pair.cache_clear()
    try:
        batch0 = _make_fake_x4t_batch(dev0)
        batch1 = _make_fake_x4t_batch(dev1)
        ids0 = _aligned_fake((2,), torch.int32, dev0)
        ids1 = _aligned_fake((2,), torch.int32, dev1)
        out0 = _aligned_fake((2, 8, 64), torch.uint8, dev0)
        out1 = _aligned_fake((2, 8, 64), torch.uint8, dev1)

        # Single-plane decode isolates GPU 0 vs GPU 1 cache entries and scopes launches.
        mod.decode_x4t_packed_scales(batch0, ids0, out0)
        mod.decode_x4t_packed_scales(batch1, ids1, out1)
        assert compile_events == [(0, streams[0]), (1, streams[1])]
        assert launch_events == [(0, streams[0]), (1, streams[1])]
        assert active[0] == 0

        # Pair decode compiles & launches under GPU 1 while ambient GPU is 0.
        compile_events.clear()
        launch_events.clear()
        batch1_b = _make_fake_x4t_batch(dev1)
        out1_b = _aligned_fake((2, 8, 64), torch.uint8, dev1)
        mod.decode_x4t_packed_scale_pair(batch1, batch1_b, ids1, out1, out1_b)
        assert compile_events == [(1, streams[1])]
        assert launch_events == [(1, streams[1])]
        assert active[0] == 0

        # Direct _launch_x4t_packed_scale_pair scopes to first.fixed.device and rejects mismatch.
        direct_events: list[tuple[int, int]] = []
        mod._launch_x4t_packed_scale_pair(
            batch1,
            batch1_b,
            ids1,
            out1,
            out1_b,
            program=lambda *args: direct_events.append((active[0], int(args[-1]))),
        )
        assert direct_events == [(1, streams[1])]
        assert active[0] == 0

        with pytest.raises(ValueError, match="second.fixed must be on cuda:1"):
            mod._launch_x4t_packed_scale_pair(
                batch1,
                batch0,
                ids1,
                out1,
                out1_b,
                program=lambda *_args: None,
            )
    finally:
        mod._compiled_packed_scale.cache_clear()
        mod._compiled_packed_scale_pair.cache_clear()


def test_x4t_scales_scopes_compile_cache_and_launches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x._lib.quant import x4t_scales as mod

    active, streams = _install_two_ordinal_env(monkeypatch, mod)
    compile_events: list[tuple[int, int]] = []
    launch_events: list[tuple[int, int]] = []

    def fake_compile(_launch, *args, **_kwargs):
        compile_events.append((active[0], int(args[-1])))

        def compiled(*call_args):
            launch_events.append((active[0], int(call_args[-1])))

        return compiled

    monkeypatch.setattr(mod, "b12x_compile", fake_compile)
    monkeypatch.setattr(mod, "get_active_sm_count", lambda _dev=None: 48)

    dev0 = torch.device("cuda", 0)
    dev1 = torch.device("cuda", 1)

    mod._compiled_x4t_base.cache_clear()
    mod._compiled_x4t_scatter.cache_clear()
    mod._compiled_x4t_tp12_w4a16.cache_clear()
    try:
        # 1. Generic base + scatter decode isolates GPU 0 vs GPU 1 caches and scopes launches.
        b0 = _make_fake_x4t_batch(dev0)
        b1 = _make_fake_x4t_batch(dev1)
        ids0 = _aligned_fake((2,), torch.int32, dev0)
        ids1 = _aligned_fake((2,), torch.int32, dev1)
        out0 = _aligned_fake((2, 64, 8), torch.uint8, dev0)
        out1 = _aligned_fake((2, 64, 8), torch.uint8, dev1)

        mod.decode_x4t_scales(b0, ids0, out0)
        mod.decode_x4t_scales(b1, ids1, out1)
        assert compile_events == [
            (0, streams[0]),
            (0, streams[0]),
            (1, streams[1]),
            (1, streams[1]),
        ]
        assert launch_events == [
            (0, streams[0]),
            (0, streams[0]),
            (1, streams[1]),
            (1, streams[1]),
        ]
        assert active[0] == 0

        # 2. TP12 W4A16 fused decode isolates GPU 0 vs GPU 1 caches and scopes launches.
        compile_events.clear()
        launch_events.clear()
        w13_0 = _make_fake_x4t_batch(
            dev0, rows=512, columns=112, task_rows=128, row_rotation=256
        )
        w2_0 = _make_fake_x4t_batch(
            dev0, rows=3584, columns=8, task_rows=896, row_rotation=0
        )
        w13_1 = _make_fake_x4t_batch(
            dev1, rows=512, columns=112, task_rows=128, row_rotation=256
        )
        w2_1 = _make_fake_x4t_batch(
            dev1, rows=3584, columns=8, task_rows=896, row_rotation=0
        )
        w13_out0 = _aligned_fake((2, 112, 512), torch.uint8, dev0)
        w2_out0 = _aligned_fake((2, 8, 3584), torch.uint8, dev0)
        w13_out1 = _aligned_fake((2, 112, 512), torch.uint8, dev1)
        w2_out1 = _aligned_fake((2, 8, 3584), torch.uint8, dev1)

        mod.decode_x4t_tp12_w4a16_scales(w13_0, w2_0, ids0, w13_out0, w2_out0)
        mod.decode_x4t_tp12_w4a16_scales(w13_1, w2_1, ids1, w13_out1, w2_out1)
        assert compile_events == [(0, streams[0]), (1, streams[1])]
        assert launch_events == [(0, streams[0]), (1, streams[1])]
        assert active[0] == 0
    finally:
        mod._compiled_x4t_base.cache_clear()
        mod._compiled_x4t_scatter.cache_clear()
        mod._compiled_x4t_tp12_w4a16.cache_clear()


def test_p8_native_kernel_scopes_compile_and_launches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.moe._shared.p8 import p8_native_kernel as mod

    active, streams = _install_two_ordinal_env(monkeypatch, mod)
    compile_events: list[tuple[str, int, int]] = []

    def fake_build_arm(_spec, _key):
        compile_events.append(("arm", active[0], int(mod.current_cuda_stream())))
        return SimpleNamespace(
            compiled=lambda *_a, **_kw: None,
            __b12x_programs__=("p8_arm",),
        )

    def fake_build_reducer(_spec, *, accumulate_output=False):
        tag = "reducer_accum" if accumulate_output else "reducer"
        compile_events.append((tag, active[0], int(mod.current_cuda_stream())))
        return SimpleNamespace(__b12x_programs__=(tag,))

    monkeypatch.setattr(mod, "_build_arm", fake_build_arm)
    monkeypatch.setattr(mod, "_build_coupled_reducer", fake_build_reducer)

    from b12x.moe._shared.p8.options import P8RuntimeOptions

    spec = mod.P8ProgramSpec.from_options(
        P8RuntimeOptions(),
        experts=8,
        hidden=128,
        intermediate=128,
        topk=2,
        rate_set=("k4",),
    )

    with pytest.raises(ValueError, match="non-negative integer ordinal"):
        mod.compile_p8_programs(spec, 1, -1)
    with pytest.raises(ValueError, match="non-negative integer ordinal"):
        mod.compile_p8_programs(spec, 1, True)
    with pytest.raises(ValueError, match="non-negative integer ordinal"):
        mod.compile_p8_programs(spec, 1, 1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-negative integer ordinal"):
        mod.compile_p8_programs(spec, 1, torch.device("cuda", 1))  # type: ignore[arg-type]

    mod.compile_p8_programs(spec, 1, 1)
    assert compile_events
    assert all(
        ordinal == 1 and stream == streams[1]
        for _tag, ordinal, stream in compile_events
    )
    assert {tag for tag, _ord, _st in compile_events} == {
        "arm",
        "reducer",
        "reducer_accum",
    }
    assert active[0] == 0

    # Test runtime launch scoping on both run_routed_fc1_fc2 and __call__ (coupled reducer + dynamic topk sum).
    dev1 = torch.device("cuda", 1)
    launch_events: list[tuple[str, int, int]] = []
    require_events: list[tuple[int, object, int]] = []

    def fake_require(
        _compiled,
        *,
        device=None,
        stream=None,
        **_kwargs,
    ):
        require_events.append((active[0], device, int(stream)))

    monkeypatch.setattr(mod, "effective_cooperative_sms", lambda _dev, _r=0: 48)
    monkeypatch.setattr(mod, "require_dynamic_min_compute_sms", fake_require)
    monkeypatch.setattr(
        mod,
        "_launch_dynamic_topk_sum",
        lambda *, stream, **_kwargs: launch_events.append(
            ("dynamic_topk_sum", active[0], int(stream))
        ),
    )

    def _make_stub_runtime(*, full_coupled: bool) -> mod.P8NativeTPMoE:
        rt = object.__new__(mod.P8NativeTPMoE)
        rt.device = dev1
        rt.experts = 8
        rt.hidden = 128
        rt.intermediate = 128
        rt.topk = 2
        rt.full_coupled = full_coupled
        rt.deterministic_output = True
        rt.scale_sandwich = True
        rt.scale_component = None
        rt.rate_set = ("k4",)
        rt.rp2_skip_input_clear = True
        rt.debug_capture = False
        rt.prefill_chunk_tokens = 0
        rt.grid_policy = "default"
        rt.mac_override = None
        rt.fc1_tile_n = 128
        rt.p8_down_remainder = False
        rt.p8_input_rowpack = False
        rt.fc1_broadcast_a = False
        rt.compact_input_storage = False
        rt.w13_dummy = "w13_dummy"
        rt.w2_dummy = "w2_dummy"
        rt.sentinel = _aligned_fake((16,), torch.uint8, dev1)
        rt.w13_scale_mx = _aligned_fake((16,), torch.uint8, dev1)
        rt.w2_scale_mx = _aligned_fake((16,), torch.uint8, dev1)
        rt.w13_stream = _aligned_fake((16,), torch.uint32, dev1)
        rt.w13_sfb = _aligned_fake((16,), torch.uint32, dev1)
        rt.w2_stream = _aligned_fake((16,), torch.uint32, dev1)
        rt.w2_sfb = _aligned_fake((16,), torch.uint32, dev1)
        rt.ones = _aligned_fake((8,), torch.float32, dev1)
        rt.zero_lut = _aligned_fake((16,), torch.uint8, dev1)
        rt.scale_component_packed = _aligned_fake((16,), torch.float16, dev1)
        rt.expert_rate = _aligned_fake((8,), torch.int32, dev1)
        rt.w13_expert_base_upload = _aligned_fake((8,), torch.int64, dev1)
        rt.w2_expert_base = _aligned_fake((8,), torch.int64, dev1)

        def fake_arm_compiled(*args, **_kwargs):
            # launch_stream is at index 55 in arm.compiled positional args
            launch_events.append(("arm", active[0], int(args[55])))

        def fake_reducer(*args):
            launch_events.append(("reducer", active[0], int(args[-1])))

        arm = mod._CompiledArm(
            compiled=fake_arm_compiled,
            tile_m=16,
            materialized=True,
            mac=48,
            fp16_route_output=False,
            uses_cooperative_frontend=True,
            external_materialized_fc1=False,
        )
        rt.launch_spec = lambda _cfg=None: spec
        rt._compile = lambda *_a, **_kw: arm
        rt._arm_capabilities = lambda **_kw: (True, False, False)
        rt._compile_full_coupled_reducer = (
            lambda *, accumulate_output=False: fake_reducer
        )
        return rt

    layout = mod.p8_scratch_layout_for(spec, 1)
    scratch = _aligned_fake((layout.nbytes + 256,), torch.uint8, dev1)
    x = _aligned_fake((1, 128), torch.bfloat16, dev1)
    out = _aligned_fake((1, 128), torch.bfloat16, dev1)
    topk_ids = _aligned_fake((1, 2), torch.int32, dev1)
    topk_weights = _aligned_fake((1, 2), torch.float32, dev1)

    # 1. run_routed_fc1_fc2 (including arena clear under GPU 1 context)
    zero_ordinals: list[int] = []
    orig_zero = _FakeCudaTensor.zero_

    def tracked_zero(self):
        zero_ordinals.append(active[0])
        return orig_zero(self)

    monkeypatch.setattr(_FakeCudaTensor, "zero_", tracked_zero)

    rt_coupled = _make_stub_runtime(full_coupled=True)
    rt_coupled.rp2_skip_input_clear = False
    rt_coupled.run_routed_fc1_fc2(topk_weights, topk_ids, scratch=scratch)
    assert zero_ordinals and all(ord_ == 1 for ord_ in zero_ordinals)
    assert require_events == [(1, dev1, streams[1])]
    assert launch_events == [("arm", 1, streams[1])]
    assert active[0] == 0

    # 2. __call__ with full_coupled reducer (and arena clear under GPU 1 context)
    zero_ordinals.clear()
    require_events.clear()
    launch_events.clear()
    rt_coupled(x, topk_weights, topk_ids, out, scratch=scratch)
    assert zero_ordinals and all(ord_ == 1 for ord_ in zero_ordinals)
    assert require_events == [(1, dev1, streams[1])]
    assert launch_events == [("arm", 1, streams[1]), ("reducer", 1, streams[1])]
    assert active[0] == 0

    # 3. __call__ with non-full_coupled dynamic topk sum
    require_events.clear()
    launch_events.clear()
    rt_dynamic = _make_stub_runtime(full_coupled=False)
    rt_dynamic(x, topk_weights, topk_ids, out, scratch=scratch)
    assert require_events == [(1, dev1, streams[1])]
    assert launch_events == [
        ("arm", 1, streams[1]),
        ("dynamic_topk_sum", 1, streams[1]),
    ]
    assert active[0] == 0
