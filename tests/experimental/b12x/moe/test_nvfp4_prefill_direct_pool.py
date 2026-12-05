"""Parity, multi-wave bypass, inactive-row, and CUDA-graph tests for NVFP4 direct-pool prefill."""

from __future__ import annotations

from contextlib import contextmanager

import pytest
import torch

from b12x._lib.compiler import compile_cache_info
from b12x._lib.intrinsics.reference import swizzle_block_scale
from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.moe import fused_moe
from b12x.moe._shared.kernels.nvfp4_prefill_direct_pool import (
    compile_nvfp4_prefill_direct_pool_prepare,
    compile_nvfp4_prefill_direct_pool_wave,
    nvfp4_prefill_direct_pool_scratch_nbytes,
    nvfp4_prefill_direct_pool_supported,
)
from b12x.preparation import FrozenMapping, PreparationSession, PreparedCall
from b12x.preparation.types import require_prepared
from b12x.testing.reference.helpers import prepare_tp_moe_fp4_experts
from ..conftest import require_b12x


@contextmanager
def _prepare_ref_binding(
    *,
    a: torch.Tensor,
    experts: object,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    output: torch.Tensor,
    fast_math: bool = True,
):
    declaration = fused_moe.plan_execution(
        experts=experts,
        capacity=fused_moe.ExecutionCapacity(
            max_tokens=int(a.shape[0]),
            top_k=int(topk_ids.shape[1]),
        ),
        routing=fused_moe.RoutingSpec(
            apply_router_weight_on_input=False,
            deterministic_output=None,
        ),
        invocation=FrozenMapping({"fast_math": bool(fast_math)}),
    )

    def prepare_call(state):
        scratch = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
            for spec in state.scratch.scratch_specs()
        )
        binding = state.bind(
            scratch=scratch,
            a=a,
            experts=experts,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            output=output,
            fast_math=bool(fast_math),
        )
        return PreparedCall(
            run=lambda: state.run(binding),
            produce=lambda: None,
            owners=scratch,
        )

    request = declaration.request(
        name="nvfp4-prefill-ref",
        prepare_call=prepare_call,
    )
    session = PreparationSession(device=a.device, autotune=False, compile_workers=2)
    result = session.prepare((request,))
    prepared_state = require_prepared(request.plan, "moe.decode")
    scratch = tuple(
        torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
        for spec in prepared_state.scratch.scratch_specs()
    )
    try:
        yield fused_moe.bind(
            request.plan,
            scratch=scratch,
            a=a,
            experts=experts,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            output=output,
            fast_math=bool(fast_math),
        )
    finally:
        torch.cuda.synchronize(a.device)
        result.close()
        session.close()


def _make_nvfp4_weights(
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    device: torch.device,
    *,
    seed: int = 17,
    distinct_a1_gscale: bool = False,
):
    gen = torch.Generator(device=device).manual_seed(seed)
    w1_fp4 = torch.randint(
        0,
        256,
        (num_experts, 2 * intermediate_size, hidden_size // 2),
        dtype=torch.uint8,
        device=device,
        generator=gen,
    )
    w2_fp4 = torch.randint(
        0,
        256,
        (num_experts, hidden_size, intermediate_size // 2),
        dtype=torch.uint8,
        device=device,
        generator=gen,
    )
    w1_s = swizzle_block_scale(
        torch.empty(
            (num_experts, 2 * intermediate_size, hidden_size // 16),
            dtype=torch.float32,
            device=device,
        )
        .uniform_(0.25, 1.5, generator=gen)
        .to(torch.float8_e4m3fn)
    )
    w2_s = swizzle_block_scale(
        torch.empty(
            (num_experts, hidden_size, intermediate_size // 16),
            dtype=torch.float32,
            device=device,
        )
        .uniform_(0.25, 1.5, generator=gen)
        .to(torch.float8_e4m3fn)
    )
    if distinct_a1_gscale:
        a1_gs = torch.empty(
            (num_experts,), dtype=torch.float32, device=device
        ).uniform_(0.5, 2.0, generator=gen)
    else:
        a1_gs = torch.full((num_experts,), 1.25, dtype=torch.float32, device=device)
    a2_gs = torch.empty((num_experts,), dtype=torch.float32, device=device).uniform_(
        0.5, 2.0, generator=gen
    )
    w1_alpha = torch.empty((num_experts,), dtype=torch.float32, device=device).uniform_(
        0.05, 0.25, generator=gen
    )
    w2_alpha = torch.empty((num_experts,), dtype=torch.float32, device=device).uniform_(
        0.05, 0.25, generator=gen
    )
    return w1_fp4, w1_s, w1_alpha, a1_gs, w2_fp4, w2_s, w2_alpha, a2_gs


def _pack_slabs(w1_fp4, w2_fp4, w1_s, w2_s):
    num_experts = int(w1_fp4.shape[0])
    b_w1 = w1_fp4[0].nbytes
    b_w2 = w2_fp4[0].nbytes
    b_w1s = w1_s[0].nbytes
    b_w2s = w2_s[0].nbytes
    slab_bytes = ((b_w1 + b_w2 + b_w1s + b_w2s + 4095) // 4096) * 4096
    off_w1 = 0
    off_w2 = b_w1
    off_w1s = off_w2 + b_w2
    off_w2s = off_w1s + b_w1s
    slabs = torch.zeros(
        (num_experts, slab_bytes), dtype=torch.uint8, device=w1_fp4.device
    )
    for e in range(num_experts):
        slabs[e, off_w1 : off_w1 + b_w1].copy_(w1_fp4[e].contiguous().view(-1))
        slabs[e, off_w2 : off_w2 + b_w2].copy_(w2_fp4[e].contiguous().view(-1))
        slabs[e, off_w1s : off_w1s + b_w1s].copy_(
            w1_s[e].contiguous().view(torch.uint8).view(-1)
        )
        slabs[e, off_w2s : off_w2s + b_w2s].copy_(
            w2_s[e].contiguous().view(torch.uint8).view(-1)
        )
    return slabs, slab_bytes, off_w1, off_w2, off_w1s, off_w2s


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float(torch.nn.functional.cosine_similarity(af, bf, dim=0).item())


@pytest.mark.parametrize("m", [16, 42, 97, 256])
@pytest.mark.parametrize("w13_layout", ["w13", "w31"])
@pytest.mark.parametrize("source_tile_m", [64, 128])
def test_nvfp4_prefill_direct_pool_single_pass_and_masked_rows(
    m: int, w13_layout: str, source_tile_m: int
) -> None:
    require_b12x()
    device = torch.device("cuda:0")
    num_experts, hidden_size, intermediate_size, top_k = 48, 2560, 640, 10
    assert nvfp4_prefill_direct_pool_supported(
        k=hidden_size,
        inter=intermediate_size,
        m=m,
        top_k=top_k,
        w13_layout=w13_layout,
        source_tile_m=source_tile_m,
    )

    distinct_a1 = source_tile_m == 128
    w1_fp4, w1_s, w1_alpha, a1_gs, w2_fp4, w2_s, w2_alpha, a2_gs = _make_nvfp4_weights(
        num_experts,
        hidden_size,
        intermediate_size,
        device,
        seed=100 + m + (7 if w13_layout == "w31" else 0),
        distinct_a1_gscale=distinct_a1,
    )
    torch.manual_seed(200 + m)
    x = torch.randn((m, hidden_size), dtype=torch.bfloat16, device=device) * 0.25
    experts = prepare_tp_moe_fp4_experts(
        a=x,
        a1_gscale=a1_gs,
        w1_fp4=w1_fp4,
        w1_blockscale=w1_s,
        w1_alphas=w1_alpha,
        a2_gscale=a2_gs,
        w2_fp4=w2_fp4,
        w2_blockscale=w2_s,
        w2_alphas=w2_alpha,
        activation="silu",
        w13_layout=w13_layout,
        quant_mode="nvfp4",
    )

    topk_ids = torch.randint(
        0, num_experts, (m, top_k), dtype=torch.int32, device=device
    )
    topk_weights = torch.softmax(
        torch.randn((m, top_k), dtype=torch.float32, device=device), dim=-1
    ).contiguous()
    # Mask trailing tokens to test inactive-row handling.
    live_m = max(1, m - 3)
    topk_ids[live_m:] = -1
    topk_weights[live_m:] = 0.0

    out_ref = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
    with _prepare_ref_binding(
        a=x,
        experts=experts,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        output=out_ref,
        fast_math=True,
    ) as binding:
        fused_moe.run(binding=binding)

    slabs, slab_bytes, off_w1, off_w2, off_w1s, off_w2s = _pack_slabs(
        w1_fp4, w2_fp4, w1_s, w2_s
    )
    pool_slots = num_experts + 8
    pool = torch.zeros((pool_slots, slab_bytes), dtype=torch.uint8, device=device)
    perm = torch.randperm(pool_slots, device=device)[:num_experts].to(torch.int32)
    for e in range(num_experts):
        pool[int(perm[e].item())].copy_(slabs[e])

    scratch_bytes = nvfp4_prefill_direct_pool_scratch_nbytes(
        m, hidden_size, intermediate_size, top_k, num_experts, source_tile_m
    )
    scratch = torch.empty((scratch_bytes,), dtype=torch.uint8, device=device)
    expert_tile_base = torch.empty((num_experts + 1,), dtype=torch.int32, device=device)
    active_flag = torch.tensor([1], dtype=torch.int32, device=device)
    out_pool = torch.full((m, hidden_size), 5.0, dtype=torch.bfloat16, device=device)

    torch.ops.b12x.nvfp4_prefill_direct_pool_prepare(
        x,
        topk_ids,
        topk_weights,
        a1_gs,
        scratch,
        expert_tile_base,
        out_pool,
        num_experts,
        intermediate_size,
        source_tile_m,
        not distinct_a1,
        True,
    )
    torch.ops.b12x.nvfp4_prefill_direct_pool_wave(
        pool,
        expert_tile_base,
        perm,
        active_flag,
        w1_alpha,
        a2_gs,
        w2_alpha,
        scratch,
        out_pool,
        m,
        hidden_size,
        intermediate_size,
        top_k,
        num_experts,
        slab_bytes,
        off_w1,
        off_w2,
        off_w1s,
        off_w2s,
        w13_layout,
        source_tile_m,
        1.0e38,
        False,
        True,
    )
    torch.cuda.synchronize()
    assert _cos(out_pool[:live_m], out_ref[:live_m]) >= 0.9999
    assert float(out_pool[live_m:].abs().max().item()) == 0.0


def test_nvfp4_prefill_direct_pool_multi_wave_and_cuda_graph() -> None:
    require_b12x()
    device = torch.device("cuda:0")
    num_experts, hidden_size, intermediate_size, top_k, m = 64, 2560, 640, 10, 512
    source_tile_m = 64

    w1_fp4, w1_s, w1_alpha, a1_gs, w2_fp4, w2_s, w2_alpha, a2_gs = _make_nvfp4_weights(
        num_experts, hidden_size, intermediate_size, device, seed=777
    )
    torch.manual_seed(888)
    x = torch.randn((m, hidden_size), dtype=torch.bfloat16, device=device) * 0.25
    experts = prepare_tp_moe_fp4_experts(
        a=x,
        a1_gscale=a1_gs,
        w1_fp4=w1_fp4,
        w1_blockscale=w1_s,
        w1_alphas=w1_alpha,
        a2_gscale=a2_gs,
        w2_fp4=w2_fp4,
        w2_blockscale=w2_s,
        w2_alphas=w2_alpha,
        activation="silu",
        w13_layout="w13",
        quant_mode="nvfp4",
    )

    topk_ids = torch.randint(
        0, num_experts, (m, top_k), dtype=torch.int64, device=device
    )
    topk_weights = torch.softmax(
        torch.randn((m, top_k), dtype=torch.float32, device=device), dim=-1
    ).contiguous()

    out_ref = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
    with _prepare_ref_binding(
        a=x,
        experts=experts,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        output=out_ref,
        fast_math=True,
    ) as binding:
        fused_moe.run(binding=binding)

    slabs, slab_bytes, off_w1, off_w2, off_w1s, off_w2s = _pack_slabs(
        w1_fp4, w2_fp4, w1_s, w2_s
    )

    # Simulate partial VRAM residency: 22 resident experts + double-buffered
    # 16-slot bypass ring (wave_cap = 8) inside DEVICE_POOL.
    n_res = 22
    wave_cap = 8
    bypass_base = n_res
    pool = torch.zeros(
        (n_res + 2 * wave_cap, slab_bytes), dtype=torch.uint8, device=device
    )
    res_slot_map = torch.full((num_experts,), -1, dtype=torch.int32, device=device)
    for e in range(n_res):
        pool[e].copy_(slabs[e])
        res_slot_map[e] = e

    scratch_bytes = nvfp4_prefill_direct_pool_scratch_nbytes(
        m, hidden_size, intermediate_size, top_k, num_experts, source_tile_m
    )
    scratch = torch.empty((scratch_bytes,), dtype=torch.uint8, device=device)
    expert_tile_base = torch.empty((num_experts + 1,), dtype=torch.int32, device=device)
    out_wave = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
    flag_one = torch.tensor([1], dtype=torch.int32, device=device)
    flag_zero = torch.tensor([0], dtype=torch.int32, device=device)

    torch.ops.b12x.nvfp4_prefill_direct_pool_prepare(
        x,
        topk_ids,
        topk_weights,
        a1_gs,
        scratch,
        expert_tile_base,
        out_wave,
        num_experts,
        intermediate_size,
        source_tile_m,
        True,
        True,
    )
    # Pass 0: resident experts.
    torch.ops.b12x.nvfp4_prefill_direct_pool_wave(
        pool,
        expert_tile_base,
        res_slot_map,
        flag_one,
        w1_alpha,
        a2_gs,
        w2_alpha,
        scratch,
        out_wave,
        m,
        hidden_size,
        intermediate_size,
        top_k,
        num_experts,
        slab_bytes,
        off_w1,
        off_w2,
        off_w1s,
        off_w2s,
        "w13",
        source_tile_m,
        1.0e38,
        False,
        True,
    )
    # Cold waves cycling through bypass_ring[0] and bypass_ring[1].
    cold = list(range(n_res, num_experts))
    wave_slot_map = torch.empty((num_experts,), dtype=torch.int32, device=device)
    for w_idx, start in enumerate(range(0, len(cold), wave_cap)):
        batch = cold[start : start + wave_cap]
        ring_base = bypass_base + (w_idx & 1) * wave_cap
        wave_slot_map.fill_(-1)
        for i, e in enumerate(batch):
            pool[ring_base + i].copy_(slabs[e])
            wave_slot_map[e] = ring_base + i
        torch.ops.b12x.nvfp4_prefill_direct_pool_wave(
            pool,
            expert_tile_base,
            wave_slot_map,
            flag_one,
            w1_alpha,
            a2_gs,
            w2_alpha,
            scratch,
            out_wave,
            m,
            hidden_size,
            intermediate_size,
            top_k,
            num_experts,
            slab_bytes,
            off_w1,
            off_w2,
            off_w1s,
            off_w2s,
            "w13",
            source_tile_m,
            1.0e38,
            False,
            True,
        )
    # Trailing no-op wave with sentinel slots must not read out of bounds or corrupt output.
    bad_slots = torch.full((num_experts,), -999, dtype=torch.int32, device=device)
    torch.ops.b12x.nvfp4_prefill_direct_pool_wave(
        pool,
        expert_tile_base,
        bad_slots,
        flag_zero,
        w1_alpha,
        a2_gs,
        w2_alpha,
        scratch,
        out_wave,
        m,
        hidden_size,
        intermediate_size,
        top_k,
        num_experts,
        slab_bytes,
        off_w1,
        off_w2,
        off_w1s,
        off_w2s,
        "w13",
        source_tile_m,
        1.0e38,
        False,
        True,
    )
    torch.cuda.synchronize()
    assert _cos(out_wave, out_ref) >= 0.9999

    # Verify tighter parity (>= 0.99999) against b12x's split-materialized NVFP4
    # path, which shares the BF16-staged Phase 1/2 arithmetic.
    object.__setattr__(experts._impl, "immutable_input_scales", True)
    object.__setattr__(experts._impl, "_uniform_a1_scale", True)
    out_mat = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
    mat_decl = fused_moe.plan_execution(
        experts=experts,
        capacity=fused_moe.ExecutionCapacity(max_tokens=m, top_k=top_k),
        routing=fused_moe.RoutingSpec(
            apply_router_weight_on_input=False, deterministic_output=False
        ),
        invocation=FrozenMapping({"fast_math": True}),
    )
    mat_cfg = fused_moe.MoeDecodeConfig(
        backend="dynamic",
        dynamic_tile_m=128,
        dynamic_route_mode="grouped",
        nvfp4_materialize_intermediate=True,
        nvfp4_share_input=True,
        route_planner="internal",
        max_active_clusters=None,
    )
    mat_req = mat_decl.request(
        name="nvfp4-prefill-mat-ref",
        prepare_call=lambda st: PreparedCall(
            run=lambda: None, produce=lambda: None, owners=()
        ),
    )
    mat_sess = PreparationSession(device=device, autotune=False, compile_workers=1)
    mat_res = mat_sess.prepare(
        (mat_req,),
        selected_configs={
            p: mat_cfg for p in (getattr(mat_decl, "children", None) or (mat_decl,))
        },
    )
    mat_state = require_prepared(mat_req.plan, "moe.decode")
    mat_sc = tuple(
        torch.empty(s.shape, dtype=s.dtype, device=s.device)
        for s in mat_state.scratch.scratch_specs()
    )
    mat_bind = fused_moe.bind(
        mat_req.plan,
        scratch=mat_sc,
        a=x,
        experts=experts,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        output=out_mat,
        fast_math=True,
    )
    fused_moe.run(binding=mat_bind)
    torch.cuda.synchronize()
    mat_res.close()
    mat_sess.close()
    assert _cos(out_wave, out_mat) >= 0.99999

    # CUDA graph capture + replay must incur zero compile misses.
    compile_nvfp4_prefill_direct_pool_prepare(
        m=m,
        k=hidden_size,
        inter=intermediate_size,
        top_k=top_k,
        num_experts=num_experts,
        ids_dtype=topk_ids.dtype,
        weights_dtype=topk_weights.dtype,
        source_tile_m=source_tile_m,
        share_a1_gscale=True,
        fast_math=True,
        device_ordinal=0,
    )
    compile_nvfp4_prefill_direct_pool_wave(
        m=m,
        k=hidden_size,
        inter=intermediate_size,
        top_k=top_k,
        num_experts=num_experts,
        w13_layout="w13",
        source_tile_m=source_tile_m,
        per_expert_a2=True,
        fast_math=True,
        device_ordinal=0,
    )
    full_pool = slabs
    full_map = torch.arange(num_experts, dtype=torch.int32, device=device)
    out_graph = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
    misses_before = compile_cache_info()["compile_misses"]
    with kernel_resolution_guard("nvfp4_prefill_direct_pool graph replay"):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            torch.ops.b12x.nvfp4_prefill_direct_pool_prepare(
                x,
                topk_ids,
                topk_weights,
                a1_gs,
                scratch,
                expert_tile_base,
                out_graph,
                num_experts,
                intermediate_size,
                source_tile_m,
                True,
                True,
            )
            torch.ops.b12x.nvfp4_prefill_direct_pool_wave(
                full_pool,
                expert_tile_base,
                full_map,
                flag_one,
                w1_alpha,
                a2_gs,
                w2_alpha,
                scratch,
                out_graph,
                m,
                hidden_size,
                intermediate_size,
                top_k,
                num_experts,
                slab_bytes,
                off_w1,
                off_w2,
                off_w1s,
                off_w2s,
                "w13",
                source_tile_m,
                1.0e38,
                False,
                True,
            )
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize()
    assert compile_cache_info()["compile_misses"] == misses_before
    assert _cos(out_graph, out_mat) >= 0.99999
    del graph

    # Verify num_valid_tokens masks trailing rows even when topk_ids is unmasked.
    live_n = 73
    nv_tensor = torch.tensor([live_n], dtype=torch.int32, device=device)
    out_nv = torch.full((m, hidden_size), 9.0, dtype=torch.bfloat16, device=device)
    torch.ops.b12x.nvfp4_prefill_direct_pool_prepare(
        x,
        topk_ids,
        topk_weights,
        a1_gs,
        scratch,
        expert_tile_base,
        out_nv,
        num_experts,
        intermediate_size,
        source_tile_m,
        True,
        True,
        nv_tensor,
    )
    torch.ops.b12x.nvfp4_prefill_direct_pool_wave(
        full_pool,
        expert_tile_base,
        full_map,
        flag_one,
        w1_alpha,
        a2_gs,
        w2_alpha,
        scratch,
        out_nv,
        m,
        hidden_size,
        intermediate_size,
        top_k,
        num_experts,
        slab_bytes,
        off_w1,
        off_w2,
        off_w1s,
        off_w2s,
        "w13",
        source_tile_m,
        1.0e38,
        False,
        True,
    )
    torch.cuda.synchronize()
    assert _cos(out_nv[:live_n], out_mat[:live_n]) >= 0.99999
    assert float(out_nv[live_n:].abs().max().item()) == 0.0
