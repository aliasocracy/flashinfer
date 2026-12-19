# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest
import torch

from b12x import PreparationSession
from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.attention import dsa_indexer
from b12x.attention.dsa_indexer.fp8_prefill_fused import (
    fp8_prefill_fused_scratch_shapes,
    resolve_fp8_prefill_fused_auto,
    run_fp8_prefill_fused,
)
from b12x.attention.dsa_indexer.paged import index_topk_fp8
from b12x.attention.dsa_indexer.reference import paged_decode_logits_reference
from b12x.attention.dsa_indexer.scratch import (
    B12XIndexerPagedScratchCaps,
    plan_indexer_paged_scratch,
)
from b12x.preparation import PreparedCall


def _make_fp8_case(
    *,
    m: int,
    h: int,
    ctx: int,
    page_size: int = 64,
    w_dtype: torch.dtype = torch.float32,
    extra_row_stride: int = 0,
    invalid_last_page: bool = False,
    all_equal: bool = False,
    causal_offset: int | None = None,
    seed: int = 42,
):
    torch.manual_seed(seed)
    device = torch.device("cuda")
    d = 128
    num_pages_seq = (ctx + page_size - 1) // page_size
    num_cache_pages = num_pages_seq + 8
    q_f32 = torch.randn(m, h, d, device=device, dtype=torch.float32) * 0.5
    if all_equal:
        q_f32.fill_(0.5)
    q_fp8 = q_f32.to(torch.float8_e4m3fn)
    weights = (torch.rand(m, h, device=device, dtype=torch.float32) + 0.1).to(w_dtype)
    if all_equal:
        weights.fill_(1.0)
    row_bytes = page_size * (d + 4)
    slab = torch.zeros(
        num_cache_pages, row_bytes + extra_row_stride, device=device, dtype=torch.uint8
    )
    k_cache = slab[:, :row_bytes]
    k_f32 = (
        torch.randn(num_cache_pages, page_size, d, device=device, dtype=torch.float32)
        * 0.5
    )
    if all_equal:
        k_f32.fill_(0.5)
    k_fp8 = k_f32.to(torch.float8_e4m3fn)
    k_scales = (
        torch.rand(num_cache_pages, page_size, device=device, dtype=torch.float32) + 0.2
    )
    if all_equal:
        k_scales.fill_(1.0)
    k_cache[:, : page_size * d].copy_(
        k_fp8.view(torch.uint8).reshape(num_cache_pages, page_size * d)
    )
    k_cache[:, page_size * d :].copy_(
        k_scales.view(torch.uint8).reshape(num_cache_pages, page_size * 4)
    )
    perm = torch.randperm(num_cache_pages, device=device, dtype=torch.int32)[
        :num_pages_seq
    ]
    if invalid_last_page and num_pages_seq >= 2:
        perm[-1] = -1
    page_table = perm.unsqueeze(0).expand(m, num_pages_seq)
    if causal_offset is None:
        seqlens = torch.arange(
            ctx - m + 1, ctx + 1, device=device, dtype=torch.int32
        ).clamp(min=1, max=ctx)
    else:
        seqlens = torch.arange(
            causal_offset + 1, causal_offset + m + 1, device=device, dtype=torch.int32
        ).clamp(min=1, max=ctx)
    return q_fp8, weights, k_cache, page_table, seqlens


def test_auto_selection_gates_strictly_to_measured_sm121_shapes(monkeypatch) -> None:
    monkeypatch.delenv("B12X_FUSED_FP8_PREFILL", raising=False)
    base = dict(
        num_heads=4,
        head_dim=128,
        page_size=64,
        topk=2048,
        max_q_rows=4096,
        max_width_tokens=65536,
        shared_page_table=True,
        compute_capability=(12, 1),
    )
    assert resolve_fp8_prefill_fused_auto(**base) is True
    assert (
        resolve_fp8_prefill_fused_auto(
            **{**base, "max_q_rows": 512, "max_width_tokens": 32768}
        )
        is True
    )

    # Non-SM121 devices and device-agnostic plans retain packed_contiguous default.
    assert (
        resolve_fp8_prefill_fused_auto(**{**base, "compute_capability": (12, 0)})
        is False
    )
    assert (
        resolve_fp8_prefill_fused_auto(**{**base, "compute_capability": (10, 3)})
        is False
    )
    assert (
        resolve_fp8_prefill_fused_auto(**{**base, "compute_capability": None}) is False
    )

    # Short contexts and small query batches retain packed_contiguous default.
    assert (
        resolve_fp8_prefill_fused_auto(**{**base, "max_width_tokens": 24576}) is False
    )
    assert resolve_fp8_prefill_fused_auto(**{**base, "max_width_tokens": 8192}) is False
    assert resolve_fp8_prefill_fused_auto(**{**base, "max_q_rows": 256}) is False

    # Unmeasured head counts, score modes, and env override stay off.
    assert resolve_fp8_prefill_fused_auto(**{**base, "num_heads": 8}) is False
    assert resolve_fp8_prefill_fused_auto(**{**base, "score_mode": "msa"}) is False
    assert (
        resolve_fp8_prefill_fused_auto(**{**base, "shared_page_table": False}) is False
    )
    monkeypatch.setenv("B12X_FUSED_FP8_PREFILL", "0")
    assert resolve_fp8_prefill_fused_auto(**base) is False


def test_scratch_plan_explicit_prefill_fused_reduces_workspace_and_validates() -> None:
    packed = plan_indexer_paged_scratch(
        B12XIndexerPagedScratchCaps(
            device="cpu",
            max_q_rows=4096,
            max_page_table_width=2048,
            topk=2048,
            mode="prefill",
            page_size=64,
            num_q_heads=4,
            shared_page_table=True,
            route="packed_contiguous",
        )
    )
    fused = plan_indexer_paged_scratch(
        B12XIndexerPagedScratchCaps(
            device="cpu",
            max_q_rows=4096,
            max_page_table_width=2048,
            topk=2048,
            mode="prefill",
            page_size=64,
            num_q_heads=4,
            shared_page_table=True,
            route="prefill_fused",
        )
    )
    assert packed.layout.route == "packed_contiguous"
    assert fused.layout.route == "prefill_fused"
    assert packed.layout.nbytes > 700_000_000
    assert fused.layout.nbytes < 30_000_000

    # Device-agnostic auto retains packed_contiguous.
    cpu_auto = plan_indexer_paged_scratch(
        B12XIndexerPagedScratchCaps(
            device="cpu",
            max_q_rows=4096,
            max_page_table_width=2048,
            topk=2048,
            mode="prefill",
            page_size=64,
            num_q_heads=4,
            shared_page_table=True,
            route="auto",
        )
    )
    assert cpu_auto.layout.route == "packed_contiguous"

    # Reject decode / non-shared page tables and unsupported capacities.
    with pytest.raises(ValueError, match="prefill_fused"):
        plan_indexer_paged_scratch(
            B12XIndexerPagedScratchCaps(
                device="cpu",
                max_q_rows=4,
                max_page_table_width=64,
                topk=2048,
                mode="decode",
                page_size=64,
                num_q_heads=4,
                shared_page_table=False,
                route="prefill_fused",
            )
        )
    with pytest.raises(ValueError, match="MXFP4 route must be auto or paged_fused"):
        dsa_indexer.Caps(
            device="cpu",
            num_q_heads=32,
            max_q_rows=16,
            max_page_table_width=64,
            topk=512,
            mode="prefill",
            page_size=64,
            cache_format="mxfp4",
            route="prefill_fused",
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "case",
    [
        dict(name="h4_small", m=33, h=4, ctx=300, topk=128),
        dict(name="h4_4k_topk2048", m=64, h=4, ctx=4096, topk=2048),
        dict(name="m1_single_query", m=1, h=4, ctx=5000, topk=2048),
        dict(name="h8_multihead", m=37, h=8, ctx=4096, topk=512),
        dict(
            name="bf16_weights", m=32, h=4, ctx=3000, topk=512, w_dtype=torch.bfloat16
        ),
        dict(name="strided_cache", m=32, h=4, ctx=3000, topk=512, extra_row_stride=512),
        dict(
            name="invalid_page", m=32, h=4, ctx=3000, topk=512, invalid_last_page=True
        ),
        dict(name="all_equal_ties", m=32, h=4, ctx=3000, topk=512, all_equal=True),
        dict(name="physical_slots", m=32, h=4, ctx=3000, topk=512, physical=True),
        dict(name="no_out_scores", m=32, h=4, ctx=3000, topk=512, write_scores=False),
        dict(name="active_width", m=32, h=4, ctx=4096, topk=512, active_width=1280),
        dict(name="ctx_lt_topk", m=16, h=4, ctx=170, topk=2048, causal_offset=0),
        dict(name="multi_trim_16k", m=64, h=4, ctx=16384, topk=2048),
    ],
    ids=lambda c: c["name"],
)
def test_fp8_prefill_fused_exact_reference_parity(case) -> None:
    m = case["m"]
    h = case["h"]
    ctx = case["ctx"]
    topk = case["topk"]
    w_dtype = case.get("w_dtype", torch.float32)
    extra_row_stride = case.get("extra_row_stride", 0)
    invalid_last_page = case.get("invalid_last_page", False)
    all_equal = case.get("all_equal", False)
    physical = case.get("physical", False)
    write_scores = case.get("write_scores", True)
    active_width = case.get("active_width", None)
    causal_offset = case.get("causal_offset", None)

    q_fp8, weights, k_cache, page_table, seqlens = _make_fp8_case(
        m=m,
        h=h,
        ctx=ctx,
        w_dtype=w_dtype,
        extra_row_stride=extra_row_stride,
        invalid_last_page=invalid_last_page,
        all_equal=all_equal,
        causal_offset=causal_offset,
    )
    device = q_fp8.device
    out_idx = torch.full((m, topk), -999, device=device, dtype=torch.int32)
    out_scores = (
        torch.full((m, topk), float("nan"), device=device, dtype=torch.float32)
        if write_scores
        else None
    )
    carry_shape = fp8_prefill_fused_scratch_shapes(
        max_q_rows=m, num_heads=h, topk=topk, device=device
    )
    carry = torch.full(carry_shape, -1, device=device, dtype=torch.int64)
    aw_t = (
        torch.tensor([active_width], device=device, dtype=torch.int32)
        if active_width is not None
        else None
    )
    run_fp8_prefill_fused(
        q_fp8=q_fp8,
        weights=weights,
        index_k_cache=k_cache,
        real_page_table=page_table,
        seqlens=seqlens,
        carry_pairs=carry,
        out_indices=out_idx,
        out_scores=out_scores,
        active_width=aw_t,
        output_physical_slots=physical,
    )
    torch.cuda.synchronize()

    eff_ctx = min(ctx, active_width) if active_width is not None else ctx
    eff_seqlens = seqlens.clamp(max=eff_ctx)
    ref_logits = paged_decode_logits_reference(
        q_fp8=q_fp8,
        weights=weights.to(torch.float32),
        index_k_cache=k_cache,
        real_page_table=page_table[:1].contiguous(),
        query_row_to_batch=torch.zeros(m, device=device, dtype=torch.int32),
        seqlens_per_query=eff_seqlens,
        page_size=64,
    )
    ref_k = min(topk, ref_logits.shape[1])
    ref_vals, _ = torch.topk(ref_logits, k=ref_k, dim=1, largest=True, sorted=True)

    phys_to_log: dict[int, int] = {}
    if physical:
        pt0 = page_table[0]
        for p_i in range(pt0.shape[0]):
            pid = int(pt0[p_i].item())
            if pid >= 0:
                for off in range(64):
                    phys_to_log[pid * 64 + off] = p_i * 64 + off

    for r in range(m):
        n_valid = int((ref_vals[r] > -1e30).sum().item())
        got_i = out_idx[r]
        assert (got_i[n_valid:] == -1).all()
        if write_scores:
            assert torch.isneginf(out_scores[r, n_valid:]).all()
        got_valid_i = got_i[:n_valid]
        assert (got_valid_i >= 0).all()
        assert got_valid_i.unique().numel() == n_valid
        if physical:
            got_log = torch.tensor(
                [phys_to_log[int(x.item())] for x in got_valid_i],
                device=device,
                dtype=torch.long,
            )
        else:
            got_log = got_valid_i.long()
        got_ref_scores = ref_logits[r, got_log]
        assert (got_ref_scores > -1e30).all()
        got_sorted, _ = torch.sort(got_ref_scores, descending=True)
        exp_sorted = ref_vals[r, :n_valid]
        if n_valid > 0:
            assert (got_sorted - exp_sorted).abs().max().item() <= 1e-3
            if write_scores:
                assert (
                    out_scores[r, :n_valid] - got_ref_scores
                ).abs().max().item() <= 1e-3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("ctx", [32768, 65536])
def test_fp8_prefill_fused_matches_packed_contiguous_long_context(ctx: int) -> None:
    device = torch.device("cuda")
    m, h, topk, page_size = 512, 4, 2048, 64
    num_pages = ctx // page_size
    q_fp8, weights, k_cache, page_table, seqlens = _make_fp8_case(
        m=m, h=h, ctx=ctx, page_size=page_size, seed=123
    )
    out_packed = torch.empty(m, topk, device=device, dtype=torch.int32)
    out_fused = torch.empty(m, topk, device=device, dtype=torch.int32)

    packed_plan = plan_indexer_paged_scratch(
        B12XIndexerPagedScratchCaps(
            device=device,
            max_q_rows=m,
            max_page_table_width=num_pages,
            topk=topk,
            mode="prefill",
            page_size=page_size,
            num_q_heads=h,
            route="packed_contiguous",
            shared_page_table=True,
        )
    )
    fused_plan = plan_indexer_paged_scratch(
        B12XIndexerPagedScratchCaps(
            device=device,
            max_q_rows=m,
            max_page_table_width=num_pages,
            topk=topk,
            mode="prefill",
            page_size=page_size,
            num_q_heads=h,
            route="prefill_fused",
            shared_page_table=True,
        )
    )
    packed_buf = [
        torch.empty(spec.shape, dtype=spec.dtype, device=device)
        for spec in packed_plan.scratch_specs()
    ]
    fused_buf = [
        torch.empty(spec.shape, dtype=spec.dtype, device=device)
        for spec in fused_plan.scratch_specs()
    ]
    packed_binding = packed_plan.bind(
        scratch=packed_buf,
        real_page_table=page_table,
        cache_seqlens_int32=seqlens,
        expected_num_q_heads=h,
        shared_page_table=True,
    )
    fused_binding = fused_plan.bind(
        scratch=fused_buf,
        real_page_table=page_table,
        cache_seqlens_int32=seqlens,
        expected_num_q_heads=h,
        shared_page_table=True,
    )
    index_topk_fp8(
        q_fp8=q_fp8,
        weights=weights,
        index_k_cache=k_cache,
        binding=packed_binding,
        out_indices=out_packed,
    )
    index_topk_fp8(
        q_fp8=q_fp8,
        weights=weights,
        index_k_cache=k_cache,
        binding=fused_binding,
        out_indices=out_fused,
    )
    torch.cuda.synchronize()

    for r in range(0, m, 32):
        s_packed = set(out_packed[r].tolist())
        s_fused = set(out_fused[r].tolist())
        assert len(s_fused) == topk
        assert len(s_packed & s_fused) / topk >= 0.999


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fp8_prefill_fused_preparation_session_and_cudagraph_replay() -> None:
    device = torch.device("cuda")
    m, h, d, topk, page_size = 512, 4, 128, 2048, 64
    max_pages = 512
    q_fp8, weights, k_cache, page_table, seqlens = _make_fp8_case(
        m=m, h=h, ctx=max_pages * page_size, page_size=page_size, seed=77
    )
    perm_storage = page_table[0].clone()
    page_table = perm_storage.unsqueeze(0).expand(m, max_pages)
    seqlens.copy_(torch.arange(4096 - m + 1, 4097, device=device, dtype=torch.int32))
    active_width = torch.tensor([4096], device=device, dtype=torch.int32)
    out_idx = torch.empty(m, topk, device=device, dtype=torch.int32)

    caps = dsa_indexer.Caps(
        device=device,
        num_q_heads=h,
        max_q_rows=m,
        max_page_table_width=max_pages,
        topk=topk,
        mode="prefill",
        page_size=page_size,
        cache_format="fp8",
        route="prefill_fused",
    )
    inv = dsa_indexer.invocation_from_tensors(
        caps,
        q_fp8=q_fp8,
        query_weights=weights,
        index_k_cache=k_cache,
        page_table=page_table,
        cache_lengths=seqlens,
        active_width=active_width,
        output_indices=out_idx,
        output_scores=None,
    )
    plan = dsa_indexer.plan(caps, invocation=inv)
    holder: dict[str, object] = {}

    def _prep(state):
        holder["state"] = state
        return PreparedCall(run=lambda: None, owners=(state,))

    with PreparationSession(
        device=device, autotune=False, compile_workers=1
    ) as session:
        session.prepare([plan.request(name="fp8_prefill_fused", prepare_call=_prep)])

    state = holder["state"]
    assert state.layout.layout.route == "prefill_fused"
    assert "prefill_fused" in state.launchers
    scratch_buf = torch.empty(
        state.layout.layout.nbytes, dtype=torch.uint8, device=device
    )
    binding = state.bind(
        scratch=scratch_buf,
        real_page_table=page_table,
        cache_seqlens_int32=seqlens,
        active_width=active_width,
        expected_num_q_heads=h,
        shared_page_table=True,
        _initialize=False,
    )

    with kernel_resolution_guard("frozen"):
        state.run(
            binding,
            q_fp8=q_fp8,
            query_weights=weights,
            index_k_cache=k_cache,
            output_indices=out_idx,
        )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with kernel_resolution_guard("frozen"), torch.cuda.graph(graph):
        state.run(
            binding,
            q_fp8=q_fp8,
            query_weights=weights,
            index_k_cache=k_cache,
            output_indices=out_idx,
        )
    torch.cuda.synchronize()

    def _verify_sample(sample_rows: list[int]) -> None:
        eff_sl = seqlens.clamp(max=int(active_width.item()))
        ref = paged_decode_logits_reference(
            q_fp8=q_fp8[sample_rows],
            weights=weights[sample_rows],
            index_k_cache=k_cache,
            real_page_table=page_table[:1].contiguous(),
            query_row_to_batch=torch.zeros(
                len(sample_rows), device=device, dtype=torch.int32
            ),
            seqlens_per_query=eff_sl[sample_rows],
            page_size=page_size,
        )
        ref_v, _ = torch.topk(ref, k=topk, dim=1, largest=True, sorted=True)
        for i, r in enumerate(sample_rows):
            got = out_idx[r]
            assert got.unique().numel() == topk
            got_s, _ = torch.sort(ref[i, got.long()], descending=True)
            assert (got_s - ref_v[i]).abs().max().item() <= 1e-3

    # Replay 1 with poisoned scratch.
    out_idx.fill_(-999)
    scratch_buf.fill_(0xFF)
    with kernel_resolution_guard("frozen"):
        graph.replay()
    torch.cuda.synchronize()
    _verify_sample([0, 17, 255, 511])

    # Replay 2 with live-mutated inputs and expanded active_width.
    q_fp8.copy_((torch.randn(m, h, d, device=device) * 0.7).to(torch.float8_e4m3fn))
    weights.copy_(torch.rand(m, h, device=device, dtype=torch.float32) + 0.5)
    perm_storage.copy_(
        torch.randperm(k_cache.shape[0], device=device, dtype=torch.int32)[:max_pages]
    )
    seqlens.copy_(torch.arange(9000 - m + 1, 9001, device=device, dtype=torch.int32))
    active_width.fill_(8192)
    out_idx.fill_(-999)
    with kernel_resolution_guard("frozen"):
        graph.replay()
    torch.cuda.synchronize()
    _verify_sample([0, 31, 300, 511])
