"""Regression tests for loading compiled Triton programs during materialization."""

from __future__ import annotations

import torch

from b12x.attention import sparse_mla
from b12x.norm import hyperconnection as hc
from b12x.preparation import PreparationSession, PreparedCall

from ..conftest import require_b12x


def test_hyperconnection_grouped_rmsnorm_frozen_capture_without_prime():
    device = require_b12x()
    rows, streams, width = 8, 4, 2560
    state = torch.randn((rows, streams * width), dtype=torch.bfloat16, device=device)
    weight = torch.randn((streams * width,), dtype=torch.bfloat16, device=device)
    normalized = torch.empty((rows, streams * width), dtype=torch.bfloat16, device=device)
    bottleneck = torch.empty((rows, 320), dtype=torch.bfloat16, device=device)
    block_input = torch.empty((rows, width), dtype=torch.bfloat16, device=device)
    plan = hc.plan(
        hc.Caps(device=device, max_tokens=rows, hidden_size=width, streams=streams),
        invocation={
            "operation": "grouped_rmsnorm",
            "eps": 1e-6,
            "zero_centered": True,
        },
    )
    with PreparationSession(
        device=device, autotune=False, prime=False, compile_workers=1
    ) as session:
        def prepare(_state):
            binding = hc.bind(
                plan,
                normalized=normalized,
                bottleneck=bottleneck,
                block_input=block_input,
                tokens=rows,
            )
            return PreparedCall(
                run=lambda: hc.run_grouped_rmsnorm(
                    state, weight, eps=1e-6, binding=binding, zero_centered=True
                )
            )

        with session.prepare(
            (plan.request(name="hc_grouped_rmsnorm", prepare_call=prepare),)
        ):
            session.freeze()
            binding = hc.bind(
                plan,
                normalized=normalized,
                bottleneck=bottleneck,
                block_input=block_input,
                tokens=rows,
            )
            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph):
                    hc.run_grouped_rmsnorm(
                        state, weight, eps=1e-6, binding=binding, zero_centered=True
                    )
                graph.replay()
                torch.cuda.synchronize(device)
            finally:
                graph.reset()
    assert torch.isfinite(normalized).all()


def test_hyperconnection_gate_mean_frozen_capture_without_prime():
    device = require_b12x()
    rows, streams, width = 8, 4, 2560
    normalized = torch.randn((rows, streams * width), dtype=torch.bfloat16, device=device)
    gate_logits = torch.randn((rows, streams * width), dtype=torch.bfloat16, device=device)
    bottleneck = torch.empty((rows, 320), dtype=torch.bfloat16, device=device)
    block_input = torch.empty((rows, width), dtype=torch.bfloat16, device=device)
    plan = hc.plan(
        hc.Caps(device=device, max_tokens=rows, hidden_size=width, streams=streams),
        invocation={"operation": "gate_mean"},
    )
    with PreparationSession(
        device=device, autotune=False, prime=False, compile_workers=1
    ) as session:
        def prepare(_state):
            binding = hc.bind(
                plan,
                normalized=normalized,
                bottleneck=bottleneck,
                block_input=block_input,
                tokens=rows,
            )
            return PreparedCall(
                run=lambda: hc.run_gate_mean(normalized, gate_logits, binding=binding)
            )

        with session.prepare(
            (plan.request(name="hc_gate_mean", prepare_call=prepare),)
        ):
            session.freeze()
            binding = hc.bind(
                plan,
                normalized=normalized,
                bottleneck=bottleneck,
                block_input=block_input,
                tokens=rows,
            )
            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph):
                    hc.run_gate_mean(normalized, gate_logits, binding=binding)
                graph.replay()
                torch.cuda.synchronize(device)
            finally:
                graph.reset()
    assert torch.isfinite(block_input).all()


def test_pooled_selection_frozen_capture_without_prime():
    device = require_b12x()
    rows, page_size, pool_size, pool_topk = 4, 64, 4, 512
    num_cache_blocks, max_pt_width = 64, 64
    out_width = pool_topk * pool_size + pool_size - 1
    pool_indices = (
        torch.arange(pool_topk, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .expand(rows, -1)
        .contiguous()
    )
    positions = torch.full(
        (rows,), pool_topk * pool_size, dtype=torch.int64, device=device
    )
    request_ids = torch.arange(rows, dtype=torch.int32, device=device)
    block_table = (
        torch.arange(max_pt_width, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .expand(rows, -1)
        .contiguous()
    )
    output = torch.empty((rows, out_width), dtype=torch.int32, device=device)
    active_counts = torch.empty((rows,), dtype=torch.int32, device=device)
    plan = sparse_mla.plan_pooled_selection(
        device=device,
        max_rows=rows,
        page_size=page_size,
        max_page_table_width=max_pt_width,
        num_cache_blocks=num_cache_blocks,
        pool_size=pool_size,
        pool_topk=pool_topk,
    )
    with PreparationSession(
        device=device, autotune=False, prime=False, compile_workers=1
    ) as session:
        captured = {}

        def prepare(state):
            captured["run"] = lambda: sparse_mla.expand_pooled_topk_to_physical_slots(
                pool_indices,
                positions,
                request_ids,
                block_table,
                output,
                active_counts,
                pool_size=pool_size,
                block_size=page_size,
                block_stride_rows=page_size,
                num_cache_blocks=num_cache_blocks,
                plan=plan,
            )
            return PreparedCall(run=captured["run"])

        with session.prepare((plan.request(name="pooled_sel", prepare_call=prepare),)):
            session.freeze()
            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph):
                    captured["run"]()
                graph.replay()
                torch.cuda.synchronize(device)
            finally:
                graph.reset()
    assert (active_counts > 0).all()
