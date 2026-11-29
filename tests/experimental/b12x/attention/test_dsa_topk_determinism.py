"""Deterministic canonical tie-breaking tests for DS4.1 MXFP4 and FP8 DSA indexers.

Verifies that every top-k selection path (MXFP4 MultiQuery dense/hierarchical,
HierarchicalFusedMXFP4, DSAFusedIndexerKernel MXFP4 & FP8 across single-CTA,
cooperative, one-pass, serial, and multi-partition modes, and tiled_topk /
row_topk buffered & overflow paths) produces 20/20 bit-exact identical outputs
matching canonical ``(score desc, logical_index asc)`` order while preserving
Layer-20 newest-block priority semantics.
"""

from __future__ import annotations

import pytest
import torch

from b12x.attention import dsa_indexer as api
from b12x.attention.dsa_indexer import mxfp4 as mxfp4_mod
from b12x.attention.dsa_indexer._mxfp4_tuning import FusedMXFP4Config
from b12x.attention.dsa_indexer._tuning import DsaIndexerConfig
from b12x.attention.dsa_indexer.fused_indexer import (
    fused_indexer_scratch_capacity,
    run_fused_indexer_mla,
    run_fused_paged_indexer,
)
from b12x.attention.dsa_indexer.tiled_topk import run_row_topk, run_tiled_topk
from b12x.preparation import PreparationSession, PreparedCall

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((12, 0), (12, 1)),
    reason="DSA top-k determinism tests require SM120 or SM121",
)

_E2M1_MAG = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float64)


def _decode_mxfp4(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    packed_cpu = packed.cpu()
    scales_cpu = scales.cpu()
    codes = torch.stack((packed_cpu & 15, packed_cpu >> 4), dim=-1).flatten(-2)
    mag = _E2M1_MAG[(codes & 7).long()]
    sign = torch.where((codes & 8) == 0, 1.0, -1.0)
    exp = (scales_cpu.to(torch.int32) - 127).repeat_interleave(32, dim=-1)
    return torch.ldexp(mag * sign, exp)


def _reference_mxfp4_scores(
    q_mxfp4: torch.Tensor,
    q_scales: torch.Tensor,
    query_weights: torch.Tensor,
    pool: torch.Tensor,
    page_table: torch.Tensor,
    cache_lengths: torch.Tensor,
    active_width: int,
    page_size: int,
    width: int,
) -> torch.Tensor:
    """Bit-exact CPU reference for MXFP4 BF16 token scores."""
    rows, heads, _ = q_mxfp4.shape
    pool_cpu = pool.cpu()
    pool_pages = pool_cpu.shape[0]
    k_packed = pool_cpu[:, : page_size * 64].view(pool_pages, page_size, 64)
    k_scales = pool_cpu[:, page_size * 64 : page_size * 68].view(
        pool_pages, page_size, 4
    )
    q_f = _decode_mxfp4(q_mxfp4, q_scales)
    k_f = _decode_mxfp4(k_packed, k_scales)
    w_bf = query_weights.cpu().to(torch.bfloat16)
    pt = page_table.cpu()
    lens = cache_lengths.cpu()
    out = torch.full((rows, width), float("-inf"), dtype=torch.float32)
    for r in range(rows):
        ext = min(int(lens[r].item()), int(active_width), width)
        if ext <= 0:
            continue
        pos = torch.arange(ext, dtype=torch.int64)
        pcol = pos // page_size
        tok = pos % page_size
        pid = pt[r, pcol].long()
        kv = k_f[pid, tok]
        dots = (kv @ q_f[r].T).to(torch.float32)
        dots_bf = torch.clamp_min(dots.to(torch.bfloat16), 0.0)
        prods_bf = (dots_bf * w_bf[r].unsqueeze(0)).to(torch.float32)
        total = torch.zeros(ext, dtype=torch.float32)
        for h in range(heads):
            total = total + prods_bf[:, h]
        out[r, :ext] = total.to(torch.bfloat16).to(torch.float32)
    return out


def _canonical_topk_ascending(scores: torch.Tensor, topk: int) -> torch.Tensor:
    """Reference canonical top-k (score desc, index asc), sorted ascending by index."""
    rows, width = scores.shape
    k = min(topk, width)
    out = torch.full((rows, topk), -1, dtype=torch.int32)
    for r in range(rows):
        row = scores[r]
        valid = torch.nonzero(torch.isfinite(row) | (row > 0), as_tuple=False).flatten()
        n = min(k, int(valid.numel()))
        if n == 0:
            continue
        # Stable argsort on -score breaks exact ties by smallest index.
        order = torch.argsort(-row[valid], stable=True)[:n]
        chosen = valid[order].sort().values.to(torch.int32)
        out[r, :n] = chosen
    return out


def _canonical_hier_candidates(
    token_scores: torch.Tensor,
    cache_lengths: torch.Tensor,
    active_width: int,
    block_topk: int = 2048,
) -> torch.Tensor:
    """Reference Layer-20 block top-2048 (max-pool-8, newest-block priority, canonical ties)."""
    rows, width = token_scores.shape
    out = torch.full((rows, block_topk * 8), -1, dtype=torch.int32)
    for r in range(rows):
        vis = min(int(cache_lengths[r].item()), int(active_width), width)
        num_blocks = (vis + 7) // 8
        if num_blocks <= 0:
            continue
        padded_len = num_blocks * 8
        row_s = torch.full((padded_len,), float("-inf"), dtype=torch.float32)
        row_s[:vis] = token_scores[r, :vis]
        blk_scores = row_s.view(num_blocks, 8).max(dim=1).values
        newest = (int(cache_lengths[r].item()) - 1) // 8
        if 0 <= newest < num_blocks:
            blk_scores = blk_scores.clone()
            blk_scores[newest] = float("inf")
        n_blk = min(block_topk, num_blocks)
        order = torch.argsort(-blk_scores, stable=True)[:n_blk]
        chosen_blks = order.sort().values
        toks = (chosen_blks.unsqueeze(1) * 8 + torch.arange(8)).reshape(-1)
        toks = torch.where(toks < vis, toks, torch.full_like(toks, -1))
        out[r, : toks.numel()] = toks.to(torch.int32)
    return out


def _make_mxfp4_equal(rows: int, width: int, *, heads: int = 32, page_size: int = 64):
    device = torch.device("cuda")
    pages = (width + page_size - 1) // page_size
    page_bytes = api.index_mxfp4_page_bytes(page_size)
    q_mxfp4 = torch.full((rows, heads, 64), 0x22, dtype=torch.uint8, device=device)
    q_scales = torch.full((rows, heads, 4), 127, dtype=torch.uint8, device=device)
    query_weights = torch.ones((rows, heads), dtype=torch.bfloat16, device=device)
    pool = torch.full((pages, page_bytes), 0x22, dtype=torch.uint8, device=device)
    pool[:, page_size * 64 : page_size * 68] = 127
    pt = (
        torch.arange(pages, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .expand(rows, -1)
        .contiguous()
    )
    cl = torch.full((rows,), width, dtype=torch.int32, device=device)
    aw = torch.tensor([width], dtype=torch.int32, device=device)
    return q_mxfp4, q_scales, query_weights, pool, pt, cl, aw


def _make_mxfp4_partial_ties(
    rows: int,
    width: int,
    *,
    strict_winner_positions: list[int],
    tied_positions: list[int],
    heads: int = 32,
    page_size: int = 64,
    zero_positions: list[int] | None = None,
):
    """Construct MXFP4 inputs with exact score tiers: strict > tied > low."""
    device = torch.device("cuda")
    pages = (width + page_size - 1) // page_size
    page_bytes = api.index_mxfp4_page_bytes(page_size)
    q_mxfp4 = torch.full((rows, heads, 64), 0x22, dtype=torch.uint8, device=device)
    q_scales = torch.full((rows, heads, 4), 127, dtype=torch.uint8, device=device)
    query_weights = torch.ones((rows, heads), dtype=torch.bfloat16, device=device)
    # Default low tier: scale 125 (0.25x)
    pool = torch.full((pages, page_bytes), 0x22, dtype=torch.uint8, device=device)
    k_scales = pool[:, page_size * 64 : page_size * 68].view(pages, page_size, 4)
    k_scales.fill_(125)
    # Tied cutoff tier: scale 127 (1.0x)
    if tied_positions:
        tp = torch.tensor(tied_positions, dtype=torch.long, device=device)
        k_scales[tp // page_size, tp % page_size, :] = 127
    # Strict winners: scale 129 (4.0x)
    if strict_winner_positions:
        sp = torch.tensor(strict_winner_positions, dtype=torch.long, device=device)
        k_scales[sp // page_size, sp % page_size, :] = 129
    # Optional lowest tier (zero score)
    if zero_positions:
        zp = torch.tensor(zero_positions, dtype=torch.long, device=device)
        k_data = pool[:, : page_size * 64].view(pages, page_size, 64)
        k_data[zp // page_size, zp % page_size, :] = 0
    pt = (
        torch.arange(pages, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .expand(rows, -1)
        .contiguous()
    )
    cl = torch.full((rows,), width, dtype=torch.int32, device=device)
    aw = torch.tensor([width], dtype=torch.int32, device=device)
    return q_mxfp4, q_scales, query_weights, pool, pt, cl, aw


def _make_mxfp4_realistic(
    rows: int, width: int, *, heads: int = 32, page_size: int = 64, seed: int = 42
):
    device = torch.device("cuda")
    pages = (width + page_size - 1) // page_size
    page_bytes = api.index_mxfp4_page_bytes(page_size)
    gen = torch.Generator(device=device).manual_seed(seed)
    q_bf16 = torch.randn(
        (rows, heads, 128), dtype=torch.bfloat16, device=device, generator=gen
    )
    k_bf16 = torch.randn(
        (pages * page_size, 128), dtype=torch.bfloat16, device=device, generator=gen
    )
    query_weights = (
        torch.randn((rows, heads), dtype=torch.float32, device=device, generator=gen)
        .abs()
        .mul_(0.25)
        .bfloat16()
    )
    q_mxfp4 = torch.empty((rows, heads, 64), dtype=torch.uint8, device=device)
    q_scales = torch.empty((rows, heads, 4), dtype=torch.uint8, device=device)
    pool = torch.empty((pages, page_bytes), dtype=torch.uint8, device=device)
    mxfp4_mod._launch(
        "quantize",
        (False, 64),
        (q_bf16, q_mxfp4, q_scales, q_bf16),
        (rows * heads, 0, 0),
    )
    slots = torch.arange(pages * page_size, dtype=torch.int64, device=device)
    mxfp4_mod._launch(
        "quantize",
        (True, page_size),
        (k_bf16, pool, pool, slots),
        (pages * page_size, pages, pool.stride(0)),
    )
    torch.cuda.synchronize()
    pt = (
        torch.arange(pages, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .expand(rows, -1)
        .contiguous()
    )
    cl = torch.full((rows,), width, dtype=torch.int32, device=device)
    aw = torch.tensor([width], dtype=torch.int32, device=device)
    return q_mxfp4, q_scales, query_weights, pool, pt, cl, aw


def _prepare_mxfp4_plan(
    inputs,
    *,
    width: int,
    page_size: int = 64,
    hierarchical: bool = False,
    override: DsaIndexerConfig | None = None,
):
    q_mxfp4, q_scales, query_weights, pool, pt, cl, aw = inputs
    rows, heads = int(q_mxfp4.shape[0]), int(q_mxfp4.shape[1])
    pages = int(pt.shape[1])
    device = q_mxfp4.device
    out_i = torch.empty((rows, 512), dtype=torch.int32, device=device)
    out_s = torch.empty((rows, 512), dtype=torch.float32, device=device)
    cand_out = (
        torch.empty((rows, 2048 * 8), dtype=torch.int32, device=device)
        if hierarchical
        else None
    )
    cand_len = (
        torch.empty((rows,), dtype=torch.int32, device=device) if hierarchical else None
    )
    caps = api.Caps(
        device=device,
        max_q_rows=rows,
        num_q_heads=heads,
        topk=512,
        max_page_table_width=pages,
        page_size=page_size,
        cache_format="mxfp4",
        mode="decode",
        candidate_topk_blocks=2048 if hierarchical else 0,
    )
    args = dict(
        q_mxfp4=q_mxfp4,
        q_scales=q_scales,
        query_weights=query_weights,
        index_k_cache=pool,
        page_table=pt,
        cache_lengths=cl,
        active_width=aw,
        output_indices=out_i,
        output_scores=out_s,
        candidate_output=cand_out,
        candidate_output_lengths=cand_len,
    )
    with PreparationSession(
        device=device, autotune=False, compile_workers=1
    ) as session:
        plan = api.plan(
            caps,
            invocation=api.invocation_from_tensors(caps, **args),
            override=override,
        )
        retained = []

        def _prep(state):
            (spec,) = state.layout.scratch_specs()
            scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
            binding = state.bind(scratch=scratch, **args)
            retained.append((state, binding, scratch))
            return PreparedCall(
                run=lambda: state.run(binding), owners=(binding, scratch)
            )

        session.prepare((plan.request(name="det", prepare_call=_prep),))
        state, binding, scratch = retained[0]
        session.freeze()
    return state, binding, scratch, args


def _assert_20_runs_identical(run_fn, read_fn, *, expected=None, n_runs: int = 20):
    run_fn()
    torch.cuda.synchronize()
    first = [t.clone().cpu() for t in read_fn()]
    if expected is not None:
        for idx, (got, exp) in enumerate(zip(first, expected, strict=True)):
            assert torch.equal(got, exp), (
                f"output[{idx}] does not match canonical reference: "
                f"first mismatch at {torch.nonzero(got != exp, as_tuple=False)[:5].tolist()}"
            )
    for run in range(1, n_runs):
        run_fn()
        torch.cuda.synchronize()
        cur = [t.clone().cpu() for t in read_fn()]
        for idx, (a, b) in enumerate(zip(first, cur, strict=True)):
            assert torch.equal(a, b), f"nondeterminism on run {run}, output[{idx}]"
    return first


# ---------------------------------------------------------------------------
# 1. DS4.1 MXFP4 MultiQuery dense & hierarchical
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("hierarchical", [False, True])
def test_mxfp4_multiquery_all_equal_canonical(hierarchical):
    rows, width = 8, 32768
    inputs = _make_mxfp4_equal(rows, width)
    state, binding, _, args = _prepare_mxfp4_plan(
        inputs, width=width, hierarchical=hierarchical
    )
    exp_tok = (
        torch.arange(512, dtype=torch.int32).unsqueeze(0).expand(rows, -1).contiguous()
    )
    if hierarchical:
        newest_blk = width // 8 - 1
        blks = torch.tensor(list(range(2047)) + [newest_blk], dtype=torch.int32)
        exp_cand = (
            (blks.unsqueeze(1) * 8 + torch.arange(8, dtype=torch.int32))
            .reshape(-1)
            .unsqueeze(0)
            .expand(rows, -1)
            .contiguous()
        )
        _assert_20_runs_identical(
            lambda: state.run(binding),
            lambda: [args["output_indices"], args["candidate_output"]],
            expected=[exp_tok, exp_cand],
        )
    else:
        _assert_20_runs_identical(
            lambda: state.run(binding),
            lambda: [args["output_indices"]],
            expected=[exp_tok],
        )


@pytest.mark.parametrize("tie_regime", ["small_ties", "large_ties"])
def test_mxfp4_multiquery_partial_boundary_ties_canonical(tie_regime):
    rows, width = 8, 16384
    if tie_regime == "small_ties":
        # 300 strict winners placed at high indices + 400 tied scattered across partitions
        strict_pos = list(range(width - 300, width))
        tied_pos = list(range(17, 17 + 400 * 31, 31))
    else:
        # 200 strict winners + 1200 tied (> 512, triggers 4-round ID radix!)
        strict_pos = list(range(width - 200, width))
        tied_pos = list(range(5, 5 + 1200 * 11, 11))
    inputs = _make_mxfp4_partial_ties(
        rows, width, strict_winner_positions=strict_pos, tied_positions=tied_pos
    )
    ref_scores = _reference_mxfp4_scores(*inputs[:6], width, 64, width)
    exp_tok = _canonical_topk_ascending(ref_scores, 512)
    state, binding, _, args = _prepare_mxfp4_plan(
        inputs, width=width, hierarchical=False
    )
    _assert_20_runs_identical(
        lambda: state.run(binding),
        lambda: [args["output_indices"]],
        expected=[exp_tok],
    )


def test_mxfp4_multiquery_hierarchical_priority_newest_preserved_with_ties():
    """Newest block has score 0 while all other blocks tie; newest must still be kept."""
    rows, width = 4, 24576  # 3072 blocks (> 2048)
    newest_toks = list(range(width - 8, width))
    # Give 500 blocks strict high score, remaining blocks tied, newest block zero score.
    strict_pos = [b * 8 for b in range(2500, 3000)]
    tied_pos = [b * 8 for b in range(0, 2500)]
    inputs = _make_mxfp4_partial_ties(
        rows,
        width,
        strict_winner_positions=strict_pos,
        tied_positions=tied_pos,
        zero_positions=newest_toks,
    )
    ref_scores = _reference_mxfp4_scores(*inputs[:6], width, 64, width)
    exp_tok = _canonical_topk_ascending(ref_scores, 512)
    exp_cand = _canonical_hier_candidates(ref_scores, inputs[5].cpu(), width)
    state, binding, _, args = _prepare_mxfp4_plan(
        inputs, width=width, hierarchical=True
    )
    _assert_20_runs_identical(
        lambda: state.run(binding),
        lambda: [args["output_indices"], args["candidate_output"]],
        expected=[exp_tok, exp_cand],
    )


@pytest.mark.parametrize("width", [2048, 8192, 32768, 65536])
@pytest.mark.parametrize("hierarchical", [False, True])
def test_mxfp4_multiquery_realistic_gaussian_canonical(width, hierarchical):
    rows = 4
    inputs = _make_mxfp4_realistic(rows, width, seed=1000 + width)
    ref_scores = _reference_mxfp4_scores(*inputs[:6], width, 64, width)
    exp_tok = _canonical_topk_ascending(ref_scores, 512)
    state, binding, _, args = _prepare_mxfp4_plan(
        inputs, width=width, hierarchical=hierarchical
    )
    if hierarchical:
        exp_cand = _canonical_hier_candidates(ref_scores, inputs[5].cpu(), width)
        _assert_20_runs_identical(
            lambda: state.run(binding),
            lambda: [args["output_indices"], args["candidate_output"]],
            expected=[exp_tok, exp_cand],
        )
    else:
        _assert_20_runs_identical(
            lambda: state.run(binding),
            lambda: [args["output_indices"]],
            expected=[exp_tok],
        )


# ---------------------------------------------------------------------------
# 2. DS4.1 MXFP4 HierarchicalFusedMXFP4 (B=1)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mode", ["all_equal", "partial_small", "partial_large", "realistic"]
)
def test_mxfp4_hierarchical_fused_single_row_canonical(mode):
    width = 32768
    if mode == "all_equal":
        inputs = _make_mxfp4_equal(1, width)
    elif mode == "partial_small":
        strict_pos = [b * 8 for b in range(3000, 3500)]
        tied_pos = [b * 8 for b in range(0, 2000)]
        inputs = _make_mxfp4_partial_ties(
            1, width, strict_winner_positions=strict_pos, tied_positions=tied_pos
        )
    elif mode == "partial_large":
        strict_pos = list(range(width - 200, width))
        tied_pos = list(range(0, 20000, 5))
        inputs = _make_mxfp4_partial_ties(
            1, width, strict_winner_positions=strict_pos, tied_positions=tied_pos
        )
    else:
        inputs = _make_mxfp4_realistic(1, width, seed=2026)

    ref_scores = _reference_mxfp4_scores(*inputs[:6], width, 64, width)
    exp_tok = _canonical_topk_ascending(ref_scores, 512)
    exp_cand = _canonical_hier_candidates(ref_scores, inputs[5].cpu(), width)
    state, binding, _, args = _prepare_mxfp4_plan(
        inputs, width=width, hierarchical=True
    )
    _assert_20_runs_identical(
        lambda: state.run(binding),
        lambda: [args["output_indices"], args["candidate_output"]],
        expected=[exp_tok, exp_cand],
    )


# ---------------------------------------------------------------------------
# 3. DS4.1 MXFP4 DSAFusedIndexerKernel (all merge/partition/schedule variants)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cfg_name,fused_merge,mxfp4_cfg",
    [
        ("single_cta", "serial", FusedMXFP4Config(ctas_per_row=1)),
        (
            "coop_8b_contiguous",
            "cooperative",
            FusedMXFP4Config(ctas_per_row=8, tile_schedule="contiguous"),
        ),
        (
            "coop_8b_cyclic",
            "cooperative",
            FusedMXFP4Config(ctas_per_row=8, tile_schedule="cyclic"),
        ),
        (
            "coop_onepass_16b_bitmap",
            "cooperative",
            FusedMXFP4Config(
                ctas_per_row=8,
                mxfp4_merge_bits=16,
                mxfp4_histogram_count_bits=16,
                mxfp4_histogram_bitmap=True,
            ),
        ),
        (
            "coop_onepass_32b",
            "cooperative",
            FusedMXFP4Config(
                ctas_per_row=8,
                mxfp4_merge_bits=16,
                mxfp4_histogram_count_bits=32,
                mxfp4_histogram_bitmap=False,
            ),
        ),
        (
            "coop_512threads",
            "cooperative",
            FusedMXFP4Config(ctas_per_row=8, mxfp4_threads=512, mxfp4_coop_residency=2),
        ),
        ("serial_multi_cta", "serial", FusedMXFP4Config(ctas_per_row=8)),
        (
            "private_4part_shared_compact",
            "serial",
            FusedMXFP4Config(
                ctas_per_row=1,
                mxfp4_partition_count=4,
                mxfp4_score_batch_tiles=2,
                mxfp4_cutoff_strategy="shared_compact",
            ),
        ),
    ],
)
@pytest.mark.parametrize("case", ["all_equal", "small_ties", "large_ties", "realistic"])
def test_mxfp4_fused_indexer_variants_canonical(cfg_name, fused_merge, mxfp4_cfg, case):
    width = 16384
    if case == "all_equal":
        inputs = _make_mxfp4_equal(1, width)
    elif case == "small_ties":
        strict_pos = list(range(width - 400, width))
        tied_pos = list(range(13, 13 + 300 * 37, 37))
        inputs = _make_mxfp4_partial_ties(
            1, width, strict_winner_positions=strict_pos, tied_positions=tied_pos
        )
    elif case == "large_ties":
        strict_pos = list(range(width - 200, width))
        tied_pos = list(range(3, 3 + 1200 * 11, 11))
        inputs = _make_mxfp4_partial_ties(
            1, width, strict_winner_positions=strict_pos, tied_positions=tied_pos
        )
    else:
        inputs = _make_mxfp4_realistic(1, width, seed=3030)

    ref_scores = _reference_mxfp4_scores(*inputs[:6], width, 64, width)
    exp_tok = _canonical_topk_ascending(ref_scores, 512)
    override = DsaIndexerConfig(
        backend="native", fused_merge=fused_merge, mxfp4=mxfp4_cfg
    )
    state, binding, _, args = _prepare_mxfp4_plan(
        inputs, width=width, hierarchical=False, override=override
    )
    _assert_20_runs_identical(
        lambda: state.run(binding),
        lambda: [args["output_indices"]],
        expected=[exp_tok],
    )


@pytest.mark.parametrize("width", [2048, 8192, 32768, 65536])
def test_mxfp4_fused_indexer_realistic_lengths_and_cta_invariance(width):
    """Single-CTA and multi-CTA cooperative produce identical canonical top-512."""
    inputs = _make_mxfp4_realistic(1, width, seed=4000 + width)
    ref_scores = _reference_mxfp4_scores(*inputs[:6], width, 64, width)
    exp_tok = _canonical_topk_ascending(ref_scores, 512)
    multi_ctas = min(16, max(1, width // 512))
    for ctas in (1, multi_ctas):
        override = DsaIndexerConfig(
            backend="native",
            fused_merge="cooperative" if ctas > 1 else "serial",
            mxfp4=FusedMXFP4Config(ctas_per_row=ctas),
        )
        state, binding, _, args = _prepare_mxfp4_plan(
            inputs, width=width, hierarchical=False, override=override
        )
        _assert_20_runs_identical(
            lambda: state.run(binding),
            lambda: [args["output_indices"]],
            expected=[exp_tok],
        )


# ---------------------------------------------------------------------------
# 4. FP8 DSAFusedIndexerKernel (single-CTA, cooperative, serial, MLA, phys slots)
# ---------------------------------------------------------------------------


def _make_fp8_inputs(
    rows: int, n_pages: int, *, pattern: str, permute_pages: bool = False
):
    device = torch.device("cuda")
    seqlen = n_pages * 64
    q_b = torch.full((rows, 32, 128), 0x38, dtype=torch.uint8, device=device)
    w = torch.ones((rows, 32), dtype=torch.float32, device=device)
    k_q = torch.full((n_pages, 64, 128), 0x38, dtype=torch.uint8, device=device)
    if pattern == "all_equal":
        k_s = torch.ones((n_pages, 64), dtype=torch.float32, device=device)
    elif pattern == "small_ties":
        # 1900 strict winners at high positions + 300 tied scattered + rest low
        k_s = torch.full((n_pages * 64,), 0.25, dtype=torch.float32, device=device)
        k_s[seqlen - 1900 :] = 4.0
        tied = torch.arange(7, 7 + 300 * 19, 19, device=device)
        k_s[tied] = 1.0
        k_s = k_s.view(n_pages, 64)
    elif pattern == "large_ties":
        # 500 strict winners at high positions + 4000 tied + rest low
        k_s = torch.full((n_pages * 64,), 0.25, dtype=torch.float32, device=device)
        k_s[seqlen - 500 :] = 4.0
        tied = torch.arange(3, 3 + 4000 * 3, 3, device=device)
        k_s[tied] = 1.0
        k_s = k_s.view(n_pages, 64)
    else:
        raise ValueError(pattern)

    if permute_pages:
        perm = torch.arange(n_pages - 1, -1, -1, dtype=torch.int32, device=device)
        pt = perm.unsqueeze(0).expand(rows, -1).contiguous()
        # Reorder k_s so logical position t keeps the intended tier score.
        k_s_phys = torch.empty_like(k_s)
        k_s_phys[perm.long()] = k_s
        k_s = k_s_phys
    else:
        pt = (
            torch.arange(n_pages, dtype=torch.int32, device=device)
            .unsqueeze(0)
            .expand(rows, -1)
            .contiguous()
        )
    sl = torch.full((rows,), seqlen, dtype=torch.int32, device=device)
    return q_b, w, k_q, k_s, pt, sl


@pytest.mark.parametrize(
    "ctas_per_group,merge_threshold",
    [
        (1, 0),
        (16, 0),  # cooperative merge
        (16, 1 << 30),  # serial relay merge
    ],
)
@pytest.mark.parametrize("pattern", ["all_equal", "small_ties", "large_ties"])
@pytest.mark.parametrize("output_physical_slots", [False, True])
def test_fp8_fused_paged_indexer_canonical(
    ctas_per_group, merge_threshold, pattern, output_physical_slots
):
    device = torch.device("cuda")
    rows, n_pages, topk = 2, 256, 2048
    seqlen = n_pages * 64
    num_sms = torch.cuda.get_device_properties(device).multi_processor_count
    q_b, w, k_q, k_s, pt, sl = _make_fp8_inputs(
        rows, n_pages, pattern=pattern, permute_pages=output_physical_slots
    )
    pcap, swords = fused_indexer_scratch_capacity(rows, topk, num_sms)
    pv = torch.empty(pcap, dtype=torch.float32, device=device)
    pi = torch.empty(pcap, dtype=torch.int32, device=device)
    ms = torch.zeros(swords, dtype=torch.int32, device=device)
    oi = torch.empty((rows, topk), dtype=torch.int32, device=device)
    ov = torch.empty((rows, topk), dtype=torch.float32, device=device)

    # Expected canonical set: exact score is proportional to k_s[page, tok],
    # ties broken by smallest emitted index (logical if !phys else physical slot).
    pt_cpu = pt.cpu()
    ks_cpu = k_s.cpu()
    exp_rows = []
    for r in range(rows):
        logical = torch.arange(seqlen, dtype=torch.int64)
        pid = pt_cpu[r, logical // 64].long()
        tok = logical % 64
        scores = ks_cpu[pid, tok]
        ids = (pid * 64 + tok) if output_physical_slots else logical
        # Sort by (-score, id)
        order = sorted(
            range(seqlen), key=lambda i: (-float(scores[i].item()), int(ids[i].item()))
        )[:topk]
        exp_rows.append(
            torch.tensor(sorted(int(ids[i].item()) for i in order), dtype=torch.int32)
        )
    expected = torch.stack(exp_rows, dim=0)

    def _run():
        run_fused_paged_indexer(
            q_bytes=q_b,
            weights=w,
            k_quant_bytes=k_q,
            k_scales=k_s,
            real_page_table=pt,
            seqlens=sl,
            num_heads=32,
            topk=topk,
            out_indices=oi,
            out_values=ov,
            output_physical_slots=output_physical_slots,
            ctas_per_group=ctas_per_group,
            merge_threshold=merge_threshold,
            pack_values=pv,
            pack_indices=pi,
            merge_state=ms,
            merge_state_preinitialized=True,
        )

    _assert_20_runs_identical(
        _run,
        lambda: [oi.sort(dim=1).values],
        expected=[expected],
    )
    assert int(ms.abs().sum().item()) == 0, "merge_state was not cleanly reset"


def test_fp8_fused_indexer_mla_canonical():
    device = torch.device("cuda")
    rows, seqlen, topk = 2, 8192, 2048
    q_b = torch.full((rows, 32, 128), 0x38, dtype=torch.uint8, device=device)
    w = torch.ones((rows, 32), dtype=torch.float32, device=device)
    k_q = torch.full((seqlen, 128), 0x38, dtype=torch.uint8, device=device)
    k_s = torch.full((seqlen,), 0.25, dtype=torch.float32, device=device)
    k_s[seqlen - 500 :] = 4.0
    k_s[100:4000] = 1.0
    k_start = torch.zeros((rows,), dtype=torch.int32, device=device)
    k_end = torch.full((rows,), seqlen, dtype=torch.int32, device=device)
    oi = torch.empty((rows, topk), dtype=torch.int32, device=device)
    ov = torch.empty((rows, topk), dtype=torch.float32, device=device)
    expected_ids = sorted(
        list(range(seqlen - 500, seqlen)) + list(range(100, 100 + (topk - 500)))
    )
    expected = (
        torch.tensor(expected_ids, dtype=torch.int32)
        .unsqueeze(0)
        .expand(rows, -1)
        .contiguous()
    )

    _assert_20_runs_identical(
        lambda: run_fused_indexer_mla(
            q_bytes=q_b,
            weights=w,
            k_quant_bytes=k_q,
            k_scales=k_s,
            k_start=k_start,
            k_end=k_end,
            num_heads=32,
            topk=topk,
            out_indices=oi,
            out_values=ov,
        ),
        lambda: [oi.sort(dim=1).values],
        expected=[expected],
    )


# ---------------------------------------------------------------------------
# 5. tiled_topk & row_topk (buffered Round 3, overflow fallback, gather, paging)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case",
    [
        "all_equal_overflow",
        "buffered_small_ties",
        "buffered_large_ties",
        "clustered_overflow_partial_ties",
    ],
)
@pytest.mark.parametrize("use_gather", [False, True])
def test_row_topk_determinism_and_gather_table(case, use_gather):
    device = torch.device("cuda")
    rows, width, topk = 4, 16384, 512
    logits = torch.full((rows, width), -10.0, dtype=torch.float32, device=device)
    if case == "all_equal_overflow":
        logits.fill_(1.0)
    elif case == "buffered_small_ties":
        # 400 strict winners + 200 ties at 1.0 (<= 256, buffered Round 3 small-tie path)
        logits[:, -400:] = 2.0
        logits[:, 10 : 10 + 200 * 31 : 31] = 1.0
    elif case == "buffered_large_ties":
        # 200 strict winners + 700 ties at 1.0 (<= 1024 cands, buffered Round 3 radix path)
        logits[:, -200:] = 2.0
        logits[:, 5 : 5 + 700 * 17 : 17] = 1.0
    elif case == "clustered_overflow_partial_ties":
        # 200 strict winners + 3000 ties at 1.0 (> 1024 cands, triggers _exact_overflow_fallback)
        logits[:, -200:] = 2.0
        logits[:, 7 : 7 + 3000 * 5 : 5] = 1.0

    lengths = torch.full((rows,), width, dtype=torch.int32, device=device)
    gather = None
    if use_gather:
        # Reversed canonical IDs so smallest gathered ID != smallest column index!
        gather = (
            torch.arange(width - 1, -1, -1, dtype=torch.int32, device=device)
            .unsqueeze(0)
            .expand(rows, -1)
            .contiguous()
        )

    out_v = torch.empty((rows, topk), dtype=torch.float32, device=device)
    out_i = torch.empty((rows, topk), dtype=torch.int32, device=device)

    # Canonical reference: (score desc, canonical_id asc)
    logits_cpu = logits.cpu()
    exp_rows = []
    for r in range(rows):
        ids = gather[r].cpu() if use_gather else torch.arange(width, dtype=torch.int32)
        order = sorted(
            range(width),
            key=lambda c: (-float(logits_cpu[r, c].item()), int(ids[c].item())),
        )[:topk]
        exp_rows.append(
            torch.tensor(sorted(int(ids[c].item()) for c in order), dtype=torch.int32)
        )
    expected = torch.stack(exp_rows, dim=0)

    _assert_20_runs_identical(
        lambda: run_row_topk(
            row_logits=logits,
            lengths=lengths,
            topk=topk,
            output_values=out_v,
            output_indices=out_i,
            output_gather_table=gather,
        ),
        lambda: [out_i.sort(dim=1).values],
        expected=[expected],
    )


@pytest.mark.parametrize("with_page_table", [False, True])
def test_tiled_topk_multi_chunk_and_logical_tiebreak(with_page_table):
    """Multi-chunk tiled_topk carry fold breaks ties by logical index before paging."""
    device = torch.device("cuda")
    rows = 4
    block_q, block_k = 4, 256
    chunk_tiles = 16  # 4096 tokens per chunk, 2 chunks = 8192 total
    chunk_tokens = chunk_tiles * block_k
    total_tokens = 2 * chunk_tokens
    topk = 512

    # Construct logical scores across both chunks: 200 strict winners in chunk 1,
    # 1500 tied tokens spanning BOTH chunk 0 and chunk 1.
    full_scores = torch.full(
        (rows, total_tokens), -5.0, dtype=torch.float32, device=device
    )
    full_scores[:, total_tokens - 200 :] = 3.0
    tied_cols = torch.arange(11, total_tokens - 200, 5, device=device)[:1500]
    full_scores[:, tied_cols] = 1.0

    # Reversed physical page table to verify tie-breaking uses logical position,
    # NOT physical page ID!
    num_pages = total_tokens // 64
    page_table = (
        torch.arange(num_pages - 1, -1, -1, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .expand(rows, -1)
        .contiguous()
        if with_page_table
        else None
    )

    def _to_tiled(chunk_2d: torch.Tensor) -> torch.Tensor:
        # [rows, chunk_tokens] -> flat [q_tiles * chunk_tiles * block_q * block_k]
        return (
            chunk_2d.view(rows // block_q, block_q, chunk_tiles, block_k)
            .permute(0, 2, 1, 3)
            .contiguous()
            .reshape(-1)
        )

    t0 = _to_tiled(full_scores[:, :chunk_tokens])
    t1 = _to_tiled(full_scores[:, chunk_tokens:])
    lens0 = torch.full((rows,), chunk_tokens, dtype=torch.int32, device=device)
    lens1 = torch.full((rows,), total_tokens, dtype=torch.int32, device=device)
    carry_v = torch.empty((rows, topk), dtype=torch.float32, device=device)
    carry_i = torch.empty((rows, topk), dtype=torch.int32, device=device)
    out_v = torch.empty((rows, topk), dtype=torch.float32, device=device)
    out_i = torch.empty((rows, topk), dtype=torch.int32, device=device)

    # Canonical reference: top-512 by (score desc, logical_index asc), then translate
    # through page_table if with_page_table.
    fs_cpu = full_scores.cpu()
    exp_logical = _canonical_topk_ascending(fs_cpu, topk)
    if with_page_table:
        pt_cpu = page_table.cpu()
        exp_rows = []
        for r in range(rows):
            lg = exp_logical[r].long()
            phys = pt_cpu[r, lg // 64] * 64 + (lg % 64)
            exp_rows.append(phys.sort().values.to(torch.int32))
        expected = torch.stack(exp_rows, dim=0)
    else:
        expected = exp_logical

    def _run():
        run_tiled_topk(
            tile_logits=t0,
            k_start=None,
            lengths=lens0,
            topk=topk,
            block_q=block_q,
            block_k=block_k,
            output_values=carry_v,
            output_indices=carry_i,
            num_k_tiles=chunk_tiles,
            input_index_offset=0,
            input_extent=chunk_tokens,
            output_index_offset=0,
            zero_row_start=True,
            is_first=True,
        )
        run_tiled_topk(
            tile_logits=t1,
            k_start=None,
            lengths=lens1,
            topk=topk,
            block_q=block_q,
            block_k=block_k,
            output_values=out_v,
            output_indices=out_i,
            num_k_tiles=chunk_tiles,
            input_index_offset=chunk_tokens,
            input_extent=chunk_tokens,
            output_index_offset=chunk_tokens,
            zero_row_start=True,
            carry_values=carry_v,
            carry_indices=carry_i,
            is_first=False,
            output_page_table=page_table,
            output_page_size=64,
        )

    _assert_20_runs_identical(
        _run,
        lambda: [out_i.sort(dim=1).values],
        expected=[expected],
    )
