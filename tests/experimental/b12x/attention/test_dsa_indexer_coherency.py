"""Memory-coherency, synchronization, overflow, and sentinel tests for DSA fused indexer.

Covers:
1. L2-coherent cross-CTA loads (``ld.global.cg``) in serial last-CTA relay merges
   (both FP8 and MXFP4) and in MXFP4 cross-CTA output ordering (``_mxfp4_order_output``
   after ``_mxfp4_onepass_merge`` and 2-round cooperative merge).
2. Repeated CUDA-graph scratch-reuse stress with mutating inputs (without resetting L1).
3. Unconditional CTA barrier after deferred-reduce drain (``prev_do != 0``) when
   ``carry_count <= topk_static``.
4. Coarse-bin overflow early-skip and exact fallback in ``_fused_radix_select``.
5. Direct-K unmapped-page ``-1`` sentinel preservation.
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
import pytest
import torch
from cutlass import BFloat16, Float32, Int32, Uint8

from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_global_cg_f32,
    ld_global_cg_i32,
)
from b12x._lib.utils.device import current_cuda_stream
from b12x.attention.dsa_indexer import api
from b12x.attention.dsa_indexer._mxfp4_tuning import FusedMXFP4Config
from b12x.attention.dsa_indexer._tuning import DsaIndexerConfig
from b12x.attention.dsa_indexer.fused_indexer import (
    KV_LAYOUT_PAGED,
    DSAFusedIndexerKernel,
    fused_indexer_scratch_capacity,
    run_fused_paged_indexer,
)
from b12x.attention.dsa_indexer.kernel import _to_kernel_tensor
from b12x.preparation import PreparationSession, PreparedCall

_PS = 64  # compressed-index page size

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for DSA indexer tests"
)


@cute.kernel
def _ld_cg_probe_kernel(
    inp_i: cute.Tensor,
    inp_f: cute.Tensor,
    out_i: cute.Tensor,
    out_f: cute.Tensor,
):
    tx, _, _ = cute.arch.thread_idx()
    out_i[tx] = ld_global_cg_i32(get_ptr_as_int64(inp_i, tx))
    out_f[tx] = ld_global_cg_f32(get_ptr_as_int64(inp_f, tx))


@cute.jit
def _ld_cg_probe(
    inp_i: cute.Tensor,
    inp_f: cute.Tensor,
    out_i: cute.Tensor,
    out_f: cute.Tensor,
):
    _ld_cg_probe_kernel(inp_i, inp_f, out_i, out_f).launch(
        grid=(1, 1, 1), block=(32, 1, 1)
    )


def _golden_fp8_scores(
    q_fp8: torch.Tensor,
    weights: torch.Tensor,
    k_fp8: torch.Tensor,
    k_scales: torch.Tensor,
    page_table: torch.Tensor,
    seqlens: torch.Tensor,
) -> list[torch.Tensor]:
    """Exact per-row FP8 indexer logits matching the fused scorer contract."""
    qf = q_fp8.float()
    kf = k_fp8.float()
    rows = q_fp8.shape[0]
    out = []
    for r in range(rows):
        sl = int(seqlens[r].item())
        if sl <= 0:
            out.append(torch.empty((0,), dtype=torch.float32, device=q_fp8.device))
            continue
        npages = (sl + _PS - 1) // _PS
        pids = page_table[r, :npages].long()
        k_rows = torch.zeros(
            (npages * _PS, 128), dtype=torch.float32, device=q_fp8.device
        )
        s_rows = torch.zeros((npages * _PS,), dtype=torch.float32, device=q_fp8.device)
        valid_mask = torch.zeros((npages * _PS,), dtype=torch.bool, device=q_fp8.device)
        for p in range(npages):
            pid = int(pids[p].item())
            if pid >= 0:
                k_rows[p * _PS : (p + 1) * _PS] = kf[pid]
                s_rows[p * _PS : (p + 1) * _PS] = k_scales[pid]
                valid_mask[p * _PS : (p + 1) * _PS] = True
        k_rows = k_rows[:sl]
        s_rows = s_rows[:sl]
        valid_mask = valid_mask[:sl]
        logits = (
            torch.relu(torch.einsum("hd,td->ht", qf[r], k_rows))
            * weights[r].unsqueeze(1)
        ).sum(0) * s_rows
        logits = torch.where(valid_mask, logits, torch.full_like(logits, float("-inf")))
        out.append(logits)
    return out


def _assert_fp8_topk_matches_golden(
    idx: torch.Tensor,
    val: torch.Tensor,
    golden_rows: list[torch.Tensor],
    topk: int,
    *,
    atol: float = 1e-2,
) -> None:
    for r, logits in enumerate(golden_rows):
        valid_pos = torch.nonzero(torch.isfinite(logits), as_tuple=False).flatten()
        n_valid = int(valid_pos.numel())
        expected_live = min(topk, n_valid)

        row_i = idx[r].cpu()
        row_v = val[r].cpu()
        live_mask = row_i >= 0
        assert int(live_mask.sum().item()) == expected_live, (
            f"row {r}: live count {int(live_mask.sum().item())} != {expected_live}"
        )
        live_i = row_i[live_mask].tolist()
        assert len(set(live_i)) == expected_live, f"row {r}: duplicate indices returned"
        assert all(0 <= x < logits.numel() for x in live_i)

        if expected_live > 0:
            ref_top_v = torch.topk(logits, expected_live, largest=True).values.cpu()
            got_v = row_v[live_mask].sort(descending=True).values
            torch.testing.assert_close(got_v, ref_top_v, atol=atol, rtol=1e-3)
            gathered_ref = logits.cpu()[torch.tensor(live_i, dtype=torch.long)]
            torch.testing.assert_close(
                row_v[live_mask], gathered_ref, atol=atol, rtol=1e-3
            )


def _decode_mxfp4(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    codes = torch.stack((packed & 15, packed >> 4), -1).flatten(-2)
    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)
    scale = (scales.int() << 23).view(torch.float32).repeat_interleave(32, -1)
    return (
        lut[(codes & 7).long()] * torch.where((codes & 8) != 0, -1.0, 1.0) * scale
    ).bfloat16()


def _mxfp4_reference_scores(
    q_mxfp4: torch.Tensor,
    q_scales: torch.Tensor,
    query_weights: torch.Tensor,
    pool: torch.Tensor,
    page_table: torch.Tensor,
    cache_lengths: torch.Tensor,
    active_width: int,
    page_size: int,
) -> torch.Tensor:
    q_f = _decode_mxfp4(q_mxfp4.cpu(), q_scales.cpu()).to(torch.float64)
    w_bf = query_weights.cpu().to(torch.bfloat16)
    pool_pages = pool.shape[0]
    k_packed = pool[:, : page_size * 64].cpu().reshape(pool_pages, page_size, 64)
    k_sc = (
        pool[:, page_size * 64 : page_size * 68].cpu().reshape(pool_pages, page_size, 4)
    )
    k_f = _decode_mxfp4(k_packed, k_sc).to(torch.float64)
    rows, heads = q_f.shape[0], q_f.shape[1]
    width = page_table.shape[1] * page_size
    pt = page_table.cpu()
    lens = cache_lengths.cpu()
    out = torch.full((rows, width), float("-inf"), dtype=torch.float32)
    for r in range(rows):
        vis = min(max(int(lens[r].item()), 0), max(int(active_width), 0), width)
        if vis <= 0:
            continue
        pos = torch.arange(vis, dtype=torch.long)
        pids = pt[r, pos // page_size].long()
        valid = (pids >= 0) & (pids < pool_pages)
        if not valid.any():
            continue
        vpos = pos[valid]
        kv = k_f[pids[valid], vpos % page_size]
        dots = (kv @ q_f[r].T).to(torch.float32)
        dots_bf = torch.clamp_min(dots.to(torch.bfloat16), 0.0)
        prods = (dots_bf * w_bf[r].unsqueeze(0)).to(torch.float32)
        total = torch.zeros((vpos.numel(),), dtype=torch.float32)
        for h in range(heads):
            total = total + prods[:, h]
        out[r, vpos] = total.to(torch.bfloat16).to(torch.float32)
    return out


def _assert_mxfp4_topk512_exact(
    out_i: torch.Tensor, out_v: torch.Tensor, ref_scores: torch.Tensor
) -> None:
    gi = out_i.cpu()
    gv = out_v.cpu()
    for r in range(ref_scores.shape[0]):
        row_ref = ref_scores[r]
        n_valid = int(torch.isfinite(row_ref).sum().item())
        expected_n = min(512, n_valid)
        sel_i = gi[r]
        sel_v = gv[r]
        assert int((sel_i >= 0).sum().item()) == expected_n
        assert torch.all(sel_i[:expected_n] >= 0)
        assert torch.all(sel_i[expected_n:] == -1)
        assert torch.all(torch.isneginf(sel_v[expected_n:]))
        if expected_n > 1:
            assert torch.all(sel_i[1:expected_n] > sel_i[: expected_n - 1])
        if expected_n > 0:
            chosen = sel_i[:expected_n].long()
            torch.testing.assert_close(
                sel_v[:expected_n].view(torch.int32),
                row_ref[chosen].view(torch.int32),
                rtol=0,
                atol=0,
            )
            expected_v = row_ref.topk(expected_n).values.sort(descending=True).values
            got_v = sel_v[:expected_n].sort(descending=True).values
            torch.testing.assert_close(
                got_v.view(torch.int32), expected_v.view(torch.int32), rtol=0, atol=0
            )


def test_ld_global_cg_i32_and_f32_ptx_and_execution(tmp_path) -> None:
    """ld_global_cg_i32 and ld_global_cg_f32 emit .cg PTX loads and load exact values."""
    dev = torch.device("cuda")
    inp_i = torch.tensor(
        [-2147483648, -1, 0, 1, 42, 2147483647] + list(range(26)),
        dtype=torch.int32,
        device=dev,
    )
    inp_f = torch.tensor(
        [float("-inf"), -1.5, -0.0, 0.0, 3.25, float("inf")]
        + [float(x) * 0.25 for x in range(26)],
        dtype=torch.float32,
        device=dev,
    )
    out_i = torch.empty_like(inp_i)
    out_f = torch.empty_like(inp_f)
    args = (
        _to_kernel_tensor(inp_i, Int32, assumed_align=4),
        _to_kernel_tensor(inp_f, Float32, assumed_align=4),
        _to_kernel_tensor(out_i, Int32, assumed_align=4),
        _to_kernel_tensor(out_f, Float32, assumed_align=4),
    )
    compiled = cute.compile(
        _ld_cg_probe, *args, options=f"--keep-ptx --dump-dir={tmp_path}"
    )
    compiled(*args)
    torch.cuda.synchronize(dev)

    assert torch.equal(out_i, inp_i)
    assert torch.equal(out_f.view(torch.int32), inp_f.view(torch.int32))

    ptx = compiled.artifacts.PTX
    assert ptx is not None
    assert "ld.global.cg.s32" in ptx
    assert "ld.global.cg.f32" in ptx


@pytest.mark.parametrize(
    "case",
    [
        "fp8_serial_relay",
        "mxfp4_serial_compact2",
        "mxfp4_coop16_ordered_vec",
        "mxfp4_coop16_ordered_pairs",
        "mxfp4_coop16_ordered_full",
        "mxfp4_coop8_ordered_vec",
    ],
)
def test_fused_indexer_cross_cta_paths_emit_l2_coherent_ptx(
    case: str, tmp_path
) -> None:
    """Verify compiled PTX emits ld.global.cg.s32 and ld.global.cg.f32 on cross-CTA reads."""
    if case.startswith("mxfp4") and torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("MXFP4 fused indexer requires SM120")
    dev = torch.device("cuda")
    stream = current_cuda_stream()

    if case == "fp8_serial_relay":
        rows, heads, topk, npages, ctas = 2, 32, 512, 16, 8
        kernel = DSAFusedIndexerKernel(
            num_heads_static=heads,
            topk=topk,
            kv_layout=KV_LAYOUT_PAGED,
            ctas_per_group=ctas,
            merge_threshold=1 << 30,
            max_seq_capacity=npages * _PS,
        )
        pack_n, state_n = kernel.merge_scratch_elements(rows)
        q = torch.empty((rows, heads, 128), dtype=torch.uint8, device=dev)
        w = torch.empty((rows, heads), dtype=torch.float32, device=dev)
        k = torch.empty((npages, _PS, 128), dtype=torch.uint8, device=dev)
        ks = torch.empty((npages, _PS), dtype=torch.float32, device=dev)
        pt = torch.empty((rows, npages), dtype=torch.int32, device=dev)
        sl = torch.empty((rows,), dtype=torch.int32, device=dev)
        oi = torch.empty((rows, topk), dtype=torch.int32, device=dev)
        ov = torch.empty((rows, topk), dtype=torch.float32, device=dev)
        pv = torch.empty((pack_n,), dtype=torch.float32, device=dev)
        pi = torch.empty((pack_n,), dtype=torch.int32, device=dev)
        st = torch.zeros((state_n,), dtype=torch.int32, device=dev)
        args = (
            _to_kernel_tensor(q, Uint8, assumed_align=16),
            _to_kernel_tensor(w, Float32, assumed_align=4),
            _to_kernel_tensor(k, Uint8, assumed_align=16),
            _to_kernel_tensor(ks, Float32, assumed_align=4),
            _to_kernel_tensor(pt, Int32, assumed_align=4),
            _to_kernel_tensor(sl, Int32, assumed_align=4),
            _to_kernel_tensor(sl, Int32, assumed_align=4),
            _to_kernel_tensor(sl, Int32, assumed_align=4),
            _to_kernel_tensor(oi, Int32, assumed_align=4),
            _to_kernel_tensor(ov, Float32, assumed_align=4),
            _to_kernel_tensor(pv, Float32, assumed_align=4),
            _to_kernel_tensor(pi, Int32, assumed_align=4),
            _to_kernel_tensor(st, Int32, assumed_align=4),
            stream,
        )
    else:
        rows, heads, ctas = 2, 32, 8
        width = 131072 if case == "mxfp4_coop16_ordered_full" else 8192
        npages = width // _PS
        is_serial = case == "mxfp4_serial_compact2"
        merge_bits = 16 if "coop16" in case else 8
        vector_pairs = case.endswith("_vec")
        kernel = DSAFusedIndexerKernel(
            num_heads_static=heads,
            topk=512,
            kv_layout=KV_LAYOUT_PAGED,
            ctas_per_group=ctas,
            num_sms=torch.cuda.get_device_properties(dev).multi_processor_count,
            merge_threshold=width if is_serial else 0,
            max_seq_capacity=width,
            k_quant_page_stride=_PS * 68,
            mxfp4=True,
            mxfp4_aligned_q=True,
            page_size=_PS,
            score_width=width,
            ordered_output=True,
            output_position_capacity=width,
            vector_output_pairs=vector_pairs,
            mxfp4_merge_bits=merge_bits,
            mxfp4_histogram_count_bits=16,
            mxfp4_histogram_bitmap=(case == "mxfp4_coop16_ordered_vec"),
            mxfp4_serial_state_words=2 if is_serial else 8968,
        )
        pack_n, state_n = kernel.merge_scratch_elements(rows)
        q = torch.empty((rows, heads, 64), dtype=torch.uint8, device=dev)
        qs = torch.empty((rows, heads, 4), dtype=torch.uint8, device=dev)
        w = torch.empty((rows, heads), dtype=torch.bfloat16, device=dev)
        pool = torch.empty((1, _PS * 68), dtype=torch.uint8, device=dev)
        pt = torch.empty((rows, npages), dtype=torch.int32, device=dev)
        sl = torch.empty((rows,), dtype=torch.int32, device=dev)
        aw = torch.empty((1,), dtype=torch.int32, device=dev)
        oi = torch.empty((rows, 512), dtype=torch.int32, device=dev)
        ov = torch.empty((rows, 512), dtype=torch.float32, device=dev)
        pv = torch.empty((pack_n,), dtype=torch.float32, device=dev)
        pi = torch.empty((pack_n,), dtype=torch.int32, device=dev)
        st = torch.zeros((state_n,), dtype=torch.int32, device=dev)
        out_align = 8 if vector_pairs else 4
        operands = (
            _to_kernel_tensor(qs, Uint8, assumed_align=1),
            _to_kernel_tensor(aw, Int32, assumed_align=1),
            _to_kernel_tensor(oi, Int32, assumed_align=1),
            _to_kernel_tensor(sl, Int32, assumed_align=1),
            Int32(width),
        )
        args = (
            _to_kernel_tensor(q, Uint8, assumed_align=1),
            _to_kernel_tensor(w, BFloat16, assumed_align=1),
            _to_kernel_tensor(pool, Uint8, assumed_align=1),
            _to_kernel_tensor(qs, Uint8, assumed_align=1),
            _to_kernel_tensor(pt, Int32, assumed_align=1),
            _to_kernel_tensor(sl, Int32, assumed_align=1),
            _to_kernel_tensor(sl, Int32, assumed_align=1),
            _to_kernel_tensor(sl, Int32, assumed_align=1),
            _to_kernel_tensor(oi, Int32, assumed_align=out_align),
            _to_kernel_tensor(ov, Float32, assumed_align=out_align),
            _to_kernel_tensor(pv, Float32, assumed_align=16),
            _to_kernel_tensor(pi, Int32, assumed_align=16),
            _to_kernel_tensor(st, Int32, assumed_align=16),
            stream,
            operands,
        )

    compiled = cute.compile(kernel, *args, options=f"--keep-ptx --dump-dir={tmp_path}")
    ptx = compiled.artifacts.PTX
    assert ptx is not None
    assert "ld.global.cg.s32" in ptx, f"{case}: missing ld.global.cg.s32 in PTX"
    assert "ld.global.cg.f32" in ptx, f"{case}: missing ld.global.cg.f32 in PTX"


@pytest.mark.parametrize(
    ("name", "heads", "topk", "npages", "ctas_pg", "clustered"),
    [
        ("gt_topk_directk", 64, 512, 128, 16, False),
        ("le_topk_copy_loop", 32, 2048, 24, 8, False),
        ("gt_topk_overflow_fallback", 32, 512, 64, 8, True),
    ],
)
def test_cuda_graph_scratch_reuse_fp8_serial_relay(
    name: str,
    heads: int,
    topk: int,
    npages: int,
    ctas_pg: int,
    clustered: bool,
) -> None:
    """Repeated CUDA-graph replay with mutating inputs must never read stale SM L1."""
    del name
    dev = torch.device("cuda")
    rows = 2
    max_seq = npages * _PS

    q_fp8 = torch.empty((rows, heads, 128), dtype=torch.float8_e4m3fn, device=dev)
    weights = torch.empty((rows, heads), dtype=torch.float32, device=dev)
    k_fp8 = torch.empty((npages, _PS, 128), dtype=torch.float8_e4m3fn, device=dev)
    k_scales = torch.empty((npages, _PS), dtype=torch.float32, device=dev)
    page_table = (
        torch.arange(npages, dtype=torch.int32, device=dev)
        .unsqueeze(0)
        .expand(rows, -1)
        .contiguous()
    )
    seqlens = torch.full((rows,), max_seq, dtype=torch.int32, device=dev)
    out_i = torch.empty((rows, topk), dtype=torch.int32, device=dev)
    out_v = torch.empty((rows, topk), dtype=torch.float32, device=dev)

    num_sms = torch.cuda.get_device_properties(dev).multi_processor_count
    pack_cap, state_words = fused_indexer_scratch_capacity(rows, topk, num_sms)
    pack_v = torch.empty(
        (max(pack_cap, rows * ctas_pg * topk),), dtype=torch.float32, device=dev
    )
    pack_i = torch.empty(
        (max(pack_cap, rows * ctas_pg * topk),), dtype=torch.int32, device=dev
    )
    merge_state = torch.zeros((state_words,), dtype=torch.int32, device=dev)

    def _populate(step: int) -> None:
        g = torch.Generator(device="cpu").manual_seed(9100 + step)
        if clustered:
            # Uniform q/k with tightly clustered k_scales forces >cands into one coarse bin.
            q_fp8.copy_(torch.full((rows, heads, 128), 1.0, dtype=torch.float8_e4m3fn))
            weights.fill_(1.0)
            k_fp8.copy_(torch.full((npages, _PS, 128), 1.0, dtype=torch.float8_e4m3fn))
            perm = torch.randperm(max_seq, generator=g)
            ks_flat = torch.linspace(1.0, 1.0 + 1e-3, max_seq, dtype=torch.float32)[
                perm
            ]
            k_scales.copy_(ks_flat.view(npages, _PS))
            seqlens.copy_(
                torch.tensor([max_seq, max_seq - (step % 37)], dtype=torch.int32)
            )
        else:
            q_fp8.copy_(
                (torch.randn((rows, heads, 128), generator=g) / 3.0).to(
                    torch.float8_e4m3fn
                )
            )
            weights.copy_(torch.randn((rows, heads), generator=g, dtype=torch.float32))
            k_fp8.copy_(
                (torch.randn((npages, _PS, 128), generator=g) / 3.0).to(
                    torch.float8_e4m3fn
                )
            )
            k_scales.copy_(
                torch.rand((npages, _PS), generator=g, dtype=torch.float32) + 0.1
            )
            sl0 = max_seq - (step % 5) * 19
            sl1 = max(32, max_seq // 2 - (step % 7) * 13)
            seqlens.copy_(torch.tensor([sl0, sl1], dtype=torch.int32))

    def _call() -> None:
        run_fused_paged_indexer(
            q_bytes=q_fp8.view(torch.uint8),
            weights=weights,
            k_quant_bytes=k_fp8.view(torch.uint8),
            k_scales=k_scales,
            real_page_table=page_table,
            seqlens=seqlens,
            num_heads=heads,
            topk=topk,
            ctas_per_group=ctas_pg,
            merge_threshold=1 << 30,
            out_indices=out_i,
            out_values=out_v,
            pack_values=pack_v,
            pack_indices=pack_i,
            merge_state=merge_state,
            merge_state_preinitialized=True,
        )

    _populate(0)
    _call()
    torch.cuda.synchronize(dev)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _call()
    torch.cuda.synchronize(dev)

    for step in range(1, 21):
        _populate(step)
        graph.replay()
        torch.cuda.synchronize(dev)
        golden = _golden_fp8_scores(
            q_fp8, weights, k_fp8, k_scales, page_table, seqlens
        )
        _assert_fp8_topk_matches_golden(out_i, out_v, golden, topk)
        assert int(merge_state.abs().sum().item()) == 0


@pytest.mark.skipif(
    torch.cuda.get_device_capability() != (12, 0),
    reason="MXFP4 fused selection requires SM120",
)
@pytest.mark.parametrize(
    ("name", "rows", "width", "cfg"),
    [
        (
            "serial_compact2",
            16,
            8192,
            FusedMXFP4Config(
                ctas_per_row=16,
                ordered_output=True,
                vector_output_pairs=True,
                mxfp4_aligned_q=True,
                mxfp4_serial_state_words=2,
            ),
        ),
        (
            "coop16_bitmap_vec",
            4,
            16384,
            FusedMXFP4Config(
                ctas_per_row=16,
                ordered_output=True,
                vector_output_pairs=True,
                mxfp4_aligned_q=True,
                mxfp4_merge_bits=16,
                mxfp4_histogram_count_bits=16,
                mxfp4_histogram_bitmap=True,
            ),
        ),
        (
            "coop16_list_pairs",
            4,
            16384,
            FusedMXFP4Config(
                ctas_per_row=16,
                ordered_output=True,
                vector_output_pairs=False,
                mxfp4_aligned_q=True,
                mxfp4_merge_bits=16,
                mxfp4_histogram_count_bits=16,
                mxfp4_histogram_bitmap=False,
            ),
        ),
        (
            "coop8_full",
            2,
            131072,
            FusedMXFP4Config(
                ctas_per_row=16,
                ordered_output=True,
                vector_output_pairs=False,
                mxfp4_aligned_q=True,
                mxfp4_merge_bits=8,
            ),
        ),
    ],
)
def test_cuda_graph_scratch_reuse_mxfp4_cross_cta_merges(
    name: str, rows: int, width: int, cfg: FusedMXFP4Config
) -> None:
    """Repeated CUDA-graph replay on MXFP4 serial & cooperative ordered merges."""
    dev = torch.device("cuda:0")
    heads = 32
    page_width = width // _PS
    pool_pages = min(page_width, 256)

    gen = torch.Generator(device="cpu").manual_seed(3030)
    pool = torch.empty((pool_pages, _PS * 68), dtype=torch.uint8, device=dev)
    pool[:, : _PS * 64].copy_(
        torch.randint(0, 256, (pool_pages, _PS * 64), dtype=torch.uint8, generator=gen)
    )
    pool[:, _PS * 64 :].copy_(
        torch.tensor([127, 128, 129, 130], dtype=torch.uint8)
        .repeat(_PS)
        .unsqueeze(0)
        .expand(pool_pages, -1)
    )

    q_mxfp4 = torch.empty((rows, heads, 64), dtype=torch.uint8, device=dev)
    q_scales = torch.empty((rows, heads, 4), dtype=torch.uint8, device=dev)
    query_weights = torch.empty((rows, heads), dtype=torch.bfloat16, device=dev)
    page_table = torch.empty((rows, page_width), dtype=torch.int32, device=dev)
    cache_lengths = torch.empty((rows,), dtype=torch.int32, device=dev)
    active_width = torch.empty((1,), dtype=torch.int32, device=dev)
    out_i = torch.empty((rows, 512), dtype=torch.int32, device=dev)
    out_v = torch.empty((rows, 512), dtype=torch.float32, device=dev)

    def _mutate(step: int) -> int:
        g = torch.Generator(device="cpu").manual_seed(55000 + step)
        q_mxfp4.copy_(
            torch.randint(0, 256, (rows, heads, 64), dtype=torch.uint8, generator=g)
        )
        q_scales.copy_(
            torch.tensor([124, 125, 126, 127], dtype=torch.uint8)
            .roll(step % 4, 0)
            .expand(rows, heads, 4)
        )
        query_weights.copy_(torch.randn((rows, heads), generator=g).bfloat16())
        page_table.copy_(
            torch.randint(
                0, pool_pages, (rows, page_width), dtype=torch.int32, generator=g
            )
        )
        # Alternate between total <= 512 and full width to stress both arms.
        vis = 317 if (step % 4 == 2) else width
        active_width.fill_(vis)
        lens = torch.tensor(
            [max(0, vis - r * 37 - (step % 11) * 7) for r in range(rows)],
            dtype=torch.int32,
        )
        cache_lengths.copy_(lens)
        return vis

    _mutate(0)
    caps = api.Caps(
        device=dev,
        num_q_heads=heads,
        max_q_rows=rows,
        max_page_table_width=page_width,
        topk=512,
        page_size=_PS,
        cache_format="mxfp4",
        mode="decode",
    )
    args = dict(
        q_mxfp4=q_mxfp4,
        q_scales=q_scales,
        query_weights=query_weights,
        index_k_cache=pool,
        page_table=page_table,
        cache_lengths=cache_lengths,
        active_width=active_width,
        output_indices=out_i,
        output_scores=out_v,
    )
    inv = api.invocation_from_tensors(caps, **args)
    override = DsaIndexerConfig(backend="native", mxfp4=cfg)

    with PreparationSession(device=dev, autotune=False, compile_workers=1) as session:
        plan = api.plan(caps, invocation=inv, override=override)
        retained = []

        def prepare(state):
            (spec,) = state.layout.scratch_specs()
            scratch = torch.zeros(spec.shape, dtype=spec.dtype, device=dev)
            binding = state.bind(scratch=scratch, **args)
            retained.append((state, binding))
            return PreparedCall(
                run=lambda: state.run(binding), owners=(binding, scratch)
            )

        session.prepare((plan.request(name=f"coherency_{name}", prepare_call=prepare),))
        state, binding = retained[0]
        session.freeze()

        state.run(binding)
        torch.cuda.synchronize(dev)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            state.run(binding)
        torch.cuda.synchronize(dev)

        # Replay 12 times with different inputs reusing exact same scratch & output buffers.
        for step in range(1, 13):
            vis = _mutate(step)
            graph.replay()
            torch.cuda.synchronize(dev)
            # Validate full reference on smaller widths and sampled rows on 128K.
            check_rows = rows if width <= 16384 else min(rows, 2)
            ref = _mxfp4_reference_scores(
                q_mxfp4[:check_rows],
                q_scales[:check_rows],
                query_weights[:check_rows],
                pool,
                page_table[:check_rows],
                cache_lengths[:check_rows],
                vis,
                _PS,
            )
            _assert_mxfp4_topk512_exact(out_i[:check_rows], out_v[:check_rows], ref)


@pytest.mark.parametrize(
    ("heads", "topk", "ctas_pg", "seqlens_list"),
    [
        # Staged deferred-reduce path (page_splits == 1, direct_k_score == False)
        (16, 512, 1, [1, 63, 64, 65, 192, 512]),
        (32, 2048, 1, [37, 64, 128, 512, 1024, 2048]),
        # Multi-CTA config whose live_pages == 1 shrinks ctas_pg to 1 at runtime.
        (32, 512, 8, [17, 64]),
        # 64-head staged deferred-reduce (ctas_per_group > 16 disables direct_k_score).
        (64, 512, 32, [45, 64]),
    ],
)
def test_deferred_reduce_drain_carry_le_topk_parity(
    heads: int, topk: int, ctas_pg: int, seqlens_list: list[int]
) -> None:
    """Deferred-reduce drain (prev_do != 0) must synchronize before carry_count <= topk reads."""
    dev = torch.device("cuda")
    rows = len(seqlens_list)
    max_seq = max(seqlens_list)
    npages = (max_seq + _PS - 1) // _PS

    g = torch.Generator(device="cpu").manual_seed(777)
    q_fp8 = (
        (torch.randn((rows, heads, 128), generator=g) / 3.0)
        .to(torch.float8_e4m3fn)
        .to(dev)
    )
    weights = torch.randn((rows, heads), generator=g, dtype=torch.float32).to(dev)
    k_fp8 = (
        (torch.randn((npages, _PS, 128), generator=g) / 3.0)
        .to(torch.float8_e4m3fn)
        .to(dev)
    )
    k_scales = (torch.rand((npages, _PS), generator=g, dtype=torch.float32) + 0.1).to(
        dev
    )
    page_table = (
        torch.arange(npages, dtype=torch.int32, device=dev)
        .unsqueeze(0)
        .expand(rows, -1)
        .contiguous()
    )
    seqlens = torch.tensor(seqlens_list, dtype=torch.int32, device=dev)
    golden = _golden_fp8_scores(q_fp8, weights, k_fp8, k_scales, page_table, seqlens)

    out_i = torch.empty((rows, topk), dtype=torch.int32, device=dev)
    out_v = torch.empty((rows, topk), dtype=torch.float32, device=dev)
    for _ in range(25):
        out_i.fill_(-99)
        out_v.fill_(float("nan"))
        run_fused_paged_indexer(
            q_bytes=q_fp8.view(torch.uint8),
            weights=weights,
            k_quant_bytes=k_fp8.view(torch.uint8),
            k_scales=k_scales,
            real_page_table=page_table,
            seqlens=seqlens,
            num_heads=heads,
            topk=topk,
            ctas_per_group=ctas_pg,
            merge_threshold=1 << 30,
            out_indices=out_i,
            out_values=out_v,
        )
        torch.cuda.synchronize(dev)
        _assert_fp8_topk_matches_golden(out_i, out_v, golden, topk)


@pytest.mark.parametrize("ctas_pg", [1, 8])
def test_fused_radix_select_coarse_bin_overflow_exactness(ctas_pg: int) -> None:
    """Coarse-bin overflow skips truncated refine and produces exact top-k via fallback."""
    dev = torch.device("cuda")
    rows, heads, topk = 2, 32, 512
    # 64 pages = 4096 tokens > carry_cap (2048), all scores tightly clustered inside
    # one 8-bit FP16 coarse bucket so bin_count > cands triggers the exact fallback.
    npages = 64
    seqlen = npages * _PS

    q_fp8 = torch.full((rows, heads, 128), 1.0, dtype=torch.float8_e4m3fn, device=dev)
    weights = torch.ones((rows, heads), dtype=torch.float32, device=dev)
    k_fp8 = torch.full((npages, _PS, 128), 1.0, dtype=torch.float8_e4m3fn, device=dev)
    g = torch.Generator(device="cpu").manual_seed(4242)
    perm = torch.randperm(seqlen, generator=g)
    ks_flat = torch.linspace(100.0, 100.05, seqlen, dtype=torch.float32)[perm]
    k_scales = ks_flat.view(npages, _PS).contiguous().to(dev)
    page_table = (
        torch.arange(npages, dtype=torch.int32, device=dev)
        .unsqueeze(0)
        .expand(rows, -1)
        .contiguous()
    )
    seqlens = torch.tensor([seqlen, seqlen - 29], dtype=torch.int32, device=dev)

    idx, val = run_fused_paged_indexer(
        q_bytes=q_fp8.view(torch.uint8),
        weights=weights,
        k_quant_bytes=k_fp8.view(torch.uint8),
        k_scales=k_scales,
        real_page_table=page_table,
        seqlens=seqlens,
        num_heads=heads,
        topk=topk,
        ctas_per_group=ctas_pg,
        merge_threshold=1 << 30,
    )
    torch.cuda.synchronize(dev)

    golden = _golden_fp8_scores(q_fp8, weights, k_fp8, k_scales, page_table, seqlens)
    _assert_fp8_topk_matches_golden(idx, val, golden, topk, atol=1e-2)


@pytest.mark.parametrize("output_physical_slots", [False, True])
def test_fused_indexer_direct_k_unmapped_page_preserves_sentinel(
    output_physical_slots: bool,
) -> None:
    """Direct-K append preserves -1 sentinels for unmapped pages."""
    dev = torch.device("cuda")
    rows, heads, topk, seqlen = (
        2,
        64,
        512,
        128,
    )  # 64 heads, 1 CTA -> direct-K score path
    g = torch.Generator(device="cpu").manual_seed(5)
    npages = 2
    q_fp8 = (
        (torch.randn((rows, heads, 128), generator=g) / 3.0)
        .to(torch.float8_e4m3fn)
        .to(dev)
    )
    weights = torch.randn((rows, heads), generator=g, dtype=torch.float32).to(dev)
    k_fp8 = (
        (torch.randn((npages, _PS, 128), generator=g) / 3.0)
        .to(torch.float8_e4m3fn)
        .to(dev)
    )
    k_scales = torch.rand((npages, _PS), generator=g, dtype=torch.float32).to(dev) + 0.1
    # Page 0 -> physical page 1 (mapped); page 1 -> -1 (unmapped).
    page_table = torch.full((rows, npages), -1, dtype=torch.int32, device=dev)
    page_table[:, 0] = 1
    seqlens = torch.full((rows,), seqlen, dtype=torch.int32, device=dev)

    idx, _ = run_fused_paged_indexer(
        q_bytes=q_fp8.view(torch.uint8),
        weights=weights,
        k_quant_bytes=k_fp8.view(torch.uint8).contiguous(),
        k_scales=k_scales,
        real_page_table=page_table,
        seqlens=seqlens,
        num_heads=heads,
        topk=topk,
        ctas_per_group=1,
        output_physical_slots=output_physical_slots,
    )
    torch.cuda.synchronize(dev)

    valid_tokens = _PS
    expected_live = (
        set(range(_PS, 2 * _PS)) if output_physical_slots else set(range(valid_tokens))
    )
    for r in range(rows):
        sentinels = int((idx[r] == -1).sum().item())
        assert sentinels == topk - valid_tokens, (
            f"row {r}: expected {topk - valid_tokens} sentinels, got {sentinels}"
        )
        live = idx[r][idx[r] >= 0]
        assert set(live.tolist()) == expected_live
