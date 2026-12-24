# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Pure-CuTeDSL SM120 BVT v3.2 MoE runtime and kernels."""
from __future__ import annotations

import pathlib

import pytest
import torch

from b12x.decode._tile_ar import validate_decode_geometry
from b12x.moe._shared.p8.bvt32.ops import BVT3_RATE_SB_BYTES, RATE_400_DUAL2
from b12x.moe._shared.p8.bvt32.runtime import (
    Bvt32NativeTPMoE,
    bvt32_capacity_scratch_nbytes,
    compile_bvt32_programs,
)
from b12x.moe.fused_moe.trellismx_p8 import (
    prepare_trellismx_bvt32_experts,
    trellismx_p8_attachment,
)


def _is_sm12x() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    return major == 12


def _make_synthetic_bvt32_runtime(
    *,
    experts: int = 16,
    hidden: int = 512,
    inter: int = 256,
    topk: int = 4,
    device: torch.device,
) -> tuple[Bvt32NativeTPMoE, dict[str, str]]:
    """Build a compact multi-rate synthetic BVT v3.2 runtime covering all rates 0..8."""
    torch.manual_seed(1234)
    n_k128_w1 = hidden // 128
    n_n16_w1 = (2 * inter) // 16
    n_k128_w2 = inter // 128
    n_n16_w2 = hidden // 16

    rates = [e % 9 for e in range(experts)]
    w1_chunks, w2_chunks = [], []
    w1_offs, w2_offs = [], []
    c1, c2 = 0, 0
    for r in rates:
        sb = BVT3_RATE_SB_BYTES[r]
        nb1 = n_n16_w1 * n_k128_w1 * sb
        nb2 = n_n16_w2 * n_k128_w2 * sb
        w1_offs.append(c1)
        w2_offs.append(c2)
        w1_chunks.append(torch.randint(0, 256, (nb1,), dtype=torch.uint8))
        w2_chunks.append(torch.randint(0, 256, (nb2,), dtype=torch.uint8))
        c1 += nb1
        c2 += nb2

    tensors = {
        "w1_codes": torch.cat(w1_chunks),
        "w1_expert_offsets": torch.tensor(w1_offs, dtype=torch.int64),
        "w1_expert_rates": torch.tensor(rates, dtype=torch.uint8),
        "w1_row_scales": (torch.ones((experts, 2 * inter), dtype=torch.float16) * 0.05),
        "w2_codes": torch.cat(w2_chunks),
        "w2_expert_offsets": torch.tensor(w2_offs, dtype=torch.int64),
        "w2_expert_rates": torch.tensor(rates, dtype=torch.uint8),
        "w2_row_scales": (torch.ones((experts, hidden), dtype=torch.float16) * 0.05),
    }
    meta = {
        "schema": "bvt32-e2m1-tp2.v1",
        "apply_h128_in": "1",
        "apply_h128_mid": "1",
        "fuse_w2_h512": "0",
        "num_experts": str(experts),
        "hidden_size": str(hidden),
        "local_intermediate_size": str(inter),
        "tp_size": "2",
        "rank": "0",
        "layer": "0",
    }
    rt = Bvt32NativeTPMoE(
        tensors,
        meta,
        layer=0,
        tp_rank=0,
        world_size=2,
        device=device,
        topk=topk,
        hidden=hidden,
        intermediate=inter,
        swiglu_limit=10.0,
        use_pdl=False,
    )
    return rt, meta


def test_bvt32_pure_cutedsl_no_cuda_or_ctypes():
    pkg = pathlib.Path(Bvt32NativeTPMoE.__module__.replace(".", "/"))
    bvt_dir = pathlib.Path(__file__).resolve().parents[4] / "flashinfer/experimental/b12x/moe/_shared/p8/bvt32"
    assert bvt_dir.is_dir()
    for p in bvt_dir.iterdir():
        assert p.suffix not in (".cu", ".cuh", ".so", ".cpp", ".o"), f"Unexpected non-CuTeDSL file: {p}"
        if p.suffix == ".py":
            txt = p.read_text()
            assert "import ctypes" not in txt and "from ctypes" not in txt, f"ctypes forbidden in {p.name}"
            assert "load_inline" not in txt, f"load_inline forbidden in {p.name}"


def test_bvt32_decode_geometry_validation():
    validate_decode_geometry(
        backend="trellismx_p8",
        world_size=2,
        hidden_size=5120,
        inter_local=1152,
        experts=384,
        top_k=8,
        group_width=4096,
        local_groups=2,
        rank_dim=1024,
        shared_inter=1152,
        max_tokens=16,
        p8_input_mode="bvt32_h128",
        rp2_stride=0,
    )


@pytest.mark.skipif(not _is_sm12x(), reason="Requires Blackwell SM120/SM121 GPU")
@pytest.mark.parametrize("m_tokens", [1, 4, 8, 32, 128, 192])
def test_bvt32_all_regimes_and_invalid_routes_cuda(m_tokens: int):
    dev = torch.device("cuda:0")
    rt, meta = _make_synthetic_bvt32_runtime(device=dev)
    experts = prepare_trellismx_bvt32_experts(rt, meta, top_k=4)
    att = trellismx_p8_attachment(experts)
    assert att is not None and att.runtime is rt

    progs = compile_bvt32_programs(rt.program_spec, m_tokens, 0)
    rt.install_compiled_programs(progs, m_tokens, None)
    scratch = torch.empty(bvt32_capacity_scratch_nbytes(rt.program_spec, m_tokens), dtype=torch.uint8, device=dev)

    views = rt.scratch_views(m_tokens, scratch)
    assert views["supports_prepacked_input"] is True
    assert views["p8_input_mode"] == "bvt32_h128"
    assert views["rp2_stride"] == 0
    assert views["fp16_route_output"] is True

    torch.manual_seed(77 + m_tokens)
    x = torch.randn((m_tokens, 512), dtype=torch.bfloat16, device=dev) * 0.25
    topk_ids = torch.randint(0, 16, (m_tokens, 4), dtype=torch.int32, device=dev)
    # Include R400_DUAL2 expert (8) and invalid -1 sentinel routes!
    topk_ids[0, 0] = RATE_400_DUAL2
    topk_ids[-1, -1] = -1
    topk_w = torch.softmax(torch.randn((m_tokens, 4), dtype=torch.float32, device=dev), dim=-1)
    topk_w[-1, -1] = 0.0

    out = torch.empty((m_tokens, 512), dtype=torch.bfloat16, device=dev)
    rt(x, topk_w, topk_ids, out, scratch=scratch)
    torch.cuda.synchronize()
    assert torch.isfinite(out).all(), f"Non-finite output at M={m_tokens}"
    assert out.float().abs().sum().item() > 0.0

    # Verify skip_zero_scatter=True (preinit-scatter shared-expert overlap contract):
    # output must accumulate (base + routed) rather than overwriting base!
    base = torch.randn((m_tokens, 512), dtype=torch.bfloat16, device=dev) * 0.5
    out_acc = base.clone()
    rt(x, topk_w, topk_ids, out_acc, scratch=scratch, skip_zero_scatter=True)
    torch.cuda.synchronize()
    expected = (base.float() + out.float()).to(torch.bfloat16)
    max_acc_err = (out_acc.float() - expected.float()).abs().max().item()
    assert max_acc_err <= 2e-2, f"skip_zero_scatter accumulate mismatch at M={m_tokens}: max_err={max_acc_err}"

    # Verify cross-regime consistency (Regime 0 vs Regime 1 at M=4)
    if m_tokens == 4:
        out_r0 = torch.empty_like(out)
        out_r1 = torch.empty_like(out)
        rt._run_chunk(x, topk_ids, topk_w, out_r0, scratch=scratch, prepacked_input=False, per_route_out=False, force_regime=0)
        rt._run_chunk(x, topk_ids, topk_w, out_r1, scratch=scratch, prepacked_input=False, per_route_out=False, force_regime=1)
        cos = torch.nn.functional.cosine_similarity(out_r0.float().flatten(), out_r1.float().flatten(), dim=0).item()
        assert cos > 0.998, f"Regime 0 vs Regime 1 cosine mismatch: {cos}"
