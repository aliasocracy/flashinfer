# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for low-SM Blackwell (SM121) native NVFP4 L2-spill 8-way swizzling."""

from __future__ import annotations

import pytest
import torch

from b12x._lib.dense_gemm.config import _DenseGemmPolicy
from b12x._lib.dense_gemm.policy import _select_dense_swizzle_cap


def _nvfp4_cap(
    *,
    m: int = 8192,
    n: int = 5376,
    k: int = 5376,
    expected_m: int | None = 8192,
    sm_count: int = 48,
    tile_k: int = 128,
    mma_tiler_mn: tuple[int, int] = (128, 128),
    split_k_slices: int = 1,
    swap_ab: bool = False,
) -> int:
    policy = _DenseGemmPolicy(
        single_work_tile_per_cta=False,
        direct_one_m_tile_scheduler=False,
        use_m1_non_tma=False,
        split_k_slices=split_k_slices,
        split_k_atomic_bf16=False,
        large_m_unroll=False,
        preserve_raster=False,
    )
    return _select_dense_swizzle_cap(
        ab_dtype="float4_e2m1fn",
        sf_vec_size=16,
        m=m,
        n=n,
        k=k,
        expected_m=expected_m,
        mma_tiler_mn=mma_tiler_mn,
        tile_k=tile_k,
        sm_count=sm_count,
        policy=policy,
        is_mxfp8=False,
        block_fp8=False,
        plain_fp8=False,
        is_mxfp6=False,
        swap_ab=swap_ab,
    )


@pytest.mark.parametrize(
    ("expected_m", "n", "k"),
    [
        (8192, 5376, 5376),
        (8192, 5376, 21504),
        (4096, 5376, 21504),
        (2048, 5376, 21504),
        (8192, 2560, 17408),
        (4096, 2560, 17408),
        (8192, 8256, 5120),
        (8192, 16480, 5120),
        (8192, 9728, 4096),
        (8192, 13824, 5120),
        (8192, 1152, 5120),
        (6144, 5376, 5120),
    ],
)
def test_sm121_nvfp4_l2_spill_enables_swizzle_cap_8(expected_m: int, n: int, k: int) -> None:
    assert _nvfp4_cap(m=expected_m, n=n, k=k, expected_m=expected_m, sm_count=48) == 8


@pytest.mark.parametrize(
    "kwargs",
    [
        # L2-resident (A + SFA <= 16 MiB)
        {"m": 1024, "n": 5376, "k": 21504, "expected_m": 1024},
        {"m": 4096, "n": 5376, "k": 5376, "expected_m": 4096},
        {"m": 4096, "n": 5376, "k": 7168, "expected_m": 4096},
        {"m": 8192, "n": 7680, "k": 2560, "expected_m": 8192},
        # Frozen-resolution M-independence when expected_m is absent
        {"m": 8192, "n": 5376, "k": 21504, "expected_m": None},
        # High-SM (SM120) left untouched
        {"m": 8192, "n": 5376, "k": 21504, "expected_m": 8192, "sm_count": 170},
        # Already 1024-aligned (uses native c.shape[1] % 1024 == 0 path)
        {"m": 8192, "n": 14336, "k": 5120, "expected_m": 8192},
        # Fewer than 8 N-tiles
        {"m": 8192, "n": 768, "k": 5120, "expected_m": 8192},
        # Split-K or swapped operands
        {"m": 8192, "n": 5376, "k": 21504, "expected_m": 8192, "split_k_slices": 2},
        {"m": 8192, "n": 5376, "k": 21504, "expected_m": 8192, "swap_ab": True},
        # Small tile_m (decode)
        {"m": 8192, "n": 5376, "k": 21504, "expected_m": 8192, "mma_tiler_mn": (64, 128)},
    ],
)
def test_sm121_nvfp4_l2_spill_keeps_default_cap_16_outside_window(kwargs: dict) -> None:
    assert _nvfp4_cap(**kwargs) == 16


def test_mxfp8_existing_swizzle_cap_8_preserved() -> None:
    policy = _DenseGemmPolicy(
        single_work_tile_per_cta=False,
        direct_one_m_tile_scheduler=False,
        use_m1_non_tma=False,
        split_k_slices=1,
        split_k_atomic_bf16=False,
        large_m_unroll=False,
        preserve_raster=False,
    )
    assert (
        _select_dense_swizzle_cap(
            ab_dtype="float8_e4m3fn",
            sf_vec_size=32,
            m=2048,
            n=8192,
            k=2560,
            expected_m=2048,
            mma_tiler_mn=(128, 128),
            tile_k=64,
            sm_count=48,
            policy=policy,
            is_mxfp8=True,
            block_fp8=False,
            plain_fp8=False,
            is_mxfp6=False,
            swap_ab=False,
        )
        == 8
    )


def _is_sm121() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability(0) == (12, 1)


@pytest.mark.skipif(not _is_sm121(), reason="requires SM121 (GB10) CUDA device")
@pytest.mark.parametrize(
    ("m", "n", "k"),
    [
        (4096, 5376, 10240),  # 42 N-tiles (non-1024-aligned, A+SFA > 16 MiB)
        (8192, 8256, 5120),   # 65 N-tiles (odd, non-128-aligned N)
        (4096, 2560, 17408),  # 20 N-tiles (Qwen-27B TP2 down_proj)
        (8192, 1152, 5120),   # 9 N-tiles (7 phantom N-tiles in last swizzle group)
    ],
)
def test_sm121_nvfp4_swizzle8_bit_exact_and_cudagraph(m: int, n: int, k: int) -> None:
    from b12x._lib import compiler as b12x_compiler
    from b12x._lib import program_cache as b12x_pc
    from b12x._lib.dense_gemm import kernel as dg_kernel
    from b12x.gemm import blockscaled

    device = torch.device("cuda:0")
    torch.manual_seed(17)
    x = torch.randn((m, k), dtype=torch.bfloat16, device=device)
    vals = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device=device)
    scales = torch.full(
        (((n + 127) // 128) * 128, ((k // 16 + 3) // 4) * 4),
        0x38,
        dtype=torch.uint8,
        device=device,
    ).view(torch.float8_e4m3fn)
    gs = torch.ones((1,), dtype=torch.float32, device=device)
    w = blockscaled.pack_weight(vals, scales, global_scale=gs, recipe="nvfp4")
    ags = torch.ones((1,), dtype=torch.float32, device=device)

    orig_cg = dg_kernel.DenseGemmKernel._compute_grid
    seen: list[int] = []

    def spy_cg(*a, **kw):
        res = orig_cg(*a, **kw)
        seen.append(res[0].swizzle_size)
        return res

    orig_disk = b12x_compiler._cute_compile_disk_cache_enabled
    orig_disk_p = b12x_compiler._cute_compile_disk_cache_enabled_for_payload
    try:
        b12x_compiler._cute_compile_disk_cache_enabled = lambda: False
        b12x_compiler._cute_compile_disk_cache_enabled_for_payload = lambda *a, **kw: False
        b12x_compiler.clear_compile_cache()
        for cache in tuple(b12x_pc._CACHES):
            cache.clear() if hasattr(cache, "clear") else cache._values.clear()
        for cache, mirrors, lock in b12x_pc._MAPPING_CACHES:
            with lock:
                cache.clear()
                for mir in mirrors:
                    mir.clear()

        dg_kernel.DenseGemmKernel._compute_grid = staticmethod(spy_cg)

        # Hinted prefill (expected_m=m) selects swizzle_cap=8 -> swizzle_size=8.
        out_sw8 = torch.empty((m, n), dtype=torch.bfloat16, device=device)
        plan_sw8 = blockscaled.plan(
            blockscaled.query_from_call(
                x, w, out=out_sw8, expected_m=m, activation_global_scale=ags, activation_mode="quantized"
            )
        )
        blockscaled.mm(x, w, out_sw8, plan=plan_sw8, activation_global_scale=ags)
        torch.cuda.synchronize()
        assert seen == [8], f"expected swizzle_size=8 for {(m, n, k)}, got {seen}"

        # Capture and replay swizzle_size=8 path in a CUDA graph.
        out_graph = torch.empty_like(out_sw8)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            blockscaled.mm(x, w, out_graph, plan=plan_sw8, activation_global_scale=ags)
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(out_sw8, out_graph)

        # Unhinted call (expected_m=None) preserves swizzle_cap=16 -> swizzle_size=1.
        seen.clear()
        out_sw1 = torch.empty_like(out_sw8)
        plan_sw1 = blockscaled.plan(
            blockscaled.query_from_call(
                x, w, out=out_sw1, expected_m=None, activation_global_scale=ags, activation_mode="quantized"
            )
        )
        blockscaled.mm(x, w, out_sw1, plan=plan_sw1, activation_global_scale=ags)
        torch.cuda.synchronize()
        assert seen == [1], f"expected swizzle_size=1 for unhinted {(m, n, k)}, got {seen}"
        assert torch.equal(out_sw8, out_sw1), f"swizzle_size=8 differed from swizzle_size=1 for {(m, n, k)}"
    finally:
        dg_kernel.DenseGemmKernel._compute_grid = staticmethod(orig_cg)
        b12x_compiler._cute_compile_disk_cache_enabled = orig_disk
        b12x_compiler._cute_compile_disk_cache_enabled_for_payload = orig_disk_p
