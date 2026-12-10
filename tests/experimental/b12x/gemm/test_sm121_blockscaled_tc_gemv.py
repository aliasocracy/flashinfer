"""SM121 (GB10) blockscaled TC-GEMV default-path CUDA-graph GPU parity tests."""

from __future__ import annotations

import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.gemm import blockscaled
from b12x.testing.reference.helpers import require_b12x

from .test_blockscaled_a16 import (
    assert_close,
    make_weight,
    make_workspace,
    prepared_execution,
)


@pytest.mark.parametrize(
    "recipe,m,n,k,expected_sk",
    [
        ("mxfp8", 17, 512, 4096, 2),
        ("mxfp8", 24, 1024, 4096, 1),
        ("mxfp8", 28, 2560, 5120, 1),
        ("mxfp8", 4, 8192, 1536, 4),
        ("mxfp8", 8, 4096, 6144, 4),
        ("mxfp8", 32, 4096, 4096, 2),
        ("nvfp4", 1, 5120, 5120, 1),
        ("nvfp4", 4, 4096, 4096, 1),
        ("nvfp4", 8, 6144, 4096, 1),
    ],
)
def test_sm121_blockscaled_tc_gemv_default_cuda_graph_parity(
    recipe, m, n, k, expected_sk
):
    device = require_b12x()
    if torch.cuda.get_device_capability(device) != (12, 1):
        pytest.skip("SM121 default-path GPU parity test")
    torch.manual_seed(7100 + m * 17 + n + k)
    weight, decoded, _ = make_weight(recipe, n, k)
    source = torch.randn(m, k, device=device, dtype=torch.bfloat16) * 0.25
    out = torch.full((m, n), float("nan"), device=device, dtype=torch.bfloat16)
    activation_mode = "auto" if recipe == "mxfp8" else "a16"
    ws = make_workspace(source, weight, activation_mode=activation_mode, out=out)
    if ws.numel():
        ws.fill_(255)
    with prepared_execution(
        source,
        weight,
        activation_mode=activation_mode,
        out=out,
        workspace=ws,
    ) as (_, plan):
        cfg = plan.selection.config
        assert cfg.mode == "a16"
        assert cfg.a16_backend == "tc_gemv"
        assert cfg.tile_n == 16
        assert cfg.split_k == expected_sk

        graph = torch.cuda.CUDAGraph()
        with kernel_resolution_guard("sm121 blockscaled tc_gemv capture"):
            with torch.cuda.graph(graph):
                blockscaled.mm(source, weight, out=out, workspace=ws, plan=plan)
            try:
                for step in range(3):
                    source.normal_(std=0.25)
                    out.fill_(float("nan"))
                    if ws.numel():
                        ws.fill_(255)
                    graph.replay()
                    torch.cuda.synchronize()
                    assert torch.isfinite(out).all()
                    ref = source.float() @ decoded.T
                    assert_close(out, ref)
            finally:
                graph.reset()


def test_sm121_mxfp8_tc_gemv_paired_k_and_m32_defaults() -> None:
    from dataclasses import replace

    from b12x.gemm.blockscaled._tuning import (
        BlockscaledConfig,
        BlockscaledQuery,
        TUNING,
    )
    from b12x.preparation import DeviceIdentity

    sm120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")
    sm121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")

    def _q(m: int, n: int, k: int) -> BlockscaledQuery:
        return BlockscaledQuery(
            recipe="mxfp8",
            num_tokens=m,
            in_features=k,
            padded_in_features=k,
            out_features=n,
            source_contiguous=True,
            autotune_effort="default",
        )

    def _check(m: int, n: int, k: int, exp_sk: int, exp_warps: int) -> None:
        q = _q(m, n, k)
        cfg = TUNING.default_config(q, sm121)
        TUNING.validate_config(q, cfg, sm121)
        assert cfg == BlockscaledConfig(
            mode="a16",
            tile_m=16,
            tile_n=16,
            tile_k=64,
            split_k=exp_sk,
            mma_warps=exp_warps,
            a16_backend="tc_gemv",
        )
        choices = {c for _, c in TUNING.choices(q, sm121)}
        assert cfg in choices
        off = {c for _, c in TUNING.choices(replace(q, autotune_effort="off"), sm121)}
        assert off == {cfg}

    # Even chunks_per_warp (pair_steps alignment) across K=512, 1536, 3072, 5120, 6144, 7168.
    _check(4, 16384, 512, 1, 4)
    _check(1, 1024, 1536, 1, 4)
    _check(1, 2048, 1536, 4, 4)
    _check(8, 8192, 1536, 4, 4)
    _check(24, 8192, 1536, 1, 4)
    _check(32, 8192, 1536, 1, 4)
    _check(4, 8192, 3072, 2, 4)
    _check(8, 8192, 5120, 2, 4)
    _check(1, 4096, 6144, 4, 4)
    _check(16, 4096, 6144, 4, 4)
    _check(8, 8192, 7168, 2, 4)
    # Power-of-two multiples with chunks_per_split % 16 == 0 retain warps=8.
    _check(1, 4096, 4096, 4, 8)
    _check(8, 4096, 8192, 4, 8)
    _check(32, 4096, 4096, 2, 8)
    _check(32, 12288, 4096, 2, 8)
    _check(32, 2048, 4096, 1, 8)

    # Below N=2048 or K=1536 at M=32, or above M=32, SM121 stays on quantized.
    for m, n, k in (
        (32, 1024, 4096),
        (32, 4096, 1024),
        (33, 4096, 4096),
        (48, 4096, 4096),
    ):
        q = _q(m, n, k)
        assert TUNING.default_config(q, sm121) == BlockscaledConfig(mode="quantized")

    # SM120 defaults remain unchanged.
    q_sm120 = _q(4, 8192, 1536)
    assert TUNING.default_config(q_sm120, sm120) == BlockscaledConfig(
        mode="a16",
        tile_m=16,
        tile_n=16,
        tile_k=64,
        split_k=1,
        mma_warps=8,
        a16_backend="tc_gemv",
    )
    assert TUNING.default_config(_q(32, 8192, 4096), sm120) == BlockscaledConfig(
        mode="quantized"
    )
