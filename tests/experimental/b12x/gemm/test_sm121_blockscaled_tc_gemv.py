"""SM121 (GB10) blockscaled TC-GEMV default selection contracts and GPU parity."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.gemm import blockscaled
from b12x.gemm.blockscaled._tuning import (
    TUNING,
    BlockscaledQuery,
)
from b12x.preparation import DeviceIdentity
from b12x.testing.reference.helpers import require_b12x

from .test_blockscaled_a16 import (
    assert_close,
    make_weight,
    make_workspace,
    prepared_execution,
)

SM120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")
SM121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")


def _assert_contract_invariants(query: BlockscaledQuery, device: DeviceIdentity | None):
    cfg = TUNING.default_config(query, device)
    TUNING.validate_config(query, cfg, device)
    payload = TUNING.config_payload(cfg)
    TUNING.parameter_space(query, device).validate(payload)
    choices = [c for _, c in TUNING.choices(query, device)]
    assert cfg in choices
    off_query = replace(query, autotune_effort="off")
    off_cands = [c for _, c in TUNING.eligible_plan(off_query, device).candidates]
    assert off_cands == [cfg]
    return cfg


def test_sm121_mxfp8_tc_gemv_keeps_tile_n16_and_avoids_redundant_splitk():
    for m in (17, 20, 24, 28):
        for n in (512, 768, 1024, 2048, 2560):
            for k in (2048, 4096, 5120):
                q = BlockscaledQuery(
                    recipe="mxfp8",
                    num_tokens=m,
                    in_features=k,
                    padded_in_features=k,
                    out_features=n,
                    activation_mode="auto",
                )
                cfg_121 = _assert_contract_invariants(q, SM121)
                assert cfg_121.mode == "a16"
                assert cfg_121.a16_backend == "tc_gemv"
                assert cfg_121.tile_n == 16
                assert cfg_121.split_k == (2 if n < 768 else 1)

                # SM120 keeps tile_n=32 with split_k=4 in this regime.
                cfg_120 = _assert_contract_invariants(q, SM120)
                assert cfg_120.mode == "a16"
                assert cfg_120.a16_backend == "tc_gemv"
                assert cfg_120.tile_n == 32
                assert cfg_120.split_k == 4

    # Wide N > 2560 at M=17..24 retains SM121 split_k=2 on tile_n=16.
    for m in (17, 20, 24):
        for n in (4096, 8192):
            q = BlockscaledQuery(
                recipe="mxfp8",
                num_tokens=m,
                in_features=4096,
                padded_in_features=4096,
                out_features=n,
                activation_mode="auto",
            )
            cfg = _assert_contract_invariants(q, SM121)
            assert cfg.tile_n == 16
            assert cfg.split_k == 2

    # M <= 16 SM121 behavior stays unchanged (split_k=4 at K=4096, N>=1024).
    q_m8 = BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=8,
        in_features=4096,
        padded_in_features=4096,
        out_features=2560,
        activation_mode="auto",
    )
    cfg_m8 = _assert_contract_invariants(q_m8, SM121)
    assert cfg_m8.tile_n == 16
    assert cfg_m8.split_k == 4

    # Zero-byte caller workspace stays legal for N >= 768 on SM121 (split_k=1).
    q_ws0 = BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=24,
        in_features=4096,
        padded_in_features=4096,
        out_features=2560,
        activation_mode="auto",
        workspace_form="provided",
        workspace_nbytes=0,
    )
    cfg_ws0 = _assert_contract_invariants(q_ws0, SM121)
    assert cfg_ws0.tile_n == 16
    assert cfg_ws0.split_k == 1


def test_sm121_nvfp4_tc_gemv_skips_sm120_medium_n_splitk2():
    for m in (1, 4, 8):
        for n in (4096, 5120, 6144):
            for k in (4096, 5120, 8192):
                q = BlockscaledQuery(
                    recipe="nvfp4",
                    num_tokens=m,
                    in_features=k,
                    padded_in_features=k,
                    out_features=n,
                    activation_mode="auto",
                    activation_scale_available=True,
                )
                cfg_121 = _assert_contract_invariants(q, SM121)
                assert cfg_121.mode == "a16"
                assert cfg_121.a16_backend == "tc_gemv"
                assert cfg_121.tile_n == 16
                assert cfg_121.split_k == 1

                # SM120 keeps split_k=2 in this medium-N GDDR7 regime.
                cfg_120 = _assert_contract_invariants(q, SM120)
                assert cfg_120.mode == "a16"
                assert cfg_120.a16_backend == "tc_gemv"
                assert cfg_120.tile_n == 16
                assert cfg_120.split_k == 2

    # Zero-byte caller workspace stays legal on SM121 (split_k=1).
    q_ws0 = BlockscaledQuery(
        recipe="nvfp4",
        num_tokens=4,
        in_features=5120,
        padded_in_features=5120,
        out_features=5120,
        activation_mode="a16",
        workspace_form="provided",
        workspace_nbytes=0,
    )
    cfg_ws0 = _assert_contract_invariants(q_ws0, SM121)
    assert cfg_ws0.tile_n == 16
    assert cfg_ws0.split_k == 1


@pytest.mark.parametrize(
    "recipe,m,n,k,expected_sk",
    [
        ("mxfp8", 17, 512, 4096, 2),
        ("mxfp8", 24, 1024, 4096, 1),
        ("mxfp8", 28, 2560, 5120, 1),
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
