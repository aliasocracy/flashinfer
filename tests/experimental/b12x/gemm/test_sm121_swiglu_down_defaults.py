"""SM121 default-configuration tests for fused SwiGLU+MXFP8 down projection."""

from __future__ import annotations

from dataclasses import replace as dc_replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from b12x.gemm import blockscaled
from b12x.gemm.blockscaled._epilogues import (
    SWIGLU_DOWN_COMPONENT,
    SWIGLU_DOWN_CONTRACT,
    SwiGLUDownQuery,
)
from b12x.preparation import BackendConfig, DeviceIdentity
from b12x.testing.reference.helpers import require_b12x

_SM121 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(12, 1),
    sm_count=48,
    product_name="NVIDIA GB10",
)
_SM120 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(12, 0),
    sm_count=170,
    product_name="NVIDIA RTX 5090",
)
_SM103 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(10, 3),
    sm_count=148,
    product_name="NVIDIA B300",
)
_SM89 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(8, 9),
    sm_count=128,
    product_name="NVIDIA RTX 4090",
)


def _query(
    *,
    rows: int = 2048,
    width: int | None = None,
    padded_k: int = 12288,
    out_features: int = 4096,
    residual_capable: bool = True,
    write_scale_rows: bool = False,
) -> SwiGLUDownQuery:
    return SwiGLUDownQuery(
        rows=rows,
        width=padded_k if width is None else width,
        padded_k=padded_k,
        out_features=out_features,
        limit_finite=False,
        limit=0.0,
        round_silu=False,
        clamp_after_silu=False,
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
        residual_capable=residual_capable,
        write_scale_rows=write_scale_rows,
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        # Exact lower corner (rows=1536, K=12288, N=2048).
        {
            "rows": 1536,
            "padded_k": 12288,
            "out_features": 2048,
            "residual_capable": False,
        },
        {
            "rows": 1536,
            "padded_k": 12288,
            "out_features": 2048,
            "residual_capable": True,
        },
        # Production dense MLP geometries.
        {
            "rows": 2048,
            "padded_k": 12288,
            "out_features": 4096,
            "residual_capable": True,
        },
        {
            "rows": 4096,
            "padded_k": 14336,
            "out_features": 4096,
            "residual_capable": False,
        },
        {
            "rows": 2048,
            "padded_k": 16384,
            "out_features": 5120,
            "residual_capable": True,
        },
        {
            "rows": 2048,
            "padded_k": 18432,
            "out_features": 7168,
            "residual_capable": True,
        },
        {
            "rows": 8192,
            "padded_k": 18432,
            "out_features": 7168,
            "residual_capable": True,
        },
        {
            "rows": 2048,
            "padded_k": 24576,
            "out_features": 6144,
            "residual_capable": False,
        },
        # Exact upper corners.
        {
            "rows": 8192,
            "padded_k": 12288,
            "out_features": 8192,
            "write_scale_rows": True,
        },
        {
            "rows": 8192,
            "padded_k": 24576,
            "out_features": 8192,
            "residual_capable": False,
        },
    ],
)
def test_sm121_admitted_swiglu_down_defaults(kwargs) -> None:
    query = _query(**kwargs)
    cfg = SWIGLU_DOWN_CONTRACT.default_config(query, _SM121)
    assert cfg == BackendConfig(backend="cutedsl_128x256_k64_raster")
    SWIGLU_DOWN_CONTRACT.validate_config(query, cfg, _SM121)
    assert cfg in tuple(
        c for _, c in SWIGLU_DOWN_CONTRACT.eligible_plan(query, _SM121).candidates
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        # Rows outside [1536, 8192].
        {"rows": 128, "padded_k": 12288, "out_features": 4096},
        {"rows": 1024, "padded_k": 12288, "out_features": 4096},
        {"rows": 1535, "padded_k": 12288, "out_features": 4096},
        {"rows": 8193, "padded_k": 12288, "out_features": 4096},
        # padded_k outside [12288, 24576] or not divisible by 128.
        {"rows": 2048, "padded_k": 8192, "out_features": 4096},
        {"rows": 2048, "padded_k": 9216, "out_features": 7168},
        {"rows": 2048, "padded_k": 12160, "out_features": 4096},
        {"rows": 2048, "padded_k": 24704, "out_features": 4096},
        {"rows": 2048, "width": 12352, "padded_k": 12352, "out_features": 4096},
        # out_features outside [2048, 8192].
        {"rows": 2048, "padded_k": 12288, "out_features": 1920},
        {"rows": 2048, "padded_k": 12288, "out_features": 8320},
        # Small shared-expert geometry.
        {"rows": 2048, "padded_k": 2048, "out_features": 7168},
    ],
)
def test_sm121_boundary_exclusions_keep_cutedsl_default(kwargs) -> None:
    query = _query(**kwargs)
    cfg = SWIGLU_DOWN_CONTRACT.default_config(query, _SM121)
    assert cfg == BackendConfig(backend="cutedsl")
    SWIGLU_DOWN_CONTRACT.validate_config(query, cfg, _SM121)


@pytest.mark.parametrize(
    ("device", "promoted"),
    [
        (_SM121, True),
        (SimpleNamespace(identity=_SM121), True),
        (_SM120, False),
        (_SM103, False),
        (_SM89, False),
        (None, False),
        (SimpleNamespace(), False),
        (SimpleNamespace(compute_capability=None, identity=None), False),
    ],
)
def test_architecture_isolation_and_defensive_device_handling(device, promoted) -> None:
    query = _query(rows=2048, padded_k=18432, out_features=7168)
    expected = (
        BackendConfig(backend="cutedsl_128x256_k64_raster")
        if promoted
        else BackendConfig(backend="cutedsl")
    )
    assert SWIGLU_DOWN_CONTRACT.default_config(query, device) == expected


@pytest.mark.parametrize(
    ("rows", "padded_k", "out_features"),
    [
        (1536, 12288, 2048),
        (2048, 18432, 7168),
        (2048, 8192, 4096),
    ],
)
def test_sm121_choices_and_eligible_plan_unpruned(rows, padded_k, out_features) -> None:
    query = _query(rows=rows, padded_k=padded_k, out_features=out_features)
    assert SWIGLU_DOWN_CONTRACT.candidate_contract_version == 2
    assert tuple(SWIGLU_DOWN_CONTRACT.choices(query, _SM121)) == tuple(
        SWIGLU_DOWN_CONTRACT.choices(query, _SM120)
    )

    sm121_cfgs = tuple(
        cfg for _, cfg in SWIGLU_DOWN_CONTRACT.eligible_plan(query, _SM121).candidates
    )
    sm120_cfgs = tuple(
        cfg for _, cfg in SWIGLU_DOWN_CONTRACT.eligible_plan(query, _SM120).candidates
    )
    assert sm121_cfgs == sm120_cfgs

    default_cfg = SWIGLU_DOWN_CONTRACT.default_config(query, _SM121)
    assert default_cfg in sm121_cfgs
    SWIGLU_DOWN_CONTRACT.validate_config(query, default_cfg, _SM121)


@pytest.mark.parametrize("with_residual", [False, True])
def test_gpu_default_selection_parity_and_mutated_cudagraph_replay(
    with_residual: bool,
) -> None:
    require_b12x()
    from b12x.gemm._shared.wo_mxfp8 import quantize_mxfp8_rows_torch
    from b12x.preparation import PreparationSession, PreparedCall
    from b12x.preparation.types import require_prepared

    cc = torch.cuda.get_device_capability()
    rows, width, padded_k, out_features = 1536, 12288, 12288, 2048
    torch.manual_seed(930 + int(with_residual))

    w_bf = (
        torch.randn(out_features, padded_k, device="cuda", dtype=torch.bfloat16)
        / padded_k**0.5
    )
    w_q = quantize_mxfp8_rows_torch(w_bf, retain_scale_rows=True)
    w_mma_phys = w_q.scale_mma.permute(5, 2, 4, 0, 1, 3).contiguous()
    gate_up = (
        torch.randn(rows, 2 * width, device="cuda", dtype=torch.bfloat16) / 4.0
    ).contiguous()
    residual = (
        (
            torch.randn(rows, out_features, device="cuda", dtype=torch.bfloat16) / 4.0
        ).contiguous()
        if with_residual
        else None
    )
    vals = torch.empty((rows, padded_k), device="cuda", dtype=torch.float8_e4m3fn)
    smma = torch.empty(
        (1, (rows + 127) // 128, padded_k // 128, 32, 4, 4),
        device="cuda",
        dtype=torch.uint8,
    )

    query = _query(
        rows=rows,
        width=width,
        padded_k=padded_k,
        out_features=out_features,
        residual_capable=with_residual,
        write_scale_rows=False,
    )
    cuda_dev = torch.device("cuda", torch.cuda.current_device())
    # Unmocked default plan vs explicit baseline reference plan.
    default_plan = blockscaled.plan_swiglu_down(query, device=cuda_dev)
    ref_plan = dc_replace(
        blockscaled.plan_swiglu_down(query, device=cuda_dev),
        override=BackendConfig(backend="cutedsl"),
    )

    def noop(state):
        return PreparedCall(run=lambda: None)

    with PreparationSession(device="cuda", autotune=False, compile_workers=4) as sess:
        sess.prepare(
            (
                default_plan.request(name="default", prepare_call=noop),
                ref_plan.request(name="ref", prepare_call=noop),
            )
        )
        default_state = require_prepared(default_plan, SWIGLU_DOWN_COMPONENT, cuda_dev)
        ref_state = require_prepared(ref_plan, SWIGLU_DOWN_COMPONENT, cuda_dev)
        if cc == (12, 1):
            assert default_state.uses_128x256 is True
        else:
            assert default_state.uses_128x256 is False

        out_default = torch.full(
            (rows, out_features), float("nan"), device="cuda", dtype=torch.bfloat16
        )
        out_ref = torch.full(
            (rows, out_features), float("nan"), device="cuda", dtype=torch.bfloat16
        )

        # Execute without streamk_workspace to match recipe runtime callers.
        blockscaled.run_swiglu_down(
            default_plan,
            gate_up,
            vals,
            None,
            smma,
            w_q.values,
            w_mma_phys,
            out_default,
            residual=residual,
        )
        ref_state.run(
            gate_up,
            vals,
            None,
            smma,
            w_q.values,
            w_mma_phys,
            out_ref,
            residual=residual,
        )
        torch.cuda.synchronize()
        assert torch.isfinite(out_default).all()
        cos_base = F.cosine_similarity(
            out_default.float().flatten(), out_ref.float().flatten(), dim=0
        ).item()
        assert cos_base >= 0.999
        gate = gate_up[:, :width].float()
        up = gate_up[:, width:].float()
        fp32_ref = (F.silu(gate) * up).to(torch.bfloat16).float() @ w_bf.float().T
        if residual is not None:
            fp32_ref = fp32_ref + residual.float()
        cos_fp32 = F.cosine_similarity(
            out_default.float().flatten(), fp32_ref.flatten(), dim=0
        ).item()
        assert cos_fp32 >= 0.995

        # Capture CUDAGraph, mutate inputs and poison output, replay and verify parity.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            blockscaled.run_swiglu_down(
                default_plan,
                gate_up,
                vals,
                None,
                smma,
                w_q.values,
                w_mma_phys,
                out_default,
                residual=residual,
            )

        gate_up.copy_(torch.randn_like(gate_up) / 4.0)
        if residual is not None:
            residual.copy_(torch.randn_like(residual) / 4.0)
        out_default.fill_(float("nan"))
        out_ref.fill_(float("nan"))

        graph.replay()
        ref_state.run(
            gate_up,
            vals,
            None,
            smma,
            w_q.values,
            w_mma_phys,
            out_ref,
            residual=residual,
        )
        torch.cuda.synchronize()
        assert torch.isfinite(out_default).all()
        cos_replay = F.cosine_similarity(
            out_default.float().flatten(), out_ref.float().flatten(), dim=0
        ).item()
        assert cos_replay >= 0.999
        graph.reset()
