"""W4A16 small-M occupancy tuning, SM121 NVFP4+CSF defaults, and graph parity."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from b12x.loader._csf_blocks import export_csf_blocks
from b12x.moe import fused_moe as moe
from b12x.moe.fused_moe._tuning import MoeDecodeConfig, MoeDecodeQuery, TUNING
from b12x.preparation import (
    DeviceIdentity,
    FrozenMapping,
    PreparationSession,
    PreparedCall,
)
from b12x.testing.reference.helpers import require_b12x

SM120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")
SM121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")


def _w4a16_query(
    *,
    num_tokens: int = 4,
    num_experts: int = 288,
    hidden_size: int = 4096,
    intermediate_size: int = 1024,
    top_k: int = 8,
    csf_inline_scales: bool = True,
    a4_prefill: bool | None = False,
    controls: dict[str, object] | None = None,
) -> MoeDecodeQuery:
    base_controls = {
        "w4a16_small_m_occupancy": 1,
        "w4a16_a4_prefill_enabled": bool(a4_prefill),
    }
    if controls:
        base_controls.update(controls)
    return MoeDecodeQuery(
        quant_mode="w4a16",
        quant_modes=("w4a16",),
        source_format="modelopt_nvfp4",
        activation="silu",
        io_dtype="bfloat16",
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        num_tokens=num_tokens,
        routed_rows=num_tokens * top_k,
        route_num_experts=None,
        route_logits_dtype=None,
        apply_router_weight_on_input=False,
        collect_activation_amax=False,
        deterministic_output=False,
        swiglu_limit=10.0,
        swiglu_alpha=None,
        swiglu_beta=None,
        w13_layout="w13",
        weight_layouts=("packed",),
        w4a16_weight_layout="packed",
        w4a16_scale_format="e4m3_k16",
        w4a16_block_size_m=None,
        fast_math=True,
        numerical_recipe=None,
        controls=FrozenMapping(base_controls),
        csf_inline_scales=csf_inline_scales,
        a4_prefill=a4_prefill,
    )


def _assert_default_valid_and_reachable(
    query: MoeDecodeQuery, device: DeviceIdentity
) -> MoeDecodeConfig:
    cfg = TUNING.default_config(query, device)
    TUNING.validate_config(query, cfg, device)
    choices = [candidate for _, candidate in TUNING.choices(query, device)]
    assert cfg in choices
    return cfg


def test_config_round_trip_and_validation() -> None:
    query = _w4a16_query(num_tokens=4, csf_inline_scales=True)
    cfg = TUNING.default_config(query, SM121)
    payload = FrozenMapping(cfg.to_dict())
    assert MoeDecodeConfig.from_config(payload) == cfg

    # Backward-compatible decoding when w4a16_small_m_occupancy is absent.
    legacy_payload = dict(cfg.to_dict())
    legacy_payload.pop("w4a16_small_m_occupancy")
    decoded = MoeDecodeConfig.from_config(FrozenMapping(legacy_payload))
    assert decoded.w4a16_small_m_occupancy == 1

    with pytest.raises(ValueError, match="w4a16_small_m_occupancy"):
        MoeDecodeConfig.from_config(
            FrozenMapping({**cfg.to_dict(), "w4a16_small_m_occupancy": 3})
        )
    with pytest.raises(TypeError, match="w4a16_small_m_occupancy"):
        MoeDecodeConfig.from_config(
            FrozenMapping({**cfg.to_dict(), "w4a16_small_m_occupancy": True})
        )
    with pytest.raises(ValueError, match="at most 3 pipeline stages"):
        TUNING.validate_config(
            query,
            replace(
                cfg,
                w4a16_route_mode="packed",
                w4a16_tile_config=(128, 64, 128, 64),
                w4a16_block_size_m=8,
                w4a16_pipeline_stages=4,
                w4a16_small_m_occupancy=2,
            ),
            SM121,
        )
    with pytest.raises(ValueError, match="packed NVFP4 W4A16 m8"):
        TUNING.validate_config(
            _w4a16_query(num_tokens=4096, a4_prefill=True),
            replace(cfg, w4a16_route_mode="packed", w4a16_small_m_occupancy=2),
            SM121,
        )


@pytest.mark.parametrize("device", [SM120, SM121])
def test_autotuner_exposes_both_occupancies_for_m8_w4a16(
    device: DeviceIdentity,
) -> None:
    query = _w4a16_query(num_tokens=4, csf_inline_scales=True)
    choices = [cfg for _, cfg in TUNING.choices(query, device)]
    assert {cfg.w4a16_small_m_occupancy for cfg in choices} == {1, 2}
    # Invalid m_block>8 or stages>3 combinations with occ=2 are excluded.
    for cfg in choices:
        if cfg.w4a16_small_m_occupancy == 2:
            assert cfg.w4a16_block_size_m in (None, 8)
            assert cfg.w4a16_pipeline_stages in (None, 2, 3)


def test_explicit_occupancy_pin_respected_in_default_and_search() -> None:
    q_pin1 = _w4a16_query(
        num_tokens=8,
        csf_inline_scales=True,
        controls={"w4a16_small_m_occupancy": 1, "w4a16_small_m_occupancy_pinned": True},
    )
    cfg1 = _assert_default_valid_and_reachable(q_pin1, SM121)
    assert cfg1.w4a16_small_m_occupancy == 1
    assert cfg1.csf_inline_scales is False
    assert {c.w4a16_small_m_occupancy for _, c in TUNING.choices(q_pin1, SM121)} == {1}

    q_pin2 = _w4a16_query(
        num_tokens=8,
        csf_inline_scales=True,
        controls={"w4a16_small_m_occupancy": 2, "w4a16_small_m_occupancy_pinned": True},
    )
    cfg2 = _assert_default_valid_and_reachable(q_pin2, SM120)
    assert cfg2.w4a16_small_m_occupancy == 2
    assert {c.w4a16_small_m_occupancy for _, c in TUNING.choices(q_pin2, SM120)} == {2}


@pytest.mark.parametrize("num_tokens", [2, 4, 8, 16, 32])
def test_sm121_csf_defaults_glm53_and_dsv41(num_tokens: int) -> None:
    for hidden, experts in ((4096, 288), (7168, 256)):
        q = _w4a16_query(
            num_tokens=num_tokens,
            num_experts=experts,
            hidden_size=hidden,
            intermediate_size=1024,
            top_k=8,
            csf_inline_scales=True,
            a4_prefill=False,
        )
        cfg = _assert_default_valid_and_reachable(q, SM121)
        assert cfg.w4a16_small_m_occupancy == 2
        assert cfg.csf_inline_scales is True

        # SM120 default occupancy remains 1 and inline threshold remains >=16.
        cfg_120 = _assert_default_valid_and_reachable(q, SM120)
        assert cfg_120.w4a16_small_m_occupancy == 1
        assert cfg_120.csf_inline_scales is (num_tokens >= 16)


def test_sm121_narrow_expert_and_a4_prefill_boundaries() -> None:
    # Narrow experts (Qwen4-35B-A3B: H=2048, I=512, E=128) use occ=2 at M=1,2
    # and occ=2 + inline CSF at M=8..32.
    for csf in (False, True):
        for m in (1, 2):
            q = _w4a16_query(
                num_tokens=m,
                num_experts=128,
                hidden_size=2048,
                intermediate_size=512,
                top_k=8,
                csf_inline_scales=csf,
                a4_prefill=False,
            )
            cfg = _assert_default_valid_and_reachable(q, SM121)
            assert cfg.w4a16_small_m_occupancy == 2
            assert cfg.csf_inline_scales is False

    for m in (8, 16, 32):
        q = _w4a16_query(
            num_tokens=m,
            num_experts=128,
            hidden_size=2048,
            intermediate_size=512,
            top_k=8,
            csf_inline_scales=True,
            a4_prefill=False,
        )
        cfg = _assert_default_valid_and_reachable(q, SM121)
        assert cfg.w4a16_small_m_occupancy == 2
        assert cfg.csf_inline_scales is True

    # A4 prefill keeps occ=1 and expanded CSF scales on SM121.
    q_a4 = _w4a16_query(num_tokens=1024, csf_inline_scales=True, a4_prefill=True)
    cfg_a4 = _assert_default_valid_and_reachable(q_a4, SM121)
    assert cfg_a4.w4a16_small_m_occupancy == 1
    assert cfg_a4.csf_inline_scales is False


def _compress_fixture(
    swizzled: torch.Tensor, rows: int, columns: int
) -> moe.CsfBlockPlanes:
    e = swizzled.shape[0]
    logical = swizzled.view(torch.uint8).reshape(e, rows // 128, columns // 4, 32, 4, 4)
    logical = logical.permute(0, 1, 4, 3, 2, 5).contiguous().reshape(e, rows, columns)
    fixed, exceptions = [], []
    for source in logical.cpu().numpy():
        base = np.minimum(source.min(axis=1), 240).astype(np.uint8)
        offsets = source.astype(np.int16) - base[:, None]
        outside = offsets > 15
        offsets[outside] = 0
        offsets = offsets.astype(np.uint8)
        packed = offsets[:, ::2] | (offsets[:, 1::2] << 4)
        fixed.append(
            np.concatenate((base.reshape(-1, 16), packed.reshape(rows // 16, -1)), 1)
        )
        pos = np.flatnonzero(outside).astype(np.uint32)
        exceptions.append(pos | (source.ravel()[pos].astype(np.uint32) << 24))
    return moe.CsfBlockPlanes(
        tuple(
            export_csf_blocks(f, x, rows=rows, columns=columns, quantization="nvfp4")
            for f, x in zip(fixed, exceptions, strict=True)
        )
    )


@pytest.mark.parametrize("num_tokens", [2, 4, 8])
def test_w4a16_small_m_occupancy_tuning_config_cuda_graph_parity(
    num_tokens: int,
) -> None:
    device = require_b12x()
    e, h, inter, topk = 32, 4096, 512, 8
    rng = np.random.default_rng(7 + num_tokens)
    gen = torch.Generator(device=device).manual_seed(7 + num_tokens)

    w13 = torch.randint(
        0, 256, (e, 2 * inter, h // 2), dtype=torch.uint8, device=device, generator=gen
    )
    w2 = torch.randint(
        0, 256, (e, h, inter // 2), dtype=torch.uint8, device=device, generator=gen
    )

    def make_scales(rows: int, cols: int) -> torch.Tensor:
        base = rng.integers(0x28, 0x48, size=(e, rows, 1))
        raw = (base + rng.integers(0, 14, size=(e, rows, cols))).astype(np.uint8)
        return torch.from_numpy(raw).to(device).view(torch.float8_e4m3fn)

    s13 = make_scales(2 * inter, h // 16)
    s2 = make_scales(h, inter // 16)
    g13 = torch.ones(e, device=device, dtype=torch.float32) * 0.02
    g2 = torch.ones(e, device=device, dtype=torch.float32) * 0.02
    a1g = torch.ones(e, device=device, dtype=torch.float32) * 0.5
    a2g = torch.ones(e, device=device, dtype=torch.float32) * 0.5

    wplan = moe.plan_weights(
        source=moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
        activation=moe.ActivationSpec(
            mode="a16", nonlinearity="silu", io_dtype=torch.bfloat16
        ),
        geometry=moe.MoEGeometry(num_experts=e, hidden_size=h, intermediate_size=inter),
    )
    csf_weights = moe.Nvfp4CsfWeights(
        packed=moe.PackedWeights(
            w13=w13,
            w2=w2,
            w13_block_scales=torch.empty_like(s13),
            w2_block_scales=torch.empty_like(s2),
            w13_global_scales=g13,
            w2_global_scales=g2,
            input_scale=a1g,
            intermediate_scale=a2g,
            immutable_input_scales=True,
        ),
        w13_scales=_compress_fixture(s13, 2 * inter, h // 16),
        w2_scales=_compress_fixture(s2, h, inter // 16),
    )
    experts = moe.prepare_weights(plan=wplan, weights=csf_weights)

    x = torch.randn((num_tokens, h), device=device, dtype=torch.bfloat16) * 0.25
    ids = torch.stack(
        [
            torch.randperm(e, generator=gen, device=device)[:topk]
            for _ in range(num_tokens)
        ]
    ).to(torch.int32)
    weights = torch.softmax(
        torch.randn((num_tokens, topk), device=device, generator=gen), dim=-1
    ).to(torch.float32)
    cap = moe.ExecutionCapacity(max_tokens=num_tokens, top_k=topk)

    def run_graph(
        override: MoeDecodeConfig | None,
    ) -> tuple[torch.Tensor, MoeDecodeConfig]:
        xp = moe.plan_execution(
            experts=experts,
            capacity=cap,
            invocation={"fast_math": True, "a4_prefill": False},
            override=override,
        )

        def prep(state):
            sc = tuple(
                torch.empty(s.shape, dtype=s.dtype, device=device)
                for s in state.scratch.scratch_specs()
            )
            out = torch.empty_like(x)
            bd = state.bind(
                a=x,
                topk_ids=ids,
                topk_weights=weights,
                output=out,
                scratch=sc,
                input_scales_static=True,
            )
            return PreparedCall(run=lambda: state.run(bd), output=out, owners=(sc, bd))

        with PreparationSession(
            device=device, autotune=False, compile_workers=1
        ) as sess:
            sess.prepare((xp.request(name="moe", prepare_call=prep),))
            call = prep(xp.prepared.state)
            sel = xp.prepared.selection.config
            call.run()
            torch.cuda.synchronize(device)
            g = torch.cuda.CUDAGraph()
            with sess.capture(), torch.cuda.graph(g):
                call.run()
            sess.freeze()
            g.replay()
            torch.cuda.synchronize(device)
            return call.output.clone(), sel

    out_def, sel_def = run_graph(None)
    if torch.cuda.get_device_capability(device) == (12, 1):
        assert sel_def.w4a16_small_m_occupancy == 2
        assert sel_def.csf_inline_scales is True

    ref_cfg = replace(sel_def, w4a16_small_m_occupancy=1, csf_inline_scales=False)
    out_ref, _ = run_graph(ref_cfg)
    torch.testing.assert_close(out_def, out_ref, rtol=0.0, atol=0.0)
