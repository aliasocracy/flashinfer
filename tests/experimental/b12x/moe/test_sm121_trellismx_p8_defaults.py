"""CPU contract and CUDA parity tests for SM121 TrellisMX P8_TUNING defaults."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from b12x.moe._shared.p8.launch import P8LaunchConfig, default_rp2_stride
from b12x.moe.fused_moe.trellismx_p8 import (
    P8_BACKEND,
    P8_TUNING,
    TrellisMxP8Query,
)
from b12x.preparation import DeviceIdentity

_SM121 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(12, 1),
    sm_count=48,
    product_name="NVIDIA GB10",
)
_SM120 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(12, 0),
    sm_count=188,
    product_name="NVIDIA RTX PRO 6000",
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
    product_name="NVIDIA L40S",
)


def _make_query(**overrides) -> TrellisMxP8Query:
    defaults = dict(
        backend=P8_BACKEND,
        package="b12x.moe._shared.p8",
        options="dsv41",
        num_experts=384,
        hidden_size=5120,
        intermediate_size=1152,
        top_k=6,
        num_tokens=8,
        bits=3,
        rate_set=("k2", "k3", "k4"),
        direct_tokens=16,
        mac_pin=0,
        csf_inline_scales=True,
        alphabet="e2m1",
        autotune_effort="default",
    )
    defaults.update(overrides)
    return TrellisMxP8Query(**defaults)


@pytest.mark.parametrize(
    "query_kwargs, expected_stride",
    [
        # DeepSeek-V4.1 inline CSF e2m1 across M=1..24
        (
            dict(
                num_experts=384,
                hidden_size=5120,
                intermediate_size=1152,
                top_k=6,
                num_tokens=1,
                direct_tokens=16,
            ),
            192,
        ),
        (
            dict(
                num_experts=384,
                hidden_size=5120,
                intermediate_size=1152,
                top_k=6,
                num_tokens=16,
                direct_tokens=16,
            ),
            192,
        ),
        (
            dict(
                num_experts=384,
                hidden_size=5120,
                intermediate_size=1152,
                top_k=6,
                num_tokens=24,
                direct_tokens=24,
            ),
            192,
        ),
        # DeepSeek-V4.1 inline CSF e4m3 and high-rate k3/k4
        (
            dict(
                num_experts=384,
                hidden_size=5120,
                intermediate_size=1152,
                top_k=6,
                num_tokens=8,
                alphabet="e4m3",
            ),
            192,
        ),
        (
            dict(
                num_experts=384,
                hidden_size=5120,
                intermediate_size=1152,
                top_k=6,
                num_tokens=8,
                rate_set=("k3", "k4"),
                bits=4,
            ),
            192,
        ),
        # DeepSeek-V3/V4 TP=2 and TP=1 inline CSF
        (
            dict(
                num_experts=256,
                hidden_size=7168,
                intermediate_size=1024,
                top_k=8,
                num_tokens=16,
            ),
            192,
        ),
        (
            dict(
                num_experts=256,
                hidden_size=7168,
                intermediate_size=2048,
                top_k=8,
                num_tokens=8,
            ),
            192,
        ),
        # GLM-5.3 4-rate K=8 and K=10 (M=24, K=10 -> routed=240 -> stride=256)
        (
            dict(
                num_experts=256,
                hidden_size=4096,
                intermediate_size=512,
                top_k=8,
                num_tokens=4,
                rate_set=("k2", "p25", "k3", "k4"),
            ),
            192,
        ),
        (
            dict(
                num_experts=256,
                hidden_size=4096,
                intermediate_size=512,
                top_k=10,
                num_tokens=24,
                direct_tokens=24,
                rate_set=("k2", "p25", "k3", "k4"),
            ),
            256,
        ),
        # Lower measured hidden/intermediate corner + mac_pin guard
        (
            dict(
                num_experts=256,
                hidden_size=2048,
                intermediate_size=512,
                top_k=8,
                num_tokens=1,
                mac_pin=32,
            ),
            192,
        ),
    ],
)
def test_sm121_direct_csf_promotes_8_warps(
    query_kwargs: dict, expected_stride: int
) -> None:
    query = _make_query(**query_kwargs)
    expected = P8LaunchConfig(fc1_warps=8, rp2_stride=expected_stride)
    cfg = P8_TUNING.default_config(query, _SM121)
    assert cfg == expected
    P8_TUNING.validate_config(query, cfg, _SM121)
    assert cfg in [choice for _, choice in P8_TUNING.choices(query, _SM121)]


@pytest.mark.parametrize(
    "query_kwargs",
    [
        # Dense scales (non-CSF) remain at serving 4-warp default.
        dict(csf_inline_scales=False, alphabet="e4m3"),
        dict(csf_inline_scales=False, alphabet="e2m1"),
        # Uniform rate_set (<= 1 rate) does not use grouped_rp2 decode.
        dict(rate_set=(), bits=4, alphabet="e4m3"),
        dict(rate_set=("k4",), bits=4, alphabet="e4m3"),
        # Token-count boundaries.
        dict(num_tokens=0),
        dict(num_tokens=17, direct_tokens=16),
        dict(num_tokens=25, direct_tokens=32),
        dict(num_tokens=4, direct_tokens=0),
        # Geometry bounds outside the measured SM121 region.
        dict(num_experts=255),
        dict(num_experts=128),
        dict(num_experts=385),
        dict(hidden_size=1024),
        dict(hidden_size=8192),
        dict(intermediate_size=256),
        dict(intermediate_size=3072),
    ],
)
def test_sm121_direct_csf_boundaries_stay_at_4_warps(query_kwargs: dict) -> None:
    query = _make_query(**query_kwargs)
    routed = min(int(query.num_tokens), int(query.direct_tokens)) * int(query.top_k)
    expected = P8LaunchConfig(rp2_stride=default_rp2_stride(routed))
    assert P8_TUNING.default_config(query, _SM121) == expected


@pytest.mark.parametrize(
    "query_kwargs",
    [
        # Per-expert CSF and dense at E=64, M=160..256 (M*K/E = 20..32)
        dict(
            num_experts=64,
            hidden_size=4096,
            intermediate_size=512,
            top_k=8,
            num_tokens=160,
            csf_inline_scales=True,
            alphabet="e2m1",
        ),
        dict(
            num_experts=64,
            hidden_size=4096,
            intermediate_size=512,
            top_k=8,
            num_tokens=256,
            csf_inline_scales=False,
            alphabet="e4m3",
        ),
        dict(
            num_experts=64,
            hidden_size=4096,
            intermediate_size=1024,
            top_k=8,
            num_tokens=192,
            csf_inline_scales=True,
            alphabet="e2m1",
        ),
        dict(
            num_experts=64,
            hidden_size=7168,
            intermediate_size=2048,
            top_k=8,
            num_tokens=256,
            csf_inline_scales=True,
            alphabet="e2m1",
        ),
        dict(
            num_experts=64,
            hidden_size=7168,
            intermediate_size=2048,
            top_k=8,
            num_tokens=160,
            csf_inline_scales=False,
            alphabet="e4m3",
        ),
        # Per-expert CSF and dense at E=128, K=10, M=256 (M*K/E = 20)
        dict(
            num_experts=128,
            hidden_size=4096,
            intermediate_size=768,
            top_k=10,
            num_tokens=256,
            csf_inline_scales=True,
            alphabet="e2m1",
        ),
        dict(
            num_experts=128,
            hidden_size=4096,
            intermediate_size=768,
            top_k=10,
            num_tokens=256,
            csf_inline_scales=False,
            alphabet="e4m3",
        ),
        dict(
            num_experts=128,
            hidden_size=7168,
            intermediate_size=2048,
            top_k=10,
            num_tokens=256,
            csf_inline_scales=True,
            alphabet="e2m1",
        ),
        # Uniform dense K4/K3 (grouped M32 supported when not CSF and alphabet == e4m3)
        dict(
            num_experts=64,
            hidden_size=4096,
            intermediate_size=512,
            top_k=8,
            num_tokens=160,
            rate_set=(),
            bits=4,
            csf_inline_scales=False,
            alphabet="e4m3",
        ),
        dict(
            num_experts=64,
            hidden_size=4096,
            intermediate_size=1024,
            top_k=8,
            num_tokens=256,
            rate_set=(),
            bits=3,
            csf_inline_scales=False,
            alphabet="e4m3",
        ),
        dict(
            num_experts=128,
            hidden_size=4096,
            intermediate_size=768,
            top_k=10,
            num_tokens=256,
            rate_set=(),
            bits=4,
            csf_inline_scales=False,
            alphabet="e4m3",
            mac_pin=32,
        ),
    ],
)
def test_sm121_grouped_high_density_promotes_tile_m64(query_kwargs: dict) -> None:
    query = _make_query(**query_kwargs)
    routed = min(int(query.num_tokens), int(query.direct_tokens)) * int(query.top_k)
    expected = P8LaunchConfig(grouped_tile_m=64, rp2_stride=default_rp2_stride(routed))
    cfg = P8_TUNING.default_config(query, _SM121)
    assert cfg == expected
    P8_TUNING.validate_config(query, cfg, _SM121)
    assert cfg in [choice for _, choice in P8_TUNING.choices(query, _SM121)]


@pytest.mark.parametrize(
    "query_kwargs",
    [
        # Below routes-per-expert threshold (M*K/E < 20)
        dict(
            num_experts=64,
            hidden_size=4096,
            intermediate_size=512,
            top_k=8,
            num_tokens=159,
            csf_inline_scales=True,
            alphabet="e2m1",
        ),
        dict(
            num_experts=64,
            hidden_size=4096,
            intermediate_size=512,
            top_k=8,
            num_tokens=128,
            csf_inline_scales=True,
            alphabet="e2m1",
        ),
        dict(
            num_experts=128,
            hidden_size=4096,
            intermediate_size=768,
            top_k=8,
            num_tokens=256,
            csf_inline_scales=True,
            alphabet="e2m1",
        ),
        dict(
            num_experts=256,
            hidden_size=5120,
            intermediate_size=1024,
            top_k=8,
            num_tokens=256,
            csf_inline_scales=True,
            alphabet="e2m1",
        ),
        # Outside token range (direct arm or M > 256 where policy already picks 64)
        dict(
            num_experts=64,
            hidden_size=4096,
            intermediate_size=512,
            top_k=8,
            num_tokens=16,
            direct_tokens=16,
            csf_inline_scales=False,
            alphabet="e4m3",
        ),
        dict(
            num_experts=64,
            hidden_size=4096,
            intermediate_size=512,
            top_k=8,
            num_tokens=257,
            csf_inline_scales=True,
            alphabet="e2m1",
        ),
        # Outside measured geometry bounds
        dict(
            num_experts=32,
            hidden_size=4096,
            intermediate_size=512,
            top_k=8,
            num_tokens=160,
            csf_inline_scales=True,
            alphabet="e2m1",
        ),
        dict(
            num_experts=256,
            hidden_size=4096,
            intermediate_size=512,
            top_k=20,
            num_tokens=256,
            csf_inline_scales=True,
            alphabet="e2m1",
        ),
        dict(
            num_experts=64,
            hidden_size=2048,
            intermediate_size=512,
            top_k=8,
            num_tokens=160,
            csf_inline_scales=True,
            alphabet="e2m1",
        ),
        dict(
            num_experts=64,
            hidden_size=8192,
            intermediate_size=512,
            top_k=8,
            num_tokens=160,
            csf_inline_scales=True,
            alphabet="e2m1",
        ),
        dict(
            num_experts=64,
            hidden_size=4096,
            intermediate_size=256,
            top_k=8,
            num_tokens=160,
            csf_inline_scales=True,
            alphabet="e2m1",
        ),
        dict(
            num_experts=64,
            hidden_size=4096,
            intermediate_size=3072,
            top_k=8,
            num_tokens=160,
            csf_inline_scales=True,
            alphabet="e2m1",
        ),
        # Uniform inline CSF / non-e4m3: grouped M32 is unsupported so choices only allow grouped_tile_m=0.
        dict(
            num_experts=64,
            hidden_size=4096,
            intermediate_size=512,
            top_k=8,
            num_tokens=160,
            rate_set=(),
            bits=4,
            csf_inline_scales=True,
            alphabet="e4m3",
        ),
        dict(
            num_experts=64,
            hidden_size=4096,
            intermediate_size=512,
            top_k=8,
            num_tokens=160,
            rate_set=(),
            bits=4,
            csf_inline_scales=False,
            alphabet="e2m1",
        ),
    ],
)
def test_sm121_grouped_boundaries_stay_at_policy_tile(query_kwargs: dict) -> None:
    query = _make_query(**query_kwargs)
    routed = min(int(query.num_tokens), int(query.direct_tokens)) * int(query.top_k)
    expected = P8LaunchConfig(rp2_stride=default_rp2_stride(routed))
    cfg = P8_TUNING.default_config(query, _SM121)
    assert cfg == expected
    P8_TUNING.validate_config(query, cfg, _SM121)
    assert cfg in [choice for _, choice in P8_TUNING.choices(query, _SM121)]


@pytest.mark.parametrize(
    "device",
    [
        None,
        _SM120,
        _SM103,
        _SM89,
        SimpleNamespace(compute_capability=(12, 0), sm_count=188),
        SimpleNamespace(),
    ],
)
def test_non_sm121_and_none_devices_are_unchanged(device) -> None:
    direct_q = _make_query(
        num_experts=384,
        hidden_size=5120,
        intermediate_size=1152,
        top_k=6,
        num_tokens=8,
        csf_inline_scales=True,
        alphabet="e2m1",
    )
    grouped_q = _make_query(
        num_experts=64,
        hidden_size=4096,
        intermediate_size=1024,
        top_k=8,
        num_tokens=256,
        csf_inline_scales=True,
        alphabet="e2m1",
    )
    for query in (direct_q, grouped_q):
        routed = min(int(query.num_tokens), int(query.direct_tokens)) * int(query.top_k)
        expected = P8LaunchConfig(rp2_stride=default_rp2_stride(routed))
        assert P8_TUNING.default_config(query, device) == expected


def test_default_config_contract_invariants_across_efforts_and_devices() -> None:
    fp = P8_TUNING.source_fingerprint
    assert len(fp) == 64
    assert all(ch in "0123456789abcdef" for ch in fp)
    assert replace(P8_TUNING).source_fingerprint == fp

    devices = (None, _SM121, _SM120, _SM103, _SM89)
    queries = (
        _make_query(
            num_experts=384,
            hidden_size=5120,
            intermediate_size=1152,
            top_k=6,
            num_tokens=1,
        ),
        _make_query(
            num_experts=256,
            hidden_size=4096,
            intermediate_size=512,
            top_k=10,
            num_tokens=24,
            direct_tokens=24,
        ),
        _make_query(
            num_experts=64,
            hidden_size=4096,
            intermediate_size=512,
            top_k=8,
            num_tokens=160,
        ),
        _make_query(
            num_experts=64,
            hidden_size=4096,
            intermediate_size=512,
            top_k=8,
            num_tokens=160,
            rate_set=(),
            bits=4,
            csf_inline_scales=True,
            alphabet="e4m3",
        ),
        _make_query(
            num_experts=128,
            hidden_size=4096,
            intermediate_size=768,
            top_k=10,
            num_tokens=256,
            csf_inline_scales=False,
            alphabet="e4m3",
        ),
        _make_query(
            num_experts=384,
            hidden_size=5120,
            intermediate_size=1152,
            top_k=6,
            num_tokens=512,
        ),
    )
    for base_q in queries:
        for effort in ("off", "default", "audit"):
            for mac_pin in (0, 32):
                query = replace(base_q, autotune_effort=effort, mac_pin=mac_pin)
                for dev in devices:
                    cfg = P8_TUNING.default_config(query, dev)
                    P8_TUNING.validate_config(query, cfg, dev)
                    choices = [choice for _, choice in P8_TUNING.choices(query, dev)]
                    assert cfg in choices, (query, dev, cfg)
                    configured = P8_TUNING.configure(query, device=dev, search=False)
                    assert configured.default == cfg
                    assert configured.pinned is None
                    assert configured.space is None


def _require_sm12x() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required")
    if torch.cuda.get_device_capability()[0] != 12:
        pytest.skip("SM12x GPU required")
    return torch.device("cuda")


def _build_per_expert_csf_sidecar(
    *,
    experts: int,
    hidden: int,
    intermediate: int,
    rates_order: tuple[str, ...],
    alphabet: str,
    exc_rate: float = 0.05,
):
    from b12x.moe._shared.p8.p8_coupled_scales import tensor_sha256
    from b12x.moe._shared.p8.rates import (
        CSF_ROW_BASE_ENCODING,
        PAIR_MIX_INCREMENT,
        PAIR_MIX_MULTIPLIER,
        PER_EXPERT_SCHEMA_V2,
        RATE_CODE,
        RATE_TILE_U32,
    )
    from tests.experimental.b12x.moe.test_trellismx_p8_dsv41_csf_e2m1 import (
        _encode_row_base_csf,
    )

    gen = torch.Generator(device="cpu").manual_seed(137)
    counts = {r: 0 for r in ("k2", "p25", "k3", "k4")}
    expert_rate = torch.empty(experts, dtype=torch.uint8)
    expert_slot = torch.empty(experts, dtype=torch.uint16)
    for e in range(experts):
        r = rates_order[e % len(rates_order)]
        expert_rate[e] = RATE_CODE[r]
        expert_slot[e] = counts[r]
        counts[r] += 1

    def _scales(shape: tuple[int, ...]) -> torch.Tensor:
        base = torch.full(shape, 121, dtype=torch.uint8)
        delta = torch.randint(0, 2, shape, generator=gen, dtype=torch.int32).to(
            torch.uint8
        )
        plane = base + delta
        mask = torch.rand(shape, generator=gen) < exc_rate
        exc_vals = torch.randint(123, 129, shape, generator=gen, dtype=torch.int32).to(
            torch.uint8
        )
        return torch.where(mask, exc_vals, plane)

    w13_scale = _scales((experts, 2 * intermediate, hidden // 32))
    w2_scale = _scales((experts, hidden, intermediate // 32))
    w13_rb, w13_bp, w13_ex, w13_ei = _encode_row_base_csf(w13_scale)
    w2_rb, w2_bp, w2_ex, w2_ei = _encode_row_base_csf(w2_scale)

    tensors: dict[str, torch.Tensor] = {
        "expert_rate_u8": expert_rate,
        "expert_slot_u16": expert_slot,
        "w13_scale_csf_base": w13_rb,
        "w13_scale_csf_bitplane": w13_bp,
        "w13_scale_csf_exceptions": w13_ex,
        "w13_scale_csf_exc_index": w13_ei,
        "w2_scale_csf_base": w2_rb,
        "w2_scale_csf_bitplane": w2_bp,
        "w2_scale_csf_exceptions": w2_ex,
        "w2_scale_csf_exc_index": w2_ei,
        "gate_up_suh_fp16": torch.ones(hidden, dtype=torch.float16),
        "intermediate_scales_fp16": torch.ones(
            (experts, 3 * intermediate), dtype=torch.float16
        ),
        "down_svh_fp16": torch.ones(hidden, dtype=torch.float16),
        "coupled_sign_draw_u8": torch.zeros(experts, dtype=torch.uint8),
    }
    for rate in rates_order:
        cnt = counts[rate]
        if cnt == 0:
            continue
        words = 2 * RATE_TILE_U32[rate]
        tensors[f"w13_trellis_{rate}"] = torch.randint(
            -32768,
            32767,
            (2, cnt, hidden // 16, intermediate // 16, words),
            generator=gen,
            dtype=torch.int16,
        )
        tensors[f"w2_trellis_{rate}"] = torch.randint(
            -32768,
            32767,
            (cnt, intermediate // 16, hidden // 16, words),
            generator=gen,
            dtype=torch.int16,
        )
    metadata: dict[str, str] = {
        "schema": PER_EXPERT_SCHEMA_V2,
        "layer": "0",
        "rank": "0",
        "tp_size": "2",
        "world_size": "2",
        "law": "procedural-npk",
        "alphabet": alphabet,
        "compander_scale": "1.4" if alphabet == "e2m1" else "2.0",
        "scale": "ue8m0-k32",
        "pair_mix_multiplier": str(PAIR_MIX_MULTIPLIER),
        "pair_mix_increment": str(PAIR_MIX_INCREMENT),
        "rate_set": ",".join(rates_order),
        "rate_assignment_sha256": "b" * 64,
        "csf_encoding": CSF_ROW_BASE_ENCODING,
        "sha256_w13_scale_ue8m0": tensor_sha256(w13_scale),
        "sha256_w2_scale_ue8m0": tensor_sha256(w2_scale),
        **{f"experts_{rate}": str(count) for rate, count in counts.items()},
    }
    for name in ("gate_up_suh_fp16", "intermediate_scales_fp16", "down_svh_fp16"):
        metadata[f"sha256_{name}"] = tensor_sha256(tensors[name])
    return tensors, metadata


def test_sm121_direct_csf_default_nan_init_parity_cuda() -> None:
    """SM121 direct inline-CSF default (fc1_warps=8) matches serving 4-warp output on NaN-initialized buffers."""
    dev = _require_sm12x()
    from b12x.moe._shared.p8.options import P8RuntimeOptions
    from b12x.moe._shared.p8.p8_native_kernel import (
        P8NativeTPMoE,
        P8TensorSource,
        compile_p8_programs,
    )
    from b12x.preparation import detect_device

    experts, hidden, intermediate, topk, tokens = 256, 2048, 512, 8, 4
    rates = ("k2", "k3", "k4")
    tensors, metadata = _build_per_expert_csf_sidecar(
        experts=experts,
        hidden=hidden,
        intermediate=intermediate,
        rates_order=rates,
        alphabet="e2m1",
    )
    opts = P8RuntimeOptions(
        compact_scale_storage=True,
        compact_input_storage=True,
        csf_inline_scales=True,
    )
    rt = P8NativeTPMoE(
        P8TensorSource(tensors, metadata),
        device=dev,
        tp_rank=0,
        world_size=2,
        layer=0,
        topk=topk,
        hidden=hidden,
        intermediate=intermediate,
        options=opts,
    )
    query = _make_query(
        num_experts=experts,
        hidden_size=hidden,
        intermediate_size=intermediate,
        top_k=topk,
        num_tokens=tokens,
        rate_set=rates,
        csf_inline_scales=True,
        alphabet="e2m1",
    )
    base_cfg = P8_TUNING.default_config(query, None)
    dev_id = detect_device(dev).identity
    sm121_id = dev_id if dev_id.compute_capability == (12, 1) else _SM121
    sm121_cfg = P8_TUNING.default_config(query, sm121_id)
    assert base_cfg.fc1_warps == 4
    assert sm121_cfg.fc1_warps == 8

    for cfg in (base_cfg, sm121_cfg):
        rt.install_compiled_programs(
            compile_p8_programs(rt.launch_spec(cfg), tokens, 0), tokens, cfg
        )
    torch.manual_seed(2026)
    x = torch.randn(tokens, hidden, device=dev, dtype=torch.bfloat16) * 0.25
    ids = (
        torch.stack([torch.randperm(experts, device=dev)[:topk] for _ in range(tokens)])
        .to(torch.int32)
        .contiguous()
    )
    w = torch.softmax(
        torch.randn(tokens, topk, device=dev, dtype=torch.float32), dim=-1
    ).contiguous()

    (sp_base,) = rt.scratch_specs(dev, tokens, base_cfg)
    (sp_sm121,) = rt.scratch_specs(dev, tokens, sm121_cfg)
    out_base = torch.full_like(x, float("nan"))
    out_sm121 = torch.full_like(x, float("nan"))
    rt(
        x,
        w,
        ids,
        out=out_base,
        scratch=torch.full((sp_base.nbytes,), 0x5A, dtype=torch.uint8, device=dev),
        config=base_cfg,
    )
    rt(
        x,
        w,
        ids,
        out=out_sm121,
        scratch=torch.full((sp_sm121.nbytes,), 0x5A, dtype=torch.uint8, device=dev),
        config=sm121_cfg,
    )
    torch.cuda.synchronize()

    assert torch.isfinite(out_base).all()
    assert torch.isfinite(out_sm121).all()
    rms = float(out_base.float().pow(2).mean().sqrt().item())
    assert rms > 0.05
    assert float((out_base.float() - out_sm121.float()).abs().max().item()) == 0.0


def test_sm121_grouped_m64_default_nan_init_parity_cuda() -> None:
    """SM121 grouped M <= 256 default (grouped_tile_m=64) matches policy M32 output on NaN-initialized buffers."""
    dev = _require_sm12x()
    from b12x.moe._shared.p8.options import P8RuntimeOptions
    from b12x.moe._shared.p8.p8_native_kernel import (
        P8NativeTPMoE,
        P8TensorSource,
        compile_p8_programs,
    )
    from b12x.preparation import detect_device

    experts, hidden, intermediate, topk, tokens = 64, 4096, 512, 8, 160
    rates = ("k2", "k3", "k4")
    tensors, metadata = _build_per_expert_csf_sidecar(
        experts=experts,
        hidden=hidden,
        intermediate=intermediate,
        rates_order=rates,
        alphabet="e2m1",
    )
    opts = P8RuntimeOptions(
        compact_scale_storage=True,
        compact_input_storage=True,
        csf_inline_scales=True,
    )
    rt = P8NativeTPMoE(
        P8TensorSource(tensors, metadata),
        device=dev,
        tp_rank=0,
        world_size=2,
        layer=0,
        topk=topk,
        hidden=hidden,
        intermediate=intermediate,
        options=opts,
    )
    query = _make_query(
        num_experts=experts,
        hidden_size=hidden,
        intermediate_size=intermediate,
        top_k=topk,
        num_tokens=tokens,
        rate_set=rates,
        csf_inline_scales=True,
        alphabet="e2m1",
    )
    base_cfg = P8_TUNING.default_config(query, None)
    dev_id = detect_device(dev).identity
    sm121_id = dev_id if dev_id.compute_capability == (12, 1) else _SM121
    sm121_cfg = P8_TUNING.default_config(query, sm121_id)
    assert base_cfg.grouped_tile_m == 0
    assert sm121_cfg.grouped_tile_m == 64

    for cfg in (base_cfg, sm121_cfg):
        rt.install_compiled_programs(
            compile_p8_programs(rt.launch_spec(cfg), tokens, 0), tokens, cfg
        )
    torch.manual_seed(2027)
    x = torch.randn(tokens, hidden, device=dev, dtype=torch.bfloat16) * 0.25
    ids = (
        torch.stack([torch.randperm(experts, device=dev)[:topk] for _ in range(tokens)])
        .to(torch.int32)
        .contiguous()
    )
    w = torch.softmax(
        torch.randn(tokens, topk, device=dev, dtype=torch.float32), dim=-1
    ).contiguous()

    (sp_base,) = rt.scratch_specs(dev, tokens, base_cfg)
    (sp_sm121,) = rt.scratch_specs(dev, tokens, sm121_cfg)
    out_base = torch.full_like(x, float("nan"))
    out_sm121 = torch.full_like(x, float("nan"))
    rt(
        x,
        w,
        ids,
        out=out_base,
        scratch=torch.full((sp_base.nbytes,), 0x5A, dtype=torch.uint8, device=dev),
        config=base_cfg,
    )
    rt(
        x,
        w,
        ids,
        out=out_sm121,
        scratch=torch.full((sp_sm121.nbytes,), 0x5A, dtype=torch.uint8, device=dev),
        config=sm121_cfg,
    )
    torch.cuda.synchronize()

    assert torch.isfinite(out_base).all()
    assert torch.isfinite(out_sm121).all()
    rms = float(out_base.float().pow(2).mean().sqrt().item())
    assert rms > 0.05
    assert float((out_base.float() - out_sm121.float()).abs().max().item()) == 0.0
