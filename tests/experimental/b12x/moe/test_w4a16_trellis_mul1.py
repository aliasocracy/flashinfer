"""CPU contracts and GPU independent-reference parity tests for EXL3 MUL1."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from b12x.gemm import trellis_linear
from b12x.gemm.trellis_linear._preparation import _lut_memory
from b12x.gemm.trellis_linear._tuning import (
    TUNING as TRELLIS_LINEAR_TUNING,
    TrellisQuery,
)
from b12x.moe import fused_moe
from b12x.moe._shared.kernels.w4a16.exl3 import (
    prepare_exl3_moe_weights,
    read_exl3_layer,
    read_exl3_manifest,
)
from b12x.moe._shared.kernels.w4a16.exl3_synth import (
    Exl3SynthConfig,
    write_exl3_checkpoint,
)
from b12x.moe._shared.kernels.w4a16.kernel import config as w4a16_config
from b12x.moe._shared.kernels.w4a16.kernel import execution as w4a16_execution
from b12x.moe._shared.kernels.w4a16.kernel import fused_launch as w4a16_fused_launch
from b12x.moe._shared.kernels.w4a16.kernel.fused import W4A16FusedMoeKernel
from b12x.moe._shared.kernels.w4a16.kernel.gemm import W4A16GemmKernel
from b12x.moe._shared.kernels.w4a16.mixed_trellis import (
    compile_mixed_trellis3,
)
from b12x.moe._shared.kernels.w4a16.host import make_w4a16_packed_buffers
from b12x.moe._shared.kernels.w4a16.prepare import (
    _trellis256_marker_codebook,
    prepare_trellis256_moe_weights,
)
from b12x.moe._shared.trellis_codebooks import (
    CODEBOOKS,
    CODEBOOK_SENTINELS,
    LUT_E4M3,
    LUT_FP16,
    MCG,
    MCG_MULTIPLIER,
    MUL1,
    MUL1_MULTIPLIER,
    PROCEDURAL_NPK,
    codebook_requires_lut,
    normalize_codebook,
    normalize_w4a8_arm_codebook,
    validate_codebook_bits,
)
from b12x.moe.checkpoints.exl3 import trellis_from_exl3
from b12x.moe.fused_moe import (
    ActivationMode,
    ActivationSpec,
    MoEGeometry,
    TrellisConfig,
    TrellisSource,
)
from b12x.moe.fused_moe.config import TrellisCodebook
from b12x.preparation import DeviceIdentity, PreparedCall, PreparationSession

_MUL1_MULT = np.uint64(0x83DCD12D)
_MUL1_K_INV = np.array([0x1EEE], dtype=np.uint16).view(np.float16)[0]
_MUL1_K_BIAS = np.array([0xC931], dtype=np.uint16).view(np.float16)[0]


def _sm12x_available() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return major == 12 and minor in (0, 1)


requires_sm12x = pytest.mark.skipif(
    not _sm12x_available(), reason="requires an SM120/SM121 GPU"
)


def _decode_mul1_fp16_numpy(states: np.ndarray) -> np.ndarray:
    """Independent pure-NumPy ExLlamaV3 cb==2 MUL1 decode (exact FP16).

    Computes ``p = (state * 0x83DCD12D) mod 2^32``, sums the four unsigned bytes
    into ``0x6400`` (exact FP16 ``1024 + byte_sum``), and evaluates the fused
    multiply-add ``fma(h, 0x1eee, 0xc931)`` in exact FP64 before rounding once
    to IEEE-754 FP16.
    """
    product = ((states.astype(np.uint64) * _MUL1_MULT) & np.uint64(0xFFFFFFFF)).astype(
        np.uint32
    )
    byte_sum = (
        (product & np.uint32(0xFF))
        + ((product >> np.uint32(8)) & np.uint32(0xFF))
        + ((product >> np.uint32(16)) & np.uint32(0xFF))
        + ((product >> np.uint32(24)) & np.uint32(0xFF))
    )
    acc_fp16 = (byte_sum + np.uint32(0x6400)).astype(np.uint16).view(np.float16)
    exact = acc_fp16.astype(np.float64) * np.float64(_MUL1_K_INV) + np.float64(
        _MUL1_K_BIAS
    )
    return exact.astype(np.float16)


def _mul1_lut_fp16_torch(device: torch.device) -> torch.Tensor:
    """All 65,536 MUL1 FP16 codewords from the independent NumPy reference."""
    states = np.arange(65536, dtype=np.uint32)
    decoded = _decode_mul1_fp16_numpy(states)
    return torch.from_numpy(decoded.copy()).to(device=device)


def _reconstruct_mul1_native_matrix(
    trellis: torch.Tensor,
    *,
    codebook_lut: torch.Tensor,
    compute_dtype: torch.dtype,
) -> torch.Tensor:
    """Reconstruct ``[K, N]`` weight matrix from native ``[K/16, N/16, 16*bits]`` i16 tiles."""
    device = trellis.device
    k_tiles, n_tiles, tile_i16 = trellis.shape
    bits = tile_i16 // 16
    width = 8 * bits
    words = (
        trellis.view(torch.uint16).to(torch.int64).reshape(k_tiles, n_tiles, width, 2)
    )
    tile_u32 = words[..., 0] | (words[..., 1] << 16)

    # Compute all 256 cyclic 16-bit windows per tile vectorized.
    idx = torch.arange(256, device=device, dtype=torch.int64)
    end_bit = (idx + 257) * bits
    start_bit = end_bit - 16
    first_word = (start_bit // 32) % width
    last_word = ((end_bit - 1) // 32) % width
    shift = (end_bit - 1) // 32 * 32 + 32 - end_bit

    first = tile_u32[:, :, first_word]
    last = tile_u32[:, :, last_word]
    merged = (first << 32) | last
    states = (merged >> shift) & 0xFFFF
    vals = codebook_lut[states].to(compute_dtype)

    # Map lane*8 + j -> (n_local, k_local) matching EXL3 m16n8k16 B-fragment layout.
    lanes = idx // 8
    j = idx % 8
    r = lanes % 4
    n_local = 2 * (lanes // 8) + ((lanes >> 2) & 1) + torch.where(j >= 4, 8, 0)
    k_offsets = torch.stack((2 * r, 2 * r + 1, 2 * r + 8, 2 * r + 9), dim=-1)
    k_local = k_offsets[torch.arange(256, device=device), j % 4]

    blocks = torch.empty((k_tiles, n_tiles, 16, 16), dtype=compute_dtype, device=device)
    blocks[:, :, k_local, n_local] = vals
    return blocks.permute(0, 2, 1, 3).reshape(k_tiles * 16, n_tiles * 16).contiguous()


def _hadamard_matrix(order: int, device: torch.device) -> torch.Tensor:
    h = torch.ones((1, 1), dtype=torch.float64)
    while h.shape[0] < order:
        h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
    return (h / (order**0.5)).to(device=device, dtype=torch.float32)


def _apply_h128(x: torch.Tensor, h128: torch.Tensor) -> torch.Tensor:
    shape = x.shape
    return (x.reshape(-1, shape[-1] // 128, 128).float() @ h128).reshape(shape)


def _reference_full_rotation_mul1_moe(
    x: torch.Tensor,
    *,
    w13_proj: torch.Tensor,
    w2: torch.Tensor,
    gate_suh: torch.Tensor,
    up_suh: torch.Tensor,
    intermediate_rotations: torch.Tensor,
    down_svh: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    compute_dtype: torch.dtype,
) -> torch.Tensor:
    """Independent FP32 full-rotation SwiGLU MoE reference over routed experts."""
    device = x.device
    m, hidden = x.shape
    intermediate = intermediate_rotations.shape[1] // 3
    h128 = _hadamard_matrix(128, device)
    lut = _mul1_lut_fp16_torch(device)

    gate_svh = intermediate_rotations[:, :intermediate]
    up_svh = intermediate_rotations[:, intermediate : 2 * intermediate]
    down_suh = intermediate_rotations[:, 2 * intermediate :]

    x_f32 = x.float()
    out = torch.zeros((m, hidden), dtype=torch.float32, device=device)

    unique_experts = sorted({int(e) for e in topk_ids.reshape(-1).tolist()})
    w_gate_cache: dict[int, torch.Tensor] = {}
    w_up_cache: dict[int, torch.Tensor] = {}
    w_down_cache: dict[int, torch.Tensor] = {}
    for e in unique_experts:
        w_gate_cache[e] = _reconstruct_mul1_native_matrix(
            w13_proj[0, e], codebook_lut=lut, compute_dtype=compute_dtype
        ).float()
        w_up_cache[e] = _reconstruct_mul1_native_matrix(
            w13_proj[1, e], codebook_lut=lut, compute_dtype=compute_dtype
        ).float()
        w_down_cache[e] = _reconstruct_mul1_native_matrix(
            w2[e], codebook_lut=lut, compute_dtype=compute_dtype
        ).float()

    for t in range(m):
        xt = x_f32[t : t + 1]
        for slot in range(topk_ids.shape[1]):
            e = int(topk_ids[t, slot].item())
            w_scale = float(topk_weights[t, slot].item())
            g_suh = gate_suh[0 if gate_suh.shape[0] == 1 else e].float()
            u_suh = up_suh[0 if up_suh.shape[0] == 1 else e].float()
            d_svh = down_svh[0 if down_svh.shape[0] == 1 else e].float()

            xg = _apply_h128(xt * g_suh, h128)
            xu = _apply_h128(xt * u_suh, h128)
            yg = _apply_h128(xg @ w_gate_cache[e], h128) * gate_svh[e].float()
            yu = _apply_h128(xu @ w_up_cache[e], h128) * up_svh[e].float()
            act = torch.nn.functional.silu(yg) * yu
            xd = _apply_h128(act * down_suh[e].float(), h128)
            yd = _apply_h128(xd @ w_down_cache[e], h128) * d_svh
            out[t] += w_scale * yd[0]

    return out


# ---------------------------------------------------------------------------
# CPU Contract Tests (CUDA_VISIBLE_DEVICES="" safe)
# ---------------------------------------------------------------------------


def test_mul1_codebook_registry_and_sentinels() -> None:
    assert MUL1 in CODEBOOKS
    assert CODEBOOK_SENTINELS[MUL1_MULTIPLIER] == MUL1
    assert normalize_codebook("mul1") == MUL1
    assert normalize_codebook(" MUL1 ") == MUL1
    assert normalize_codebook(0x83DCD12D) == MUL1
    assert normalize_codebook(0xCBAC1FED) == MCG

    assert codebook_requires_lut(MUL1) is False
    assert codebook_requires_lut(MCG) is False
    assert codebook_requires_lut(PROCEDURAL_NPK) is False
    assert codebook_requires_lut(LUT_E4M3) is True
    assert codebook_requires_lut(LUT_FP16) is True

    for bits in (2, 3, 4, 5, 6):
        validate_codebook_bits(MUL1, bits)

    with pytest.raises(ValueError, match="W4A8 trellis arm"):
        normalize_w4a8_arm_codebook(MUL1)


def test_mul1_marker_validation() -> None:
    mul1_u32 = torch.tensor(MUL1_MULTIPLIER, dtype=torch.uint32)
    mul1_i32 = mul1_u32.view(torch.int32)
    mcg_u32 = torch.tensor(MCG_MULTIPLIER, dtype=torch.uint32)

    assert _trellis256_marker_codebook(mcg=None, mul1=mul1_u32, codebook=None) == MUL1
    assert _trellis256_marker_codebook(mcg=None, mul1=mul1_i32, codebook="mul1") == MUL1
    assert _trellis256_marker_codebook(mcg=None, mul1=None, codebook="mul1") == MUL1
    assert (
        _trellis256_marker_codebook(mcg=None, mul1=None, codebook=MUL1_MULTIPLIER)
        == MUL1
    )

    with pytest.raises(ValueError, match="mul1_e4m3"):
        _trellis256_marker_codebook(mcg=None, mul1_e4m3=mul1_u32, codebook=None)

    with pytest.raises(ValueError, match="mutually exclusive"):
        _trellis256_marker_codebook(mcg=mcg_u32, mul1=mul1_u32, codebook=None)

    with pytest.raises(ValueError, match="expected 'mul1'"):
        _trellis256_marker_codebook(mcg=None, mul1=mcg_u32, codebook=None)

    with pytest.raises(ValueError, match="expected 'mcg'"):
        _trellis256_marker_codebook(mcg=mul1_u32, mul1=None, codebook=None)

    with pytest.raises(ValueError, match="disagrees"):
        _trellis256_marker_codebook(mcg=None, mul1=mul1_u32, codebook="mcg")


def _mul1_trellis_config(
    *, granularity: str = "uniform", expert_kind: str = "none"
) -> TrellisConfig:
    expert: dict[str, object] = {"kind": "none"}
    if expert_kind == "intermediate_hadamard":
        expert = {
            "kind": "intermediate_hadamard",
            "pre_block_size": 512,
            "post_block_size": 128,
            "sign_pattern_granularity": "per_expert",
        }
    return TrellisConfig.from_dict(
        {
            "version": 2,
            "codebook": "mul1",
            "rate": {"granularity": granularity},
            "scale": {
                "input_scales": {"vectors": "per_expert", "gains": "none"},
                "intermediate_scales": {"vectors": "per_expert", "gains": "none"},
                "output_scales": {"vectors": "per_expert", "gains": "none"},
            },
            "transform": {
                "projection": {"kind": "scaled_hadamard", "block_size": 128},
                "expert": expert,
            },
        }
    )


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6])
def test_mul1_fused_moe_plan_and_compile_key_isolation(bits: int) -> None:
    cfg = _mul1_trellis_config()
    assert cfg.codebook is TrellisCodebook.MUL1
    assert cfg.to_dict()["codebook"] == "mul1"

    source = TrellisSource(config=cfg, uniform_bits=bits)
    # DeepSeek-V4.1 TP=2 geometry (I=1152 is 128-aligned, not 256-aligned).
    geom = MoEGeometry(num_experts=384, hidden_size=5120, intermediate_size=1152)
    act = ActivationSpec(
        mode=ActivationMode.A16, nonlinearity="silu", io_dtype=torch.bfloat16
    )
    plan = fused_moe.plan_weights(source=source, activation=act, geometry=geom)
    assert plan._impl.trellis_codebook == MUL1
    assert plan._impl.trellis_bits == bits
    assert plan._impl.trellis_tile_config == (64, 128, 64, 128)

    # 256-aligned shapes retain the standard (64, 256, 64, 256) tile config.
    geom_256 = MoEGeometry(num_experts=16, hidden_size=1024, intermediate_size=512)
    plan_256 = fused_moe.plan_weights(source=source, activation=act, geometry=geom_256)
    assert plan_256._impl.trellis_tile_config == (64, 256, 64, 256)

    # Compile-cache keys for mul1 and mcg must be distinct.
    k_mul1 = W4A16GemmKernel(
        size_m=8,
        size_n=512,
        size_k=512,
        num_experts=4,
        top_k=2,
        mul_topk_weights=False,
        tile_n=128,
        tile_k=64,
        moe_block_size=8,
        max_m_blocks=2,
        element_dtype="fp16",
        weight_layout="trellis_t256",
        scale_format="e4m3_k32",
        w13_layout="packed",
        trellis_bits=bits,
        trellis_codebook=MUL1,
    )
    k_mcg = W4A16GemmKernel(
        size_m=8,
        size_n=512,
        size_k=512,
        num_experts=4,
        top_k=2,
        mul_topk_weights=False,
        tile_n=128,
        tile_k=64,
        moe_block_size=8,
        max_m_blocks=2,
        element_dtype="fp16",
        weight_layout="trellis_t256",
        scale_format="e4m3_k32",
        w13_layout="packed",
        trellis_bits=bits,
        trellis_codebook=MCG,
    )
    assert k_mul1.__cache_key__ != k_mcg.__cache_key__

    f_mul1 = W4A16FusedMoeKernel(
        size_m=8,
        hidden_size=512,
        intermediate_size=256,
        num_experts=4,
        top_k=2,
        activation="silu",
        apply_router_weight_on_input=False,
        zero_fc2_output=False,
        fc1_tile_n=128,
        fc1_tile_k=64,
        fc2_tile_n=128,
        fc2_tile_k=64,
        moe_block_size=8,
        max_m_blocks=2,
        element_dtype="fp16",
        weight_layout="trellis_t256",
        scale_format="e4m3_k32",
        w13_layout="packed",
        trellis_bits=bits,
        trellis_codebook=MUL1,
    )
    f_mcg = W4A16FusedMoeKernel(
        size_m=8,
        hidden_size=512,
        intermediate_size=256,
        num_experts=4,
        top_k=2,
        activation="silu",
        apply_router_weight_on_input=False,
        zero_fc2_output=False,
        fc1_tile_n=128,
        fc1_tile_k=64,
        fc2_tile_n=128,
        fc2_tile_k=64,
        moe_block_size=8,
        max_m_blocks=2,
        element_dtype="fp16",
        weight_layout="trellis_t256",
        scale_format="e4m3_k32",
        w13_layout="packed",
        trellis_bits=bits,
        trellis_codebook=MCG,
    )
    assert f_mul1.__cache_key__ != f_mcg.__cache_key__
    assert f_mul1.lut_e4m3_smem is False
    assert f_mul1.trellis_direct_lut is False


def test_mul1_unsupported_paths_fail_closed() -> None:
    cfg = _mul1_trellis_config()

    with pytest.raises(ValueError, match="procedural_npk"):
        TrellisSource(config=cfg, uniform_bits=3, source_format="trellismx")

    proj_cfg = _mul1_trellis_config(granularity="per_expert_projection")
    with pytest.raises(ValueError, match="mcg codebook"):
        fused_moe.plan_weights(
            source=TrellisSource(config=proj_cfg),
            activation=ActivationSpec(
                mode=ActivationMode.A16, nonlinearity="silu", io_dtype=torch.bfloat16
            ),
            geometry=MoEGeometry(num_experts=8, hidden_size=512, intermediate_size=256),
        )

    had_cfg = _mul1_trellis_config(expert_kind="intermediate_hadamard")
    with pytest.raises(NotImplementedError, match="lut_e4m3"):
        fused_moe.plan_weights(
            source=TrellisSource(config=had_cfg, uniform_bits=3),
            activation=ActivationSpec(
                mode=ActivationMode.A16, nonlinearity="silu", io_dtype=torch.bfloat16
            ),
            geometry=MoEGeometry(num_experts=8, hidden_size=512, intermediate_size=256),
        )

    with pytest.raises(ValueError, match="only the MCG codebook"):
        compile_mixed_trellis3(
            size_m=1,
            hidden_size=512,
            intermediate_size=256,
            top_k=2,
            tier0_num_experts=2,
            tier1_num_experts=2,
            tier2_num_experts=2,
            tier0_bits=3,
            tier1_bits=4,
            tier2_bits=5,
            trellis_codebook=MUL1,
            max_m_blocks=2,
            force_tile_config=(128, 128, 128, 128),
            sms=120,
            max_shared_mem=w4a16_config._DEFAULT_MAX_SHARED_MEM,
        )


def test_mul1_trellis_linear_tuning_and_zero_lut_memory() -> None:
    device = DeviceIdentity("nvidia", (12, 1), 48, "SM121")
    for layout in ("native", "p24_k", "p33_k", "p24_n", "p33_n"):
        paired = layout != "native"
        axis = layout[-1] if paired else None
        bit_list = (3,) if paired else (2, 3, 4, 5, 6)
        for bits in bit_list:
            q = TrellisQuery(
                max_rows=16,
                in_features=256 if axis == "k" else 1024,
                out_features=256 if axis == "n" else 1024,
                input_dtype="float16",
                compute_dtype="float16",
                output_dtype="float16",
                codebook=MUL1,
                bits=bits,
                weight_layout=layout,
                pair_kind=layout[:3].upper() if paired else None,
                rate_axis=axis,
            )
            assert _lut_memory(q, device) is None
            default = TRELLIS_LINEAR_TUNING.default_config(q, device)
            for effort in ("off", "default", "audit"):
                active = replace(q, autotune_effort=effort)
                choices = {
                    cfg for _, cfg in TRELLIS_LINEAR_TUNING.choices(active, device)
                }
                assert default in choices
                if effort == "off":
                    assert choices == {default}


@pytest.mark.parametrize("bits", [2, 3, 4])
def test_mul1_exl3_checkpoint_cpu_roundtrip(tmp_path, bits: int) -> None:
    cfg = Exl3SynthConfig(
        codebook=MUL1,
        num_experts=4,
        hidden_size=256,
        intermediate_size=256,
        moe_layer_indices=(0,),
        bits=bits,
        per_expert_input_rotations=True,
        extent_alignment_slots=4,
        seed=10 + bits,
    )
    manifest = write_exl3_checkpoint(tmp_path, cfg)
    reloaded = read_exl3_manifest(tmp_path)
    assert reloaded == manifest
    assert reloaded.codebook == MUL1
    assert reloaded.codebook_seed == MUL1_MULTIPLIER

    layer = read_exl3_layer(
        tmp_path, reloaded, 0, first_slot=0, slot_count=8, verify_sha=True
    )
    source, weights = trellis_from_exl3(layer)
    assert source.config.codebook is TrellisCodebook.MUL1
    assert source.uniform_bits == bits
    assert int(weights.rate.item()) == bits * 17


# ---------------------------------------------------------------------------
# GPU Parity & CUDA-Graph Tests (SM120/SM121)
# ---------------------------------------------------------------------------


@requires_sm12x
@pytest.mark.parametrize("use_stream", [False, True])
@pytest.mark.parametrize("to_bf16", [False, True])
def test_mul1_intrinsic_bit_exact_all_65536_states(
    use_stream: bool, to_bf16: bool
) -> None:
    """Verify PTX MUL1 intrinsics bit-for-bit across all 65,536 16-bit states."""
    import cutlass
    import cutlass.cute as cute
    from cutlass import Int32, Uint32
    from b12x._lib.intrinsics.trellis import (
        packed_dequant_mul1_stream_to_bfloat2x4,
        packed_dequant_mul1_stream_to_half2x4,
        packed_dequant_mul1_to_bfloat2x4,
        packed_dequant_mul1_to_half2x4,
    )
    from b12x.moe._shared.kernels.w4a16.kernel.execution import current_cuda_stream

    # Construct 65,536 states using bits=2 so every 16-bit state appears as w7
    # (low 16 bits of win_a / stream_lo) and also verify w0..w6 extraction by
    # packing known random 32-bit/64-bit inputs covering all 8 lanes.
    device = torch.device("cuda", torch.cuda.current_device())
    n_groups = 65536
    states = torch.arange(n_groups, dtype=torch.int64, device=device)
    # Put state s in w7 (bits 0..15 of word0); fill upper bits with deterministic mix
    # so w6..w0 exercise non-trivial shift extractions across all 8 outputs.
    rng = torch.Generator(device="cpu").manual_seed(0x83DCD12D)
    hi_bits = torch.randint(
        0, 1 << 16, (n_groups,), generator=rng, dtype=torch.int64
    ).to(device)
    word0 = (states | (hi_bits << 16)).to(torch.uint32)
    word1 = torch.randint(0, 1 << 32, (n_groups,), generator=rng, dtype=torch.int64).to(
        device=device, dtype=torch.uint32
    )

    bits = 6 if use_stream else 3
    out_u32 = torch.full((n_groups, 4), 0x7E007E00, dtype=torch.uint32, device=device)

    @cute.kernel
    def _probe_kernel(w0, w1, out):
        tid = (
            cute.arch.thread_idx()[0]
            + cute.arch.block_idx()[0] * cute.arch.block_dim()[0]
        )
        if tid < Int32(n_groups):
            a = Uint32(w0[tid])
            b = Uint32(w1[tid])
            if cutlass.const_expr(use_stream):
                if cutlass.const_expr(to_bf16):
                    o0, o1, o2, o3 = packed_dequant_mul1_stream_to_bfloat2x4(a, b, bits)
                else:
                    o0, o1, o2, o3 = packed_dequant_mul1_stream_to_half2x4(a, b, bits)
            else:
                if cutlass.const_expr(to_bf16):
                    o0, o1, o2, o3 = packed_dequant_mul1_to_bfloat2x4(a, b, bits)
                else:
                    o0, o1, o2, o3 = packed_dequant_mul1_to_half2x4(a, b, bits)
            out[tid, 0] = o0
            out[tid, 1] = o1
            out[tid, 2] = o2
            out[tid, 3] = o3

    @cute.jit
    def _launch(w0, w1, out, stream):
        _probe_kernel(w0, w1, out).launch(
            grid=(n_groups // 256, 1, 1), block=(256, 1, 1), stream=stream
        )

    compiled = cute.compile(
        _launch,
        cute.runtime.from_dlpack(word0, assumed_align=16),
        cute.runtime.from_dlpack(word1, assumed_align=16),
        cute.runtime.from_dlpack(out_u32, assumed_align=16),
        current_cuda_stream(),
    )
    compiled(
        cute.runtime.from_dlpack(word0, assumed_align=16),
        cute.runtime.from_dlpack(word1, assumed_align=16),
        cute.runtime.from_dlpack(out_u32, assumed_align=16),
        current_cuda_stream(),
    )
    torch.cuda.synchronize(device)

    actual_u16 = out_u32.view(torch.uint16).reshape(n_groups, 8).cpu().numpy()

    w0_np = word0.cpu().numpy().astype(np.uint64)
    w1_np = word1.cpu().numpy().astype(np.uint64)
    expected_states = np.empty((n_groups, 8), dtype=np.uint32)
    if use_stream:
        stream64 = w0_np | (w1_np << np.uint64(32))
        for k in range(8):
            # o0=(w0,w1), ..., o3=(w6,w7), with w_{7-k} at shift k*bits
            expected_states[:, 7 - k] = (
                (stream64 >> np.uint64(k * bits)) & np.uint64(0xFFFF)
            ).astype(np.uint32)
    else:
        for k in range(4):
            expected_states[:, 7 - k] = (
                (w0_np >> np.uint64(k * bits)) & np.uint64(0xFFFF)
            ).astype(np.uint32)
            expected_states[:, 3 - k] = (
                (w1_np >> np.uint64(k * bits)) & np.uint64(0xFFFF)
            ).astype(np.uint32)

    expected_fp16 = _decode_mul1_fp16_numpy(expected_states)
    if to_bf16:
        expected_u16 = (
            torch.from_numpy(expected_fp16.copy())
            .float()
            .to(torch.bfloat16)
            .view(torch.uint16)
            .numpy()
        )
    else:
        expected_u16 = expected_fp16.view(np.uint16)

    np.testing.assert_array_equal(actual_u16, expected_u16)


def _run_mul1_moe_and_check_parity(
    *,
    m: int,
    hidden: int,
    intermediate: int,
    num_experts: int,
    top_k: int,
    bits: int,
    dtype: torch.dtype,
    tile_config: tuple[int, int, int, int],
    seed: int,
    monkeypatch: pytest.MonkeyPatch,
    check_cuda_graph: bool = False,
) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device="cpu").manual_seed(seed)

    # Assert ZERO LUT allocation/lookup for MUL1.
    def _forbid_lut(*args, **kwargs):
        raise AssertionError(f"MUL1 must not request an execution LUT: {args} {kwargs}")

    monkeypatch.setattr(w4a16_fused_launch, "_trellis256_execution_lut", _forbid_lut)

    w13 = torch.randint(
        -32768,
        32767,
        (2, num_experts, hidden // 16, intermediate // 16, 16 * bits),
        generator=gen,
        dtype=torch.int16,
    ).to(device)
    w2 = torch.randint(
        -32768,
        32767,
        (num_experts, intermediate // 16, hidden // 16, 16 * bits),
        generator=gen,
        dtype=torch.int16,
    ).to(device)

    def _scales(shape: tuple[int, ...]) -> torch.Tensor:
        return (0.75 + 0.5 * torch.rand(shape, generator=gen, dtype=torch.float32)).to(
            device=device, dtype=torch.float16
        )

    gate_suh = _scales((num_experts, hidden))
    up_suh = _scales((num_experts, hidden))
    intermediate_rotations = _scales((num_experts, 3 * intermediate))
    down_svh = _scales((num_experts, hidden))

    prepared = prepare_trellis256_moe_weights(
        w13,
        w2,
        hidden_size=hidden,
        intermediate_size=intermediate,
        num_experts=num_experts,
        activation="silu",
        fc1_tile_n=tile_config[1],
        fc2_tile_n=tile_config[3],
        params_dtype=torch.float16,
        w13_layout="trellis_t256_proj",
        trellis_bits=bits,
        codebook=MUL1,
        gate_suh=gate_suh,
        up_suh=up_suh,
        intermediate_rotations=intermediate_rotations,
        down_svh=down_svh,
        tile_config=tile_config,
    )
    assert prepared.trellis_codebook == MUL1

    x = (torch.randn((m, hidden), generator=gen, dtype=torch.float32) * 0.05).to(
        device=device, dtype=dtype
    )
    router_logits = torch.randn((m, num_experts), generator=gen, dtype=torch.float32)
    topk_vals, topk_ids = torch.topk(router_logits, k=top_k, dim=-1)
    topk_weights = torch.softmax(topk_vals, dim=-1).to(
        device=device, dtype=torch.float32
    )
    topk_ids = topk_ids.to(device=device, dtype=torch.int32)

    buffers = make_w4a16_packed_buffers(
        prepared,
        m=m,
        topk=top_k,
        dtype=torch.float16,
        device=device,
        full_rotation=True,
    )
    assert buffers.rotation_a_gate is not None
    assert buffers.rotation_a_up is not None
    output = buffers.output
    output.fill_(float("nan"))

    def _invoke() -> torch.Tensor:
        return w4a16_execution.run_w4a16_moe(
            x,
            prepared,
            topk_weights,
            topk_ids,
            activation="silu",
            intermediate_cache13=buffers.intermediate_cache13,
            intermediate_cache2=buffers.intermediate_cache2,
            output=output,
            fc1_c_tmp=buffers.fc1_c_tmp,
            fc2_c_tmp=buffers.fc2_c_tmp,
            packed_route_indices=buffers.packed_route_indices,
            block_expert_ids=buffers.block_expert_ids,
            packed_route_count=buffers.packed_route_count,
            expert_offsets=buffers.expert_offsets,
            expert_counts=buffers.expert_counts,
            intermediate_rotation_scales=prepared.intermediate_rotations,
            full_rotation=True,
            suh_gate_table=prepared.gate_suh,
            suh_up_table=prepared.up_suh,
            svh_table=prepared.down_svh,
            rotation_a_gate=buffers.rotation_a_gate,
            rotation_a_up=buffers.rotation_a_up,
        )

    actual = _invoke().clone()
    torch.cuda.synchronize(device)
    assert torch.isfinite(actual).all()

    ref = _reference_full_rotation_mul1_moe(
        x,
        w13_proj=w13,
        w2=w2,
        gate_suh=gate_suh,
        up_suh=up_suh,
        intermediate_rotations=intermediate_rotations,
        down_svh=down_svh,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        compute_dtype=torch.float16,
    )
    actual_f32 = actual.float()
    cos = torch.nn.functional.cosine_similarity(
        actual_f32.reshape(-1), ref.reshape(-1), dim=0
    ).item()
    rel_l2 = (
        torch.linalg.norm(actual_f32 - ref) / torch.linalg.norm(ref).clamp_min(1e-6)
    ).item()
    if dtype == torch.float16:
        assert cos > 0.9999, f"fp16 cosine too low: {cos} (rel_l2={rel_l2})"
        assert rel_l2 < 1.5e-2, f"fp16 rel_l2 too high: {rel_l2} (cos={cos})"
    else:
        assert cos > 0.9995, f"bf16 cosine too low: {cos} (rel_l2={rel_l2})"
        assert rel_l2 < 3.5e-2, f"bf16 rel_l2 too high: {rel_l2} (cos={cos})"

    if check_cuda_graph:
        # Warm up once more, capture into a CUDAGraph, poison output with NaN, replay.
        _invoke()
        torch.cuda.synchronize(device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _invoke()
        output.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize(device)
        assert torch.isfinite(output).all()
        torch.testing.assert_close(output, actual, atol=0.0, rtol=0.0)


@requires_sm12x
@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("m", [1, 4, 8, 32, 64, 256, 512])
def test_w4a16_mul1_moe_parity_decode_and_prefill(
    bits: int,
    dtype: torch.dtype,
    m: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _run_mul1_moe_and_check_parity(
        m=m,
        hidden=512,
        intermediate=256,
        num_experts=8,
        top_k=2,
        bits=bits,
        dtype=dtype,
        tile_config=(64, 256, 64, 256),
        seed=1000 + bits * 100 + m + (1 if dtype == torch.float16 else 0),
        monkeypatch=monkeypatch,
    )


@requires_sm12x
@pytest.mark.parametrize("bits", [2, 3, 4])
@pytest.mark.parametrize("m", [1, 8, 64])
def test_w4a16_mul1_moe_deepseek_v41_geometry_and_cuda_graph(
    bits: int,
    m: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify DeepSeek-V4.1 TP=2 (H=5120, I=1152, top_k=6) parity & CUDAGraph."""
    _run_mul1_moe_and_check_parity(
        m=m,
        hidden=5120,
        intermediate=1152,
        num_experts=16,
        top_k=6,
        bits=bits,
        dtype=torch.bfloat16,
        tile_config=(64, 128, 64, 128),
        seed=4100 + bits * 100 + m,
        monkeypatch=monkeypatch,
        check_cuda_graph=True,
    )


@requires_sm12x
def test_w4a16_mul1_moe_deepseek_v41_full_384_experts_cuda_graph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify full E=384, H=5120, I=1152, top_k=6 DeepSeek-V4.1 TP=2 layer."""
    _run_mul1_moe_and_check_parity(
        m=4,
        hidden=5120,
        intermediate=1152,
        num_experts=384,
        top_k=6,
        bits=3,
        dtype=torch.bfloat16,
        tile_config=(64, 128, 64, 128),
        seed=41384,
        monkeypatch=monkeypatch,
        check_cuda_graph=True,
    )


@requires_sm12x
@pytest.mark.parametrize("bits", [2, 3, 4])
def test_w4a16_mul1_exl3_checkpoint_e2e_parity(
    tmp_path, bits: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end EXL3-v1 MUL1 checkpoint write -> read -> prepare -> execute."""
    device = torch.device("cuda", torch.cuda.current_device())

    def _forbid_lut(*args, **kwargs):
        raise AssertionError(f"MUL1 must not request an execution LUT: {args} {kwargs}")

    monkeypatch.setattr(w4a16_fused_launch, "_trellis256_execution_lut", _forbid_lut)

    hidden, intermediate, experts, m, top_k = 512, 256, 4, 8, 2
    cfg = Exl3SynthConfig(
        codebook=MUL1,
        num_experts=experts,
        hidden_size=hidden,
        intermediate_size=intermediate,
        moe_layer_indices=(0,),
        bits=bits,
        per_expert_input_rotations=True,
        extent_alignment_slots=4,
        seed=700 + bits,
    )
    manifest = write_exl3_checkpoint(tmp_path, cfg)
    layer = read_exl3_layer(
        tmp_path, manifest, 0, first_slot=0, slot_count=intermediate // 32
    )
    prepared = prepare_exl3_moe_weights(
        layer, activation="silu", device=device, params_dtype=torch.float16
    )
    assert prepared.trellis_codebook == MUL1

    # Recover [2, E, H/16, I/16, 16*bits] and [E, I/16, H/16, 16*bits] from prepared flat buffers
    # only for the independent reference decoder.
    w13_proj = prepared.w13.view(torch.int16).reshape(
        2, experts, hidden // 16, intermediate // 16, 16 * bits
    )
    w2 = prepared.w2.view(torch.int16).reshape(
        experts, intermediate // 16, hidden // 16, 16 * bits
    )

    gen = torch.Generator(device="cpu").manual_seed(900 + bits)
    x = (torch.randn((m, hidden), generator=gen, dtype=torch.float32) * 0.05).to(
        device=device, dtype=torch.float16
    )
    logits = torch.randn((m, experts), generator=gen, dtype=torch.float32)
    topk_vals, topk_ids = torch.topk(logits, k=top_k, dim=-1)
    topk_weights = torch.softmax(topk_vals, dim=-1).to(
        device=device, dtype=torch.float32
    )
    topk_ids = topk_ids.to(device=device, dtype=torch.int32)

    buffers = make_w4a16_packed_buffers(
        prepared,
        m=m,
        topk=top_k,
        dtype=torch.float16,
        device=device,
        full_rotation=True,
    )
    buffers.output.fill_(float("nan"))
    actual = w4a16_execution.run_w4a16_moe(
        x,
        prepared,
        topk_weights,
        topk_ids,
        activation="silu",
        intermediate_cache13=buffers.intermediate_cache13,
        intermediate_cache2=buffers.intermediate_cache2,
        output=buffers.output,
        fc1_c_tmp=buffers.fc1_c_tmp,
        fc2_c_tmp=buffers.fc2_c_tmp,
        packed_route_indices=buffers.packed_route_indices,
        block_expert_ids=buffers.block_expert_ids,
        packed_route_count=buffers.packed_route_count,
        expert_offsets=buffers.expert_offsets,
        expert_counts=buffers.expert_counts,
        intermediate_rotation_scales=prepared.intermediate_rotations,
        full_rotation=True,
        suh_gate_table=prepared.gate_suh,
        suh_up_table=prepared.up_suh,
        svh_table=prepared.down_svh,
        rotation_a_gate=buffers.rotation_a_gate,
        rotation_a_up=buffers.rotation_a_up,
    ).clone()
    torch.cuda.synchronize(device)
    assert torch.isfinite(actual).all()

    ref = _reference_full_rotation_mul1_moe(
        x,
        w13_proj=w13_proj,
        w2=w2,
        gate_suh=prepared.gate_suh,
        up_suh=prepared.up_suh,
        intermediate_rotations=prepared.intermediate_rotations,
        down_svh=prepared.down_svh,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        compute_dtype=torch.float16,
    )
    cos = torch.nn.functional.cosine_similarity(
        actual.float().reshape(-1), ref.reshape(-1), dim=0
    ).item()
    rel_l2 = (
        torch.linalg.norm(actual.float() - ref) / torch.linalg.norm(ref).clamp_min(1e-6)
    ).item()
    assert cos > 0.9999, f"EXL3 MUL1 K{bits} cosine too low: {cos}"
    assert rel_l2 < 1.5e-2, f"EXL3 MUL1 K{bits} rel_l2 too high: {rel_l2}"


@requires_sm12x
@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6])
def test_trellis_linear_mul1_parity_and_cuda_graph(
    bits: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify dense trellis_linear MUL1 marker path, zero LUT, and CUDAGraph."""

    def _forbid_lut(*args, **kwargs):
        raise AssertionError(
            f"MUL1 dense linear must not allocate a LUT: {args} {kwargs}"
        )

    monkeypatch.setattr(w4a16_config, "_trellis256_execution_lut", _forbid_lut)

    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device="cpu").manual_seed(2026 + bits)
    m, k_dim, n_dim = 8, 512, 512
    trellis = torch.randint(
        -32768,
        32767,
        (k_dim // 16, n_dim // 16, 16 * bits),
        generator=gen,
        dtype=torch.int16,
    ).to(device)
    suh = torch.ones((k_dim,), dtype=torch.float16, device=device)
    svh = torch.ones((n_dim,), dtype=torch.float16, device=device)
    marker = torch.tensor(MUL1_MULTIPLIER, dtype=torch.uint32, device=device)
    weight = trellis_linear.prepare_weight(
        trellis, suh, svh, mul1=marker, params_dtype=torch.float16
    )
    assert weight.trellis_codebook == MUL1

    x = (torch.randn((m, k_dim), generator=gen, dtype=torch.float32) * 0.05).to(
        device=device, dtype=torch.float16
    )

    def _identity_hadamard(source, destination, _ls, _rs, _scale):
        destination.copy_(source)

    output = torch.full((m, n_dim), float("nan"), dtype=torch.float16, device=device)
    gemm_output = torch.empty_like(output)
    rotated_f16 = torch.empty_like(x)
    c_tmp = torch.empty((1 << 20,), dtype=torch.float32, device=device)
    kwargs = {
        "output": output,
        "gemm_output": gemm_output,
        "rotated_f16": rotated_f16,
    }
    query = trellis_linear.query_from_weight(
        weight,
        max_rows=m,
        input_dtype=x.dtype,
        output_mode="provided",
        c_tmp_mode="provided",
        hadamard_128=_identity_hadamard,
        rotated_f16_provided=True,
        gemm_output_provided=True,
    )
    plan = trellis_linear.plan(
        query, weight=weight, c_tmp=c_tmp, hadamard_128=_identity_hadamard
    )
    req = plan.request(
        name=f"trellis_mul1_k{bits}",
        prepare_call=lambda state: PreparedCall(run=lambda: state.run(x, **kwargs)),
    )
    with PreparationSession(device=device, autotune=False, compile_workers=1) as sess:
        sess.prepare((req,))
        output.fill_(float("nan"))
        eager = trellis_linear.run(x, plan=plan, **kwargs).clone()
        torch.cuda.synchronize(device)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            trellis_linear.run(x, plan=plan, **kwargs)
        output.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize(device)
        captured = output.clone()

    assert torch.isfinite(eager).all()
    torch.testing.assert_close(captured, eager, atol=0.0, rtol=0.0)

    lut = _mul1_lut_fp16_torch(device)
    w_ref = _reconstruct_mul1_native_matrix(
        trellis, codebook_lut=lut, compute_dtype=torch.float16
    ).float()
    ref = x.float() @ w_ref
    cos = torch.nn.functional.cosine_similarity(
        eager.float().reshape(-1), ref.reshape(-1), dim=0
    ).item()
    rel_l2 = (
        torch.linalg.norm(eager.float() - ref) / torch.linalg.norm(ref).clamp_min(1e-6)
    ).item()
    assert cos > 0.99995, f"trellis_linear MUL1 K{bits} cosine={cos}"
    assert rel_l2 < 5e-3, f"trellis_linear MUL1 K{bits} rel_l2={rel_l2}"


@requires_sm12x
@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6])
@pytest.mark.parametrize("m", [1, 64])
def test_w4a16_mul1_moe_bf16_mma_arm_parity(
    bits: int, m: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise the non-rotated BF16 MMA MUL1 dequant path across K2..K6."""
    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device="cpu").manual_seed(6000 + bits * 100 + m)

    def _forbid_lut(*args, **kwargs):
        raise AssertionError(f"MUL1 must not request an execution LUT: {args} {kwargs}")

    monkeypatch.setattr(w4a16_fused_launch, "_trellis256_execution_lut", _forbid_lut)

    hidden, intermediate, num_experts, top_k = 512, 256, 8, 2
    tile_config = (64, 256, 64, 256)
    w13 = torch.randint(
        -32768,
        32767,
        (2, num_experts, hidden // 16, intermediate // 16, 16 * bits),
        generator=gen,
        dtype=torch.int16,
    ).to(device)
    w2 = torch.randint(
        -32768,
        32767,
        (num_experts, intermediate // 16, hidden // 16, 16 * bits),
        generator=gen,
        dtype=torch.int16,
    ).to(device)
    prepared = prepare_trellis256_moe_weights(
        w13,
        w2,
        hidden_size=hidden,
        intermediate_size=intermediate,
        num_experts=num_experts,
        activation="silu",
        fc1_tile_n=tile_config[1],
        fc2_tile_n=tile_config[3],
        params_dtype=torch.bfloat16,
        w13_layout="trellis_t256_proj",
        trellis_bits=bits,
        codebook=MUL1,
        tile_config=tile_config,
    )
    x = (torch.randn((m, hidden), generator=gen, dtype=torch.float32) * 0.05).to(
        device=device, dtype=torch.bfloat16
    )
    logits = torch.randn((m, num_experts), generator=gen, dtype=torch.float32)
    topk_vals, topk_ids = torch.topk(logits, k=top_k, dim=-1)
    topk_weights = torch.softmax(topk_vals, dim=-1).to(
        device=device, dtype=torch.float32
    )
    topk_ids = topk_ids.to(device=device, dtype=torch.int32)

    buffers = make_w4a16_packed_buffers(
        prepared,
        m=m,
        topk=top_k,
        dtype=torch.bfloat16,
        device=device,
        full_rotation=False,
    )
    buffers.output.fill_(float("nan"))
    actual = w4a16_execution.run_w4a16_moe(
        x,
        prepared,
        topk_weights,
        topk_ids,
        activation="silu",
        intermediate_cache13=buffers.intermediate_cache13,
        intermediate_cache2=buffers.intermediate_cache2,
        output=buffers.output,
        fc1_c_tmp=buffers.fc1_c_tmp,
        fc2_c_tmp=buffers.fc2_c_tmp,
        packed_route_indices=buffers.packed_route_indices,
        block_expert_ids=buffers.block_expert_ids,
        packed_route_count=buffers.packed_route_count,
        expert_offsets=buffers.expert_offsets,
        expert_counts=buffers.expert_counts,
        full_rotation=False,
    ).clone()
    torch.cuda.synchronize(device)
    assert torch.isfinite(actual).all()

    lut = _mul1_lut_fp16_torch(device)
    ref = torch.zeros((m, hidden), dtype=torch.float32, device=device)
    for t in range(m):
        xt = x[t : t + 1].float()
        for slot in range(top_k):
            e = int(topk_ids[t, slot].item())
            w_scale = float(topk_weights[t, slot].item())
            wg = _reconstruct_mul1_native_matrix(
                w13[0, e], codebook_lut=lut, compute_dtype=torch.bfloat16
            ).float()
            wu = _reconstruct_mul1_native_matrix(
                w13[1, e], codebook_lut=lut, compute_dtype=torch.bfloat16
            ).float()
            wd = _reconstruct_mul1_native_matrix(
                w2[e], codebook_lut=lut, compute_dtype=torch.bfloat16
            ).float()
            act = torch.nn.functional.silu(xt @ wg) * (xt @ wu)
            ref[t] += w_scale * (act @ wd)[0]

    cos = torch.nn.functional.cosine_similarity(
        actual.float().reshape(-1), ref.reshape(-1), dim=0
    ).item()
    rel_l2 = (
        torch.linalg.norm(actual.float() - ref) / torch.linalg.norm(ref).clamp_min(1e-6)
    ).item()
    assert cos > 0.9995, f"bf16 MMA MUL1 K{bits} m={m} cosine={cos}"
    assert rel_l2 < 3.5e-2, f"bf16 MMA MUL1 K{bits} m={m} rel_l2={rel_l2}"
