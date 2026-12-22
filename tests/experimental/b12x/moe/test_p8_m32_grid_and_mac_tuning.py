"""CPU contract and GPU parity tests for P8 M32 grid scaling and SM-relative MAC tuning."""

from __future__ import annotations

import ast
import inspect
import tempfile
import textwrap

import pytest
import torch

from b12x.moe._shared.p8.launch import P8LaunchConfig, default_rp2_stride
from b12x.moe.fused_moe.trellismx_p8 import (
    P8_TUNING,
    TrellisMxP8Query,
    _mac_ladder,
    _p8_default_macs,
    _p8_equivalence_key,
)
from b12x.preparation import DeviceIdentity
from tests.experimental.b12x.conftest import require_b12x


def _require_sm12x() -> torch.device:
    require_b12x()
    if torch.cuda.get_device_capability()[0] != 12:
        pytest.skip("SM12x GPU required for TrellisMX P8 kernels")
    return torch.device("cuda")


_SM121_48 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
_SM121_44 = DeviceIdentity("nvidia", (12, 1), 44, "SM121-44")
_SM121_40 = DeviceIdentity("nvidia", (12, 1), 40, "SM121-40")
_SM121_33 = DeviceIdentity("nvidia", (12, 1), 33, "SM121-33-GC")
_SM121_16 = DeviceIdentity("nvidia", (12, 1), 16, "SM121-16-GC")
_SM121_2 = DeviceIdentity("nvidia", (12, 1), 2, "SM121-2-GC")
_SM121_1 = DeviceIdentity("nvidia", (12, 1), 1, "SM121-1-GC")
_SM120_64_GC = DeviceIdentity("nvidia", (12, 0), 64, "SM120-64-GC")
_SM120_96_GC = DeviceIdentity("nvidia", (12, 0), 96, "SM120-96-GC")
_SM120_128_GC = DeviceIdentity("nvidia", (12, 0), 128, "SM120-128-GC")
_SM120_170 = DeviceIdentity("nvidia", (12, 0), 170, "RTX 5090")
_SM120_188 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000")
_SM103_160 = DeviceIdentity("nvidia", (10, 3), 160, "B300")


def _make_query(
    *,
    num_tokens: int = 32,
    direct_tokens: int = 16,
    mac_pin: int = 0,
    grouped_tile_pin: int = 0,
    csf_inline_scales: bool = False,
    alphabet: str = "e4m3",
    autotune_effort: str = "default",
) -> TrellisMxP8Query:
    return TrellisMxP8Query(
        backend="test-backend",
        package="b12x",
        options="test-options",
        num_experts=256,
        hidden_size=4096,
        intermediate_size=512,
        top_k=8,
        num_tokens=num_tokens,
        bits=3,
        rate_set=("k2", "p25", "k3", "k4"),
        direct_tokens=direct_tokens,
        mac_pin=mac_pin,
        grouped_tile_pin=grouped_tile_pin,
        csf_inline_scales=csf_inline_scales,
        alphabet=alphabet,
        autotune_effort=autotune_effort,
    )


def test_p8_m32_persistent_kernels_scale_grid_from_max_active_clusters() -> None:
    """policy_m32_fc1, policy_m32_fc2, and direct_m32_fc2 launch grids from max_active_clusters."""
    from b12x.moe._shared.p8.kernels import (
        direct_m32_fc2,
        policy_m32_fc1,
        policy_m32_fc2,
    )

    targets = (
        policy_m32_fc1.P8CoupledPrefillFC1Kernel,
        policy_m32_fc2.P8CoupledPrefillFC2Kernel,
        direct_m32_fc2.P8SmallMPhase2Kernel,
    )
    for cls in targets:
        src = textwrap.dedent(inspect.getsource(cls.__call__))
        tree = ast.parse(src)
        launch_calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "launch"
        ]
        assert len(launch_calls) == 1, f"{cls.__qualname__} expected 1 launch call"
        grid_kw = next(
            (kw.value for kw in launch_calls[0].keywords if kw.arg == "grid"),
            None,
        )
        assert isinstance(grid_kw, ast.Tuple) and len(grid_kw.elts) == 3
        grid_z = grid_kw.elts[2]
        assert not isinstance(grid_z, ast.Constant), (
            f"{cls.__qualname__} still launches a hardcoded grid_z constant"
        )
        # Confirm max_active_clusters is referenced inside __call__ (not ignored).
        loaded_names = {
            node.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
        }
        assert "max_active_clusters" in loaded_names, (
            f"{cls.__qualname__}.__call__ ignores max_active_clusters"
        )


@pytest.mark.parametrize(
    "device",
    [
        _SM121_48,
        _SM121_44,
        _SM121_40,
        _SM121_33,
        _SM121_16,
        _SM121_2,
        _SM121_1,
        _SM120_64_GC,
        _SM120_96_GC,
        _SM120_128_GC,
        _SM120_170,
        _SM120_188,
        _SM103_160,
        None,
    ],
)
def test_p8_default_mac_rungs_and_equivalence_deduplication(
    device: DeviceIdentity | None,
) -> None:
    """DEFAULT tests SM-relative sub-grid caps on sm_count <= 128 and deduplicates 0 vs sm_count on <= 64."""
    assert P8_TUNING.candidate_contract_version == 3
    assert P8_TUNING.equivalence_key is _p8_equivalence_key

    sm_count = 0 if device is None else int(device.sm_count)
    full_ladder = _mac_ladder(sm_count)

    for tokens in (1, 16, 24, 32, 64):
        for effort in ("off", "default", "audit"):
            q = _make_query(num_tokens=tokens, autotune_effort=effort)
            default_cfg = P8_TUNING.default_config(q, device)
            P8_TUNING.validate_config(q, default_cfg, device)
            choices = [cfg for _, cfg in P8_TUNING.choices(q, device)]
            assert default_cfg in choices
            emitted_macs = {cfg.mac for cfg in choices}

            if effort == "off":
                assert choices == [default_cfg]
                assert emitted_macs == {0}
            elif sm_count <= 0:
                assert emitted_macs == {0}
            elif sm_count <= 64:
                # mac=sm_count is unconditionally equivalent to mac=0 and deduplicated.
                assert sm_count not in emitted_macs
                if effort == "default":
                    expected = {
                        0,
                        max(1, sm_count // 2),
                        max(1, 3 * sm_count // 4),
                    } - {sm_count}
                    assert emitted_macs == expected
                else:
                    assert emitted_macs == set(full_ladder) - {sm_count}
            elif sm_count <= 128:
                if effort == "default":
                    expected = {
                        0,
                        max(1, sm_count // 2),
                        max(1, 3 * sm_count // 4),
                        sm_count,
                    }
                    assert emitted_macs == expected
                else:
                    assert emitted_macs == set(full_ladder)
            else:
                # High-SM discrete GPUs (SM120 170/188, SM103 160) stay unchanged.
                if effort == "default":
                    assert emitted_macs == {0, sm_count}
                else:
                    assert emitted_macs == set(full_ladder)

            # Pinned runtime mac_pin collapses the mac axis to (0,) everywhere.
            q_pin = _make_query(num_tokens=tokens, mac_pin=32, autotune_effort=effort)
            pin_choices = [cfg for _, cfg in P8_TUNING.choices(q_pin, device)]
            assert {cfg.mac for cfg in pin_choices} == {0}

    assert _p8_default_macs(0, (0,)) == frozenset((0,))
    if sm_count > 0:
        assert _p8_default_macs(sm_count, full_ladder).issubset(set(full_ladder))


@pytest.mark.parametrize(
    (
        "case_name",
        "intermediate",
        "down_remainder",
        "launch_cfg_fn",
        "ref_cfg_fn",
        "token_counts",
    ),
    [
        (
            "direct_m32_fc2",
            512,
            "rp2",
            lambda m: P8LaunchConfig(
                arm="auto" if m <= 16 else "direct",
                direct_tile_m=32,
                rp2_stride=default_rp2_stride(m * 8),
            ),
            lambda m: P8LaunchConfig(
                arm="auto" if m <= 16 else "direct",
                direct_tile_m=0,
                rp2_stride=default_rp2_stride(m * 8),
            ),
            (1, 16, 18, 24, 32),
        ),
        (
            "policy_m32_dx2",
            512,
            "dx2",
            lambda m: P8LaunchConfig(grouped_tile_m=32),
            lambda m: P8LaunchConfig(grouped_tile_m=64),
            (18, 24, 32, 48, 64),
        ),
        (
            "policy_m32_narrow",
            128,
            "rp2",
            lambda m: P8LaunchConfig(grouped_tile_m=32),
            lambda m: P8LaunchConfig(grouped_tile_m=64),
            (18, 32, 64),
        ),
    ],
)
def test_p8_m32_scaled_grid_gpu_parity_sm_clamping_and_cudagraph(
    case_name: str,
    intermediate: int,
    down_remainder: str,
    launch_cfg_fn,
    ref_cfg_fn,
    token_counts: tuple[int, ...],
) -> None:
    """Scaled P8 M32 grids match bit-exact across SM caps (including mac=1) and replay in CUDAGraph."""
    dev = _require_sm12x()
    from b12x._lib.utils.device import limit_active_sm_count
    from b12x.moe._shared.p8.options import P8RuntimeOptions
    from b12x.moe._shared.p8.p8_native_kernel import (
        P8NativeTPMoE,
        P8TensorSource,
        compile_p8_programs,
    )
    from tests.experimental.b12x.moe.test_sm121_trellismx_p8_defaults import (
        _build_per_expert_csf_sidecar,
    )

    experts, hidden, topk = 32, 2048, 8
    tensors, meta = _build_per_expert_csf_sidecar(
        experts=experts,
        hidden=hidden,
        intermediate=intermediate,
        rates_order=("k2", "p25", "k3", "k4"),
        alphabet="e4m3",
    )
    opts = P8RuntimeOptions(
        down_remainder=down_remainder,
        compact_scale_storage=True,
        compact_input_storage=True,
        csf_inline_scales=False,
        rp2_direct_max_tokens=16,
    )
    rt = P8NativeTPMoE(
        P8TensorSource(tensors, meta),
        layer=0,
        tp_rank=0,
        world_size=2,
        device=dev,
        topk=topk,
        hidden=hidden,
        intermediate=intermediate,
        options=opts,
    )
    ref_opts = P8RuntimeOptions(
        down_remainder="rp2",
        compact_scale_storage=True,
        compact_input_storage=True,
        csf_inline_scales=False,
        rp2_direct_max_tokens=16,
    )
    rt_ref = (
        rt
        if down_remainder == "rp2"
        else P8NativeTPMoE(
            P8TensorSource(tensors, meta),
            layer=0,
            tp_rank=0,
            world_size=2,
            device=dev,
            topk=topk,
            hidden=hidden,
            intermediate=intermediate,
            options=ref_opts,
        )
    )

    sm_count = torch.cuda.get_device_properties(dev).multi_processor_count
    half_sm = max(1, sm_count // 2)
    three_q_sm = max(1, 3 * sm_count // 4)
    clamp_44 = min(44, sm_count)
    clamp_40 = min(40, sm_count)

    for tokens in token_counts:
        cfg = launch_cfg_fn(tokens)
        ref_cfg = ref_cfg_fn(tokens)
        for runtime_obj, c in ((rt, cfg), (rt_ref, ref_cfg)):
            runtime_obj.install_compiled_programs(
                compile_p8_programs(
                    runtime_obj.launch_spec(c), tokens, torch.cuda.current_device()
                ),
                tokens,
                c,
            )

        torch.manual_seed(5000 + tokens)
        x = torch.randn(tokens, hidden, device=dev, dtype=torch.bfloat16) * 0.25
        ids = (
            torch.stack(
                [torch.randperm(experts, device=dev)[:topk] for _ in range(tokens)]
            )
            .to(torch.int32)
            .contiguous()
        )
        w = torch.softmax(
            torch.randn(tokens, topk, device=dev, dtype=torch.float32), dim=-1
        ).contiguous()
        (sp,) = rt.scratch_specs(dev, tokens, cfg)
        (sp_ref,) = rt_ref.scratch_specs(dev, tokens, ref_cfg)
        scr = torch.full((sp.nbytes,), 0x5A, dtype=torch.uint8, device=dev)
        scr_ref = torch.full((sp_ref.nbytes,), 0x5A, dtype=torch.uint8, device=dev)

        # Independent sibling-kernel reference check.
        out_ref = torch.full(
            (tokens, hidden), float("nan"), dtype=torch.bfloat16, device=dev
        )
        rt_ref(x, w, ids, out_ref, scratch=scr_ref, config=ref_cfg)
        torch.cuda.synchronize()
        assert torch.isfinite(out_ref).all()

        # Baseline full-SM output + bit-exact check across sub-grid caps (incl. mac=1)
        # and active SM clamping (44 SMs, 40 SMs).
        out_full = torch.full(
            (tokens, hidden), float("nan"), dtype=torch.bfloat16, device=dev
        )
        rt(x, w, ids, out_full, scratch=scr, config=cfg)
        torch.cuda.synchronize()
        assert torch.isfinite(out_full).all()
        cos = torch.nn.functional.cosine_similarity(
            out_full.float().flatten(), out_ref.float().flatten(), dim=0
        ).item()
        assert cos >= 0.9985, f"{case_name} M={tokens} vs sibling ref cos={cos:.6f}"

        for sm_limit, macs in (
            (None, (three_q_sm, half_sm, 1)),
            (clamp_44, (0,)),
            (clamp_40, (0, max(1, 3 * clamp_40 // 4), max(1, clamp_40 // 2))),
        ):
            with limit_active_sm_count(sm_limit, device=dev):
                for mac in macs:
                    c_mac = P8LaunchConfig(**{**cfg.to_dict(), "mac": mac})
                    out = torch.full(
                        (tokens, hidden), float("nan"), dtype=torch.bfloat16, device=dev
                    )
                    rt(x, w, ids, out, scratch=scr, config=c_mac)
                    torch.cuda.synchronize()
                    assert torch.isfinite(out).all()
                    assert torch.equal(out, out_full), (
                        f"{case_name} M={tokens} sm_limit={sm_limit} mac={mac} diverged"
                    )

        # Verify CUDA graph capture & replay on fresh inputs under clamped active SM count.
        if tokens in (16, 32, 64):
            with limit_active_sm_count(clamp_40, device=dev):
                g_x = x.clone()
                g_w = w.clone()
                g_ids = ids.clone()
                g_out = torch.full_like(x, float("nan"))
                g_scr = torch.full((sp.nbytes,), 0x5A, dtype=torch.uint8, device=dev)
                stream = torch.cuda.Stream(device=dev)
                with torch.cuda.stream(stream):
                    rt(g_x, g_w, g_ids, g_out, scratch=g_scr, config=cfg)
                stream.synchronize()

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    rt(g_x, g_w, g_ids, g_out, scratch=g_scr, config=cfg)
                stream.synchronize()

                torch.manual_seed(9000 + tokens)
                fresh_x = torch.randn_like(x) * 0.25
                g_x.copy_(fresh_x)
                g_out.fill_(float("nan"))
                with torch.cuda.stream(stream):
                    graph.replay()
                stream.synchronize()
                assert torch.isfinite(g_out).all()

                eager_fresh = torch.full_like(x, float("nan"))
                rt(fresh_x, g_w, g_ids, eager_fresh, scratch=scr, config=cfg)
                torch.cuda.synchronize()
                assert torch.equal(g_out, eager_fresh), (
                    f"{case_name} M={tokens} CUDAGraph replay mismatch under sm={clamp_40}"
                )


def test_p8_preparation_session_clamped_sm_deduplicates_mac_and_produces_finite_output() -> (
    None
):
    """PreparationSession under limit_active_sm_count(40) races deduplicated mac rungs cleanly."""
    dev = _require_sm12x()
    from b12x._lib.utils.device import limit_active_sm_count
    from b12x.moe import fused_moe
    from b12x.moe.fused_moe.trellismx import prepare_trellismx_experts
    from b12x.moe.fused_moe.trellismx_p8 import attach_trellismx_p8_runtime
    from b12x.moe.fused_moe.trellismx_p8_runtime import (
        P8NativeTPMoE,
        P8RuntimeOptions,
        P8TensorSource,
        in_tree_p8_backend,
    )
    from b12x.preparation import (
        AutotuneEffort,
        PreparationSession,
        PreparedCall,
        autotune_effort,
    )
    from tests.experimental.b12x.moe.test_sm121_trellismx_p8_defaults import (
        _build_per_expert_csf_sidecar,
    )

    sm_count = torch.cuda.get_device_properties(dev).multi_processor_count
    clamp_40 = min(40, sm_count)
    experts, hidden, inter, topk = 32, 2048, 512, 6
    tensors, meta = _build_per_expert_csf_sidecar(
        experts=experts,
        hidden=hidden,
        intermediate=inter,
        rates_order=("k2", "p25", "k3", "k4"),
        alphabet="e2m1",
    )
    scale_cpu = {"gate_up_suh_fp16", "intermediate_scales_fp16", "down_svh_fp16"}
    payload = {k: v.to(dev) for k, v in tensors.items()}
    prepared = prepare_trellismx_experts(
        payload,
        meta,
        num_experts=experts,
        hidden_size=hidden,
        intermediate_size=inter,
        top_k=topk,
        device=dev,
    )
    rt_tensors = {**payload, **{k: tensors[k].cpu() for k in scale_cpu if k in tensors}}
    opts = P8RuntimeOptions(
        down_remainder="rp2",
        compact_scale_storage=True,
        compact_input_storage=True,
        csf_inline_scales=True,
        rp2_direct_max_tokens=16,
    )
    rt = P8NativeTPMoE(
        P8TensorSource(rt_tensors, meta),
        layer=0,
        tp_rank=0,
        world_size=2,
        device=dev,
        topk=topk,
        hidden=hidden,
        intermediate=inter,
        options=opts,
    )
    attached = attach_trellismx_p8_runtime(prepared, rt, backend=in_tree_p8_backend())

    rows = 32
    torch.manual_seed(777)
    x_fix = torch.randn(rows, hidden, dtype=torch.bfloat16, device=dev) * 0.25
    x = x_fix.clone()
    ids = (
        torch.stack([torch.randperm(experts, device=dev)[:topk] for _ in range(rows)])
        .to(torch.int32)
        .contiguous()
    )
    w = torch.softmax(
        torch.randn(rows, topk, device=dev, dtype=torch.float32), dim=-1
    ).contiguous()
    out = torch.full((rows, hidden), float("nan"), dtype=torch.bfloat16, device=dev)

    with limit_active_sm_count(clamp_40, device=dev):
        with tempfile.TemporaryDirectory() as cache_dir:
            with autotune_effort(AutotuneEffort.DEFAULT):
                plan = fused_moe.plan_execution(
                    experts=attached,
                    capacity=fused_moe.ExecutionCapacity(
                        max_tokens=rows, top_k=topk, route_num_experts=0
                    ),
                )

                def make_call(state):
                    scr = tuple(
                        torch.empty(s.shape, dtype=s.dtype, device=dev)
                        for s in state.scratch.scratch_specs()
                    )
                    binding = state.bind(
                        a=x,
                        topk_ids=ids,
                        topk_weights=w,
                        output=out,
                        scratch=scr,
                        input_scales_static=True,
                    )

                    def produce():
                        x.copy_(x_fix)

                    return PreparedCall(
                        run=binding.run,
                        output=out,
                        produce=produce,
                        benchmark_producers=(produce,),
                        owners=(binding, *scr),
                    )

                sess = PreparationSession(
                    device=dev,
                    autotune=True,
                    compile_workers=0,
                    cache_dir=cache_dir,
                )
                try:
                    res = sess.prepare(
                        [
                            plan.request(
                                name="m32",
                                prepare_call=make_call,
                                benchmark_call=make_call,
                            )
                        ]
                    )
                    sess.freeze()
                finally:
                    sess.close()

                assert res.rejected_candidates == 0
                assert res.benchmarked_candidates == 18  # 6 compile configs x 3 macs
                winner = res.selections["m32"].config
                assert winner.mac in {
                    0,
                    max(1, clamp_40 // 2),
                    max(1, 3 * clamp_40 // 4),
                }
                assert torch.isfinite(out).all()
