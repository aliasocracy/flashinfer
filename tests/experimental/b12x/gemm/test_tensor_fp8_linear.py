from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace

import cutlass.cute as cute
import pytest
import torch

from b12x import gemm
from b12x.gemm import tensor_fp8_linear
from b12x.gemm.blockscaled._linear import _unit_scale_mma
from b12x.preparation import PreparationSession, PreparedCall
from b12x.preparation.types import require_prepared
from b12x.gemm.tensor_fp8_linear import api as tensor_fp8_api
from b12x.gemm.tensor_fp8_linear import _kernel as tensor_fp8_kernel

from ..conftest import require_b12x


def require_mxf8_mma() -> None:
    if not hasattr(cute.nvgpu.warp, "MmaMXF8Op"):
        pytest.skip("CUTLASS DSL does not expose cute.nvgpu.warp.MmaMXF8Op")


@contextmanager
def _prepared(source, packed, *, expected_m=None):
    plan = tensor_fp8_linear.plan(
        tensor_fp8_linear.query_from_call(
            source,
            packed,
            expected_m=expected_m,
        )
    )
    with PreparationSession(
        device=source.device, autotune=False, compile_workers=2
    ) as session:
        session.prepare(
            (
                plan.request(
                    name="tensor_fp8",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run_tensor_fp8(
                            source,
                            packed.values,
                            packed.scale_mma,
                            packed.block_scale,
                            packed.output_scale,
                            out_dtype=torch.bfloat16,
                            stream=None,
                        ),
                    ),
                ),
            )
        )
        session.freeze()
        yield plan


def _make_inputs(tokens: int, in_features: int, out_features: int):
    source = (
        torch.randn((tokens, in_features), device="cuda", dtype=torch.bfloat16)
        .clamp(-4, 4)
        .to(torch.float8_e4m3fn)
    )
    weight = (
        torch.randn((out_features, in_features), device="cuda", dtype=torch.bfloat16)
        .clamp(-4, 4)
        .to(torch.float8_e4m3fn)
    )
    output_scale = torch.tensor([0.0002], dtype=torch.float32, device="cuda")
    packed = tensor_fp8_linear.pack_weight(weight, output_scale)
    return source, weight, output_scale, packed


def test_mm_matches_static_tensor_fp8_reference() -> None:
    require_b12x()
    require_mxf8_mma()
    torch.manual_seed(20260729)

    source, weight, output_scale, packed = _make_inputs(7, 128, 64)
    with _prepared(source, packed) as plan:
        actual = tensor_fp8_linear.mm(source, packed, plan=plan)
        expected = (source.float() @ weight.float().T) * output_scale
        torch.cuda.synchronize()

        assert actual.shape == (7, 64)
        torch.testing.assert_close(
            actual.float(),
            expected.to(actual.dtype).float(),
            rtol=1e-2,
            atol=2e-3,
        )


def test_mm_writes_all_rows_for_unaligned_output_stride() -> None:
    require_b12x()
    require_mxf8_mma()
    torch.manual_seed(20260814)

    source, weight, output_scale, packed = _make_inputs(3, 128, 132)
    with _prepared(source, packed) as plan:
        actual = tensor_fp8_linear.mm(source, packed, plan=plan)
        expected = (source.float() @ weight.float().T) * output_scale
        torch.cuda.synchronize()

        assert torch.isfinite(actual).all()
        torch.testing.assert_close(
            actual.float(),
            expected.to(actual.dtype).float(),
            rtol=1e-2,
            atol=2e-3,
        )


def test_wide_unaligned_output_uses_expected_m_under_cuda_graph() -> None:
    require_b12x()
    require_mxf8_mma()
    torch.manual_seed(20260816)

    source, weight, output_scale, packed = _make_inputs(2, 1024, 16386)
    with _prepared(source, packed, expected_m=2048) as plan:
        tensor_fp8_linear.mm(source, packed, plan=plan)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = tensor_fp8_linear.mm(source, packed, plan=plan)
        graph.replay()
        torch.cuda.synchronize()
        expected = (source.float() @ weight.float().T) * output_scale

        assert torch.isfinite(actual).all()
        torch.testing.assert_close(
            actual.float(),
            expected.to(actual.dtype).float(),
            rtol=1e-2,
            atol=2e-3,
        )
        graph.reset()


def test_mm_pads_k32_to_dense_tile() -> None:
    require_b12x()
    require_mxf8_mma()
    torch.manual_seed(20260730)

    source, weight, output_scale, packed = _make_inputs(3, 160, 40)

    assert packed.in_features == 160
    assert packed.padded_in_features == 256
    assert packed.values.shape == (40, 256)
    assert torch.count_nonzero(packed.values[:, 160:]) == 0

    with _prepared(source, packed) as plan:
        actual = tensor_fp8_linear.mm(source, packed, plan=plan)
        expected = (source.float() @ weight.float().T) * output_scale
        torch.cuda.synchronize()
        torch.testing.assert_close(
            actual.float(),
            expected.to(actual.dtype).float(),
            rtol=1e-2,
            atol=2e-3,
        )


def test_mm_uses_plain_fp8_mma_not_scale_storage() -> None:
    require_b12x()
    require_mxf8_mma()
    torch.manual_seed(20260731)

    source, weight, output_scale, packed = _make_inputs(4, 128, 64)
    packed = replace(packed, scale_mma=torch.zeros_like(packed.scale_mma))

    with _prepared(source, packed) as plan:
        actual = tensor_fp8_linear.mm(source, packed, plan=plan)
        expected = (source.float() @ weight.float().T) * output_scale
        torch.cuda.synchronize()

        torch.testing.assert_close(
            actual.float(),
            expected.to(actual.dtype).float(),
            rtol=1e-2,
            atol=2e-3,
        )


def test_aligned_decode_uses_prepared_fp8_recipe() -> None:
    require_b12x()
    require_mxf8_mma()
    torch.manual_seed(20260823)

    source, weight, output_scale, packed = _make_inputs(8, 128, 128)
    with _prepared(source, packed, expected_m=8) as plan:
        actual = tensor_fp8_linear.mm(source, packed, plan=plan)
        expected = (source.float() @ weight.float().T) * output_scale

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            graph_output = tensor_fp8_linear.mm(source, packed, plan=plan)
        output_ptr = graph_output.data_ptr()
        for _ in range(3):
            graph.replay()

        zero_scale_weight = replace(
            packed,
            block_scale=torch.zeros_like(packed.block_scale),
        )
        zero = tensor_fp8_linear.mm(source, zero_scale_weight, plan=plan)
        torch.cuda.synchronize()

        assert packed.block_scale.shape == (1, 1)
        torch.testing.assert_close(
            actual.float(),
            expected.to(actual.dtype).float(),
            rtol=1e-2,
            atol=2e-3,
        )
        assert graph_output.data_ptr() == output_ptr
        torch.testing.assert_close(graph_output, actual, rtol=0, atol=0)
        state = require_prepared(plan, "gemm.blockscaled.fixed")
        if state.use_block:
            assert torch.count_nonzero(zero) == 0
        else:
            torch.testing.assert_close(zero, actual, rtol=0, atol=0)
        graph.reset()


def test_block_fp8_recipe_is_bounded_by_regime_alignment_and_sm_count() -> None:
    common = {
        "live_m": 8,
        "expected_m": 8,
        "out_features": 5120,
        "padded_in_features": 6144,
    }

    assert tensor_fp8_kernel._use_block_fp8_recipe(**common, sm_count=48)
    assert not tensor_fp8_kernel._use_block_fp8_recipe(
        **(common | {"expected_m": 16}), sm_count=48
    )
    assert not tensor_fp8_kernel._use_block_fp8_recipe(
        **(common | {"out_features": 5119}), sm_count=48
    )
    assert not tensor_fp8_kernel._use_block_fp8_recipe(**common, sm_count=188)


def test_is_supported_honors_kernel_probe(monkeypatch) -> None:
    monkeypatch.setattr(
        tensor_fp8_api, "default_is_supported", lambda *args, **kw: True
    )
    monkeypatch.setattr(
        tensor_fp8_api,
        "_kernel_is_supported",
        lambda: (False, "plain FP8 MMA unavailable"),
    )

    assert not tensor_fp8_api.is_supported()


def test_mm_default_path_captures() -> None:
    require_b12x()
    require_mxf8_mma()
    torch.manual_seed(20260801)

    source, _, _, packed = _make_inputs(4, 128, 64)
    with _prepared(source, packed) as plan:
        eager = tensor_fp8_linear.mm(source, packed, plan=plan).clone()
        torch.cuda.synchronize()

        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = tensor_fp8_linear.mm(source, packed, plan=plan)
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize()

        torch.testing.assert_close(actual, eager, rtol=0, atol=0)
        graph.reset()


def test_prewarm_primes_dynamic_capacity_before_frozen_resolution() -> None:
    from b12x._lib.runtime_control import kernel_resolution_guard

    require_b12x()
    source, weight, scale, packed = _make_inputs(130, 256, 144)
    with (
        kernel_resolution_guard("cold implicit plan"),
        pytest.raises(RuntimeError, match="not prepared.*frozen"),
    ):
        tensor_fp8_linear.mm(source, packed)
    assert tensor_fp8_linear.prewarm(packed, [129, 130, 0, 129]) == 2
    with kernel_resolution_guard("prewarmed implicit plan"):
        for rows in (129, 130):
            actual = tensor_fp8_linear.mm(source[:rows], packed)
            reference = source[:rows].float() @ weight.float().T * scale
            torch.testing.assert_close(actual.float(), reference, atol=2e-3, rtol=1e-2)


@pytest.mark.parametrize(
    "rows,k,n",
    [
        (8, 5120, 6144),
        (16, 5120, 6144),
        (32, 5120, 6144),
        (64, 5120, 6144),
        (3, 256, 132),
    ],
)
def test_plain_fp8_swapped_tma_mutable_graph(rows, k, n) -> None:
    require_b12x()
    require_mxf8_mma()
    torch.manual_seed(42)
    device = torch.device("cuda")
    source = (torch.randn((rows, k), device=device) * 20).to(torch.float8_e4m3fn)
    weight = (torch.randn((n, k), device=device) * 20).to(torch.float8_e4m3fn)
    original = source.float()
    alpha = torch.tensor([0.017 * 0.031], device=device)
    sfa = _unit_scale_mma(rows, k, device).zero_()
    sfb = _unit_scale_mma(n, k, device).zero_()
    output = torch.empty((rows, n), device=device, dtype=torch.bfloat16)
    workspace = torch.empty(0, device=device, dtype=torch.float32)
    query = gemm.DenseGemmQuery(
        recipe="tensor_fp8",
        entry_point="gemm.mm",
        weight_storage="native",
        output_dtype="bfloat16",
        batch=1,
        max_rows=rows,
        in_features=k,
        out_features=n,
        output_mode="provided",
        alpha_mode="tensor",
        workspace_form="provided",
        workspace_nbytes=0,
    )
    config = gemm.DenseGemmConfig(
        backend="cutedsl",
        tile_m=64,
        tile_n=16,
        tile_k=128,
        load_path="tma",
        swap_ab=True,
        split_k_slices=None,
        large_m_unroll=False,
        target_occupancy=None,
    )
    plan = gemm.plan(query, override=config)

    def prepared_call(state):
        return PreparedCall(
            run=lambda: state.run(
                source.view(rows, k, 1),
                sfa,
                weight.view(n, k, 1),
                sfb,
                alpha,
                output.view(rows, n, 1),
                workspace,
                torch.bfloat16,
                None,
            ),
            owners=(source, weight, sfa, sfb, alpha, output, workspace),
        )

    with PreparationSession(
        device=device, autotune=False, compile_workers=2
    ) as session:
        session.prepare(
            (plan.request(name="swapped-plain-fp8", prepare_call=prepared_call),)
        )

        def run():
            gemm.mm(
                (source.view(rows, k, 1), sfa.view(torch.float8_e8m0fnu)),
                (weight.view(n, k, 1), sfb.view(torch.float8_e8m0fnu)),
                out=output.view(rows, n, 1),
                alpha=alpha,
                workspace=workspace,
                plan=plan,
            )

        run()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with session.capture():
            with torch.cuda.graph(graph):
                run()
        session.freeze()
        for factor in (1.0, -1.0, 0.5):
            source.copy_((original * factor).to(source.dtype))
            expected = (source.float() @ weight.float().T) * alpha
            output.fill_(float("nan"))
            torch.cuda.synchronize()
            before = torch.cuda.memory_stats()
            graph.replay()
            torch.cuda.synchronize()
            after = torch.cuda.memory_stats()
            for key in (
                "allocation.all.allocated",
                "allocation.all.freed",
                "segment.all.allocated",
                "segment.all.freed",
            ):
                assert before[key] == after[key]
            actual = output.float()
            assert (
                torch.nn.functional.cosine_similarity(
                    actual.flatten(), expected.flatten(), dim=0
                )
                >= 0.9999
            )
            torch.testing.assert_close(actual, expected, rtol=0.015, atol=0.03)
        graph.reset()


def test_sm121_wide_tensor_fp8_decode_defaults_and_boundaries() -> None:
    """SM121 wide-N tensor_fp8 decode selects (32, 64, 128) unrolled TMA and preserves boundaries."""
    from types import SimpleNamespace

    from b12x.gemm._tuning import DenseGemmConfig, DenseGemmQuery, TUNING
    from b12x.gemm.blockscaled._preparation import _fixed_lowering
    from b12x.gemm.blockscaled._tuning import FixedBlockscaledQuery
    from b12x.preparation import DeviceIdentity

    gb10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    gb10_40 = DeviceIdentity("nvidia", (12, 1), 40, "NVIDIA GB10 40SM")
    sm120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")
    sm103 = DeviceIdentity("nvidia", (10, 3), 148, "NVIDIA B300")

    def _q(
        m: int,
        n: int,
        k: int,
        *,
        expected_m: int | None = None,
        recipe: str = "tensor_fp8",
        output_mode: str = "functional",
        output_dtype: str = "bfloat16",
        batch: int = 1,
        rhs_prefetch_ready: bool = False,
        strided_a: bool = False,
        sm_count: int | None = None,
        overrides: dict | None = None,
    ) -> DenseGemmQuery:
        return DenseGemmQuery(
            recipe=recipe,
            entry_point="gemm.blockscaled.mm",
            weight_storage="native",
            output_dtype=output_dtype,
            batch=batch,
            max_rows=m,
            in_features=k,
            out_features=n,
            output_mode=output_mode,
            alpha_mode="tensor" if recipe == "tensor_fp8" else "unit",
            expected_m=expected_m,
            rhs_prefetch_ready=rhs_prefetch_ready,
            strided_a=strided_a,
            sm_count=sm_count,
            overrides=overrides or {},
        )

    def _check_contract(
        q: DenseGemmQuery, dev: DeviceIdentity, expected: DenseGemmConfig
    ) -> None:
        cfg = TUNING.default_config(q, dev)
        assert cfg == expected, (q, dev, cfg, expected)
        TUNING.validate_config(q, cfg, dev)
        TUNING.parameter_space(q, dev).validate(TUNING.config_payload(cfg))
        for effort in ("off", "default", "audit"):
            choices = {
                c for _, c in TUNING.choices(replace(q, autotune_effort=effort), dev)
            }
            assert cfg in choices, (effort, q, dev, cfg)
            if effort == "off":
                assert choices == {cfg}

    want_ev1 = DenseGemmConfig(
        backend="cutedsl",
        tile_m=32,
        tile_n=64,
        tile_k=128,
        load_path="tma",
        swap_ab=False,
        split_k_slices=None,
        large_m_unroll=True,
        target_occupancy=None,
        programmatic_serialization=False,
        evict_first=True,
        preserve_raster=None,
        prefill_variant=None,
    )
    want_ev0 = replace(want_ev1, evict_first=False)

    # Positive SM121 band: M=4..32, N=32768..202048, K=5120..7168 (expected_m=None and explicit).
    for dev in (gb10, gb10_40):
        for m in (4, 8, 16, 32):
            for n in (32768, 65536, 101056, 131072, 202048):
                for k in (5120, 6656, 7168):
                    for exp_m in (None, m):
                        _check_contract(_q(m, n, k, expected_m=exp_m), dev, want_ev1)
        _check_contract(
            _q(16, 101056, 6656, output_mode="provided"),
            dev,
            want_ev1,
        )
        _check_contract(
            _q(16, 101056, 6656, rhs_prefetch_ready=True),
            dev,
            want_ev0,
        )

    # FixedBlockscaledQuery lowering (the live tensor_fp8_linear / blockscaled.mm path).
    gb10_caps = SimpleNamespace(identity=gb10)
    for m, n, k, exp_m in (
        (8, 101056, 6656, None),
        (16, 101056, 6656, None),
        (16, 101056, 6656, 16),
        (32, 202048, 6656, None),
        (16, 32768, 5120, None),
    ):
        fixed_q = FixedBlockscaledQuery(
            recipe="tensor_fp8",
            call_kind="packed",
            max_rows=m,
            expected_m=exp_m,
            in_features=k,
            padded_in_features=k,
            out_features=n,
            input_dtype="float8_e4m3fn",
            output_dtype="bfloat16",
            alpha_mode="tensor",
            source_scale_form="none",
        )
        lowering, use_block = _fixed_lowering(fixed_q, gb10_caps)
        assert not use_block
        assert lowering.mma_tiler_mn == (32, 64)
        assert lowering.tile_k == 128
        assert lowering.load_path == "tma"
        assert not lowering.swap_ab
        assert lowering.policy.large_m_unroll is True
        assert lowering.evict_first is True

    # Negative boundaries on SM121 remain on pre-existing defaults.
    for q in (
        _q(1, 101056, 6656),
        _q(3, 101056, 6656),
        _q(48, 101056, 6656),
        _q(64, 101056, 6656),
        _q(16, 101056, 6656, expected_m=1),
        _q(16, 101056, 6656, expected_m=48),
        _q(16, 16384, 6656),
        _q(16, 32760, 6656),
        _q(16, 202112, 6656),
        _q(16, 101056, 4096),
        _q(16, 101056, 5056),
        _q(16, 101056, 7296),
        _q(16, 101056, 6656, batch=2),
        _q(16, 101056, 6656, output_dtype="float16"),
        _q(16, 101056, 6656, sm_count=188),
        _q(16, 101056, 6656, overrides={"mma_tiler_mn": (64, 64)}),
        _q(16, 101056, 6656, recipe="mxfp8"),
    ):
        cfg = TUNING.default_config(q, gb10)
        assert cfg != want_ev1, (q, cfg)
        TUNING.validate_config(q, cfg, gb10)
    with pytest.raises(ValueError, match="strided_a=True"):
        TUNING.default_config(_q(16, 101056, 6656, strided_a=True), gb10)

    # SM120 and SM103 remain unchanged.
    for dev in (sm120, sm103):
        for m, n, k in ((8, 101056, 6656), (16, 202048, 6656), (32, 65536, 5120)):
            q = _q(m, n, k)
            cfg = TUNING.default_config(q, dev)
            assert cfg != want_ev1, (dev, q, cfg)
            TUNING.validate_config(q, cfg, dev)


@pytest.mark.parametrize(
    ("rows", "n", "k"),
    [
        (8, 101056, 6656),
        (16, 32768, 6656),
    ],
)
def test_sm121_wide_tensor_fp8_decode_cuda_graph_parity(
    rows: int, n: int, k: int
) -> None:
    """SM121 wide-N tensor_fp8 decode default matches reference under frozen CUDA-graph replay."""
    require_b12x()
    require_mxf8_mma()
    if torch.cuda.get_device_capability() != (12, 1):
        pytest.skip("SM121 default-path GPU parity test")
    torch.manual_seed(20260901 + rows * 31 + n)
    source, weight, output_scale, packed = _make_inputs(rows, k, n)
    original = source.float().clone()
    with _prepared(source, packed) as plan:
        state = require_prepared(plan, "gemm.blockscaled.fixed")
        assert not state.use_block
        assert state.dense.lowering.mma_tiler_mn == (32, 64)
        assert state.dense.lowering.tile_k == 128
        assert state.dense.lowering.policy.large_m_unroll is True
        assert state.dense.lowering.evict_first is True

        eager = tensor_fp8_linear.mm(source, packed, plan=plan)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = tensor_fp8_linear.mm(source, packed, plan=plan)
        try:
            for factor in (1.0, -1.0, 0.5):
                source.copy_((original * factor).to(source.dtype))
                actual.fill_(float("nan"))
                torch.cuda.synchronize()
                before = torch.cuda.memory_stats()
                graph.replay()
                torch.cuda.synchronize()
                after = torch.cuda.memory_stats()
                for key in (
                    "allocation.all.allocated",
                    "allocation.all.freed",
                    "segment.all.allocated",
                    "segment.all.freed",
                ):
                    assert before[key] == after[key]
                expected = (source.float() @ weight.float().T) * output_scale
                assert torch.isfinite(actual).all()
                assert (
                    torch.nn.functional.cosine_similarity(
                        actual.float().flatten(), expected.flatten(), dim=0
                    )
                    >= 0.9999
                )
                torch.testing.assert_close(
                    actual.float(),
                    expected.to(actual.dtype).float(),
                    rtol=1e-2,
                    atol=2e-3,
                )
            assert torch.isfinite(eager).all()
        finally:
            graph.reset()
