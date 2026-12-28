"""NVFP4/MXFP4 functional-output target_occupancy tuning, lowering, and CUDAGraph replay."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from b12x._lib.dense_gemm.execution import dense_gemm
from b12x._lib.dense_gemm.preparation import _lower_dense_gemm
from b12x.gemm import blockscaled
from b12x.gemm._preparation import plan as plan_dense, mm as dense_mm
from b12x.gemm._tuning import (
    DenseGemmConfig,
    DenseGemmQuery,
    TUNING as DENSE_TUNING,
    knob_values,
)
from b12x.gemm.blockscaled._tuning import BlockscaledQuery, TUNING as BS_TUNING
from b12x.preparation import PreparationSession, PreparedCall
from b12x.preparation.types import DeviceIdentity
from b12x.testing.reference.helpers import require_b12x


_SM121 = DeviceIdentity(
    vendor="nvidia",
    product_name="NVIDIA GB10",
    compute_capability=(12, 1),
    sm_count=48,
)
_SM120 = DeviceIdentity(
    vendor="nvidia",
    product_name="NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
    compute_capability=(12, 0),
    sm_count=188,
)
_SM103 = DeviceIdentity(
    vendor="nvidia",
    product_name="NVIDIA B300",
    compute_capability=(10, 3),
    sm_count=148,
)


def _fp4_query(
    *,
    recipe: str = "nvfp4",
    m: int = 16,
    n: int = 19968,
    k: int = 6656,
    output_mode: str = "functional",
    autotune_effort: str = "default",
    entry_point: str = "gemm.mm",
) -> DenseGemmQuery:
    return DenseGemmQuery(
        recipe=recipe,
        entry_point=entry_point,
        weight_storage="native",
        output_dtype="bfloat16",
        batch=1,
        max_rows=m,
        in_features=k,
        out_features=n,
        output_mode=output_mode,
        expected_m=m,
        autotune_effort=autotune_effort,
    )


def _cpu_fp4_operands(m: int, n: int, k: int, batch: int = 1):
    a = torch.empty_strided(
        (m, k // 2, batch), (k // 2, 1, m * (k // 2)), dtype=torch.uint8
    ).zero_()
    b = torch.empty_strided(
        (n, k // 2, batch), (k // 2, 1, n * (k // 2)), dtype=torch.uint8
    ).zero_()
    k_blocks = (k // 16 + 3) // 4
    m_blocks = (m + 127) // 128
    n_blocks = (n + 127) // 128
    sfa = torch.empty_strided(
        (32, 4, m_blocks, 4, k_blocks, batch),
        (16, 4, k_blocks * 512, 1, 512, m_blocks * k_blocks * 512),
        dtype=torch.float8_e4m3fn,
    ).zero_()
    sfb = torch.empty_strided(
        (32, 4, n_blocks, 4, k_blocks, batch),
        (16, 4, k_blocks * 512, 1, 512, n_blocks * k_blocks * 512),
        dtype=torch.float8_e4m3fn,
    ).zero_()
    return (a, sfa), (b, sfb)


@pytest.mark.parametrize("recipe", ("nvfp4", "mxfp4"))
@pytest.mark.parametrize("output_mode", ("functional", "provided"))
def test_fp4_knob_values_expose_target_occupancy_in_functional_mode(
    recipe: str, output_mode: str
) -> None:
    q = _fp4_query(recipe=recipe, output_mode=output_mode, k=6656)
    assert knob_values(q)["target_occupancy"] == (1, 2, 3, 4)


def test_blockscaled_3d_functional_query_exposes_target_occupancy() -> None:
    lhs, rhs = _cpu_fp4_operands(16, 19968, 6656)
    alpha = torch.ones((1,), dtype=torch.float32)
    q = blockscaled.query_from_call(
        lhs,
        rhs,
        out=None,
        alpha=alpha,
        ab_dtype="float4_e2m1fn",
        sf_dtype="float8_e4m3fn",
        sf_vec_size=16,
        expected_m=16,
    )
    assert isinstance(q, DenseGemmQuery)
    assert q.entry_point == "gemm.blockscaled.mm"
    assert q.output_mode == "functional"
    assert knob_values(q)["target_occupancy"] == (1, 2, 3, 4)
    cands = [c for _, c in DENSE_TUNING.choices(q, _SM121)]
    assert {c.target_occupancy for c in cands} == {1, 2, 3, 4}


def test_non_fp4_recipes_keep_target_occupancy_none() -> None:
    for recipe in ("mxfp8", "tensor_fp8", "block_fp8"):
        q = DenseGemmQuery(
            recipe=recipe,
            entry_point="gemm.mm",
            weight_storage="native",
            output_dtype="bfloat16",
            batch=1,
            max_rows=16,
            in_features=4096,
            out_features=4096,
            output_mode="functional",
            expected_m=16,
        )
        assert knob_values(q)["target_occupancy"] == (None,)


@pytest.mark.parametrize("device", (_SM121, _SM120, _SM103))
@pytest.mark.parametrize("recipe", ("nvfp4", "mxfp4"))
@pytest.mark.parametrize(
    "m,n,k",
    (
        (1, 19968, 6656),
        (16, 19968, 6656),
        (64, 19968, 6656),
        (4096, 19968, 6656),
        (1, 6656, 9984),
        (16, 6656, 9984),
        (128, 32768, 4096),
    ),
)
def test_fp4_functional_matches_provided_defaults_and_effort_hierarchy(
    device: DeviceIdentity, recipe: str, m: int, n: int, k: int
) -> None:
    if recipe == "mxfp4" and k % 256 != 0:
        k = ((k + 255) // 256) * 256
    q_func = _fp4_query(
        recipe=recipe,
        m=m,
        n=n,
        k=k,
        output_mode="functional",
        autotune_effort="default",
    )
    q_prov = _fp4_query(
        recipe=recipe, m=m, n=n, k=k, output_mode="provided", autotune_effort="default"
    )

    def_func = DENSE_TUNING.default_config(q_func, device)
    def_prov = DENSE_TUNING.default_config(q_prov, device)
    assert def_func == def_prov
    assert def_func.target_occupancy in (1, 2)

    off_set = {
        c
        for _, c in DENSE_TUNING.choices(replace(q_func, autotune_effort="off"), device)
    }
    def_set = {c for _, c in DENSE_TUNING.choices(q_func, device)}
    aud_set = {
        c
        for _, c in DENSE_TUNING.choices(
            replace(q_func, autotune_effort="audit"), device
        )
    }
    prov_def_set = {c for _, c in DENSE_TUNING.choices(q_prov, device)}

    assert off_set == {def_func}
    assert def_func in def_set
    assert def_set == prov_def_set
    assert off_set <= def_set <= aud_set


def test_sm121_fp4_smem_feasible_occupancy_keeps_winners_and_prunes_infeasible() -> (
    None
):
    # Muse-Glimmer gate_up and down shapes on GB10 (48 SMs).
    q_up = _fp4_query(m=16, n=19968, k=6656, output_mode="functional")
    q_down = _fp4_query(m=16, n=6656, k=9984, output_mode="functional")

    up_def = {c for _, c in DENSE_TUNING.choices(q_up, _SM121)}
    up_aud = {
        c
        for _, c in DENSE_TUNING.choices(replace(q_up, autotune_effort="audit"), _SM121)
    }
    down_def = {c for _, c in DENSE_TUNING.choices(q_down, _SM121)}

    # Winning SM121 occupancies must be reachable in default search:
    # (64, 64, 256) occ=3 and (16, 64, 128/256) occ=2,3,4.
    assert any(
        c.tile_m == 64
        and c.tile_n == 64
        and c.tile_k == 256
        and not c.swap_ab
        and c.target_occupancy == 3
        for c in up_def
    )
    assert any(
        c.tile_m == 16
        and c.tile_n == 64
        and c.tile_k == 256
        and not c.swap_ab
        and c.target_occupancy == 2
        for c in down_def
    )
    # SMEM-infeasible (64, 128, 256) occ=3,4 and (64, 128, 512) occ=2,3,4 are
    # pruned at default effort but remain reachable in audit.
    infeasible_up = DenseGemmConfig(
        backend="cutedsl",
        tile_m=64,
        tile_n=128,
        tile_k=256,
        load_path="tma",
        swap_ab=False,
        split_k_slices=None,
        large_m_unroll=None,
        target_occupancy=3,
        programmatic_serialization=False,
        evict_first=True,
    )
    assert infeasible_up not in up_def
    assert infeasible_up in up_aud
    assert (
        DENSE_TUNING.configure(q_up, device=_SM121, override=infeasible_up).pinned
        == infeasible_up
    )

    # Compact blockscaled W4A4 search on SM121 stays bounded while exposing occ=2,3,4.
    bq_up = BlockscaledQuery(
        recipe="nvfp4",
        num_tokens=16,
        in_features=6656,
        padded_in_features=6656,
        out_features=19968,
        activation_mode="quantized",
        activation_scale_available=True,
        global_scale_kind="multiplier",
        output_mode="functional",
        workspace_form="provided",
        expected_m=16,
        autotune_effort="default",
    )
    bs_cands = [c for _, c in BS_TUNING.choices(bq_up, _SM121)]
    assert BS_TUNING.default_config(bq_up, _SM121) in bs_cands
    assert len(bs_cands) < 84
    assert {
        c.dense_config["target_occupancy"]
        for c in bs_cands
        if c.dense_config is not None
    } == {1, 2, 3, 4}


def test_lower_dense_gemm_allows_functional_target_occupancy_override() -> None:
    lhs, rhs = _cpu_fp4_operands(16, 128, 512)
    p = _lower_dense_gemm(
        lhs,
        rhs,
        None,
        ab_dtype="float4_e2m1fn",
        sf_dtype="float8_e4m3fn",
        c_dtype="bfloat16",
        sf_vec_size=16,
        sm_count=48,
        _target_occupancy_override=3,
    )
    assert p.output_provided is False
    assert p.target_occupancy_override == 3


def test_functional_dense_gemm_target_occupancy_override_reaches_compiler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x._lib.dense_gemm import launch as launch_mod

    recorded: dict[str, object] = {}

    def fake_compile(**kwargs):
        recorded.update(kwargs)

        def run(**_kwargs) -> None:
            return None

        return run

    monkeypatch.setattr(launch_mod, "_get_compiled_dense_gemm", fake_compile)
    lhs, rhs = _cpu_fp4_operands(16, 128, 512)
    alpha = torch.ones((1,), dtype=torch.float32)

    result = dense_gemm(
        lhs,
        rhs,
        out=None,
        alpha=alpha,
        ab_dtype="float4_e2m1fn",
        sf_dtype="float8_e4m3fn",
        c_dtype="bfloat16",
        sf_vec_size=16,
        sm_count=48,
        _target_occupancy_override=3,
    )

    assert result.shape == (16, 128, 1)
    assert result.dtype == torch.bfloat16
    assert recorded["target_occupancy_override"] == 3


def test_dense_gemm_launch_functional_fake_accepts_target_occupancy() -> None:
    from torch._subclasses.fake_tensor import FakeTensorMode
    import b12x._lib.dense_gemm.launch  # noqa: F401

    with FakeTensorMode():
        a = torch.empty((16, 256, 1), dtype=torch.uint8)
        b = torch.empty((128, 256, 1), dtype=torch.uint8)
        sfa = torch.empty((32, 4, 1, 4, 8, 1), dtype=torch.float8_e4m3fn)
        sfb = torch.empty((32, 4, 1, 4, 8, 1), dtype=torch.float8_e4m3fn)
        alpha = torch.empty((1,), dtype=torch.float32)
        out = torch.ops.b12x.dense_gemm_launch_functional(
            a,
            b,
            sfa,
            sfb,
            alpha,
            128,
            512,
            1,
            1,
            "float4_e2m1fn",
            "float8_e4m3fn",
            "bfloat16",
            "bfloat16",
            "float32",
            16,
            64,
            256,
            64,
            64,
            1,
            1,
            48,
            False,
            False,
            False,
            1,
            False,
            False,
            False,
            "tma",
            False,
            False,
            False,
            None,
            16,
            False,
            3,
        )
        assert tuple(out.shape) == (16, 128, 1)
        assert out.dtype == torch.bfloat16


def test_dense_contract_versions_bumped() -> None:
    assert DENSE_TUNING.candidate_contract_version == 59
    assert BS_TUNING.candidate_contract_version == 91


@pytest.mark.parametrize(
    "m,n,k,tile_m,tile_n,tile_k,occupancies",
    (
        (16, 512, 1024, 16, 64, 256, (1, 2, 3, 4)),
        (16, 512, 1024, 64, 64, 256, (1, 2, 3)),
    ),
)
def test_nvfp4_functional_target_occupancy_direct_and_cudagraph_cuda(
    m: int,
    n: int,
    k: int,
    tile_m: int,
    tile_n: int,
    tile_k: int,
    occupancies: tuple[int, ...],
) -> None:
    from .test_blockscaled_a16 import assert_close, make_weight

    require_b12x()
    torch.manual_seed(2026)
    act, decoded_a, _ = make_weight("nvfp4", m, k)
    weight, decoded_b, _ = make_weight("nvfp4", n, k)
    lhs = (act.values.unsqueeze(-1), act.scale_mma.view(torch.float8_e4m3fn))
    rhs = (weight.values.unsqueeze(-1), weight.scale_mma.view(torch.float8_e4m3fn))
    alpha = act.global_scale * weight.global_scale
    expected = decoded_a @ decoded_b.T

    ref = dense_gemm(
        lhs,
        rhs,
        out=None,
        alpha=alpha,
        ab_dtype="float4_e2m1fn",
        sf_dtype="float8_e4m3fn",
        c_dtype="bfloat16",
        sf_vec_size=16,
        mma_tiler_mn=(tile_m, tile_n),
        load_path="tma",
        swap_ab=False,
        _tile_k_override=tile_k,
        _target_occupancy_override=1,
    )
    assert_close(ref[..., 0], expected)

    for occ in occupancies:
        eager_out = dense_gemm(
            lhs,
            rhs,
            out=None,
            alpha=alpha,
            ab_dtype="float4_e2m1fn",
            sf_dtype="float8_e4m3fn",
            c_dtype="bfloat16",
            sf_vec_size=16,
            mma_tiler_mn=(tile_m, tile_n),
            load_path="tma",
            swap_ab=False,
            _tile_k_override=tile_k,
            _target_occupancy_override=occ,
        )
        assert torch.equal(eager_out, ref)

        # Verify prepared functional gemm.mm with CUDAGraph capture & replay.
        q = DenseGemmQuery(
            recipe="nvfp4",
            entry_point="gemm.mm",
            weight_storage="native",
            output_dtype="bfloat16",
            batch=1,
            max_rows=m,
            in_features=k,
            out_features=n,
            output_mode="functional",
            alpha_mode="tensor",
            expected_m=m,
        )
        cfg = DenseGemmConfig(
            backend="cutedsl",
            tile_m=tile_m,
            tile_n=tile_n,
            tile_k=tile_k,
            load_path="tma",
            swap_ab=False,
            split_k_slices=None,
            large_m_unroll=None,
            target_occupancy=occ,
            programmatic_serialization=False,
            evict_first=False,
        )
        p = plan_dense(q, override=cfg)
        with PreparationSession(
            device=lhs[0].device, autotune=False, compile_workers=0
        ) as session:
            with session.prepare(
                (
                    p.request(
                        name=f"nvfp4_func_occ{occ}",
                        prepare_call=lambda st: PreparedCall(
                            run=lambda: st.run(
                                lhs[0],
                                lhs[1],
                                rhs[0],
                                rhs[1],
                                alpha,
                                None,
                                None,
                                torch.bfloat16,
                                None,
                            )
                        ),
                    ),
                )
            ):
                session.freeze()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    captured_out = dense_mm(lhs, rhs, out=None, plan=p, alpha=alpha)
                captured_out.fill_(float("nan"))
                graph.replay()
                torch.cuda.synchronize()
                assert torch.equal(captured_out, ref)
                graph.reset()


def test_nvfp4_functional_autotune_selects_and_replays_cudagraph_cuda() -> None:
    from .test_blockscaled_a16 import assert_close, make_weight

    require_b12x()
    torch.manual_seed(2027)
    m, n, k = 16, 1024, 1024
    act, decoded_a, _ = make_weight("nvfp4", m, k)
    weight, decoded_b, _ = make_weight("nvfp4", n, k)
    lhs = (act.values.unsqueeze(-1), act.scale_mma.view(torch.float8_e4m3fn))
    rhs = (weight.values.unsqueeze(-1), weight.scale_mma.view(torch.float8_e4m3fn))
    alpha = act.global_scale * weight.global_scale
    expected = decoded_a @ decoded_b.T

    q = blockscaled.query_from_call(
        lhs,
        rhs,
        out=None,
        alpha=alpha,
        ab_dtype="float4_e2m1fn",
        sf_dtype="float8_e4m3fn",
        sf_vec_size=16,
        expected_m=m,
    )
    assert q.output_mode == "functional"
    p = blockscaled.plan(q)
    with PreparationSession(
        device=lhs[0].device, autotune=True, compile_workers=0
    ) as session:
        with session.prepare(
            (
                p.request(
                    name="nvfp4_func_autotune",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(
                            lhs[0],
                            lhs[1],
                            rhs[0],
                            rhs[1],
                            alpha,
                            None,
                            None,
                            torch.bfloat16,
                            None,
                        )
                    ),
                    benchmark_call=lambda st: PreparedCall(
                        run=lambda: st.run(
                            lhs[0],
                            lhs[1],
                            rhs[0],
                            rhs[1],
                            alpha,
                            None,
                            None,
                            torch.bfloat16,
                            None,
                        )
                    ),
                ),
            )
        ):
            session.freeze()
            selected = p.selection.config
            assert selected.target_occupancy in (1, 2, 3, 4)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured_out = blockscaled.mm(lhs, rhs, out=None, plan=p, alpha=alpha)
            captured_out.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            assert_close(captured_out[..., 0], expected)
            graph.reset()
