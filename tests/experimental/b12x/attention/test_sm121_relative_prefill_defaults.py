"""Contract, autotuner reachability, and GB10 CUDA parity tests for SM121 relative_prefill."""

from __future__ import annotations

import pytest
import torch

from b12x.attention.relative_prefill._tuning import (
    TUNING,
    RelativePrefillConfig,
    RelativePrefillQuery,
    _base_default_config,
    _default_config,
    _validate_config,
)
from b12x.preparation import DeviceIdentity, detect_device

from ..conftest import require_b12x

GB10 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(12, 1),
    sm_count=48,
    product_name="nvidia gb10",
)
SM120 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(12, 0),
    sm_count=170,
    product_name="nvidia rtx 5090",
)
SM103 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(10, 3),
    sm_count=148,
    product_name="nvidia b300",
)


def _iter_configs(
    query: RelativePrefillQuery, device: DeviceIdentity | None
) -> list[RelativePrefillConfig]:
    return [cfg for _, cfg in TUNING.iterate(TUNING.configure(query, device=device))]


def _query(
    *,
    num_q_heads: int = 24,
    num_kv_heads: int = 8,
    max_total_q: int = 2048,
    max_batch: int = 1,
    sm_count: int = 48,
    window_left: int = -1,
    autotune_effort: str = "default",
) -> RelativePrefillQuery:
    return RelativePrefillQuery(
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=128,
        page_size=128,
        rel_extent=1024,
        max_batch=max_batch,
        max_total_q=max_total_q,
        sm_count=sm_count,
        window_left=window_left,
        autotune_effort=autotune_effort,
    )


@pytest.mark.parametrize(
    ("hq", "hkv", "max_total_q"),
    [
        (24, 8, 128),
        (24, 8, 512),
        (24, 8, 2048),
        (24, 8, 4096),
        (12, 4, 1024),
        (12, 4, 2048),
        (12, 4, 4096),
        (6, 2, 4096),
        (24, 4, 128),
        (24, 4, 1024),
        (24, 4, 2048),
        (24, 4, 4096),
        (12, 2, 512),
        (12, 2, 2048),
        (12, 2, 4096),
        (32, 4, 2048),
        (16, 4, 2048),
        (16, 8, 2048),
    ],
)
def test_sm121_windowed_relative_prefill_uses_ungrouped_q64(
    hq: int, hkv: int, max_total_q: int
) -> None:
    q = _query(
        num_q_heads=hq,
        num_kv_heads=hkv,
        max_total_q=max_total_q,
        window_left=1023,
    )
    cfg = TUNING.default_config(q, GB10)
    TUNING.validate_config(q, cfg, GB10)
    assert cfg == RelativePrefillConfig(
        q_tile_tokens=64,
        grouped=False,
        stage_rows=64,
        bn_sub=64,
        num_stages=3,
        split_kv=False,
        max_splits=1,
        min_stages_per_split=16,
        q_in_smem=False,
    )


def test_sm121_windowed_small_q_keeps_base_default() -> None:
    q = _query(num_q_heads=24, num_kv_heads=8, max_total_q=64, window_left=1023)
    assert TUNING.default_config(q, GB10) == _base_default_config(q)


@pytest.mark.parametrize(
    ("hq", "hkv", "max_total_q", "want_min_stages"),
    [
        (24, 8, 256, 4),
        (24, 8, 512, 4),
        (24, 8, 1024, 4),
        (24, 8, 2048, 16),
        (24, 8, 4096, 16),
        (12, 4, 512, 4),
        (12, 4, 1024, 4),
        (12, 4, 2048, 16),
        (12, 4, 4096, 16),
        (6, 2, 1024, 4),
        (6, 2, 2048, 16),
        (6, 2, 4096, 16),
        (24, 4, 256, 4),
        (24, 4, 512, 4),
        (24, 4, 2048, 16),
        (24, 4, 4096, 16),
        (12, 2, 512, 4),
        (12, 2, 2048, 16),
        (12, 2, 4096, 16),
        (12, 2, 8192, 16),
        (16, 16, 4096, 16),
    ],
)
def test_sm121_full_relative_prefill_uses_ungrouped_q64_no_split(
    hq: int, hkv: int, max_total_q: int, want_min_stages: int
) -> None:
    q = _query(
        num_q_heads=hq,
        num_kv_heads=hkv,
        max_total_q=max_total_q,
        window_left=-1,
    )
    cfg = TUNING.default_config(q, GB10)
    TUNING.validate_config(q, cfg, GB10)
    assert cfg == RelativePrefillConfig(
        q_tile_tokens=64,
        grouped=False,
        stage_rows=64,
        bn_sub=64,
        num_stages=3,
        split_kv=False,
        max_splits=1,
        min_stages_per_split=want_min_stages,
        q_in_smem=False,
    )


@pytest.mark.parametrize(
    ("hq", "hkv", "max_total_q", "want_splits"),
    [
        # Short-Q chunked prefills where legacy split_kv >= 3 is needed on 48 SMs.
        (12, 4, 256, 3),
        (6, 2, 256, 6),
        (12, 2, 256, 3),
        (6, 2, 512, 3),
        # Tiny Q below the SM121 promotion threshold.
        (24, 8, 64, 6),
        (24, 8, 128, 3),
    ],
)
def test_sm121_full_short_q_preserves_legacy_split_kv(
    hq: int, hkv: int, max_total_q: int, want_splits: int
) -> None:
    q = _query(
        num_q_heads=hq,
        num_kv_heads=hkv,
        max_total_q=max_total_q,
        window_left=-1,
    )
    base = _base_default_config(q)
    assert base.max_splits == want_splits
    assert TUNING.default_config(q, GB10) == base


@pytest.mark.parametrize("device", [SM120, SM103, None])
@pytest.mark.parametrize("window_left", [-1, 1023])
@pytest.mark.parametrize(
    ("hq", "hkv", "t"), [(24, 8, 4096), (24, 4, 2048), (12, 2, 4096)]
)
def test_non_sm121_defaults_are_unchanged(
    device: DeviceIdentity | None,
    window_left: int,
    hq: int,
    hkv: int,
    t: int,
) -> None:
    sm = 170 if device is None else device.sm_count
    q = _query(
        num_q_heads=hq,
        num_kv_heads=hkv,
        max_total_q=t,
        sm_count=sm,
        window_left=window_left,
    )
    assert TUNING.default_config(q, device) == _base_default_config(q)
    # One-argument helper compatibility is preserved.
    assert _default_config(q) == _base_default_config(q)


def test_autotuner_knobs_reach_sm121_and_legacy_configs_across_efforts() -> None:
    assert TUNING.candidate_contract_version == 2
    for window_left in (-1, 1023):
        for hq, hkv, t in ((24, 8, 4096), (24, 4, 2048), (12, 2, 4096), (12, 4, 256)):
            for effort in ("off", "default", "audit"):
                for dev, sm in ((GB10, 48), (SM120, 170), (SM103, 148), (None, 170)):
                    q = _query(
                        num_q_heads=hq,
                        num_kv_heads=hkv,
                        max_total_q=t,
                        sm_count=sm,
                        window_left=window_left,
                        autotune_effort=effort,
                    )
                    default_cfg = TUNING.default_config(q, dev)
                    TUNING.validate_config(q, default_cfg, dev)
                    cands = _iter_configs(q, dev)
                    assert default_cfg in cands
                    if effort == "off":
                        assert cands == [default_cfg]
                    else:
                        base_cfg = _base_default_config(q)
                        assert base_cfg in cands
                        ungrouped_q64 = RelativePrefillConfig(
                            q_tile_tokens=64,
                            grouped=False,
                            stage_rows=64,
                            bn_sub=64,
                            num_stages=3,
                            split_kv=False,
                            max_splits=1,
                            min_stages_per_split=16
                            if (window_left >= 0 or t >= 2048)
                            else 4,
                            q_in_smem=False,
                        )
                        assert ungrouped_q64 in cands
                        if effort == "default":
                            assert len(cands) <= 6
                        if effort == "audit":
                            assert any(c.num_stages == 4 for c in cands)
                            q_default = _query(
                                num_q_heads=hq,
                                num_kv_heads=hkv,
                                max_total_q=t,
                                sm_count=sm,
                                window_left=window_left,
                                autotune_effort="default",
                            )
                            assert set(_iter_configs(q_default, dev)) < set(cands)


def test_parameter_space_propagates_effort_admission_levels_and_small_t_cap() -> None:
    from b12x.preparation._efficiency import AutotuneEffort
    from b12x.preparation._ledger import admission_levels

    for effort in (AutotuneEffort.OFF, AutotuneEffort.DEFAULT, AutotuneEffort.AUDIT):
        q = _query(
            num_q_heads=24,
            num_kv_heads=8,
            max_total_q=2048,
            sm_count=48,
            window_left=-1,
            autotune_effort=effort.value,
        )
        space = TUNING.parameter_space(q, GB10)
        assert space.autotune_effort is effort

    # admission_levels must distinguish default-tier from audit-only candidates.
    q_audit = _query(
        num_q_heads=24,
        num_kv_heads=8,
        max_total_q=2048,
        sm_count=48,
        window_left=-1,
        autotune_effort="audit",
    )
    space_audit = TUNING.parameter_space(q_audit, GB10)
    default_entries = list(
        TUNING.iterate(
            TUNING.configure(
                _query(
                    num_q_heads=24,
                    num_kv_heads=8,
                    max_total_q=2048,
                    sm_count=48,
                    window_left=-1,
                    autotune_effort="default",
                ),
                device=GB10,
            )
        )
    )
    audit_entries = list(TUNING.iterate(TUNING.configure(q_audit, device=GB10)))
    levels, legal_by_effort = admission_levels(space_audit, audit_entries)
    assert "default" in levels
    assert "audit" in levels
    assert sum(1 for lv in levels if lv == "default") == len(default_entries)
    assert legal_by_effort["default"] < legal_by_effort["audit"]

    # Small-T (max_total_q=32 < 64) must stay compact (<= 6 configs) under DEFAULT effort.
    q_small = _query(
        num_q_heads=6,
        num_kv_heads=2,
        max_total_q=32,
        sm_count=48,
        window_left=-1,
        autotune_effort="default",
    )
    small_cands = _iter_configs(q_small, GB10)
    assert TUNING.default_config(q_small, GB10) in small_cands
    assert len(small_cands) <= 6


@pytest.mark.parametrize(
    ("hq", "hkv", "max_total_q", "window_left"),
    [
        # Windowed small-head T=128: ceil(128/64) * Hq = 12..24 < 48 SMs -> keep base.
        (6, 2, 128, 1023),
        (8, 2, 128, 1023),
        (12, 2, 128, 1023),
        (12, 4, 128, 1023),
        # Full MHA (group_size == 1) wave-fill max_splits == 2: ceil(512/64)*3 = 24 < 48 SMs -> keep base.
        (3, 3, 512, -1),
        (2, 2, 768, -1),
    ],
)
def test_sm121_wave_saturation_guard_preserves_base_when_ungrouped_q64_underfills_sms(
    hq: int, hkv: int, max_total_q: int, window_left: int
) -> None:
    q = _query(
        num_q_heads=hq,
        num_kv_heads=hkv,
        max_total_q=max_total_q,
        sm_count=48,
        window_left=window_left,
    )
    assert ((max_total_q + 63) // 64) * hq < q.sm_count
    assert TUNING.default_config(q, GB10) == _base_default_config(q)


def test_validate_config_rejects_split_kv_with_single_split() -> None:
    q = _query(num_q_heads=24, num_kv_heads=8, max_total_q=2048, window_left=-1)
    bad = RelativePrefillConfig(
        q_tile_tokens=64,
        grouped=False,
        stage_rows=64,
        bn_sub=64,
        num_stages=3,
        split_kv=True,
        max_splits=1,
        min_stages_per_split=16,
        q_in_smem=False,
    )
    with pytest.raises(ValueError, match="max_splits >= 2"):
        _validate_config(q, bad)


@pytest.mark.parametrize(
    ("hq", "hkv", "max_total_q", "window_left"),
    [
        # Full Inkling-2 Mini TP2 & Small TP4 (including non-64-multiple T=300)
        (12, 4, 2048, -1),
        (12, 2, 2048, -1),
        (24, 8, 300, -1),
        # Windowed Inkling-2 Mini TP2 & Small TP2 (including non-64-multiple T=300)
        (12, 4, 2048, 1023),
        (24, 4, 2048, 1023),
        (24, 4, 300, 1023),
    ],
)
@torch.inference_mode()
def test_sm121_relative_prefill_default_parity_and_cudagraph(
    hq: int, hkv: int, max_total_q: int, window_left: int
) -> None:
    device = require_b12x()
    identity = detect_device(device).identity
    if identity.compute_capability != (12, 1):
        pytest.skip("SM121 (GB10) hardware required")

    from b12x.attention import relative_prefill as rp
    from b12x.attention.relative_prefill._preparation import (
        scratch_specs as rp_scratch_specs,
    )
    from b12x.preparation import PreparationSession, PreparedCall

    caps = rp.Caps(
        device=device,
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim=128,
        page_size=128,
        rel_extent=1024,
        max_batch=1,
        max_total_q=max_total_q,
        window_left=window_left,
    )
    plan_def = rp.plan(caps)
    base_cfg = _base_default_config(plan_def.query)
    plan_base = rp.plan(caps, override=base_cfg)

    gen = torch.Generator(device=device).manual_seed(42 + hq + max_total_q)
    q_t = (
        torch.randn(
            (max_total_q, hq, 128), dtype=torch.bfloat16, device=device, generator=gen
        )
        * 0.2
    )
    if window_left >= 0:
        staged_len = ((max_total_q + window_left + 1 + 63) // 64) * 64
        k_cache = torch.randn(
            (1, staged_len, hkv, 128),
            dtype=torch.bfloat16,
            device=device,
            generator=gen,
        ).to(torch.float8_e4m3fn)
        v_cache = torch.randn(
            (1, staged_len, hkv, 128),
            dtype=torch.bfloat16,
            device=device,
            generator=gen,
        ).to(torch.float8_e4m3fn)
        pt = torch.zeros((1, 1), dtype=torch.int32, device=device)
        lengths = torch.tensor(
            [max_total_q + window_left], dtype=torch.int32, device=device
        )
    else:
        pages = (max_total_q + 127) // 128 + 2
        k_cache = torch.randn(
            (pages, 128, hkv, 128), dtype=torch.bfloat16, device=device, generator=gen
        ).to(torch.float8_e4m3fn)
        v_cache = torch.randn(
            (pages, 128, hkv, 128), dtype=torch.bfloat16, device=device, generator=gen
        ).to(torch.float8_e4m3fn)
        pt = torch.arange(pages, dtype=torch.int32, device=device).view(1, pages)
        lengths = torch.tensor([max_total_q], dtype=torch.int32, device=device)
    cu_q = torch.tensor([0, max_total_q], dtype=torch.int32, device=device)
    bias = (
        torch.randn(
            (max_total_q, hq, 1024), dtype=torch.bfloat16, device=device, generator=gen
        )
        * 0.1
    )
    gate = (
        torch.randn(
            (max_total_q, hq, 128), dtype=torch.bfloat16, device=device, generator=gen
        )
        * 0.2
    )
    sink = torch.zeros((max_total_q, hq), dtype=torch.bfloat16, device=device)

    def _make_prep(state, plan):
        sc = tuple(
            torch.empty(sp.shape, dtype=sp.dtype, device=device)
            for sp in rp_scratch_specs(state.query, state.config, device)
        )
        out = torch.empty_like(q_t)
        b = state.bind(
            plan=plan,
            scratch=sc,
            q=q_t,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=pt,
            lengths=lengths,
            cu_seqlens_q=cu_q,
            bias=bias,
            gate=gate,
            sink=sink,
            gated=out,
        )
        return PreparedCall(run=lambda: state.run(b), output=out, owners=(sc, b))

    with PreparationSession(device=device, autotune=False, compile_workers=2) as sess:
        sess.prepare(
            (
                plan_def.request(
                    name="sm121-def", prepare_call=lambda st: _make_prep(st, plan_def)
                ),
                plan_base.request(
                    name="legacy-base",
                    prepare_call=lambda st: _make_prep(st, plan_base),
                ),
            )
        )
        st_def = plan_def.prepared.state
        st_base = plan_base.prepared.state
        assert st_def.config.q_tile_tokens == 64
        assert st_def.config.grouped is False
        assert st_def.config.split_kv is False

        out_def = torch.full_like(q_t, float("nan"))
        out_base = torch.full_like(q_t, float("nan"))
        out_graph = torch.full_like(q_t, float("nan"))
        sc_def = tuple(
            torch.empty(sp.shape, dtype=sp.dtype, device=device)
            for sp in rp_scratch_specs(st_def.query, st_def.config, device)
        )
        sc_base = tuple(
            torch.empty(sp.shape, dtype=sp.dtype, device=device)
            for sp in rp_scratch_specs(st_base.query, st_base.config, device)
        )
        b_def = st_def.bind(
            plan=plan_def,
            scratch=sc_def,
            q=q_t,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=pt,
            lengths=lengths,
            cu_seqlens_q=cu_q,
            bias=bias,
            gate=gate,
            sink=sink,
            gated=out_def,
        )
        b_base = st_base.bind(
            plan=plan_base,
            scratch=sc_base,
            q=q_t,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=pt,
            lengths=lengths,
            cu_seqlens_q=cu_q,
            bias=bias,
            gate=gate,
            sink=sink,
            gated=out_base,
        )
        st_def.run(b_def)
        st_base.run(b_base)
        torch.cuda.synchronize()
        assert torch.isfinite(out_def).all()
        assert torch.isfinite(out_base).all()
        torch.testing.assert_close(
            out_def.float(), out_base.float(), atol=2e-2, rtol=2e-2
        )

        # Capture CUDA graph and verify 0-ULP bit-identical replay after mutating inputs.
        b_graph = st_def.bind(
            plan=plan_def,
            scratch=sc_def,
            q=q_t,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=pt,
            lengths=lengths,
            cu_seqlens_q=cu_q,
            bias=bias,
            gate=gate,
            sink=sink,
            gated=out_graph,
        )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            st_def.run(b_graph)
        q_t.copy_(
            torch.randn(q_t.shape, dtype=torch.bfloat16, device=device, generator=gen)
            * 0.2
        )
        bias.copy_(
            torch.randn(bias.shape, dtype=torch.bfloat16, device=device, generator=gen)
            * 0.1
        )
        out_graph.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        graph_copy = out_graph.clone()

        out_def.fill_(float("nan"))
        st_def.run(b_def)
        torch.cuda.synchronize()
        assert torch.equal(graph_copy, out_def)
