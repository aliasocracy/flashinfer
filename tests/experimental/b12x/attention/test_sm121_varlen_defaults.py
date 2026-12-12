"""CPU contract and GB10 CUDA parity tests for SM121 varlen attention defaults."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from b12x.attention import varlen
from b12x.attention.varlen._tuning import (
    TUNING,
    VarlenAttentionConfig,
    VarlenAttentionQuery,
)
from b12x.preparation import (
    DeviceIdentity,
    PreparationSession,
    PreparedCall,
    detect_device,
    require_prepared,
)

from ..conftest import require_b12x

SM121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
SM120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000")
SM103 = DeviceIdentity("nvidia", (10, 3), 148, "SM103")


def _query(
    *,
    variant: str = "varlen",
    dtype: str = "bfloat16",
    causal: bool = True,
    batch_size: int = 1,
    q_heads: int = 16,
    kv_heads: int = 16,
    q_head_dim: int = 192,
    v_head_dim: int = 128,
    max_seqlen_q: int = 2048,
    max_seqlen_k: int = 2048,
    window_size_left: int = -1,
    window_size_right: int = -1,
    block_sparse: bool = False,
    block_tile_m: int = 0,
    block_tile_n: int = 0,
    autotune_effort: str = "default",
) -> VarlenAttentionQuery:
    return VarlenAttentionQuery(
        variant=variant,
        dtype=dtype,
        causal=causal,
        batch_size=batch_size,
        q_heads=q_heads,
        kv_heads=kv_heads,
        q_head_dim=q_head_dim,
        v_head_dim=v_head_dim,
        query_rows=batch_size * max_seqlen_q,
        kv_rows=batch_size * max_seqlen_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        window_size_left=window_size_left,
        window_size_right=window_size_right,
        block_sparse=block_sparse,
        block_tile_m=block_tile_m,
        block_tile_n=block_tile_n,
        autotune_effort=autotune_effort,
    )


def _assert_contract(
    query: VarlenAttentionQuery,
    device: DeviceIdentity | None,
) -> VarlenAttentionConfig:
    TUNING.validate_query(query, device)
    cfg = TUNING.default_config(query, device)
    TUNING.validate_config(query, cfg, device)
    TUNING.parameter_space(query, device).validate(TUNING.config_payload(cfg))
    for effort in ("off", "default", "audit"):
        active = replace(query, autotune_effort=effort)
        choices = {cand for _, cand in TUNING.choices(active, device)}
        assert cfg in choices, (effort, device, query, cfg)
        if effort == "off":
            assert choices == {cfg}
    return cfg


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("kwargs", "want_tile"),
    [
        # D=192/128 BF16 causal prefill (full-context, chunked, and sliding-window).
        (
            dict(q_head_dim=192, v_head_dim=128, max_seqlen_q=512, max_seqlen_k=512),
            (128, 48),
        ),
        (
            dict(q_head_dim=192, v_head_dim=128, max_seqlen_q=2048, max_seqlen_k=2048),
            (128, 48),
        ),
        (
            dict(q_head_dim=192, v_head_dim=128, max_seqlen_q=256, max_seqlen_k=4096),
            (128, 48),
        ),
        (
            dict(
                q_head_dim=192,
                v_head_dim=128,
                max_seqlen_q=4096,
                max_seqlen_k=4096,
                window_size_left=512,
            ),
            (128, 48),
        ),
        (
            dict(
                variant="batched",
                q_head_dim=192,
                v_head_dim=128,
                max_seqlen_q=2048,
                max_seqlen_k=2048,
            ),
            (128, 48),
        ),
        # D=256/256 full-context causal prefill: (64, 64) for BF16 Lk>=1536 and B*Hq>=16,
        # (64, 48) for 1024<=Lk<1536, narrow B*Hq<16, or FP16.
        (
            dict(
                q_head_dim=256,
                v_head_dim=256,
                q_heads=16,
                kv_heads=4,
                max_seqlen_q=1024,
                max_seqlen_k=1024,
            ),
            (64, 48),
        ),
        (
            dict(
                q_head_dim=256,
                v_head_dim=256,
                q_heads=16,
                kv_heads=4,
                max_seqlen_q=1536,
                max_seqlen_k=1536,
            ),
            (64, 64),
        ),
        (
            dict(
                q_head_dim=256,
                v_head_dim=256,
                q_heads=16,
                kv_heads=4,
                max_seqlen_q=128,
                max_seqlen_k=4096,
            ),
            (64, 64),
        ),
        (
            dict(
                q_head_dim=256,
                v_head_dim=256,
                q_heads=8,
                kv_heads=2,
                max_seqlen_q=4096,
                max_seqlen_k=4096,
            ),
            (64, 48),
        ),
        (
            dict(
                q_head_dim=256,
                v_head_dim=256,
                batch_size=2,
                q_heads=8,
                kv_heads=2,
                max_seqlen_q=2048,
                max_seqlen_k=2048,
            ),
            (64, 64),
        ),
        (
            dict(
                dtype="float16",
                q_head_dim=256,
                v_head_dim=256,
                q_heads=16,
                kv_heads=4,
                max_seqlen_q=4096,
                max_seqlen_k=4096,
            ),
            (64, 48),
        ),
    ],
)
def test_sm121_varlen_causal_defaults_and_autotuner_reachability(
    kwargs: dict[str, object],
    want_tile: tuple[int, int],
) -> None:
    q = _query(**kwargs)
    cfg = _assert_contract(q, SM121)
    assert (cfg.tile_m, cfg.tile_n) == want_tile


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("kwargs", "want_tile"),
    [
        # D=192/128 boundaries: short Lk < 512, FP16, non-causal, block_sparse stay (128, 64).
        (
            dict(q_head_dim=192, v_head_dim=128, max_seqlen_q=256, max_seqlen_k=256),
            (128, 64),
        ),
        (
            dict(
                dtype="float16",
                q_head_dim=192,
                v_head_dim=128,
                max_seqlen_q=2048,
                max_seqlen_k=2048,
            ),
            (128, 64),
        ),
        (
            dict(
                causal=False,
                q_head_dim=192,
                v_head_dim=128,
                max_seqlen_q=2048,
                max_seqlen_k=2048,
            ),
            (128, 64),
        ),
        (
            dict(
                block_sparse=True,
                block_tile_m=128,
                block_tile_n=64,
                q_head_dim=192,
                v_head_dim=128,
                max_seqlen_q=2048,
                max_seqlen_k=2048,
            ),
            (128, 64),
        ),
        # D=256/256 boundaries: short Lk < 1024, sliding-window, non-causal, block_sparse.
        (
            dict(
                q_head_dim=256,
                v_head_dim=256,
                q_heads=16,
                kv_heads=4,
                max_seqlen_q=768,
                max_seqlen_k=768,
            ),
            (64, 32),
        ),
        (
            dict(
                q_head_dim=256,
                v_head_dim=256,
                q_heads=16,
                kv_heads=4,
                max_seqlen_q=4096,
                max_seqlen_k=4096,
                window_size_left=512,
            ),
            (64, 32),
        ),
        (
            dict(
                causal=False,
                q_head_dim=256,
                v_head_dim=256,
                q_heads=16,
                kv_heads=4,
                max_seqlen_q=4096,
                max_seqlen_k=4096,
            ),
            (64, 48),
        ),
        (
            dict(
                block_sparse=True,
                block_tile_m=64,
                block_tile_n=32,
                q_head_dim=256,
                v_head_dim=256,
                q_heads=16,
                kv_heads=4,
                max_seqlen_q=4096,
                max_seqlen_k=4096,
            ),
            (64, 32),
        ),
        # Asymmetric v_head_dim and right-only local windows stay unchanged on SM121.
        (
            dict(
                q_head_dim=192,
                v_head_dim=64,
                max_seqlen_q=2048,
                max_seqlen_k=2048,
            ),
            (128, 64),
        ),
        (
            dict(
                q_head_dim=256,
                v_head_dim=128,
                q_heads=16,
                kv_heads=4,
                max_seqlen_q=4096,
                max_seqlen_k=4096,
            ),
            (64, 32),
        ),
        (
            dict(
                q_head_dim=256,
                v_head_dim=256,
                q_heads=16,
                kv_heads=4,
                max_seqlen_q=4096,
                max_seqlen_k=4096,
                window_size_right=512,
            ),
            (64, 32),
        ),
        # D=128 and D=64 stay unchanged on SM121.
        (
            dict(q_head_dim=128, v_head_dim=128, max_seqlen_q=2048, max_seqlen_k=2048),
            (128, 64),
        ),
        (
            dict(q_head_dim=64, v_head_dim=64, max_seqlen_q=2048, max_seqlen_k=2048),
            (128, 128),
        ),
    ],
)
def test_sm121_varlen_preserves_unqualified_boundaries(
    kwargs: dict[str, object],
    want_tile: tuple[int, int],
) -> None:
    q = _query(**kwargs)
    cfg = _assert_contract(q, SM121)
    assert (cfg.tile_m, cfg.tile_n) == want_tile


@pytest.mark.cpu_only
@pytest.mark.parametrize("device", (SM120, SM103, None))
def test_non_sm121_defaults_remain_unchanged(device: DeviceIdentity | None) -> None:
    q192 = _query(q_head_dim=192, v_head_dim=128, max_seqlen_q=2048, max_seqlen_k=2048)
    assert TUNING.default_config(q192, device) == VarlenAttentionConfig(
        tile_m=128, tile_n=64
    )
    q256 = _query(
        q_head_dim=256,
        v_head_dim=256,
        q_heads=16,
        kv_heads=4,
        max_seqlen_q=4096,
        max_seqlen_k=4096,
    )
    assert TUNING.default_config(q256, device) == VarlenAttentionConfig(
        tile_m=64, tile_n=32
    )


@pytest.mark.cpu_only
def test_window_size_left_key_separation_and_validation() -> None:
    full = _query(
        q_head_dim=256,
        v_head_dim=256,
        q_heads=16,
        kv_heads=4,
        max_seqlen_q=4096,
        max_seqlen_k=4096,
        window_size_left=-1,
    )
    swa = replace(full, window_size_left=512)
    assert TUNING.encode_query(full) != TUNING.encode_query(swa)
    with pytest.raises(ValueError, match="window_size_left"):
        TUNING.validate_query(replace(full, window_size_left=-2), SM121)
    with pytest.raises(ValueError, match="window_size_left"):
        TUNING.validate_query(replace(full, window_size_left=True), SM121)
    swa_right = replace(full, window_size_right=512)
    assert TUNING.encode_query(full) != TUNING.encode_query(swa_right)
    with pytest.raises(ValueError, match="window_size_right"):
        TUNING.validate_query(replace(full, window_size_right=-2), SM121)
    with pytest.raises(ValueError, match="window_size_right"):
        TUNING.validate_query(replace(full, window_size_right=True), SM121)


@pytest.mark.parametrize(
    ("hq", "hkv", "dq", "dv", "seq", "dtype", "window", "want_tile"),
    [
        (16, 16, 192, 128, 1024, torch.bfloat16, None, (128, 48)),
        (16, 16, 192, 128, 1024, torch.bfloat16, (512, 0), (128, 48)),
        (16, 4, 256, 256, 1024, torch.bfloat16, None, (64, 48)),
        (16, 4, 256, 256, 2048, torch.bfloat16, None, (64, 64)),
        (16, 4, 256, 256, 2048, torch.float16, None, (64, 48)),
        (16, 4, 256, 256, 2048, torch.bfloat16, (512, 0), (64, 32)),
    ],
)
def test_sm121_varlen_default_cudagraph_and_reference_parity(
    hq: int,
    hkv: int,
    dq: int,
    dv: int,
    seq: int,
    dtype: torch.dtype,
    window: tuple[int, int] | None,
    want_tile: tuple[int, int],
) -> None:
    device = torch.device(require_b12x())
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    identity = detect_device(device).identity
    if identity.compute_capability != (12, 1):
        pytest.skip("SM121 varlen default parity test requires SM121")

    gen = torch.Generator(device=device).manual_seed(20261212 + dq + seq)
    q = (torch.randn((seq, hq, dq), device=device, generator=gen) * 0.25).to(dtype)
    k = (torch.randn((seq, hkv, dq), device=device, generator=gen) * 0.25).to(dtype)
    v = (torch.randn((seq, hkv, dv), device=device, generator=gen) * 0.25).to(dtype)
    cu = torch.tensor([0, seq], device=device, dtype=torch.int32)
    out_def = torch.full((seq, hq, dv), float("nan"), device=device, dtype=dtype)
    out_graph = torch.full((seq, hq, dv), float("nan"), device=device, dtype=dtype)
    out_base = torch.full((seq, hq, dv), float("nan"), device=device, dtype=dtype)

    base_tile = (128, 64) if dq == 192 else (64, 32)
    def_plan = varlen.plan(
        q,
        k,
        v,
        cu,
        cu,
        max_seqlen_q=seq,
        max_seqlen_k=seq,
        causal=True,
        window_size=window,
    )
    def_cfg = TUNING.default_config(def_plan.query, identity)
    assert (def_cfg.tile_m, def_cfg.tile_n) == want_tile

    base_plan = varlen.plan(
        q,
        k,
        v,
        cu,
        cu,
        max_seqlen_q=seq,
        max_seqlen_k=seq,
        causal=True,
        window_size=window,
        override=VarlenAttentionConfig(tile_m=base_tile[0], tile_n=base_tile[1]),
    )

    def _mk(out_buf):
        def _prep(st):
            (spec,) = st.scratch_plan.scratch_specs()
            sc = torch.empty(spec.shape, dtype=spec.dtype, device=device)
            b = st.bind(
                scratch=sc,
                q=q,
                k=k,
                v=v,
                cu_seqlens_q=cu,
                cu_seqlens_k=cu,
                out=out_buf,
                max_seqlen_q=seq,
                max_seqlen_k=seq,
            )
            return PreparedCall(
                run=lambda: st.run(b), owners=(q, k, v, cu, out_buf, sc)
            )

        return _prep

    with PreparationSession(device=device, autotune=False) as session:
        session.prepare(
            (
                def_plan.request(name="sm121_def", prepare_call=_mk(out_def)),
                base_plan.request(name="legacy_base", prepare_call=_mk(out_base)),
            )
        )
        st_def = require_prepared(def_plan, "attention.varlen", device)
        st_base = require_prepared(base_plan, "attention.varlen", device)
        (spec_def,) = st_def.scratch_plan.scratch_specs()
        (spec_base,) = st_base.scratch_plan.scratch_specs()
        sc_def = torch.empty(spec_def.shape, dtype=spec_def.dtype, device=device)
        sc_base = torch.empty(spec_base.shape, dtype=spec_base.dtype, device=device)

        b_def = varlen.bind(
            def_plan,
            scratch=sc_def,
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            out=out_def,
            max_seqlen_q=seq,
            max_seqlen_k=seq,
        )
        b_base = varlen.bind(
            base_plan,
            scratch=sc_base,
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            out=out_base,
            max_seqlen_q=seq,
            max_seqlen_k=seq,
        )
        varlen.run(b_def)
        varlen.run(b_base)
        torch.cuda.synchronize()
        assert torch.isfinite(out_def).all()
        assert torch.isfinite(out_base).all()

        b_graph = varlen.bind(
            def_plan,
            scratch=sc_def,
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            out=out_graph,
            max_seqlen_q=seq,
            max_seqlen_k=seq,
        )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            varlen.run(b_graph)
        out_graph.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.isfinite(out_graph).all()
        torch.testing.assert_close(out_graph, out_def, atol=0.0, rtol=0.0)
        tol = 1.5e-2 if dtype == torch.bfloat16 else 3e-3
        torch.testing.assert_close(out_def, out_base, atol=tol, rtol=tol)
