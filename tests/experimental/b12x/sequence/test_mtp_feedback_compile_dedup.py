"""Compile-job, CuTe cubin, and multi-bucket CUDA parity tests for MTP feedback."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from b12x.preparation import DeviceIdentity, PreparationSession, PreparedCall
from b12x.sequence import mtp_feedback as mtp
from b12x.sequence.mtp_feedback import (
    _cute_prefill_config as prefill_cfg,
    _preparation,
    _tuning,
)

from ..conftest import require_b12x

SM121_48 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")


def test_canonical_compile_max_tokens_preserves_projection_tile_configs() -> None:
    for hidden_size in prefill_cfg.QWEN_HIDDEN_SIZES:
        for max_tokens in (
            1,
            2,
            3,
            4,
            5,
            6,
            8,
            12,
            16,
            24,
            32,
            48,
            64,
            80,
            96,
            128,
            192,
            256,
            272,
            288,
            384,
            512,
            1024,
            1040,
            1056,
            2048,
            4096,
        ):
            q = _tuning.MtpFeedbackQuery(
                dtype="bfloat16",
                max_tokens=max_tokens,
                hidden_size=hidden_size,
                streams=4,
            )
            canonical = _preparation._canonical_compile_max_tokens(q)
            assert _preparation._select_projection_tile_pair(
                canonical, 4, hidden_size
            ) == _preparation._select_projection_tile_pair(max_tokens, 4, hidden_size)


def test_mtp_feedback_compile_jobs_deduplicate_across_tile_equivalent_capacities() -> (
    None
):
    detected = SimpleNamespace(ordinal=0, identity=SM121_48)
    buckets = (1, 2, 3, 4, 5, 6, 8, 12, 16, 32, 64, 128, 256, 512, 1024, 2048)
    jobs_by_m = {}
    plans_by_m = {}
    for m in buckets:
        p = mtp.plan(
            mtp.Caps(device="cuda:0", max_tokens=m, hidden_size=2560, streams=4)
        )
        cfg = p.contract.default_config(p.query, SM121_48)
        plans_by_m[m] = (p, cfg)
        jobs_by_m[m] = p._compile_jobs(cfg, detected)

    # Same (token_tile, state_tile) buckets share one CompileJob.
    assert len({jobs_by_m[m] for m in (1, 2, 3, 4, 12)}) == 1
    assert len({jobs_by_m[m] for m in (5, 6, 8)}) == 1
    assert len({jobs_by_m[m] for m in (64, 128)}) == 1
    assert len({jobs_by_m[m] for m in (256, 512)}) == 1
    assert len({jobs_by_m[m] for m in (1024, 2048)}) == 1
    # All 16 capacities collapse to 7 distinct CompileJobs.
    assert len(set(jobs_by_m.values())) == 7

    # Distinct hidden_size and input_alignments remain distinct CompileJobs.
    p_2048 = mtp.plan(
        mtp.Caps(device="cuda:0", max_tokens=64, hidden_size=2048, streams=4)
    )
    cfg_2048 = p_2048.contract.default_config(p_2048.query, SM121_48)
    assert p_2048._compile_jobs(cfg_2048, detected) != jobs_by_m[64]

    p_align = mtp.plan(
        mtp.Caps(device="cuda:0", max_tokens=64, hidden_size=2560, streams=4),
        invocation={"input_alignments": (8, 16, 16, 16)},
    )
    cfg_align = p_align.contract.default_config(p_align.query, SM121_48)
    assert p_align._compile_jobs(cfg_align, detected) != jobs_by_m[64]

    # Live query capacity and scratch sizing remain exact per plan.
    p64, c64 = plans_by_m[64]
    p128, c128 = plans_by_m[128]
    assert p64.query.max_tokens == 64
    assert p128.query.max_tokens == 128
    mem64 = p64._memory_requirements(c64, detected).scratch[0].nbytes
    mem128 = p128._memory_requirements(c128, detected).scratch[0].nbytes
    assert mem128 > mem64


def test_cute_prefill_shares_compiled_executable_across_same_tile_rows_cpu(
    monkeypatch,
) -> None:
    pytest.importorskip("cutlass")
    from b12x.sequence.mtp_feedback import _cute_prefill as mp

    compiled_specs: list[tuple[int, str]] = []

    def fake_compile(kernel, *args, compile_spec=None, **kwargs):
        del kernel, args, kwargs
        assert compile_spec is not None
        assert compile_spec.version == 7
        compiled_specs.append((compile_spec.version, compile_spec.json_key))
        return SimpleNamespace(__b12x_programs__=())

    monkeypatch.setattr(mp, "b12x_compile", fake_compile)
    monkeypatch.setattr(mp, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device", lambda _dev: nullcontext())
    mp._KERNEL_CACHE.clear()
    try:
        dev = torch.device("cuda", 0)
        # (64, 128, 192) all select (64, 64, 3, 2, 2, 4) -> 1 compile.
        f64 = mp.compile_mtp_prefill_bf16_gemm(
            64, 2048, 2048, device=dev, streams=4, add_token_path=False
        )
        f128 = mp.compile_mtp_prefill_bf16_gemm(
            128, 2048, 2048, device=dev, streams=4, add_token_path=False
        )
        f192 = mp.compile_mtp_prefill_bf16_gemm(
            192, 2048, 2048, device=dev, streams=4, add_token_path=False
        )
        assert len(compiled_specs) == 1
        assert f64._entry is f128._entry is f192._entry
        assert (f64.rows, f128.rows, f192.rows) == (64, 128, 192)

        # (256, 512) -> 1 compile; (1024, 2048) -> 1 compile.
        f256 = mp.compile_mtp_prefill_bf16_gemm(
            256, 2048, 2048, device=dev, streams=4, add_token_path=False
        )
        f512 = mp.compile_mtp_prefill_bf16_gemm(
            512, 2048, 2048, device=dev, streams=4, add_token_path=False
        )
        f1024 = mp.compile_mtp_prefill_bf16_gemm(
            1024, 2048, 2048, device=dev, streams=4, add_token_path=False
        )
        f2048 = mp.compile_mtp_prefill_bf16_gemm(
            2048, 2048, 2048, device=dev, streams=4, add_token_path=False
        )
        assert len(compiled_specs) == 3
        assert f256._entry is f512._entry
        assert f1024._entry is f2048._entry

        # Rebinding to an incompatible tile config raises ValueError.
        with pytest.raises(ValueError, match="incompatible"):
            f64.for_rows(256)

        # Rebinding via for_rows preserves shared entry and exact target rows.
        rebound = f64.for_rows(128)
        assert rebound._entry is f64._entry
        assert rebound.rows == 128
    finally:
        mp._KERNEL_CACHE.clear()


def _count_o_files(root: Path) -> int:
    return sum(1 for _ in root.rglob("*.o"))


def test_mtp_feedback_shared_cubins_multi_bucket_cuda_graph_parity(
    tmp_path, monkeypatch
) -> None:
    require_b12x()
    from b12x._lib.compiler import clear_compile_cache
    from b12x.sequence.mtp_feedback import _cute_prefill as mp

    device = torch.device("cuda", torch.cuda.current_device())
    cache_dir = tmp_path / "mtp_compile_cache"
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(cache_dir))

    clear_compile_cache()
    mp._KERNEL_CACHE.clear()
    _preparation.compile_feedback.cache_clear()
    try:
        torch.manual_seed(2026)
        hidden, streams = 2048, 4
        # (1, 4) share ((16,16), (16,16)); (64, 128) share ((64,64), (128,64)).
        buckets = (1, 4, 64, 128)
        plans = {
            m: mtp.plan(
                mtp.Caps(
                    device=device, max_tokens=m, hidden_size=hidden, streams=streams
                )
            )
            for m in buckets
        }

        with PreparationSession(
            device=device, autotune=False, compile_workers=0
        ) as session:
            session.prepare(
                tuple(
                    plans[m].request(
                        name=f"mtp_{m}",
                        prepare_call=lambda _s: PreparedCall(run=lambda: None),
                    )
                    for m in buckets
                )
            )

            # 4 buckets collapse to 2 unique token cubins + 2 unique state cubins = 4 .o files.
            assert _count_o_files(cache_dir) == 4

            tw = torch.randn((hidden,), device=device, dtype=torch.bfloat16) * 0.2
            sw = (
                torch.randn((streams * hidden,), device=device, dtype=torch.bfloat16)
                * 0.2
            )
            w_emb = (
                torch.randn((hidden, hidden), device=device, dtype=torch.bfloat16)
                * 0.05
            )
            w_hid = (
                torch.randn((hidden, hidden), device=device, dtype=torch.bfloat16)
                * 0.05
            )
            te_full = (
                torch.randn((128, hidden), device=device, dtype=torch.bfloat16) * 0.25
            )
            ms_full = (
                torch.randn((128, streams, hidden), device=device, dtype=torch.bfloat16)
                * 0.25
            )

            # Execute every capacity bucket against NaN-poisoned outputs and check parity.
            for m in (1, 4, 64, 128):
                p = plans[m]
                (spec,) = p.scratch_specs()
                scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
                out = torch.full(
                    (m, streams, hidden),
                    float("nan"),
                    device=device,
                    dtype=torch.bfloat16,
                )
                te = te_full[:m].contiguous()
                ms = ms_full[:m].contiguous()
                binding = mtp.bind(
                    p,
                    token_embedding=te,
                    multi_state=ms,
                    token_norm_weight=tw,
                    state_norm_weight=sw,
                    embedding_fc_weight=w_emb,
                    hidden_fc_weight=w_hid,
                    scratch=scratch,
                    output=out,
                )
                mtp.run(binding, eps=1e-6)
                torch.cuda.synchronize()
                assert torch.isfinite(out).all()
                ref = mtp.reference.feedback(te, ms, tw, sw, w_emb, w_hid, eps=1e-6)
                torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)

                if m == 128:
                    # Verify CUDAGraph replay on the rebound M=128 plan matches eager bitwise.
                    eager_128 = out.clone()
                    out.fill_(float("nan"))
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        mtp.run(binding, eps=1e-6)
                    out.fill_(float("nan"))
                    g.replay()
                    torch.cuda.synchronize()
                    assert torch.equal(out, eager_128)
                    g.reset()

            # Capacity enforcement on plan(max_tokens=64) still rejects 65 tokens.
            p64 = plans[64]
            (spec64,) = p64.scratch_specs()
            scratch64 = torch.empty(spec64.shape, dtype=spec64.dtype, device=device)
            out65 = torch.empty(
                (65, streams, hidden), device=device, dtype=torch.bfloat16
            )
            with pytest.raises(ValueError, match=r"\(64, 2048\).*\(65, 2048\)"):
                mtp.bind(
                    p64,
                    token_embedding=te_full[:65].contiguous(),
                    multi_state=ms_full[:65].contiguous(),
                    token_norm_weight=tw,
                    state_norm_weight=sw,
                    embedding_fc_weight=w_emb,
                    hidden_fc_weight=w_hid,
                    scratch=scratch64,
                    output=out65,
                )
    finally:
        clear_compile_cache()
        mp._KERNEL_CACHE.clear()
        _preparation.compile_feedback.cache_clear()
