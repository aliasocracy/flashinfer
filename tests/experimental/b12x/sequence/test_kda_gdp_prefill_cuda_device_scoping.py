"""CPU unit tests for multi-GPU CUDA device scoping in KDA segment and GDP prefill."""

from __future__ import annotations

from contextlib import contextmanager
import pickle
from types import SimpleNamespace

import pytest
import torch

from b12x._lib.program_cache import PreparationProgramCache
from b12x.preparation import FrozenMapping
from b12x.sequence._shared.delta_prefill import _cute_kernels as delta_cute
from b12x.sequence.gdp_prefill import (
    _cute_kernels as gdp_cute,
    _impl as gdp_impl,
    _preparation as gdp_prep,
    _tuning as gdp_tuning,
)
from b12x.sequence.kda_prefill import (
    _impl as kda_impl,
    _segment as kda_segment,
    _tuning as kda_tuning,
)


def _install_fake_cuda_device_tracker(monkeypatch, *, ambient: int) -> list[int]:
    """Install a synthetic multi-GPU torch.cuda.device stack starting at ``ambient``."""
    stack: list[int] = [ambient]

    @contextmanager
    def _fake_device(dev):
        if isinstance(dev, int):
            idx = dev
        else:
            parsed = torch.device(dev)
            if parsed.type != "cuda":
                raise RuntimeError(f"unexpected non-CUDA device {parsed}")
            idx = 0 if parsed.index is None else int(parsed.index)
        stack.append(idx)
        try:
            yield
        finally:
            stack.pop()

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device", _fake_device)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: stack[-1])
    return stack


def _kda_segment_query(*, max_state_slots: int = 18) -> kda_tuning.KdaPrefillQuery:
    return kda_tuning.KdaPrefillQuery(
        heads=4,
        head_dim=128,
        model_dtype="bfloat16",
        state_dtype="float32",
        qk_l2norm=True,
        checkpoint_export=False,
        max_tokens=64,
        max_seqs=4,
        max_state_slots=max_state_slots,
        null_state_index=0,
    )


def _kda_segment_config() -> kda_tuning.KdaPrefillConfig:
    return kda_tuning.KdaPrefillConfig(
        backend=kda_segment.BACKEND,
        v_split=64,
        k_split=1,
        stages=2,
        window_tiles=4,
    )


def _fake_tensor(device: torch.device, dtype: torch.dtype) -> SimpleNamespace:
    return SimpleNamespace(device=device, dtype=dtype)


def _make_gdp_state_and_binding(
    *,
    target_device: torch.device,
    fuse_short_conv: bool = False,
    overrides: dict[str, object] | None = None,
) -> tuple[gdp_prep._GdpPrefillState, gdp_impl.Binding]:
    caps = gdp_impl.Caps(
        device=torch.device("cuda", 0),
        max_tokens=32,
        max_seqs=2,
        max_state_slots=8,
        heads=4,
        num_householder=3,
        fused_gate=True,
        checkpoint_export=True,
        fuse_short_conv=fuse_short_conv,
    )
    object.__setattr__(caps, "device", target_device)
    cfg = gdp_tuning.GdpPrefillConfig(
        backend="cutedsl", v_split=32, stages=2, window_tiles=2
    )
    layout = gdp_impl._materialize_layout(caps, cfg)
    query = gdp_prep._query_from_caps(caps, FrozenMapping())
    state = gdp_prep._GdpPrefillState(
        query=query,
        layout=layout,
        programs=("prologue", "prepare", "recurrence"),
    )
    fields: dict[str, object] = {
        "_state": layout,
        "scratch": _fake_tensor(target_device, torch.uint8),
        "band_base": _fake_tensor(target_device, torch.int32),
        "sorted_seq": _fake_tensor(target_device, torch.int32),
        "rank_of": _fake_tensor(target_device, torch.int32),
        "pos_seq": _fake_tensor(target_device, torch.int32),
        "pos_local": _fake_tensor(target_device, torch.int32),
        "window_table": _fake_tensor(target_device, torch.int32),
        "ws": _fake_tensor(target_device, torch.uint8),
        "q": _fake_tensor(target_device, torch.bfloat16),
        "k": _fake_tensor(target_device, torch.bfloat16),
        "v": _fake_tensor(target_device, torch.bfloat16),
        "a": _fake_tensor(target_device, torch.bfloat16),
        "b": _fake_tensor(target_device, torch.bfloat16),
        "A_log": _fake_tensor(target_device, torch.float32),
        "dt_bias": _fake_tensor(target_device, torch.float32),
        "recurrent_state": _fake_tensor(target_device, torch.float32),
        "cu_seqlens": _fake_tensor(target_device, torch.int32),
        "initial_state_indices": _fake_tensor(target_device, torch.int32),
        "final_state_indices": _fake_tensor(target_device, torch.int32),
        "checkpoint_state_indices": _fake_tensor(target_device, torch.int32),
        "checkpoint_offsets": _fake_tensor(target_device, torch.int32),
        "num_seqs": _fake_tensor(target_device, torch.int32),
        "num_tokens": _fake_tensor(target_device, torch.int32),
        "output": _fake_tensor(target_device, torch.bfloat16),
        "token_capacity": 32,
        "seq_capacity": 2,
        "plan": None,
        "conv_weight": (
            _fake_tensor(target_device, torch.bfloat16) if fuse_short_conv else None
        ),
        "conv_bias": None,
        "conv_state": (
            _fake_tensor(target_device, torch.bfloat16) if fuse_short_conv else None
        ),
        "conv_state_indices": (
            _fake_tensor(target_device, torch.int32) if fuse_short_conv else None
        ),
        "conv_state_is_fresh": (
            _fake_tensor(target_device, torch.bool) if fuse_short_conv else None
        ),
    }
    if overrides:
        fields.update(overrides)
    return state, gdp_impl.Binding(**fields)


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_kda_compile_segment_scopes_cuda_device_both_polarities(
    monkeypatch, ambient: int, target: int
) -> None:
    """compile_segment compiles all 5 kernels under target CUDA ordinal and restores ambient."""
    stack = _install_fake_cuda_device_tracker(monkeypatch, ambient=ambient)
    seen: list[tuple[str, int, torch.device]] = []

    monkeypatch.setattr(
        delta_cute,
        "_compile_prologue",
        lambda meta: (
            seen.append(("prologue", stack[-1], meta.output.device))
            or ("k0", "prologue")
        ),
    )
    monkeypatch.setattr(
        delta_cute,
        "_compile_prepare",
        lambda meta: (
            seen.append(("prepare", stack[-1], meta.output.device)) or ("k1", "prepare")
        ),
    )
    monkeypatch.setattr(
        delta_cute,
        "_compile_recurrence",
        lambda meta, mode: (
            seen.append((f"recurrence_{mode}", stack[-1], meta.output.device))
            or (f"k_{mode}", f"rec_{mode}")
        ),
    )

    q = FrozenMapping(_kda_segment_query().to_dict())
    cfg = FrozenMapping(kda_segment.SEGMENT_TUNING.encode_config(_kda_segment_config()))
    with PreparationProgramCache().activate():
        programs = kda_segment.compile_segment(q, cfg, target)
        assert programs == ("prologue", "prepare", "rec_2", "rec_4", "rec_5")
        assert stack == [ambient]

        expected_dev = torch.device("cuda", target)
        assert seen == [
            ("prologue", target, expected_dev),
            ("prepare", target, expected_dev),
            ("recurrence_2", target, expected_dev),
            ("recurrence_4", target, expected_dev),
            ("recurrence_5", target, expected_dev),
        ]

        # Warm cache still rejects bool/float/negative/non-int ordinals fail-closed.
        for bad_ordinal in (True, False, 0.0, 1.0, -1, "cuda:0", "cpu", None):
            with pytest.raises(ValueError, match="invalid KDA segment CUDA ordinal"):
                kda_segment.compile_segment(q, cfg, bad_ordinal)
        assert stack == [ambient]


def test_kda_compile_segment_restores_device_on_error_and_survives_cpu_only_torch(
    monkeypatch,
) -> None:
    """compile_segment restores device on compile error and skips torch.cuda.device when CUDA unavailable."""
    stack = _install_fake_cuda_device_tracker(monkeypatch, ambient=0)
    monkeypatch.setattr(delta_cute, "_compile_prologue", lambda _meta: ("k0", "p0"))

    def _boom(_meta):
        assert stack[-1] == 1
        raise RuntimeError("injected compile failure")

    monkeypatch.setattr(delta_cute, "_compile_prepare", _boom)
    q = FrozenMapping(_kda_segment_query().to_dict())
    cfg = FrozenMapping(kda_segment.SEGMENT_TUNING.encode_config(_kda_segment_config()))
    with PreparationProgramCache().activate():
        with pytest.raises(RuntimeError, match="injected compile failure"):
            kda_segment.compile_segment(q, cfg, 1)
        assert stack == [0]

    # CPU-only torch+cpu: cuda_device_context does not touch torch.cuda.device,
    # while bad ordinals still fail closed.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def _no_cuda_device(_dev):
        raise RuntimeError("PyTorch was compiled without CUDA support")

    monkeypatch.setattr(torch.cuda, "device", _no_cuda_device)
    monkeypatch.setattr(delta_cute, "_compile_prepare", lambda _meta: ("k1", "p1"))
    monkeypatch.setattr(
        delta_cute, "_compile_recurrence", lambda _meta, mode: (f"k{mode}", f"r{mode}")
    )
    with PreparationProgramCache().activate():
        assert kda_segment.compile_segment(q, cfg, 0) == ("p0", "p1", "r2", "r4", "r5")
        with pytest.raises(ValueError, match="invalid KDA segment CUDA ordinal"):
            kda_segment.compile_segment(q, cfg, True)


def test_kda_segment_compile_jobs_and_cache_deduplicate_max_state_slots(
    monkeypatch,
) -> None:
    """Different pool sizes (max_state_slots) emit one CompileJob and hit compile_segment once."""
    cfg = _kda_segment_config()
    plans = [
        kda_segment.segment_plan(
            kda_impl.Caps(
                device=torch.device("cuda", 0),
                max_tokens=64,
                max_seqs=4,
                max_state_slots=slots,
                heads=4,
                null_state_index=0,
            ),
            invocation={},
        )
        for slots in (18, 64, 256)
    ]
    jobs = [p._compile_jobs(cfg, SimpleNamespace(ordinal=0)) for p in plans]
    assert jobs[0] == jobs[1] == jobs[2]
    assert (
        pickle.dumps(jobs[0][0], protocol=5)
        == pickle.dumps(jobs[1][0], protocol=5)
        == pickle.dumps(jobs[2][0], protocol=5)
    )
    assert jobs[0][0].args[0]["max_state_slots"] == 18

    # Pool sizes below minimum still fail closed in segment_plan.
    with pytest.raises(ValueError, match="max_state_slots >="):
        kda_segment.segment_plan(
            kda_impl.Caps(
                device=torch.device("cuda", 0),
                max_tokens=64,
                max_seqs=4,
                max_state_slots=17,
                heads=4,
                null_state_index=0,
            ),
            invocation={},
        )

    # PreparationProgramCache executes compile_segment once across distinct pool sizes.
    compile_calls = 0
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        delta_cute,
        "_compile_prologue",
        lambda _m: ("k0", "p0"),
    )

    def _count_prepare(_m):
        nonlocal compile_calls
        compile_calls += 1
        return ("k1", "p1")

    monkeypatch.setattr(delta_cute, "_compile_prepare", _count_prepare)
    monkeypatch.setattr(
        delta_cute, "_compile_recurrence", lambda _m, mode: (f"k{mode}", f"r{mode}")
    )

    with PreparationProgramCache().activate():
        for job in jobs:
            res = kda_segment.compile_segment(job[0].args[0], job[0].args[1], 0)
            assert res == ("p0", "p1", "r2", "r4", "r5")
    assert compile_calls == 1


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_gdp_prefill_state_run_scopes_cuda_device_both_polarities(
    monkeypatch, ambient: int, target: int
) -> None:
    """_GdpPrefillState.run enters target CUDA device around run_prefill and restores ambient."""
    stack = _install_fake_cuda_device_tracker(monkeypatch, ambient=ambient)
    seen: list[tuple[int, object, int]] = []

    def _fake_run_prefill(
        binding, *, programs, scale, eps, decay_lower_bound, windows
    ) -> None:
        del scale, eps, decay_lower_bound
        seen.append((stack[-1], programs, windows))

    monkeypatch.setattr(gdp_cute, "run_prefill", _fake_run_prefill)

    target_dev = torch.device("cuda", target)
    state, binding = _make_gdp_state_and_binding(
        target_device=target_dev, fuse_short_conv=True
    )
    out = state.run(binding)
    assert out is binding.output
    assert seen == [(target, state.programs, state.layout.max_windows)]
    assert stack == [ambient]

    # Ambient device is restored even if run_prefill raises.
    def _failing_run(*_a, **_kw):
        assert stack[-1] == target
        raise RuntimeError("launch failed")

    monkeypatch.setattr(gdp_cute, "run_prefill", _failing_run)
    with pytest.raises(RuntimeError, match="launch failed"):
        state.run(binding)
    assert stack == [ambient]


def test_gdp_prefill_state_run_rejects_non_cuda_and_mismatched_operands(
    monkeypatch,
) -> None:
    """_GdpPrefillState.run fails closed on non-CUDA targets, CPU operands, and cross-GPU mismatches."""
    called = False

    def _should_not_run(*_a, **_kw):
        nonlocal called
        called = True

    monkeypatch.setattr(gdp_cute, "run_prefill", _should_not_run)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    # 1. Non-CUDA layout target device fails closed.
    cpu_state, cpu_binding = _make_gdp_state_and_binding(
        target_device=torch.device("cpu")
    )
    with pytest.raises(ValueError, match="CUDA target device"):
        cpu_state.run(cpu_binding)

    # 2. Required and optional operands on CPU or another CUDA ordinal fail symmetrically.
    mismatch_cases = [
        (
            torch.device("cuda", 1),
            {"q": _fake_tensor(torch.device("cpu"), torch.bfloat16)},
        ),
        (
            torch.device("cuda", 1),
            {"output": _fake_tensor(torch.device("cpu"), torch.bfloat16)},
        ),
        (
            torch.device("cuda", 1),
            {"q": _fake_tensor(torch.device("cuda", 0), torch.bfloat16)},
        ),
        (
            torch.device("cuda", 0),
            {"recurrent_state": _fake_tensor(torch.device("cuda", 1), torch.float32)},
        ),
        (
            torch.device("cuda", 1),
            {"A_log": _fake_tensor(torch.device("cuda", 0), torch.float32)},
        ),
        (
            torch.device("cuda", 1),
            {
                "checkpoint_state_indices": _fake_tensor(
                    torch.device("cpu"), torch.int32
                )
            },
        ),
        (
            torch.device("cuda", 1),
            {"conv_state": _fake_tensor(torch.device("cuda", 0), torch.bfloat16)},
        ),
    ]
    for target_dev, overrides in mismatch_cases:
        state, binding = _make_gdp_state_and_binding(
            target_device=target_dev,
            fuse_short_conv="conv_state" in overrides,
            overrides=overrides,
        )
        with pytest.raises(ValueError, match="GDP prefill"):
            state.run(binding)
    assert called is False

    # 3. CPU-only torch+cpu: valid fake CUDA operands do not touch torch.cuda.device.
    def _no_cuda_device(_dev):
        raise RuntimeError("PyTorch was compiled without CUDA support")

    monkeypatch.setattr(torch.cuda, "device", _no_cuda_device)
    called_cpu = False

    def _record_run(*_a, **_kw):
        nonlocal called_cpu
        called_cpu = True

    monkeypatch.setattr(gdp_cute, "run_prefill", _record_run)
    ok_state, ok_binding = _make_gdp_state_and_binding(
        target_device=torch.device("cuda", 1)
    )
    assert ok_state.run(ok_binding) is ok_binding.output
    assert called_cpu is True


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_gdp_prefill_compile_and_materialize_scope_cuda_device_and_validate_ordinals(
    monkeypatch, ambient: int, target: int
) -> None:
    """compile_prefill and make_plan.materialize scope CUDA device and reject invalid ordinals."""
    stack = _install_fake_cuda_device_tracker(monkeypatch, ambient=ambient)
    events: list[tuple[str, int, int]] = []

    monkeypatch.setattr(gdp_cute, "_pdl_enabled", lambda _ord: True)
    monkeypatch.setattr(
        gdp_cute,
        "compile_prefill_kernels",
        lambda _layout, _query, ordinal: (
            events.append(("compile", stack[-1], ordinal)) or ("p0", "p1", "p2")
        ),
    )
    monkeypatch.setattr(
        gdp_prep,
        "load_programs",
        lambda progs: events.append(("load", stack[-1], len(progs))) or progs,
    )

    caps = gdp_impl.Caps(
        device=torch.device("cuda", target),
        max_tokens=32,
        max_seqs=2,
        max_state_slots=8,
        heads=4,
        num_householder=3,
    )
    plan = gdp_prep.make_plan(caps)
    cfg = gdp_tuning.GdpPrefillConfig(
        backend="cutedsl", v_split=32, stages=2, window_tiles=2
    )
    selection = SimpleNamespace(config=cfg)

    with PreparationProgramCache().activate():
        with pytest.raises(RuntimeError, match="requires a CUDA device"):
            plan._materialize(selection, SimpleNamespace(ordinal=None))
        for bad_ordinal in (True, False, 0.0, 1.0, -1, "cuda:0", "cpu"):
            with pytest.raises(ValueError, match="invalid GDP prefill CUDA ordinal"):
                plan._materialize(selection, SimpleNamespace(ordinal=bad_ordinal))
        wrong_ordinal = 1 - target
        with pytest.raises(ValueError, match="does not match plan device"):
            plan._materialize(selection, SimpleNamespace(ordinal=wrong_ordinal))
        assert events == []

        state = plan._materialize(selection, SimpleNamespace(ordinal=target))
        assert isinstance(state, gdp_prep._GdpPrefillState)
        assert events == [("compile", target, target), ("load", target, 3)]
        assert stack == [ambient]

        # Warm compile_prefill cache still rejects bool/float/negative ordinals.
        for bad_ordinal in (True, False, 0.0, 1.0, -1, "cpu", None):
            with pytest.raises(ValueError, match="invalid GDP prefill CUDA ordinal"):
                gdp_prep.compile_prefill(
                    plan.query.to_dict(),
                    gdp_tuning.TUNING.encode_config(cfg),
                    bad_ordinal,
                )
        assert stack == [ambient]
