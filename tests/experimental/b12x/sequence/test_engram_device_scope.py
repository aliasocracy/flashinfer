"""CPU unit tests for multi-GPU CUDA device scoping in Engram hash and lookup."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from b12x._lib.program_cache import PreparationProgramCache
from b12x.preparation import FrozenMapping
from b12x.preparation.types import _plan_scope
from b12x.sequence.engram import (
    _impl as engram_impl,
    _kernels as engram_kernels,
    _preparation as engram_prep,
    _tuning as engram_tuning,
)
from b12x.sequence.engram.geometry import build_geometry
from b12x.sequence.ple_hash import _kernels as hash_kernels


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


class _FakeTensor:
    """Minimal CPU-safe tensor stub carrying device, shape, and slice/zero_ tracking."""

    def __init__(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        *,
        zero_events: list[tuple[str, int]] | None = None,
        device_stack: list[int] | None = None,
    ) -> None:
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = device
        self._zero_events = zero_events
        self._device_stack = device_stack

    def __getitem__(self, item):
        del item
        return self

    def zero_(self):
        if self._zero_events is not None and self._device_stack is not None:
            self._zero_events.append(("zero_tail", self._device_stack[-1]))
        return self


def _make_caps(device: torch.device) -> engram_impl.Caps:
    caps = engram_impl.Caps(
        device=torch.device("cuda", 0),
        max_tokens=8,
        max_seqs=2,
        max_requests=4,
        vocab_size=16,
        layer_id=1,
        tp_size=2,
        tp_rank=0,
    )
    object.__setattr__(caps, "device", device)
    return caps


def _make_hash_state_and_binding(
    *,
    target_device: torch.device,
    programs,
    state_device_overrides: dict[str, torch.device] | None = None,
    binding_device_overrides: dict[str, torch.device] | None = None,
):
    caps = _make_caps(target_device)
    s_ov = state_device_overrides or {}
    b_ov = binding_device_overrides or {}
    state = engram_impl._State(
        caps=caps,
        geometry=None,
        token_map=_FakeTensor((16,), torch.int64, s_ov.get("token_map", target_device)),
        multipliers=_FakeTensor(
            (24,), torch.int64, s_ov.get("multipliers", target_device)
        ),
        primes=_FakeTensor((24,), torch.int64, s_ov.get("primes", target_device)),
        offsets=_FakeTensor((24,), torch.int64, s_ov.get("offsets", target_device)),
        pad_id=2,
        table_rows=64,
        shard_start=0,
        shard_end=32,
        shard_rows=32,
        operation="hash",
        compact_rows=False,
        _scratch_specs=(),
        programs=programs,
        resident_scales=False,
    )
    binding = SimpleNamespace(
        token_ids=_FakeTensor((8,), torch.int64, b_ov.get("token_ids", target_device)),
        token_mask=_FakeTensor((8,), torch.bool, b_ov.get("token_mask", target_device)),
        query_start_loc=_FakeTensor(
            (3,), torch.int32, b_ov.get("query_start_loc", target_device)
        ),
        request_slots=_FakeTensor(
            (2,), torch.int32, b_ov.get("request_slots", target_device)
        ),
        committed_history=_FakeTensor(
            (4, 3), torch.int64, b_ov.get("committed_history", target_device)
        ),
        num_seqs=_FakeTensor((1,), torch.int32, b_ov.get("num_seqs", target_device)),
        num_tokens=_FakeTensor(
            (1,), torch.int32, b_ov.get("num_tokens", target_device)
        ),
        hash_ids=_FakeTensor((8, 24), torch.int64, b_ov.get("hash_ids", target_device)),
        compressed=_FakeTensor(
            (8,), torch.int64, b_ov.get("compressed", target_device)
        ),
        request_ids=_FakeTensor(
            (8,), torch.int32, b_ov.get("request_ids", target_device)
        ),
    )
    return state, binding


def _make_lookup_state_and_binding(
    *,
    target_device: torch.device,
    programs,
    binding_device_overrides: dict[str, torch.device] | None = None,
    zero_events: list[tuple[str, int]] | None = None,
    device_stack: list[int] | None = None,
):
    caps = _make_caps(target_device)
    b_ov = binding_device_overrides or {}
    state = engram_impl._State(
        caps=caps,
        geometry=None,
        token_map=None,
        multipliers=None,
        primes=None,
        offsets=None,
        pad_id=2,
        table_rows=64,
        shard_start=0,
        shard_end=32,
        shard_rows=32,
        operation="lookup",
        compact_rows=False,
        _scratch_specs=(),
        programs=programs,
        resident_scales=False,
    )
    binding = SimpleNamespace(
        weight=_FakeTensor(
            (32, 256), torch.float8_e4m3fn, b_ov.get("weight", target_device)
        ),
        scale_bytes=_FakeTensor(
            (32, 8), torch.uint8, b_ov.get("scale_bytes", target_device)
        ),
        hash_ids=_FakeTensor((8, 24), torch.int64, b_ov.get("hash_ids", target_device)),
        num_tokens=_FakeTensor(
            (1,), torch.int32, b_ov.get("num_tokens", target_device)
        ),
        out=_FakeTensor(
            (8, 6144),
            torch.bfloat16,
            b_ov.get("out", target_device),
            zero_events=zero_events,
            device_stack=device_stack,
        ),
    )
    return state, binding


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_engram_hash_run_scopes_cuda_device_both_polarities(
    monkeypatch, ambient: int, target: int
) -> None:
    """_State.run scopes all three Triton hash kernels to target device and restores ambient."""
    stack = _install_fake_cuda_device_tracker(monkeypatch, ambient=ambient)
    seen: list[tuple[str, int]] = []
    fail_on_hash = False

    class _FakeKernel:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def __getitem__(self, grid):
            del grid

            def _launch(*_args):
                seen.append((self.tag, stack[-1]))
                if fail_on_hash and self.tag == "hashes":
                    raise RuntimeError("injected hash launch error")

            return _launch

    target_dev = torch.device("cuda", target)
    state, binding = _make_hash_state_and_binding(
        target_device=target_dev,
        programs=(
            _FakeKernel("compress"),
            _FakeKernel("requests"),
            _FakeKernel("hashes"),
        ),
    )

    out = state.run(binding, 4)
    assert out is binding.hash_ids
    assert seen == [("compress", target), ("requests", target), ("hashes", target)]
    assert stack == [ambient]

    # Ambient device is restored when a kernel raises.
    seen.clear()
    fail_on_hash = True
    with pytest.raises(RuntimeError, match="injected hash launch error"):
        state.run(binding, 4)
    assert seen == [("compress", target), ("requests", target), ("hashes", target)]
    assert stack == [ambient]


def test_engram_hash_run_rejects_non_cuda_and_mismatched_operands(
    monkeypatch,
) -> None:
    """_State.run fails closed on non-CUDA targets, CPU operands, and cross-GPU mismatches."""
    launched: list[str] = []

    class _NeverKernel:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def __getitem__(self, _grid):
            def _launch(*_args):
                launched.append(self.tag)

            return _launch

    programs = (_NeverKernel("c"), _NeverKernel("r"), _NeverKernel("h"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    # 1. Non-CUDA target device fails closed.
    cpu_state, cpu_binding = _make_hash_state_and_binding(
        target_device=torch.device("cpu"), programs=programs
    )
    with pytest.raises(ValueError, match="CUDA target device"):
        cpu_state.run(cpu_binding, 4)

    # 2. Mismatched binding or state geometry operands fail closed symmetrically.
    for target_dev, bad_dev in (
        (torch.device("cuda", 1), torch.device("cpu")),
        (torch.device("cuda", 1), torch.device("cuda", 0)),
        (torch.device("cuda", 0), torch.device("cuda", 1)),
    ):
        for field_name in ("token_ids", "hash_ids", "compressed", "request_ids"):
            state, binding = _make_hash_state_and_binding(
                target_device=target_dev,
                programs=programs,
                binding_device_overrides={field_name: bad_dev},
            )
            with pytest.raises(ValueError, match=field_name):
                state.run(binding, 4)
        for state_field in ("token_map", "multipliers", "primes", "offsets"):
            state, binding = _make_hash_state_and_binding(
                target_device=target_dev,
                programs=programs,
                state_device_overrides={state_field: bad_dev},
            )
            with pytest.raises(ValueError, match=state_field):
                state.run(binding, 4)
    assert launched == []

    # 3. CPU-only torch+cpu with valid CUDA operands does not touch torch.cuda.device.
    def _no_cuda_device(_dev):
        raise RuntimeError("PyTorch was compiled without CUDA support")

    monkeypatch.setattr(torch.cuda, "device", _no_cuda_device)
    ok_state, ok_binding = _make_hash_state_and_binding(
        target_device=torch.device("cuda", 1), programs=programs
    )
    assert ok_state.run(ok_binding, 4) is ok_binding.hash_ids
    assert launched == ["c", "r", "h"]


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_engram_lookup_run_scopes_cuda_device_both_polarities(
    monkeypatch, ambient: int, target: int
) -> None:
    """_State.run_lookup scopes lookup kernel and tail zeroing and restores ambient."""
    stack = _install_fake_cuda_device_tracker(monkeypatch, ambient=ambient)
    seen: list[tuple[str, int]] = []
    fail_launch = False

    class _FakeLookup:
        def __getitem__(self, grid):
            del grid

            def _launch(*_args):
                seen.append(("lookup", stack[-1]))
                if fail_launch:
                    raise RuntimeError("injected lookup failure")

            return _launch

    target_dev = torch.device("cuda", target)
    state, binding = _make_lookup_state_and_binding(
        target_device=target_dev,
        programs=(_FakeLookup(),),
        zero_events=seen,
        device_stack=stack,
    )

    out = state.run_lookup(binding, 4, clear_tail=True)
    assert out is binding.out
    assert seen == [("lookup", target), ("zero_tail", target)]
    assert stack == [ambient]

    # prepared=0 with clear_tail=True still scopes tail zeroing.
    seen.clear()
    state.run_lookup(binding, 0, clear_tail=True)
    assert seen == [("zero_tail", target)]
    assert stack == [ambient]

    # Ambient device is restored when launch fails.
    seen.clear()
    fail_launch = True
    with pytest.raises(RuntimeError, match="injected lookup failure"):
        state.run_lookup(binding, 4, clear_tail=True)
    assert seen == [("lookup", target)]
    assert stack == [ambient]


def test_engram_lookup_run_rejects_non_cuda_and_mismatched_operands(
    monkeypatch,
) -> None:
    """_State.run_lookup fails closed on non-CUDA targets, CPU operands, and cross-GPU mismatches."""
    launched: list[str] = []

    class _NeverLookup:
        def __getitem__(self, _grid):
            def _launch(*_args):
                launched.append("lookup")

            return _launch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    cpu_state, cpu_binding = _make_lookup_state_and_binding(
        target_device=torch.device("cpu"), programs=(_NeverLookup(),)
    )
    with pytest.raises(ValueError, match="CUDA target device"):
        cpu_state.run_lookup(cpu_binding, 4, clear_tail=True)

    for target_dev, bad_dev in (
        (torch.device("cuda", 1), torch.device("cpu")),
        (torch.device("cuda", 1), torch.device("cuda", 0)),
        (torch.device("cuda", 0), torch.device("cuda", 1)),
    ):
        for field_name in ("weight", "scale_bytes", "hash_ids", "num_tokens", "out"):
            state, binding = _make_lookup_state_and_binding(
                target_device=target_dev,
                programs=(_NeverLookup(),),
                binding_device_overrides={field_name: bad_dev},
            )
            with pytest.raises(ValueError, match=field_name):
                state.run_lookup(binding, 4, clear_tail=True)
    assert launched == []


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
@pytest.mark.parametrize("operation", ["hash", "lookup"])
def test_engram_compile_and_materialize_scope_cuda_device_both_polarities(
    monkeypatch, ambient: int, target: int, operation: str
) -> None:
    """compile_engram and make_plan.materialize scope copy/compile/load_programs and validate ordinals."""
    stack = _install_fake_cuda_device_tracker(monkeypatch, ambient=ambient)
    events: list[tuple[str, int]] = []

    monkeypatch.setattr(
        engram_prep,
        "copy_to_device_constant",
        lambda tensor, dev: (events.append(("copy", stack[-1])) or tensor),
    )
    monkeypatch.setattr(
        engram_kernels._compress,
        "warmup",
        lambda *_a, **_kw: (events.append(("warmup_compress", stack[-1])) or "c"),
    )
    monkeypatch.setattr(
        hash_kernels._request_ids_kernel,
        "warmup",
        lambda *_a, **_kw: (events.append(("warmup_requests", stack[-1])) or "r"),
    )
    monkeypatch.setattr(
        engram_kernels._hash_vec,
        "warmup",
        lambda *_a, **_kw: (events.append(("warmup_hashes", stack[-1])) or "h"),
    )
    monkeypatch.setattr(
        engram_kernels._lookup,
        "warmup",
        lambda *_a, **_kw: (events.append(("warmup_lookup", stack[-1])) or "l"),
    )
    monkeypatch.setattr(
        engram_prep,
        "load_programs",
        lambda progs: (events.append(("load", stack[-1])) or progs),
    )

    target_dev = torch.device("cuda", target)
    caps = _make_caps(target_dev)
    geometry = build_geometry(base_table_size=101, compressed_vocab_size=16)
    token_map = list(range(16))
    inv = (
        FrozenMapping({"operation": "hash"})
        if operation == "hash"
        else FrozenMapping({"operation": "lookup", "compact_rows": False})
    )
    plan = engram_prep.make_plan(
        caps, token_map=token_map, geometry=geometry, invocation=inv
    )
    cfg = engram_tuning.TUNING.default_config(plan.query, None)
    selection = SimpleNamespace(config=cfg)

    with PreparationProgramCache().activate(), _plan_scope(plan):
        with pytest.raises(RuntimeError, match="requires a CUDA device"):
            plan._materialize(selection, SimpleNamespace(ordinal=None))
        for bad_ordinal in (True, False, 0.0, 1.0, -1, "cuda:0", "cpu"):
            with pytest.raises(ValueError, match="invalid Engram CUDA ordinal"):
                plan._materialize(selection, SimpleNamespace(ordinal=bad_ordinal))
        with pytest.raises(ValueError, match="does not match plan device"):
            plan._materialize(selection, SimpleNamespace(ordinal=1 - target))
        assert events == []

        state = plan._materialize(selection, SimpleNamespace(ordinal=target))
        assert isinstance(state, engram_impl._State)
        assert stack == [ambient]
        assert events[-1] == ("load", target)
        assert all(dev == target for _, dev in events)
        if operation == "hash":
            assert [tag for tag, _ in events] == [
                "copy",
                "copy",
                "copy",
                "copy",
                "warmup_compress",
                "warmup_requests",
                "warmup_hashes",
                "load",
            ]
        else:
            assert [tag for tag, _ in events] == ["warmup_lookup", "load"]

        # Warm compile_engram cache still rejects bool/float/negative/non-int ordinals.
        payload = engram_prep._compile_query_payload(plan.query)
        cfg_payload = FrozenMapping(engram_tuning.TUNING.encode_config(cfg))
        for bad_ordinal in (True, False, 0.0, 1.0, -1, "cuda:0", "cpu", None):
            with pytest.raises(ValueError, match="invalid Engram CUDA ordinal"):
                engram_prep.compile_engram(payload, cfg_payload, bad_ordinal)
        assert stack == [ambient]


def test_engram_compile_restores_device_on_error_and_survives_cpu_only_torch(
    monkeypatch,
) -> None:
    """compile_engram restores ambient device on error and survives CPU-only torch."""
    stack = _install_fake_cuda_device_tracker(monkeypatch, ambient=0)

    def _boom(*_a, **_kw):
        assert stack[-1] == 1
        raise RuntimeError("injected engram warmup failure")

    monkeypatch.setattr(engram_kernels._lookup, "warmup", _boom)

    caps = _make_caps(torch.device("cuda", 1))
    geometry = build_geometry(base_table_size=101, compressed_vocab_size=16)
    plan = engram_prep.make_plan(
        caps,
        token_map=list(range(16)),
        geometry=geometry,
        invocation=FrozenMapping({"operation": "lookup", "compact_rows": False}),
    )
    cfg = engram_tuning.TUNING.default_config(plan.query, None)
    payload = engram_prep._compile_query_payload(plan.query)
    cfg_payload = FrozenMapping(engram_tuning.TUNING.encode_config(cfg))

    with PreparationProgramCache().activate():
        with pytest.raises(RuntimeError, match="injected engram warmup failure"):
            engram_prep.compile_engram(payload, cfg_payload, 1)
        assert stack == [0]

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def _no_cuda_device(_dev):
        raise RuntimeError("PyTorch was compiled without CUDA support")

    monkeypatch.setattr(torch.cuda, "device", _no_cuda_device)
    monkeypatch.setattr(
        engram_kernels._lookup, "warmup", lambda *_a, **_kw: "lookup_ok"
    )
    with PreparationProgramCache().activate():
        assert engram_prep.compile_engram(payload, cfg_payload, 0) == ("lookup_ok",)
        with pytest.raises(ValueError, match="invalid Engram CUDA ordinal"):
            engram_prep.compile_engram(payload, cfg_payload, True)
