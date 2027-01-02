"""CPU unit tests for multi-GPU CUDA device scoping in GDN/KDA decode."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from b12x._lib.program_cache import PreparationProgramCache
from b12x.preparation import DetectedDevice, DeviceIdentity, FrozenMapping
from b12x.sequence.gdn_decode import (
    _commit as gdn_commit,
    _impl as gdn_impl,
    _preparation as gdn_prep,
    _tuning as gdn_tuning,
)
from b12x.sequence import short_conv


_SM120 = DeviceIdentity("nvidia", (12, 0), 170, "RTX PRO 6000")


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
    """Minimal CPU-safe tensor stub carrying device, dtype, shape, strides, and ptr."""

    def __init__(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        *,
        strides: tuple[int, ...] | None = None,
        ptr: int = 0x1000,
    ) -> None:
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = device
        if strides is None:
            stride = 1
            computed: list[int] = []
            for size in reversed(self.shape):
                computed.append(stride)
                stride *= size
            self._strides = tuple(reversed(computed))
        else:
            self._strides = tuple(strides)
        self._ptr = int(ptr)

    def stride(self, dim: int | None = None):
        return self._strides if dim is None else self._strides[dim]

    def data_ptr(self) -> int:
        return self._ptr


def _make_gdn_caps(
    *,
    device: torch.device,
    decay_mode: str,
    recover: bool = False,
) -> gdn_impl.Caps:
    kda = decay_mode == "kda"
    caps = gdn_impl.Caps(
        device=torch.device("cuda", 0),
        max_tokens=4,
        max_seqs=2,
        max_state_slots=8,
        key_heads=2,
        value_heads=2 if kda else 4,
        state_index_columns=2,
        state_dtype=torch.float32,
        gate_activation="sigmoid" if kda else "silu",
        decay_mode=decay_mode,
        null_state_index=0,
        recover_speculative_state=recover,
    )
    object.__setattr__(caps, "device", device)
    return caps


def _make_gdn_tensors(
    *,
    device: torch.device,
    decay_mode: str,
    recover: bool = False,
    overrides: dict[str, _FakeTensor] | None = None,
) -> dict[str, _FakeTensor]:
    kda = decay_mode == "kda"
    kh = 2
    vh = 2 if kda else 4
    m, n, slots, cols = 4, 2, 8, 2
    tensors: dict[str, _FakeTensor] = {
        "mixed_qkv": _FakeTensor((m, (2 * kh + vh) * 128), torch.bfloat16, device),
        "z": _FakeTensor((m, vh, 128), torch.bfloat16, device),
        "A_log": _FakeTensor((vh,), torch.float32, device),
        "dt_bias": _FakeTensor(
            (vh, 128) if kda else (vh,),
            torch.float32 if kda else torch.bfloat16,
            device,
        ),
        "norm_weight": _FakeTensor((128,), torch.float32, device),
        "recurrent_state": _FakeTensor((slots, vh, 128, 128), torch.float32, device),
        "query_start_loc": _FakeTensor((n + 1,), torch.int32, device),
        "num_accepted_tokens": _FakeTensor((n,), torch.int32, device),
        "state_indices": _FakeTensor((n, cols), torch.int32, device),
        "num_seqs": _FakeTensor((1,), torch.int32, device),
        "num_tokens": _FakeTensor((1,), torch.int32, device),
        "output": _FakeTensor((m, vh, 128), torch.bfloat16, device),
    }
    if kda:
        tensors["raw_g"] = _FakeTensor((m, vh, 128), torch.bfloat16, device)
        tensors["raw_beta"] = _FakeTensor((m, vh), torch.bfloat16, device)
    else:
        tensors["a"] = _FakeTensor((m, vh), torch.bfloat16, device)
        tensors["b"] = _FakeTensor((m, vh), torch.bfloat16, device)
    if recover:
        tensors["correction_cache"] = _FakeTensor(
            (slots, vh, cols, 128), torch.float32, device
        )
        tensors["kg_cache"] = _FakeTensor(
            (slots, vh, cols, 256), torch.bfloat16, device
        )
    if overrides:
        tensors.update(overrides)
    return tensors


def _make_state_and_binding(
    *,
    target_device: torch.device,
    decay_mode: str,
    recover: bool = False,
    recurrent=None,
    norm=None,
    commit=None,
    norm_is_cute: bool = False,
    overrides: dict[str, _FakeTensor] | None = None,
):
    caps = _make_gdn_caps(device=target_device, decay_mode=decay_mode, recover=recover)
    ref_tensors = _make_gdn_tensors(
        device=target_device, decay_mode=decay_mode, recover=recover
    )
    inv = gdn_prep.invocation_from_tensors(caps, **ref_tensors)
    query = gdn_prep._query_from_caps(caps, inv)
    cfg = gdn_tuning.GdnConfig(
        backend="cute" if decay_mode == "scalar_gdn" else "triton",
        recurrent_block_v=32,
    )
    layout = gdn_impl._scratch_layout(caps, config=cfg)
    state = gdn_prep._GdnState(
        query=query,
        layout=layout,
        recurrent=recurrent,
        norm=norm,
        commit=commit,
        norm_is_cute=norm_is_cute,
    )
    tensors = _make_gdn_tensors(
        device=target_device,
        decay_mode=decay_mode,
        recover=recover,
        overrides=overrides,
    )
    scratch = _FakeTensor((1,), torch.uint8, target_device)
    if decay_mode == "kda":
        binding = gdn_impl.KdaBinding(
            _state=layout,
            scratch=scratch,
            plan=None,
            **tensors,
        )
    else:
        binding = gdn_impl.Binding(
            _state=layout,
            scratch=scratch,
            plan=None,
            **tensors,
        )
    return state, binding, tensors


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
@pytest.mark.parametrize("mode", ["scalar_gdn", "kda", "kda_recovery"])
def test_gdn_compile_decode_and_materialize_scope_cuda_device_both_polarities(
    monkeypatch, ambient: int, target: int, mode: str
) -> None:
    """compile_decode and plan.materialize scope CUDA device and reject invalid ordinals."""
    stack = _install_fake_cuda_device_tracker(monkeypatch, ambient=ambient)
    events: list[tuple[str, int]] = []

    from b12x.sequence.gdn_decode import _cute_kernels, _kernels, _recovery

    monkeypatch.setattr(_cute_kernels, "_pdl_enabled", lambda _ord: True)
    monkeypatch.setattr(
        _cute_kernels,
        "_compile",
        lambda _b, **_kw: (events.append(("compile_qwen", stack[-1])) or ("k", "qrec")),
    )
    monkeypatch.setattr(
        _cute_kernels,
        "_compile_norm_tensors",
        lambda **_kw: (events.append(("compile_qwen_norm", stack[-1])) or ("k", "qn")),
    )
    monkeypatch.setattr(
        _recovery,
        "compile_recovery",
        lambda _q, _c, **_kw: (
            events.append(("compile_recovery", stack[-1])) or ("vfn", "cfn")
        ),
    )
    monkeypatch.setattr(
        _kernels._packed_sequential_kda_decode_kernel,
        "warmup",
        lambda *_a, **_kw: (events.append(("warmup_kda", stack[-1])) or "kda_triton"),
    )
    monkeypatch.setattr(
        _kernels._gated_rmsnorm_kernel,
        "warmup",
        lambda *_a, **_kw: (events.append(("warmup_norm", stack[-1])) or "norm_triton"),
    )
    monkeypatch.setattr(
        gdn_prep,
        "load_programs",
        lambda progs: events.append(("load", stack[-1])) or progs,
    )

    decay_mode = "scalar_gdn" if mode == "scalar_gdn" else "kda"
    recover = mode == "kda_recovery"
    target_dev = torch.device("cuda", target)
    caps = _make_gdn_caps(device=target_dev, decay_mode=decay_mode, recover=recover)
    tensors = _make_gdn_tensors(
        device=target_dev, decay_mode=decay_mode, recover=recover
    )
    inv = gdn_prep.invocation_from_tensors(caps, **tensors)
    plan = gdn_prep.plan(caps, invocation=inv)
    cfg = gdn_tuning.GdnConfig(
        backend="cute" if decay_mode == "scalar_gdn" else "triton",
        recurrent_block_v=32,
    )
    selection = SimpleNamespace(config=cfg)

    with PreparationProgramCache().activate():
        with pytest.raises(RuntimeError, match="requires a CUDA device"):
            plan._materialize(selection, SimpleNamespace(ordinal=None))
        for bad_ordinal in (True, False, 0.0, 1.0, -1, "cuda:0", "cpu"):
            with pytest.raises(ValueError, match="invalid GDN decode CUDA ordinal"):
                plan._materialize(selection, SimpleNamespace(ordinal=bad_ordinal))
        with pytest.raises(ValueError, match="does not match plan device"):
            plan._materialize(selection, SimpleNamespace(ordinal=1 - target))
        assert events == []

        state = plan._materialize(selection, SimpleNamespace(ordinal=target))
        assert isinstance(state, gdn_prep._GdnState)
        assert stack == [ambient]
        assert events[-1] == ("load", target)
        assert all(dev == target for _, dev in events)
        assert len(events) >= 3

        # Warm compile_decode cache still rejects bool/float/negative/non-int ordinals.
        payload = gdn_prep._compile_query_payload(plan.query)
        cfg_payload = FrozenMapping(gdn_tuning.TUNING.encode_config(cfg))
        for bad_ordinal in (True, False, 0.0, 1.0, -1, "cuda:0", "cpu"):
            with pytest.raises(ValueError, match="invalid GDN decode CUDA ordinal"):
                gdn_prep.compile_decode(payload, cfg_payload, bad_ordinal)
        # Bare ordinal=None resolves to the active CUDA device (e.g. torch.device("cuda").index)
        # and isolates cache entries by active device ordinal.
        events.clear()
        gdn_prep.compile_decode(payload, cfg_payload, None)
        assert all(dev == ambient for _, dev in events)
        assert stack == [ambient]


def test_gdn_compile_decode_restores_device_on_error_and_survives_cpu_only_torch(
    monkeypatch,
) -> None:
    """compile_decode restores ambient device on error and skips torch.cuda.device on CPU-only torch."""
    stack = _install_fake_cuda_device_tracker(monkeypatch, ambient=0)
    from b12x.sequence.gdn_decode import _cute_kernels

    monkeypatch.setattr(_cute_kernels, "_pdl_enabled", lambda _ord: True)

    def _boom(_b, **_kw):
        assert stack[-1] == 1
        raise RuntimeError("injected compile error")

    monkeypatch.setattr(_cute_kernels, "_compile", _boom)

    caps = _make_gdn_caps(device=torch.device("cuda", 1), decay_mode="scalar_gdn")
    tensors = _make_gdn_tensors(device=torch.device("cuda", 1), decay_mode="scalar_gdn")
    inv = gdn_prep.invocation_from_tensors(caps, **tensors)
    plan = gdn_prep.plan(caps, invocation=inv)
    cfg = gdn_tuning.GdnConfig(backend="cute", recurrent_block_v=32)
    payload = gdn_prep._compile_query_payload(plan.query)
    cfg_payload = FrozenMapping(gdn_tuning.TUNING.encode_config(cfg))

    with PreparationProgramCache().activate():
        with pytest.raises(RuntimeError, match="injected compile error"):
            gdn_prep.compile_decode(payload, cfg_payload, 1)
        assert stack == [0]

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def _no_cuda_device(_dev):
        raise RuntimeError("PyTorch was compiled without CUDA support")

    monkeypatch.setattr(torch.cuda, "device", _no_cuda_device)
    monkeypatch.setattr(_cute_kernels, "_compile", lambda _b, **_kw: ("k", "rec"))
    monkeypatch.setattr(
        _cute_kernels, "_compile_norm_tensors", lambda **_kw: ("k", "norm")
    )
    with PreparationProgramCache().activate():
        progs = gdn_prep.compile_decode(payload, cfg_payload, 0)
        assert progs["recurrent"] == "rec"
        assert progs["norm"] == "norm"
        with pytest.raises(ValueError, match="invalid GDN decode CUDA ordinal"):
            gdn_prep.compile_decode(payload, cfg_payload, True)
        with pytest.raises(ValueError, match="invalid GDN decode CUDA ordinal"):
            gdn_prep.compile_decode(payload, cfg_payload, None)


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
@pytest.mark.parametrize("decay_mode", ["scalar_gdn", "kda"])
def test_gdn_state_run_tensors_scopes_cuda_device_both_polarities(
    monkeypatch, ambient: int, target: int, decay_mode: str
) -> None:
    """_GdnState.run_tensors scopes both recurrent and norm launches and restores ambient."""
    stack = _install_fake_cuda_device_tracker(monkeypatch, ambient=ambient)
    seen: list[tuple[str, int]] = []
    fail_on_norm = False

    class _FakeTritonKernel:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def __getitem__(self, grid):
            del grid

            def _launch(*_args):
                seen.append((self.tag, stack[-1]))
                if fail_on_norm and self.tag == "norm":
                    raise RuntimeError("injected norm launch failure")

            return _launch

    def _cute_rec(*_args):
        seen.append(("recurrent", stack[-1]))

    def _cute_norm(*_args):
        seen.append(("norm", stack[-1]))
        if fail_on_norm:
            raise RuntimeError("injected norm launch failure")

    target_dev = torch.device("cuda", target)
    is_kda = decay_mode == "kda"
    state, binding, _ = _make_state_and_binding(
        target_device=target_dev,
        decay_mode=decay_mode,
        recurrent=_FakeTritonKernel("recurrent") if is_kda else _cute_rec,
        norm=_FakeTritonKernel("norm") if is_kda else _cute_norm,
        norm_is_cute=not is_kda,
    )

    out = state.run(binding)
    assert out is binding.output
    assert seen == [("recurrent", target), ("norm", target)]
    assert stack == [ambient]

    # Ambient device is restored on launch error.
    seen.clear()
    fail_on_norm = True
    with pytest.raises(RuntimeError, match="injected norm launch failure"):
        state.run(binding)
    assert seen == [("recurrent", target), ("norm", target)]
    assert stack == [ambient]


def test_gdn_state_run_tensors_rejects_non_cuda_and_mismatched_operands(
    monkeypatch,
) -> None:
    """_GdnState.run_tensors fails closed on non-CUDA targets, CPU operands, and cross-GPU mismatches."""
    called = False

    def _should_not_run(*_a, **_kw):
        nonlocal called
        called = True

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    # 1. Non-CUDA target device fails closed.
    cpu_state, cpu_binding, _ = _make_state_and_binding(
        target_device=torch.device("cpu"),
        decay_mode="scalar_gdn",
        recurrent=_should_not_run,
        norm=_should_not_run,
        norm_is_cute=True,
    )
    with pytest.raises(ValueError, match="CUDA target device"):
        cpu_state.run(cpu_binding)

    # 2. CPU or wrong-GPU operand fails closed without launching.
    for target_dev, bad_dev in (
        (torch.device("cuda", 1), torch.device("cpu")),
        (torch.device("cuda", 1), torch.device("cuda", 0)),
        (torch.device("cuda", 0), torch.device("cuda", 1)),
    ):
        state, binding, _ = _make_state_and_binding(
            target_device=target_dev,
            decay_mode="scalar_gdn",
            recurrent=_should_not_run,
            norm=_should_not_run,
            norm_is_cute=True,
            overrides={"output": _FakeTensor((4, 4, 128), torch.bfloat16, bad_dev)},
        )
        with pytest.raises(ValueError, match="differs from the prepared"):
            state.run(binding)
    assert called is False

    # 3. CPU-only torch+cpu with valid CUDA operands does not touch torch.cuda.device.
    def _no_cuda_device(_dev):
        raise RuntimeError("PyTorch was compiled without CUDA support")

    monkeypatch.setattr(torch.cuda, "device", _no_cuda_device)
    launched: list[str] = []
    ok_state, ok_binding, _ = _make_state_and_binding(
        target_device=torch.device("cuda", 1),
        decay_mode="scalar_gdn",
        recurrent=lambda *_a: launched.append("rec"),
        norm=lambda *_a: launched.append("norm"),
        norm_is_cute=True,
    )
    assert ok_state.run(ok_binding) is ok_binding.output
    assert launched == ["rec", "norm"]


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
@pytest.mark.parametrize("apply_output_norm", [True, False])
def test_gdn_state_run_recovery_scopes_cuda_device_both_polarities(
    monkeypatch, ambient: int, target: int, apply_output_norm: bool
) -> None:
    """_GdnState.run scopes recovery verifier and optional norm launches and validates devices."""
    stack = _install_fake_cuda_device_tracker(monkeypatch, ambient=ambient)
    seen: list[tuple[str, int]] = []

    def _verify(_binding, *, scale, lower_bound):
        del scale, lower_bound
        seen.append(("verify", stack[-1]))

    class _FakeNorm:
        def __getitem__(self, grid):
            del grid

            def _launch(*_args):
                seen.append(("norm", stack[-1]))

            return _launch

    target_dev = torch.device("cuda", target)
    state, binding, _ = _make_state_and_binding(
        target_device=target_dev,
        decay_mode="kda",
        recover=True,
        recurrent=_verify,
        norm=_FakeNorm(),
        norm_is_cute=False,
    )
    out = state.run(binding, apply_output_norm=apply_output_norm)
    assert out is binding.output
    expected = (
        [("verify", target), ("norm", target)]
        if apply_output_norm
        else [("verify", target)]
    )
    assert seen == expected
    assert stack == [ambient]

    # Recovery path rejects mismatched operand or cache devices without launching.
    seen.clear()
    for bad_field, bad_shape, bad_dtype in (
        ("output", (4, 2, 128), torch.bfloat16),
        ("correction_cache", (8, 2, 2, 128), torch.float32),
        ("kg_cache", (8, 2, 2, 256), torch.bfloat16),
    ):
        bad_state, bad_binding, _ = _make_state_and_binding(
            target_device=target_dev,
            decay_mode="kda",
            recover=True,
            recurrent=_verify,
            norm=_FakeNorm(),
            overrides={
                bad_field: _FakeTensor(
                    bad_shape, bad_dtype, torch.device("cuda", 1 - target)
                )
            },
        )
        with pytest.raises(ValueError, match=bad_field):
            bad_state.run(bad_binding, apply_output_norm=apply_output_norm)
    assert seen == []
    assert stack == [ambient]


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_recovery_compile_verify_and_recover_scope_cuda_device_both_polarities(
    monkeypatch, ambient: int, target: int
) -> None:
    """compile_recovery and its verify/recover closures scope device and stream on both polarities."""
    pytest.importorskip("cutlass")
    from b12x.sequence.gdn_decode import _recovery

    stack = _install_fake_cuda_device_tracker(monkeypatch, ambient=ambient)
    events: list[tuple[str, int, int]] = []
    fail_launch = False

    def _fake_stream():
        return 1000 + stack[-1]

    def _fake_compile(kernel, *args, compile_spec=None, **kwargs):
        del kernel, kwargs
        tag = compile_spec.kernel_id
        events.append(("compile:" + tag, stack[-1], args[-1]))

        def _launch(*call_args):
            events.append(("launch:" + tag, stack[-1], call_args[-1]))
            if fail_launch:
                raise RuntimeError("injected recovery launch failure")

        return _launch

    monkeypatch.setattr(_recovery, "current_cuda_stream", _fake_stream)
    monkeypatch.setattr(_recovery, "b12x_compile", _fake_compile)
    monkeypatch.setattr(_recovery, "_fake_pointer", lambda t: t)
    monkeypatch.setattr(_recovery, "_pointer", lambda x, _t: x.data_ptr())
    monkeypatch.setattr(_recovery, "attach_programs", lambda fn, _p: fn)

    target_dev = torch.device("cuda", target)
    caps = _make_gdn_caps(device=target_dev, decay_mode="kda", recover=True)
    tensors = _make_gdn_tensors(device=target_dev, decay_mode="kda", recover=True)
    query = gdn_prep._query_from_caps(
        caps, gdn_prep.invocation_from_tensors(caps, **tensors)
    )
    cfg = gdn_tuning.GdnConfig(backend="triton", recurrent_block_v=32)

    for bad_dev in (True, False, -1, torch.device("cpu")):
        with pytest.raises(ValueError, match="invalid GDN recovery CUDA device"):
            _recovery.compile_recovery(query, cfg, device=bad_dev)

    verify_fn, recover_fn = _recovery.compile_recovery(query, cfg, device=target)
    assert stack == [ambient]
    expected_stream = 1000 + target
    assert events == [
        ("compile:sequence.gdn_decode.kda_verify_records", target, expected_stream),
        ("compile:sequence.gdn_decode.kda_commit_records", target, expected_stream),
    ]

    v_bind = SimpleNamespace(**tensors)
    c_tensors = tuple(
        _FakeTensor((2,), torch.int64 if i < 6 else torch.int32, target_dev)
        for i in range(13)
    )
    c_bind = SimpleNamespace(tensors=c_tensors, batch=2, layers=1)

    events.clear()
    verify_fn(v_bind, scale=128**-0.5, lower_bound=-5.0)
    recover_fn(c_bind, lower_bound=-5.0)
    assert stack == [ambient]
    assert events == [
        ("launch:sequence.gdn_decode.kda_verify_records", target, expected_stream),
        ("launch:sequence.gdn_decode.kda_commit_records", target, expected_stream),
    ]

    # 2-arg compile_recovery preserves caller compatibility while verify/recover still scope.
    verify_2arg, recover_2arg = _recovery.compile_recovery(query, cfg)
    events.clear()
    verify_2arg(v_bind, scale=128**-0.5, lower_bound=-5.0)
    recover_2arg(c_bind, lower_bound=-5.0)
    assert stack == [ambient]
    assert events == [
        ("launch:sequence.gdn_decode.kda_verify_records", target, expected_stream),
        ("launch:sequence.gdn_decode.kda_commit_records", target, expected_stream),
    ]

    # Ambient device is restored when launchers raise.
    fail_launch = True
    with pytest.raises(RuntimeError, match="injected recovery launch failure"):
        verify_fn(v_bind, scale=128**-0.5, lower_bound=-5.0)
    assert stack == [ambient]
    with pytest.raises(RuntimeError, match="injected recovery launch failure"):
        recover_fn(c_bind, lower_bound=-5.0)
    assert stack == [ambient]

    # Mismatched or CPU operand devices fail closed before launching.
    fail_launch = False
    events.clear()
    bad_v = SimpleNamespace(
        **{
            **tensors,
            "kg_cache": _FakeTensor(
                (8, 2, 2, 256), torch.bfloat16, torch.device("cuda", 1 - target)
            ),
        }
    )
    with pytest.raises(ValueError, match="GDN recovery"):
        verify_fn(bad_v, scale=128**-0.5, lower_bound=-5.0)
    bad_c_tensors = (
        *c_tensors[:5],
        _FakeTensor((2,), torch.int64, torch.device("cpu")),
        *c_tensors[6:],
    )
    with pytest.raises(ValueError, match="GDN recovery"):
        recover_fn(
            SimpleNamespace(tensors=bad_c_tensors, batch=2, layers=1), lower_bound=-5.0
        )
    assert events == []
    assert stack == [ambient]


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_run_kda_commit_scopes_cuda_device_and_rejects_mismatched_devices(
    monkeypatch, ambient: int, target: int
) -> None:
    """run_kda_commit validates target/operand devices, scopes CUDA device, and restores ambient."""
    stack = _install_fake_cuda_device_tracker(monkeypatch, ambient=ambient)
    seen: list[tuple[int, float]] = []
    fail_commit = False

    def _fake_commit(_binding, *, lower_bound):
        seen.append((stack[-1], lower_bound))
        if fail_commit:
            raise RuntimeError("injected commit failure")

    target_dev = torch.device("cuda", target)
    state, _, _ = _make_state_and_binding(
        target_device=target_dev,
        decay_mode="kda",
        recover=True,
        commit=_fake_commit,
    )
    monkeypatch.setattr(gdn_commit, "require_prepared", lambda _plan, _op: state)

    c_tensors = tuple(
        _FakeTensor((2,), torch.int64 if i < 6 else torch.int32, target_dev)
        for i in range(13)
    )
    binding = gdn_commit.KdaCommitBinding(
        plan=object(),
        scratch=_FakeTensor((1,), torch.uint8, target_dev),
        tensors=c_tensors,
        batch=2,
        layers=1,
    )

    gdn_commit.run_kda_commit(binding, lower_bound=-4.5)
    assert seen == [(target, -4.5)]
    assert stack == [ambient]

    fail_commit = True
    with pytest.raises(RuntimeError, match="injected commit failure"):
        gdn_commit.run_kda_commit(binding, lower_bound=-4.5)
    assert stack == [ambient]

    # Cross-GPU and CPU operands (including scratch) fail closed before invoking state.commit.
    fail_commit = False
    seen.clear()
    for bad_dev in (torch.device("cpu"), torch.device("cuda", 1 - target)):
        bad_binding = gdn_commit.KdaCommitBinding(
            plan=object(),
            scratch=_FakeTensor((1,), torch.uint8, target_dev),
            tensors=(*c_tensors[:-1], _FakeTensor((2,), torch.int32, bad_dev)),
            batch=2,
            layers=1,
        )
        with pytest.raises(ValueError, match="KDA commit"):
            gdn_commit.run_kda_commit(bad_binding, lower_bound=-5.0)
        bad_scratch = gdn_commit.KdaCommitBinding(
            plan=object(),
            scratch=_FakeTensor((1,), torch.uint8, bad_dev),
            tensors=c_tensors,
            batch=2,
            layers=1,
        )
        with pytest.raises(ValueError, match="KDA commit scratch"):
            gdn_commit.run_kda_commit(bad_scratch, lower_bound=-5.0)
    assert seen == []
    assert stack == [ambient]

    # Non-recovery plan (state.commit is None) fails closed.
    no_commit_state, _, _ = _make_state_and_binding(
        target_device=target_dev,
        decay_mode="kda",
        recover=False,
        commit=None,
    )
    monkeypatch.setattr(
        gdn_commit, "require_prepared", lambda _plan, _op: no_commit_state
    )
    with pytest.raises(ValueError, match="speculative-state recovery"):
        gdn_commit.run_kda_commit(binding, lower_bound=-5.0)
    assert stack == [ambient]


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_plan_kda_fused_verify_materialize_and_compile_scope_cuda_device(
    monkeypatch, ambient: int, target: int
) -> None:
    """plan_kda_fused_verify.materialize scopes compile+load_programs and validates ordinals."""
    pytest.importorskip("cutlass")
    from b12x._lib import compile_plan as compile_plan_mod
    from b12x.sequence.gdn_decode import _fused_verify as fv

    stack = _install_fake_cuda_device_tracker(monkeypatch, ambient=ambient)
    events: list[tuple[str, int, int]] = []

    def _fake_stream():
        return 2000 + stack[-1]

    def _fake_compile(kernel, *args, compile_spec=None, **kwargs):
        del kernel, kwargs
        events.append(("compile:" + compile_spec.kernel_id, stack[-1], args[-1]))
        return lambda *_a: None

    monkeypatch.setattr(fv, "current_cuda_stream", _fake_stream)
    monkeypatch.setattr(fv, "b12x_compile", _fake_compile)
    monkeypatch.setattr(fv, "_fake_pointer", lambda t: t)
    monkeypatch.setattr(
        compile_plan_mod,
        "load_programs",
        lambda _launch: events.append(("load", stack[-1], 0)),
    )
    monkeypatch.setattr(compile_plan_mod, "attach_programs", lambda obj, *_a: obj)

    target_dev = torch.device("cuda", target)
    caps = _make_gdn_caps(device=target_dev, decay_mode="kda", recover=True)
    tensors = _make_gdn_tensors(device=target_dev, decay_mode="kda", recover=True)
    gdn_plan = gdn_prep.plan(
        caps, invocation=gdn_prep.invocation_from_tensors(caps, **tensors)
    )
    channels = 3 * caps.value_heads * 128
    conv_caps = short_conv.Caps(
        device=torch.device("cuda", 0),
        mode="decode",
        max_tokens=4,
        max_seqs=2,
        max_state_slots=8,
        max_speculative_tokens=1,
        channels=channels,
        kernel_size=4,
        dilation=1,
        round_before_silu=True,
    )
    object.__setattr__(conv_caps, "device", target_dev)
    conv_plan = short_conv.plan(
        conv_caps,
        invocation=FrozenMapping({"bias_dtype": None, "input_row_stride": channels}),
    )

    conv_weight = _FakeTensor((channels, 4), torch.bfloat16, target_dev)
    norm_weight = _FakeTensor((128,), torch.float32, target_dev)
    conv_state = _FakeTensor((8, channels, 5), torch.bfloat16, target_dev)

    fv_plan = fv.plan_kda_fused_verify(
        gdn_plan,
        conv_plan,
        conv_weight=conv_weight,
        norm_weight=norm_weight,
        conv_state=conv_state,
        decay_mode="kda",
    )
    selection = SimpleNamespace(config=None)

    with PreparationProgramCache().activate():
        with pytest.raises(RuntimeError, match="requires a CUDA device"):
            fv_plan._materialize(selection, SimpleNamespace(ordinal=None))
        for bad_ordinal in (True, False, 0.0, 1.0, -1, "cuda:0", "cpu"):
            with pytest.raises(ValueError, match="invalid fused verify CUDA ordinal"):
                fv_plan._materialize(selection, SimpleNamespace(ordinal=bad_ordinal))
        with pytest.raises(ValueError, match="does not match plan device"):
            fv_plan._materialize(selection, DetectedDevice(1 - target, _SM120))
        assert events == []

        state = fv_plan._materialize(selection, DetectedDevice(target, _SM120))
        assert state.device == target_dev
        assert stack == [ambient]
        assert events == [
            ("compile:sequence.gdn_decode.kda_fused_verify", target, 2000 + target),
            ("load", target, 0),
        ]

        # Warm _compile_fused_verify cache still rejects bool/float/negative ordinals.
        q_dict = dict(fv_plan.query.query_payload)
        cq_dict = dict(fv_plan.query.cq_payload)
        for bad_ordinal in (True, False, 0.0, 1.0, -1, "cuda:0", "cpu", None):
            with pytest.raises(ValueError, match="invalid fused verify CUDA ordinal"):
                fv._compile_fused_verify(
                    q_dict,
                    cq_dict,
                    fv_plan.query.block_v,
                    fv_plan.query.conv_strides,
                    fv_plan.query.weight_dtype,
                    fv_plan.query.norm_dtype,
                    bad_ordinal,
                    decay_mode="kda",
                )
        assert stack == [ambient]
