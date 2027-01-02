"""CPU unit tests for multi-GPU CUDA device scoping in sequence plan materialization."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from b12x._lib.program_cache import PreparationProgramCache
from b12x.preparation import FrozenMapping
from b12x.sequence import embedding, gdn_prefill, gdp_decode, ple, ple_embedding
from b12x.sequence._shared.delta_prefill import preparation as delta_prep
from b12x.sequence.embedding import _preparation as emb_prep
from b12x.sequence.gdn_prefill import _impl as gdn_pf_impl, _tuning as gdn_pf_tuning
from b12x.sequence.gdp_decode import (
    _preparation as gdp_dec_prep,
    _tuning as gdp_dec_tuning,
)
from b12x.sequence.ple import (
    _kernels as ple_kernels,
    _preparation as ple_prep,
    _tuning as ple_tuning,
)
from b12x.sequence.ple_embedding import (
    _kernels as ple_emb_kernels,
    _preparation as ple_emb_prep,
    _tuning as ple_emb_tuning,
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


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_ple_layer_compile_and_materialize_scope_cuda_device(
    monkeypatch, ambient: int, target: int
) -> None:
    """ple.make_plan.materialize and compile_layer scope CUDA device and validate ordinals."""
    stack = _install_fake_cuda_device_tracker(monkeypatch, ambient=ambient)
    events: list[tuple[str, int]] = []

    for attr in (
        "_request_ids_kernel",
        "_prepare_history_kernel",
        "_gated_u_norm_kernel",
        "_dilated_conv_kernel",
        "_update_state_kernel",
    ):
        monkeypatch.setattr(
            getattr(ple_kernels, attr),
            "warmup",
            lambda *_a, _attr=attr, **_kw: (events.append((_attr, stack[-1])) or _attr),
        )
    monkeypatch.setattr(
        ple_prep,
        "load_programs",
        lambda progs: (events.append(("load", stack[-1])) or progs),
    )

    target_dev = torch.device("cuda", target)
    caps = ple.Caps(
        device=torch.device("cuda", 0),
        mode="decode",
        max_tokens=4,
        max_seqs=2,
        max_state_slots=4,
        max_speculative_tokens=2,
        streams=4,
        hidden_size=64,
        kernel_size=3,
        dilation=1,
    )
    object.__setattr__(caps, "device", target_dev)
    inv = FrozenMapping(
        {
            "state_strides": (4 * 64 * 4, 4, 1),
            "input_alignments": (16,) * len(ple_tuning.OPERANDS),
        }
    )
    plan = ple_prep.make_plan(caps, invocation=inv, override=None)
    cfg = ple_tuning.PleConfig(backend="triton")
    selection = SimpleNamespace(config=cfg)

    with PreparationProgramCache().activate():
        with pytest.raises(RuntimeError, match="requires a CUDA device"):
            plan._materialize(selection, SimpleNamespace(ordinal=None))
        for bad_ordinal in (True, False, 0.0, 1.0, -1, "cuda:0", "cpu"):
            with pytest.raises(ValueError, match="invalid PLE layer CUDA ordinal"):
                plan._materialize(selection, SimpleNamespace(ordinal=bad_ordinal))
        with pytest.raises(ValueError, match="does not match plan device"):
            plan._materialize(selection, SimpleNamespace(ordinal=1 - target))
        assert events == []

        state = plan._materialize(selection, SimpleNamespace(ordinal=target))
        assert isinstance(state, ple_prep._PleState)
        assert stack == [ambient]
        assert events[-1] == ("load", target)
        assert all(dev == target for _, dev in events)
        assert len(events) == 6

        payload = ple_prep._compile_query_payload(plan.query)
        cfg_payload = FrozenMapping(cfg.to_dict())
        for bad_ordinal in (True, False, 0.0, 1.0, -1, "cuda:0", "cpu", None):
            with pytest.raises(ValueError, match="invalid PLE layer CUDA ordinal"):
                ple_prep.compile_layer(payload, cfg_payload, bad_ordinal)
        assert stack == [ambient]


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_ple_embedding_compile_and_materialize_scope_cuda_device(
    monkeypatch, ambient: int, target: int
) -> None:
    """ple_embedding.make_plan.materialize and compile_embedding scope CUDA device and validate ordinals."""
    stack = _install_fake_cuda_device_tracker(monkeypatch, ambient=ambient)
    events: list[tuple[str, int]] = []

    monkeypatch.setattr(
        ple_emb_prep,
        "compile_hash",
        lambda *_a, **_kw: (events.append(("compile_hash", stack[-1])) or ("h0", "h1")),
    )
    monkeypatch.setattr(
        ple_emb_kernels._bf16_lookup_kernel,
        "warmup",
        lambda *_a, **_kw: (events.append(("warmup_lookup", stack[-1])) or "lookup"),
    )
    monkeypatch.setattr(
        ple_emb_prep,
        "load_programs",
        lambda progs: (events.append(("load", stack[-1])) or progs),
    )

    from b12x.sequence.ple_hash import geometry as ple_geom_mod

    monkeypatch.setattr(
        ple_geom_mod._GeometryInputs,
        "materialize",
        lambda self, dev: (events.append(("geom_materialize", stack[-1])) or "geom"),
    )

    target_dev = torch.device("cuda", target)
    caps = ple_embedding.Caps(
        device=torch.device("cuda", 0),
        max_tokens=4,
        max_seqs=2,
        vocab_size=100,
        eos_token_id=99,
        max_order=3,
        heads_per_order=2,
        dense_layer_ordinal=0,
        base_table_size=5,
        embedding_dim=64,
        tp_rank=0,
        tp_size=1,
        table_alignment=8,
        quant_mode="bf16",
        table_memory="device",
    )
    object.__setattr__(caps, "device", target_dev)
    geometry = ple_embedding.compute_geometry(
        caps,
        prime_sizes=torch.tensor([5, 7, 11, 13], dtype=torch.int64),
        table_offsets=torch.tensor([0, 5, 12, 23], dtype=torch.int64),
        multipliers=torch.tensor([11, 13, 17], dtype=torch.int64),
    )
    plan = ple_emb_prep.make_plan(
        caps,
        geometry=geometry,
        prime_sizes=None,
        table_offsets=None,
        multipliers=None,
        invocation=FrozenMapping(),
        override=None,
    )
    cfg = ple_emb_tuning.PleEmbeddingConfig(backend="triton")
    selection = SimpleNamespace(config=cfg)

    with PreparationProgramCache().activate():
        with pytest.raises(RuntimeError, match="requires a CUDA device"):
            plan._materialize(selection, SimpleNamespace(ordinal=None))
        for bad_ordinal in (True, False, 0.0, 1.0, -1, "cuda:0", "cpu"):
            with pytest.raises(ValueError, match="invalid PLE embedding CUDA ordinal"):
                plan._materialize(selection, SimpleNamespace(ordinal=bad_ordinal))
        with pytest.raises(ValueError, match="does not match plan device"):
            plan._materialize(selection, SimpleNamespace(ordinal=1 - target))
        assert events == []

        state = plan._materialize(selection, SimpleNamespace(ordinal=target))
        assert isinstance(state, ple_emb_prep._EmbeddingState)
        assert stack == [ambient]
        assert events == [
            ("compile_hash", target),
            ("warmup_lookup", target),
            ("load", target),
            ("geom_materialize", target),
        ]

        payload = ple_emb_prep._compile_query_payload(plan.query)
        cfg_payload = FrozenMapping(cfg.to_dict())
        for bad_ordinal in (True, False, 0.0, 1.0, -1, "cuda:0", "cpu", None):
            with pytest.raises(ValueError, match="invalid PLE embedding CUDA ordinal"):
                ple_emb_prep.compile_embedding(payload, cfg_payload, bad_ordinal)
        assert stack == [ambient]


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_gdp_decode_compile_and_materialize_scope_cuda_device(
    monkeypatch, ambient: int, target: int
) -> None:
    """gdp_decode.plan.materialize and compile_decode scope CUDA device and validate ordinals."""
    pytest.importorskip("cutlass")
    from b12x.sequence.gdp_decode import _cute_kernels as gdp_dec_cute

    stack = _install_fake_cuda_device_tracker(monkeypatch, ambient=ambient)
    events: list[tuple[str, int]] = []

    monkeypatch.setattr(
        gdp_dec_cute,
        "compile_decode_kernels",
        lambda _q, _c, ordinal: (
            events.append(("compile", stack[-1])) or {"decode": f"dec_{ordinal}"}
        ),
    )
    monkeypatch.setattr(
        gdp_dec_prep,
        "load_programs",
        lambda progs: (events.append(("load", stack[-1])) or progs),
    )

    target_dev = torch.device("cuda", target)
    caps = gdp_decode.Caps(
        device=torch.device("cuda", 0),
        max_tokens=4,
        max_seqs=2,
        max_width=2,
        max_state_slots=8,
        heads=4,
        num_householder=3,
        fused_gate=True,
    )
    object.__setattr__(caps, "device", target_dev)
    plan = gdp_dec_prep.plan(caps)
    cfg = gdp_dec_tuning.TUNING.default_config(plan.query, None)
    selection = SimpleNamespace(config=cfg)

    with PreparationProgramCache().activate():
        with pytest.raises(RuntimeError, match="requires a CUDA device"):
            plan._materialize(selection, SimpleNamespace(ordinal=None))
        for bad_ordinal in (True, False, 0.0, 1.0, -1, "cuda:0", "cpu"):
            with pytest.raises(ValueError, match="invalid GDP decode CUDA ordinal"):
                plan._materialize(selection, SimpleNamespace(ordinal=bad_ordinal))
        with pytest.raises(ValueError, match="does not match plan device"):
            plan._materialize(selection, SimpleNamespace(ordinal=1 - target))
        assert events == []

        state = plan._materialize(selection, SimpleNamespace(ordinal=target))
        assert isinstance(state, gdp_dec_prep._GdpDecodeState)
        assert stack == [ambient]
        assert events == [("compile", target), ("load", target)]

        payload = gdp_dec_prep._compile_query_payload(plan.query)
        cfg_payload = FrozenMapping(gdp_dec_tuning.TUNING.encode_config(cfg))
        for bad_ordinal in (True, False, 0.0, 1.0, -1, "cuda:0", "cpu", None):
            with pytest.raises(ValueError, match="invalid GDP decode CUDA ordinal"):
                gdp_dec_prep.compile_decode(payload, cfg_payload, bad_ordinal)
        assert stack == [ambient]


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_embedding_compile_and_materialize_scope_cuda_device(
    monkeypatch, ambient: int, target: int
) -> None:
    """embedding.plan.materialize and compile_lookup scope CUDA device and validate ordinals."""
    pytest.importorskip("cutlass")
    from b12x.sequence.embedding import _kernel as emb_kernel

    stack = _install_fake_cuda_device_tracker(monkeypatch, ambient=ambient)
    events: list[tuple[str, int]] = []

    monkeypatch.setattr(
        emb_kernel,
        "compile_embedding",
        lambda *_a: (
            events.append(("compile", stack[-1]))
            or SimpleNamespace(raw="raw_emb", types=())
        ),
    )
    monkeypatch.setattr(
        emb_prep,
        "load_programs",
        lambda progs: (events.append(("load", stack[-1])) or progs),
    )
    monkeypatch.setattr(emb_prep, "attach_programs", lambda obj, *_a: obj)

    target_dev = torch.device("cuda", target)
    query = embedding.EmbeddingQuery(
        max_rows=16,
        table_rows=64,
        width=256,
        row_stride=256,
        weight_dtype="bfloat16",
        id_dtype="int32",
        device_count=False,
    )
    plan = emb_prep.plan(query, device=target_dev)
    selection = SimpleNamespace(config=None)

    with PreparationProgramCache().activate():
        with pytest.raises(RuntimeError, match="requires a CUDA device"):
            plan._materialize(selection, SimpleNamespace(ordinal=None))
        for bad_ordinal in (True, False, 0.0, 1.0, -1, "cuda:0", "cpu"):
            with pytest.raises(ValueError, match="invalid embedding CUDA ordinal"):
                plan._materialize(selection, SimpleNamespace(ordinal=bad_ordinal))
        with pytest.raises(ValueError, match="does not match plan device"):
            plan._materialize(selection, SimpleNamespace(ordinal=1 - target))
        assert events == []

        state = plan._materialize(selection, SimpleNamespace(ordinal=target))
        assert isinstance(state, emb_prep._EmbeddingState)
        assert state.device == target_dev
        assert stack == [ambient]
        assert events == [("compile", target), ("load", target)]

        payload = emb_prep._compile_query_payload(query)
        for bad_ordinal in (True, False, 0.0, 1.0, -1, "cuda:0", "cpu", None):
            with pytest.raises(ValueError, match="invalid embedding CUDA ordinal"):
                emb_prep.compile_lookup(payload, bad_ordinal)
        assert stack == [ambient]


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_delta_prefill_compile_and_materialize_scope_cuda_device(
    monkeypatch, ambient: int, target: int
) -> None:
    """delta_prefill.make_plan.materialize and compile_prefill scope CUDA device and validate ordinals."""
    pytest.importorskip("cutlass")
    from b12x.sequence._shared.delta_prefill import _cute_kernels as delta_cute

    stack = _install_fake_cuda_device_tracker(monkeypatch, ambient=ambient)
    events: list[tuple[str, int]] = []

    monkeypatch.setattr(
        delta_cute,
        "compile_binding",
        lambda _m: (events.append(("compile", stack[-1])) or ("p0", "p1", "p2")),
    )
    monkeypatch.setattr(
        delta_cute,
        "_side_resources",
        lambda _dev, _w: (events.append(("side_resources", stack[-1])) or "res"),
    )
    monkeypatch.setattr(
        delta_prep,
        "load_programs",
        lambda progs: (events.append(("load", stack[-1])) or progs),
    )

    target_dev = torch.device("cuda", target)
    caps = gdn_prefill.Caps(
        device=torch.device("cuda", 0),
        max_tokens=32,
        max_seqs=2,
        max_state_slots=8,
        key_heads=2,
        value_heads=4,
    )
    object.__setattr__(caps, "device", target_dev)
    plan = delta_prep.make_plan(
        caps, gdn_pf_impl, gdn_pf_tuning, invocation=FrozenMapping(), override=None
    )
    cfg = gdn_pf_tuning.TUNING.default_config(plan.query, None)
    selection = SimpleNamespace(config=cfg)

    with PreparationProgramCache().activate():
        with pytest.raises(RuntimeError, match="requires a CUDA device"):
            plan._materialize(selection, SimpleNamespace(ordinal=None))
        for bad_ordinal in (True, False, 0.0, 1.0, -1, "cuda:0", "cpu"):
            with pytest.raises(ValueError, match="invalid delta prefill CUDA ordinal"):
                plan._materialize(selection, SimpleNamespace(ordinal=bad_ordinal))
        with pytest.raises(ValueError, match="does not match plan device"):
            plan._materialize(selection, SimpleNamespace(ordinal=1 - target))
        assert events == []

        state = plan._materialize(selection, SimpleNamespace(ordinal=target))
        assert isinstance(state, delta_prep._PrefillState)
        assert stack == [ambient]
        assert events == [
            ("compile", target),
            ("load", target),
            ("side_resources", target),
        ]

        q_dict = plan.query.to_dict()
        c_dict = delta_prep._compile_config_payload(
            "gdn_prefill", plan.query, cfg, gdn_pf_tuning
        )
        for bad_ordinal in (True, False, 0.0, 1.0, -1, "cuda:0", "cpu", None):
            with pytest.raises(ValueError, match="invalid delta prefill CUDA ordinal"):
                delta_prep.compile_prefill("gdn_prefill", q_dict, c_dict, bad_ordinal)
        assert stack == [ambient]


def test_sequence_materialize_rejects_non_cuda_plan_device(monkeypatch) -> None:
    """validate_materialize_ordinal fails closed when a plan declares a non-CUDA device."""
    stack = _install_fake_cuda_device_tracker(monkeypatch, ambient=0)
    called: list[str] = []

    monkeypatch.setattr(
        ple_prep,
        "compile_layer",
        lambda *_a, **_kw: called.append("ple"),
    )
    monkeypatch.setattr(
        ple_emb_prep,
        "compile_embedding",
        lambda *_a, **_kw: called.append("ple_embedding"),
    )
    monkeypatch.setattr(
        emb_prep,
        "compile_lookup",
        lambda *_a, **_kw: called.append("embedding"),
    )

    ple_caps = ple.Caps(
        device=torch.device("cpu"),
        mode="decode",
        max_tokens=4,
        max_seqs=2,
        max_state_slots=4,
        max_speculative_tokens=2,
        streams=4,
        hidden_size=64,
        kernel_size=3,
        dilation=1,
    )
    ple_inv = FrozenMapping(
        {
            "state_strides": (4 * 64 * 4, 4, 1),
            "input_alignments": (16,) * len(ple_tuning.OPERANDS),
        }
    )
    ple_plan = ple_prep.make_plan(ple_caps, invocation=ple_inv, override=None)
    with pytest.raises(ValueError, match="PLE layer requires a CUDA plan device"):
        ple_plan._materialize(
            SimpleNamespace(config=ple_tuning.PleConfig(backend="triton")),
            SimpleNamespace(ordinal=0),
        )

    ple_emb_caps = ple_embedding.Caps(
        device=torch.device("cpu"),
        max_tokens=4,
        max_seqs=2,
        vocab_size=100,
        eos_token_id=99,
        max_order=3,
        heads_per_order=2,
        dense_layer_ordinal=0,
        base_table_size=5,
        embedding_dim=64,
        tp_rank=0,
        tp_size=1,
        table_alignment=8,
        quant_mode="bf16",
        table_memory="device",
    )
    geom = ple_embedding.compute_geometry(
        ple_emb_caps,
        prime_sizes=torch.tensor([5, 7, 11, 13], dtype=torch.int64),
        table_offsets=torch.tensor([0, 5, 12, 23], dtype=torch.int64),
        multipliers=torch.tensor([11, 13, 17], dtype=torch.int64),
    )
    ple_emb_plan = ple_emb_prep.make_plan(
        ple_emb_caps,
        geometry=geom,
        prime_sizes=None,
        table_offsets=None,
        multipliers=None,
        invocation=FrozenMapping(),
        override=None,
    )
    with pytest.raises(ValueError, match="PLE embedding requires a CUDA plan device"):
        ple_emb_plan._materialize(
            SimpleNamespace(config=ple_emb_tuning.PleEmbeddingConfig(backend="triton")),
            SimpleNamespace(ordinal=0),
        )

    emb_query = embedding.EmbeddingQuery(
        max_rows=16,
        table_rows=64,
        width=256,
        row_stride=256,
        weight_dtype="bfloat16",
        id_dtype="int32",
        device_count=False,
    )
    emb_plan = emb_prep.plan(emb_query, device=torch.device("cpu"))
    with pytest.raises(ValueError, match="embedding requires a CUDA plan device"):
        emb_plan._materialize(
            SimpleNamespace(config=None),
            SimpleNamespace(ordinal=0),
        )

    assert called == []
    assert stack == [0]


def test_sequence_compiles_survive_cpu_only_torch_and_restore_on_error(
    monkeypatch,
) -> None:
    """compile_layer and compile_decode restore ambient on error and survive CPU-only torch."""
    stack = _install_fake_cuda_device_tracker(monkeypatch, ambient=0)

    # 1. Pure-Triton compile_layer: restores ambient on error and survives CPU-only torch.
    def _boom_ple(*_a, **_kw):
        assert stack[-1] == 1
        raise RuntimeError("injected ple compile failure")

    monkeypatch.setattr(ple_kernels._request_ids_kernel, "warmup", _boom_ple)
    ple_caps = ple.Caps(
        device=torch.device("cuda", 0),
        mode="decode",
        max_tokens=4,
        max_seqs=2,
        max_state_slots=4,
        max_speculative_tokens=2,
        streams=4,
        hidden_size=64,
        kernel_size=3,
        dilation=1,
    )
    ple_inv = FrozenMapping(
        {
            "state_strides": (4 * 64 * 4, 4, 1),
            "input_alignments": (16,) * len(ple_tuning.OPERANDS),
        }
    )
    ple_plan = ple_prep.make_plan(ple_caps, invocation=ple_inv, override=None)
    ple_cfg = ple_tuning.PleConfig(backend="triton")
    ple_payload = ple_prep._compile_query_payload(ple_plan.query)
    ple_cfg_payload = FrozenMapping(ple_cfg.to_dict())

    with PreparationProgramCache().activate():
        with pytest.raises(RuntimeError, match="injected ple compile failure"):
            ple_prep.compile_layer(ple_payload, ple_cfg_payload, 1)
        assert stack == [0]

    # 2. CuTe compile_decode (when cutlass available): restores ambient on error.
    has_cutlass = True
    try:
        from b12x.sequence.gdp_decode import _cute_kernels as gdp_dec_cute
    except ModuleNotFoundError:
        has_cutlass = False

    if has_cutlass:

        def _boom_gdp(_q, _c, _ord):
            assert stack[-1] == 1
            raise RuntimeError("injected gdp decode compile failure")

        monkeypatch.setattr(gdp_dec_cute, "compile_decode_kernels", _boom_gdp)
        gdp_caps = gdp_decode.Caps(
            device=torch.device("cuda", 0),
            max_tokens=4,
            max_seqs=2,
            max_width=2,
            max_state_slots=8,
            heads=4,
            num_householder=3,
            fused_gate=True,
        )
        gdp_plan = gdp_dec_prep.plan(gdp_caps)
        gdp_cfg = gdp_dec_tuning.TUNING.default_config(gdp_plan.query, None)
        gdp_payload = gdp_dec_prep._compile_query_payload(gdp_plan.query)
        gdp_cfg_payload = FrozenMapping(gdp_dec_tuning.TUNING.encode_config(gdp_cfg))

        with PreparationProgramCache().activate():
            with pytest.raises(
                RuntimeError, match="injected gdp decode compile failure"
            ):
                gdp_dec_prep.compile_decode(gdp_payload, gdp_cfg_payload, 1)
            assert stack == [0]

    # 3. CPU-only torch+cpu survival across compile_layer and compile_decode.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def _no_cuda_device(_dev):
        raise RuntimeError("PyTorch was compiled without CUDA support")

    monkeypatch.setattr(torch.cuda, "device", _no_cuda_device)
    for attr in (
        "_request_ids_kernel",
        "_prepare_history_kernel",
        "_gated_u_norm_kernel",
        "_dilated_conv_kernel",
        "_update_state_kernel",
    ):
        monkeypatch.setattr(
            getattr(ple_kernels, attr), "warmup", lambda *_a, _a0=attr, **_kw: _a0
        )

    with PreparationProgramCache().activate():
        assert len(ple_prep.compile_layer(ple_payload, ple_cfg_payload, 0)) == 5
        with pytest.raises(ValueError, match="invalid PLE layer CUDA ordinal"):
            ple_prep.compile_layer(ple_payload, ple_cfg_payload, True)

    if has_cutlass:
        monkeypatch.setattr(
            gdp_dec_cute,
            "compile_decode_kernels",
            lambda _q, _c, _o: {"decode": "ok"},
        )
        with PreparationProgramCache().activate():
            assert gdp_dec_prep.compile_decode(gdp_payload, gdp_cfg_payload, 0) == {
                "decode": "ok"
            }
            with pytest.raises(ValueError, match="invalid GDP decode CUDA ordinal"):
                gdp_dec_prep.compile_decode(gdp_payload, gdp_cfg_payload, True)
