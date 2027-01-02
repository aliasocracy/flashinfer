"""CPU unit tests for multi-GPU CUDA device scoping in attention plan materialization."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch

from b12x._lib.program_cache import PreparationProgramCache
from b12x.attention import isoindex
from b12x.attention.isoindex import _preparation as iso_prep, _tuning as iso_tuning
from b12x.attention.paged import _preparation as paged_prep, _tuning as paged_tuning
from b12x.attention.paged._scratch import B12XPagedAttentionScratchCaps
from b12x.attention.sparse_mla import strided as strided_mod
from b12x.preparation import DetectedDevice, DeviceIdentity, FrozenMapping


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


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_paged_compile_and_materialize_scope_cuda_device(
    monkeypatch, ambient: int, target: int
) -> None:
    """paged.make_plan.materialize and compile_paged scope CUDA device and validate ordinals."""
    stack = _install_fake_cuda_device_tracker(monkeypatch, ambient=ambient)
    events: list[tuple[str, int]] = []

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(multi_processor_count=170),
    )
    monkeypatch.setattr(
        paged_prep,
        "detect_device",
        lambda _dev: DetectedDevice(target, _SM120),
    )
    monkeypatch.setattr(
        paged_prep,
        "make_compile_bindings",
        lambda *_a, **_kw: (
            events.append(("make_bindings", stack[-1])) or {"default": "b"}
        ),
    )
    monkeypatch.setattr(
        paged_prep,
        "compile_paged_launchers",
        lambda _b, **_kw: (
            events.append(("compile_launchers", stack[-1]))
            or SimpleNamespace(metadata={})
        ),
    )
    monkeypatch.setattr(
        paged_prep,
        "load_programs",
        lambda progs: (events.append(("load", stack[-1])) or progs),
    )
    monkeypatch.setattr(
        paged_prep,
        "plan_paged_attention_scratch",
        lambda caps: (
            events.append(("plan_scratch", stack[-1])) or SimpleNamespace(caps=caps)
        ),
    )
    monkeypatch.setattr(
        paged_prep,
        "_install_graph_replay_state",
        lambda *_a, **_kw: events.append(("install_replay", stack[-1])),
    )

    target_dev = torch.device("cuda", target)
    caps = B12XPagedAttentionScratchCaps(
        device=target_dev,
        mode="decode",
        dtype=torch.bfloat16,
        kv_dtype=torch.bfloat16,
        num_q_heads=16,
        num_kv_heads=2,
        head_dim_qk=128,
        head_dim_vo=128,
        page_size=64,
        max_batch=2,
        max_total_q=2,
        max_page_table_width=4,
        max_work_items=4,
        max_partial_rows=4,
        num_cache_pages=8,
    )
    inv = paged_prep.invocation_from_tensors(
        caps,
        q=torch.empty((2, 16, 128), dtype=torch.bfloat16),
        k_cache=torch.empty((8, 64, 2, 128), dtype=torch.bfloat16),
        v_cache=torch.empty((8, 64, 2, 128), dtype=torch.bfloat16),
        output=torch.empty((2, 16, 128), dtype=torch.bfloat16),
        page_table=torch.empty((2, 4), dtype=torch.int32),
        cache_seqlens=torch.empty((2,), dtype=torch.int32),
        cu_seqlens_q=torch.empty((3,), dtype=torch.int32),
    )
    plan = paged_prep.plan(caps, invocation=inv)
    cfg = paged_tuning.TUNING.default_config(plan.query, _SM120)
    selection = SimpleNamespace(config=cfg)

    with PreparationProgramCache().activate():
        with pytest.raises(RuntimeError, match="requires a CUDA device"):
            plan._materialize(selection, SimpleNamespace(ordinal=None, identity=_SM120))
        for bad_ordinal in (True, False, 0.0, 1.0, -1, "cuda:0", "cpu"):
            with pytest.raises(
                ValueError, match="invalid paged attention CUDA ordinal"
            ):
                plan._materialize(
                    selection, SimpleNamespace(ordinal=bad_ordinal, identity=_SM120)
                )
        with pytest.raises(ValueError, match="does not match plan device"):
            plan._materialize(selection, DetectedDevice(1 - target, _SM120))
        assert events == []

        state = plan._materialize(selection, DetectedDevice(target, _SM120))
        assert isinstance(state, paged_prep._PagedState)
        assert stack == [ambient]
        assert events == [
            ("make_bindings", target),
            ("compile_launchers", target),
            ("load", target),
            ("plan_scratch", target),
            ("install_replay", target),
        ]

        # Warm compile_paged cache still rejects bool/float/negative/non-int ordinals.
        payload = paged_prep._caps_payload(caps)
        cfg_payload = paged_tuning.TUNING.config_payload(
            paged_prep._compile_config(caps, plan.query, cfg)
        )
        inv = plan.invocation
        id_payload = asdict(_SM120)
        for bad_ordinal in (True, False, 0.0, 1.0, -1, "cuda:0", "cpu", None):
            with pytest.raises(
                ValueError, match="invalid paged attention CUDA ordinal"
            ):
                paged_prep.compile_paged(
                    payload, cfg_payload, inv, bad_ordinal, id_payload
                )
        assert stack == [ambient]

    # Non-CUDA and string CUDA plan devices are validated fail-closed in materialize.
    cpu_caps = B12XPagedAttentionScratchCaps(
        device="cpu",
        mode="decode",
        dtype=torch.bfloat16,
        kv_dtype=torch.bfloat16,
        num_q_heads=16,
        num_kv_heads=2,
        head_dim_qk=128,
        head_dim_vo=128,
        page_size=64,
        max_batch=2,
        max_total_q=2,
        max_page_table_width=4,
        max_work_items=4,
        max_partial_rows=4,
        num_cache_pages=8,
    )
    cpu_plan = paged_prep.plan(cpu_caps, invocation=inv)
    with pytest.raises(ValueError, match="paged attention requires a CUDA plan device"):
        cpu_plan._materialize(selection, DetectedDevice(target, _SM120))

    str_caps = B12XPagedAttentionScratchCaps(
        device=f"cuda:{target}",
        mode="decode",
        dtype=torch.bfloat16,
        kv_dtype=torch.bfloat16,
        num_q_heads=16,
        num_kv_heads=2,
        head_dim_qk=128,
        head_dim_vo=128,
        page_size=64,
        max_batch=2,
        max_total_q=2,
        max_page_table_width=4,
        max_work_items=4,
        max_partial_rows=4,
        num_cache_pages=8,
    )
    str_plan = paged_prep.plan(str_caps, invocation=inv)
    with pytest.raises(ValueError, match="does not match plan device"):
        str_plan._materialize(selection, DetectedDevice(1 - target, _SM120))
    assert stack == [ambient]


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_strided_sparse_mla_compile_and_materialize_scope_cuda_device(
    monkeypatch, ambient: int, target: int
) -> None:
    """strided.plan.materialize and compile_strided_sparse_mla scope CUDA device and validate ordinals."""
    stack = _install_fake_cuda_device_tracker(monkeypatch, ambient=ambient)
    events: list[tuple[str, int]] = []

    from b12x.attention._shared import static_fp8_quant
    from b12x.attention.dense_mla import _kernel as dense_kernel
    from b12x.attention.dense_mla import _scratch as dense_scratch
    from b12x.attention.sparse_mla import _paged_index_remap

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(shared_memory_per_block_optin=101_376),
    )
    monkeypatch.setattr(dense_scratch, "get_active_sm_count", lambda _dev: 128)
    monkeypatch.setattr(
        dense_kernel,
        "_compile_entries",
        lambda _b: (events.append(("compile_dense", stack[-1])) or ("fwd", "mrg")),
    )
    monkeypatch.setattr(
        static_fp8_quant,
        "compile",
        lambda **_kw: events.append(("compile_quant", stack[-1])),
    )
    monkeypatch.setattr(
        static_fp8_quant,
        "resolve_static_fp8_quant_launcher",
        lambda **_kw: SimpleNamespace(compiled="qnt"),
    )
    monkeypatch.setattr(
        _paged_index_remap,
        "_compile",
        lambda **_kw: (events.append(("compile_remap", stack[-1])) or "rmp"),
    )
    monkeypatch.setattr(
        _paged_index_remap,
        "_resolve_launcher",
        lambda **_kw: SimpleNamespace(compiled="rmp"),
    )
    monkeypatch.setattr(
        strided_mod,
        "load_programs",
        lambda progs: (events.append(("load", stack[-1])) or progs),
    )

    target_dev = torch.device("cuda", target)
    caps = strided_mod.Caps(
        device=target_dev,
        num_q_heads=16,
        tp_size=8,
        max_q_rows=2,
        num_cache_blocks=8,
    )
    plan = strided_mod.plan(caps)
    selection = SimpleNamespace(config=None)

    with PreparationProgramCache().activate():
        # ordinal=None stays allowed and returns an uncompiled lazy state.
        lazy = plan._materialize(selection, SimpleNamespace(ordinal=None))
        assert isinstance(lazy, strided_mod._StridedState)
        assert lazy._compiled is None
        assert events == []

        for bad_ordinal in (True, False, 0.0, 1.0, -1, "cuda:0", "cpu"):
            with pytest.raises(
                ValueError, match="invalid strided sparse MLA CUDA ordinal"
            ):
                plan._materialize(selection, SimpleNamespace(ordinal=bad_ordinal))
        assert events == []

        state = plan._materialize(selection, DetectedDevice(target, _SM120))
        assert isinstance(state, strided_mod._StridedState)
        assert stack == [ambient]
        assert events[-1] == ("load", target)
        assert all(dev == target for _, dev in events)
        assert len(events) >= 4

        compile_caps = strided_mod._compile_caps(caps)
        for bad_ordinal in (True, False, 0.0, 1.0, -1, "cuda:0", "cpu", None):
            with pytest.raises(
                ValueError, match="invalid strided sparse MLA CUDA ordinal"
            ):
                strided_mod.compile_strided_sparse_mla(compile_caps, bad_ordinal)
        assert stack == [ambient]


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_isoindex_compile_and_materialize_scope_cuda_device(
    monkeypatch, ambient: int, target: int
) -> None:
    """isoindex.make_plan.materialize and compile_* scope CUDA device and validate ordinals."""
    pytest.importorskip("cutlass")
    stack = _install_fake_cuda_device_tracker(monkeypatch, ambient=ambient)
    events: list[tuple[str, int]] = []

    monkeypatch.setattr(
        "b12x._lib.utils.device.current_cuda_stream",
        lambda: 3000 + stack[-1],
    )
    monkeypatch.setattr(
        iso_prep,
        "b12x_compile",
        lambda _k, *_a, compile_spec=None, **_kw: (
            events.append(("compile:" + compile_spec.kernel_id, stack[-1]))
            or SimpleNamespace(kernel_id=compile_spec.kernel_id)
        ),
    )
    monkeypatch.setattr(
        iso_prep,
        "load_programs",
        lambda progs: (events.append(("load", stack[-1])) or progs),
    )
    monkeypatch.setattr(iso_prep, "attach_programs", lambda obj, *_a: obj)

    class _FakeConst:
        def __init__(self, shape, dtype, dev):
            self.shape = shape
            self.dtype = dtype
            self.device = dev

        def copy_(self, _src):
            events.append(("copy", stack[-1]))
            return self

        def zero_(self):
            events.append(("zero", stack[-1]))
            return self

    monkeypatch.setattr(
        iso_prep,
        "allocate_constant",
        lambda shape, *, dtype, device: (
            events.append(("alloc_const", stack[-1]))
            or _FakeConst(shape, dtype, device)
        ),
    )

    target_dev = torch.device("cuda", target)
    caps = isoindex.Caps(
        device=target_dev,
        variant="qsa",
        num_index_heads=4,
        group_size=4,
        budget_groups=512,
        lsb_bits=2,
        max_batch=4,
        max_groups=512,
        include_pack=True,
    )
    plan = iso_prep.make_plan(caps)
    cfg = iso_tuning.TUNING.default_config(plan.query, _SM120)
    selection = SimpleNamespace(config=cfg)

    with PreparationProgramCache().activate():
        with pytest.raises(RuntimeError, match="requires a CUDA device"):
            plan._materialize(selection, SimpleNamespace(ordinal=None))
        for bad_ordinal in (True, False, 0.0, 1.0, -1, "cuda:0", "cpu"):
            with pytest.raises(ValueError, match="invalid isoindex CUDA ordinal"):
                plan._materialize(selection, SimpleNamespace(ordinal=bad_ordinal))
        with pytest.raises(ValueError, match="does not match plan device"):
            plan._materialize(selection, DetectedDevice(1 - target, _SM120))
        assert events == []

        state = plan._materialize(selection, DetectedDevice(target, _SM120))
        assert isinstance(state, iso_prep.PreparedIsoIndex)
        assert state.device == target_dev
        assert stack == [ambient]
        assert all(dev == target for _, dev in events)
        assert any(tag == "load" for tag, _ in events)
        assert any(tag == "alloc_const" for tag, _ in events)

        # Warm compile_isoindex_select and compile_isoindex_pack caches reject bad ordinals.
        sel_q = FrozenMapping(
            iso_tuning.TUNING.encode_query(
                iso_tuning.IsoIndexQuery(
                    **{
                        **iso_tuning.TUNING.encode_query(plan.query),
                        "max_batch": 4,
                        "max_groups": 1,
                        "include_pack": False,
                        "autotune_effort": "default",
                    }
                )
            )
        )
        sel_cfg = FrozenMapping(
            iso_tuning.IsoIndexConfig(
                pass1_quad=cfg.pass1_quad,
                filter_vec4=cfg.filter_vec4,
                refine_cache_nc=cfg.refine_cache_nc,
            ).to_dict()
        )
        for bad_ordinal in (True, False, 0.0, 1.0, -1, "cuda:0", "cpu", None):
            with pytest.raises(ValueError, match="invalid isoindex CUDA ordinal"):
                iso_prep.compile_isoindex_select(sel_q, sel_cfg, bad_ordinal)
            with pytest.raises(ValueError, match="invalid isoindex CUDA ordinal"):
                iso_prep.compile_isoindex_pack(2, bad_ordinal)
        assert stack == [ambient]
