"""Delta-prefill programs are keyed without the state pool's slot count.

The slot count sizes the caller's pool and differs between starts whenever
the available memory differs. No kernel of the family consumes it, so two
declarations that differ only in ``max_state_slots`` plan the same program
keys for every configuration and a cached start recompiles nothing.
The planning runs in a subprocess because the offline compile target shims
the process-global CUDA runtime the way a compiler worker does.
"""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

pytest.importorskip("cutlass")

PROBE = """
import json, os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import multiprocessing
from dataclasses import replace

from b12x._lib import compile_pool
ORDINAL = {ordinal}
compile_pool._initialize_worker(
    ORDINAL, (12, 0), "synthetic-uuid", "synthetic SM120", 148, 232448, 232448,
    multiprocessing.get_context("spawn").Array("q", (0, 0)),
)
from b12x._lib.compile_pool import CompileJob, describe_compilation
from b12x.preparation import DeviceIdentity

IDENTITY = DeviceIdentity("nvidia", (12, 0), 148, "synthetic SM120")
COMPONENT = {component!r}
if COMPONENT == "gdn_prefill":
    from b12x.sequence.gdn_prefill._tuning import TUNING, GdnPrefillQuery as Query, tiles_capacity
    query = Query(
        key_heads=8, value_heads=24, head_dim=128, model_dtype="bfloat16", state_dtype="float32",
        qk_l2norm=True, checkpoint_export=True, max_tokens=1024, max_seqs=4, max_state_slots=7,
        null_state_index=0, dt_bias_dtype="bfloat16",
        intermediate_dtype={intermediate_dtype!r},
    )
else:
    from b12x.sequence.kda_prefill._tuning import TUNING, KdaPrefillQuery as Query
    query = Query(
        heads=6, head_dim=128, model_dtype="bfloat16", state_dtype="float32", qk_l2norm=True,
        checkpoint_export=True, max_tokens=1024, max_seqs=4, max_state_slots=7, null_state_index=0,
    )
default = TUNING.default_config(query, IDENTITY)
configs = {{
    "default": default,
    "w8_default": replace(default, window_tiles=8),
    "v32_k2_s2": replace(default, v_split=32, k_split=2, stages=2),
    "w8_s2": replace(default, window_tiles=8, stages=2),
}}
if COMPONENT == "gdn_prefill" and query.intermediate_dtype == "float32":
    configs = {{"default": default}}
elif COMPONENT == "gdn_prefill":
    segments = (query.max_tokens + 255) // 256 + query.max_seqs
    configs["chunk_parallel"] = replace(
        default, algorithm="chunk_parallel", segment_tokens=256, stages=2,
        window_tiles=tiles_capacity(query.max_tokens, segments),
    )


def programs(declared, config):
    TUNING.validate_config(declared, config, IDENTITY)
    job = CompileJob.create(
        "b12x.sequence._shared.delta_prefill.preparation:compile_prefill",
        COMPONENT, declared.to_dict(), TUNING.encode_config(config), ORDINAL,
    )
    return sorted([p.dialect, p.name, p.key] for p in describe_compilation(job).programs)


report = {{}}
for label, config in configs.items():
    report[label] = {{
        str(slots): programs(replace(query, max_state_slots=slots), config)
        for slots in (7, 26_130)
    }}
print(json.dumps(report))
"""


def _plan_programs(
    component: str, ordinal: int = 0, intermediate_dtype: str = "bfloat16"
) -> dict:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            PROBE.format(
                component=component,
                ordinal=ordinal,
                intermediate_dtype=intermediate_dtype,
            ),
        ],
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert proc.returncode == 0, (
        f"probe failed\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize(
    "component,intermediate_dtype",
    [
        ("gdn_prefill", "bfloat16"),
        ("kda_prefill", "bfloat16"),
        ("gdn_prefill", "float32"),
    ],
)
def test_program_keys_ignore_device_ordinals(component, intermediate_dtype):
    first = _plan_programs(component, 0, intermediate_dtype)
    second = _plan_programs(component, 1, intermediate_dtype)
    assert first and all(
        programs for by_slots in first.values() for programs in by_slots.values()
    )
    assert first == second


@pytest.mark.parametrize("component", ("gdn_prefill", "kda_prefill"))
def test_program_keys_ignore_the_state_slot_count(component):
    report = _plan_programs(component)
    assert len(report) >= 3
    for label, by_slots in report.items():
        small, large = by_slots["7"], by_slots["26130"]
        assert small, label
        assert small == large, (label, small, large)
        assert {name for _, name, _ in small} >= {
            "sequence.delta_prefill.prologue",
            "sequence.delta_prefill.prepare",
            "sequence.delta_prefill.recurrence",
        }


def test_kda_prefill_selection_key_ignores_the_state_slot_count():
    from dataclasses import replace

    from b12x.preparation import DeviceIdentity
    from b12x.sequence.kda_prefill._tuning import TUNING, KdaPrefillQuery

    identity = DeviceIdentity("nvidia", (12, 0), 148, "synthetic SM120")
    query = KdaPrefillQuery(
        heads=6,
        head_dim=128,
        model_dtype="bfloat16",
        state_dtype="float32",
        qk_l2norm=True,
        checkpoint_export=True,
        max_tokens=64,
        max_seqs=2,
        max_state_slots=7,
        null_state_index=0,
    )

    def encoded(declared):
        return TUNING.configure(declared, device=identity, override=None).encoded_query

    assert encoded(query) == encoded(replace(query, max_state_slots=26_130))
    assert "max_state_slots" not in TUNING.query_fields
    assert query.to_dict()["max_state_slots"] == 7


@pytest.mark.parametrize("component", ("gdn_prefill", "kda_prefill"))
def test_program_keys_ignore_window_tiles(component):
    report = _plan_programs(component)
    assert report["default"]["7"] == report["w8_default"]["7"]


def test_kda_segment_program_keys_ignore_window_tiles():
    probe = """
import json, os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import multiprocessing
from dataclasses import replace

from b12x._lib import compile_pool
compile_pool._initialize_worker(
    0, (12, 1), "synthetic-uuid", "synthetic SM121", 48, 101376, 101376,
    multiprocessing.get_context("spawn").Array("q", (0, 0)),
)
from b12x._lib.compile_pool import CompileJob, describe_compilation
from b12x.preparation import DeviceIdentity, FrozenMapping
from b12x.sequence.kda_prefill._segment import SEGMENT_TUNING
from b12x.sequence.kda_prefill._tuning import KdaPrefillQuery, tiles_capacity

identity = DeviceIdentity("nvidia", (12, 1), 48, "synthetic SM121")
query = KdaPrefillQuery(
    heads=6, head_dim=128, model_dtype="bfloat16", state_dtype="float32",
    qk_l2norm=True, checkpoint_export=True, max_tokens=2048, max_seqs=4,
    max_state_slots=2 + 4 * 4, null_state_index=0,
)
default = SEGMENT_TUNING.default_config(query, identity)
full_w = tiles_capacity(query.max_tokens, query.max_seqs)
results = {}
for wt in (32, 64, full_w):
    cfg = replace(default, window_tiles=wt)
    SEGMENT_TUNING.validate_config(query, cfg, identity)
    job = CompileJob.create(
        "b12x.sequence.kda_prefill._segment:compile_segment",
        FrozenMapping(query.to_dict()),
        FrozenMapping(SEGMENT_TUNING.encode_config(cfg)),
        0,
    )
    results[str(wt)] = sorted([p.dialect, p.name, p.key] for p in describe_compilation(job).programs)
print(json.dumps(results))
"""
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert proc.returncode == 0, (
        f"probe failed\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    report = json.loads(proc.stdout.strip().splitlines()[-1])
    keys = list(report.values())
    assert len(keys) == 3 and keys[0]
    assert keys[0] == keys[1] == keys[2]


def test_window_tiles_is_runtime_and_deduplicates_compile_jobs():
    from b12x.preparation import DetectedDevice, DeviceIdentity, ParameterBinding
    from b12x.sequence import gdn_prefill, kda_prefill
    from b12x.sequence._shared.delta_prefill.workspace import recurrence_shared_bytes
    from b12x.sequence.gdn_prefill._tuning import TUNING as GDN_TUNING
    from b12x.sequence.kda_prefill._segment import SEGMENT_TUNING, segment_plan
    from b12x.sequence.kda_prefill._tuning import TUNING as KDA_TUNING

    identity = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    detected = DetectedDevice(0, identity, l2_cache_size=24 << 20)

    for contract in (GDN_TUNING, KDA_TUNING, SEGMENT_TUNING):
        knob = next(k for k in contract.knobs if k.name == "window_tiles")
        assert knob.binding is ParameterBinding.RUNTIME, contract.component_id

    # Shared memory caps s_band at _BAND_CACHE_ENTRIES, so
    # recurrence_shared_bytes is invariant to window_tiles.
    assert recurrence_shared_bytes(64, 1, 3, 16) == recurrence_shared_bytes(
        64, 1, 3, 1024
    )

    # 1. GDN sequential BF16: all window_tiles rungs for one compile tuple emit 1 CompileJob.
    gdn_caps = gdn_prefill.Caps(
        device="cuda:0",
        max_tokens=4096,
        max_seqs=4,
        max_state_slots=16,
        key_heads=8,
        value_heads=16,
        null_state_index=0,
    )
    gdn_plan = gdn_prefill.plan(gdn_caps)
    gdn_space = GDN_TUNING.parameter_space(gdn_plan.query, identity)
    gdn_by_compile: dict[object, tuple[set[int], list[object]]] = {}
    for assignment, cfg in GDN_TUNING.choices(gdn_plan.query, identity):
        if cfg.algorithm != "sequential":
            continue
        ck = gdn_space.compile_assignment(assignment)
        windows, jobs = gdn_by_compile.setdefault(ck, (set(), []))
        windows.add(cfg.window_tiles)
        jobs.append(gdn_plan._compile_jobs(cfg, detected))
    assert gdn_by_compile
    assert any(len(windows) >= 3 for windows, _ in gdn_by_compile.values())
    assert all(
        all(job == jobs[0] for job in jobs) for _, jobs in gdn_by_compile.values()
    )

    # 2. KDA sequential: all window_tiles rungs for one compile tuple emit 1 CompileJob.
    kda_caps = kda_prefill.Caps(
        device="cuda:0",
        max_tokens=4096,
        max_seqs=4,
        max_state_slots=16,
        heads=16,
        null_state_index=0,
    )
    kda_plan = kda_prefill.plan(kda_caps)
    kda_space = KDA_TUNING.parameter_space(kda_plan.query, identity)
    kda_by_compile: dict[object, tuple[set[int], list[object]]] = {}
    for assignment, cfg in KDA_TUNING.choices(kda_plan.query, identity):
        ck = kda_space.compile_assignment(assignment)
        windows, jobs = kda_by_compile.setdefault(ck, (set(), []))
        windows.add(cfg.window_tiles)
        jobs.append(kda_plan._compile_jobs(cfg, detected))
    assert kda_by_compile
    assert any(len(windows) >= 3 for windows, _ in kda_by_compile.values())
    assert all(
        all(job == jobs[0] for job in jobs) for _, jobs in kda_by_compile.values()
    )

    # 3. KDA segment: all window_tiles rungs for one compile tuple emit 1 CompileJob.
    seg_caps = kda_prefill.Caps(
        device="cuda:0",
        max_tokens=4096,
        max_seqs=4,
        max_state_slots=2 + 4 * 4,
        heads=16,
        null_state_index=0,
    )
    seg_plan = segment_plan(seg_caps, invocation={})
    seg_space = SEGMENT_TUNING.parameter_space(seg_plan.query, identity)
    seg_by_compile: dict[object, tuple[set[int], list[object]]] = {}
    for assignment, cfg in SEGMENT_TUNING.choices(seg_plan.query, identity):
        ck = seg_space.compile_assignment(assignment)
        windows, jobs = seg_by_compile.setdefault(ck, (set(), []))
        windows.add(cfg.window_tiles)
        jobs.append(seg_plan._compile_jobs(cfg, detected))
    assert seg_by_compile
    assert any(len(windows) >= 3 for windows, _ in seg_by_compile.values())
    assert all(
        all(job == jobs[0] for job in jobs) for _, jobs in seg_by_compile.values()
    )


def test_delta_prefill_reused_launch_uses_active_window_tiles_and_guards(monkeypatch):
    from types import SimpleNamespace

    import torch

    from b12x.sequence._shared.delta_prefill import _cute_kernels as dk

    prep_backup = dict(dk._PREPARE_CACHE)
    rec_backup = dict(dk._RECURRENCE_CACHE)
    pro_backup = dict(dk._PROLOGUE_CACHE)
    dk._PREPARE_CACHE.clear()
    dk._RECURRENCE_CACHE.clear()
    dk._PROLOGUE_CACHE.clear()
    captured: list[tuple[str, tuple[object, ...]]] = []
    try:
        monkeypatch.setattr(
            dk, "raise_if_kernel_resolution_frozen", lambda *a, **kw: None
        )
        monkeypatch.setattr(dk, "_PrologueKernel", lambda **kw: object())
        monkeypatch.setattr(dk, "_PrepareKernel", lambda **kw: object())
        monkeypatch.setattr(dk, "_RecurrenceKernel", lambda **kw: object())

        def _fake_compile(kernel, *args, **kwargs):
            spec_name = kwargs["compile_spec"].kernel_id
            return lambda *launch_args: captured.append((spec_name, launch_args))

        monkeypatch.setattr(dk, "b12x_compile", _fake_compile)
        monkeypatch.setattr(dk, "attach_programs", lambda *a, **kw: None)
        monkeypatch.setattr(dk, "current_cuda_stream", lambda: None)
        monkeypatch.setattr(dk, "_fake_pointer", lambda *a, **kw: None)
        monkeypatch.setattr(dk, "_pointer", lambda *a, **kw: None)

        caps = SimpleNamespace(
            is_gdn=True,
            heads=4,
            key_heads=4,
            max_seqs=4,
            qk_l2norm=True,
            tiles_capacity=16,
            checkpoint_export=False,
            null_state_index=0,
        )

        def _make_binding(
            *,
            window_tiles: int,
            max_windows: int,
            recurrence_rows: int,
            q_rows: int = 256,
            v_rows: int = 256,
            out_rows: int = 256,
        ):
            state = SimpleNamespace(
                caps=caps,
                window_tiles=window_tiles,
                max_windows=max_windows,
                recurrence_rows=recurrence_rows,
                workspace_windows=1 if max_windows == 1 else 2,
                v_split=64,
                k_split=1,
                stages=2,
                max_sequence_tiles=0,
            )
            t_i32 = torch.zeros((4,), dtype=torch.int32)
            t_f32 = torch.zeros((4,), dtype=torch.float32)
            return SimpleNamespace(
                _state=state,
                token_capacity=256,
                seq_capacity=4,
                q=torch.zeros((q_rows, 4, 128), dtype=torch.bfloat16),
                k=torch.zeros((q_rows, 4, 128), dtype=torch.bfloat16),
                v=torch.zeros((v_rows, 4, 128), dtype=torch.bfloat16),
                raw_g=torch.zeros((256, 4), dtype=torch.bfloat16),
                raw_beta=torch.zeros((256, 4), dtype=torch.bfloat16),
                A_log=t_f32,
                dt_bias=t_f32,
                cu_seqlens=t_i32,
                band_base=t_i32,
                sorted_seq=t_i32,
                rank_of=t_i32,
                window_table=t_i32,
                pos_seq=t_i32,
                pos_local=t_i32,
                initial_state_indices=t_i32,
                final_state_indices=torch.zeros((4, 1), dtype=torch.int32),
                checkpoint_state_indices=t_i32,
                checkpoint_offsets=t_i32,
                num_seqs=t_i32,
                ready_flags=t_i32,
                ws=torch.zeros((64,), dtype=torch.uint8),
                recurrent_state=torch.zeros((4, 4, 128, 128), dtype=torch.float32),
                output=torch.zeros((out_rows, 4, 128), dtype=torch.bfloat16),
            )

        b_small = _make_binding(window_tiles=2, max_windows=8, recurrence_rows=2)
        b_wide = _make_binding(
            window_tiles=4,
            max_windows=4,
            recurrence_rows=4,
            q_rows=96,
            v_rows=96,
            out_rows=96,
        )
        # Compile with window_tiles=2, reuse with window_tiles=4 (no cache miss).
        pro_key, pro = dk._compile_prologue(b_small)
        prep_key, prep = dk._compile_prepare(b_small, ring_qkv=True)
        rec_key, rec = dk._compile_recurrence(b_small, ring_qkv=True, ring_out=True)
        assert dk._prologue_key(b_wide) == pro_key
        assert dk._prepare_key(b_wide) == prep_key[:-1]
        assert dk._recurrence_key(b_wide) == rec_key[:-3]

        # Ring buffer of 96 rows is enough for window_tiles=2 (64 rows) but too
        # small for active window_tiles=4 (2 * 4 * 16 = 128 rows).
        with pytest.raises(ValueError, match="prepare requires q/k rows >= 128"):
            prep(b_wide, 1.0, 1.0, 1e-6, 0)
        with pytest.raises(ValueError, match="recurrence requires v rows >= 128"):
            rec(b_wide, 0)

        # Oversized runtime grid.y must be rejected on active launch.
        b_bad_wt = _make_binding(window_tiles=65536, max_windows=1, recurrence_rows=4)
        with pytest.raises(ValueError, match="1 <= window_tiles <= 65535"):
            prep(b_bad_wt, 1.0, 1.0, 1e-6, 0)
        b_bad_rows = _make_binding(window_tiles=4, max_windows=4, recurrence_rows=65536)
        with pytest.raises(ValueError, match="1 <= rows <= 65535"):
            rec(b_bad_rows, 0)

        # Valid wider active binding forwards active runtime arguments.
        b_wide_ok = _make_binding(
            window_tiles=4,
            max_windows=4,
            recurrence_rows=4,
            q_rows=128,
            v_rows=128,
            out_rows=128,
        )
        pro(b_wide_ok)
        prep(b_wide_ok, 1.0, 1.0, 1e-6, 1)
        rec(b_wide_ok, 1)
        assert captured[0][0] == "sequence.delta_prefill.prologue"
        assert captured[0][1][-4:-1] == (4, 4, 2 * 4 * 4)
        assert captured[1][0] == "sequence.delta_prefill.prepare"
        assert captured[1][1][-3:-1] == (1, 4)
        assert captured[2][0] == "sequence.delta_prefill.recurrence"
        assert captured[2][1][-5:-1] == (1, 4, 4, 4)
    finally:
        dk._PROLOGUE_CACHE.clear()
        dk._PROLOGUE_CACHE.update(pro_backup)
        dk._PREPARE_CACHE.clear()
        dk._PREPARE_CACHE.update(prep_backup)
        dk._RECURRENCE_CACHE.clear()
        dk._RECURRENCE_CACHE.update(rec_backup)


def test_recurrence_all_bands_cached_boundary():
    """Exact 256-band kernels fit entirely in s_band; 257+ enable global fallback."""
    import cutlass
    from b12x.sequence._shared.delta_prefill import _cute_kernels as dk

    def _make(tiles_capacity: int, max_sequence_tiles: int = 0):
        return dk._RecurrenceKernel(
            heads=4,
            tiles_capacity=tiles_capacity,
            v_split=64,
            k_split=1,
            stages=2,
            checkpoint_export=False,
            null_state_index=0,
            index_type=cutlass.Int32,
            max_sequence_tiles=max_sequence_tiles,
            is_gdn=True,
        )

    assert _make(256).all_bands_cached is True
    assert _make(256).band_cache_entries == 256
    assert _make(512, max_sequence_tiles=256).all_bands_cached is True
    assert _make(512, max_sequence_tiles=256).band_cache_entries == 256
    assert _make(257).all_bands_cached is False
    assert _make(257).band_cache_entries == 256
