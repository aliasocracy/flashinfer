"""Contract and GB10/SM12x GPU verification for L2::evict_first TMA loads in relative_decode."""

from __future__ import annotations

import ast
import math
import os
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

import pytest
import torch

from ..conftest import require_b12x

_REPO_ROOT = Path(__file__).resolve().parents[4]
_KERNEL_PATH = (
    _REPO_ROOT
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "attention"
    / "relative_decode"
    / "_kernel.py"
)
_PREP_PATH = (
    _REPO_ROOT
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "attention"
    / "relative_decode"
    / "_preparation.py"
)


def test_compile_version_bumped_for_evict_first():
    """Verify relative_decode._preparation bumped _COMPILE_VERSION past 5."""
    tree = ast.parse(_PREP_PATH.read_text(encoding="utf-8"))
    version = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "_COMPILE_VERSION":
                    version = ast.literal_eval(node.value)
    assert isinstance(version, int) and version >= 6


def test_relative_decode_tma_copies_pass_evict_first_cache_policy():
    """Verify RelativeDecodeKernel hoists create_l2_evict_first_policy and passes it to TMA K/V copies."""
    tree = ast.parse(_KERNEL_PATH.read_text(encoding="utf-8"))

    imports_policy = False
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.ImportFrom)
            and node.module == "b12x._lib.intrinsics.memory"
        ):
            if any(
                alias.name == "create_l2_evict_first_policy" for alias in node.names
            ):
                imports_policy = True
    assert imports_policy, (
        "create_l2_evict_first_policy must be imported in relative_decode/_kernel.py"
    )

    tma_copy_atoms: dict[str, bool] = {}
    calls_policy = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if (
                isinstance(node.func, ast.Name)
                and node.func.id == "create_l2_evict_first_policy"
            ):
                calls_policy = True
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "copy"
                and node.args
                and isinstance(node.args[0], ast.Name)
                and node.args[0].id in {"tma_atom_K", "tma_atom_V"}
            ):
                has_policy = any(kw.arg == "cache_policy" for kw in node.keywords)
                tma_copy_atoms[node.args[0].id] = has_policy

    assert calls_policy, (
        "RelativeDecodeKernel producer must create L2::evict_first policy"
    )
    assert tma_copy_atoms == {"tma_atom_K": True, "tma_atom_V": True}


def _extract_cuda_cubins(obj_path: Path, out_dir: Path) -> list[Path]:
    data = obj_path.read_bytes()
    pos = 1
    found: list[Path] = []
    while True:
        idx = data.find(b"\x7fELF", pos)
        if idx < 0:
            break
        if idx + 64 <= len(data):
            e_machine = struct.unpack_from("<H", data, idx + 18)[0]
            if e_machine == 190:  # EM_CUDA
                e_phoff, e_shoff = struct.unpack_from("<QQ", data, idx + 32)
                e_phentsize, e_phnum, e_shentsize, e_shnum = struct.unpack_from(
                    "<HHHH", data, idx + 54
                )
                end = max(
                    e_shoff + e_shentsize * e_shnum,
                    e_phoff + e_phentsize * e_phnum,
                )
                for i in range(e_shnum):
                    sh_type = struct.unpack_from(
                        "<I", data, idx + e_shoff + i * e_shentsize + 4
                    )[0]
                    sh_off, sh_sz = struct.unpack_from(
                        "<QQ", data, idx + e_shoff + i * e_shentsize + 24
                    )
                    if sh_type != 8:  # SHT_NOBITS
                        end = max(end, sh_off + sh_sz)
                cb = out_dir / f"{obj_path.stem}_{len(found)}.cubin"
                cb.write_bytes(data[idx : idx + end])
                found.append(cb)
        pos = idx + 4
    return found


def _reference_relative_decode(
    q: torch.Tensor,
    new_k: torch.Tensor,
    new_v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    starts: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    bias: torch.Tensor,
    gate: torch.Tensor,
    sink: torch.Tensor,
    *,
    is_window: bool,
    page_or_window: int,
    window_left: int,
    page_table: torch.Tensor | None,
    state_rows: torch.Tensor | None,
) -> torch.Tensor:
    """FP64 reference matching RelativeDecodeKernel semantics (FP8 E4M3 K/V + bias + gate/sink)."""
    device = q.device
    num_q_heads, head_dim = q.shape[1], q.shape[2]
    num_kv_heads = new_k.shape[1]
    group = num_q_heads // num_kv_heads
    scale = 1.0 / math.sqrt(head_dim)
    rel_extent = bias.shape[2]

    # Quantize new_k / new_v through FP8 E4M3 identically to the kernel.
    new_k_fp8 = new_k.to(torch.float8_e4m3fn).to(torch.float64)
    new_v_fp8 = new_v.to(torch.float8_e4m3fn).to(torch.float64)
    k_hist_all = k_cache.view(torch.float8_e4m3fn).to(torch.float64)
    v_hist_all = v_cache.view(torch.float8_e4m3fn).to(torch.float64)

    out = torch.empty_like(q, dtype=torch.float64)
    batch = int(starts.shape[0])
    for b in range(batch):
        q0 = int(cu_seqlens_q[b].item())
        q1 = int(cu_seqlens_q[b + 1].item())
        start = int(starts[b].item())
        qo_len = q1 - q0
        if qo_len <= 0:
            continue
        first_key = max(0, start - window_left) if is_window else 0
        total_keys = start + qo_len
        ks = []
        vs = []
        for pos in range(first_key, start):
            if is_window:
                row = int(state_rows[b].item())
                ks.append(k_hist_all[row, pos % page_or_window])
                vs.append(v_hist_all[row, pos % page_or_window])
            else:
                pg = int(page_table[b, pos // page_or_window].item())
                ks.append(k_hist_all[pg, pos % page_or_window])
                vs.append(v_hist_all[pg, pos % page_or_window])
        for tok in range(qo_len):
            ks.append(new_k_fp8[q0 + tok])
            vs.append(new_v_fp8[q0 + tok])
        K = torch.stack(ks, dim=0)  # [L, HKV, D]
        V = torch.stack(vs, dim=0)  # [L, HKV, D]
        key_positions = torch.arange(first_key, total_keys, device=device)

        for tok in range(qo_len):
            pos_q = start + tok
            for h in range(num_q_heads):
                kv_h = h // group
                qv = q[q0 + tok, h].to(torch.float64)
                logits = (K[:, kv_h] @ qv) * scale
                dist = pos_q - key_positions
                valid = dist >= 0
                if is_window:
                    valid = valid & (dist <= window_left)
                in_bias = valid & (dist < rel_extent)
                if in_bias.any():
                    logits[in_bias] += bias[q0 + tok, h, dist[in_bias]].to(
                        torch.float64
                    )
                logits = torch.where(
                    valid,
                    logits,
                    torch.tensor(-float("inf"), dtype=torch.float64, device=device),
                )
                lse = torch.logsumexp(logits, dim=0)
                probs = torch.softmax(logits, dim=0)
                acc = probs @ V[:, kv_h]
                s_val = sink[q0 + tok, h].to(torch.float64)
                sig = torch.sigmoid(lse - s_val)
                g_val = torch.sigmoid(gate[q0 + tok, h].to(torch.float64))
                out[q0 + tok, h] = acc * sig * g_val
    return out.to(torch.bfloat16)


@pytest.mark.parametrize("is_window", [False, True], ids=["paged", "window"])
def test_relative_decode_cubin_emits_non_urz_tma_cache_policy(is_window: bool):
    """Compiled sm_12x cubin must encode a non-URZ L2 cache policy on every UTMALDG.4D."""
    require_b12x()
    from b12x.attention import relative_decode

    if not relative_decode.is_supported():
        pytest.skip("relative_decode is unsupported on this device")
    cuobjdump = shutil.which("cuobjdump")
    if cuobjdump is None:
        pytest.skip("cuobjdump not found in PATH")

    from b12x.attention.relative_decode._preparation import compile_relative_decode
    from b12x.attention.relative_decode._tuning import (
        RelativeDecodeQuery,
        _default_config,
    )

    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    cdir = Path(tempfile.mkdtemp(prefix="b12x_reldec_ef_test_"))
    prev_cache = os.environ.get("B12X_COMPILE_CACHE_DIR")
    try:
        os.environ["B12X_COMPILE_CACHE_DIR"] = str(cdir)
        compile_relative_decode.cache_clear()
        q = RelativeDecodeQuery(
            num_q_heads=12,
            num_kv_heads=2,
            head_dim=128,
            is_window=is_window,
            commit_ring=is_window,
            page_or_window=1024 if is_window else 128,
            window_left=1023 if is_window else -1,
            rel_extent=1024,
            max_batch=1,
            max_q_per_req=1,
            max_total_q=1,
            sm_count=sm_count,
        )
        cfg = _default_config(q)
        compile_relative_decode(
            tuple(sorted(q.__dict__.items())),
            dict(cfg.__dict__),
            0,
        )
        utmaldg_lines: list[str] = []
        for ob in sorted(cdir.rglob("*.o")):
            for cb in _extract_cuda_cubins(ob, cdir):
                sass = subprocess.check_output(
                    [cuobjdump, "--dump-sass", str(cb)], text=True
                )
                for line in sass.splitlines():
                    if "UTMALDG" in line:
                        utmaldg_lines.append(line.strip())
        assert utmaldg_lines, (
            "expected UTMALDG instructions in RelativeDecodeKernel SASS"
        )
        assert all("desc[URZ]" not in line for line in utmaldg_lines), (
            f"found unhinted TMA load(s): {utmaldg_lines}"
        )
    finally:
        if prev_cache is None:
            os.environ.pop("B12X_COMPILE_CACHE_DIR", None)
        else:
            os.environ["B12X_COMPILE_CACHE_DIR"] = prev_cache
        compile_relative_decode.cache_clear()
        shutil.rmtree(cdir, ignore_errors=True)


@pytest.mark.parametrize(
    (
        "name",
        "B",
        "Q",
        "ctx_len",
        "is_window",
        "commit_ring",
        "page_or_window",
        "split_override",
        "sm_limit",
    ),
    [
        ("paged_decode_split", 2, 1, 2048, False, False, 128, None, None),
        ("paged_verify_split", 2, 4, 2048, False, False, 128, None, None),
        ("paged_decode_nosplit", 2, 1, 512, False, False, 128, False, None),
        ("window_decode_ring", 2, 1, 2048, True, True, 1024, None, None),
        ("window_verify_staged", 2, 4, 2048, True, False, 1024, None, None),
        ("paged_decode_40sm", 2, 1, 2048, False, False, 128, None, 40),
    ],
)
def test_relative_decode_evict_first_gpu_parity_and_cudagraph(
    name: str,
    B: int,
    Q: int,
    ctx_len: int,
    is_window: bool,
    commit_ring: bool,
    page_or_window: int,
    split_override: bool | None,
    sm_limit: int | None,
):
    """Numerical parity against FP64 reference and CUDAGraph replay across paged/window/40-SM paths."""
    require_b12x()
    import contextlib
    from b12x._lib.utils.device import limit_active_sm_count
    from b12x.attention import relative_decode
    from b12x.attention.relative_decode._tuning import RelativeDecodeConfig
    from b12x.preparation import PreparationSession, PreparedCall

    if not relative_decode.is_supported():
        pytest.skip("relative_decode is unsupported on this device")
    if (
        sm_limit is not None
        and torch.cuda.get_device_properties(0).multi_processor_count < sm_limit
    ):
        pytest.skip(f"device has fewer than {sm_limit} SMs")
    dev = torch.device("cuda:0")
    torch.manual_seed(42)
    HQ, HKV, D, EXT = 12, 2, 128, 1024
    T = B * Q
    window_left = (page_or_window - 1) if is_window else -1

    ctx = (
        limit_active_sm_count(sm_limit)
        if sm_limit is not None
        else contextlib.nullcontext()
    )
    with ctx:
        caps = relative_decode.Caps(
            device=dev,
            num_q_heads=HQ,
            num_kv_heads=HKV,
            head_dim=D,
            is_window=is_window,
            commit_ring=commit_ring,
            page_or_window=page_or_window,
            window_left=window_left,
            rel_extent=EXT,
            max_batch=B,
            max_q_per_req=Q,
            max_total_q=T,
        )
        override = (
            RelativeDecodeConfig(
                split_kv=False,
                max_splits=1,
                stage_rows=16,
                num_stages=4,
                num_consumer_warps=2,
                min_tiles_per_split=2,
            )
            if split_override is False
            else None
        )
        plan = relative_decode.plan(caps, override=override)

        q = torch.randn(T, HQ, D, dtype=torch.bfloat16, device=dev) * 0.5
        new_k = torch.randn(T, HKV, D, dtype=torch.bfloat16, device=dev) * 0.5
        new_v = torch.randn(T, HKV, D, dtype=torch.bfloat16, device=dev) * 0.5
        starts = torch.full((B,), ctx_len - Q, dtype=torch.int64, device=dev)
        cu_seqlens_q = torch.arange(0, T + 1, Q, dtype=torch.int32, device=dev)
        bias = torch.randn(T, HQ, EXT, dtype=torch.bfloat16, device=dev) * 0.05
        gate = torch.randn(T, HQ, D, dtype=torch.bfloat16, device=dev)
        sink = torch.randn(T, HQ, dtype=torch.bfloat16, device=dev) * 0.1

        if is_window:
            k_raw = (
                (torch.randn(B, page_or_window, HKV, D, device=dev) * 0.5)
                .to(torch.float8_e4m3fn)
                .view(torch.uint8)
            )
            v_raw = (
                (torch.randn(B, page_or_window, HKV, D, device=dev) * 0.5)
                .to(torch.float8_e4m3fn)
                .view(torch.uint8)
            )
            page_table = None
            state_rows = torch.arange(B, dtype=torch.int64, device=dev)
            staged_k = (
                torch.zeros(
                    B, page_or_window + Q, HKV, D, dtype=torch.uint8, device=dev
                )
                if not commit_ring
                else None
            )
            staged_v = (
                torch.zeros(
                    B, page_or_window + Q, HKV, D, dtype=torch.uint8, device=dev
                )
                if not commit_ring
                else None
            )
        else:
            ppr = (ctx_len + page_or_window - 1) // page_or_window + 1
            num_pages = B * ppr
            k_raw = (
                (torch.randn(num_pages, page_or_window, HKV, D, device=dev) * 0.5)
                .to(torch.float8_e4m3fn)
                .view(torch.uint8)
            )
            v_raw = (
                (torch.randn(num_pages, page_or_window, HKV, D, device=dev) * 0.5)
                .to(torch.float8_e4m3fn)
                .view(torch.uint8)
            )
            page_table = torch.arange(num_pages, dtype=torch.int32, device=dev).view(
                B, ppr
            )
            state_rows = None
            staged_k = None
            staged_v = None

        ref = _reference_relative_decode(
            q,
            new_k,
            new_v,
            k_raw,
            v_raw,
            starts,
            cu_seqlens_q,
            bias,
            gate,
            sink,
            is_window=is_window,
            page_or_window=page_or_window,
            window_left=window_left,
            page_table=page_table,
            state_rows=state_rows,
        )

        with PreparationSession(device=dev, autotune=False, cache_dir=None) as session:
            session.prepare(
                (
                    plan.request(
                        name=f"reldec_ef_{name}",
                        prepare_call=lambda s: PreparedCall(run=lambda: None),
                    ),
                )
            )
            scratch = [
                torch.empty(sp.shape, dtype=sp.dtype, device=sp.device)
                for sp in plan.scratch_specs()
            ]
            k_run = k_raw.clone()
            v_run = v_raw.clone()
            out_eager = torch.full(
                (T, HQ, D), float("nan"), dtype=torch.bfloat16, device=dev
            )
            binding = relative_decode.bind(
                plan,
                scratch=scratch,
                q=q,
                new_k=new_k,
                new_v=new_v,
                k_cache=k_run,
                v_cache=v_run,
                staged_k=staged_k,
                staged_v=staged_v,
                starts=starts,
                cu_seqlens_q=cu_seqlens_q,
                bias=bias,
                gate=gate,
                sink=sink,
                gated=out_eager,
                page_table=page_table,
                state_rows=state_rows,
            )
            relative_decode.run(binding)
            torch.cuda.synchronize()
            assert torch.isfinite(out_eager).all()
            torch.testing.assert_close(out_eager, ref, rtol=2e-2, atol=2e-2)

            # CUDAGraph capture + replay parity (pre-filled NaN output buffer)
            k_graph = k_raw.clone()
            v_graph = v_raw.clone()
            out_graph = torch.full(
                (T, HQ, D), float("nan"), dtype=torch.bfloat16, device=dev
            )
            bind_graph = relative_decode.bind(
                plan,
                scratch=scratch,
                q=q,
                new_k=new_k,
                new_v=new_v,
                k_cache=k_graph,
                v_cache=v_graph,
                staged_k=staged_k.clone() if staged_k is not None else None,
                staged_v=staged_v.clone() if staged_v is not None else None,
                starts=starts,
                cu_seqlens_q=cu_seqlens_q,
                bias=bias,
                gate=gate,
                sink=sink,
                gated=out_graph,
                page_table=page_table,
                state_rows=state_rows,
            )
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                relative_decode.run(bind_graph)
            out_graph.fill_(float("nan"))
            k_graph.copy_(k_raw)
            v_graph.copy_(v_raw)
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(out_graph, out_eager)
