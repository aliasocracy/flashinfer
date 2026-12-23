"""Contract, SASS, and SM12x GPU verification for L2::evict_first B loads in mxfp8_bmm."""

from __future__ import annotations

import ast
import contextlib
import re
import subprocess
from pathlib import Path

import pytest
import torch

from ..conftest import require_b12x
from ..test_sm120_decode_pdl import _extract_em_cuda_cubins, _find_cuobjdump

_REPO_ROOT = Path(__file__).resolve().parents[4]
_BMM_PATH = (
    _REPO_ROOT
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "gemm"
    / "_shared"
    / "mxfp8_bmm.py"
)


def _find_class(tree: ast.AST, name: str) -> ast.ClassDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    raise AssertionError(f"class {name} not found")


def _find_method(cls: ast.ClassDef, name: str) -> ast.FunctionDef:
    for node in cls.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"method {cls.name}.{name} not found")


def _call_names(node: ast.AST) -> list[str]:
    names: list[str] = []
    for n in ast.walk(node):
        if isinstance(n, ast.Call):
            if isinstance(n.func, ast.Name):
                names.append(n.func.id)
            elif isinstance(n.func, ast.Attribute):
                names.append(n.func.attr)
    return names


def test_mxfp8_bmm_kernel_versions_bumped():
    """Verify _KERNEL_VERSION and _MLA_QUERY_KERNEL_VERSION were bumped for evict-first."""
    tree = ast.parse(_BMM_PATH.read_text(encoding="utf-8"))
    versions: dict[str, int] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id in {
                    "_KERNEL_VERSION",
                    "_MLA_QUERY_KERNEL_VERSION",
                }:
                    versions[tgt.id] = ast.literal_eval(node.value)
    assert versions.get("_KERNEL_VERSION", 0) >= 4
    assert versions.get("_MLA_QUERY_KERNEL_VERSION", 0) >= 3


def test_mxfp8_bmm_evict_first_ast_contracts():
    """Verify policy hoisting outside K-loops and single-M-tile B-only evict-first wiring."""
    tree = ast.parse(_BMM_PATH.read_text(encoding="utf-8"))

    for cls_name, method_name in (
        ("_Mxfp8Kernel", "kernel"),
        ("_Mxfp8MlaQueryKernel", "kernel_mla_query"),
        ("_Mxfp8PrefillKernel", "kernel"),
    ):
        fn = _find_method(_find_class(tree, cls_name), method_name)
        assert "create_l2_evict_first_policy" in _call_names(fn), (
            f"{cls_name}.{method_name} must hoist create_l2_evict_first_policy()"
        )
        for loop in [n for n in ast.walk(fn) if isinstance(n, (ast.For, ast.While))]:
            assert "create_l2_evict_first_policy" not in _call_names(loop), (
                f"{cls_name}.{method_name} must hoist create_l2_evict_first_policy() outside loops"
            )

    k_stage = _find_method(_find_class(tree, "_Mxfp8Kernel"), "_stage_tile")
    k_stage_calls = _call_names(k_stage)
    assert "cp_async4_shared_global_l2hint" in k_stage_calls
    assert "cp_async_u32_shared_global_l2hint" in k_stage_calls
    assert "create_l2_evict_first_policy" not in k_stage_calls
    assert k_stage_calls.count("cp_async4_shared_global") >= 3

    p_stage = _find_method(_find_class(tree, "_Mxfp8PrefillKernel"), "_stage_tile")
    p_stage_calls = _call_names(p_stage)
    assert "cp_async4_shared_global_l2hint" in p_stage_calls
    assert "create_l2_evict_first_policy" not in p_stage_calls


def _ldgsts_descs(cache_dir: Path, cb_dir: Path, cuobjdump: str) -> set[str]:
    obj_files = sorted(cache_dir.rglob("*.o"))
    assert obj_files, f"expected compiled .o artifacts in {cache_dir}"
    descs: set[str] = set()
    for ob in obj_files:
        for idx, cubin in enumerate(_extract_em_cuda_cubins(ob)):
            cb = cb_dir / f"{ob.stem}_{idx}.cubin"
            cb.write_bytes(cubin)
            sass = subprocess.check_output(
                [cuobjdump, "--dump-sass", str(cb)], text=True
            )
            for line in sass.splitlines():
                if "LDGSTS" in line:
                    m = re.search(r"desc\[(UR\w+)\]", line)
                    if m:
                        descs.add(m.group(1))
    return descs


def test_mxfp8_bmm_sass_evict_first_single_vs_multi_m_tile(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    """M<=tile_m cubin must emit distinct L2 descriptors (B evict-first vs A normal); M>tile_m keeps normal only."""
    require_b12x()
    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        pytest.skip("cuobjdump not found")

    from b12x._lib.compiler import clear_compile_cache
    from b12x.gemm._shared import mxfp8_bmm

    dev = torch.device("cuda:0")
    G, N, K = 64, 256, 512
    b_vals = (torch.randn(G, N, K, device=dev) * 0.2).to(torch.float8_e4m3fn)
    b_scales = torch.full((G, N, K // 32), 127, dtype=torch.uint8, device=dev)

    # 1. Single M-tile (M=8 <= tile_m=16): A uses default descriptor, B uses explicit evict-first descriptor
    d_single = tmp_path / "c_single"
    cb_single = tmp_path / "cb_single"
    d_single.mkdir()
    cb_single.mkdir()
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(d_single))
    clear_compile_cache()
    mxfp8_bmm.clear_caches()
    try:
        a = torch.randn(G, 8, K, dtype=torch.bfloat16, device=dev) * 0.2
        out = torch.empty(G, 8, N, dtype=torch.bfloat16, device=dev)
        mxfp8_bmm._run(a, b_vals, b_scales, out, b_major="k", sf_axis="k")
        torch.cuda.synchronize()
        descs_single = _ldgsts_descs(d_single, cb_single, cuobjdump)
        assert len(descs_single) >= 2, (
            f"expected >= 2 distinct LDGSTS descriptors for M=8 (A normal vs B evict-first), got {sorted(descs_single)}"
        )
    finally:
        clear_compile_cache()
        mxfp8_bmm.clear_caches()

    # 2. Prefill single M-tile (M=64, grid_m=1): A normal vs B+scales evict-first
    d_pf1 = tmp_path / "c_pf1"
    cb_pf1 = tmp_path / "cb_pf1"
    d_pf1.mkdir()
    cb_pf1.mkdir()
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(d_pf1))
    clear_compile_cache()
    mxfp8_bmm.clear_caches()
    try:
        a = torch.randn(G, 64, K, dtype=torch.bfloat16, device=dev) * 0.2
        out = torch.empty(G, 64, N, dtype=torch.bfloat16, device=dev)
        mxfp8_bmm._run(a, b_vals, b_scales, out, b_major="k", sf_axis="k")
        torch.cuda.synchronize()
        descs_pf1 = _ldgsts_descs(d_pf1, cb_pf1, cuobjdump)
        assert len(descs_pf1) >= 2, (
            f"expected >= 2 distinct LDGSTS descriptors for M=64 (Prefill grid_m=1), got {sorted(descs_pf1)}"
        )
    finally:
        clear_compile_cache()
        mxfp8_bmm.clear_caches()

    # 3. Prefill multi M-tile (M=128, grid_m=2): all LDGSTS stay on a single default descriptor
    d_multi = tmp_path / "c_multi"
    cb_multi = tmp_path / "cb_multi"
    d_multi.mkdir()
    cb_multi.mkdir()
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(d_multi))
    clear_compile_cache()
    mxfp8_bmm.clear_caches()
    try:
        a = torch.randn(G, 128, K, dtype=torch.bfloat16, device=dev) * 0.2
        out = torch.empty(G, 128, N, dtype=torch.bfloat16, device=dev)
        mxfp8_bmm._run(a, b_vals, b_scales, out, b_major="k", sf_axis="k")
        torch.cuda.synchronize()
        descs_multi = _ldgsts_descs(d_multi, cb_multi, cuobjdump)
        assert len(descs_multi) == 1, (
            f"expected 1 LDGSTS descriptor for M=128 (multi-M-tile B reuse), got {sorted(descs_multi)}"
        )
    finally:
        clear_compile_cache()
        mxfp8_bmm.clear_caches()

    # 3. _Mxfp8MlaQueryKernel (M=8, b_major='n'): A normal vs B+scales evict-first
    d_mla = tmp_path / "c_mla"
    cb_mla = tmp_path / "cb_mla"
    d_mla.mkdir()
    cb_mla.mkdir()
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(d_mla))
    clear_compile_cache()
    mxfp8_bmm.clear_mla_query_projection_caches()
    try:
        a_q = torch.randn(G, 8, 192, dtype=torch.bfloat16, device=dev) * 0.2
        b_q = (torch.randn(G, 192, 512, device=dev) * 0.2).to(torch.float8_e4m3fn)
        s_q = torch.full((G, 192, 512 // 32), 127, dtype=torch.uint8, device=dev)
        q_pe = torch.randn(8, G, 64, dtype=torch.bfloat16, device=dev) * 0.2
        out_q = torch.empty(8, G, 576, dtype=torch.bfloat16, device=dev)
        mxfp8_bmm._run_mla_query_projection(
            a_q, b_q, s_q, q_pe, None, out_q, b_major="n", sf_axis="n"
        )
        torch.cuda.synchronize()
        descs_mla = _ldgsts_descs(d_mla, cb_mla, cuobjdump)
        assert len(descs_mla) >= 2, (
            f"expected >= 2 distinct LDGSTS descriptors for mla_query_projection, got {sorted(descs_mla)}"
        )
    finally:
        clear_compile_cache()
        mxfp8_bmm.clear_mla_query_projection_caches()


def _dequant_mxfp8_b(
    b_vals: torch.Tensor, b_scales: torch.Tensor, b_major: str
) -> torch.Tensor:
    """Dequantize MXFP8 B [G, N, K] (b_major='k') or [G, K, N] (b_major='n') to FP32 [G, K, N]."""
    scale_f32 = torch.pow(2.0, b_scales.to(torch.int32) - 127).to(torch.float32)
    vals_f32 = b_vals.to(torch.float32)
    if b_major == "k":
        return (vals_f32 * scale_f32.repeat_interleave(32, dim=-1)).transpose(1, 2)
    return vals_f32 * scale_f32.repeat_interleave(32, dim=-1)


@pytest.mark.parametrize(
    ("name", "g", "m", "n", "k", "b_major", "sm_limit"),
    [
        ("g64_m1_bn_512x192", 64, 1, 512, 192, "n", None),
        ("g64_m8_bn_512x256", 64, 8, 512, 256, "n", None),
        ("g64_m16_bn_512x256_40sm", 64, 16, 512, 256, "n", 40),
        ("g64_m32_bn_512x192", 64, 32, 512, 192, "n", None),
        ("g64_m1_bk_256x512", 64, 1, 256, 512, "k", None),
        ("g64_m16_bk_256x512", 64, 16, 256, 512, "k", None),
        ("g64_m32_bk_256x512_40sm", 64, 32, 256, 512, "k", 40),
        ("g64_m64_bk_256x512_prefill_gm1", 64, 64, 256, 512, "k", None),
        ("g64_m128_bk_256x512_prefill_gm2", 64, 128, 256, 512, "k", None),
    ],
)
def test_mxfp8_bmm_evict_first_gpu_parity_and_cudagraph(
    name: str,
    g: int,
    m: int,
    n: int,
    k: int,
    b_major: str,
    sm_limit: int | None,
):
    """Numerical parity against independent FP32 dequant reference, 40-SM, and CUDAGraph replay."""
    require_b12x()
    from b12x._lib.utils.device import limit_active_sm_count
    from b12x.gemm._shared import mxfp8_bmm

    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    if sm_limit is not None and sm_count < sm_limit:
        pytest.skip(f"device has fewer than {sm_limit} SMs")

    dev = torch.device("cuda:0")
    torch.manual_seed(99)
    a = torch.randn(g, m, k, dtype=torch.bfloat16, device=dev) * 0.25
    if b_major == "k":
        b_vals = (torch.randn(g, n, k, device=dev) * 0.25).to(torch.float8_e4m3fn)
        b_scales = torch.randint(
            125, 130, (g, n, k // 32), dtype=torch.uint8, device=dev
        )
    else:
        b_vals = (torch.randn(g, k, n, device=dev) * 0.25).to(torch.float8_e4m3fn)
        b_scales = torch.randint(
            125, 130, (g, k, n // 32), dtype=torch.uint8, device=dev
        )

    ref = torch.bmm(
        a.to(torch.float32), _dequant_mxfp8_b(b_vals, b_scales, b_major)
    ).to(torch.bfloat16)

    ctx = (
        limit_active_sm_count(sm_limit)
        if sm_limit is not None
        else contextlib.nullcontext()
    )
    with ctx:
        out_eager = torch.full(
            (g, m, n), float("nan"), dtype=torch.bfloat16, device=dev
        )
        mxfp8_bmm._run(a, b_vals, b_scales, out_eager, b_major=b_major, sf_axis=b_major)
        torch.cuda.synchronize()
        assert torch.isfinite(out_eager).all()
        torch.testing.assert_close(out_eager, ref, rtol=2e-2, atol=2e-2)

        out_graph = torch.full(
            (g, m, n), float("nan"), dtype=torch.bfloat16, device=dev
        )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            mxfp8_bmm._run(
                a, b_vals, b_scales, out_graph, b_major=b_major, sf_axis=b_major
            )
        out_graph.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out_graph, out_eager)
