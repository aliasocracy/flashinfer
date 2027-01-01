"""CPU contract and GPU parity/CUDA-graph tests for CuTeDSL top_k=16 route_topk."""

from __future__ import annotations

import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.moe._shared import routing


def _make_aligned_cpu_tensor(shape: tuple[int, ...], dtype: torch.dtype):
    return torch.zeros(shape, dtype=dtype)


@pytest.mark.parametrize("num_experts", [256, 384, 512, 896])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_can_use_cute_route_topk_k16_positive(num_experts: int, dtype: torch.dtype):
    logits = _make_aligned_cpu_tensor((256, num_experts), dtype)
    bias = _make_aligned_cpu_tensor((num_experts,), torch.float32)
    img_bias = _make_aligned_cpu_tensor((num_experts,), torch.float32)
    img_mask = torch.zeros((256,), dtype=torch.bool)
    assert routing._can_use_cute_route_topk_k16(
        logits,
        num_tokens=256,
        num_experts=num_experts,
        top_k=16,
        correction_bias=bias,
        image_correction_bias=img_bias,
        image_mask=img_mask,
    )
    assert not routing._can_use_cute_route_topk(
        logits,
        num_tokens=256,
        num_experts=num_experts,
        top_k=16,
        correction_bias=bias,
        image_correction_bias=img_bias,
        image_mask=img_mask,
    )


@pytest.mark.parametrize(
    "num_tokens,num_experts,top_k,dtype",
    [
        (255, 896, 16, torch.float32),
        (1, 512, 16, torch.float32),
        (256, 128, 16, torch.float32),
        (256, 288, 16, torch.float32),
        (256, 640, 16, torch.float32),
        (256, 1024, 16, torch.float32),
        (256, 384, 6, torch.float32),
        (256, 384, 8, torch.float32),
        (256, 512, 10, torch.float32),
        (256, 896, 16, torch.float16),
    ],
)
def test_can_use_cute_route_topk_k16_negative(
    num_tokens: int, num_experts: int, top_k: int, dtype: torch.dtype
):
    logits = _make_aligned_cpu_tensor((num_tokens, num_experts), dtype)
    assert not routing._can_use_cute_route_topk_k16(
        logits,
        num_tokens=num_tokens,
        num_experts=num_experts,
        top_k=top_k,
        correction_bias=None,
        image_correction_bias=None,
        image_mask=None,
    )


def test_can_use_cute_route_topk_k16_alignment_guards():
    # Unaligned row stride (stride(0) % 4 != 0)
    full = torch.zeros((256, 258), dtype=torch.float32)
    unaligned_stride = full[:, :256]
    assert not routing._can_use_cute_route_topk_k16(
        unaligned_stride,
        num_tokens=256,
        num_experts=256,
        top_k=16,
        correction_bias=None,
        image_correction_bias=None,
        image_mask=None,
    )
    # Non-contiguous bias
    logits = torch.zeros((256, 256), dtype=torch.float32)
    strided_bias = torch.zeros((512,), dtype=torch.float32)[::2]
    assert not routing._can_use_cute_route_topk_k16(
        logits,
        num_tokens=256,
        num_experts=256,
        top_k=16,
        correction_bias=strided_bias,
        image_correction_bias=None,
        image_mask=None,
    )


def test_warmup_dispatches_k16_without_hist(monkeypatch):
    compiled_calls = []

    def _fake_compile_k16(ordinal, **kw):
        compiled_calls.append((ordinal, kw))
        return ("compiled_k16", kw["num_experts"])

    def _forbid_hist(*args, **kwargs):
        raise AssertionError("k16 warmup must not compile top_k=6 histogram kernel")

    class _FakeTriton:
        def __init__(self):
            self.calls = []

        def warmup(self, *args, **kwargs):
            self.calls.append((args, kwargs))
            return "triton_launcher"

    fake_triton = _FakeTriton()
    dispatch = routing._RouteTopKKernelDispatch(fake_triton)
    monkeypatch.setattr(routing, "_compile_cute_route_topk_k16", _fake_compile_k16)
    monkeypatch.setattr(routing, "_compile_cute_route_topk_hist", _forbid_hist)
    monkeypatch.setattr(routing.torch.cuda, "current_device", lambda: 0)

    dummy_args = [None] * 17
    dummy_args[0] = torch.float32
    dummy_args[7] = 896  # logits_row_stride
    dummy_args[11] = 1  # correction_bias_stride
    dummy_args[12] = 0  # image_correction_bias_stride
    dummy_args[15] = 896  # num_experts

    launcher = dispatch.warmup(
        *dummy_args,
        grid=(256, 1, 1),
        TOP_K=16,
        SCORE_FUNC="sigmoid",
        RENORMALIZE=True,
        HAS_CORRECTION_BIAS=True,
        HAS_IMAGE_BIAS=False,
        HAS_VALID_TOKENS=True,
    )
    assert isinstance(launcher, routing._CuteRouteTopKLauncher)
    assert launcher.compiled_hist is None
    assert launcher.num_experts == 896
    assert launcher.top_k == 16
    assert launcher.device_index == 0
    assert not launcher.is_bf16
    assert len(compiled_calls) == 1
    assert compiled_calls[0][1]["num_experts"] == 896
    assert not fake_triton.calls

    # M < 256 falls back to Triton warmup.
    fallback = dispatch.warmup(
        *dummy_args,
        grid=(128, 1, 1),
        TOP_K=16,
        SCORE_FUNC="sigmoid",
        RENORMALIZE=True,
        HAS_CORRECTION_BIAS=True,
        HAS_IMAGE_BIAS=False,
        HAS_VALID_TOKENS=True,
    )
    assert fallback == "triton_launcher"
    assert len(fake_triton.calls) == 1


def test_cute_route_topk_k16_scopes_stream_and_rejects_mismatched_launcher_ordinal(
    monkeypatch,
):
    """Multi-GPU ownership: stream lookup runs inside torch.cuda.device(ordinal),
    and a launcher compiled for device 0 is not dispatched on device 1 tensors."""
    from contextlib import contextmanager

    active_device = [0]
    events: list[tuple[str, object]] = []

    @contextmanager
    def _fake_cuda_device(ordinal):
        prev = active_device[0]
        active_device[0] = int(ordinal)
        events.append(("enter", int(ordinal)))
        try:
            yield
        finally:
            active_device[0] = prev
            events.append(("exit", int(ordinal)))

    class _FakeCudaTensor:
        def __init__(self, shape, dtype, ordinal):
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = dtype
            self.device = torch.device(f"cuda:{ordinal}")
            self.is_cuda = True

        def stride(self, dim):
            if dim in (-1, self.ndim - 1):
                return 1
            return self.shape[-1]

        def data_ptr(self):
            return 0x1000

    monkeypatch.setattr(routing.torch.cuda, "device", _fake_cuda_device)
    monkeypatch.setattr(routing, "get_sm_version", lambda _dev: 121)
    monkeypatch.setattr(
        routing,
        "_cute_route_runtime_args",
        lambda *a, **k: (events.append(("args", active_device[0])), ("args",))[1],
    )
    monkeypatch.setattr(
        routing,
        "run_compiled",
        lambda compiled, args: events.append(("run", compiled, active_device[0])),
    )
    monkeypatch.setattr(
        routing,
        "_compile_cute_route_topk_k16",
        lambda ordinal, **kw: f"compiled_dev{ordinal}",
    )
    monkeypatch.setattr(
        routing,
        "_can_use_cute_route_topk_k16",
        lambda *a, **k: True,
    )

    logits = _FakeCudaTensor((256, 896), torch.float32, 1)
    out_l = _FakeCudaTensor((256, 16), torch.float32, 1)
    out_i = _FakeCudaTensor((256, 16), torch.int32, 1)
    out_w = _FakeCudaTensor((256, 16), torch.float32, 1)

    # Prepared launcher for device 1 runs inside cuda:1 device scope.
    launcher_dev1 = routing._CuteRouteTopKLauncher(
        "prepared_dev1", is_bf16=False, num_experts=896, top_k=16, device_index=1
    )
    routing.route_topk(
        logits, out_l, out_i, out_w, renormalize=True, _launcher=launcher_dev1
    )
    assert events == [
        ("enter", 1),
        ("args", 1),
        ("run", "prepared_dev1", 1),
        ("exit", 1),
    ]
    assert active_device[0] == 0

    # Launcher prepared for device 0 must NOT run on device 1; falls back to device 1 compile.
    events.clear()
    launcher_dev0 = routing._CuteRouteTopKLauncher(
        "prepared_dev0", is_bf16=False, num_experts=896, top_k=16, device_index=0
    )
    routing.route_topk(
        logits, out_l, out_i, out_w, renormalize=True, _launcher=launcher_dev0
    )
    assert events == [
        ("enter", 1),
        ("args", 1),
        ("run", "compiled_dev1", 1),
        ("exit", 1),
    ]
    assert active_device[0] == 0


def _triton_route_reference(
    logits: torch.Tensor,
    *,
    score_func: str,
    renormalize: bool,
    correction_bias: torch.Tensor | None,
    image_correction_bias: torch.Tensor | None,
    image_mask: torch.Tensor | None,
    num_valid_tokens: torch.Tensor | None,
    routed_scaling_factor: float,
    monkeypatch,
):
    m = logits.shape[0]
    out_l = torch.empty((m, 16), device=logits.device, dtype=torch.float32)
    out_i = torch.empty((m, 16), device=logits.device, dtype=torch.int32)
    out_w = torch.empty((m, 16), device=logits.device, dtype=torch.float32)
    with monkeypatch.context() as mp:
        mp.setattr(routing, "_can_use_cute_route_topk_k16", lambda *a, **k: False)
        routing.route_topk(
            logits,
            out_l,
            out_i,
            out_w,
            score_func=score_func,
            renormalize=renormalize,
            correction_bias=correction_bias,
            image_correction_bias=image_correction_bias,
            image_mask=image_mask,
            num_valid_tokens=num_valid_tokens,
            routed_scaling_factor=routed_scaling_factor,
        )
    return out_l, out_i, out_w


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("num_experts", [256, 384, 512, 896])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("score_func", ["sigmoid", "sqrtsoftplus", "softmax"])
@pytest.mark.parametrize("renormalize", [True, False])
def test_cute_route_topk_k16_parity_vs_triton(
    monkeypatch,
    num_experts: int,
    dtype: torch.dtype,
    score_func: str,
    renormalize: bool,
):
    device = torch.device("cuda")
    torch.manual_seed(1600 + num_experts)
    m = 300
    logits = (
        torch.randn((m, num_experts), device=device, dtype=dtype) * 2.5
    ).contiguous()
    # Inject exact ties, -0.0, partial NaN row (< 16 finite), all-NaN row, all -inf row.
    logits[1, :32] = 1.5
    logits[2, :20] = -0.0
    logits[2, 20:40] = 0.0
    logits[3, 10:] = float("nan")
    logits[4, :] = float("nan")
    logits[5, :] = float("-inf")
    bias = torch.linspace(-0.25, 0.25, num_experts, device=device, dtype=torch.float32)
    valid = torch.tensor([277], device=device, dtype=torch.int32)

    ref_l, ref_i, ref_w = _triton_route_reference(
        logits,
        score_func=score_func,
        renormalize=renormalize,
        correction_bias=bias,
        image_correction_bias=None,
        image_mask=None,
        num_valid_tokens=valid,
        routed_scaling_factor=2.5,
        monkeypatch=monkeypatch,
    )

    out_l = torch.empty_like(ref_l)
    out_i = torch.empty_like(ref_i)
    out_w = torch.empty_like(ref_w)
    assert routing._can_use_cute_route_topk_k16(
        logits,
        num_tokens=m,
        num_experts=num_experts,
        top_k=16,
        correction_bias=bias,
        image_correction_bias=None,
        image_mask=None,
    )
    routing.route_topk(
        logits,
        out_l,
        out_i,
        out_w,
        score_func=score_func,
        renormalize=renormalize,
        correction_bias=bias,
        num_valid_tokens=valid,
        routed_scaling_factor=2.5,
    )
    torch.cuda.synchronize(device)

    torch.testing.assert_close(out_i, ref_i, rtol=0, atol=0)
    torch.testing.assert_close(out_l, ref_l, rtol=0, atol=0, equal_nan=True)
    torch.testing.assert_close(out_w, ref_w, rtol=2e-5, atol=2e-6, equal_nan=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "has_corr,has_img", [(False, False), (False, True), (True, True)]
)
def test_cute_route_topk_k16_bias_modes_and_strides(
    monkeypatch, has_corr: bool, has_img: bool
):
    device = torch.device("cuda")
    torch.manual_seed(777)
    m, num_experts = 260, 896
    # Non-contiguous outer stride (aligned to 4 elements).
    raw = torch.randn((m, num_experts + 8), device=device, dtype=torch.float32) * 2.0
    logits = raw[:, :num_experts]
    corr = (
        torch.linspace(-0.2, 0.2, num_experts, device=device, dtype=torch.float32)
        if has_corr
        else None
    )
    img_bias = (
        torch.linspace(0.3, -0.3, num_experts, device=device, dtype=torch.float32)
        if has_img
        else None
    )
    img_mask = (
        (torch.arange(m, device=device) % 3 == 0).to(torch.bool) if has_img else None
    )

    ref_l, ref_i, ref_w = _triton_route_reference(
        logits,
        score_func="sigmoid",
        renormalize=True,
        correction_bias=corr,
        image_correction_bias=img_bias,
        image_mask=img_mask,
        num_valid_tokens=None,
        routed_scaling_factor=1.5,
        monkeypatch=monkeypatch,
    )
    out_l = torch.empty((m, 20), device=device, dtype=torch.float32)[:, :16]
    out_i = torch.empty((m, 20), device=device, dtype=torch.int32)[:, :16]
    out_w = torch.empty((m, 20), device=device, dtype=torch.float32)[:, :16]
    routing.route_topk(
        logits,
        out_l,
        out_i,
        out_w,
        score_func="sigmoid",
        renormalize=True,
        correction_bias=corr,
        image_correction_bias=img_bias,
        image_mask=img_mask,
        routed_scaling_factor=1.5,
    )
    torch.cuda.synchronize(device)
    torch.testing.assert_close(out_i, ref_i, rtol=0, atol=0)
    torch.testing.assert_close(out_l, ref_l, rtol=0, atol=0, equal_nan=True)
    torch.testing.assert_close(out_w, ref_w, rtol=2e-5, atol=2e-6, equal_nan=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("num_experts", [384, 896])
def test_cute_route_topk_k16_prepared_cuda_graph_replay(num_experts: int):
    from b12x.moe import fused_moe
    from b12x.preparation import PreparationSession, PreparedCall

    device = torch.device("cuda")
    torch.manual_seed(909 + num_experts)
    m = 512
    logits = torch.randn((m, num_experts), device=device, dtype=torch.float32) * 2.0
    bias = torch.linspace(-0.2, 0.2, num_experts, device=device, dtype=torch.float32)
    selected = torch.empty((m, 16), device=device, dtype=torch.float32)
    ids = torch.empty((m, 16), device=device, dtype=torch.int32)
    weights = torch.empty((m, 16), device=device, dtype=torch.float32)
    count = torch.tensor([m], device=device, dtype=torch.int32)

    plan = fused_moe.plan_route_topk(
        fused_moe.RouteTopKInvocation(
            num_tokens=m,
            num_experts=num_experts,
            top_k=16,
            logits_dtype="float32",
            score_func="sigmoid",
            renormalize=True,
            has_correction_bias=True,
            has_valid_tokens=True,
            routed_scaling_factor=1.0,
        )
    )
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare(
            (
                plan.request(
                    name="route_k16",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(
                            logits,
                            selected,
                            ids,
                            weights,
                            correction_bias=bias,
                            num_valid_tokens=count,
                        )
                    ),
                ),
            )
        )
        assert isinstance(plan.prepared.state.launcher, routing._CuteRouteTopKLauncher)
        assert plan.prepared.state.launcher.top_k == 16
        assert plan.prepared.state.launcher.num_experts == num_experts
        session.freeze()

        graph = torch.cuda.CUDAGraph()
        try:
            with kernel_resolution_guard("cute route_topk k16 capture"):
                with torch.cuda.graph(graph):
                    fused_moe.route_topk(
                        plan,
                        logits,
                        selected,
                        ids,
                        weights,
                        correction_bias=bias,
                        num_valid_tokens=count,
                    )
            for live in (m, 257, 0, 512):
                count.fill_(live)
                logits.neg_()
                alloc_before = torch.cuda.memory_allocated(device)
                with kernel_resolution_guard("cute route_topk k16 replay"):
                    graph.replay()
                torch.cuda.synchronize(device)
                assert torch.cuda.memory_allocated(device) == alloc_before
                # Compare against exact IEEE FP32 PyTorch reference (matching
                # test_route_topk.py:82-104); avoids 1-ULP ex2.approx drift in
                # Triton tl.sigmoid breaking exact FP32 ties differently.
                scores = logits.sigmoid()
                choice = scores + bias
                expected_ids = (num_experts - 1) - choice.flip(-1).argsort(
                    dim=-1, descending=True, stable=True
                )[:, :16]
                expected_weights = scores.gather(1, expected_ids)
                expected_weights /= expected_weights.sum(-1, keepdim=True) + 1e-20
                expected_logits = logits.gather(1, expected_ids)
                expected_ids[live:] = -1
                expected_weights[live:] = 0
                expected_logits[live:] = 0
                torch.testing.assert_close(
                    ids, expected_ids.to(torch.int32), rtol=0, atol=0
                )
                torch.testing.assert_close(selected, expected_logits, rtol=0, atol=0)
                torch.testing.assert_close(
                    weights, expected_weights, rtol=2e-6, atol=1e-7
                )
        finally:
            graph.reset()
