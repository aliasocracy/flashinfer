"""Multi-GPU device-scoping regression tests for b12x.comm.pcie._sm_allgather_cute."""

from __future__ import annotations

from contextlib import contextmanager

import pytest
import torch

from b12x.comm.pcie import _sm_allgather_cute as cute_mod


def _install_device_tracker(
    monkeypatch: pytest.MonkeyPatch,
    *,
    initial_device: int,
):
    state = {"active": initial_device}
    compile_events: list[tuple[int, object]] = []
    sm_check_events: list[tuple[int, object, object]] = []
    launch_events: list[tuple[int, object]] = []

    @contextmanager
    def _fake_device(dev):
        ordinal = dev.index if isinstance(dev, torch.device) else int(dev)
        prev = state["active"]
        state["active"] = ordinal
        try:
            yield
        finally:
            state["active"] = prev

    def _fake_stream(dev=None):
        ordinal = (
            state["active"]
            if dev is None
            else (dev.index if isinstance(dev, torch.device) else int(dev))
        )
        return ("stream", ordinal)

    def _fake_compile(_launch, *args, **_kwargs):
        compile_events.append((state["active"], args[-1]))

        def _raw(*call_args):
            launch_events.append((state["active"], call_args[-1]))

        return _raw

    def _fake_require_sms(blocks, *, device=None, stream=None, owner=""):
        del blocks, owner
        sm_check_events.append((state["active"], device, stream))

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device", _fake_device)
    monkeypatch.setattr(cute_mod, "current_cuda_stream", _fake_stream)
    monkeypatch.setattr(cute_mod, "b12x_compile", _fake_compile)
    monkeypatch.setattr(cute_mod, "require_min_compute_sms", _fake_require_sms)
    return state, compile_events, sm_check_events, launch_events


@pytest.mark.parametrize("has_gate", [False, True])
@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_sm_allgather_cute_scopes_compile_sm_check_and_launch_to_device_index(
    monkeypatch: pytest.MonkeyPatch,
    has_gate: bool,
    ambient: int,
    target: int,
) -> None:
    state, compile_events, sm_check_events, launch_events = _install_device_tracker(
        monkeypatch, initial_device=ambient
    )
    cute_mod._get_compiled_sm_p2p_all_gather.cache_clear()
    try:
        run = cute_mod._get_compiled_sm_p2p_all_gather(
            world_size=2,
            rank=0,
            threads=256,
            has_gate=has_gate,
            device_index=target,
        )
        assert compile_events == [(target, ("stream", target))]
        assert state["active"] == ambient

        kwargs = {
            "shard_bytes": 512,
            "shard_capacity": 2048,
            "blocks": 16,
        }
        if has_gate:
            kwargs["gate_ptr"] = 0x70000
        run(
            0x10000,
            0x20000,
            (0x30000, 0x40000),
            (0x50000, 0x60000),
            **kwargs,
        )

        assert sm_check_events == [(target, target, ("stream", target))]
        assert launch_events == [(target, ("stream", target))]
        assert state["active"] == ambient
    finally:
        cute_mod._get_compiled_sm_p2p_all_gather.cache_clear()


def test_sm_allgather_cute_warm_cache_rejects_bool_float_and_negative_device_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_device_tracker(monkeypatch, initial_device=0)
    cute_mod._get_compiled_sm_p2p_all_gather.cache_clear()
    try:
        # Warm cache for device_index 0 and 1 first.
        cute_mod._get_compiled_sm_p2p_all_gather(
            world_size=2, rank=0, threads=256, has_gate=False, device_index=0
        )
        cute_mod._get_compiled_sm_p2p_all_gather(
            world_size=2, rank=0, threads=256, has_gate=False, device_index=1
        )
        info = cute_mod._get_compiled_sm_p2p_all_gather.cache_info()
        assert info.currsize == 2

        for bad in (None, False, True, 0.0, 1.0, -1):
            with pytest.raises(ValueError, match="device_index"):
                cute_mod._get_compiled_sm_p2p_all_gather(
                    world_size=2,
                    rank=0,
                    threads=256,
                    has_gate=False,
                    device_index=bad,
                )
    finally:
        cute_mod._get_compiled_sm_p2p_all_gather.cache_clear()
