"""CPU lifecycle tests verifying CUDA runtime device bind/restore in pcie_oneshot."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from b12x.comm.pcie import pcie_oneshot
from b12x.comm.pcie.pcie_oneshot import (
    _OwnedSharedBuffer,
    _RETAINED_FAILED_IPC_EXPORTS,
    _retain_failed_ipc_setup,
)


class _FakeIPC:
    """Track active CUDA runtime device across set/close/free calls."""

    def __init__(
        self,
        *,
        initial_device: int = 0,
        fail_close: bool = False,
        fail_free: bool = False,
    ) -> None:
        self.current_device = initial_device
        self.fail_close = fail_close
        self.fail_free = fail_free
        self.close_devices: list[tuple[int, int]] = []
        self.free_devices: list[tuple[int, int]] = []

    def cudaGetDevice(self) -> int:
        return self.current_device

    def cudaSetDevice(self, index: int) -> None:
        self.current_device = int(index)

    def cudaIpcCloseMemHandle(self, ptr: int) -> None:
        self.close_devices.append((self.current_device, int(ptr)))
        if self.fail_close:
            raise RuntimeError("mock close failure")

    def cudaFree(self, ptr: int) -> None:
        self.free_devices.append((self.current_device, int(ptr)))
        if self.fail_free:
            raise RuntimeError("mock free failure")


def _shared() -> _OwnedSharedBuffer:
    return _OwnedSharedBuffer(
        local_ptr=0x1000,
        peer_ptrs=(0x1000, 0x2000),
        remote_ptrs=(0x2000,),
        nbytes=4096,
    )


def test_oneshot_teardown_binds_and_restores_device_even_on_error() -> None:
    ipc = _FakeIPC(initial_device=0, fail_close=True)
    rt = pcie_oneshot.PCIeOneshotAllReduce.__new__(pcie_oneshot.PCIeOneshotAllReduce)
    rt.device = torch.device("cuda", 3)
    rt._ipc = ipc
    rt._ptr = 0
    rt._owned_buffers = [_shared()]
    rt._registered_input_ptrs = {}
    rt._closed = False
    rt._ipc_imports_closed = False
    rt._ipc_exports_freed = False
    rt._closed_ipc_import_indices = set()

    with pytest.raises(RuntimeError, match="IPC import close"):
        rt._close_ipc_imports_strict()
    assert ipc.close_devices == [(3, 0x2000)]
    assert ipc.current_device == 0

    ipc.fail_close = False
    ipc.fail_free = True
    with pytest.raises(RuntimeError, match="IPC export free"):
        rt._free_ipc_exports_strict()
    assert ipc.close_devices == [(3, 0x2000), (3, 0x2000)]
    assert ipc.free_devices == [(3, 0x1000)]
    assert ipc.current_device == 0


def test_retryable_ipc_export_infers_device_and_restores_caller_device() -> None:
    ipc = _FakeIPC(initial_device=2)
    retained = _retain_failed_ipc_setup(
        ipc=ipc,
        local_ptr=0x1000,
        exchange_group=None,  # type: ignore[arg-type]
        owner="test",
        phase="rollback",
        remote_ptrs=(0x2000,),
        state="unmap",
    )
    try:
        # Caller switches to device 0 before retrying cleanup.
        ipc.current_device = 0
        retained.retry()
        assert ipc.close_devices == [(2, 0x2000)]
        assert ipc.free_devices == [(2, 0x1000)]
        assert ipc.current_device == 0
    finally:
        _RETAINED_FAILED_IPC_EXPORTS.pop(retained.key, None)


def test_oneshot_from_exchange_group_binds_during_alloc_and_restores_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ipc = _FakeIPC(initial_device=0)
    ext_load_devices: list[int] = []
    alloc_devices: list[int] = []
    factory_devices: list[int] = []

    monkeypatch.setattr(pcie_oneshot.dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(pcie_oneshot.dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(pcie_oneshot.dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(pcie_oneshot.dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(pcie_oneshot, "CudaRTLibrary", lambda: ipc)
    monkeypatch.setattr(pcie_oneshot, "_require_full_grid_residency", lambda **kw: None)
    monkeypatch.setattr(
        pcie_oneshot, "_payload_ready_capability", lambda **kw: (False, 36)
    )
    monkeypatch.setattr(
        pcie_oneshot, "_run_collective_preallocation_setup", lambda **kw: kw["setup"]()
    )
    monkeypatch.setattr(pcie_oneshot, "_require_collective_contract", lambda **kw: None)

    def _fake_load_ext():
        ext_load_devices.append(ipc.current_device)
        return SimpleNamespace(meta_size=lambda: 256, dispose=lambda ptr: None)

    monkeypatch.setattr(pcie_oneshot, "_load_extension", _fake_load_ext)

    def _fake_alloc(*args, **kwargs):
        alloc_devices.append(ipc.current_device)
        return SimpleNamespace(
            owned_buffer=_shared(),
            signal_ptrs=(0x1000, 0x2000),
            eager0_ptrs=(0x1100, 0x2100),
            eager1_ptrs=(0x1200, 0x2200),
        )

    monkeypatch.setattr(
        pcie_oneshot.PCIeOneshotAllReduce,
        "_allocate_eager_channel_buffers",
        staticmethod(_fake_alloc),
    )

    def _fake_factory(cls, **kwargs):
        factory_devices.append(ipc.current_device)
        return SimpleNamespace(
            _owned_buffers=list(kwargs["owned_buffers"]), _ptr=0
        ), None

    monkeypatch.setattr(
        pcie_oneshot.PCIeOneshotAllReduce,
        "_from_prepared_factory",
        classmethod(_fake_factory),
    )
    monkeypatch.setattr(
        pcie_oneshot, "_finish_collective_runtime_setup", lambda **kw: None
    )

    pcie_oneshot.PCIeOneshotAllReduce.from_exchange_group(
        exchange_group=object(),
        device=torch.device("cuda", 2),
        eager_buffer_bytes=4096,
        max_size=4096,
    )
    assert ext_load_devices == [2]
    assert alloc_devices == [2]
    assert factory_devices == [2]
    assert ipc.current_device == 0


def test_oneshot_pool_init_and_new_channel_restore_caller_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ipc = _FakeIPC(initial_device=0)
    alloc_devices: list[int] = []

    monkeypatch.setattr(pcie_oneshot.dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(pcie_oneshot.dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(pcie_oneshot, "CudaRTLibrary", lambda: ipc)
    monkeypatch.setattr(pcie_oneshot, "_require_full_grid_residency", lambda **kw: None)
    monkeypatch.setattr(
        pcie_oneshot, "_payload_ready_capability", lambda **kw: (False, 36)
    )
    monkeypatch.setattr(
        pcie_oneshot, "_run_collective_preallocation_setup", lambda **kw: kw["setup"]()
    )
    monkeypatch.setattr(pcie_oneshot, "_require_collective_contract", lambda **kw: None)
    monkeypatch.setattr(
        pcie_oneshot,
        "_load_extension",
        lambda: SimpleNamespace(meta_size=lambda: 256, dispose=lambda ptr: None),
    )

    pool = pcie_oneshot.PCIeOneshotAllReducePool(
        rank=0,
        world_size=2,
        device=torch.device("cuda", 1),
        exchange_group=object(),
        eager_buffer_bytes=4096,
        max_size=4096,
        single_channel=False,
    )
    assert ipc.current_device == 0

    def _fake_alloc(*args, **kwargs):
        alloc_devices.append(ipc.current_device)
        return SimpleNamespace(
            owned_buffer=_shared(),
            signal_ptrs=(0x1000, 0x2000),
            eager0_ptrs=(0x1100, 0x2100),
            eager1_ptrs=(0x1200, 0x2200),
        )

    monkeypatch.setattr(
        pcie_oneshot.PCIeOneshotAllReduce,
        "_allocate_eager_channel_buffers",
        staticmethod(_fake_alloc),
    )
    monkeypatch.setattr(
        pcie_oneshot.PCIeOneshotAllReduce,
        "_from_prepared_factory",
        classmethod(
            lambda cls, **kw: (
                SimpleNamespace(
                    _owned_buffers=list(kw["owned_buffers"]),
                    _ptr=0,
                    _bind_stream_key=lambda k: None,
                ),
                None,
            )
        ),
    )
    monkeypatch.setattr(
        pcie_oneshot, "_finish_collective_runtime_setup", lambda **kw: None
    )

    pool._new_channel(None)
    assert alloc_devices == [1]
    assert ipc.current_device == 0
