"""Shared host CUDA device-scoping helpers for CSF quantization launchers."""

from __future__ import annotations

from contextlib import nullcontext

import torch

from b12x._lib.compiler import _current_device_ordinal
from b12x._lib.utils.device import cuda_device_context
from b12x.preparation._tracing import is_fake_or_meta_tensor


def compile_device_context_key(*_args, **_kwargs) -> int | None:
    """Separate per-device compiled CSF programs by the active CUDA ordinal."""
    return _current_device_ordinal()


def is_tracing_or_fake(*tensors: torch.Tensor | None) -> bool:
    """Return True when compiling, FX proxy tracing, or given a fake/meta tensor."""
    if torch.compiler.is_compiling():
        return True
    from torch.fx.experimental.proxy_tensor import get_proxy_mode

    if get_proxy_mode() is not None:
        return True
    return any(t is not None and is_fake_or_meta_tensor(t) for t in tensors)


def cuda_device_scope(device: torch.device, *tensors: torch.Tensor | None):
    """Enter ``cuda_device_context(device)`` for concrete CUDA operands outside tracing."""
    if device.type != "cuda" or is_tracing_or_fake(*tensors):
        return nullcontext()
    return cuda_device_context(device)
