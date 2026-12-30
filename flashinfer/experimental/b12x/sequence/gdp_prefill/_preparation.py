"""PreparationSession lowering and resolved prepared state for GDP prefill."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from b12x._lib.compile_plan import load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.program_cache import program_cache
from b12x._lib.utils.device import cuda_device_context
from b12x.preparation import FrozenMapping, MemoryRequirements, Plan

from ._impl import (
    Binding,
    Caps,
    _Layout,
    _bind,
    _check_run_scalars,
    _materialize_layout,
)
from ._tuning import GdpPrefillConfig, GdpPrefillQuery, TUNING

_INVOCATION_FIELDS = frozenset(
    (
        "a_dtype",
        "b_dtype",
        "a_log_dtype",
        "dt_bias_dtype",
        "state_indices_dtype",
        "conv_weight_dtype",
        "conv_bias_dtype",
    )
)


def invocation_from_tensors(
    *,
    a: torch.Tensor,
    b: torch.Tensor,
    initial_state_indices: torch.Tensor,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    conv_weight: torch.Tensor | None = None,
    conv_bias: torch.Tensor | None = None,
    **unused,
) -> FrozenMapping:
    """Extract parameter and index dtypes that specialize GDP prefill kernels."""
    del unused
    payload: dict[str, object] = {
        "a_dtype": str(a.dtype).removeprefix("torch."),
        "b_dtype": str(b.dtype).removeprefix("torch."),
        "a_log_dtype": (
            "float32" if A_log is None else str(A_log.dtype).removeprefix("torch.")
        ),
        "dt_bias_dtype": (
            "float32" if dt_bias is None else str(dt_bias.dtype).removeprefix("torch.")
        ),
        "state_indices_dtype": str(initial_state_indices.dtype).removeprefix("torch."),
    }
    if conv_weight is not None or conv_bias is not None:
        payload["conv_weight_dtype"] = (
            "bfloat16"
            if conv_weight is None
            else str(conv_weight.dtype).removeprefix("torch.")
        )
        payload["conv_bias_dtype"] = (
            None if conv_bias is None else str(conv_bias.dtype).removeprefix("torch.")
        )
    return FrozenMapping(payload)


def _query_from_caps(caps: Caps, invocation: FrozenMapping) -> GdpPrefillQuery:
    if set(invocation) - _INVOCATION_FIELDS:
        raise ValueError("unknown GDP prefill invocation metadata")
    defaults: dict[str, object] = {
        "a_dtype": "bfloat16" if caps.fused_gate else "float32",
        "b_dtype": "bfloat16" if caps.fused_gate else "float32",
        "a_log_dtype": "float32",
        "dt_bias_dtype": "float32",
        "state_indices_dtype": "int32",
        "conv_weight_dtype": "bfloat16",
        "conv_bias_dtype": None,
    }
    defaults.update(dict(invocation))
    return GdpPrefillQuery(
        heads=caps.heads,
        num_householder=caps.num_householder,
        max_tokens=caps.max_tokens,
        max_seqs=caps.max_seqs,
        max_state_slots=caps.max_state_slots,
        qk_l2norm=caps.qk_l2norm,
        fused_gate=caps.fused_gate,
        checkpoint_export=caps.checkpoint_export,
        null_state_index=caps.null_state_index,
        fuse_short_conv=caps.fuse_short_conv,
        conv_round_before_silu=caps.conv_round_before_silu,
        **defaults,
    )


def _caps_from_query(query: GdpPrefillQuery, ordinal: int) -> Caps:
    return Caps(
        device=torch.device("cuda", ordinal),
        max_tokens=query.max_tokens,
        max_seqs=query.max_seqs,
        max_state_slots=query.max_state_slots,
        heads=query.heads,
        num_householder=query.num_householder,
        qk_l2norm=query.qk_l2norm,
        fused_gate=query.fused_gate,
        checkpoint_export=query.checkpoint_export,
        null_state_index=query.null_state_index,
        fuse_short_conv=query.fuse_short_conv,
        conv_round_before_silu=query.conv_round_before_silu,
    )


_BINDING_TENSOR_FIELDS = (
    "scratch",
    "band_base",
    "sorted_seq",
    "rank_of",
    "pos_seq",
    "pos_local",
    "window_table",
    "ws",
    "q",
    "k",
    "v",
    "a",
    "b",
    "A_log",
    "dt_bias",
    "recurrent_state",
    "cu_seqlens",
    "initial_state_indices",
    "final_state_indices",
    "checkpoint_state_indices",
    "checkpoint_offsets",
    "num_seqs",
    "num_tokens",
    "output",
    "conv_weight",
    "conv_bias",
    "conv_state",
    "conv_state_indices",
    "conv_state_is_fresh",
)


def _validate_cuda_ordinal(ordinal: object) -> int:
    if isinstance(ordinal, bool) or not isinstance(ordinal, int) or ordinal < 0:
        raise ValueError(f"invalid GDP prefill CUDA ordinal {ordinal!r}")
    return ordinal


def _gdp_prefill_pdl_context_key(query_payload, config_payload, ordinal: int) -> bool:
    del query_payload, config_payload
    from ._cute_kernels import _pdl_enabled

    ordinal = _validate_cuda_ordinal(ordinal)
    return _pdl_enabled(ordinal)


@program_cache(scope="preparation", context_key=_gdp_prefill_pdl_context_key)
def compile_prefill(query_payload, config_payload, ordinal: int):
    from ._cute_kernels import compile_prefill_kernels

    ordinal = _validate_cuda_ordinal(ordinal)
    query = GdpPrefillQuery(**dict(query_payload))
    config = GdpPrefillConfig.from_config(FrozenMapping(config_payload))
    caps = _caps_from_query(query, ordinal)
    layout = _materialize_layout(caps, config)
    with cuda_device_context(ordinal):
        return compile_prefill_kernels(layout, query, ordinal)


@dataclass(frozen=True)
class _GdpPrefillState:
    query: GdpPrefillQuery
    layout: _Layout
    programs: tuple

    @property
    def __b12x_dependencies__(self):
        return (self.programs,)

    def _validate_devices(self, binding: Binding) -> torch.device:
        target_device = self.layout.caps.device
        if not isinstance(target_device, torch.device) or target_device.type != "cuda":
            raise ValueError(
                f"GDP prefill requires a CUDA target device, got {target_device!r}"
            )
        for name in _BINDING_TENSOR_FIELDS:
            tensor = getattr(binding, name, None)
            if tensor is None:
                continue
            if tensor.device.type != "cuda":
                raise ValueError(
                    f"GDP prefill {name} must be a CUDA tensor on {target_device}, "
                    f"got {tensor.device}"
                )
            if tensor.device != target_device:
                raise ValueError(
                    f"GDP prefill {name} must be on {target_device}, got {tensor.device}"
                )
        return target_device

    def _check(self, binding: Binding) -> torch.device:
        if binding._state is not self.layout:
            raise ValueError("GDP prefill binding belongs to another prepared layout")
        target_device = self._validate_devices(binding)
        q = self.query
        if str(binding.a.dtype).removeprefix("torch.") != q.a_dtype:
            raise ValueError(
                f"GDP prefill a dtype {binding.a.dtype} differs from prepared {q.a_dtype}"
            )
        if str(binding.b.dtype).removeprefix("torch.") != q.b_dtype:
            raise ValueError(
                f"GDP prefill b dtype {binding.b.dtype} differs from prepared {q.b_dtype}"
            )
        if q.fused_gate:
            if (
                binding.A_log is None
                or str(binding.A_log.dtype).removeprefix("torch.") != q.a_log_dtype
            ):
                raise ValueError("GDP prefill A_log dtype differs from preparation")
            if (
                binding.dt_bias is None
                or str(binding.dt_bias.dtype).removeprefix("torch.") != q.dt_bias_dtype
            ):
                raise ValueError("GDP prefill dt_bias dtype differs from preparation")
        if (
            str(binding.initial_state_indices.dtype).removeprefix("torch.")
            != q.state_indices_dtype
        ):
            raise ValueError(
                f"GDP prefill state_indices dtype {binding.initial_state_indices.dtype} "
                f"differs from prepared {q.state_indices_dtype}"
            )
        if q.fuse_short_conv:
            if (
                binding.conv_weight is None
                or str(binding.conv_weight.dtype).removeprefix("torch.")
                != q.conv_weight_dtype
            ):
                raise ValueError(
                    "GDP prefill conv_weight dtype differs from preparation"
                )
            actual_bias_dtype = (
                None
                if binding.conv_bias is None
                else str(binding.conv_bias.dtype).removeprefix("torch.")
            )
            if actual_bias_dtype != q.conv_bias_dtype:
                raise ValueError("GDP prefill conv_bias dtype differs from preparation")
        return target_device

    def bind(self, **kwargs) -> Binding:
        binding = _bind(self.layout, **kwargs)
        self._check(binding)
        return binding

    def run(
        self,
        binding: Binding,
        *,
        scale: float | None = None,
        eps: float = 1e-6,
        decay_lower_bound: float | None = None,
        max_live_tokens: int | None = None,
        max_live_seqs: int | None = None,
    ) -> torch.Tensor:
        from ._cute_kernels import run_prefill

        target_device = self._check(binding)
        scale_val, eps_val, lb_val = _check_run_scalars(scale, eps, decay_lower_bound)
        windows = self.layout.launched_windows(max_live_tokens, max_live_seqs)
        with cuda_device_context(target_device):
            run_prefill(
                binding,
                programs=self.programs,
                scale=scale_val,
                eps=eps_val,
                decay_lower_bound=lb_val,
                windows=windows,
            )
        return binding.output


def make_plan(
    caps: Caps,
    *,
    invocation: FrozenMapping = FrozenMapping(),
    override: GdpPrefillConfig | None = None,
) -> Plan:
    invocation = FrozenMapping(invocation)
    query = _query_from_caps(caps, invocation)

    def compile_jobs(config, device):
        del device
        return (
            CompileJob.create(
                "b12x.sequence.gdp_prefill._preparation:compile_prefill",
                query.to_dict(),
                TUNING.encode_config(config),
                CompileJob.DEVICE_ORDINAL,
            ),
        )

    def memory(config, device):
        del device
        layout = _materialize_layout(caps, config)
        return MemoryRequirements(scratch=layout.scratch_specs())

    def materialize(selection, device):
        ordinal = getattr(device, "ordinal", None)
        if ordinal is None:
            raise RuntimeError("GDP prefill requires a CUDA device")
        ordinal = _validate_cuda_ordinal(ordinal)
        if caps.device.index is not None and ordinal != caps.device.index:
            raise ValueError(
                f"GDP prefill CUDA ordinal {ordinal} does not match plan device {caps.device}"
            )
        config = selection.config
        layout = _materialize_layout(caps, config)
        with cuda_device_context(ordinal):
            programs = compile_prefill(
                query.to_dict(), TUNING.encode_config(config), ordinal
            )
            load_programs(programs)
        return _GdpPrefillState(query=query, layout=layout, programs=programs)

    return Plan(
        contract=TUNING,
        query=query,
        invocation=invocation,
        override=override,
        shared=False,
        _compile_jobs=compile_jobs,
        _memory_requirements=memory,
        _materialize=materialize,
        _device=caps.device,
    )


__all__ = ["compile_prefill", "invocation_from_tensors", "make_plan"]
