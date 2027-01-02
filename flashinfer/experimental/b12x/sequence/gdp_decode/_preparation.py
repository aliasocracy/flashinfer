"""PreparationSession lowering and resolved prepared state for GDP decode."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from b12x._lib.compile_plan import load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.program_cache import program_cache
from b12x.preparation import FrozenMapping, MemoryRequirements, Plan
from .._shared.tensors import (
    cuda_device_context,
    validate_cuda_ordinal,
    validate_materialize_ordinal,
)

from ._impl import (
    Binding,
    Caps,
    CommitBinding,
    MultiLayerCommitBinding,
    _CUDA_MAX_GRID_X,
    _Layout,
    _MAX_TILES_V,
    _bind,
    _bind_commit,
    _bind_multi_layer_commit,
    _check_run_scalars,
    _scratch_layout,
)
from ._tuning import GdpDecodeConfig, GdpDecodeQuery, MAX_WIDTH, TUNING

_INVOCATION_FIELDS = frozenset(
    ("a_dtype", "b_dtype", "a_log_dtype", "dt_bias_dtype", "state_indices_dtype")
)


def invocation_from_tensors(
    *,
    a: torch.Tensor,
    b: torch.Tensor,
    state_indices: torch.Tensor,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    **unused,
) -> FrozenMapping:
    """Extract parameter and index dtypes that specialize GDP decode kernels."""
    del unused
    return FrozenMapping(
        {
            "a_dtype": str(a.dtype).removeprefix("torch."),
            "b_dtype": str(b.dtype).removeprefix("torch."),
            "a_log_dtype": (
                "float32" if A_log is None else str(A_log.dtype).removeprefix("torch.")
            ),
            "dt_bias_dtype": (
                "float32"
                if dt_bias is None
                else str(dt_bias.dtype).removeprefix("torch.")
            ),
            "state_indices_dtype": str(state_indices.dtype).removeprefix("torch."),
        }
    )


def _query_from_caps(caps: Caps, invocation: FrozenMapping) -> GdpDecodeQuery:
    if set(invocation) - _INVOCATION_FIELDS:
        raise ValueError("unknown GDP decode invocation metadata")
    defaults = {
        "a_dtype": "bfloat16" if caps.fused_gate else "float32",
        "b_dtype": "bfloat16" if caps.fused_gate else "float32",
        "a_log_dtype": "float32",
        "dt_bias_dtype": "float32",
        "state_indices_dtype": "int32",
    }
    defaults.update(dict(invocation))
    return GdpDecodeQuery(
        heads=caps.heads,
        num_householder=caps.num_householder,
        max_seqs=caps.max_seqs,
        max_tokens=caps.max_tokens,
        max_width=caps.max_width,
        max_state_slots=caps.max_state_slots,
        qk_l2norm=caps.qk_l2norm,
        fused_gate=caps.fused_gate,
        recover_speculative_state=caps.recover_speculative_state,
        null_state_index=caps.null_state_index,
        **defaults,
    )


def _gdp_decode_ordinal_context_key(query_payload, config_payload, ordinal: int):
    del query_payload, config_payload
    validate_cuda_ordinal(ordinal, owner="GDP decode")
    return ()


@program_cache(scope="preparation", context_key=_gdp_decode_ordinal_context_key)
def compile_decode(query_payload, config_payload, ordinal: int):
    ordinal = validate_cuda_ordinal(ordinal, owner="GDP decode")
    payload = dict(query_payload)
    payload.setdefault("autotune_effort", "default")
    query = GdpDecodeQuery(**payload)
    config = GdpDecodeConfig.from_config(FrozenMapping(config_payload))
    TUNING.validate_query(query, None)
    TUNING.validate_config(query, config, None)
    from ._cute_kernels import compile_decode_kernels

    with cuda_device_context(ordinal):
        return compile_decode_kernels(query, config, ordinal)


@dataclass(frozen=True)
class _GdpDecodeState:
    query: GdpDecodeQuery
    layout: _Layout
    decode: object
    commit: object = None
    multi_commit: object = None

    @property
    def __b12x_dependencies__(self):
        return (self.decode, self.commit, self.multi_commit)

    @property
    def _index_dtype(self) -> torch.dtype:
        return getattr(torch, self.query.state_indices_dtype)

    def _check_binding(self, binding: Binding) -> None:
        if binding._state is not self.layout:
            raise ValueError("GDP decode binding belongs to another prepared layout")
        q = self.query
        if str(binding.a.dtype).removeprefix("torch.") != q.a_dtype:
            raise ValueError(
                f"GDP decode a dtype {binding.a.dtype} differs from prepared {q.a_dtype}"
            )
        if str(binding.b.dtype).removeprefix("torch.") != q.b_dtype:
            raise ValueError(
                f"GDP decode b dtype {binding.b.dtype} differs from prepared {q.b_dtype}"
            )
        if q.fused_gate:
            if (
                binding.A_log is None
                or str(binding.A_log.dtype).removeprefix("torch.") != q.a_log_dtype
            ):
                raise ValueError("GDP decode A_log dtype differs from preparation")
            if (
                binding.dt_bias is None
                or str(binding.dt_bias.dtype).removeprefix("torch.") != q.dt_bias_dtype
            ):
                raise ValueError("GDP decode dt_bias dtype differs from preparation")
        if binding.state_indices.dtype != self._index_dtype:
            raise ValueError(
                f"GDP decode state_indices dtype {binding.state_indices.dtype} "
                f"differs from prepared {self._index_dtype}"
            )

    def bind(self, **kwargs) -> Binding:
        binding = _bind(self.layout, **kwargs)
        self._check_binding(binding)
        return binding

    def run(
        self,
        binding: Binding,
        *,
        scale: float | None = None,
        eps: float = 1e-6,
        decay_lower_bound: float | None = None,
    ) -> torch.Tensor:
        self._check_binding(binding)
        scale_val, eps_val, lb_val = _check_run_scalars(scale, eps, decay_lower_bound)
        self.decode(binding, scale=scale_val, eps=eps_val, decay_lower_bound=lb_val)
        return binding.output

    def bind_commit(self, **kwargs) -> CommitBinding:
        return _bind_commit(self.layout, index_dtype=self._index_dtype, **kwargs)

    def run_commit(self, binding: CommitBinding) -> None:
        if self.commit is None:
            raise ValueError("commit requires Caps.recover_speculative_state=True")
        self.commit(binding)

    def bind_multi_layer_commit(self, **kwargs) -> MultiLayerCommitBinding:
        return _bind_multi_layer_commit(
            self.layout, index_dtype=self._index_dtype, **kwargs
        )

    def run_multi_layer_commit(self, binding: MultiLayerCommitBinding) -> None:
        if self.multi_commit is None:
            raise ValueError(
                "multi-layer commit requires Caps.recover_speculative_state=True"
            )
        self.multi_commit(binding)


def _compile_query_payload(query: GdpDecodeQuery) -> FrozenMapping:
    payload = query.to_dict()
    payload.pop("autotune_effort", None)
    # Compiled decode and commit kernels take sequence capacity dynamically at
    # launch time and never specialize on max_seqs, max_tokens, or
    # max_state_slots. Canonicalize valid bucket capacities so multi-bucket
    # plans share one CompileJob and @program_cache entry while invalid queries
    # keep their raw fields and fail closed in validation.
    if (
        type(query.heads) is int
        and query.heads > 0
        and type(query.max_width) is int
        and 0 < query.max_width <= MAX_WIDTH
        and type(query.max_seqs) is int
        and query.max_seqs > 0
        and type(query.max_tokens) is int
        and 0 < query.max_tokens <= query.max_seqs * query.max_width
        and type(query.max_state_slots) is int
        and query.max_state_slots > 0
        and query.max_seqs * query.heads * _MAX_TILES_V <= _CUDA_MAX_GRID_X
    ):
        payload["max_seqs"] = 1
        payload["max_tokens"] = 1
        payload["max_state_slots"] = 1
    return FrozenMapping(payload)


def plan(
    caps: Caps,
    *,
    invocation: FrozenMapping = FrozenMapping(),
    override: GdpDecodeConfig | None = None,
) -> Plan:
    """Declare GDP decode without compiling or allocating GPU storage."""
    if not isinstance(caps, Caps):
        raise TypeError("plan requires gdp_decode.Caps")
    invocation = FrozenMapping(invocation)
    query = _query_from_caps(caps, invocation)
    compile_payload = _compile_query_payload(query)

    def compile_jobs(config, device):
        del device
        return (
            CompileJob.create(
                "b12x.sequence.gdp_decode._preparation:compile_decode",
                compile_payload,
                FrozenMapping(TUNING.encode_config(config)),
                CompileJob.DEVICE_ORDINAL,
            ),
        )

    def memory(config, device):
        del device
        return MemoryRequirements(
            scratch=_scratch_layout(caps, config=config).scratch_specs()
        )

    def materialize(selection, device):
        ordinal = validate_materialize_ordinal(device, caps.device, owner="GDP decode")
        config = selection.config
        with cuda_device_context(ordinal):
            programs = compile_decode(
                compile_payload,
                FrozenMapping(TUNING.encode_config(config)),
                ordinal,
            )
            load_programs(programs)
        return _GdpDecodeState(query, _scratch_layout(caps, config=config), **programs)

    return Plan(
        contract=TUNING,
        query=query,
        invocation=invocation,
        override=override,
        _compile_jobs=compile_jobs,
        _memory_requirements=memory,
        _materialize=materialize,
        _device=caps.device,
    )


__all__ = ["compile_decode", "invocation_from_tensors", "plan"]
