"""Configuration contract for sparse MLA planning."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math

from b12x.preparation import (
    DeviceIdentity,
    FrozenMapping,
    Knob,
    ParameterBinding,
    ParameterSpace,
    TuningContract,
)
from b12x.preparation._efficiency import (
    AutotuneEffort,
    capture_autotune_effort,
    powers_of_two,
)

# Pure-Python copies of the decode launch-planning constants from
# ``b12x.attention._shared.mla.kernel`` so host/offline planning never imports
# CuTe-DSL or initializes CUDA.
_CAND_WINDOW = 64
_DSV4_H8_MAX_CHUNKS = 130
_CEIL_WAVES_MAX = 3
_DSV4_H16_MIN_BW_CHUNKS = 24
_DSV4_H16_MIN_BW_ROWS = 2
_DSV4_H16_H8_CTA_LIMIT = 256

_MODEL_TYPE_DSV4 = 0
_MODEL_TYPE_GLM_NSA = 1
_MODEL_TYPE_DSV41 = 3

_DEFAULT_SPLIT_LADDER_LIMIT = 5
_DEFAULT_DSV4_SPLIT_LADDER_LIMIT = 4


@dataclass(frozen=True, kw_only=True)
class SparseMlaQuery:
    mode: str
    dtype: str
    kv_dtype: str
    num_q_heads: int
    qk_head_dim: int
    v_head_dim: int
    max_q_rows: int
    max_width: int
    page_size: int
    model_type: int | None
    head_major_output: bool
    scale_format: int
    cache_record_bytes: int
    fp8_rope: bool
    latent_scale_per_token: bool
    has_attention_sink: bool
    cache_layout: str
    operation: str
    slot_dtype: str | None
    prefill_mg_enabled: bool
    max_batch: int = 0
    max_kv_rows: int = 0
    max_page_table_width: int = 0
    max_chunks_per_row: int = 0
    max_q_chunks: int = 0
    physical_block_size: int = 0
    physical_record_width: int = 0
    num_cache_blocks: int = 0
    max_physical_records: int = 0
    tp_size: int = 0
    use_cuda_graph: bool = False
    budget_max_splits: int | None = None
    budget_max_partial_rows: int | None = None
    pool_size: int = 0
    pool_topk: int = 0
    autotune_effort: AutotuneEffort = field(default_factory=capture_autotune_effort)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "autotune_effort", AutotuneEffort(self.autotune_effort)
        )

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["autotune_effort"] = self.autotune_effort.value
        return payload


# Pool-sizing fields size the caller cache storage and do not affect decode
# kernel selection, so they stay out of the selection key.
_POOL_FIELDS = frozenset(
    {
        "num_cache_blocks",
        "max_page_table_width",
        "max_physical_records",
    }
)
_KEY_FIELDS = frozenset(SparseMlaQuery.__dataclass_fields__) - _POOL_FIELDS


def _encode_query(query: SparseMlaQuery) -> dict[str, object]:
    return {
        name: value for name, value in query.to_dict().items() if name in _KEY_FIELDS
    }


@dataclass(frozen=True, kw_only=True)
class SparseMlaConfig:
    """Prepared decode split-count and DSV4 head-tile configuration."""

    num_splits: int | None = None
    dsv4_heads_per_block: int | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "num_splits": self.num_splits,
            "dsv4_heads_per_block": self.dsv4_heads_per_block,
        }

    @classmethod
    def from_config(cls, payload: FrozenMapping) -> "SparseMlaConfig":
        keys = set(payload)
        if keys == {"backend"}:
            backend = payload["backend"]
            if backend != "native":
                raise ValueError(f"unsupported legacy sparse MLA backend {backend!r}")
            return cls(num_splits=None, dsv4_heads_per_block=None)
        if keys != {"num_splits", "dsv4_heads_per_block"}:
            raise ValueError(
                "sparse MLA configs require exact num_splits and "
                "dsv4_heads_per_block fields"
            )
        num_splits = payload["num_splits"]
        if num_splits is not None and type(num_splits) is not int:
            raise TypeError("sparse MLA num_splits must be an integer or None")
        dsv4_hpb = payload["dsv4_heads_per_block"]
        if dsv4_hpb is not None and type(dsv4_hpb) is not int:
            raise TypeError(
                "sparse MLA dsv4_heads_per_block must be an integer or None"
            )
        return cls(num_splits=num_splits, dsv4_heads_per_block=dsv4_hpb)


def _is_decode_attention(query: SparseMlaQuery) -> bool:
    return query.operation == "attention" and query.mode == "decode"


def _num_chunks(query: SparseMlaQuery) -> int:
    return max(1, (int(query.max_width) + _CAND_WINDOW - 1) // _CAND_WINDOW)


def _split_capacity(query: SparseMlaQuery) -> int:
    capacity = _num_chunks(query)
    if int(query.max_chunks_per_row) > 0:
        capacity = min(capacity, int(query.max_chunks_per_row))
    if query.budget_max_splits is not None:
        capacity = min(capacity, int(query.budget_max_splits))
    if query.budget_max_partial_rows is not None:
        capacity = min(
            capacity,
            max(
                1,
                int(query.budget_max_partial_rows) // max(1, int(query.max_q_rows)),
            ),
        )
    return max(1, capacity)


def _resolved_model_type(query: SparseMlaQuery) -> int:
    if query.model_type is not None:
        return int(query.model_type)
    if int(query.qk_head_dim) == 512:
        return _MODEL_TYPE_DSV4
    if int(query.qk_head_dim) == 576:
        return _MODEL_TYPE_GLM_NSA
    return -1


def _dsv4_h16_eligible(query: SparseMlaQuery) -> bool:
    return (
        _is_decode_attention(query)
        and _resolved_model_type(query) == _MODEL_TYPE_DSV4
        and int(query.num_q_heads) > 0
        and int(query.num_q_heads) % 16 == 0
        and _num_chunks(query) <= _DSV4_H8_MAX_CHUNKS
    )


def _wave_balanced_num_splits(
    *, num_chunks: int, per_token_head: int, sm_count: int
) -> int:
    num_chunks = max(int(num_chunks), 1)
    per_token_head = max(int(per_token_head), 1)
    sm_count = max(int(sm_count), 1)
    if (per_token_head + sm_count - 1) // sm_count > _CEIL_WAVES_MAX:
        return 1
    chunks_per_block = 1
    best_gap = 2.0
    for cpb in range(1, num_chunks + 1):
        eff = (num_chunks + cpb - 1) // cpb
        active = per_token_head * eff
        ceil_w = (active + sm_count - 1) // sm_count
        if ceil_w > _CEIL_WAVES_MAX:
            continue
        waves = active / sm_count
        gap = ceil_w - waves
        if gap < best_gap - 1e-6 or (gap < best_gap + 1e-6 and cpb > chunks_per_block):
            best_gap = gap
            chunks_per_block = cpb
    return (num_chunks + chunks_per_block - 1) // chunks_per_block


def _dsv4_h16_auto(
    *,
    rows: int,
    heads: int,
    num_chunks: int,
    h8_num_splits: int,
    sm_count: int | None,
) -> bool:
    h8_ctas = rows * (heads // 8) * max(1, int(h8_num_splits))
    if sm_count is not None and sm_count <= 64:
        if num_chunks >= 128:
            return True
        if rows >= 8 and num_chunks > 2:
            return True
        if heads == 32 and sm_count == 48:
            if num_chunks == 2 and 13 <= rows <= 15:
                return True
            if num_chunks == 10 and h8_ctas > 2 * sm_count:
                return True
    if num_chunks >= _DSV4_H16_MIN_BW_CHUNKS and rows >= _DSV4_H16_MIN_BW_ROWS:
        return True
    if (
        sm_count is not None
        and num_chunks >= 2
        and h8_ctas > _CEIL_WAVES_MAX * sm_count
    ):
        return True
    return h8_ctas > _DSV4_H16_H8_CTA_LIMIT


def _dsv4_spark_short_gather_num_splits(
    *,
    rows: int,
    heads: int,
    num_chunks: int,
    sm_count: int | None,
    native_dsv4_h16: bool,
) -> int | None:
    if not native_dsv4_h16 or heads != 32 or sm_count is None or sm_count != 48:
        return None
    if num_chunks == 2 and 13 <= rows <= 15:
        return 1
    if num_chunks == 10:
        return {7: 2, 13: 4, 14: 3}.get(rows)
    return None


def _heuristic_num_splits(
    query: SparseMlaQuery,
    device: DeviceIdentity | None,
    *,
    dsv4_heads_per_block: int | None,
) -> int:
    rows = max(1, int(query.max_q_rows))
    heads = max(1, int(query.num_q_heads))
    num_chunks = _num_chunks(query)
    capacity = _split_capacity(query)
    sm_count = None if device is None else int(device.sm_count)
    model_type = _resolved_model_type(query)

    if model_type == _MODEL_TYPE_DSV4:
        if dsv4_heads_per_block == 16:
            hpb = 16
            native_dsv4_h16 = True
        elif dsv4_heads_per_block == 8:
            hpb = 8
            native_dsv4_h16 = False
        else:
            native_dsv4_h8 = heads % 8 == 0 and num_chunks <= _DSV4_H8_MAX_CHUNKS
            hpb = 8 if native_dsv4_h8 else 16
            native_dsv4_h16 = False
        preferred = _dsv4_spark_short_gather_num_splits(
            rows=rows,
            heads=heads,
            num_chunks=num_chunks,
            sm_count=sm_count,
            native_dsv4_h16=native_dsv4_h16,
        )
    elif model_type == _MODEL_TYPE_DSV41:
        hpb = 16 if heads % 16 == 0 else 8
        preferred = None
    else:
        hpb = 16
        preferred = None

    h_blocks = (heads + hpb - 1) // hpb
    if preferred is not None:
        splits = max(1, int(preferred))
    elif sm_count is not None and sm_count > 0:
        splits = _wave_balanced_num_splits(
            num_chunks=num_chunks,
            per_token_head=rows * h_blocks,
            sm_count=sm_count,
        )
    else:
        splits = 1
    return min(splits, capacity)


def _default_config(
    query: SparseMlaQuery, device: DeviceIdentity | None
) -> SparseMlaConfig:
    if not _is_decode_attention(query):
        return SparseMlaConfig(num_splits=None, dsv4_heads_per_block=None)
    sm_count = None if device is None else int(device.sm_count)
    if _dsv4_h16_eligible(query):
        h8_splits = _heuristic_num_splits(query, device, dsv4_heads_per_block=8)
        use_h16 = _dsv4_h16_auto(
            rows=max(1, int(query.max_q_rows)),
            heads=max(1, int(query.num_q_heads)),
            num_chunks=_num_chunks(query),
            h8_num_splits=h8_splits,
            sm_count=sm_count,
        )
        dsv4_hpb: int | None = 16 if use_h16 else 8
    else:
        dsv4_hpb = None
    splits = _heuristic_num_splits(query, device, dsv4_heads_per_block=dsv4_hpb)
    return SparseMlaConfig(num_splits=splits, dsv4_heads_per_block=dsv4_hpb)


def _validate_query(query: SparseMlaQuery, _device: DeviceIdentity | None) -> None:
    if not isinstance(query, SparseMlaQuery):
        raise TypeError("query must be SparseMlaQuery")
    if query.budget_max_splits is not None:
        if type(query.budget_max_splits) is not int or query.budget_max_splits <= 0:
            raise ValueError("sparse MLA budget_max_splits must be positive")
    if query.budget_max_partial_rows is not None:
        if (
            type(query.budget_max_partial_rows) is not int
            or query.budget_max_partial_rows < 0
        ):
            raise ValueError("sparse MLA budget_max_partial_rows must be non-negative")
    if _is_decode_attention(query):
        if (
            int(query.num_q_heads) <= 0
            or int(query.max_q_rows) <= 0
            or int(query.max_width) <= 0
        ):
            raise ValueError(
                "sparse MLA decode requires positive num_q_heads, max_q_rows, "
                "and max_width"
            )


def _validate_config(
    query: SparseMlaQuery,
    config: SparseMlaConfig,
    _device: DeviceIdentity | None,
) -> None:
    if not isinstance(config, SparseMlaConfig):
        raise TypeError("config must be SparseMlaConfig")
    if not _is_decode_attention(query):
        if config.num_splits is not None or config.dsv4_heads_per_block is not None:
            raise ValueError(
                "non-decode sparse MLA operations require num_splits=None and "
                "dsv4_heads_per_block=None"
            )
        return
    if type(config.num_splits) is not int or config.num_splits <= 0:
        raise ValueError("sparse MLA decode num_splits must be a positive integer")
    capacity = _split_capacity(query)
    if config.num_splits > capacity:
        raise ValueError(
            f"sparse MLA decode num_splits {config.num_splits} exceeds "
            f"capacity {capacity}"
        )
    if _dsv4_h16_eligible(query):
        if type(
            config.dsv4_heads_per_block
        ) is not int or config.dsv4_heads_per_block not in (8, 16):
            raise ValueError(
                "DSV4 H16-eligible sparse MLA decode requires "
                "dsv4_heads_per_block in (8, 16)"
            )
    elif config.dsv4_heads_per_block is not None:
        raise ValueError(
            "dsv4_heads_per_block is only supported for DSV4 decode shapes "
            "where H16 is structurally legal"
        )


def _split_ladder(capacity: int, *, anchor: int, limit: int) -> frozenset[int]:
    """Return a compact, deduplicated split ladder (<= limit) anchored at the heuristic."""
    capacity = max(1, int(capacity))
    anchor = max(1, min(int(anchor), capacity))
    limit = max(1, int(limit))
    pows = sorted(powers_of_two(capacity))
    chosen = {anchor}
    if len(chosen) < limit:
        chosen.add(1)
    if len(chosen) < limit:
        chosen.add(pows[-1])
    if len(chosen) < limit:
        log_anchor = math.log2(anchor)
        remaining = sorted(
            (value for value in pows if value not in chosen),
            key=lambda value: (abs(math.log2(value) - log_anchor), -value),
        )
        for value in remaining:
            if len(chosen) >= limit:
                break
            chosen.add(value)
    return frozenset(chosen)


def _tuning_parameters(
    query: SparseMlaQuery, device: DeviceIdentity | None
) -> ParameterSpace:
    if not _is_decode_attention(query):
        return ParameterSpace.create(
            TUNING.knobs,
            values={"num_splits": (None,), "dsv4_heads_per_block": (None,)},
            autotune_effort=query.autotune_effort,
        )
    capacity = _split_capacity(query)
    if _dsv4_h16_eligible(query):
        default_cfg = _default_config(query, device)
        anchor_h8 = (
            default_cfg.num_splits
            if default_cfg.dsv4_heads_per_block == 8
            and default_cfg.num_splits is not None
            else _heuristic_num_splits(query, device, dsv4_heads_per_block=8)
        )
        anchor_h16 = (
            default_cfg.num_splits
            if default_cfg.dsv4_heads_per_block == 16
            and default_cfg.num_splits is not None
            else _heuristic_num_splits(query, device, dsv4_heads_per_block=16)
        )
        allowed_by_hpb = {
            8: _split_ladder(
                capacity, anchor=anchor_h8, limit=_DEFAULT_DSV4_SPLIT_LADDER_LIMIT
            ),
            16: _split_ladder(
                capacity, anchor=anchor_h16, limit=_DEFAULT_DSV4_SPLIT_LADDER_LIMIT
            ),
        }
        return ParameterSpace.create(
            TUNING.knobs,
            values={
                "num_splits": range(1, capacity + 1),
                "dsv4_heads_per_block": (8, 16),
            },
            autotune_effort=query.autotune_effort,
            efficiency_predicates=(
                lambda p, by_hpb=allowed_by_hpb: p["num_splits"]
                in by_hpb[p["dsv4_heads_per_block"]],
            ),
        )
    anchor = _default_config(query, device).num_splits
    assert anchor is not None
    allowed_splits = _split_ladder(
        capacity, anchor=anchor, limit=_DEFAULT_SPLIT_LADDER_LIMIT
    )
    return ParameterSpace.create(
        TUNING.knobs,
        values={
            "num_splits": range(1, capacity + 1),
            "dsv4_heads_per_block": (None,),
        },
        autotune_effort=query.autotune_effort,
        efficiency_predicates=(
            lambda p, splits=allowed_splits: p["num_splits"] in splits,
        ),
    )


TUNING = TuningContract(
    component_id="attention.sparse_mla",
    query_schema_version=23,
    config_schema_version=23,
    candidate_contract_version=4,
    query_fields=_KEY_FIELDS,
    config_fields=frozenset({"num_splits", "dsv4_heads_per_block"}),
    encode_query=_encode_query,
    encode_config=SparseMlaConfig.to_dict,
    decode_config=SparseMlaConfig.from_config,
    validate_query=_validate_query,
    validate_config=_validate_config,
    default_config=_default_config,
    knobs=(
        Knob(name="num_splits", values=None, binding=ParameterBinding.COMPILE),
        Knob(
            name="dsv4_heads_per_block",
            values=None,
            binding=ParameterBinding.COMPILE,
        ),
    ),
    parameters=_tuning_parameters,
)


__all__ = ["SparseMlaConfig", "SparseMlaQuery", "TUNING"]
