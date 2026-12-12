"""Host launch contract for Trellis linear."""

from dataclasses import asdict, dataclass, field, fields

from b12x.preparation import Knob, ParameterBinding, ParameterSpace, TuningContract
from b12x.preparation._efficiency import AutotuneEffort, capture_autotune_effort


@dataclass(frozen=True, kw_only=True)
class TrellisQuery:
    max_rows: int
    in_features: int
    out_features: int
    input_dtype: str
    compute_dtype: str
    output_dtype: str
    codebook: str
    bits: int
    weight_layout: str = "native"
    pair_kind: str | None = None
    rate_axis: str | None = None
    output_mode: str = "functional"
    c_tmp_mode: str = "internal"
    transform_mode: str = "extension"
    gemm_output_provided: bool = False
    input_f16_provided: bool = False
    rotated_f16_provided: bool = False
    rotated_compute_provided: bool = False
    gemm_output_f16_provided: bool = False
    output_f16_provided: bool = False
    autotune_effort: str = field(default_factory=capture_autotune_effort)

    def __post_init__(self):
        object.__setattr__(
            self, "autotune_effort", AutotuneEffort(self.autotune_effort).value
        )


@dataclass(frozen=True, kw_only=True)
class TrellisConfig:
    backend: str
    block_rows: int
    tile_k: int
    tile_n: int

    @classmethod
    def from_config(cls, payload):
        return cls(**dict(payload))


def validate_query(query):
    if (
        query.max_rows <= 0
        or min(query.in_features, query.out_features) <= 0
        or query.in_features % 128
        or query.out_features % 128
        or query.input_dtype not in ("float16", "bfloat16")
        or query.compute_dtype not in ("float16", "bfloat16")
        or query.output_dtype != query.input_dtype
        or query.output_mode not in ("functional", "provided")
        or query.c_tmp_mode not in ("internal", "provided")
        or query.transform_mode not in ("extension", "supplied")
        or any(
            type(value) is not bool
            for value in (
                query.gemm_output_provided,
                query.input_f16_provided,
                query.rotated_f16_provided,
                query.rotated_compute_provided,
                query.gemm_output_f16_provided,
                query.output_f16_provided,
            )
        )
        or query.weight_layout not in ("native", "p24_k", "p24_n", "p33_k", "p33_n")
    ):
        raise ValueError(
            "Trellis plan requires positive BF16/FP16 rows, matching output dtype, "
            "128-aligned N/K, and supported output/workspace/transform semantics"
        )
    from b12x.moe._shared.trellis_codebooks import (
        normalize_codebook,
        validate_codebook_bits,
    )

    if normalize_codebook(query.codebook) != query.codebook or query.bits not in (
        2,
        3,
        4,
        5,
        6,
    ):
        raise ValueError(
            "Trellis queries require a canonical codebook and supported native rate"
        )
    validate_codebook_bits(query.codebook, query.bits)
    if query.weight_layout == "native":
        if query.pair_kind is not None or query.rate_axis is not None:
            raise ValueError("native Trellis layout cannot carry pair metadata")
        return
    pair_kind, rate_axis = query.weight_layout.split("_")
    if query.pair_kind != pair_kind.upper() or query.rate_axis != rate_axis:
        raise ValueError("Trellis pair layout and explicit pair/rate metadata differ")
    size = query.in_features if rate_axis == "k" else query.out_features
    if query.bits != 3 or size != 256 or query.codebook not in ("mcg", "lut_e4m3"):
        raise ValueError(
            "compact Trellis pairs require three stored bits per weight, a 256-channel "
            "rate axis, and the mcg or lut_e4m3 codebook"
        )


def _shared_memory_bytes(query, config):
    """Size the native dense allocation used by W4A16GemmKernel."""
    from b12x.moe._shared.kernels.w4a16.kernel.config import _reduction_shared_bytes

    stages = 4
    rows = ((config.block_rows + 15) // 16) * 16
    bits = 4 if query.rate_axis == "k" else query.bits
    weights = stages * config.tile_k * config.tile_n * bits // 8
    reduction = rows * (2 * config.tile_n + 16)
    bias = config.tile_n * 2
    weight_reduction = max(max(weights, reduction), min(weights, reduction) + bias)
    scales = stages * (config.tile_k // 32) * config.tile_n
    activations = stages * rows * config.tile_k * 2
    metadata = config.block_rows * 16
    return max(
        metadata + weight_reduction + scales + activations,
        metadata
        + _reduction_shared_bytes(config.tile_n, config.tile_k, config.block_rows == 8),
    )


def validate_config(query, config, device):
    from b12x.moe._shared.kernels.w4a16.kernel.config import (
        _w4a16_num_regs,
    )

    if (
        not isinstance(config, TrellisConfig)
        or config.backend != "cutedsl"
        or config.block_rows not in (8, 16, 32, 48, 64)
        or config.tile_k not in (64, 128)
        or config.tile_n not in (64, 128, 256)
    ):
        raise ValueError("invalid native Trellis launch decision")
    if query.weight_layout.endswith("_n") and config.tile_n != 256:
        raise ValueError("N-axis Trellis pairs require a complete 256-column tile")
    threads = config.tile_n * config.tile_k // 64
    if threads not in (128, 256):
        raise ValueError("Trellis requires 128 or 256 CTA threads")
    if (
        query.out_features % config.tile_n
        or query.in_features % config.tile_k
        or _shared_memory_bytes(query, config) > 101_376 - 512
    ):
        raise ValueError("native Trellis tile exceeds shape or shared-memory limits")
    _w4a16_num_regs(
        cta_threads=threads,
        cta_m_blocks=(config.block_rows + 15) // 16,
        cta_n_blocks=config.tile_n // 16,
        cta_k_blocks=config.tile_k // 16,
        uses_m_block_8=config.block_rows == 8,
        weight_layout="trellis_t256",
    )


def _better_wave_utilization(tasks_a: int, tasks_b: int, sms: int) -> bool:
    """Return whether tasks_a fills SM waves strictly better than tasks_b."""
    waves_a = (tasks_a + sms - 1) // sms
    waves_b = (tasks_b + sms - 1) // sms
    return tasks_a * waves_b > tasks_b * waves_a


def _first_valid_trellis_config(
    query: TrellisQuery,
    device,
    block_rows: int,
    tile_candidates: tuple[tuple[int, int], ...],
) -> TrellisConfig | None:
    for tile_k, tile_n in tile_candidates:
        if query.out_features % tile_n != 0 or query.in_features % tile_k != 0:
            continue
        candidate = TrellisConfig(
            backend="cutedsl",
            block_rows=block_rows,
            tile_k=tile_k,
            tile_n=tile_n,
        )
        try:
            validate_config(query, candidate, device)
        except ValueError:
            continue
        return candidate
    return None


def _sm121_wave_filling_default(query: TrellisQuery, device) -> TrellisConfig | None:
    """Select a decode or small-batch tile for SM121 (48-SM GB10).

    The generic M64/K64/N256 dense launch underfills SM121 on narrow-to-medium
    projections (4-16 CTAs for N=1024-4096) and runs 64-row MMA tiles even when
    max_rows <= 48 or 65 <= max_rows <= 96. First pick the smallest legal
    block_rows covering max_rows (up to 64) and the narrowest legal (tile_k,
    tile_n) whose CTA grid fits within one SM wave. When the projection spans
    more than one SM121 wave (out_features > sm_count * 256), keep a tight
    row tile (16/32/48/64 for M <= 64, 48 for 65 <= M <= 96, 64 for 97 <= M <= 128)
    and narrow tile_n only when doing so strictly improves SM wave utilization.
    """
    if (
        getattr(device, "compute_capability", None) != (12, 1)
        or device.sm_count <= 0
        or query.max_rows > 128
    ):
        return None
    sms = device.sm_count
    block_rows = next(
        (rows for rows in (8, 16, 32, 48, 64) if query.max_rows <= rows),
        64,
    )
    m_tiles = (query.max_rows + block_rows - 1) // block_rows
    tile_candidates = (
        ((64, 256),)
        if query.weight_layout.endswith("_n")
        else ((128, 64), (64, 128), (64, 256))
    )
    single_wave_tiles = tuple(
        (tile_k, tile_n)
        for tile_k, tile_n in tile_candidates
        if query.out_features % tile_n == 0
        and query.in_features % tile_k == 0
        and m_tiles * (query.out_features // tile_n) <= sms
    )
    single_wave = _first_valid_trellis_config(
        query, device, block_rows, single_wave_tiles
    )
    if single_wave is not None:
        return single_wave

    if query.out_features <= sms * 256:
        return None

    # Multi-wave wide projections (N > sms * 256): native m16n8k16 (block_rows>=16)
    # outperforms uses_m_block_8 once all SMs are saturated, and two M48 tiles cover
    # 65..96 rows with 25% fewer MMA rows than two M64 tiles.
    if query.max_rows <= 64:
        wide_block_rows = next(
            rows for rows in (16, 32, 48, 64) if query.max_rows <= rows
        )
        wide_m_tiles = 1
    elif query.max_rows <= 96:
        wide_block_rows = 48
        wide_m_tiles = 2
    else:
        wide_block_rows = 64
        wide_m_tiles = 2

    if query.weight_layout.endswith("_n"):
        wide_tiles: tuple[tuple[int, int], ...] = ((64, 256),)
    else:
        prefer_n128 = query.out_features % 256 != 0 or _better_wave_utilization(
            wide_m_tiles * (query.out_features // 128),
            wide_m_tiles * (query.out_features // 256),
            sms,
        )
        if prefer_n128:
            prefer_n64 = (
                wide_m_tiles == 1
                and wide_block_rows >= 32
                and _better_wave_utilization(
                    query.out_features // 64,
                    query.out_features // 128,
                    sms,
                )
            )
            wide_tiles = (
                ((128, 64), (64, 128), (64, 256))
                if prefer_n64
                else ((64, 128), (64, 256))
            )
        else:
            wide_tiles = ((64, 256), (64, 128))
    return _first_valid_trellis_config(query, device, wide_block_rows, wide_tiles)


def default_config(query, device):
    from b12x.moe._shared.kernels.w4a16.kernel.execution import (
        _trellis256_dense_launch_geometry,
    )

    if device is None:
        raise ValueError("Trellis launch selection requires the device SM count")
    sm121_default = _sm121_wave_filling_default(query, device)
    if sm121_default is not None:
        return sm121_default
    block_rows, (tile_k, tile_n) = _trellis256_dense_launch_geometry(
        size_m=query.max_rows,
        size_k=query.in_features,
        size_n=query.out_features,
        sms=device.sm_count,
    )
    if query.rate_axis == "n":
        tile_n = 256
    return TrellisConfig(
        backend="cutedsl", block_rows=block_rows, tile_k=tile_k, tile_n=tile_n
    )


def _validate_query(query, device) -> None:
    if not isinstance(query, TrellisQuery):
        raise TypeError("query must be TrellisQuery")
    validate_query(query)


def launch_options(query, config):
    return {
        "_moe_block_size": config.block_rows,
        "_force_tile_config": (config.tile_k, config.tile_n),
    }


def _tuning_parameters(query, device):
    # These axes are the native override domain; validate_config checks the
    # interdependent CTA-thread, register, shared-memory and packed-layout constraints.
    return ParameterSpace.create(
        TUNING.knobs,
        values={
            "tile_n": (256,) if query.weight_layout.endswith("_n") else (64, 128, 256),
        },
        autotune_effort=query.autotune_effort,
    )


TUNING = TuningContract(
    component_id="gemm.trellis_linear",
    query_schema_version=23,
    config_schema_version=22,
    semantic_version=1,
    query_fields=frozenset(field.name for field in fields(TrellisQuery)),
    config_fields=frozenset(field.name for field in fields(TrellisConfig)),
    encode_query=asdict,
    encode_config=asdict,
    decode_config=TrellisConfig.from_config,
    validate_query=_validate_query,
    validate_config=validate_config,
    default_config=default_config,
    candidate_contract_version=4,
    knobs=(
        Knob(name="backend", values=("cutedsl",), binding=ParameterBinding.COMPILE),
        Knob(
            name="block_rows",
            values=(8, 16, 32, 48, 64),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(name="tile_k", values=(64, 128), binding=ParameterBinding.COMPILE),
        Knob(name="tile_n", values=(64, 128, 256), binding=ParameterBinding.COMPILE),
    ),
    parameters=_tuning_parameters,
)
