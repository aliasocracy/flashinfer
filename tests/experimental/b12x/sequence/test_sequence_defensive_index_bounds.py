"""CUDA boundary tests for defensive index clamping in gdn_decode and engram."""

from __future__ import annotations

import torch

from b12x.preparation import PreparationSession, PreparedCall, require_prepared
from b12x.sequence import engram
from b12x.sequence import gdn_decode as gdn
from b12x.sequence.engram import _impl as engram_impl
from b12x.sequence.engram.reference import hash_reference
from tests.experimental.b12x.conftest import require_b12x


def _randn(
    shape: tuple[int, ...],
    *,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    scale: float = 0.25,
) -> torch.Tensor:
    return (
        torch.randn(shape, dtype=torch.float32, device=device)
        .mul_(scale)
        .to(dtype)
        .contiguous()
    )


def test_gdn_decode_triton_kda_clamps_out_of_range_accepted_tokens() -> None:
    device = require_b12x()
    torch.manual_seed(17)
    heads, columns, max_seqs, max_tokens = 2, 3, 2, 4
    state_slots = max_seqs * columns + 1
    caps = gdn.Caps(
        device=device,
        max_tokens=max_tokens,
        max_seqs=max_seqs,
        max_state_slots=state_slots,
        key_heads=heads,
        value_heads=heads,
        state_index_columns=columns,
        state_dtype=torch.float32,
        gate_activation="sigmoid",
    )
    # Surround the active state_indices view with poisoned rows so any unclamped
    # accepted_column (< 0 or >= columns) reads an out-of-range slot index.
    state_slab = torch.full(
        (max_seqs + 2, columns), -99999999, dtype=torch.int64, device=device
    )
    state_slab[1 : 1 + max_seqs].copy_(
        torch.arange(max_seqs * columns, dtype=torch.int64, device=device).view(
            max_seqs, columns
        )
    )
    state_indices = state_slab[1 : 1 + max_seqs]
    init_state = _randn(
        (state_slots, heads, 128, 128),
        device=device,
        dtype=torch.float32,
        scale=0.1,
    )
    args = {
        "mixed_qkv": _randn((max_tokens, caps.packed_qkv_width), device=device),
        "raw_g": _randn((max_tokens, heads, 128), device=device),
        "raw_beta": _randn((max_tokens, heads), device=device),
        "z": _randn((max_tokens, heads, 128), device=device),
        "A_log": _randn((heads,), device=device, dtype=torch.float32, scale=0.1),
        "dt_bias": _randn((heads, 128), device=device, dtype=torch.float32, scale=0.1),
        "norm_weight": (
            1.0 + _randn((128,), device=device, dtype=torch.float32, scale=0.05)
        ).contiguous(),
        "recurrent_state": init_state.clone(),
        "query_start_loc": torch.tensor([0, 2, 4], dtype=torch.int32, device=device),
        "num_accepted_tokens": torch.tensor(
            [1, columns], dtype=torch.int32, device=device
        ),
        "state_indices": state_indices,
        "num_seqs": torch.tensor([max_seqs], dtype=torch.int32, device=device),
        "num_tokens": torch.tensor([max_tokens], dtype=torch.int32, device=device),
        "output": torch.full(
            (max_tokens, heads, 128), float("nan"), dtype=torch.bfloat16, device=device
        ),
    }
    plan = gdn.plan(
        caps,
        invocation=gdn.invocation_from_tensors(caps, **args),
        override=gdn.GdnConfig(backend="triton", recurrent_block_v=32),
    )

    def prepare_call(state):
        (spec,) = state.layout.scratch_specs()
        binding = state.bind_kda(
            scratch=torch.empty(spec.shape, dtype=spec.dtype, device=device), **args
        )
        orig_state = binding.recurrent_state.clone()
        orig_out = binding.output.clone()

        def reset():
            binding.recurrent_state.copy_(orig_state)
            binding.output.copy_(orig_out)

        return PreparedCall(
            run=lambda: state.run(binding, lower_bound=-5.0),
            output=binding.output,
            reset=reset,
            restore=reset,
        )

    with PreparationSession(
        device=device, autotune=False, compile_workers=2
    ) as session:
        with session.prepare(
            (plan.request(name="kda-bounds", prepare_call=prepare_call),)
        ):
            state = require_prepared(plan, "attention.gdn")
            (spec,) = state.layout.scratch_specs()
            binding = gdn.bind_kda(
                plan,
                scratch=torch.empty(spec.shape, dtype=spec.dtype, device=device),
                **args,
            )

            # Reference run with legal boundary values [1, columns].
            binding.recurrent_state.copy_(init_state)
            binding.output.fill_(float("nan"))
            binding.num_accepted_tokens.copy_(
                torch.tensor([1, columns], dtype=torch.int32, device=device)
            )
            state.run(binding, lower_bound=-5.0)
            torch.cuda.synchronize(device)
            ref_out = binding.output.clone()
            ref_state = binding.recurrent_state.clone()

            # Out-of-range values [0, columns + 3] must clamp to [1, columns].
            binding.recurrent_state.copy_(init_state)
            binding.output.fill_(float("nan"))
            binding.num_accepted_tokens.copy_(
                torch.tensor([0, columns + 3], dtype=torch.int32, device=device)
            )
            state.run(binding, lower_bound=-5.0)
            torch.cuda.synchronize(device)

            assert torch.equal(binding.output, ref_out)
            assert torch.equal(binding.recurrent_state, ref_state)


def test_gdn_decode_cute_qwen_clamps_out_of_range_accepted_tokens() -> None:
    device = require_b12x()
    torch.manual_seed(29)
    key_heads, value_heads, columns, max_seqs, max_tokens = 8, 24, 3, 2, 4
    state_slots = max_seqs * columns + 1
    caps = gdn.Caps(
        device=device,
        max_tokens=max_tokens,
        max_seqs=max_seqs,
        max_state_slots=state_slots,
        key_heads=key_heads,
        value_heads=value_heads,
        state_index_columns=columns,
        state_dtype=torch.float32,
        gate_activation="sigmoid",
        decay_mode=None,
        qk_l2norm=True,
    )
    state_slab = torch.full(
        (max_seqs + 2, columns), -99999999, dtype=torch.int64, device=device
    )
    state_slab[1 : 1 + max_seqs].copy_(
        torch.arange(max_seqs * columns, dtype=torch.int64, device=device).view(
            max_seqs, columns
        )
    )
    state_indices = state_slab[1 : 1 + max_seqs]
    init_state = _randn(
        (state_slots, value_heads, 128, 128),
        device=device,
        dtype=torch.float32,
        scale=0.1,
    )
    tensors = {
        "mixed_qkv": _randn((max_tokens, caps.packed_qkv_width), device=device),
        "a": _randn((max_tokens, value_heads), device=device),
        "b": _randn((max_tokens, value_heads), device=device),
        "z": _randn((max_tokens, value_heads, 128), device=device),
        "A_log": _randn((value_heads,), device=device, dtype=torch.float32, scale=0.1),
        "dt_bias": _randn(
            (value_heads,), device=device, dtype=torch.float32, scale=0.1
        ),
        "norm_weight": (
            1.0 + _randn((128,), device=device, dtype=torch.bfloat16, scale=0.05)
        ).contiguous(),
        "recurrent_state": init_state.clone(),
        "query_start_loc": torch.tensor([0, 2, 4], dtype=torch.int32, device=device),
        "num_accepted_tokens": torch.tensor(
            [1, columns], dtype=torch.int32, device=device
        ),
        "state_indices": state_indices,
        "num_seqs": torch.tensor([max_seqs], dtype=torch.int32, device=device),
        "num_tokens": torch.tensor([max_tokens], dtype=torch.int32, device=device),
        "output": torch.full(
            (max_tokens, value_heads, 128),
            float("nan"),
            dtype=torch.bfloat16,
            device=device,
        ),
    }
    plan = gdn.plan(caps, invocation=gdn.invocation_from_tensors(caps, **tensors))

    def prepare_call(state):
        (spec,) = state.layout.scratch_specs()
        tensors["scratch"] = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        binding = state.bind(**tensors)
        orig_state = binding.recurrent_state.clone()
        orig_out = binding.output.clone()

        def restore():
            binding.recurrent_state.copy_(orig_state)
            binding.output.copy_(orig_out)

        return PreparedCall(run=lambda: state.run(binding), restore=restore)

    with PreparationSession(
        device=device, autotune=False, compile_workers=2
    ) as session:
        with session.prepare(
            (plan.request(name="gdn-bounds", prepare_call=prepare_call),)
        ):
            binding = gdn.bind(plan, **tensors)

            binding.recurrent_state.copy_(init_state)
            binding.output.fill_(float("nan"))
            binding.num_accepted_tokens.copy_(
                torch.tensor([1, columns], dtype=torch.int32, device=device)
            )
            gdn.run(binding)
            torch.cuda.synchronize(device)
            ref_out = binding.output.clone()
            ref_state = binding.recurrent_state.clone()

            binding.recurrent_state.copy_(init_state)
            binding.output.fill_(float("nan"))
            binding.num_accepted_tokens.copy_(
                torch.tensor([0, columns + 3], dtype=torch.int32, device=device)
            )
            gdn.run(binding)
            torch.cuda.synchronize(device)

            assert torch.equal(binding.output, ref_out)
            assert torch.equal(binding.recurrent_state, ref_state)


def test_engram_hash_guards_negative_request_slots() -> None:
    device = require_b12x()
    tokens = 6
    geometry = engram.build_geometry(base_table_size=101, compressed_vocab_size=32)
    caps = engram.Caps(
        device=device,
        max_tokens=tokens,
        max_seqs=2,
        max_requests=4,
        vocab_size=32,
        layer_id=1,
        tp_rank=0,
        tp_size=2,
    )
    plan = engram.plan(
        caps,
        token_map=list(range(32)),
        geometry=geometry,
        invocation={},
    )
    # Place non-sentinel tokens immediately before committed_history so an
    # unguarded negative slot (-1) reads [17, 17, 17] instead of treating
    # lookback positions as missing (-1 -> PAD).
    history_slab = torch.full((6, 3), 17, dtype=torch.int64, device=device)
    history_slab[2:] = torch.tensor(
        [[-1, -1, -1], [4, 5, 6], [7, -1, 9], [10, 11, 12]],
        dtype=torch.int64,
        device=device,
    )
    committed_history = history_slab[2:]
    inputs = dict(
        scratch=torch.empty((4096,), dtype=torch.uint8, device=device),
        token_ids=torch.tensor(
            [1, 13, 14, 15, 16, 17], dtype=torch.int64, device=device
        ),
        token_mask=torch.ones(tokens, dtype=torch.bool, device=device),
        query_start_loc=torch.tensor([0, 3, 6], dtype=torch.int32, device=device),
        request_slots=torch.tensor([0, 1], dtype=torch.int32, device=device),
        committed_history=committed_history,
        num_seqs=torch.tensor([2], dtype=torch.int32, device=device),
        num_tokens=torch.tensor([tokens], dtype=torch.int32, device=device),
        hash_ids=torch.empty((tokens, 24), dtype=torch.int64, device=device),
    )

    def prepare_call(state):
        spec = state.scratch_specs()[0]
        inputs["scratch"] = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        before = inputs["hash_ids"].clone()
        binding = engram_impl._bind_state(state, **inputs)
        return PreparedCall(
            run=lambda: state.run(binding, tokens),
            restore=lambda: inputs["hash_ids"].copy_(before),
        )

    with PreparationSession(
        device=device, autotune=False, compile_workers=2
    ) as session:
        with session.prepare(
            (plan.request(name="engram-neg-slot", prepare_call=prepare_call),)
        ):
            binding = engram.bind(plan, **inputs)

            # Slot -1 for seq 0 must behave identically to an empty [-1, -1, -1]
            # history row (slot 0) and must not read poisoned history_slab[1].
            binding.request_slots.copy_(
                torch.tensor([-1, 1], dtype=torch.int32, device=device)
            )
            binding.hash_ids.fill_(-99)
            engram.run(binding)
            torch.cuda.synchronize(device)
            neg_slot_hashes = binding.hash_ids.clone()

            expected = hash_reference(
                [1, 13, 14, 15, 16, 17],
                [True] * tokens,
                [0, 3, 6],
                [0, 1],
                committed_history.cpu().tolist(),
                list(range(32)),
                binding._state.geometry,
                1,
            )
            assert torch.equal(
                neg_slot_hashes,
                torch.tensor(expected, dtype=torch.int64, device=device),
            )
