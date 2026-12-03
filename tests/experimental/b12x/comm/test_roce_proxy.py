"""Transport configuration must preserve the fabric's DSCP/ECN marking."""

import pytest

from b12x.comm.roce._proxy import _traffic_class


@pytest.mark.parametrize(
    "override,nccl,expected",
    [
        (None, None, 0),
        (None, "106", 106),
        ("194", "106", 194),
        ("0", "106", 0),
        ("0x6a", None, 106),
        ("255", None, 255),
    ],
)
def test_traffic_class_precedence(monkeypatch, override, nccl, expected):
    for name, value in (("B12X_ROCE_TRAFFIC_CLASS", override), ("NCCL_IB_TC", nccl)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    assert _traffic_class() == expected


@pytest.mark.parametrize("name", ["B12X_ROCE_TRAFFIC_CLASS", "NCCL_IB_TC"])
@pytest.mark.parametrize("value", ["", "-1", "256", "106x", "1.5"])
def test_invalid_traffic_class_rejected(monkeypatch, name, value):
    monkeypatch.delenv("B12X_ROCE_TRAFFIC_CLASS", raising=False)
    monkeypatch.setenv("NCCL_IB_TC", "106")
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        _traffic_class()


def test_route_table_matches_native_peer_rail_pair_order():
    from b12x.comm.roce._proxy import Proxy

    class Native:
        def roce_blob_bytes(self):
            return 4

        def roce_connect(self, ctx, blobs, size, table, rails):
            assert ctx == 123
            assert blobs.raw == b"aaaabbbbcccc"
            assert size == 12 and rails == 2
            assert list(table) == [0, 0, 0, 0, 0, 1, 2, 3, 1, 0, 3, 2]
            return 0

    proxy = Proxy.__new__(Proxy)
    proxy._ctx = 123
    proxy._lib = Native()
    proxy.world_size, proxy.rank = 3, 0
    try:
        proxy.connect(
            [b"aaaa", b"bbbb", b"cccc"], [[], [(0, 1), (2, 3)], [(1, 0), (3, 2)]]
        )
        with pytest.raises(RuntimeError, match="rails"):
            proxy.connect([b"aaaa", b"bbbb", b"cccc"], [[], [(0, 1)], [(1, 0), (3, 2)]])
    finally:
        proxy._ctx = None


def test_ring_route_table_leaves_non_neighbors_unconnected():
    from b12x.comm.roce._proxy import Proxy

    class Native:
        def roce_blob_bytes(self):
            return 4

        def roce_connect(self, ctx, blobs, size, table, rails):
            assert ctx == 123 and size == 16 and rails == 2
            assert list(table) == [0, 0, 0, 0, 0, 1, 2, 3, 0, 0, 0, 0, 1, 0, 3, 2]
            return 0

    proxy = Proxy.__new__(Proxy)
    proxy._ctx, proxy._lib = 123, Native()
    proxy.world_size, proxy.rank, proxy.ring = 4, 0, True
    blobs = [b"aaaa", b"bbbb", b"cccc", b"dddd"]
    routes = [[], [(0, 1), (2, 3)], [], [(1, 0), (3, 2)]]
    try:
        proxy.connect(blobs, routes)
        routes[2] = [(0, 0), (1, 1)]
        with pytest.raises(RuntimeError, match="non-neighbors"):
            proxy.connect(blobs, routes)
    finally:
        proxy._ctx = None


def test_layout_places_two_shot_area_after_control():
    """The two-shot area follows the control record; without one the region is unchanged."""
    from b12x.comm.roce._proxy import Layout, load

    try:
        load()
    except RuntimeError as exc:  # no C compiler or libibverbs headers
        pytest.skip(str(exc))
    plain = Layout(4, 2 << 20)
    assert plain.pipe_bytes == 0 and plain.total_bytes == plain.pipe_send_off
    piped = Layout(4, 2 << 20, 64 << 20)
    assert piped.ctrl_off == plain.ctrl_off
    assert piped.pipe_send_off >= piped.ctrl_off + 4096
    assert piped.pipe_recv_off == piped.pipe_send_off + (64 << 20)
    assert piped.shard_cap == 16 << 20
    assert piped.pipe_flag_off == piped.pipe_recv_off + 4 * 2 * piped.shard_cap
    flags = 2 * 4 * piped.max_chunks * 2 * piped.flag_stride
    assert piped.total_bytes == piped.pipe_flag_off + flags
    # Uneven shards round up to whole pages.
    assert Layout(3, 2 << 20, 4096 * 5).shard_cap == 8192
    with pytest.raises(ValueError):
        Layout(4, 2 << 20, 1000)


def test_layout_places_variable_length_area_after_two_shot():
    """Two receive rows per rank and slot, then per-slot chunk flags; without one, nothing changes."""
    from b12x.comm.roce._proxy import ABI_VERSION, Layout, load

    try:
        lib = load()
    except RuntimeError as exc:  # no C compiler or libibverbs headers
        pytest.skip(str(exc))
    assert lib.roce_abi_version() == ABI_VERSION == 14
    piped = Layout(4, 2 << 20, 64 << 20)
    assert piped.varlen_bytes == 0
    assert piped.varlen_recv_off == piped.varlen_flag_off == piped.total_bytes
    varlen = Layout(4, 2 << 20, 64 << 20, 8 << 20)
    assert varlen.pipe_flag_off == piped.pipe_flag_off
    assert varlen.varlen_recv_off == piped.total_bytes
    assert varlen.varlen_flag_off == varlen.varlen_recv_off + 2 * 4 * (8 << 20)
    flags = 2 * 4 * varlen.varlen_max_chunks * 2 * varlen.flag_stride
    assert varlen.total_bytes == varlen.varlen_flag_off + flags
    # Without a two-shot area the variable-length one follows the control record.
    alone = Layout(2, 4096, 0, 4096)
    assert alone.varlen_recv_off == alone.pipe_send_off == alone.ctrl_off + 4096
    for bad in (1000, (1 << 32) + 4096):
        with pytest.raises(ValueError):
            Layout(4, 2 << 20, 0, bad)


def test_roce_create_with_gids_validates_inputs():
    """``roce_create_with_gids`` rejects NULL or out-of-range GID indices before opening HCAs."""
    import ctypes

    from b12x.comm.roce._proxy import Layout, load

    try:
        lib = load()
    except RuntimeError as exc:  # no C compiler or libibverbs headers
        pytest.skip(str(exc))
    layout = Layout(2, 4096)
    names = (ctypes.c_char_p * 2)(b"roce0", b"roce1")
    err = ctypes.create_string_buffer(512)

    ctx = lib.roce_create_with_gids(
        2, 0, names, 2, None, 0, 1, None, layout.total_bytes, 4096, 0, 0, err, len(err)
    )
    assert not ctx
    assert b"invalid roce runtime geometry" in err.value

    for bad in (-1, 256):
        gids = (ctypes.c_int * 2)(3, bad)
        ctx = lib.roce_create_with_gids(
            2,
            0,
            names,
            2,
            gids,
            0,
            1,
            None,
            layout.total_bytes,
            4096,
            0,
            0,
            err,
            len(err),
        )
        assert not ctx
        assert f"invalid roce gid index {bad} for HCA 1".encode() in err.value

        # The uniform ``roce_create`` wrapper delegates to ``roce_create_with_gids``.
        ctx = lib.roce_create(
            2,
            0,
            names,
            2,
            bad,
            0,
            1,
            None,
            layout.total_bytes,
            4096,
            0,
            0,
            err,
            len(err),
        )
        assert not ctx
        assert f"invalid roce gid index {bad} for HCA 0".encode() in err.value


def test_proxy_rejects_mismatched_gid_index_sequence():
    from b12x.comm.roce._proxy import Proxy

    with pytest.raises(ValueError, match="gid_index has 1 entries for 2 HCAs"):
        Proxy(
            world_size=2,
            rank=0,
            hca_names=("roce0", "roce1"),
            gid_index=(3,),
            region_ptr=0,
            region_bytes=4096,
            slot_bytes=4096,
        )


def test_ring_bidir_opcodes_credits_bounds_and_fault_guards(tmp_path):
    """Real C proxy checks: ABI 14, full 10x10 credits, W=3..16 bounds, arrival, and guards."""
    import shutil
    import subprocess
    from pathlib import Path

    from b12x.comm.roce import _ring_scatter_gather_cute as rsg
    from b12x.comm.roce._proxy import ABI_VERSION

    assert ABI_VERSION == 14
    assert rsg.KIND_RING_RS == 7
    assert rsg.KIND_RING_AG == 8
    assert rsg.KIND_RING_RSAG == 9

    compiler = shutil.which("cc") or shutil.which("gcc")
    if compiler is None:
        pytest.skip("RoCE proxy C checks require a C compiler")
    proxy_src = Path(rsg.__file__).with_name("_roce_proxy.c")
    harness = tmp_path / "check_ring_bidir.c"
    binary = tmp_path / "check_ring_bidir"
    harness.write_text(
        r"""
#include ROCE_PROXY_SOURCE
#include <assert.h>

static void check_unknown_kind(uint32_t kind) {
  uint32_t control[ROCE_CTRL_BYTES / sizeof(uint32_t)] = {0};
  roce_ctx_t ctx = {0};
  ctx.world = 4;
  ctx.rank = 0;
  ctx.region = (uint8_t*)control;
  ctx.last_seq = 0;
  control[CTRL_SEQ] = 1;
  control[CTRL_SLOT_KIND + 1] = kind;
  atomic_init(&ctx.running, 1);
  atomic_init(&ctx.failed, 0);
  proxy_main(&ctx);
  assert(roce_failed(&ctx));
  assert(strstr(roce_error(&ctx), "unknown op kind") != NULL);
}

int main(void) {
  assert(ROCE_ABI_VERSION == 14);
  assert(RING_WINDOW == 16);
  assert(sizeof(roce_blob_t) == 1176);
  assert(ROCE_RESERVE_OPS < ROCE_RELAY_OPS);
  assert(ROCE_RELAY_OPS * 3u + ROCE_MAX_PEERS * RING_WINDOW <= ROCE_SEND_DEPTH);
  assert(RING2_MAX_OUTSTANDING * RING2_SIGNAL_STRIDE * 2u + (RING2_SIGNAL_STRIDE - 1u) * 2u +
             ROCE_RELAY_OPS * 3u + 4u * RING_WINDOW <=
         ROCE_SEND_DEPTH);
  // 1-hop ring ops distribute at most ROCE_MAX_CHUNKS ops across ROCE_MAX_LANES per phase
  // (up to 32 ops/lane for fused RS+AG), well under ROCE_RESERVE_OPS on default 4-lane QPs.
  assert(2u * (ROCE_MAX_CHUNKS / ROCE_MAX_LANES) < ROCE_RESERVE_OPS);
  assert(KIND_ONESHOT == 0);
  assert(KIND_TWOSHOT == 1);
  assert(KIND_VARLEN == 2);
  assert(KIND_REDUCE_SCATTER == 3);
  assert(KIND_GATHER_SHARDS == 4);
  assert(KIND_RING2_STEP1 == 5u);
  assert(KIND_RING2_STEP2 == 6u);
  assert(KIND_RING_RS == 7);
  assert(KIND_RING_AG == 8);
  assert(KIND_RING_RSAG == 9);

  // kind_phases() and kind_1hop() cover all valid opcodes and reject unknown kind 10.
  assert(kind_phases(KIND_ONESHOT) == 0u);
  assert(kind_phases(KIND_TWOSHOT) == (PIPE_PHASE_RS | PIPE_PHASE_AG));
  assert(kind_phases(KIND_VARLEN) == 0u);
  assert(kind_phases(KIND_REDUCE_SCATTER) == PIPE_PHASE_RS);
  assert(kind_phases(KIND_GATHER_SHARDS) == PIPE_PHASE_AG);
  assert(kind_phases(KIND_RING2_STEP1) == 0u);
  assert(kind_phases(KIND_RING2_STEP2) == 0u);
  assert(kind_phases(KIND_RING_RS) == PIPE_PHASE_RS);
  assert(kind_phases(KIND_RING_AG) == PIPE_PHASE_AG);
  assert(kind_phases(KIND_RING_RSAG) == (PIPE_PHASE_RS | PIPE_PHASE_AG));
  assert(kind_phases(10u) == 0u);
  for (uint32_t k = 0; k <= 10u; k++) {
    assert(kind_1hop(k) == (k >= KIND_RING_RS && k <= KIND_RING_RSAG));
  }
  check_unknown_kind(10u);

  // Full 10x10 credit_phases(prev, kind) truth table across opcodes 0..9.
  const uint32_t R = CREDIT_RS;
  const uint32_t A = CREDIT_AG;
  const uint32_t expect_credit[10][10] = {
      /* 0 ONESHOT       */ {0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
      /* 1 TWOSHOT       */ {0, 0, 0, 0, A, 0, 0, R, A, R},
      /* 2 VARLEN        */ {0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
      /* 3 REDUCE_SCATTER*/ {0, R, 0, R, 0, 0, 0, R, A, R},
      /* 4 GATHER_SHARDS */ {0, 0, 0, 0, A, 0, 0, R, A, R},
      /* 5 RING2_STEP1   */ {0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
      /* 6 RING2_STEP2   */ {0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
      /* 7 RING_RS       */ {0, R, 0, R, A, 0, 0, R, 0, R},
      /* 8 RING_AG       */ {0, R, 0, R, A, 0, 0, 0, A, 0},
      /* 9 RING_RSAG     */ {0, R, 0, R, A, 0, 0, 0, A, 0},
  };
  for (uint32_t p = 0; p < 10u; p++) {
    for (uint32_t k = 0; k < 10u; k++) {
      assert(credit_phases(p, k) == expect_credit[p][k]);
    }
  }
  // Explicit spot checks on key same-family, cross-family, and ring2 transitions.
  assert(credit_phases(KIND_RING_RS, KIND_RING_RS) == CREDIT_RS);
  assert(credit_phases(KIND_RING_RS, KIND_RING_RSAG) == CREDIT_RS);
  assert(credit_phases(KIND_RING_AG, KIND_RING_AG) == CREDIT_AG);
  assert(credit_phases(KIND_RING_RSAG, KIND_RING_AG) == CREDIT_AG);
  assert(credit_phases(KIND_RING_RSAG, KIND_RING_RSAG) == 0u);
  assert(credit_phases(KIND_RING_RSAG, KIND_RING_RS) == 0u);
  assert(credit_phases(KIND_RING_AG, KIND_RING_RS) == 0u);
  assert(credit_phases(KIND_RING_AG, KIND_RING_RSAG) == 0u);
  assert(credit_phases(KIND_RING2_STEP1, KIND_RING_RS) == 0u);
  assert(credit_phases(KIND_RING2_STEP2, KIND_RING_RSAG) == 0u);
  assert(credit_phases(KIND_RING_RS, KIND_RING2_STEP1) == 0u);
  assert(credit_phases(KIND_RING_AG, KIND_RING2_STEP2) == 0u);

  // ring_dir_shard_bounds() contiguous, non-overlapping coverage across W = 3..16,
  // including odd W, non-divisible pack counts, and degenerate nbytes == 16 (total == 1).
  for (int W = 3; W <= 16; W++) {
    roce_ctx_t ctx = {0};
    ctx.world = W;
    uint32_t totals[] = {1u, (uint32_t)W, (uint32_t)(2 * W * 3 + 5), (uint32_t)(2 * W * 17)};
    for (size_t ti = 0; ti < sizeof(totals) / sizeof(totals[0]); ti++) {
      uint32_t total = totals[ti];
      uint32_t half_p = total / 2u;
      for (int dir = 0; dir < 2; dir++) {
        uint32_t expect = dir == 0 ? 0u : half_p;
        for (int sh = 0; sh < W; sh++) {
          uint32_t first = 0, end = 0;
          ring_dir_shard_bounds(&ctx, dir, sh, total, &first, &end);
          assert(first == expect);
          assert(end >= first);
          if (total == 1u && dir == 0) {
            assert(first == 0u && end == 0u);
          }
          if (total == (uint32_t)(2 * W * 17)) {
            assert(end - first == 17u);
          }
          expect = end;
        }
        assert(expect == (dir == 0 ? half_p : total));
      }
    }
  }

  // pipe_chunk_arrived() checks all rails for ring AG rows (world + dir).
  {
    const size_t flag_bytes = (size_t)(2 * 4 * ROCE_MAX_CHUNKS * 2) * ROCE_FLAG_STRIDE;
    uint8_t* flags = (uint8_t*)calloc(1, flag_bytes);
    assert(flags != NULL);
    roce_ctx_t fctx = {0};
    fctx.region = flags;
    fctx.world = 4;
    fctx.n_rail = 2;
    fctx.pipe_flag_off = 0;
    uint32_t slot_idx = 5u;
    int dir = 1;
    uint64_t base = (((uint64_t)fctx.world + (uint64_t)dir) * ROCE_MAX_CHUNKS + slot_idx) *
                    (uint64_t)fctx.n_rail * ROCE_FLAG_STRIDE;
    assert(pipe_chunk_arrived(&fctx, 42u, dir, slot_idx) == 0);
    *(uint32_t*)(flags + base) = 42u;
    assert(pipe_chunk_arrived(&fctx, 42u, dir, slot_idx) == 0);
    *(uint32_t*)(flags + base + ROCE_FLAG_STRIDE) = 42u;
    assert(pipe_chunk_arrived(&fctx, 42u, dir, slot_idx) == 1);
    free(flags);
  }

  // run_ring_bidir_op() negative bounds and abort guards.
  uint32_t control[ROCE_CTRL_BYTES / sizeof(uint32_t)] = {0};
  uint8_t dummy_ring = 1;
  roce_ctx_t ctx = {0};
  ctx.region = (uint8_t*)control;
  ctx.world = 4;
  ctx.rank = 0;
  ctx.pipe_bytes = 64u << 20;
  ctx.shard_cap = 16u << 20;
  atomic_init(&ctx.running, 1);

  // ring == NULL rejected.
  assert(run_ring_bidir_op(&ctx, 1, 4096, 32, 1, PIPE_PHASE_RS, 0) == -1);
  assert(strstr(ctx.err, "invalid ring_bidir") != NULL);

  // ring_open rejected.
  ctx.ring = &dummy_ring;
  ctx.ring_open = 1;
  assert(run_ring_bidir_op(&ctx, 1, 4096, 32, 1, PIPE_PHASE_RS, 0) == -1);
  assert(strstr(ctx.err, "invalid ring_bidir") != NULL);
  ctx.ring_open = 0;

  // world < 3 rejected.
  ctx.world = 2;
  assert(run_ring_bidir_op(&ctx, 1, 4096, 32, 1, PIPE_PHASE_RS, 0) == -1);
  assert(strstr(ctx.err, "invalid ring_bidir") != NULL);
  ctx.world = 4;

  // Zero, misaligned, and over-capacity nbytes rejected.
  assert(run_ring_bidir_op(&ctx, 1, 0, 32, 1, PIPE_PHASE_RS, 0) == -1);
  assert(run_ring_bidir_op(&ctx, 1, 24, 32, 1, PIPE_PHASE_RS, 0) == -1);
  assert(run_ring_bidir_op(&ctx, 1, (64u << 20) + 16u, 32, 1, PIPE_PHASE_RS, 0) == -1);

  // (W - 1) * chunks > ROCE_MAX_CHUNKS rejected.
  assert(run_ring_bidir_op(&ctx, 1, 4096, 32, 22, PIPE_PHASE_RS, 0) == -1);
  assert(strstr(ctx.err, "invalid ring_bidir") != NULL);

  // Zero chunks / chunk_packs and insufficient chunk coverage rejected cleanly.
  assert(run_ring_bidir_op(&ctx, 1, 4096, 32, 0, PIPE_PHASE_RS, 0) == -1);
  assert(strstr(ctx.err, "chunk coverage") != NULL);
  assert(run_ring_bidir_op(&ctx, 1, 4096, 0, 1, PIPE_PHASE_RS, 0) == -1);
  assert(strstr(ctx.err, "chunk coverage") != NULL);
  assert(run_ring_bidir_op(&ctx, 1, 4096, 4, 1, PIPE_PHASE_RS, 0) == -1);
  assert(strstr(ctx.err, "chunk coverage") != NULL);

  // Half-shard capacity overflow rejected with dedicated message when coverage passes.
  ctx.shard_cap = 256;
  assert(run_ring_bidir_op(&ctx, 1, 4096, 32, 1, PIPE_PHASE_RS, 0) == -1);
  assert(strstr(ctx.err, "half-shard") != NULL);
  assert(strstr(ctx.err, "half_cap") != NULL);
  assert(strstr(ctx.err, "chunk coverage") == NULL);
  ctx.shard_cap = 16u << 20;

  // CTRL_ERROR abort inside run_ring_bidir_op() idle poll.
  control[CTRL_ERROR] = 7u;
  atomic_store(&ctx.running, 1);
  assert(run_ring_bidir_op(&ctx, 3, 4096, 32, 1, PIPE_PHASE_RS, 0) == -1);
  assert(strstr(ctx.err, "kernel timed out at seq 7") != NULL);
  control[CTRL_ERROR] = 0u;

  // c->running == 0 abort inside run_ring_bidir_op() idle poll.
  atomic_store(&ctx.running, 0);
  assert(run_ring_bidir_op(&ctx, 4, 4096, 32, 1, PIPE_PHASE_RS, 0) == -1);
  assert(strstr(ctx.err, "stopped inside ring_bidir op 4") != NULL);

  // Shared pipe_op_release() publishes CTRL_PIPE_DONE when drained.
  atomic_store(&ctx.running, 1);
  ctx.ops_posted = 0;
  ctx.n_hca = 0;
  control[CTRL_PIPE_DONE] = 0u;
  assert(pipe_op_release(&ctx, 9u, "ring_bidir") == 0);
  assert(ctx.ops_posted == 1u);
  assert(control[CTRL_PIPE_DONE] == 9u);

  printf("OK\n");
  return 0;
}
""",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [
            compiler,
            "-std=gnu11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pthread",
            f'-DROCE_PROXY_SOURCE="{proxy_src}"',
            str(harness),
            "-libverbs",
            "-o",
            str(binary),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0 and "infiniband/verbs.h" in proc.stderr:
        pytest.skip("libibverbs headers not available")
    assert proc.returncode == 0, proc.stderr
    run = subprocess.run([str(binary)], check=True, capture_output=True, text=True)
    assert run.stdout.strip() == "OK"


def test_ring_blob_handshake_rejects_window_and_size_mismatch():
    """Ring connect rejects mismatched RING_WINDOW or ring region sizes while keeping ABI 14."""
    import ctypes
    import mmap
    import struct
    from pathlib import Path

    from b12x.comm.roce._proxy import ABI_VERSION, BLOB_STRUCT_ERR, Layout, Proxy, load

    try:
        lib = load()
    except RuntimeError as exc:  # no C compiler or libibverbs headers
        pytest.skip(str(exc))

    assert lib.roce_abi_version() == ABI_VERSION == 14
    blob_bytes = int(lib.roce_blob_bytes())
    assert blob_bytes == 1176

    ib_root = Path("/sys/class/infiniband")
    active_hca = None
    if ib_root.is_dir():
        for dev in sorted(ib_root.iterdir()):
            state = dev / "ports" / "1" / "state"
            try:
                if "ACTIVE" in state.read_text():
                    active_hca = dev.name
                    break
            except OSError:
                continue
    if active_hca is None:
        return

    layout = Layout(2, 4096)
    memory = mmap.mmap(-1, layout.total_bytes)
    buf = (ctypes.c_char * layout.total_bytes).from_buffer(memory)
    proxy = Proxy(
        world_size=2,
        rank=0,
        hca_names=(active_hca,),
        gid_index=0,
        region_ptr=ctypes.addressof(buf),
        region_bytes=layout.total_bytes,
        slot_bytes=4096,
        ring=True,
    )
    try:
        local = proxy.local_blob()
        assert len(local) == blob_bytes
        ring_window, ring_bytes = struct.unpack_from("<IQ", local, blob_bytes - 12)
        assert ring_window == 16
        assert ring_bytes == 2 * 2 * 16 * (128 + 65536 + 8 + 128)

        with pytest.raises(RuntimeError, match=BLOB_STRUCT_ERR):
            proxy.connect([local, local[:-8]], [[], [(0, 0)]])

        bad_window = local[:-12] + struct.pack("<IQ", 8, ring_bytes)
        with pytest.raises(RuntimeError, match="uses ring window 8"):
            proxy.connect([local, bad_window], [[], [(0, 0)]])

        bad_bytes = local[:-12] + struct.pack("<IQ", ring_window, ring_bytes // 2)
        with pytest.raises(RuntimeError, match="uses ring window 16"):
            proxy.connect([local, bad_bytes], [[], [(0, 0)]])
    finally:
        proxy.close()
        del buf
        memory.close()
