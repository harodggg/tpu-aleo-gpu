# tpu-aleo-gpu

GPU version of the Aleo PoSW prover for F2Pool. Isolated from the FPGA repository
(`/Users/xbtg-/Github/tpu-aleo`) so other agents working there are not disturbed.

## Architecture

```
CPU host (Rust, F2Pool Stratum TLS):
  mining.notify -> epoch_hash / pool_address / share_target / job_id / generation
  per epoch: capture snarkVM witness op trace (with_trace_tape) -> compile flat GPU program
  per batch: generate public leaves for counters (parallel CPU) -> upload public leaves
  poll only stats/hits; on hit -> mining.submit [job_id, counter_hex] (live F2Pool GPU
  protocol: worker is implicit from the authenticated connection, counter is hex);
  worker name is forced to contain "gpu"

GPU (CUDA, RTX 4090 / sm_89 first version):
  witness_kernel: one thread per counter; executes all witness ops (mul, inv, ternary,
    bool ops, field_neq, field_to_bit) with compact uint8 bool leaves and montgomery
    field leaves
  bottom_hash_kernel + parent_hash_kernel: fused leaf hashing + full 8-ary SHA3-256
    Merkle tree on GPU (bool leaves use precomputed zero/one leaf hashes)
  finalize_kernel: padding depth, root -> u64 proof_target, compare proof_target >= pool_target
    only hits are written to a result buffer (atomic hit count + hit entries)
```

The GPU compares the target itself; the CPU only receives hit candidates (plus periodic
attempt counters), never per-proof proof targets.

## Build (Linux + CUDA, RTX 4090)

```bash
bash scripts/build_cuda.sh          # libgpu_kernel.so (sm_89)
cargo build --release               # aleo-gpu-prover (F2Pool host)
```

Dependencies on a fresh Ubuntu CUDA image: `pkg-config libssl-dev` and Rust (rustup).

## Commands

```bash
export ALEO_GPU_LIB=./libgpu_kernel.so RUST_LOG=info

# 1) Verify GPU witness + proof_target bit-exact against a ZPUT1 trace
./target/release/aleo-gpu-prover verify-trace \
  --trace testdata/epoch_witness.zputrace \
  --expected testdata/full_witness_exp.out --batch 1

# 2) Benchmark GPU witness + Merkle + target compare (no host per-proof compare)
./target/release/aleo-gpu-prover bench-trace \
  --trace testdata/epoch_witness.zputrace --batch 4096 --iters 1

# 3) Real F2Pool mining (worker suffix must show gpu; e.g. account.gpu)
#    --pool stratum+ssl://aleo.f2pool.com:4420
./target/release/aleo-gpu-prover mine \
  --pool stratum+ssl://aleo.f2pool.com:4420 \
  --worker harodggg.gpu --batch 4096 --report-secs 5 --max-runtime-secs 120
```

`--worker` without "gpu" is automatically suffixed with `.gpu`.

## Optimization M1 (LC CSE + field_to_bit grouping + fused Merkle bottom)

Implemented:

- `src/trace.rs`: canonicalize each operand LC (merge same-leaf coefficients mod p,
  fold constants into leaf 0), global LC deduplication table (`GpuLc`), op references
  LC ids, SSA duplicate-write assertion; only the LCs actually used by each op are kept.
- `field_to_bit`: all ops sharing the same canonical input LC are grouped into one
  `kind=13` GPU op that evaluates the LC and `from_mont` once, then writes every
  requested bit leaf (`GpuBitOut` table).
- CUDA Merkle: `leaf_hash_kernel` + first parent level fused into `bottom_hash_kernel`;
  leaf hashes are never stored in global memory; tree buffer only holds internal nodes.
  This cuts per-witness VRAM from ~2.14MB to ~1.15MB, allowing batch 16384 to fit in
  ~18GB (same footprint as old batch 8192) and raising occupancy.
- Default `mine --batch` is now 4096; adaptive batch limit keeps ~18GiB device budget.
- ptxas (`logs/ptxas-p1.log`): 0 spill loads/stores for all kernels; witness kernel
  64 registers, 128B stack frame.

Real RTX 4090 results (`logs/opt-p1-vast4090.log`, CUDA 12.4, sm_89):

| Test | Before | After M1 | Speedup |
| --- | --- | --- | --- |
| verify-trace batch 1 / 64 / 4096 | 0 mismatch | **0 mismatch** (30,624 leaves) | — |
| compiled ops / LC terms | 30,624 / 1,224,677 | **15,741 / 43,355** | 28x fewer terms |
| bench batch 4096 | 8,867.54 proof/s | **28,568.80 proof/s** | **3.22x** |
| bench batch 8192 | 14,916.38 proof/s | **36,575.67 proof/s** | **2.45x** |
| bench batch 16384 (new) | — | **41,277.11 proof/s** | 4.65x vs old 4096 |

Next bottlenecks: the remaining ~12,628 boolean ops still load/store 32B `Fe` leaves
and do 8-limb zero checks (P2), LC terms with non-±1 coefficients still use full
Montgomery CIOS (P3), and occupancy is still limited by 1 thread/witness (P4).

## Optimization M2 (P2 compact boolean leaves + direct boolean ops)

Implemented:

- Leaf storage is split by type in `src/trace.rs` / `cuda/gpu_kernel.cu`:
  - **28,154 boolean leaves** use compact `uint8_t` (1 byte/witness), stored bool-major;
  - **2,971 field leaves** keep 32-byte Montgomery `Fe` storage, field-major;
  - `leaf_desc` maps every original leaf index to `(BOOL_FLAG | bool_slot)` or `field_slot`.
  - Public inputs are packed in the same split layout: 499 bool bytes + 2 field `Fe`s
    per witness (was 501 `Fe`s).
- Boolean ops (`bool_and/or/xor/nand/nor/bool_ternary`) load/store 1-byte bools and
  perform bit operations directly. A single boolean leaf with coefficient +1 is encoded
  as a direct operand (`DIRECT_BOOL_FLAG | slot`); only multi-term bool LCs (e.g. the
  700 `bool_ternary` condition LCs) still evaluate an `Fe` LC and do a zero test.
- `bool_ternary` is split from field `ternary` (kind 14 vs kind 2); `field_to_bit`,
  `field_neq`, and `udivbit` write compact bool bytes. `field_to_bit` still groups all
  requested bits per canonical input LC so `from_mont` runs once.
- Field LCs referencing bool leaves expand them to `0/1` Montgomery `Fe` on the fly;
  all field semantics and coefficient handling are unchanged.
- `bottom_hash_kernel` hashes field leaves from compact field storage, and uses
  precomputed `ZERO_LEAF_HASH` / `ONE_LEAF_HASH` constants for bool leaves (no SHA3
  needed per boolean leaf).
- `verify_mode` runs `materialize_kernel` to reconstruct the original leaf-major
  Montgomery `Fe` buffer, so the existing verification output ABI/order/domain is
  unchanged (verify-trace and verify-epoch still compare the same layout).
- Per-witness GPU memory (`logs/ptxas-p2.log`): **273,018 bytes** (down from ~1.15MB in
  M1), i.e. batch 4096 ~1.04GiB and batch 65536 ~16.66GiB (within the same 18GiB cap).
  All kernels report `0 bytes spill stores/loads`.

Real RTX 4090 results (`logs/opt-p2-vast4090.log`, `logs/verify-trace-p2.log`,
`logs/verify-epoch-p2.log`, CUDA 12.4, sm_89):

| Test | M1 | M2 (P2) | vs M1 |
| --- | --- | --- | --- |
| verify-trace batch 1 / 64 / 4096 | 0 mismatch | **0 mismatch** (30,624 leaves) | — |
| verify-epoch (real epoch, 31,677 leaves) | 0 mismatch | **0 mismatch** (targets 11712970 all match) | — |
| compiled ops / LC terms / LCs | 15,741 / 43,355 / — | **15,741 / 21,031 / 3,127** | 2.06x fewer terms |
| field leaves / bool leaves | — | **2,971 / 28,154** | — |
| bench batch 4096 | 28,568.80 proof/s | **57,316.61 proof/s** | 2.01x |
| bench batch 8192 | 36,575.67 proof/s | **91,023.15 proof/s** | 2.49x |
| bench batch 16384 | 41,277.11 proof/s | **121,098.94 proof/s** | 2.93x |
| bench batch 32768 | — | **137,716.29 proof/s** | — |
| bench batch 65536 | — | **144,531.83 proof/s** | 5.06x vs M1 4096 |

`--batch 4096` remains the default and now uses only ~1.04GiB VRAM; for maximum 4090
throughput `--batch 65536` fits in ~16.66GiB and reaches **144.5k proof/s**.

Next bottlenecks: P3 pow2-coefficient fast multiply (most LC terms and mul ops still use
full Montgomery CIOS), P4 occupancy / multi-thread per witness if larger batch is capped,
and P5 Keccak/SHA3 optimization for Merkle parent levels.

## Optimization M3 (P3 pow2 coefficients + boolean-term coefficient select)

Implemented:

- `GpuTerm.kind` layout extended: bits 0..1 = coefficient kind (`0:+1`, `1:-1`,
  `2:general`, `3:power-of-two`), bits 2..9 = pow2 exponent `k`, bit 31 = bool leaf.
  `c` still stores the precomputed Montgomery coefficient for general/pow2 terms.
- **Boolean LC terms no longer use `mont_mul`**: the leaf value is `0` or
  `one_mont = R`, so when the bool byte is `0` the term is skipped, and when it is `1`
  the term is simply `one_mont` (for `+1`/`-1`) or the precomputed coefficient `c`
  (since `mont_mul(R, c) == c`). This removes full CIOS from **11,107 bool terms**
  (including all 9,230 bool pow2 terms) on the trace.
- **Field pow2 terms** use exact modular doubling `mul_pow2_double(Fe, k)` (k times
  `fe_double`, exploiting `p < 2^253` so doubling never overflows 8 limbs) for
  `k <= 24`; larger exponents fall back to `mont_mul(v, c)`. On the trace, 152 of 162
  field pow2 terms use doubling (mostly `k=16`), 10 fall back.
- Added `selftest-pow2` command + CUDA `pow2_selftest_kernel`:
  1000 deterministic field values × `k=1..252` compare `mul_pow2_double` against
  `mont_mul(v, to_mont(2^k))`: **252,000 pairs, 0 mismatches**.
- Term-level full `mont_mul` count drops from 18,409 to **7,150** (~2.6x fewer;
  remaining are 7,140 field general + 10 large-k field pow2; plus 2,932 mul ops).
- ptxas on the P3 build: 0 spills for all kernels; witness kernel 66 regs / 128B stack,
  `pow2_selftest_kernel` 52 regs.

Real RTX 4090 results (`logs/opt-p3-vast4090.log`, `logs/verify-trace-p3.log`,
`logs/verify-epoch-p3.log`, CUDA 12.4, sm_89):

| Test | M2 | P3 | vs M2 |
| --- | ---: | ---: | ---: |
| pow2 selftest (1000 values × k=1..252) | — | **252,000 pairs, 0 mismatches** | — |
| verify-trace batch 1 / 64 / 4096 | 0 mismatch | **0 mismatch** (30,624 leaves) | — |
| verify-epoch (real epoch, 31,677 leaves) | 0 mismatch | **0 mismatch** (targets 11712970 all match) | — |
| bench batch 4096 | 57,316.61 proof/s | **69,412.38 proof/s** | 1.21x |
| bench batch 8192 | 91,023.15 proof/s | **104,539.01 proof/s** | 1.15x |
| bench batch 16384 | 121,098.94 proof/s | **128,672.63 proof/s** | 1.06x |
| bench batch 32768 | 137,716.29 proof/s | **142,417.81 proof/s** | 1.03x |
| bench batch 65536 | 144,531.83 proof/s | **145,546.41 proof/s** | 1.01x |

At the default batch 4096 P3 gives a clear arithmetic win (69.4k proof/s, 7.83x the
original baseline); at large batches the kernel is now dominated by memory/Merkle/occupancy
rather than witness CIOS, which is the target of P4/P5.

Next bottlenecks: P4 occupancy / per-witness parallelism and P5 Keccak/SHA3 optimization
for Merkle parent levels, then P6 host packing/H2D overlap.

## Optimization M4 (P4 profiling + LC result cache + latency/layout tuning)

Phase profiling (`bench-trace --profile`) uses CUDA events around H2D, witness,
bottom_hash, parent_hash, and finalize. Baseline profile before this round
(`logs/profile-p4-before-cache.log`):

| Batch | witness | bottom_hash | parent_hash | total_event |
| ---: | ---: | ---: | ---: | ---: |
| 4096 | 35.365 ms | 19.683 ms | 2.092 ms | 57.610 ms |
| 16384 | 37.637 ms | 82.712 ms | 8.852 ms | 130.768 ms |
| 65536 | 71.873 ms | 348.820 ms | 37.786 ms | 467.559 ms |

Implemented:

- **Per-witness LC result cache without extra VRAM**: CSE already reduced operand LCs to
  3,127 unique LCs, but the kernel re-evaluated them on every op reference (6,816 runtime
  LC evaluations on the trace). Compile now marks repeated LC references with
  `CACHE_STORE_FLAG` / `CACHE_LOAD_FLAG`; the first reference evaluates and stores the
  LC result, later references load it. The cache lives in `d_tree` while witness
  generation runs (the tree buffer is reused as scratch and overwritten by
  `bottom_hash_kernel` afterwards), so VRAM per witness is unchanged. Runtime field
  `mont_mul` term evaluations drop from 21,360 to 7,140 (~3x) and bool term evaluations
  from 23,774 to 11,450.
- **Latency/layout tuning**: added `__restrict__` to kernel tables/outputs and two-term
  overlapped leaf loads in `lc_eval` (issue both `GpuTerm` leaf loads before consuming
  either). Block-size sweep at batch 4096: 32 -> ~89.5k, **64 -> ~90.7k (best)**,
  128 -> ~83.9k, 256 -> ~78.4k proof/s; block 64 is kept.
- `ptxas` (`logs/ptxas-p4.log`): 0 spills for all kernels; witness kernel 88 regs /
  128B stack (LC cache + two-term prefetch increased registers from 66 but still fits
  the batch-65536 occupancy target).

Real RTX 4090 results (`logs/opt-p4-vast4090.log`, `logs/verify-trace-p4.log`,
`logs/verify-epoch-p4.log`, CUDA 12.4, sm_89):

| Test | M3 | M4 | vs M3 |
| --- | ---: | ---: | ---: |
| pow2 selftest (1000 values × k=1..252) | 252,000 pairs, 0 mismatches | **0 mismatches** | — |
| verify-trace batch 1 / 64 / 4096 | 0 mismatch | **0 mismatch** (30,624 leaves) | — |
| verify-epoch (real epoch, 31,677 leaves) | 0 mismatch | **0 mismatch** (targets 11712970 all match) | — |
| bench batch 4096 | 69,412.38 proof/s | **88,192.33 proof/s** | 1.27x |
| bench batch 8192 | 104,539.01 proof/s | **117,645.99 proof/s** | 1.13x |
| bench batch 16384 | 128,672.63 proof/s | **136,935.91 proof/s** | 1.06x |
| bench batch 32768 | 142,417.81 proof/s | **147,237.83 proof/s** | 1.03x |
| bench batch 65536 | 145,546.41 proof/s | **149,146.00 proof/s** | 1.02x |

Post-P4 profile (`logs/opt-p4-vast4090.log`): at batch 4096 witness is 22.1 ms
(50%), bottom_hash 19.7 ms (44%), parent_hash 2.1 ms; at batch 65536 bottom_hash is
352.7 ms (80%), parent_hash 37.5 ms (8%), witness 43.3 ms (10%). This confirms the
remaining global bottleneck is Merkle/SHA3 (especially `bottom_hash_kernel`), which is
the P5 target; witness at small batch is still latency-bound because only n/32 warps
exist and scalar ops cannot productively use a full warp per witness.

## Optimization M5 (P5 specialized Keccak/SHA3 + fixed-length hashing)

Implemented:

- **Specialized SHA3-256 for both fixed input sizes** (generic `sha3_256`, byte block
  buffer, `memset`/`memcpy`, and `fill_path_preimage` removed from the hot path):
  - **Leaf**: `sha3_leaf_normal` converts the normal-domain `Fe` directly into the
    bit-shifted 32-byte preimage as four 64-bit lanes, puts the 0x06/0x80 SHA3 padding
    directly into lanes 4 and 16, and runs one `keccak_f`.
  - **Parent**: `sha3_parent_words` constructs the 257-byte parent preimage
    `((concat(children[0..7]) << 1) | 1)` directly as two 17-lane SHA3 blocks:
    block0 lanes 0..16 from digest words 0..16, block1 lanes 0..14 from words 17..31,
    lane15 = `(w31>>63) | (0x06<<8)`, lane16 = `0x80<<56`, then two `keccak_f` calls.
  - Boolean leaves and padded leaves still bypass SHA3 entirely via
    `ZERO_LEAF_HASH` / `ONE_LEAF_HASH` constants; only real field leaves are hashed.
- **Keccak-f rewrite**:
  - fixed Rho rotations folded into the source (no `RHO` table lookups or variable
    shifts);
  - in-place Rho/Pi cycle eliminates the 25-lane `B[25]` temporary array;
  - explicit Theta/Chi with compile-time lane indices and the rolled 24-round loop
    (full round unrolling was tested and regressed ~15% from I-cache/register pressure).
- **ptxas** (`logs/ptxas-p5.log`): bottom_hash registers **165 -> 136**, stack frame
  **256B -> 0**; parent_hash registers **239 -> 112**, 0 stack, 0 spills for all kernels.
  Block-size (64/128) and `-maxrregcount=128` variants were benchmarked and gave no
  gain over the default launch, so 128 is kept.

Real RTX 4090 results (`logs/opt-p5-vast4090.log`, `logs/verify-trace-p5.log`,
`logs/verify-epoch-p5.log`, `logs/ptxas-p5.log`, CUDA 12.4, sm_89):

| Test | M4 | P5 | vs M4 |
| --- | ---: | ---: | ---: |
| pow2 selftest (252,000 pairs) | 0 mismatches | **0 mismatches** | — |
| verify-trace batch 1 / 64 / 4096 | 0 mismatch | **0 mismatch** (30,624 leaves) | — |
| verify-epoch (real epoch, 31,677 leaves) | 0 mismatch | **0 mismatch** (targets 11712970 all match) | — |
| bench batch 4096 | 88,192.33 proof/s | **113,481.21 proof/s** | 1.29x |
| bench batch 8192 | 117,645.99 proof/s | **181,586.94 proof/s** | 1.54x |
| bench batch 16384 | 136,935.91 proof/s | **227,412.49 proof/s** | 1.66x |
| bench batch 32768 | 147,237.83 proof/s | **263,565.78 proof/s** | 1.79x |
| bench batch 65536 | 149,146.00 proof/s | **275,629.03 proof/s** | 1.85x |

Post-P5 profile: at batch 4096 witness 22.1 ms (66%), bottom_hash 9.95 ms (30%),
parent_hash 1.07 ms, total_event 33.48 ms; at batch 65536 bottom_hash 173.0 ms (73%),
witness 41.3 ms (17%), parent_hash 17.8 ms (7.5%), H2D 5.7 ms, total_event 237.8 ms.
`bottom_hash` and `parent_hash` both improved ~2x. Remaining work: witness latency at
small batch (P4 residual) and further hash/stream/host overlap (P6).

## Optimization M6 (P6 sparse Merkle + bit-packed bools + host prefetch overlap)

Implemented:

- **Padding-aware sparse Merkle tree**:
  - host precomputes `Z_l` for levels `0..=9` (`Z_0 = SHA3(0^32)`,
    `Z_l = parent(Z_{l-1} x 8)`), passed into CUDA as `ZERO_SUBTREE[10][4]`;
  - tree stores only `ceil(raw_leaves / 8^l)` nodes per level; all-padding subtrees
    are read from the per-level constants instead of being hashed;
  - current large epoch (62,267 raw leaves / 262,144 padded leaves) drops from
    37,449 full-tree internal nodes to **8,327** compact nodes (4.5x fewer internal
    nodes, ~3.5x fewer SHA3 permutations/witness);
  - per-witness tree storage drops from ~1.36MB to ~0.42MB (with byte bools) and to
    ~0.38MB with bit-packed bools, raising adaptive batch from 14,208 to **48,640**
    under the 18GiB cap.
- **Bit-packed bool leaves**:
  - bool leaves stored as 32-witness bitsets (`uint32_t` per leaf/warp group);
  - witness reads are broadcast word loads + bit extract; writes use warp ballot
    (`__ballot_sync`) so each warp writes one 4B word per bool leaf;
  - public host packing produces the same bitset layout (parallel threads own
    disjoint 32-witness word columns);
  - bool leaf storage drops from 55,055 B/witness to ~6.9 KB/witness on large epochs.
- **Host pack / GPU overlap**:
  - mining loop packs the next batch on CPU in a scoped thread while the GPU runs
    the current batch; prefetched buffers are keyed by `(epoch_hash, generation,
    start_counter)` and discarded on job/epoch change;
  - `pack_ms` is now hidden (`0.0` on prefetched batches in live logs).
- ptxas (`logs/ptxas-p6.log`): all kernels 0 spills; bottom_hash 139 regs,
  parent_hash 115 regs, witness 88 regs; bottom/parent 0 stack.

Real RTX 4090 results (`logs/opt-p6-vast4090.log`, `logs/verify-trace-p6.log`,
`logs/verify-epoch-p6.log`, `logs/live-miner-p6.log`):

| Test | M5 | M6 | vs M5 |
| --- | ---: | ---: | ---: |
| verify-trace batch 1 / 64 / 4096 | 0 mismatch | **0 mismatch** (30,624 leaves) | — |
| verify-epoch current large epoch (62,267 leaves) | 0 mismatch | **0 mismatch** (targets all 5) | — |
| verify-epoch BHP epoch (31,852 leaves) | 0 mismatch | **0 mismatch** (targets all 1) | — |
| bench batch 4096 | 113,481.21 proof/s | **115,355.31 proof/s** | 1.02x |
| bench batch 16384 | 227,412.49 proof/s | **243,117.99 proof/s** | 1.07x |
| bench batch 65536 (small trace) | 275,629.03 proof/s | **310,052.13 proof/s** | 1.12x |
| live large epoch (62,267 leaves, batch 48,640) | ~46.9k proof/s* | **~179.9k proof/s** | ~3.8x |

`*` previous live large epoch had 58,267 leaves and batch 14,208; current live epoch is
larger (62,267 leaves) yet now adaptive batch is 48,640 and pack is overlapped. Live
F2Pool share log (`logs/live-miner-p6.log`): `SHARE ACCEPTED` ids 10, 11, 12 with
`rejected=0`, sustained ~180k proof/s on the large epoch.

## First-version vast.ai RTX 4090 results (logs in `logs/`)

All tests ran on a vast.ai RTX 4090 24GB (CUDA 12.4, driver 580.126.20).

- `logs/verify-trace.log`:
  - 30,624 private leaves checked, **0 mismatches**, GPU proof_target == CPU reference.
- `logs/bench-4096.log`: batch 4096 -> **8,867.54 proof/s** (0.462s).
- `logs/bench-8192.log`: batch 8192 -> **14,916.38 proof/s** (0.549s; ~18GB VRAM).
- `logs/f2pool-gpu-vast4090.log`: first real F2Pool connection via TLS:
  - `authorized worker=harodggg.gpu dialect=F2Pool`
  - real `mining.notify` (epoch 70410, target 8388608, pool address), current epoch trace
    captured: 29,959 ops / 1,121,532 LC terms / 30,460 leaves;
  - GPU worker stats: `pack_ms ~17-20`, `gpu_ms ~438-445` per batch 4096,
    sustained **~8.7-9.0k proof/s**.
- `logs/verify-epoch-accepted.log`: real epoch 70429 / pool address / accepted counter:
  GPU leaves == CPU == snarkVM `KaryMerkleTree` == stock synthesis proof_target
  `11712970`, untraced_private=0.
- `logs/f2pool-gpu-accepted-vast4090.log`: live F2Pool **accepted share**:
  - `SHARE ACCEPTED id=10 worker=harodggg.gpu job=R1iDJBGjAc counter=23228667751160
    counter_text=1520587d6af8 proof_target=11712970 target=2097152`
  - F2Pool panel shows worker `gpu` (under the account) after accepted shares.
  - Note: the earlier `gputest` entry in the panel was from a protocol probe worker
    (`harodggg.gputest`), not the real miner.

Correct F2Pool GPU protocol details (verified live):
- `mining.submit` params are `[job_id, counter_hex]` (counter as hex string, worker
  implicit from the connection). Sending `[worker, job_id, counter]` or
  `[job_id, worker, counter]` returns `unknown-work` / `invalid-solution`.
- Some epochs contain private witness variables produced by `div.w`/`rem.w`/`shr.w`
  (`unsigned_division_via_witness`). `patches/snarkvm-circuit-types-integers-5.1.0`
  records `udivbit` witness ops for those quotient/remainder bits so the GPU reproduce
  all leaves bit-exactly.

Notes:
- On the vast.ai hosts tested, direct TLS from the container to `aleo.f2pool.com:4420`
  was reset by the peer (see `logs/vast-cn-f2pool-tls-fail.log`). The successful F2Pool
  run relayed the container's TLS connection through a local TCP relay via an SSH reverse
  tunnel; protocol/TLS still terminated end-to-end between the GPU host and F2Pool.
  For production, use a host/IP with direct F2Pool access or a stable proxy.
- Default `--batch 4096` is safe and reaches 115.4k proof/s after M6; small-trace
  benchmark at `--batch 65536` reaches 310.1k proof/s; live large epochs reach ~180k
  proof/s with sparse tree + bit-packed bools + host pack overlap.
- `bench-trace --profile` prints per-phase CUDA event timings (H2D / witness / bottom_hash
  / parent_hash / finalize / total).
- First version targets only RTX 4090 (`-arch=sm_89`).

## Optimization M7 (structural witness dedup + accelerated Merkle + pipelined dual-stream)

Implemented:

- **Complete integer witness tracing (bit-exact on new epochs)**:
  - `patches/snarkvm-circuit-types-integers-5.1.0/src/add_checked.rs`,
    `mul_checked.rs`, `pow_checked.rs`, `div_wrapped.rs` now emit `field_to_bit`,
    grouped `mul_to_bit` (GPU kind 17), and `udivbit` witness ops for existing
    private variables (no synthetic leaves).
  - `udivbit` ops sharing dividend/divisor/width are grouped (GPU kind 19) so the
    integer division runs once and all requested quotient/remainder bits are
    extracted from the single run.
  - Verified real epochs during the session: 70442, 70445, 70446, 70455, 70456
    (27,425 leaves), and the 45,939-leaf epoch (`afc14581...`) — 0 leaf mismatches
    and GPU/CPU/snarkVM/stock proof targets match.
- **Structural witness-op dedup** (`src/trace.rs`):
  - duplicate ops with structurally identical operand LCs are aliased/shared and
    executed once; commutative witness ops (`mul`, bool ops, `field_neq`,
    `mac`, `mul_to_bit`) normalize operand order in the dedup key.
  - On the small trace compiled ops drop to **7,542** (field 778 / bool 16,677),
    terms **10,906**, LCs **955**; on epoch 70456: **6,496 ops / 11,626 terms /
    905 LCs** (712 field, 15,139 bool).
- **Bool-parent SHA3 LUT** (`merkle_cpu.rs::bool_parent_hashes`):
  - any bottom parent whose 8 children are boolean/padding leaves has only 256
    possible digests; a 256-entry precomputed table resolves it directly from the
    8-bit child pattern. On epoch 70456, 3,007/3,157 bottom parents become LUT
    lookups; 3,453/3,891 on the small trace.
- **Compact structural Merkle tree**:
  - only unique structural node classes are stored per level (field-bearing bottom
    parents + unique higher parents); duplicate nodes map through device slot maps
    instead of being copied/hashed again (`gpu_kernel.cu` `Level2Loader`,
    `ParentTreeLoader`).
  - small trace tree drops from 4,448 sparse nodes to **461-543 stored nodes**;
    epoch 70456 needs only **461** stored nodes (917 slots incl. LC cache).
  - the tree buffer is still reused as the per-witness LC cache during witness
    generation, keeping VRAM low.
- **Deferred batch field inversions**:
  - `field_inv_or_one` ops whose output leaf is never consumed by another witness
    op are moved to GPU kind 18 and executed after the main witness loop.
  - all independent inverse operands of a witness are multiplied together, inverted
    by **one Fermat inversion per witness**, then recovered by a prefix-product
    backward pass; zero inputs produce one exactly like `field_inv_or_one`.
  - cuts the 10-11 inverse ops per witness from ~10 warp Fermat streams to 1.
  - non-deferred inverse ops (`inv`/`div`/consumed `field_inv_or_one`) still have a
    full fallback template instantiation (`witness_kernel<true>`), so semantics are
    preserved for any trace; the lean `<false>` kernel drops from 106 to 90 regs.
- **Word-major packed boolean layout**:
  - bool storage is now `bool_word[w >> 5][slot]` (one row per 32-witness word),
    making each warp's sequence of bool slot loads/stores contiguous; public packer
    emits the same word-major layout and uploads via `cudaMemcpy2D`.
- **Witness micro-optimizations**:
  - `struct alignas(16) Fe` enabling 128-bit vector loads/stores (ptxas emits
    `LDG.E.128` / `STG.E.128`);
  - 32-bit field/slot index arithmetic in hot witness/LC/hash paths (fits the 18GiB
    device budget);
  - 2D-grid hash kernels (`dim3(witness_blocks, node_count)`) removing per-element
    64-bit integer division and using blockDim 64;
  - Keccak round loop `#pragma unroll 4` (keeps hash kernels at ~92-96 regs so two
    64-thread hash blocks coexist with the witness kernel on the same SM);
  - `#pragma unroll 4` partial unroll chosen over full unroll (full unroll raises
    parent kernels to 108-117 regs and loses coexistence).
- **Dual-stream sub-batch pipeline (default for n >= 4096)**:
  - stream W runs `witness_kernel` + `deferred_inv_kernel` on sub-batch k;
    stream H waits on that sub-batch's event and runs field leaf hash, field parent
    hash, level-2 lazy LUT hash, upper parent hashes, and finalize; `K` sub-batches
    can be tuned with `ALEO_PIPE_K` (default 4) and disabled with `ALEO_NO_PIPE`.
  - with `--batch 196608`, `sub_n = 49152` gives 6 witness blocks/SM and lets two
    64-thread hash blocks share the SM; witness (memory-bound) overlaps Keccak
    (LOP3/SHF ALU-bound).
- **Fast direct public-input packer**:
  - `src/miner.rs` generates public inputs directly with `Field::rand` / rand
    integer/boolean sampling identical to `EpochProgram::construct_inputs`, validated
    at epoch setup against the reference `public_leaves_for_counter` for counters
    0, 1, 0x1234_5678. Pack time at batch 131k drops from ~380 ms to ~54 ms and is
    hidden by CPU/GPU prefetch overlap.
- **Immediate hit submission**: removed the 1.2 s job-rotation wait in the mining
  loop so hits submit against the latest same-epoch job_id immediately.
- `ALEO_DUMP_TRACE=<path>` in `verify-epoch` dumps a captured ZPUT1 trace for
  profiling/benchmarking real epochs.

Final ptxas notes (`gpu_kernel.cu`, sm_89): 0 spill loads/stores for all kernels;
lean witness 90 regs / 128B stack, full witness 106 regs / 160B, deferred_inv 78
regs, field_leaf 71-72 regs, parent/level2/field_parent 92-96 regs, 0 stack in hash
kernels; field leaf hash uses two 128-bit loads per Fe.

Real RTX 4090 results (`logs/verify-m7.log`, `logs/opt-m7-vast4090.log`,
`logs/m7-*.log`, `logs/live-miner-m7.log`):

| Test | M6 | M7 | vs M6 |
| --- | ---: | ---: | ---: |
| verify-trace batch 1 / 64 / 4096 | 0 mismatch | **0 mismatch** (30,624 leaves) | — |
| verify-epoch epoch 70456 (27,425 leaves) | — | **0 mismatch**, targets all match | — |
| verify-epoch current large epoch (45,939 leaves) | 0 mismatch (other epoch) | **0 mismatch**, targets all match | — |
| bench small trace, non-pipe batch 65,536 | 310.1k proof/s | **1,734,900 proof/s** | **5.60x** |
| bench small trace, pipeline batch 196,608 | — | **1,880,206 proof/s** | **6.06x** |
| bench live small epoch70456 trace, pipeline batch 196,608 | — | **1,971,425 proof/s** (run up to 2.04M) | — |
| live F2Pool epoch70456 (27,425 leaves) | — | **~1.78M proof/s** GPU worker, shares accepted | — |
| live F2Pool current large epoch (45,939 leaves), batch196,608 | ~180k proof/s (older 62k leaf epoch) | **~1.14M proof/s**, accepted, **rejected=0** | — |

Final benchmark phase profiles:
- Small trace non-pipe batch 65,536: witness 10.978 ms, field-leaf hash 9.815 ms,
  field-parent hash 4.760 ms, upper parent hash 11.187 ms, finalize 0.117 ms,
  H2D 0.885 ms, total 37.741 ms (1.735M proof/s).
- Live epoch 70456 trace pipeline batch 196,608: witness stream 59.78 ms,
  total_event 99.71 ms, 589,824 proofs in 0.299 s (1.971M proof/s).
- Live large epoch 45,939 leaves, batch 196,608: `GPU WORKER stats ... gpu_ms ~172`,
  `GLOBAL stats ... rate ~1.14 Mproof/s`, `SHARE ACCEPTED` ids observed with
  `rejected=0`.

Hardware-roof notes (honest limits on one RTX 4090):
- Reference SHA3/Keccak is at the GPU bitwise-ALU roof: the full-unroll/u4 SASS is
  ~186 instructions/round (≈130 `LOP3.LUT` + 56 `SHF` per round, 4,468 per perm),
  and hash kernels sustain ≈18.8T lane-instr/s, ≈95% of the measured `LOP3`/`SHF`
  microbenchmark roof (~19.0-19.7T lane-instr/s).
- Epoch 70456 needs ~1,572 Keccak permutations/witness after bool LUT + structural
  tree dedup (≈650 field-leaf + 300 field bottom-parent + 622 upper-parent perms),
  giving a hash-only ALU ceiling of ~2.5-2.6M proof/s before witness/power effects;
  the measured end-to-end pipeline ceiling is ~2.0M proof/s on that epoch.
- Under sustained load the card draws ~443-446W against the default 450W limit,
  clocking ~2.61-2.72GHz (max SM 3.135GHz, temp ~51-53C). Power limit was left at
  the vendor default (no overclock).
- **100M proof/s is not physically achievable on a single RTX 4090** with exact Aleo
  PoSW semantics: it would require ~50x more ALU throughput (or 50+ GPUs); the
  current implementation is at the single-card SHA3/Keccak + HBM roof, while
  remaining smaller wins are already in the low single-digit percent range.
- Production live path still uses the EC2 TCP relay `/etc/hosts` mapping for
  `aleo.f2pool.com`; worker `harodggg.gpu` remained alive with `rejected=0`.
