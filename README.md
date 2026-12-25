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
    bool ops, field_neq, field_to_bit) over Montgomery field elements
  leaf_hash_kernel + parent_hash_kernel: full 8-ary SHA3-256 Merkle tree on GPU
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
- Default `--batch 4096` (~10GB VRAM) is safe; 8192 works on 24GB but leaves little margin.
- First version targets only RTX 4090 (`-arch=sm_89`).
