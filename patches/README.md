# Patched snarkVM circuit environment

`snarkvm-circuit-environment/` is a local copy of crates.io
`snarkvm-circuit-environment v5.1.0` (Apache-2.0), patched with a
`with_fast_synthesis` mode used by `prover/src/synthesis.rs`.

Fast synthesis mode:

- executes the complete `EpochProgram` circuit synthesis (all inputs, arithmetic,
  integer, boolean, group, hash gadgets);
- preserves every public/private variable allocation in exact order and with the
  exact value, so `to_leaves` output is bit-identical to stock `AleoV0`;
- skips constructing/storing R1CS constraints, non-zero accounting and scope
  strings, which are not part of the SynthesisPuzzle proof target;
- is process-wide because `SynthesisPuzzle::to_leaves` executes the actual
  synthesis on a worker thread.

Trace mode (`with_trace_synthesis`) additionally constructs each constraint's linear
combinations without storing R1CS constraints and records aggregate statistics
(constraint count, LC term totals/max/histograms, variable counts by mode) so the
ZPU memory/ISA sizing can be derived from the real EpochProgram:

- constraints = 33,387
- variables = 33,238 (constant 2,114 / public 500 / private 30,624)
- LC variable terms a/b/c = 50,511 / 55,417 / 36,434 (total 142,362)
- max LC terms a/b/c = 257 / 226 / 253

`with_trace_tape` additionally captures allocated public/private leaf values and up to
`limit` constraints (A/B/C linear combinations with terms, coefficients, constants),
used by `dump-synthesis-trace` and the ZPU trace verifier.

Patched gadget/network crates for witness-op tracing:

- `snarkvm-circuit-types-field/`: Field `mul`, `inv`, `div`, `ternary`, `neq`,
  `inv_or_one`, and `to_bits`/`to_lower_bits`/`to_upper_bits` `field_to_bit` ops;
- `snarkvm-circuit-types-boolean/`: Boolean `and`/`or`/`xor`/`nand`/`nor`/`ternary`;
- `snarkvm-circuit-network/`: delegates `trace_witness_op(_imm)` through `AleoV0` to
  the environment (without this, tracing under `AleoV0` was a no-op).

A full EpochProgram trace records 30,624 witness ops covering all 30,624 private
variables with only 501 public input leaves; the Python compiler lowers them to
110,119 ZPU instructions and the reference VM recomputes/verifies all 30,624 outputs
bit-exactly. `dump-synthesis-trace --field-demo` exports a small real Field gadget gate
for VM + Verilator RTL verification.

Verified by `cargo test --manifest-path prover/Cargo.toml --release` which compares
leaves against stock snarkVM for multiple counters and checks trace stats consistency.
