// Copyright (c) 2019-2026 Provable Inc.
// This file is part of the snarkVM library.

// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at:

// http://www.apache.org/licenses/LICENSE-2.0

// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

use crate::{ConstraintUnsatisfied, Mode, helpers::Constraint, *};

use core::{
    cell::{Cell, RefCell},
    fmt,
    sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
};
use snarkvm_fields::One;
use snarkvm_utilities::ToBytes;
use std::sync::{Arc, Mutex};

type Field = <console::MainnetV0 as console::Environment>::Field;

thread_local! {
    static VARIABLE_LIMIT: Cell<Option<u64>> = const { Cell::new(None) };
    static CONSTRAINT_LIMIT: Cell<Option<u64>> = const { Cell::new(None) };
    static NON_ZERO_LIMIT: Cell<Option<(u64, u64, u64)>> = const { Cell::new(None) };
    pub(super) static CIRCUIT: RefCell<R1CS<Field>> = RefCell::new(R1CS::new());
    static IN_WITNESS: Cell<bool> = const { Cell::new(false) };
    static ZERO: LinearCombination<Field> = LinearCombination::zero();
    static ONE: LinearCombination<Field> = LinearCombination::one();
    static FAST_ENFORCE_COUNT: Cell<u64> = const { Cell::new(0) };
    static PENDING_TRACE_VARS: RefCell<Vec<Variable<Field>>> = const { RefCell::new(Vec::new()) };
}

static FAST_SYNTHESIS_ACTIVE: AtomicUsize = AtomicUsize::new(0);

// -----------------------------------------------------------------------------
// Synthesis trace statistics (offline analysis of the real EpochProgram circuit).
// Enabled only inside `with_trace_synthesis`, which implies fast synthesis.
// Counters are process-wide because snarkVM may synthesize on a worker thread.
// -----------------------------------------------------------------------------
static TRACE_ENABLED: AtomicBool = AtomicBool::new(false);
static TRACE_CONSTRAINTS: AtomicU64 = AtomicU64::new(0);
static TRACE_TERMS_A: AtomicU64 = AtomicU64::new(0);
static TRACE_TERMS_B: AtomicU64 = AtomicU64::new(0);
static TRACE_TERMS_C: AtomicU64 = AtomicU64::new(0);
static TRACE_MAX_A: AtomicU64 = AtomicU64::new(0);
static TRACE_MAX_B: AtomicU64 = AtomicU64::new(0);
static TRACE_MAX_C: AtomicU64 = AtomicU64::new(0);
static TRACE_HIST_A: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];
static TRACE_HIST_B: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];
static TRACE_HIST_C: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];
static TRACE_CONSTANTS: AtomicU64 = AtomicU64::new(0);
static TRACE_PUBLIC: AtomicU64 = AtomicU64::new(0);
static TRACE_PRIVATE: AtomicU64 = AtomicU64::new(0);
static TRACE_TAPE_ACTIVE: AtomicBool = AtomicBool::new(false);
static TRACE_TAPE_FULL: AtomicBool = AtomicBool::new(false);
static TRACE_TAPE_LIMIT: AtomicU64 = AtomicU64::new(0);
static TRACE_TAPE: Mutex<Option<TraceTape>> = Mutex::new(None);

/// A public/private variable allocated during traced synthesis.
#[derive(Clone, Debug)]
pub struct TraceVariable {
    pub is_public: bool,
    pub index: u64,
    pub value: Field,
    pub scope: String,
}

impl TraceVariable {
    pub fn value_hex(&self) -> String {
        field_hex(&self.value)
    }
}

/// One variable term of a tracked linear combination.
#[derive(Clone, Debug)]
pub struct TraceTerm {
    pub is_public: bool,
    pub index: u64,
    pub coeff: Field,
}

impl TraceTerm {
    pub fn coeff_hex(&self) -> String {
        field_hex(&self.coeff)
    }
}

/// Serializable snapshot of one tracked linear combination.
#[derive(Clone, Debug)]
pub struct TraceLc {
    pub constant: Field,
    pub terms: Vec<TraceTerm>,
}

impl TraceLc {
    pub fn constant_hex(&self) -> String {
        field_hex(&self.constant)
    }
}

/// One R1CS constraint `A * B = C` captured from synthesis.
#[derive(Clone, Debug)]
pub struct TraceConstraint {
    pub a: TraceLc,
    pub b: TraceLc,
    pub c: TraceLc,
}

/// One witness-level gadget operation producing `out` from up to three operand LCs.
#[derive(Clone, Debug)]
pub struct TraceWitnessOp {
    pub op: &'static str,
    pub out: TraceVariable,
    pub a: TraceLc,
    pub b: TraceLc,
    pub c: TraceLc,
    pub imm: u32,
}

/// Collected trace: leaf variable values plus up to `limit` constraints.
#[derive(Clone, Debug, Default)]
pub struct TraceTape {
    pub variables: Vec<TraceVariable>,
    pub constraints: Vec<TraceConstraint>,
    pub ops: Vec<TraceWitnessOp>,
}

fn field_hex(value: &Field) -> String {
    use core::fmt::Write;
    let bytes = value.to_bytes_le().expect("field serialization");
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes.iter().rev() {
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

fn same_private_var(a: &Variable<Field>, b: &Variable<Field>) -> bool {
    match (a, b) {
        (Variable::Private(x), Variable::Private(y)) => x.0 == y.0,
        _ => false,
    }
}

fn clear_pending_trace_vars() {
    PENDING_TRACE_VARS.with(|pending| pending.borrow_mut().clear());
}

fn record_witness_op(
    op: &'static str,
    out: &Variable<Field>,
    a: &LinearCombination<Field>,
    b: &LinearCombination<Field>,
    c: &LinearCombination<Field>,
    imm: u32,
) {
    if TRACE_TAPE_ACTIVE.load(Ordering::Relaxed) {
        // An explicit witness op supersedes auto-derivation for this variable.
        PENDING_TRACE_VARS.with(|pending| {
            pending.borrow_mut().retain(|v| !same_private_var(v, out));
        });
    }
    if TRACE_TAPE_ACTIVE.load(Ordering::Relaxed) && !op.is_empty() {
        if let Ok(mut guard) = TRACE_TAPE.lock() {
            if let Some(tape) = guard.as_mut() {
                let (is_public, index) = match out {
                    Variable::Public(iv) => (true, iv.0),
                    Variable::Private(iv) => (false, iv.0),
                    Variable::Constant(_) => return,
                };
                tape.ops.push(TraceWitnessOp {
                    op,
                    out: TraceVariable { is_public, index, value: out.value(), scope: String::new() },
                    a: trace_lc(a),
                    b: trace_lc(b),
                    c: trace_lc(c),
                    imm,
                });
            }
        }
    }
}

/// Derive a witness op for private variables created by raw `witness!`/`new_witness`
/// calls (e.g. inside BHP hasher gadgets) from the constraint that defines them:
///   - out in C with coefficient +1: `A * B == out + rest` => `mac(out = A*B - rest)`
///   - out in A/B with coefficient +1: `out * D == N`     => `div(out = N/D)`
/// The constraint is consumed by the immediate `enforce` after the witness allocation.
fn auto_trace_pending_vars(
    a: &LinearCombination<Field>,
    b: &LinearCombination<Field>,
    c: &LinearCombination<Field>,
) {
    if !TRACE_TAPE_ACTIVE.load(Ordering::Relaxed) {
        return;
    }
    let pending = PENDING_TRACE_VARS.with(|p| p.borrow().clone());
    if pending.is_empty() {
        return;
    }
    let one = Field::one();
    let find_coeff = |lc: &LinearCombination<Field>, var: &Variable<Field>| -> Option<Field> {
        lc.terms_iter().find_map(|(v, coeff)| if same_private_var(v, var) { Some(*coeff) } else { None })
    };
    for var in pending {
        let ca = find_coeff(a, &var);
        let cb = find_coeff(b, &var);
        let cc = find_coeff(c, &var);
        let occurrences = ca.is_some() as u8 + cb.is_some() as u8 + cc.is_some() as u8;
        if occurrences != 1 {
            continue;
        }
        let coeff = ca.or(cb).or(cc).unwrap();
        if coeff != one {
            continue;
        }
        let out_lc = LinearCombination::from(var.clone());
        if cc.is_some() {
            let rest = c.clone() - var.clone();
            let neg_rest = -rest;
            record_witness_op("mac", &var, a, b, &neg_rest, 0);
        } else if cb.is_some() {
            // A * out == C
            record_witness_op("div", &var, c, a, &out_lc, 0);
        } else {
            // out * B == C
            record_witness_op("div", &var, c, b, &out_lc, 0);
        }
        PENDING_TRACE_VARS.with(|p| p.borrow_mut().retain(|v| !same_private_var(v, &var)));
    }
}

fn trace_lc(lc: &LinearCombination<Field>) -> TraceLc {
    let mut constant = lc.constant_term();
    let mut terms = Vec::with_capacity(lc.num_terms());
    for (variable, coefficient) in lc.terms_iter() {
        match variable {
            Variable::Constant(value) => constant += **value * *coefficient,
            Variable::Public(index_value) => {
                let (index, _) = index_value.as_ref();
                terms.push(TraceTerm { is_public: true, index: *index, coeff: *coefficient });
            }
            Variable::Private(index_value) => {
                let (index, _) = index_value.as_ref();
                terms.push(TraceTerm { is_public: false, index: *index, coeff: *coefficient });
            }
        }
    }
    TraceLc { constant, terms }
}

fn reset_trace_stats() {
    TRACE_CONSTRAINTS.store(0, Ordering::SeqCst);
    TRACE_TERMS_A.store(0, Ordering::SeqCst);
    TRACE_TERMS_B.store(0, Ordering::SeqCst);
    TRACE_TERMS_C.store(0, Ordering::SeqCst);
    TRACE_MAX_A.store(0, Ordering::SeqCst);
    TRACE_MAX_B.store(0, Ordering::SeqCst);
    TRACE_MAX_C.store(0, Ordering::SeqCst);
    for i in 0..16 {
        TRACE_HIST_A[i].store(0, Ordering::SeqCst);
        TRACE_HIST_B[i].store(0, Ordering::SeqCst);
        TRACE_HIST_C[i].store(0, Ordering::SeqCst);
    }
    TRACE_CONSTANTS.store(0, Ordering::SeqCst);
    TRACE_PUBLIC.store(0, Ordering::SeqCst);
    TRACE_PRIVATE.store(0, Ordering::SeqCst);
    clear_pending_trace_vars();
}

fn snapshot_trace_stats() -> SynthesisTraceStats {
    let hist = |arr: &[AtomicU64; 16]| {
        let mut out = [0u64; 16];
        for (i, slot) in arr.iter().enumerate() {
            out[i] = slot.load(Ordering::SeqCst);
        }
        out
    };
    SynthesisTraceStats {
        constraints: TRACE_CONSTRAINTS.load(Ordering::SeqCst),
        terms_a: TRACE_TERMS_A.load(Ordering::SeqCst),
        terms_b: TRACE_TERMS_B.load(Ordering::SeqCst),
        terms_c: TRACE_TERMS_C.load(Ordering::SeqCst),
        max_terms_a: TRACE_MAX_A.load(Ordering::SeqCst),
        max_terms_b: TRACE_MAX_B.load(Ordering::SeqCst),
        max_terms_c: TRACE_MAX_C.load(Ordering::SeqCst),
        hist_terms_a: hist(&TRACE_HIST_A),
        hist_terms_b: hist(&TRACE_HIST_B),
        hist_terms_c: hist(&TRACE_HIST_C),
        num_constants: TRACE_CONSTANTS.load(Ordering::SeqCst),
        num_public: TRACE_PUBLIC.load(Ordering::SeqCst),
        num_private: TRACE_PRIVATE.load(Ordering::SeqCst),
    }
}

/// Aggregate statistics collected while tracing one full circuit synthesis.
#[derive(Clone, Debug, Default)]
pub struct SynthesisTraceStats {
    pub constraints: u64,
    pub terms_a: u64,
    pub terms_b: u64,
    pub terms_c: u64,
    pub max_terms_a: u64,
    pub max_terms_b: u64,
    pub max_terms_c: u64,
    /// Histogram of linear-combination term counts, last bucket = >= 15.
    pub hist_terms_a: [u64; 16],
    pub hist_terms_b: [u64; 16],
    pub hist_terms_c: [u64; 16],
    pub num_constants: u64,
    pub num_public: u64,
    pub num_private: u64,
}

impl SynthesisTraceStats {
    pub fn num_variables(&self) -> u64 {
        self.num_constants + self.num_public + self.num_private
    }

    pub fn total_lc_terms(&self) -> u64 {
        self.terms_a + self.terms_b + self.terms_c
    }
}

impl fmt::Display for SynthesisTraceStats {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(
            f,
            "constraints={} vars={} (const={} public={} private={}) lc_terms a/b/c={}/{}/{} max a/b/c={}/{}/{} hist_a={:?} hist_b={:?} hist_c={:?}",
            self.constraints,
            self.num_variables(),
            self.num_constants,
            self.num_public,
            self.num_private,
            self.terms_a,
            self.terms_b,
            self.terms_c,
            self.max_terms_a,
            self.max_terms_b,
            self.max_terms_c,
            self.hist_terms_a,
            self.hist_terms_b,
            self.hist_terms_c,
        )
    }
}

struct TraceGuard;
impl Drop for TraceGuard {
    fn drop(&mut self) {
        clear_pending_trace_vars();
        TRACE_ENABLED.store(false, Ordering::SeqCst);
        TRACE_TAPE_ACTIVE.store(false, Ordering::SeqCst);
    }
}

/// Runs fast synthesis while collecting constraint/LC/variable statistics.
///
/// The trace mode constructs each constraint's linear combinations (but does not store R1CS
/// constraints) so offline tooling can size ZPU memories and plan gadget lowering. Intended
/// for single-synthesis analysis, not the throughput prover path.
pub fn with_trace_synthesis<T>(logic: impl FnOnce() -> T) -> (T, SynthesisTraceStats) {
    reset_trace_stats();
    TRACE_TAPE_ACTIVE.store(false, Ordering::SeqCst);
    TRACE_TAPE_LIMIT.store(0, Ordering::SeqCst);
    TRACE_ENABLED.store(true, Ordering::SeqCst);
    let _guard = TraceGuard;
    let output = with_fast_synthesis(logic);
    let stats = snapshot_trace_stats();
    (output, stats)
}

/// Runs fast synthesis and captures leaf variable values plus up to `limit` constraints.
///
/// The tape is intended for offline compiler/RTL validation (e.g. lowering real snarkVM
/// constraints into ZPU LC/MUL microcode); it is not used by the throughput prover path.
pub fn with_trace_tape<T>(
    limit: usize,
    logic: impl FnOnce() -> T,
) -> (T, SynthesisTraceStats, TraceTape) {
    reset_trace_stats();
    TRACE_TAPE_LIMIT.store(limit as u64, Ordering::SeqCst);
    TRACE_TAPE_FULL.store(false, Ordering::SeqCst);
    if let Ok(mut tape) = TRACE_TAPE.lock() {
        *tape = Some(TraceTape::default());
    }
    TRACE_TAPE_ACTIVE.store(true, Ordering::SeqCst);
    TRACE_ENABLED.store(true, Ordering::SeqCst);
    let _guard = TraceGuard;
    let output = with_fast_synthesis(logic);
    let stats = snapshot_trace_stats();
    let tape = TRACE_TAPE.lock().ok().and_then(|mut guard| guard.take()).unwrap_or_default();
    TRACE_TAPE_LIMIT.store(0, Ordering::SeqCst);
    (output, stats, tape)
}

/// Runs synthesis without storing R1CS constraints (only variable values/public/private order are kept).
/// The flag is process-wide because snarkVM may spawn a worker thread inside SynthesisPuzzle::to_leaves.
/// Multiple prover workers run concurrently, so this is reference-counted: fast synthesis stays
/// active until every concurrent/nested caller has finished.
pub fn with_fast_synthesis<T>(logic: impl FnOnce() -> T) -> T {
    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            FAST_SYNTHESIS_ACTIVE.fetch_sub(1, Ordering::SeqCst);
        }
    }
    FAST_SYNTHESIS_ACTIVE.fetch_add(1, Ordering::SeqCst);
    let _guard = Guard;
    logic()
}

pub fn is_fast_synthesis() -> bool {
    FAST_SYNTHESIS_ACTIVE.load(Ordering::SeqCst) > 0
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct Circuit;

impl crate::sealed_circuit_environment::Sealed for Circuit {}

impl Environment for Circuit {
    type Affine = <console::MainnetV0 as console::Environment>::Affine;
    type BaseField = Field;
    type Network = console::MainnetV0;
    type ScalarField = <console::MainnetV0 as console::Environment>::Scalar;

    /// Returns the `zero` constant.
    fn zero() -> LinearCombination<Self::BaseField> {
        ZERO.with(|zero| zero.clone())
    }

    /// Returns the `one` constant.
    fn one() -> LinearCombination<Self::BaseField> {
        ONE.with(|one| one.clone())
    }

    /// Returns a new variable of the given mode and value.
    fn new_variable(mode: Mode, value: Self::BaseField) -> Variable<Self::BaseField> {
        IN_WITNESS.with(|in_witness| {
            // Ensure we are not in witness mode.
            if !in_witness.get() {
                if is_fast_synthesis() {
                    if TRACE_ENABLED.load(Ordering::Relaxed) {
                        match mode {
                            Mode::Constant => TRACE_CONSTANTS.fetch_add(1, Ordering::Relaxed),
                            Mode::Public => TRACE_PUBLIC.fetch_add(1, Ordering::Relaxed),
                            Mode::Private => TRACE_PRIVATE.fetch_add(1, Ordering::Relaxed),
                        };
                    }
                    let variable = match mode {
                        Mode::Constant => Variable::Constant(Arc::new(value)),
                        Mode::Public => CIRCUIT.with(|circuit| circuit.borrow_mut().new_public(value)),
                        Mode::Private => CIRCUIT.with(|circuit| circuit.borrow_mut().new_private(value)),
                    };
                    if TRACE_TAPE_ACTIVE.load(Ordering::Relaxed) && !mode.is_constant() {
                        if let Ok(mut guard) = TRACE_TAPE.lock() {
                            if let Some(tape) = guard.as_mut() {
                                let scope = CIRCUIT.with(|c| c.borrow().current_scope());
                                tape.variables.push(TraceVariable {
                                    is_public: matches!(mode, Mode::Public),
                                    index: variable.index(),
                                    value: variable.value(),
                                    scope,
                                });
                            }
                        }
                        if matches!(mode, Mode::Private) {
                            PENDING_TRACE_VARS.with(|pending| pending.borrow_mut().push(variable.clone()));
                        }
                    }
                    return variable;
                }
                // Ensure that we do not surpass the variable limit for the circuit.
                VARIABLE_LIMIT.with(|variable_limit| {
                    if let Some(limit) = variable_limit.get() {
                        // Note: because we check > here, one could theoretically construct a
                        // circuit with variable_limit + 1 variables.
                        if Self::num_variables() > limit {
                            Self::halt(format!("Surpassed the variable limit ({limit})"))
                        }
                    }
                });
                CIRCUIT.with(|circuit| match mode {
                    Mode::Constant => circuit.borrow_mut().new_constant(value),
                    Mode::Public => circuit.borrow_mut().new_public(value),
                    Mode::Private => circuit.borrow_mut().new_private(value),
                })
            } else {
                Self::halt("Tried to initialize a new variable in witness mode")
            }
        })
    }

    /// Returns a new witness of the given mode and value.
    fn new_witness<Fn: FnOnce() -> Output::Primitive, Output: Inject>(mode: Mode, logic: Fn) -> Output {
        IN_WITNESS.with(|in_witness| {
            // Set the entire environment to witness mode.
            in_witness.replace(true);

            // Run the logic.
            let output = logic();

            // Return the entire environment from witness mode.
            in_witness.replace(false);

            Inject::new(mode, output)
        })
    }

    // /// Appends the given scope to the current environment.
    // fn push_scope(name: &str) {
    //     CIRCUIT.with(|circuit| {
    //         // Set the entire environment to the new scope.
    //         match Self::cs().push_scope(name) {
    //             Ok(()) => (),
    //             Err(error) => Self::halt(error),
    //         }
    //     })
    // }
    //
    // /// Removes the given scope from the current environment.
    // fn pop_scope(name: &str) {
    //     CIRCUIT.with(|circuit| {
    //         // Return the entire environment to the previous scope.
    //         match Self::cs().pop_scope(name) {
    //             Ok(scope) => {
    //                 scope
    //             }
    //             Err(error) => Self::halt(error),
    //         }
    //     })
    // }

    /// Enters a new scope for the environment.
    fn scope<S: Into<String>, Fn, Output>(name: S, logic: Fn) -> Output
    where
        Fn: FnOnce() -> Output,
    {
        if is_fast_synthesis() {
            return logic();
        }
        IN_WITNESS.with(|in_witness| {
            // Ensure we are not in witness mode.
            if !in_witness.get() {
                CIRCUIT.with(|circuit| {
                    // Set the entire environment to the new scope.
                    let name = name.into();
                    if let Err(error) = circuit.borrow_mut().push_scope(&name) {
                        Self::halt(error)
                    }

                    // Run the logic.
                    let output = logic();

                    // Return the entire environment to the previous scope.
                    if let Err(error) = circuit.borrow_mut().pop_scope(name) {
                        Self::halt(error)
                    }

                    output
                })
            } else {
                Self::halt("Tried to initialize a new scope in witness mode")
            }
        })
    }

    /// Adds one constraint enforcing that `(A * B) == C`.
    fn enforce<Fn, A, B, C>(constraint: Fn) -> Result<(), ConstraintUnsatisfied>
    where
        Fn: FnOnce() -> (A, B, C),
        A: Into<LinearCombination<Self::BaseField>>,
        B: Into<LinearCombination<Self::BaseField>>,
        C: Into<LinearCombination<Self::BaseField>>,
    {
        if is_fast_synthesis() {
            // Constraint operands are pure expressions; skip constructing linear combinations
            // and storing the constraint entirely. Variables/witnesses are already allocated
            // by the caller, preserving the exact leaf sequence.
            if TRACE_ENABLED.load(Ordering::Relaxed) {
                let (a, b, c) = constraint();
                let (a, b, c): (
                    LinearCombination<Self::BaseField>,
                    LinearCombination<Self::BaseField>,
                    LinearCombination<Self::BaseField>,
                ) = (a.into(), b.into(), c.into());
                auto_trace_pending_vars(&a, &b, &c);
                let ta = a.num_terms() as u64;
                let tb = b.num_terms() as u64;
                let tc = c.num_terms() as u64;
                TRACE_CONSTRAINTS.fetch_add(1, Ordering::Relaxed);
                TRACE_TERMS_A.fetch_add(ta, Ordering::Relaxed);
                TRACE_TERMS_B.fetch_add(tb, Ordering::Relaxed);
                TRACE_TERMS_C.fetch_add(tc, Ordering::Relaxed);
                TRACE_MAX_A.fetch_max(ta, Ordering::Relaxed);
                TRACE_MAX_B.fetch_max(tb, Ordering::Relaxed);
                TRACE_MAX_C.fetch_max(tc, Ordering::Relaxed);
                TRACE_HIST_A[ta.min(15) as usize].fetch_add(1, Ordering::Relaxed);
                TRACE_HIST_B[tb.min(15) as usize].fetch_add(1, Ordering::Relaxed);
                TRACE_HIST_C[tc.min(15) as usize].fetch_add(1, Ordering::Relaxed);
                if TRACE_TAPE_ACTIVE.load(Ordering::Relaxed) && !TRACE_TAPE_FULL.load(Ordering::Relaxed) {
                    if let Ok(mut guard) = TRACE_TAPE.lock() {
                        if let Some(tape) = guard.as_mut() {
                            if (tape.constraints.len() as u64) < TRACE_TAPE_LIMIT.load(Ordering::Relaxed) {
                                tape.constraints.push(TraceConstraint {
                                    a: trace_lc(&a),
                                    b: trace_lc(&b),
                                    c: trace_lc(&c),
                                });
                            } else {
                                TRACE_TAPE_FULL.store(true, Ordering::Relaxed);
                            }
                        }
                    }
                }
            } else {
                let _ = constraint;
            }
            FAST_ENFORCE_COUNT.with(|count| count.set(count.get() + 1));
            return Ok(());
        }
        IN_WITNESS.with(|in_witness| {
            // Ensure we are not in witness mode.
            if !in_witness.get() {
                CIRCUIT.with(|circuit| {
                    // Ensure that we do not surpass the constraint limit for the circuit.
                    CONSTRAINT_LIMIT.with(|constraint_limit| {
                        if let Some(limit) = constraint_limit.get() {
                            // Note: because we check > here, one could theoretically construct a
                            // circuit with constraint_limit + 1 constraints.
                            if circuit.borrow().num_constraints() > limit {
                                Self::halt(format!("Surpassed the constraint limit ({limit})"))
                            }
                        }
                    });

                    let (a, b, c) = constraint();
                    let (a, b, c) = (a.into(), b.into(), c.into());

                    // Ensure the constraint is not comprised of constants.
                    match a.is_constant() && b.is_constant() && c.is_constant() {
                        true => {
                            // Evaluate the constant constraint.
                            if a.value() * b.value() != c.value() {
                                return Err(ConstraintUnsatisfied {
                                    a: a.to_string(),
                                    b: b.to_string(),
                                    c: c.to_string(),
                                });
                            }
                        }
                        false => {
                            // Construct the constraint object.
                            let constraint = Constraint(circuit.borrow().scope(), a, b, c);

                            // Ensure that we do not surpass the density limit for the circuit.
                            NON_ZERO_LIMIT.with(|non_zero_limit| {
                                if let Some((limit_a, limit_b, limit_c)) = non_zero_limit.get() {
                                    let (curr_d_a, curr_d_b, curr_d_c) = circuit.borrow().num_nonzeros();
                                    let (d_a, d_b, d_c) = constraint.num_nonzeros();
                                    if curr_d_a.saturating_add(d_a) > limit_a
                                        || curr_d_b.saturating_add(d_b) > limit_b
                                        || curr_d_c.saturating_add(d_c) > limit_c
                                    {
                                        Self::halt(format!(
                                            "Surpassed the circuit density limit (A: {limit_a}, B: {limit_b}, C: {limit_c}). Was ({curr_d_a}, {curr_d_b}, {curr_d_c}) before, tried to add ({d_a}, {d_b}, {d_c})"
                                        ))
                                    }
                                }
                            });

                            // Append the constraint.
                            circuit.borrow_mut().enforce(constraint)
                        }
                    }
                    Ok(())
                })
            } else {
                Self::halt("Tried to add a new constraint in witness mode")
            }
        })
    }

    /// Returns `true` if all constraints in the environment are satisfied.
    fn is_satisfied() -> bool {
        if is_fast_synthesis() {
            return true;
        }
        CIRCUIT.with(|circuit| circuit.borrow().is_satisfied())
    }

    /// Returns `true` if all constraints in the current scope are satisfied.
    fn is_satisfied_in_scope() -> bool {
        if is_fast_synthesis() {
            return true;
        }
        CIRCUIT.with(|circuit| circuit.borrow().is_satisfied_in_scope())
    }

    /// Returns the number of constants in the entire circuit.
    fn num_constants() -> u64 {
        CIRCUIT.with(|circuit| circuit.borrow().num_constants())
    }

    /// Returns the number of public variables in the entire circuit.
    fn num_public() -> u64 {
        CIRCUIT.with(|circuit| circuit.borrow().num_public())
    }

    /// Returns the number of private variables in the entire circuit.
    fn num_private() -> u64 {
        CIRCUIT.with(|circuit| circuit.borrow().num_private())
    }

    /// Returns the number of constant, public, and private variables in the entire circuit.
    fn num_variables() -> u64 {
        CIRCUIT.with(|circuit| circuit.borrow().num_variables())
    }

    /// Returns the number of constraints in the entire circuit.
    fn num_constraints() -> u64 {
        if is_fast_synthesis() {
            return FAST_ENFORCE_COUNT.with(|count| count.get()).max(1);
        }
        CIRCUIT.with(|circuit| circuit.borrow().num_constraints())
    }

    /// Returns the number of nonzeros in the entire circuit.
    fn num_nonzeros() -> (u64, u64, u64) {
        CIRCUIT.with(|circuit| circuit.borrow().num_nonzeros())
    }

    /// Returns the number of constants for the current scope.
    fn num_constants_in_scope() -> u64 {
        CIRCUIT.with(|circuit| circuit.borrow().num_constants_in_scope())
    }

    /// Returns the number of public variables for the current scope.
    fn num_public_in_scope() -> u64 {
        CIRCUIT.with(|circuit| circuit.borrow().num_public_in_scope())
    }

    /// Returns the number of private variables for the current scope.
    fn num_private_in_scope() -> u64 {
        CIRCUIT.with(|circuit| circuit.borrow().num_private_in_scope())
    }

    /// Returns the number of constraints for the current scope.
    fn num_constraints_in_scope() -> u64 {
        CIRCUIT.with(|circuit| circuit.borrow().num_constraints_in_scope())
    }

    /// Returns the number of nonzeros for the current scope.
    fn num_nonzeros_in_scope() -> (u64, u64, u64) {
        CIRCUIT.with(|circuit| circuit.borrow().num_nonzeros_in_scope())
    }

    /// Returns the variable limit for the circuit, if one exists.
    fn get_variable_limit() -> Option<u64> {
        VARIABLE_LIMIT.with(|current_limit| current_limit.get())
    }

    /// Sets the variable limit for the circuit.
    fn set_variable_limit(limit: Option<u64>) {
        VARIABLE_LIMIT.with(|current_limit| current_limit.replace(limit));
    }

    /// Returns the constraint limit for the circuit, if one exists.
    fn get_constraint_limit() -> Option<u64> {
        CONSTRAINT_LIMIT.with(|current_limit| current_limit.get())
    }

    /// Sets the constraint limit for the circuit.
    fn set_constraint_limit(limit: Option<u64>) {
        CONSTRAINT_LIMIT.with(|current_limit| current_limit.replace(limit));
    }

    /// Returns the density limit for the circuit, if one exists.
    fn get_non_zero_limit() -> Option<(u64, u64, u64)> {
        NON_ZERO_LIMIT.with(|current_limit| current_limit.get())
    }

    /// Sets the density limit for the circuit.
    fn set_non_zero_limit(limit: Option<(u64, u64, u64)>) {
        NON_ZERO_LIMIT.with(|current_limit| current_limit.replace(limit));
    }

    fn trace_witness_op(
        op: &'static str,
        out: &Variable<Self::BaseField>,
        a: &LinearCombination<Self::BaseField>,
        b: &LinearCombination<Self::BaseField>,
        c: &LinearCombination<Self::BaseField>,
    ) {
        record_witness_op(op, out, a, b, c, 0);
    }

    fn trace_witness_op_imm(
        op: &'static str,
        out: &Variable<Self::BaseField>,
        a: &LinearCombination<Self::BaseField>,
        b: &LinearCombination<Self::BaseField>,
        c: &LinearCombination<Self::BaseField>,
        imm: u32,
    ) {
        record_witness_op(op, out, a, b, c, imm);
    }

    /// Halts the program from further synthesis, evaluation, and execution in the current environment.
    #[track_caller]
    fn halt<S: Into<String>, T>(message: S) -> T {
        snarkvm_utilities::vm_halt(message.into())
    }

    /// Returns the R1CS circuit, resetting the circuit.
    fn inject_r1cs(r1cs: R1CS<Self::BaseField>) {
        CIRCUIT.with(|circuit| {
            // Ensure the circuit is empty before injecting.
            assert_eq!(0, circuit.borrow().num_constants());
            assert_eq!(1, circuit.borrow().num_public());
            assert_eq!(0, circuit.borrow().num_private());
            assert_eq!(1, circuit.borrow().num_variables());
            assert_eq!(0, circuit.borrow().num_constraints());
            // Inject the R1CS instance.
            let r1cs = circuit.replace(r1cs);
            // Ensure the circuit that was replaced is empty.
            assert_eq!(0, r1cs.num_constants());
            assert_eq!(1, r1cs.num_public());
            assert_eq!(0, r1cs.num_private());
            assert_eq!(1, r1cs.num_variables());
            assert_eq!(0, r1cs.num_constraints());
        })
    }

    /// Returns the R1CS circuit, resetting the circuit.
    fn eject_r1cs_and_reset() -> R1CS<Self::BaseField> {
        let r1cs = Self::swap_circuit_state(CircuitState::fresh()).r1cs;
        FAST_ENFORCE_COUNT.with(|count| count.set(0));
        r1cs
    }

    /// Returns the R1CS assignment of the circuit, resetting the circuit.
    fn eject_assignment_and_reset() -> Assignment<<Self::Network as console::Environment>::Field> {
        Assignment::from(Self::eject_r1cs_and_reset())
    }

    /// Clears the circuit and initializes an empty environment.
    fn reset() {
        Self::swap_circuit_state(CircuitState::fresh());
    }

    /// Replaces this thread's circuit state with the given state, and returns the previous one.
    fn swap_circuit_state(state: CircuitState<Self::BaseField>) -> CircuitState<Self::BaseField> {
        CircuitState {
            in_witness: IN_WITNESS.with(|in_witness| in_witness.replace(state.in_witness)),
            variable_limit: VARIABLE_LIMIT.with(|limit| limit.replace(state.variable_limit)),
            constraint_limit: CONSTRAINT_LIMIT.with(|limit| limit.replace(state.constraint_limit)),
            non_zero_limit: NON_ZERO_LIMIT.with(|limit| limit.replace(state.non_zero_limit)),
            r1cs: CIRCUIT.with(|circuit| circuit.replace(state.r1cs)),
        }
    }
}

impl fmt::Display for Circuit {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        CIRCUIT.with(|circuit| write!(f, "{}", circuit.borrow()))
    }
}

#[cfg(test)]
mod tests {
    use snarkvm_circuit::prelude::*;

    /// Compute 2^EXPONENT - 1, in a purposefully constraint-inefficient manner for testing.
    fn create_example_circuit<E: Environment>() -> Field<E> {
        let one = snarkvm_console_types::Field::<E::Network>::one();
        let two = one + one;

        const EXPONENT: u64 = 64;

        // Compute 2^EXPONENT - 1, in a purposefully constraint-inefficient manner for testing.
        let mut candidate = Field::<E>::new(Mode::Public, one);
        let mut accumulator = Field::new(Mode::Private, two);
        for _ in 0..EXPONENT {
            candidate += &accumulator;
            accumulator *= Field::new(Mode::Private, two);
        }

        assert_eq!((accumulator - Field::one()).eject_value(), candidate.eject_value());
        assert_eq!(2, E::num_public());
        assert_eq!(2 * EXPONENT + 1, E::num_private());
        assert_eq!(EXPONENT, E::num_constraints());
        assert!(E::is_satisfied());

        candidate
    }

    #[test]
    fn test_print_circuit() {
        let _candidate = create_example_circuit::<Circuit>();
        let output = format!("{Circuit}");
        println!("{output}");
    }

    #[test]
    fn test_fresh_circuit_restores_after_nested_scope() {
        crate::environment::fresh_circuit_tests::check_nested::<super::Circuit>(in_witness, set_in_witness);
    }

    #[test]
    fn test_fresh_circuit_restores_after_unwind() {
        crate::environment::fresh_circuit_tests::check_unwind::<super::Circuit>(in_witness, set_in_witness);
    }

    fn in_witness() -> bool {
        super::IN_WITNESS.with(|in_witness| in_witness.get())
    }

    fn set_in_witness(value: bool) {
        super::IN_WITNESS.with(|in_witness| in_witness.set(value))
    }

    #[test]
    fn test_circuit_scope() {
        Circuit::scope("test_circuit_scope", || {
            assert_eq!(0, Circuit::num_constants());
            assert_eq!(1, Circuit::num_public());
            assert_eq!(0, Circuit::num_private());
            assert_eq!(0, Circuit::num_constraints());

            assert_eq!(0, Circuit::num_constants_in_scope());
            assert_eq!(0, Circuit::num_public_in_scope());
            assert_eq!(0, Circuit::num_private_in_scope());
            assert_eq!(0, Circuit::num_constraints_in_scope());
        })
    }
}
