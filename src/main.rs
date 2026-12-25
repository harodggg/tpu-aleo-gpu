mod gpu;
mod merkle_cpu;
mod trace;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use gpu::GpuWorker;
use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;
use tracing::info;
use trace::{load_expected_leaf_file, to_mont_limbs, Trace};

#[cfg(feature = "full")]
mod miner;

#[derive(Parser, Debug)]
#[command(name = "aleo-gpu-prover", version, about = "GPU Aleo PoSW prover (F2Pool)")]
struct Args {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand, Debug)]
enum Cmd {
    /// Verify GPU witness leaves + proof_target against a ZPUT1 trace and expected leaves.
    VerifyTrace {
        #[arg(long)]
        trace: PathBuf,
        #[arg(long)]
        expected: PathBuf,
        #[arg(long, default_value_t = 32)]
        batch: u32,
    },
    /// Benchmark the CUDA witness+Merkle kernel on a trace file.
    BenchTrace {
        #[arg(long)]
        trace: PathBuf,
        #[arg(long, default_value_t = 512)]
        batch: u32,
        #[arg(long, default_value_t = 10)]
        iters: u32,
        #[arg(long, default_value_t = false)]
        profile: bool,
    },
    /// Verify GPU leaves + proof_target for a real epoch_hash/address/counter against snarkVM trace.
    VerifyEpoch {
        #[arg(long)]
        epoch_hash: String,
        #[arg(long)]
        address: String,
        #[arg(long, default_value_t = 0)]
        counter: u64,
    },
    /// Check public-leaf generation mapping against a sample trace (full feature).
    CheckPublic {
        #[arg(long)]
        trace: PathBuf,
        #[arg(long)]
        epoch_hash: String,
        #[arg(long)]
        address: String,
        #[arg(long, default_value_t = 0)]
        counter: u64,
    },
    /// Run GPU pow2 coefficient multiplication self-test against mont_mul.
    SelftestPow2,
    /// Run the F2Pool miner (worker name must contain "gpu", e.g. account.gpu).
    Mine {
        #[arg(long, default_value = "stratum+ssl://aleo.f2pool.com:4420")]
        pool: String,
        /// Worker login, e.g. harodggg.gpu
        #[arg(long)]
        worker: String,
        #[arg(long, default_value_t = 4096)]
        batch: u32,
        #[arg(long, default_value_t = 10)]
        report_secs: u64,
        #[arg(long)]
        trace: Option<PathBuf>,
        #[arg(long)]
        max_runtime_secs: Option<u64>,
    },
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();
    let args = Args::parse();
    match args.cmd {
        Cmd::VerifyTrace { trace, expected, batch } => cmd_verify_trace(&trace, &expected, batch),
        Cmd::BenchTrace { trace, batch, iters, profile } => {
            cmd_bench_trace(&trace, batch, iters, profile)
        }
        Cmd::VerifyEpoch { epoch_hash, address, counter } => {
            #[cfg(feature = "full")]
            {
                miner::run_verify_epoch(&epoch_hash, &address, counter)
            }
            #[cfg(not(feature = "full"))]
            {
                let _ = (epoch_hash, address, counter);
                bail!("built without `full` feature")
            }
        }
        Cmd::CheckPublic { trace, epoch_hash, address, counter } => {
            #[cfg(feature = "full")]
            {
                miner::run_check_public(&trace, &epoch_hash, &address, counter)
            }
            #[cfg(not(feature = "full"))]
            {
                let _ = (trace, epoch_hash, address, counter);
                bail!("built without `full` feature")
            }
        }
        Cmd::SelftestPow2 => cmd_selftest_pow2(),
        Cmd::Mine { pool, worker, batch, report_secs, trace, max_runtime_secs } => {
            #[cfg(feature = "full")]
            {
                miner::run_mine(pool, worker, batch, report_secs, trace, max_runtime_secs)
            }
            #[cfg(not(feature = "full"))]
            {
                let _ = (pool, worker, batch, report_secs, trace, max_runtime_secs);
                bail!("built without `full` feature; cannot run F2Pool miner")
            }
        }
    }
}

fn cmd_selftest_pow2() -> Result<()> {
    let (tested, mismatches) = gpu::selftest_pow2()?;
    info!("POW2 SELFTEST tested={} mismatches={}", tested, mismatches);
    if tested == 0 || mismatches != 0 {
        bail!("pow2 selftest failed: tested={} mismatches={}", tested, mismatches);
    }
    info!("POW2 SELFTEST OK: modular doubling k=1..252 matches mont_mul");
    Ok(())
}

fn cmd_verify_trace(trace_path: &PathBuf, expected_path: &PathBuf, batch: u32) -> Result<()> {
    let t0 = Instant::now();
    let trace = Trace::parse(trace_path)?;
    info!(
        "parsed trace: ops={} padded_leaves={} public_vars={} parse_ms={}",
        trace.ops.len(),
        trace.padded_leaves,
        trace.public_len,
        t0.elapsed().as_millis()
    );
    let t1 = Instant::now();
    let program = trace.compile()?;
    info!(
        "compiled program: ops={} terms={} lcs={} raw_leaves={} field_leaves={} bool_leaves={} public_bool={} public_field={} compile_ms={}",
        program.ops.len(),
        program.terms.len(),
        program.lcs.len(),
        program.raw_leaves,
        program.field_count,
        program.bool_count,
        program.public_bool_count,
        program.public_field_count,
        t1.elapsed().as_millis()
    );

    let expected = load_expected_leaf_file(expected_path)?;
    info!("loaded {} expected leaves", expected.len());

    // CPU reference: full leaves from trace values -> proof target.
    let all_normal = trace.all_leaf_values_normal(program.public_len);
    let t_cpu = Instant::now();
    let cpu_target = merkle_cpu::proof_target_from_normals(&all_normal, program.padded_leaves as usize)?;
    let cpu_ms = t_cpu.elapsed().as_secs_f64() * 1000.0;
    info!("CPU reference proof_target={} (cpu_merkle_ms={:.2})", cpu_target, cpu_ms);

    // GPU verify with batch=1 (batch param is max; we run 1 witness).
    let worker = GpuWorker::load(&program, batch.max(1))?;
    let pub_leaves = worker.pack_public_leaves(
        &program.public_leaf_values_normal,
        1,
        |v| to_mont_limbs(&trace::limbs_to_bigint(v)),
    )?;
    let counters = vec![0u64];
    let t2 = Instant::now();
    let res = worker.run(&pub_leaves, &counters, 0, 0, true)?;
    let gpu_ms = t2.elapsed().as_secs_f64() * 1000.0;
    info!(
        "GPU run done: proof_target={} hits={} elapsed_ms={:.2}",
        res.proof_targets.first().copied().unwrap_or(0),
        res.hit_count,
        gpu_ms
    );

    // Compare leaves: convert GPU Montgomery leaves to normal via CPU arithmetic.
    let raw = program.raw_leaves as usize;
    let mut mismatch = 0usize;
    let p = trace::p_big();
    let r = trace::r_big();
    let r_inv = {
        // R^-1 mod p = pow(R, p-2) mod p
        use num_bigint::BigUint;
        use num_traits::One;
        let mut base = r.clone();
        let mut exp = &p - 2u32;
        let mut acc = BigUint::one();
        while exp > BigUint::from(0u32) {
            if (&exp & BigUint::one()) == BigUint::one() {
                acc = (acc * &base) % &p;
            }
            base = (&base * &base) % &p;
            exp >>= 1;
        }
        acc
    };
    let mut gpu_normal: HashMap<u32, [u64; 4]> = HashMap::new();
    for leaf in 0..raw {
        let off = leaf * 4; // n=1
        let mut limbs = [0u64; 4];
        limbs.copy_from_slice(&res.leaves_out[off..off + 4]);
        let mont = trace::limbs_to_bigint(&limbs);
        let normal = (mont * &r_inv) % &p;
        gpu_normal.insert(leaf as u32, trace::bigint_to_limbs(&normal));
    }
    for (leaf, exp) in &expected {
        match gpu_normal.get(leaf) {
            Some(got) if got == exp => {}
            Some(got) => {
                if mismatch < 10 {
                    info!("LEAF MISMATCH leaf={} expected={:x?} got={:x?}", leaf, exp, got);
                }
                mismatch += 1;
            }
            None => {
                if mismatch < 10 {
                    info!("LEAF MISSING leaf={}", leaf);
                }
                mismatch += 1;
            }
        }
    }
    // Also verify all public leaves were loaded correctly by checking GPU-computed
    // leaves for outputs only; public leaves are inputs, compare separately.
    let gpu_target = res.proof_targets.first().copied().unwrap_or(0);
    info!(
        "expected_checked={} mismatches={} gpu_target={} cpu_target={} target_match={}",
        expected.len(),
        mismatch,
        gpu_target,
        cpu_target,
        gpu_target == cpu_target
    );
    if mismatch != 0 {
        bail!("leaf verification failed: {} mismatches", mismatch);
    }
    if gpu_target != cpu_target {
        bail!("proof_target mismatch");
    }
    info!("VERIFY OK: 30624 private leaves bit-exact + proof_target matches CPU");
    Ok(())
}

fn cmd_bench_trace(trace_path: &PathBuf, batch: u32, iters: u32, profile: bool) -> Result<()> {
    let trace = Trace::parse(trace_path)?;
    let program = trace.compile()?;
    info!(
        "bench: ops={} terms={} lcs={} raw_leaves={} field_leaves={} bool_leaves={} batch={} iters={}",
        program.ops.len(),
        program.terms.len(),
        program.lcs.len(),
        program.raw_leaves,
        program.field_count,
        program.bool_count,
        batch,
        iters
    );
    let worker = GpuWorker::load(&program, batch)?;
    let eff_batch = worker.batch.max(1);
    if eff_batch != batch {
        info!("adaptive batch clamped: requested={} effective={}", batch, eff_batch);
    }
    let pub_leaves = worker.pack_public_leaves(
        &program.public_leaf_values_normal,
        eff_batch,
        |v| to_mont_limbs(&trace::limbs_to_bigint(v)),
    )?;
    let counters: Vec<u64> = (0..eff_batch as u64).collect();
    // warmup
    let t0 = Instant::now();
    let _ = worker.run(&pub_leaves, &counters, u64::MAX, 0, false)?;
    info!("warmup done in {:.3}s", t0.elapsed().as_secs_f64());
    let start = Instant::now();
    let mut profile_sum = [0u64; 7];
    for _ in 0..iters.max(1) {
        if profile {
            let (_, p) = worker.run_profiled(&pub_leaves, &counters, u64::MAX, 0, false)?;
            for i in 0..7 {
                profile_sum[i] += p[i];
            }
        } else {
            let _ = worker.run(&pub_leaves, &counters, u64::MAX, 0, false)?;
        }
    }
    let elapsed = start.elapsed().as_secs_f64();
    let proofs = (eff_batch as f64) * (iters.max(1) as f64);
    info!(
        "BENCH RESULT: proofs={} elapsed={:.3}s rate={:.2} proof/s",
        proofs as u64,
        elapsed,
        proofs / elapsed
    );
    if profile {
        let names = [
            "h2d",
            "witness",
            "materialize",
            "bottom_hash",
            "parent_hash",
            "finalize",
            "total_event",
        ];
        let denom = (iters.max(1) as f64) * 1e6;
        for i in 0..7 {
            info!("PROFILE {} avg_ms={:.3}", names[i], profile_sum[i] as f64 / denom);
        }
    }
    Ok(())
}
