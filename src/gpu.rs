//! Runtime FFI binding to the CUDA shared library `libgpu_kernel.so`.

use crate::trace::{
    bool_from_normal_limbs, CompiledProgram, GpuBitOut, GpuHit, GpuLc, GpuOp, GpuTerm, BOOL_FLAG,
};
use anyhow::{anyhow, bail, Context, Result};
use libloading::Library;
use std::ffi::{c_char, c_int, c_void, CStr};
use std::path::PathBuf;

type CreateFn = unsafe extern "C" fn(
    *const GpuOp,
    u32,
    *const GpuTerm,
    u32,
    *const GpuLc,
    u32,
    *const GpuBitOut,
    u32,
    *const u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    *const u32,
    *const u32,
    *const u32,
) -> *mut c_void;
type DestroyFn = unsafe extern "C" fn(*mut c_void);
type RunFn = unsafe extern "C" fn(
    *mut c_void,
    *const u32,
    *const u64,
    *const u64,
    u32,
    u64,
    u32,
    c_int,
    *mut u64,
    *mut u64,
    *mut u32,
    *mut GpuHit,
) -> c_int;
type RunProfiledFn = unsafe extern "C" fn(
    *mut c_void,
    *const u32,
    *const u64,
    *const u64,
    u32,
    u64,
    u32,
    c_int,
    *mut u64,
    *mut u64,
    *mut u32,
    *mut GpuHit,
    *mut u64,
) -> c_int;
type ErrorFn = unsafe extern "C" fn() -> *const c_char;

/// Phase timings returned by `GpuWorker::run_profiled`, in nanoseconds:
/// `[h2d, witness, materialize, bottom_hash, parent_hash, finalize, total]`.
pub type PhaseProfile = [u64; 7];

/// Split, compact public leaves for a batch of witnesses:
/// - `bools`: `[public_bool_count * ceil(n/32)]` u32 bitsets (bool-major,
///   one bit per witness in each 32-bit word).
/// - `fields`: `[public_field_count * n * 4]` u64 limbs (Montgomery), field-major.
pub struct PackedPublicLeaves {
    pub bools: Vec<u32>,
    pub fields: Vec<u64>,
}

pub struct GpuWorker {
    _lib: Library,
    worker: *mut c_void,
    destroy: DestroyFn,
    run: RunFn,
    run_profiled: RunProfiledFn,
    last_error: ErrorFn,
    pub batch: u32,
    pub public_len: u32,
    pub raw_leaves: u32,
    pub leaf_desc: Vec<u32>,
    pub public_bool_count: u32,
    pub public_field_count: u32,
}

unsafe impl Send for GpuWorker {}

impl GpuWorker {
    pub fn load(program: &CompiledProgram, batch: u32) -> Result<Self> {
        let lib_path = std::env::var("ALEO_GPU_LIB")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from("./libgpu_kernel.so"));
        let lib = unsafe { Library::new(&lib_path) }
            .with_context(|| format!("load CUDA library {}", lib_path.display()))?;
        unsafe {
            let create: CreateFn = *lib.get(b"gpu_worker_create\0")?;
            let destroy: DestroyFn = *lib.get(b"gpu_worker_destroy\0")?;
            let run: RunFn = *lib.get(b"gpu_worker_run\0")?;
            let run_profiled: RunProfiledFn = *lib.get(b"gpu_worker_run_profiled\0")?;
            let last_error: ErrorFn = *lib.get(b"gpu_last_error\0")?;
            // Adaptive batch size: bit-packed bool leaves + field leaves + compact
            // sparse Merkle tree nodes (only padding-free internal nodes; leaf hashes
            // are fused into bottom_hash_kernel). Keep ~18GiB budget so large epochs
            // still fit on a 24GB RTX 4090.
            let max_leaves = program.padded_leaves;
            let num_nodes = (max_leaves - 1) / 7;
            let mut sparse_nodes = 0u64;
            let mut divisor = 8u64;
            while divisor <= max_leaves as u64 {
                sparse_nodes += (program.raw_leaves as u64 + divisor - 1) / divisor;
                divisor *= 8;
            }
            // The tree buffer also serves as the temporary LC result cache during
            // witness generation, so it must hold max(sparse_nodes, lc_count) slots.
            let tree_slots = (sparse_nodes as u32).max(program.lcs.len() as u32);
            let per_witness = (program.field_count as u64) * 32
                + ((program.bool_count as u64 + 7) / 8)
                + (tree_slots as u64) * 32;
            let budget: u64 = 18u64 * 1024 * 1024 * 1024;
            let mut eff_batch = batch.min((budget / per_witness.max(1)).max(1) as u32);
            if eff_batch > 64 {
                eff_batch = (eff_batch / 64) * 64;
            }
            // Verify exact total including 32-bit bool word rounding.
            loop {
                let nwords = (eff_batch as u64 + 31) / 32;
                let need = (program.field_count as u64) * eff_batch as u64 * 32
                    + (program.bool_count as u64) * nwords * 4
                    + (tree_slots as u64) * eff_batch as u64 * 32;
                if need <= budget || eff_batch <= 1 {
                    break;
                }
                let unit = per_witness.max(1);
                let drop = ((need - budget + unit - 1) / unit).max(1) as u32;
                eff_batch = eff_batch.saturating_sub(drop).max(1);
                if eff_batch > 64 {
                    eff_batch = (eff_batch / 64) * 64;
                }
            }
            let empty_hash = crate::merkle_cpu::empty_hash_words();
            // Levels 0..=9 zero-subtree hashes (Z0 = zero leaf hash, Zl = parent(Z(l-1) x8)).
            let zero_subtrees = crate::merkle_cpu::zero_subtree_hashes(9);
            let one_leaf_hash = crate::merkle_cpu::one_leaf_hash_words();
            let worker = create(
                program.ops.as_ptr(),
                program.ops.len() as u32,
                program.terms.as_ptr(),
                program.terms.len() as u32,
                program.lcs.as_ptr(),
                program.lcs.len() as u32,
                program.bit_outs.as_ptr(),
                program.bit_outs.len() as u32,
                program.leaf_desc.as_ptr(),
                program.raw_leaves,
                program.field_count,
                program.bool_count,
                program.public_len,
                program.public_bool_count,
                program.public_field_count,
                program.padded_leaves,
                eff_batch,
                empty_hash.as_ptr(),
                zero_subtrees.as_ptr(),
                one_leaf_hash.as_ptr(),
            );
            let last_error_str = unsafe {
                let p = last_error();
                if p.is_null() {
                    "unknown CUDA error".to_string()
                } else {
                    CStr::from_ptr(p).to_string_lossy().to_string()
                }
            };
            if worker.is_null() {
                return Err(anyhow!(
                    "gpu_worker_create failed (batch={}): {}",
                    eff_batch,
                    last_error_str
                ));
            }
            Ok(Self {
                _lib: lib,
                worker,
                destroy,
                run,
                run_profiled,
                last_error,
                batch: eff_batch,
                public_len: program.public_len,
                raw_leaves: program.raw_leaves,
                leaf_desc: program.leaf_desc.clone(),
                public_bool_count: program.public_bool_count,
                public_field_count: program.public_field_count,
            })
        }
    }

    fn err(&self) -> String {
        unsafe {
            let p = (self.last_error)();
            if p.is_null() {
                "unknown CUDA error".to_string()
            } else {
                CStr::from_ptr(p).to_string_lossy().to_string()
            }
        }
    }

    /// Build compact public leaf buffers for `n` witnesses using the same public
    /// values for every witness. Boolean leaves become uint8 0/1; field leaves
    /// stay 32-byte Montgomery limbs.
    pub fn pack_public_leaves(
        &self,
        public_normal: &[[u64; 4]],
        n: u32,
        convert_to_mont: impl Fn(&[u64; 4]) -> [u64; 4],
    ) -> Result<PackedPublicLeaves> {
        if n == 0 {
            bail!("pack_public_leaves: n must be > 0");
        }
        let nl = self.public_len as usize;
        if public_normal.len() < nl {
            bail!(
                "public leaf values len {} < public_len {}",
                public_normal.len(),
                nl
            );
        }
        let n_usize = n as usize;
        let nwords = (n_usize + 31) / 32;
        let nb = self.public_bool_count as usize;
        let nf = self.public_field_count as usize;
        let mut bools = vec![0u32; nb * nwords];
        let mut fields = vec![0u64; nf * n_usize * 4];
        for leaf in 0..nl {
            let desc = *self
                .leaf_desc
                .get(leaf)
                .ok_or_else(|| anyhow!("public leaf {} missing descriptor", leaf))?;
            if desc & BOOL_FLAG != 0 {
                let slot = (desc & !BOOL_FLAG) as usize;
                if slot >= nb {
                    bail!("public bool leaf {} slot {} >= {}", leaf, slot, nb);
                }
                let b = bool_from_normal_limbs(&public_normal[leaf]).ok_or_else(|| {
                    anyhow!(
                        "public boolean leaf {} has non-boolean value {:x?}",
                        leaf,
                        public_normal[leaf]
                    )
                })?;
                if b != 0 {
                    let full_words = n_usize / 32;
                    for g in 0..full_words {
                        bools[slot * nwords + g] = u32::MAX;
                    }
                    let rem = n_usize % 32;
                    if rem != 0 {
                        bools[slot * nwords + full_words] = (1u32 << rem) - 1;
                    }
                }
            } else {
                let slot = desc as usize;
                if slot >= nf {
                    bail!("public field leaf {} slot {} >= {}", leaf, slot, nf);
                }
                let m = convert_to_mont(&public_normal[leaf]);
                for w in 0..n_usize {
                    let off = (slot * n_usize + w) * 4;
                    fields[off..off + 4].copy_from_slice(&m);
                }
            }
        }
        Ok(PackedPublicLeaves { bools, fields })
    }

    /// Run a batch of n witnesses. If verify_mode != 0, proof targets (n) and all
    /// raw leaves (n * raw_leaves * 4 u64, original leaf order Montgomery Fe) are
    /// copied back to host for compatibility with the existing verification ABI.
    pub fn run(
        &self,
        pub_leaves: &PackedPublicLeaves,
        counters: &[u64],
        target: u64,
        generation: u32,
        verify_mode: bool,
    ) -> Result<RunResult> {
        self.run_with_profile(pub_leaves, counters, target, generation, verify_mode, std::ptr::null_mut())
    }

    /// Same as `run`, additionally returning per-phase CUDA event timings.
    pub fn run_profiled(
        &self,
        pub_leaves: &PackedPublicLeaves,
        counters: &[u64],
        target: u64,
        generation: u32,
        verify_mode: bool,
    ) -> Result<(RunResult, PhaseProfile)> {
        let mut profile = [0u64; 7];
        let res = self.run_with_profile(
            pub_leaves,
            counters,
            target,
            generation,
            verify_mode,
            profile.as_mut_ptr(),
        )?;
        Ok((res, profile))
    }

    fn run_with_profile(
        &self,
        pub_leaves: &PackedPublicLeaves,
        counters: &[u64],
        target: u64,
        generation: u32,
        verify_mode: bool,
        profile_ptr: *mut u64,
    ) -> Result<RunResult> {
        let n = counters.len() as u32;
        if n == 0 || n > self.batch {
            return Err(anyhow!("invalid batch n={} max={}", n, self.batch));
        }
        let n_usize = n as usize;
        let bool_nwords = (n_usize + 31) / 32;
        let need_bools = self.public_bool_count as usize * bool_nwords;
        let need_fields = self.public_field_count as usize * n_usize * 4;
        if pub_leaves.bools.len() < need_bools {
            return Err(anyhow!(
                "packed public bools len {} < {}",
                pub_leaves.bools.len(),
                need_bools
            ));
        }
        if pub_leaves.fields.len() < need_fields {
            return Err(anyhow!(
                "packed public fields len {} < {}",
                pub_leaves.fields.len(),
                need_fields
            ));
        }
        let mut proof_targets = if verify_mode { vec![0u64; n_usize] } else { Vec::new() };
        let mut leaves_out = if verify_mode {
            vec![0u64; self.raw_leaves as usize * n_usize * 4]
        } else {
            Vec::new()
        };
        let mut hit_count: u32 = 0;
        let mut hits = vec![GpuHit::default(); 64];
        let rc = unsafe {
            if profile_ptr.is_null() {
                (self.run)(
                    self.worker,
                    if need_bools > 0 {
                        pub_leaves.bools.as_ptr()
                    } else {
                        std::ptr::null()
                    },
                    if need_fields > 0 {
                        pub_leaves.fields.as_ptr()
                    } else {
                        std::ptr::null()
                    },
                    counters.as_ptr(),
                    n,
                    target,
                    generation,
                    verify_mode as c_int,
                    if verify_mode { proof_targets.as_mut_ptr() } else { std::ptr::null_mut() },
                    if verify_mode { leaves_out.as_mut_ptr() } else { std::ptr::null_mut() },
                    &mut hit_count,
                    hits.as_mut_ptr(),
                )
            } else {
                (self.run_profiled)(
                    self.worker,
                    if need_bools > 0 {
                        pub_leaves.bools.as_ptr()
                    } else {
                        std::ptr::null()
                    },
                    if need_fields > 0 {
                        pub_leaves.fields.as_ptr()
                    } else {
                        std::ptr::null()
                    },
                    counters.as_ptr(),
                    n,
                    target,
                    generation,
                    verify_mode as c_int,
                    if verify_mode { proof_targets.as_mut_ptr() } else { std::ptr::null_mut() },
                    if verify_mode { leaves_out.as_mut_ptr() } else { std::ptr::null_mut() },
                    &mut hit_count,
                    hits.as_mut_ptr(),
                    profile_ptr,
                )
            }
        };
        if rc != 0 {
            return Err(anyhow!("gpu_worker_run failed rc={}: {}", rc, self.err()));
        }
        Ok(RunResult {
            proof_targets,
            leaves_out,
            hit_count,
            hits,
        })
    }
}

impl Drop for GpuWorker {
    fn drop(&mut self) {
        unsafe {
            (self.destroy)(self.worker);
        }
    }
}

pub struct RunResult {
    pub proof_targets: Vec<u64>,
    pub leaves_out: Vec<u64>,
    pub hit_count: u32,
    pub hits: Vec<GpuHit>,
}

/// GPU self-test: compare `mul_pow2_double(v, k)` against
/// `mont_mul(v, to_mont(2^k))` for 1000 deterministic field values and
/// every k in 1..=252. Returns `(tested_pairs, mismatches)`.
pub fn selftest_pow2() -> Result<(u32, u32)> {
    let lib_path = std::env::var("ALEO_GPU_LIB")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("./libgpu_kernel.so"));
    let lib = unsafe { Library::new(&lib_path) }
        .with_context(|| format!("load CUDA library {}", lib_path.display()))?;
    unsafe {
        let f: unsafe extern "C" fn(
            *const u64,
            u32,
            *const u64,
            u32,
            *mut u32,
            *mut u32,
        ) -> c_int = *lib.get(b"gpu_selftest_pow2\0")?;
        let err_fn: unsafe extern "C" fn() -> *const c_char = *lib.get(b"gpu_last_error\0")?;

        use num_bigint::BigUint;
        let p = crate::trace::p_big();
        let mut x = BigUint::from(0x9E37_79B9_7F4A_7C15u64);
        let mul = BigUint::from(6364136223846793005u64);
        let add = BigUint::from(1442695040888963407u64);
        let mut vals = Vec::with_capacity(1000 * 4);
        for _ in 0..1000 {
            x = (x * &mul + &add) % &p;
            vals.extend_from_slice(&crate::trace::bigint_to_limbs(&x));
        }
        let mut coeffs = Vec::with_capacity(252 * 4);
        for k in 1..=252u32 {
            let v = BigUint::from(1u32) << k;
            coeffs.extend_from_slice(&crate::trace::to_mont_limbs(&v));
        }
        let mut tested = 0u32;
        let mut mismatches = 0u32;
        let rc = f(
            vals.as_ptr(),
            1000,
            coeffs.as_ptr(),
            252,
            &mut tested,
            &mut mismatches,
        );
        if rc != 0 {
            let p = err_fn();
            let msg = if p.is_null() {
                "unknown CUDA error".to_string()
            } else {
                CStr::from_ptr(p).to_string_lossy().to_string()
            };
            bail!("gpu_selftest_pow2 failed rc={}: {}", rc, msg);
        }
        Ok((tested, mismatches))
    }
}
