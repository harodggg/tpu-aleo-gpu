//! Runtime FFI binding to the CUDA shared library `libgpu_kernel.so`.

use crate::trace::{CompiledProgram, GpuBitOut, GpuHit, GpuLc, GpuOp, GpuTerm};
use anyhow::{anyhow, Context, Result};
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
    u32,
    u32,
    u32,
    u32,
    *const u32,
    *const u32,
) -> *mut c_void;
type DestroyFn = unsafe extern "C" fn(*mut c_void);
type RunFn = unsafe extern "C" fn(
    *mut c_void,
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
type ErrorFn = unsafe extern "C" fn() -> *const c_char;

pub struct GpuWorker {
    _lib: Library,
    worker: *mut c_void,
    destroy: DestroyFn,
    run: RunFn,
    last_error: ErrorFn,
    pub batch: u32,
    pub public_len: u32,
    pub raw_leaves: u32,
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
            let last_error: ErrorFn = *lib.get(b"gpu_last_error\0")?;
            // Adaptive batch size: leaves (raw_leaves*32) + tree buffer
            // ((num_nodes + raw_leaves)*32) per witness on device. Keep ~18GiB budget
            // so epochs with large padded trees still fit on a 24GB RTX 4090.
            let max_leaves = program.padded_leaves;
            let num_nodes = (max_leaves - 1) / 7;
            // Leaves (raw_leaves*32) + internal Merkle nodes only (num_nodes*32);
            // leaf hashes are fused into the bottom parent hash kernel.
            let per_witness = ((program.raw_leaves as u64) + (num_nodes as u64)) * 32;
            let budget: u64 = 18u64 * 1024 * 1024 * 1024;
            let mut eff_batch = batch.min((budget / per_witness.max(1)).max(1) as u32);
            if eff_batch > 64 {
                eff_batch = (eff_batch / 64) * 64;
            }
            let empty_hash = crate::merkle_cpu::empty_hash_words();
            let zero_leaf_hash = crate::merkle_cpu::zero_leaf_hash_words();
            let worker = create(
                program.ops.as_ptr(),
                program.ops.len() as u32,
                program.terms.as_ptr(),
                program.terms.len() as u32,
                program.lcs.as_ptr(),
                program.lcs.len() as u32,
                program.bit_outs.as_ptr(),
                program.bit_outs.len() as u32,
                program.public_len,
                program.raw_leaves,
                program.padded_leaves,
                eff_batch,
                empty_hash.as_ptr(),
                zero_leaf_hash.as_ptr(),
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
                return Err(anyhow!("gpu_worker_create failed (batch={}): {}", eff_batch, last_error_str));
            }
            Ok(Self {
                _lib: lib,
                worker,
                destroy,
                run,
                last_error,
                batch: eff_batch,
                public_len: program.public_len,
                raw_leaves: program.raw_leaves,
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

    /// Build leaf-major public leaf buffer (Montgomery limbs) for n witnesses.
    pub fn pack_public_leaves(
        &self,
        public_normal: &[[u64; 4]],
        n: u32,
        convert_to_mont: impl Fn(&[u64; 4]) -> [u64; 4],
    ) -> Vec<u64> {
        let nl = self.public_len as usize;
        let mut out = vec![0u64; nl * n as usize * 4];
        for leaf in 0..nl {
            let m = convert_to_mont(&public_normal[leaf]);
            for w in 0..n as usize {
                let off = (leaf * n as usize + w) * 4;
                out[off..off + 4].copy_from_slice(&m);
            }
        }
        out
    }

    /// Run a batch of n witnesses. If verify_mode != 0, proof targets (n) and all
    /// raw leaves (n * raw_leaves * 4 u64) are copied back to host.
    pub fn run(
        &self,
        pub_leaves_mont: &[u64],
        counters: &[u64],
        target: u64,
        generation: u32,
        verify_mode: bool,
    ) -> Result<RunResult> {
        let n = counters.len() as u32;
        if n == 0 || n > self.batch {
            return Err(anyhow!("invalid batch n={} max={}", n, self.batch));
        }
        let mut proof_targets = if verify_mode { vec![0u64; n as usize] } else { Vec::new() };
        let mut leaves_out = if verify_mode {
            vec![0u64; self.raw_leaves as usize * n as usize * 4]
        } else {
            Vec::new()
        };
        let mut hit_count: u32 = 0;
        let mut hits = vec![GpuHit::default(); 64];
        let rc = unsafe {
            (self.run)(
                self.worker,
                pub_leaves_mont.as_ptr(),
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
