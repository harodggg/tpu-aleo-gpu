//! ZPUT1 trace parsing and compilation into flat GPU program arrays.

use anyhow::{anyhow, bail, Context, Result};
use num_bigint::BigUint;
use num_traits::Zero;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

pub const P_HEX: &str = "12ab655e9a2ca55660b44d1e5c37b00159aa76fed00000010a11800000000001";
pub const ARITY: usize = 8;
pub const DEPTH: u8 = 9;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuTerm {
    pub leaf: u32,
    pub kind: u32,
    pub c: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuOp {
    pub kind: u32,
    pub out_leaf: u32,
    pub imm: u32,
    pub a_start: u32,
    pub a_len: u32,
    pub b_start: u32,
    pub b_len: u32,
    pub c_start: u32,
    pub c_len: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuHit {
    pub generation: u32,
    pub _pad: u32,
    pub counter: u64,
    pub proof_target: u64,
}

pub struct CompiledProgram {
    pub ops: Vec<GpuOp>,
    pub terms: Vec<GpuTerm>,
    pub public_len: u32,
    pub raw_leaves: u32,
    pub padded_leaves: u32,
    pub public_leaf_values_normal: Vec<[u64; 4]>,
}

#[derive(Debug, Clone)]
pub struct TraceLc {
    pub constant: BigUint,
    pub terms: Vec<(bool, u64, BigUint)>,
}

#[derive(Debug, Clone)]
pub struct TraceOp {
    pub op: String,
    pub out_is_public: bool,
    pub out_index: u64,
    pub out_value: BigUint,
    pub imm: u32,
    pub a: TraceLc,
    pub b: TraceLc,
    pub c: TraceLc,
}

pub struct Trace {
    pub padded_leaves: u32,
    pub public_values: HashMap<u64, BigUint>,
    pub private_values: HashMap<u64, BigUint>,
    pub public_len: u64,
    pub ops: Vec<TraceOp>,
}

pub fn p_big() -> BigUint {
    BigUint::parse_bytes(P_HEX.as_bytes(), 16).unwrap()
}

pub fn r_big() -> BigUint {
    (BigUint::from(1u64) << 256u32) % p_big()
}

/// Convert a canonical field element (< P) into GPU limb layout [u64;4]
/// where memory order is 8 little-endian u32 limbs.
pub fn bigint_to_limbs(v: &BigUint) -> [u64; 4] {
    let mut bytes = v.to_bytes_le();
    bytes.resize(32, 0);
    let mut out = [0u64; 4];
    for i in 0..4 {
        out[i] = u64::from_le_bytes(bytes[i * 8..(i + 1) * 8].try_into().unwrap());
    }
    out
}

pub fn limbs_to_bigint(l: &[u64; 4]) -> BigUint {
    let mut bytes = [0u8; 32];
    for i in 0..4 {
        bytes[i * 8..(i + 1) * 8].copy_from_slice(&l[i].to_le_bytes());
    }
    BigUint::from_bytes_le(&bytes)
}

pub fn parse_field_hex(s: &str) -> Result<BigUint> {
    let v = BigUint::parse_bytes(s.as_bytes(), 16).ok_or_else(|| anyhow!("bad field hex {}", s))?;
    Ok(v % p_big())
}

pub fn to_mont_limbs(v_normal: &BigUint) -> [u64; 4] {
    let m = (v_normal % p_big()) * r_big() % p_big();
    bigint_to_limbs(&m)
}

impl Trace {
    pub fn parse(path: &Path) -> Result<Self> {
        let f = File::open(path).with_context(|| format!("open trace {}", path.display()))?;
        let mut r = BufReader::with_capacity(1 << 20, f);
        let mut line = String::new();
        r.read_line(&mut line)?;
        if line.trim() != "ZPUT1" {
            bail!("bad trace header");
        }
        line.clear();
        r.read_line(&mut line)?;
        let hdr: Vec<&str> = line.split_whitespace().collect();
        if hdr.len() != 2 || hdr[0] != "LEAVES" {
            bail!("bad LEAVES header");
        }
        let padded_leaves: u32 = hdr[1].parse()?;
        let mut public_values = HashMap::new();
        let mut private_values = HashMap::new();
        let mut public_len = 1u64;
        let mut ops = Vec::new();

        let read_lc = |r: &mut BufReader<File>, first: &str| -> Result<TraceLc> {
            let parts: Vec<&str> = first.split_whitespace().collect();
            if parts.len() < 3 {
                bail!("bad LC line: {}", first.trim());
            }
            let constant = parse_field_hex(parts[1])?;
            let n: usize = parts[2].parse()?;
            let mut terms = Vec::with_capacity(n);
            for _ in 0..n {
                let mut t = String::new();
                r.read_line(&mut t)?;
                let tp: Vec<&str> = t.split_whitespace().collect();
                if tp.len() != 4 || tp[0] != "T" {
                    bail!("bad term line: {}", t.trim());
                }
                terms.push((
                    tp[1] == "1",
                    tp[2].parse()?,
                    parse_field_hex(tp[3])?,
                ));
            }
            Ok(TraceLc { constant, terms })
        };

        loop {
            line.clear();
            let nread = r.read_line(&mut line)?;
            if nread == 0 {
                break;
            }
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.is_empty() {
                continue;
            }
            match parts[0] {
                "V" => {
                    if parts.len() != 4 {
                        bail!("bad V line {}", line.trim());
                    }
                    let is_pub = parts[1] == "1";
                    let idx: u64 = parts[2].parse()?;
                    let val = parse_field_hex(parts[3])?;
                    if is_pub {
                        public_values.insert(idx, val);
                        public_len = public_len.max(idx + 1);
                    } else {
                        private_values.insert(idx, val);
                    }
                }
                "C" => {
                    // Constraints are not needed for the witness op program; skip 3 LCs.
                    for _ in 0..3 {
                        let mut l = String::new();
                        r.read_line(&mut l)?;
                        let lp: Vec<&str> = l.split_whitespace().collect();
                        let n: usize = lp[2].parse()?;
                        for _ in 0..n {
                            let mut t = String::new();
                            r.read_line(&mut t)?;
                        }
                    }
                }
                "OP" => {
                    let op_name = parts[2].to_string();
                    let out_is_public = parts[3] == "1";
                    let out_index: u64 = parts[4].parse()?;
                    let out_value = parse_field_hex(parts[5])?;
                    let imm: u32 = if parts.len() >= 7 { parts[6].parse()? } else { 0 };
                    let mut l = String::new();
                    r.read_line(&mut l)?;
                    let a = read_lc(&mut r, &l)?;
                    l.clear();
                    r.read_line(&mut l)?;
                    let b = read_lc(&mut r, &l)?;
                    l.clear();
                    r.read_line(&mut l)?;
                    let c = read_lc(&mut r, &l)?;
                    ops.push(TraceOp {
                        op: op_name,
                        out_is_public,
                        out_index,
                        out_value,
                        imm,
                        a,
                        b,
                        c,
                    });
                }
                other => bail!("unexpected trace section {}", other),
            }
        }

        Ok(Self {
            padded_leaves,
            public_values,
            private_values,
            public_len,
            ops,
        })
    }

    pub fn compile(&self) -> Result<CompiledProgram> {
        let public_len = self.public_len as u32;
        let raw_leaves = public_len
            .checked_add(self.private_values.len() as u32)
            .ok_or_else(|| anyhow!("leaf count overflow"))?;
        let p = p_big();
        let p_minus_one = &p - 1u32;
        let mut terms: Vec<GpuTerm> = Vec::new();
        let mut ops = Vec::with_capacity(self.ops.len());

        // Leaf 0 is the builtin public constant one; it is initialized by the host.
        let mut pub_vals = Vec::with_capacity(public_len as usize);
        for idx in 0..public_len as u64 {
            let v = self
                .public_values
                .get(&idx)
                .cloned()
                .unwrap_or_else(BigUint::zero);
            pub_vals.push(bigint_to_limbs(&v));
        }

        let push_lc = |lc: &TraceLc, terms: &mut Vec<GpuTerm>| -> (u32, u32) {
            let start = terms.len() as u32;
            let mut push_term = |leaf: u32, coeff: &BigUint| {
                if coeff.is_zero() {
                    return;
                }
                if *coeff == BigUint::from(1u32) {
                    terms.push(GpuTerm { leaf, kind: 0, c: [0; 4] });
                } else if *coeff == p_minus_one {
                    terms.push(GpuTerm { leaf, kind: 1, c: [0; 4] });
                } else {
                    terms.push(GpuTerm {
                        leaf,
                        kind: 2,
                        c: to_mont_limbs(coeff),
                    });
                }
            };
            if !lc.constant.is_zero() {
                push_term(0, &lc.constant);
            }
            for (is_pub, idx, coeff) in &lc.terms {
                let leaf = if *is_pub { *idx as u32 } else { public_len + *idx as u32 };
                push_term(leaf, coeff);
            }
            (start, (terms.len() as u32) - start)
        };

        for op in &self.ops {
            let kind = match op.op.as_str() {
                "mul" => 0u32,
                "field_inv_or_one" => 1,
                "ternary" | "bool_ternary" => 2,
                "bool_and" => 3,
                "bool_or" => 4,
                "bool_xor" => 5,
                "field_neq" => 6,
                "field_to_bit" => 7,
                "bool_nand" => 8,
                "bool_nor" => 9,
                "udivbit" => 10,
                "inv" => 11,
                "div" => 12,
                other => bail!("unsupported witness op {}", other),
            };
            let (a_start, a_len) = push_lc(&op.a, &mut terms);
            let (b_start, b_len) = push_lc(&op.b, &mut terms);
            let (c_start, c_len) = push_lc(&op.c, &mut terms);
            let out_leaf = if op.out_is_public {
                op.out_index as u32
            } else {
                public_len + op.out_index as u32
            };
            ops.push(GpuOp {
                kind,
                out_leaf,
                imm: op.imm,
                a_start,
                a_len,
                b_start,
                b_len,
                c_start,
                c_len,
            });
        }

        Ok(CompiledProgram {
            ops,
            terms,
            public_len,
            raw_leaves,
            padded_leaves: self.padded_leaves,
            public_leaf_values_normal: pub_vals,
        })
    }

    /// Full leaf normal values in leaf order (public then private).
    pub fn all_leaf_values_normal(&self, public_len: u32) -> Vec<[u64; 4]> {
        let mut out = Vec::with_capacity((public_len as usize) + self.private_values.len());
        for i in 0..public_len as u64 {
            let v = self.public_values.get(&i).cloned().unwrap_or_else(BigUint::zero);
            out.push(bigint_to_limbs(&v));
        }
        let max_priv = self.private_values.keys().copied().max().unwrap_or(0);
        for i in 0..=max_priv {
            let v = self.private_values.get(&i).cloned().unwrap_or_else(BigUint::zero);
            out.push(bigint_to_limbs(&v));
        }
        out
    }
}

pub fn load_expected_leaf_file(path: &Path) -> Result<HashMap<u32, [u64; 4]>> {
    let f = File::open(path).with_context(|| format!("open expected {}", path.display()))?;
    let mut out = HashMap::new();
    for line in BufReader::new(f).lines() {
        let line = line?;
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let (idx, val) = line.split_once('=').ok_or_else(|| anyhow!("bad expected line {}", line))?;
        let idx: u32 = idx.parse()?;
        let v = parse_field_hex(val)?;
        out.insert(idx, bigint_to_limbs(&v));
    }
    Ok(out)
}

/// Parse hex public leaves file if present; returns leaf-order values normal.
pub fn parse_public_leaf_csv(path: &Path) -> Result<HashMap<u32, [u64; 4]>> {
    load_expected_leaf_file(path)
}
