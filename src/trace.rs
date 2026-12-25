//! ZPUT1 trace parsing and compilation into flat GPU program arrays.

use anyhow::{anyhow, bail, Context, Result};
use num_bigint::BigUint;
use num_traits::Zero;
use std::collections::{HashMap, HashSet};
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

pub const NO_LC: u32 = u32::MAX;
pub const BOOL_FLAG: u32 = 0x8000_0000;
pub const DIRECT_BOOL_FLAG: u32 = 0x4000_0000;
/// LC operand flags for the per-witness LC result cache (stored in the
/// Merkle tree scratch buffer before hashing starts).
pub const CACHE_STORE_FLAG: u32 = 0x2000_0000;
pub const CACHE_LOAD_FLAG: u32 = 0x1000_0000;
pub const LC_ID_MASK: u32 = 0x0fff_ffff;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuLc {
    pub start: u32,
    pub len: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuBitOut {
    pub out_leaf: u32,
    pub bit: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuOp {
    pub kind: u32,
    pub out_leaf: u32,
    pub imm: u32,
    pub a_lc: u32,
    pub b_lc: u32,
    pub c_lc: u32,
    pub out_start: u32,
    pub out_count: u32,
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
    pub lcs: Vec<GpuLc>,
    pub bit_outs: Vec<GpuBitOut>,
    pub leaf_desc: Vec<u32>,
    pub field_count: u32,
    pub bool_count: u32,
    pub public_bool_count: u32,
    pub public_field_count: u32,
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

/// If these normal-domain limbs encode a boolean field element (0 or 1),
/// return its compact byte value.
pub fn bool_from_normal_limbs(limbs: &[u64; 4]) -> Option<u8> {
    if limbs[1] == 0 && limbs[2] == 0 && limbs[3] == 0 && limbs[0] <= 1 {
        Some(limbs[0] as u8)
    } else {
        None
    }
}

/// If `v` is a power of two (2^k, k >= 1), return k. Used to mark terms so
/// the GPU can use modular doubling instead of full Montgomery CIOS.
fn pow2_exponent(v: &BigUint) -> Option<u32> {
    let bytes = v.to_bytes_le();
    let mut found: Option<u32> = None;
    for (i, &b) in bytes.iter().enumerate() {
        if b == 0 {
            continue;
        }
        if b.count_ones() != 1 || found.is_some() {
            return None;
        }
        found = Some((i as u32) * 8 + b.trailing_zeros());
    }
    found
}

fn op_kind(name: &str) -> Result<u32> {
    Ok(match name {
        "mul" => 0,
        "field_inv_or_one" => 1,
        "ternary" => 2,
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
        "bool_ternary" => 14,
        "mac" => 15, // out = a * b + c (used for BHP affine witness gadgets)
        other => bail!("unsupported witness op {}", other),
    })
}

fn kind_outputs_bool(kind: u32) -> bool {
    matches!(kind, 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 14)
}

pub fn parse_field_hex(s: &str) -> Result<BigUint> {
    let v = BigUint::parse_bytes(s.as_bytes(), 16).ok_or_else(|| anyhow!("bad field hex {}", s))?;
    Ok(v % p_big())
}

pub fn to_mont_limbs(v_normal: &BigUint) -> [u64; 4] {
    let m = (v_normal % p_big()) * r_big() % p_big();
    bigint_to_limbs(&m)
}

/// Canonicalize one LC: merge same-leaf coefficients mod p, fold constants into leaf 0.
fn canonicalize_lc(lc: &TraceLc, public_len: u32, p: &BigUint) -> Vec<(u32, BigUint)> {
    let mut merged: HashMap<u32, BigUint> = HashMap::new();
    {
        let mut add = |leaf: u32, coeff: &BigUint| {
            if coeff.is_zero() {
                return;
            }
            let entry = merged.entry(leaf).or_insert_with(BigUint::zero);
            let sum = (&*entry + coeff) % p;
            *entry = sum;
        };
        if !lc.constant.is_zero() {
            add(0, &lc.constant);
        }
        for (is_pub, idx, coeff) in &lc.terms {
            if coeff.is_zero() {
                continue;
            }
            let leaf = if *is_pub { *idx as u32 } else { public_len + (*idx as u32) };
            add(leaf, coeff);
        }
    }
    let mut entries: Vec<(u32, BigUint)> = merged
        .into_iter()
        .filter(|(_, v)| !v.is_zero())
        .collect();
    entries.sort_by_key(|(leaf, _)| *leaf);
    entries
}

/// Deduplicate a canonical LC and append its terms/table entry on first use.
/// Terms referencing boolean leaves are tagged with BOOL_FLAG; field leaves use
/// their compact field slot as the term leaf index.
fn intern_lc(
    entries: &[(u32, BigUint)],
    p_minus_one: &BigUint,
    leaf_desc: &[u32],
    terms: &mut Vec<GpuTerm>,
    lcs: &mut Vec<GpuLc>,
    lc_map: &mut HashMap<Vec<(u32, [u64; 4])>, u32>,
) -> Result<u32> {
    let key: Vec<(u32, [u64; 4])> = entries
        .iter()
        .map(|(leaf, coeff)| (*leaf, bigint_to_limbs(coeff)))
        .collect();
    if let Some(&id) = lc_map.get(&key) {
        return Ok(id);
    }
    let id = lcs.len() as u32;
    let start = terms.len() as u32;
    for (leaf, coeff) in entries {
        let desc = *leaf_desc
            .get(*leaf as usize)
            .ok_or_else(|| anyhow!("LC references unclassified leaf {}", leaf))?;
        let (storage_leaf, is_bool) = if desc & BOOL_FLAG != 0 {
            (desc & !BOOL_FLAG, true)
        } else {
            (desc, false)
        };
        // kind layout: bits 0..1 = coefficient kind (0:+1, 1:-1, 2:general,
        // 3:power-of-two), bits 2..9 = pow2 exponent k, bit 31 = boolean leaf.
        // c stores the Montgomery coefficient for both general and pow2 terms
        // (pow2 terms keep it for the large-k fallback and direct bool select).
        let (coeff_kind, pow2_k) = if *coeff == BigUint::from(1u32) {
            (0u32, 0u32)
        } else if *coeff == *p_minus_one {
            (1u32, 0u32)
        } else if let Some(k) = pow2_exponent(coeff) {
            (3u32, k)
        } else {
            (2u32, 0u32)
        };
        let kind = coeff_kind
            | (pow2_k << 2)
            | if is_bool { BOOL_FLAG } else { 0 };
        let c = if coeff_kind >= 2 { to_mont_limbs(coeff) } else { [0; 4] };
        terms.push(GpuTerm { leaf: storage_leaf, kind, c });
    }
    let len = terms.len() as u32 - start;
    lcs.push(GpuLc { start, len });
    lc_map.insert(key, id);
    Ok(id)
}

/// Compile a boolean operand LC. A single boolean leaf with coefficient +1 is
/// encoded directly (DIRECT_BOOL_FLAG | bool_slot) so boolean ops only need a
/// 1-byte load instead of a full Fe LC evaluation + zero test.
fn intern_bool_operand(
    lc: &TraceLc,
    public_len: u32,
    p: &BigUint,
    p_minus_one: &BigUint,
    leaf_desc: &[u32],
    terms: &mut Vec<GpuTerm>,
    lcs: &mut Vec<GpuLc>,
    lc_map: &mut HashMap<Vec<(u32, [u64; 4])>, u32>,
) -> Result<u32> {
    let entries = canonicalize_lc(lc, public_len, p);
    if entries.is_empty() {
        return Ok(NO_LC);
    }
    if entries.len() == 1 {
        let (leaf, coeff) = &entries[0];
        let desc = *leaf_desc
            .get(*leaf as usize)
            .ok_or_else(|| anyhow!("boolean LC references unclassified leaf {}", leaf))?;
        if desc & BOOL_FLAG != 0 && *coeff == BigUint::from(1u32) {
            return Ok(DIRECT_BOOL_FLAG | (desc & !BOOL_FLAG));
        }
    }
    intern_lc(&entries, p_minus_one, leaf_desc, terms, lcs, lc_map)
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
        let mut lcs: Vec<GpuLc> = Vec::new();
        let mut lc_map: HashMap<Vec<(u32, [u64; 4])>, u32> = HashMap::new();
        let mut bit_outs: Vec<GpuBitOut> = Vec::new();
        let mut bit_groups: HashMap<u32, usize> = HashMap::new();
        let mut group_bits: HashMap<u32, Vec<GpuBitOut>> = HashMap::new();
        let mut group_pending: Vec<(usize, u32)> = Vec::new();
        let mut written_leaves: HashSet<u32> = HashSet::new();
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

        // Classify every leaf as boolean (compact uint8 storage) or field
        // (32-byte Montgomery storage). Public leaves are fixed inputs; those
        // whose sample values are 0/1 are boolean. Private leaves are typed by
        // their producing op.
        let mut leaf_is_bool = vec![false; raw_leaves as usize];
        for leaf in 0..public_len as usize {
            leaf_is_bool[leaf] = bool_from_normal_limbs(&pub_vals[leaf]).is_some();
        }
        for op in &self.ops {
            let kind = op_kind(&op.op)?;
            let out_leaf = if op.out_is_public {
                op.out_index
            } else {
                public_len as u64 + op.out_index
            };
            let out_leaf = u32::try_from(out_leaf)
                .map_err(|_| anyhow!("output leaf index overflow"))?;
            if out_leaf as usize >= raw_leaves as usize {
                bail!("op output leaf {} out of range (raw_leaves={})", out_leaf, raw_leaves);
            }
            leaf_is_bool[out_leaf as usize] = kind_outputs_bool(kind);
        }

        let mut leaf_desc = vec![0u32; raw_leaves as usize];
        let mut field_count = 0u32;
        let mut bool_count = 0u32;
        let mut public_bool_count = 0u32;
        let mut public_field_count = 0u32;
        for leaf in 0..raw_leaves as usize {
            if leaf_is_bool[leaf] {
                leaf_desc[leaf] = BOOL_FLAG | bool_count;
                if leaf < public_len as usize {
                    public_bool_count += 1;
                }
                bool_count += 1;
            } else {
                leaf_desc[leaf] = field_count;
                if leaf < public_len as usize {
                    public_field_count += 1;
                }
                field_count += 1;
            }
        }

        for op in &self.ops {
            let kind = op_kind(&op.op)?;
            let out_leaf = if op.out_is_public {
                op.out_index
            } else {
                public_len as u64 + op.out_index
            };
            let out_leaf = u32::try_from(out_leaf)
                .map_err(|_| anyhow!("output leaf index overflow"))?;
            if !written_leaves.insert(out_leaf) {
                bail!("trace SSA violation: leaf {} written more than once", out_leaf);
            }
            let desc = *leaf_desc
                .get(out_leaf as usize)
                .ok_or_else(|| anyhow!("output leaf {} out of range", out_leaf))?;
            if (desc & BOOL_FLAG != 0) != kind_outputs_bool(kind) {
                bail!(
                    "leaf {} classification mismatch for op {} (kind {})",
                    out_leaf,
                    op.op,
                    kind
                );
            }
            let out_storage = desc & !BOOL_FLAG;

            if kind == 7 {
                // field_to_bit ops sharing the same canonical input LC are grouped:
                // evaluate the LC and Montgomery->normal conversion once, then emit
                // every requested bit into its own compact bool leaf slot.
                let entries = canonicalize_lc(&op.a, public_len, &p);
                let lid = intern_lc(
                    &entries,
                    &p_minus_one,
                    &leaf_desc,
                    &mut terms,
                    &mut lcs,
                    &mut lc_map,
                )?;
                if !bit_groups.contains_key(&lid) {
                    let i = ops.len();
                    ops.push(GpuOp {
                        kind: 13,
                        out_leaf: 0,
                        imm: 0,
                        a_lc: lid,
                        b_lc: NO_LC,
                        c_lc: NO_LC,
                        out_start: 0,
                        out_count: 0,
                    });
                    bit_groups.insert(lid, i);
                    group_pending.push((i, lid));
                }
                group_bits
                    .entry(lid)
                    .or_default()
                    .push(GpuBitOut { out_leaf: out_storage, bit: op.imm });
                continue;
            }

            let intern_field = |lc: &TraceLc,
                                terms: &mut Vec<GpuTerm>,
                                lcs: &mut Vec<GpuLc>,
                                lc_map: &mut HashMap<Vec<(u32, [u64; 4])>, u32>|
             -> Result<u32> {
                let entries = canonicalize_lc(lc, public_len, &p);
                intern_lc(&entries, &p_minus_one, &leaf_desc, terms, lcs, lc_map)
            };

            let (a_lc, b_lc, c_lc) = match kind {
                3 | 4 | 5 | 8 | 9 => {
                    let a = intern_bool_operand(
                        &op.a,
                        public_len,
                        &p,
                        &p_minus_one,
                        &leaf_desc,
                        &mut terms,
                        &mut lcs,
                        &mut lc_map,
                    )?;
                    let b = intern_bool_operand(
                        &op.b,
                        public_len,
                        &p,
                        &p_minus_one,
                        &leaf_desc,
                        &mut terms,
                        &mut lcs,
                        &mut lc_map,
                    )?;
                    (a, b, NO_LC)
                }
                14 => {
                    let a = intern_bool_operand(
                        &op.a,
                        public_len,
                        &p,
                        &p_minus_one,
                        &leaf_desc,
                        &mut terms,
                        &mut lcs,
                        &mut lc_map,
                    )?;
                    let b = intern_bool_operand(
                        &op.b,
                        public_len,
                        &p,
                        &p_minus_one,
                        &leaf_desc,
                        &mut terms,
                        &mut lcs,
                        &mut lc_map,
                    )?;
                    let c = intern_bool_operand(
                        &op.c,
                        public_len,
                        &p,
                        &p_minus_one,
                        &leaf_desc,
                        &mut terms,
                        &mut lcs,
                        &mut lc_map,
                    )?;
                    (a, b, c)
                }
                0 | 6 | 10 | 12 => {
                    let a = intern_field(&op.a, &mut terms, &mut lcs, &mut lc_map)?;
                    let b = intern_field(&op.b, &mut terms, &mut lcs, &mut lc_map)?;
                    (a, b, NO_LC)
                }
                1 | 11 => {
                    let a = intern_field(&op.a, &mut terms, &mut lcs, &mut lc_map)?;
                    (a, NO_LC, NO_LC)
                }
                2 | 15 => {
                    let a = intern_field(&op.a, &mut terms, &mut lcs, &mut lc_map)?;
                    let b = intern_field(&op.b, &mut terms, &mut lcs, &mut lc_map)?;
                    let c = intern_field(&op.c, &mut terms, &mut lcs, &mut lc_map)?;
                    (a, b, c)
                }
                _ => (NO_LC, NO_LC, NO_LC),
            };
            ops.push(GpuOp {
                kind,
                out_leaf: out_storage,
                imm: op.imm,
                a_lc,
                b_lc,
                c_lc,
                out_start: 0,
                out_count: 0,
            });
        }

        for (op_idx, lid) in group_pending {
            let bits = group_bits.remove(&lid).unwrap_or_default();
            ops[op_idx].out_start = bit_outs.len() as u32;
            ops[op_idx].out_count = bits.len() as u32;
            bit_outs.extend(bits);
        }

        // Mark repeated LC references: the first reference evaluates the LC and
        // stores the result in the scratch LC cache; later references load it.
        // Leaves are immutable after their producing op, so this is exact.
        let is_lc_ref = |id: u32| id != NO_LC && (id & DIRECT_BOOL_FLAG) == 0;
        let mut lc_uses = vec![0u32; lcs.len()];
        for op in &ops {
            for id in [op.a_lc, op.b_lc, op.c_lc] {
                if is_lc_ref(id) {
                    lc_uses[id as usize] += 1;
                }
            }
        }
        let mut lc_seen = vec![0u32; lcs.len()];
        for op in &mut ops {
            for slot in [&mut op.a_lc, &mut op.b_lc, &mut op.c_lc] {
                let id = *slot;
                if is_lc_ref(id) {
                    let idx = id as usize;
                    if lc_uses[idx] > 1 {
                        let flag = if lc_seen[idx] == 0 {
                            CACHE_STORE_FLAG
                        } else {
                            CACHE_LOAD_FLAG
                        };
                        *slot = id | flag;
                        lc_seen[idx] += 1;
                    }
                }
            }
        }

        Ok(CompiledProgram {
            ops,
            terms,
            lcs,
            bit_outs,
            leaf_desc,
            field_count,
            bool_count,
            public_bool_count,
            public_field_count,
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
