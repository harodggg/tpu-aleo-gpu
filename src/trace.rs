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
    pub leaf_class: Vec<u32>,
    pub compact_tree_nodes: u32,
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
        "mul_to_bit" => 16, // bit imm of field product a*b (integer mul witness bits)
        other => bail!("unsupported witness op {}", other),
    })
}

fn kind_outputs_bool(kind: u32) -> bool {
    matches!(kind, 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 14 | 16)
}

pub fn parse_field_hex(s: &str) -> Result<BigUint> {
    let v = BigUint::parse_bytes(s.as_bytes(), 16).ok_or_else(|| anyhow!("bad field hex {}", s))?;
    Ok(v % p_big())
}

pub fn to_mont_limbs(v_normal: &BigUint) -> [u64; 4] {
    let m = (v_normal % p_big()) * r_big() % p_big();
    bigint_to_limbs(&m)
}

#[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct StructLc {
    constant: [u64; 4],
    terms: Vec<(u32, [u64; 4])>,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct OpKey {
    op: String,
    imm: u32,
    a: StructLc,
    b: StructLc,
    c: StructLc,
}

/// Canonicalize an LC for structural equivalence across leaves: leaves are
/// replaced by their structural class id, equal classes are merged, and the
/// constant is kept separately (never merged into a leaf).
fn canonicalize_struct_lc(
    lc: &TraceLc,
    public_len: u32,
    p: &BigUint,
    leaf_class: &[u32],
) -> Result<StructLc> {
    let mut merged: HashMap<u32, BigUint> = HashMap::new();
    for (is_pub, idx, coeff) in &lc.terms {
        if coeff.is_zero() {
            continue;
        }
        let leaf = if *is_pub { *idx as u32 } else { public_len + (*idx as u32) };
        let cls = *leaf_class
            .get(leaf as usize)
            .ok_or_else(|| anyhow!("struct LC references leaf {} out of range", leaf))?;
        if cls == u32::MAX {
            bail!("struct LC references leaf {} before its defining op", leaf);
        }
        let entry = merged.entry(cls).or_insert_with(BigUint::zero);
        let sum = (&*entry + coeff) % p;
        *entry = sum;
    }
    let mut terms: Vec<(u32, [u64; 4])> = merged
        .into_iter()
        .filter(|(_, v)| !v.is_zero())
        .map(|(cls, coeff)| (cls, bigint_to_limbs(&coeff)))
        .collect();
    terms.sort_by_key(|(cls, _)| *cls);
    Ok(StructLc {
        constant: bigint_to_limbs(&(&lc.constant % p)),
        terms,
    })
}

/// Canonicalize one LC: merge same-leaf coefficients mod p, fold constants into leaf 0.
/// `leaf_alias` maps every leaf index to the representative leaf of its structural class.
fn canonicalize_lc(
    lc: &TraceLc,
    public_len: u32,
    p: &BigUint,
    leaf_alias: &[u32],
) -> Vec<(u32, BigUint)> {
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
            let raw = if *is_pub { *idx as u32 } else { public_len + (*idx as u32) };
            let leaf = leaf_alias.get(raw as usize).copied().unwrap_or(raw);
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
    leaf_alias: &[u32],
    leaf_desc: &[u32],
    terms: &mut Vec<GpuTerm>,
    lcs: &mut Vec<GpuLc>,
    lc_map: &mut HashMap<Vec<(u32, [u64; 4])>, u32>,
) -> Result<u32> {
    let entries = canonicalize_lc(lc, public_len, p, leaf_alias);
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

    pub fn write_zput1(&self, path: &std::path::Path) -> Result<()> {
        use std::io::{BufWriter, Write};
        fn hex64(v: &BigUint) -> String {
            let bytes = v.to_bytes_le();
            let mut s = String::with_capacity(64);
            for i in (0..32usize).rev() {
                let b = bytes.get(i).copied().unwrap_or(0);
                s.push_str(&format!("{:02x}", b));
            }
            s
        }
        let f = File::create(path).with_context(|| format!("create trace {}", path.display()))?;
        let mut w = BufWriter::new(f);
        writeln!(w, "ZPUT1")?;
        writeln!(w, "LEAVES {}", self.padded_leaves)?;
        let mut pubs: Vec<_> = self.public_values.iter().collect();
        pubs.sort_by_key(|(k, _)| **k);
        for (idx, val) in pubs {
            writeln!(w, "V 1 {} {}", idx, hex64(val))?;
        }
        let mut privs: Vec<_> = self.private_values.iter().collect();
        privs.sort_by_key(|(k, _)| **k);
        for (idx, val) in privs {
            writeln!(w, "V 0 {} {}", idx, hex64(val))?;
        }
        for (oi, op) in self.ops.iter().enumerate() {
            writeln!(
                w,
                "OP {} {} {} {} {} {}",
                oi,
                op.op,
                if op.out_is_public { 1 } else { 0 },
                op.out_index,
                hex64(&op.out_value),
                op.imm
            )?;
            for (tag, lc) in [("A", &op.a), ("B", &op.b), ("C", &op.c)] {
                writeln!(w, "{} {} {}", tag, hex64(&lc.constant), lc.terms.len())?;
                for (isp, idx, coeff) in &lc.terms {
                    writeln!(w, "T {} {} {}", if *isp { 1 } else { 0 }, idx, hex64(coeff))?;
                }
            }
        }
        w.flush()?;
        Ok(())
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
        let mut bit_groups: HashMap<(u32, u32, u32), usize> = HashMap::new();
        let mut group_bits: HashMap<(u32, u32, u32), Vec<GpuBitOut>> = HashMap::new();
        let mut group_pending: Vec<(usize, (u32, u32, u32))> = Vec::new();
        let mut written_leaves: HashSet<u32> = HashSet::new();
        let mut ops = Vec::with_capacity(self.ops.len());

        // Private leaves referenced by any witness op's relevant operand LCs.
        // `field_inv_or_one` ops whose output leaf is never consumed only need
        // to populate their leaf value; they can be deferred to a single
        // per-witness batch inversion (one Fermat inversion for all of them).
        let mut referenced_private: HashSet<u32> = HashSet::new();
        for op in &self.ops {
            let k = op_kind(&op.op)?;
            let mut note = |lc: &TraceLc| {
                for (is_pub, idx, coeff) in &lc.terms {
                    if !*is_pub && !coeff.is_zero() {
                        referenced_private.insert(public_len + *idx as u32);
                    }
                }
            };
            match k {
                0 | 3 | 4 | 5 | 6 | 8 | 9 | 10 | 12 | 16 => {
                    note(&op.a);
                    note(&op.b);
                }
                1 | 7 | 11 => note(&op.a),
                2 | 14 | 15 => {
                    note(&op.a);
                    note(&op.b);
                    note(&op.c);
                }
                _ => {}
            }
        }
        let mut deferred_inv_ops: Vec<GpuOp> = Vec::new();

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

        // Structural witness-op deduplication: two ops with the same opcode,
        // immediate and structurally equal operand LCs produce equal outputs for
        // every witness. Alias duplicate leaves to one representative value and
        // skip executing duplicate ops; Merkle leaf positions remain unchanged.
        let mut leaf_class = vec![u32::MAX; raw_leaves as usize];
        let mut class_leaf: Vec<u32> = Vec::new();
        for leaf in 0..public_len as usize {
            leaf_class[leaf] = class_leaf.len() as u32;
            class_leaf.push(leaf as u32);
        }
        let mut op_map: HashMap<OpKey, u32> = HashMap::new();
        let mut op_is_rep = vec![true; self.ops.len()];
        for (oi, op) in self.ops.iter().enumerate() {
            if op.out_is_public {
                continue;
            }
            let out_leaf_u64 = public_len as u64 + op.out_index;
            let out_leaf = u32::try_from(out_leaf_u64)
                .map_err(|_| anyhow!("output leaf index overflow"))?;
            if out_leaf as usize >= raw_leaves as usize {
                bail!("op output leaf {} out of range (raw_leaves={})", out_leaf, raw_leaves);
            }
            let kind = op_kind(&op.op)?;
            let empty_lc = StructLc { constant: [0; 4], terms: Vec::new() };
            let mut a = canonicalize_struct_lc(&op.a, public_len, &p, &leaf_class)?;
            let mut b = if matches!(kind, 1 | 7 | 11) {
                empty_lc.clone()
            } else {
                canonicalize_struct_lc(&op.b, public_len, &p, &leaf_class)?
            };
            let c = if matches!(kind, 2 | 14 | 15) {
                canonicalize_struct_lc(&op.c, public_len, &p, &leaf_class)?
            } else {
                empty_lc
            };
            // Commutative witness ops have the same output value for swapped
            // operands; normalize operand order in the structural dedup key.
            if matches!(kind, 0 | 3 | 4 | 5 | 6 | 8 | 9 | 15 | 16) && b < a {
                std::mem::swap(&mut a, &mut b);
            }
            let key = OpKey { op: op.op.clone(), imm: op.imm, a, b, c };
            if let Some(&cid) = op_map.get(&key) {
                leaf_class[out_leaf as usize] = cid;
                op_is_rep[oi] = false;
            } else {
                let cid = class_leaf.len() as u32;
                class_leaf.push(out_leaf);
                leaf_class[out_leaf as usize] = cid;
                op_map.insert(key, cid);
            }
        }
        // Any private leaf without a witnessed op gets a unique class.
        for leaf in public_len as usize..raw_leaves as usize {
            if leaf_class[leaf] == u32::MAX {
                let cid = class_leaf.len() as u32;
                class_leaf.push(leaf as u32);
                leaf_class[leaf] = cid;
            }
        }
        let leaf_alias: Vec<u32> = (0..raw_leaves as usize)
            .map(|i| {
                let cid = leaf_class[i];
                if cid == u32::MAX { i as u32 } else { class_leaf[cid as usize] }
            })
            .collect();

        // Assign compact bool/field storage slots: public leaves keep the first
        // slots (matching packed public H2D), private structural classes share
        // one slot per unique value.
        let mut leaf_desc = vec![0u32; raw_leaves as usize];
        let mut field_count = 0u32;
        let mut bool_count = 0u32;
        let mut public_bool_count = 0u32;
        let mut public_field_count = 0u32;
        for leaf in 0..public_len as usize {
            if leaf_is_bool[leaf] {
                leaf_desc[leaf] = BOOL_FLAG | bool_count;
                public_bool_count += 1;
                bool_count += 1;
            } else {
                leaf_desc[leaf] = field_count;
                public_field_count += 1;
                field_count += 1;
            }
        }
        let mut class_desc = vec![0u32; class_leaf.len()];
        for (cid, &rep) in class_leaf.iter().enumerate() {
            if (rep as usize) < public_len as usize {
                class_desc[cid] = leaf_desc[rep as usize];
                continue;
            }
            if leaf_is_bool[rep as usize] {
                class_desc[cid] = BOOL_FLAG | bool_count;
                bool_count += 1;
            } else {
                class_desc[cid] = field_count;
                field_count += 1;
            }
        }
        for leaf in public_len as usize..raw_leaves as usize {
            let cid = leaf_class[leaf] as usize;
            let rep = class_leaf[cid] as usize;
            if leaf_is_bool[leaf] != leaf_is_bool[rep] {
                bail!(
                    "structural class mixes bool/field leaves ({} and {})",
                    leaf,
                    rep
                );
            }
            leaf_desc[leaf] = class_desc[cid];
        }

        for (op_idx, op) in self.ops.iter().enumerate() {
            if !op_is_rep[op_idx] {
                continue;
            }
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

            if kind == 10 {
                // Group udivbit ops sharing the same dividend/divisor/width: the
                // division is computed once and each requested quotient/remainder
                // bit is extracted from the same result.
                let entries_a = canonicalize_lc(&op.a, public_len, &p, &leaf_alias);
                let lid_a = intern_lc(
                    &entries_a,
                    &p_minus_one,
                    &leaf_desc,
                    &mut terms,
                    &mut lcs,
                    &mut lc_map,
                )?;
                let entries_b = canonicalize_lc(&op.b, public_len, &p, &leaf_alias);
                let lid_b = intern_lc(
                    &entries_b,
                    &p_minus_one,
                    &leaf_desc,
                    &mut terms,
                    &mut lcs,
                    &mut lc_map,
                )?;
                let width_code = op.imm >> 16;
                let key = (19u32 + width_code, lid_a, lid_b);
                if !bit_groups.contains_key(&key) {
                    let i = ops.len();
                    ops.push(GpuOp {
                        kind: 19,
                        out_leaf: 0,
                        imm: width_code,
                        a_lc: lid_a,
                        b_lc: lid_b,
                        c_lc: NO_LC,
                        out_start: 0,
                        out_count: 0,
                    });
                    bit_groups.insert(key, i);
                    group_pending.push((i, key));
                }
                group_bits.entry(key).or_default().push(GpuBitOut {
                    out_leaf: out_storage,
                    bit: op.imm & 0x1ff,
                });
                continue;
            }

            if kind == 7 || kind == 16 {
                // Grouped bit-extraction ops sharing the same canonical input LC(s):
                // evaluate the LC (and optional product) and Montgomery->normal
                // conversion once, then emit every requested bit into its own compact
                // bool leaf slot.
                //   kind 7  -> GPU op kind 13: bits of LC(a)
                //   kind 16 -> GPU op kind 17: bits of a*b
                let entries_a = canonicalize_lc(&op.a, public_len, &p, &leaf_alias);
                let lid_a = intern_lc(
                    &entries_a,
                    &p_minus_one,
                    &leaf_desc,
                    &mut terms,
                    &mut lcs,
                    &mut lc_map,
                )?;
                let (gpu_kind, lid_b) = if kind == 16 {
                    let entries_b = canonicalize_lc(&op.b, public_len, &p, &leaf_alias);
                    let lid_b = intern_lc(
                        &entries_b,
                        &p_minus_one,
                        &leaf_desc,
                        &mut terms,
                        &mut lcs,
                        &mut lc_map,
                    )?;
                    (17u32, lid_b)
                } else {
                    (13u32, NO_LC)
                };
                let key = (gpu_kind, lid_a, lid_b);
                if !bit_groups.contains_key(&key) {
                    let i = ops.len();
                    ops.push(GpuOp {
                        kind: gpu_kind,
                        out_leaf: 0,
                        imm: 0,
                        a_lc: lid_a,
                        b_lc: lid_b,
                        c_lc: NO_LC,
                        out_start: 0,
                        out_count: 0,
                    });
                    bit_groups.insert(key, i);
                    group_pending.push((i, key));
                }
                group_bits
                    .entry(key)
                    .or_default()
                    .push(GpuBitOut { out_leaf: out_storage, bit: op.imm });
                continue;
            }

            let intern_field = |lc: &TraceLc,
                                terms: &mut Vec<GpuTerm>,
                                lcs: &mut Vec<GpuLc>,
                                lc_map: &mut HashMap<Vec<(u32, [u64; 4])>, u32>|
             -> Result<u32> {
                let entries = canonicalize_lc(lc, public_len, &p, &leaf_alias);
                intern_lc(&entries, &p_minus_one, &leaf_desc, terms, lcs, lc_map)
            };

            let (a_lc, b_lc, c_lc) = match kind {
                3 | 4 | 5 | 8 | 9 => {
                    let a = intern_bool_operand(
                        &op.a,
                        public_len,
                        &p,
                        &p_minus_one,
                        &leaf_alias,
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
                        &leaf_alias,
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
                        &leaf_alias,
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
                        &leaf_alias,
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
                        &leaf_alias,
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
            let defer_inv = kind == 1
                && !op.out_is_public
                && !referenced_private.contains(&out_leaf);
            let emitted = GpuOp {
                kind: if defer_inv { 18 } else { kind },
                out_leaf: out_storage,
                imm: op.imm,
                a_lc,
                b_lc,
                c_lc,
                out_start: 0,
                out_count: 0,
            };
            if defer_inv {
                deferred_inv_ops.push(emitted);
            } else {
                ops.push(emitted);
            }
        }
        // Deferred inverses execute after all main witness ops, so LC cache
        // store/load flags below are assigned in true execution order.
        ops.extend(deferred_inv_ops);

        for (op_idx, key) in group_pending {
            let bits = group_bits.remove(&key).unwrap_or_default();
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
        // Count field-bearing terms per LC: caching a 32-byte result costs one
        // store plus (uses-1) loads, vs re-evaluating `uses * field_terms`
        // 32-byte leaf reads. Only cache when it strictly reduces (or ties)
        // memory traffic; boolean-only LCs are cheap and never cached.
        let mut lc_field_terms = vec![0u32; lcs.len()];
        for (idx, lc) in lcs.iter().enumerate() {
            let start = lc.start as usize;
            let end = start + lc.len as usize;
            lc_field_terms[idx] = terms[start..end]
                .iter()
                .filter(|t| t.kind & BOOL_FLAG == 0)
                .count() as u32;
        }
        let cache_policy = std::env::var("ALEO_CACHE_POLICY").unwrap_or_default();
        let cache_ok = |u: u32, f: u32| -> bool {
            match cache_policy.as_str() {
                "nocache" => false,
                "field" => u > 1 && f > 0,
                "byte_gt" => (u - 1).saturating_mul(f) > u,
                "byte_ge" => (u - 1).saturating_mul(f) >= u,
                _ => u > 1,
            }
        };
        let mut lc_seen = vec![0u32; lcs.len()];
        for op in &mut ops {
            for slot in [&mut op.a_lc, &mut op.b_lc, &mut op.c_lc] {
                let id = *slot;
                if is_lc_ref(id) {
                    let idx = id as usize;
                    let u = lc_uses[idx];
                    let f = lc_field_terms[idx];
                    if cache_ok(u, f) {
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

        if std::env::var_os("ALEO_TRACE_STATS").is_some() {
            let mut by_kind: HashMap<u32, usize> = HashMap::new();
            let mut bool_direct = 0usize;
            let mut bool_lc = 0usize;
            let mut eval_refs = 0usize;
            let mut eval_terms = 0usize;
            let mut term_coeff: HashMap<u32, usize> = HashMap::new();
            let mut term_bool = 0usize;
            let mut term_field = 0usize;
            let mut field_coeff: HashMap<u32, usize> = HashMap::new();
            let mut bool_coeff: HashMap<u32, usize> = HashMap::new();
            let mut cache_stores = 0usize;
            let mut cache_loads = 0usize;
            let mut total_refs = 0usize;
            let mut field_terms_eval = 0usize;
            let mut field_terms_skipped = 0usize;
            let mut cached_lcs = 0usize;
            let mut field_freq: HashMap<u32, usize> = HashMap::new();
            let mut lc_freq: HashMap<u32, usize> = HashMap::new();
            for op in &ops {
                *by_kind.entry(op.kind).or_insert(0) += 1;
                if matches!(op.kind, 3 | 4 | 5 | 8 | 9 | 14) {
                    for id in [op.a_lc, op.b_lc, op.c_lc] {
                        if id == NO_LC {
                            continue;
                        }
                        if id & DIRECT_BOOL_FLAG != 0 {
                            bool_direct += 1;
                        } else {
                            bool_lc += 1;
                        }
                    }
                }
                for id in [op.a_lc, op.b_lc, op.c_lc] {
                    if id == NO_LC || (id & DIRECT_BOOL_FLAG) != 0 {
                        continue;
                    }
                    total_refs += 1;
                    let lid = (id & LC_ID_MASK) as usize;
                    let lc = lcs[lid];
                    if id & (CACHE_STORE_FLAG | CACHE_LOAD_FLAG) != 0 {
                        *lc_freq.entry(lid as u32).or_insert(0) += 1;
                    }
                    if id & CACHE_STORE_FLAG != 0 { cache_stores += 1; }
                    if id & CACHE_LOAD_FLAG != 0 {
                        cache_loads += 1;
                        field_terms_skipped += terms[lc.start as usize..(lc.start + lc.len) as usize]
                            .iter().filter(|t| t.kind & BOOL_FLAG == 0).count();
                        continue;
                    }
                    eval_refs += 1;
                    eval_terms += lc.len as usize;
                    for t in &terms[lc.start as usize..(lc.start + lc.len) as usize] {
                        *term_coeff.entry(t.kind & 3).or_insert(0) += 1;
                        if t.kind & BOOL_FLAG != 0 {
                            term_bool += 1;
                            *bool_coeff.entry(t.kind & 3).or_insert(0) += 1;
                        } else {
                            term_field += 1;
                            field_terms_eval += 1;
                            *field_coeff.entry(t.kind & 3).or_insert(0) += 1;
                            *field_freq.entry(t.leaf).or_insert(0) += 1;
                        }
                    }
                }
            }
            for lc in &lcs {
                let ft = terms[lc.start as usize..(lc.start + lc.len) as usize]
                    .iter().filter(|t| t.kind & BOOL_FLAG == 0).count();
                if ft > 0 { cached_lcs += 1; }
            }
            let mut fv: Vec<(u32, usize)> = field_freq.iter().map(|(k, v)| (*k, *v)).collect();
            fv.sort_by(|a, b| b.1.cmp(&a.1));
            let ftot: usize = fv.iter().map(|x| x.1).sum();
            let top_f = |n: usize| -> (usize, usize) {
                let s: usize = fv.iter().take(n).map(|x| x.1).sum();
                (s, if ftot > 0 { s * 100 / ftot } else { 0 })
            };
            let mut lv: Vec<(u32, usize)> = lc_freq.iter().map(|(k, v)| (*k, *v)).collect();
            lv.sort_by(|a, b| b.1.cmp(&a.1));
            let ltot: usize = lv.iter().map(|x| x.1).sum();
            let top_l = |n: usize| -> (usize, usize) {
                let s: usize = lv.iter().take(n).map(|x| x.1).sum();
                (s, if ltot > 0 { s * 100 / ltot } else { 0 })
            };
            eprintln!(
                "TRACE STATS: ops={} terms={} lcs={} bit_outs={} by_kind={:?} bool_direct={} bool_lc={} total_refs={} eval_refs={} eval_terms={} cache_stores={} cache_loads={} field_terms_eval={} field_terms_skipped={} term_coeff={:?} field_coeff={:?} bool_coeff={:?} term_bool={} term_field={} field_lcs={}",
                ops.len(), terms.len(), lcs.len(), bit_outs.len(), by_kind,
                bool_direct, bool_lc, total_refs, eval_refs, eval_terms, cache_stores, cache_loads,
                field_terms_eval, field_terms_skipped, term_coeff, field_coeff, bool_coeff,
                term_bool, term_field, cached_lcs
            );
            eprintln!(
                "TRACE HOT: field_reads={} top4={:?} top8={:?} top16={:?} top32={:?} | lc_cache_refs={} top4={:?} top8={:?} top16={:?} top32={:?} | topf={:?}",
                ftot, top_f(4), top_f(8), top_f(16), top_f(32),
                ltot, top_l(4), top_l(8), top_l(16), top_l(32),
                fv.iter().take(8).collect::<Vec<_>>()
            );
        }

        // Count compact stored tree nodes (unique structural node classes per level;
        // bottom bool-parent classes are lazy LUTs and need no storage).
        let compact_tree_nodes = {
            let mut depth = 0u8;
            let mut cap = 1u64;
            while cap * 8 <= self.padded_leaves as u64 {
                cap *= 8;
                depth += 1;
            }
            depth = depth.min(9);
            let mut counts: Vec<u32> = Vec::new();
            let mut div = 8u64;
            for _ in 1..=depth {
                let cnt = (((raw_leaves as u64 + div - 1) / div).max(1)) as u32;
                counts.push(cnt);
                div *= 8;
            }
            const PAD: u32 = u32::MAX;
            let mut total = 0u32;
            if depth >= 1 {
                let bottom_count = counts[0] as usize;
                let mut cmap: HashMap<[u32; 8], u32> = HashMap::new();
                let mut cls1 = vec![0u32; bottom_count];
                for p in 0..bottom_count {
                    let mut key = [PAD; 8];
                    for j in 0..8 {
                        let leaf = p * 8 + j;
                        if leaf < raw_leaves as usize {
                            key[j] = leaf_class[leaf];
                        }
                    }
                    let next = cmap.len() as u32;
                    let c = *cmap.entry(key).or_insert(next);
                    cls1[p] = c;
                }
                let mut field_classes: HashSet<u32> = HashSet::new();
                for p in 0..bottom_count {
                    let mut has_field = false;
                    for j in 0..8 {
                        let leaf = p * 8 + j;
                        if leaf < raw_leaves as usize && (leaf_desc[leaf] & BOOL_FLAG) == 0 {
                            has_field = true;
                            break;
                        }
                    }
                    if has_field {
                        field_classes.insert(cls1[p]);
                    }
                }
                total += field_classes.len() as u32;
                let mut prev_cls = cls1;
                let mut prev_cnt = bottom_count;
                for l in 2..=depth as usize {
                    let cnt = counts[l - 1] as usize;
                    let mut cmap: HashMap<[u32; 8], u32> = HashMap::new();
                    let mut cur = vec![0u32; cnt];
                    for p in 0..cnt {
                        let mut key = [PAD; 8];
                        for j in 0..8 {
                            let child = p * 8 + j;
                            if child < prev_cnt {
                                key[j] = prev_cls[child];
                            }
                        }
                        let next = cmap.len() as u32;
                        let c = *cmap.entry(key).or_insert(next);
                        cur[p] = c;
                    }
                    total += cmap.len() as u32;
                    prev_cls = cur;
                    prev_cnt = cnt;
                }
            }
            total
        };

        Ok(CompiledProgram {
            ops,
            terms,
            lcs,
            bit_outs,
            leaf_desc,
            leaf_class,
            compact_tree_nodes,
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
