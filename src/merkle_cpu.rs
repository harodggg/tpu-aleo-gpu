//! CPU reference for the Aleo puzzle KaryMerkleTree proof target (arity 8, depth 9).

use anyhow::{bail, Result};
use tiny_keccak::{Hasher, Sha3 as TinySha3};

const ARITY: usize = 8;
const DEPTH: u8 = 9;
const DIGEST: usize = 32;

fn sha3_256(data: &[u8]) -> [u8; DIGEST] {
    let mut k = TinySha3::v256();
    k.update(data);
    let mut out = [0u8; DIGEST];
    k.finalize(&mut out);
    out
}

pub fn leaf_preimage_from_limbs(limbs: &[u64; 4]) -> [u8; 32] {
    let mut inb = [0u8; 32];
    for i in 0..4 {
        inb[i * 8..(i + 1) * 8].copy_from_slice(&limbs[i].to_le_bytes());
    }
    let mut out = [0u8; 32];
    let mut carry = 0u8;
    for i in 0..32 {
        let b = inb[i];
        out[i] = (b << 1) | carry;
        carry = b >> 7;
    }
    out
}

pub fn path_preimage(children: &[[u8; DIGEST]; ARITY]) -> [u8; 257] {
    let mut out = [0u8; 257];
    out[0] = 1;
    let mut idx = 0usize;
    for child in children {
        for &b in child {
            out[idx] |= b << 1;
            out[idx + 1] |= b >> 7;
            idx += 1;
        }
    }
    out
}

fn next_power_of_n(mut value: usize, n: usize) -> usize {
    let mut v = 1usize;
    while v < value {
        v *= n;
    }
    value = v;
    value
}

fn floor_log(base: usize, value: usize) -> u8 {
    let mut cap: u128 = 1;
    let mut depth = 0u8;
    while cap * (base as u128) <= value as u128 {
        cap *= base as u128;
        depth += 1;
    }
    depth
}

/// SHA3-256 of path_preimage([0; 8]) as 8 little-endian u32 words.
pub fn empty_hash_words() -> [u32; 8] {
    let h = sha3_256(&path_preimage(&[[0u8; DIGEST]; ARITY]));
    let mut out = [0u32; 8];
    for i in 0..8 {
        out[i] = u32::from_le_bytes(h[i * 4..(i + 1) * 4].try_into().unwrap());
    }
    out
}

/// SHA3-256 of the all-zero 32-byte padded leaf preimage.
pub fn zero_leaf_hash_words() -> [u32; 8] {
    let h = sha3_256(&[0u8; 32]);
    let mut out = [0u32; 8];
    for i in 0..8 {
        out[i] = u32::from_le_bytes(h[i * 4..(i + 1) * 4].try_into().unwrap());
    }
    out
}

/// SHA3-256 of the leaf preimage for normal-domain field element 1
/// (byte 0 == 0x02, remaining bytes zero).
pub fn one_leaf_hash_words() -> [u32; 8] {
    let h = sha3_256(&leaf_preimage_from_limbs(&[1u64, 0, 0, 0]));
    let mut out = [0u32; 8];
    for i in 0..8 {
        out[i] = u32::from_le_bytes(h[i * 4..(i + 1) * 4].try_into().unwrap());
    }
    out
}

/// Parent hashes for all 256 combinations of 8 boolean leaves.
/// Bit j of `code` selects the one-leaf hash (1) or zero-leaf hash (0) for
/// child j. Returned as a flat little-endian u32 array (8 u32 = 4 u64 words
/// per code) matching the GPU tree digest layout.
pub fn bool_parent_hashes() -> Vec<u32> {
    let zero = sha3_256(&[0u8; DIGEST]);
    let one = sha3_256(&leaf_preimage_from_limbs(&[1u64, 0, 0, 0]));
    let mut out = Vec::with_capacity(256 * 8);
    for code in 0..256u32 {
        let mut children = [[0u8; DIGEST]; ARITY];
        for (j, child) in children.iter_mut().enumerate() {
            *child = if (code >> j) & 1 != 0 { one } else { zero };
        }
        let h = sha3_256(&path_preimage(&children));
        for i in 0..8 {
            out.push(u32::from_le_bytes(h[i * 4..(i + 1) * 4].try_into().unwrap()));
        }
    }
    out
}

/// Constant hashes for all-padding subtrees at levels 0..=max_level.
/// Level 0 is the zero leaf hash (`sha3(0x00 * 32)`); level l is the parent
/// hash of 8 identical level-(l-1) hashes. Returned as a flat little-endian
/// u32 array matching 4 u64 lanes per level.
pub fn zero_subtree_hashes(max_level: usize) -> Vec<u32> {
    let mut levels: Vec<[u8; DIGEST]> = Vec::with_capacity(max_level + 1);
    let mut cur = sha3_256(&[0u8; DIGEST]);
    levels.push(cur);
    for _ in 0..max_level {
        let children = [cur; ARITY];
        cur = sha3_256(&path_preimage(&children));
        levels.push(cur);
    }
    let mut out = Vec::with_capacity(levels.len() * 8);
    for level in levels {
        for i in 0..8 {
            out.push(u32::from_le_bytes(level[i * 4..(i + 1) * 4].try_into().unwrap()));
        }
    }
    out
}

pub fn root_to_proof_target(root: &[u8; DIGEST]) -> u64 {
    let mut value: u64 = 0;
    for i in 0..64 {
        let bit = (root[i / 8] >> (i % 8)) & 1;
        value = value.wrapping_shl(1) | (bit as u64);
    }
    if value == 0 {
        u64::MAX
    } else {
        u64::MAX / value
    }
}

/// leaf_normals: actual leaf field values in normal domain (public + private, no padding).
pub fn proof_target_from_normals(
    leaf_normals: &[[u64; 4]],
    padded_count: usize,
) -> Result<u64> {
    let max_leaves = next_power_of_n(padded_count, ARITY);
    let num_nodes = (max_leaves - 1) / (ARITY - 1);
    let tree_size = max_leaves + num_nodes;
    let tree_depth = floor_log(ARITY, tree_size);
    if tree_depth > DEPTH {
        bail!("tree depth {} > {}", tree_depth, DEPTH);
    }
    let padding_depth = DEPTH - tree_depth;
    let empty_children = [[0u8; DIGEST]; ARITY];
    let empty_hash = sha3_256(&path_preimage(&empty_children));
    let zero_leaf_hash = sha3_256(&[0u8; 32]);
    let mut tree = vec![empty_hash; tree_size];
    for i in 0..max_leaves {
        tree[num_nodes + i] = if i < leaf_normals.len() {
            sha3_256(&leaf_preimage_from_limbs(&leaf_normals[i]))
        } else {
            zero_leaf_hash
        };
    }
    let mut start_index = num_nodes;
    while start_index > 0 {
        let start = (start_index - 1) / ARITY;
        let end = start * ARITY + 1;
        for p in start..end {
            let first_child = p * ARITY + 1;
            let mut children = [[0u8; DIGEST]; ARITY];
            for j in 0..ARITY {
                let idx = first_child + j;
                if idx < tree.len() {
                    children[j] = tree[idx];
                }
            }
            tree[p] = sha3_256(&path_preimage(&children));
        }
        start_index = start;
    }
    let mut root = tree[0];
    for _ in 0..padding_depth {
        let mut children = [empty_hash; ARITY];
        children[0] = root;
        root = sha3_256(&path_preimage(&children));
    }
    Ok(root_to_proof_target(&root))
}
