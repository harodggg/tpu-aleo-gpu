//! F2Pool miner host: stratum TLS handshake, epoch trace capture, GPU job loop,
//! and hit-only share submission.

use crate::gpu::{GpuWorker, PackedPublicLeaves};
use crate::merkle_cpu;
use crate::trace::{
    bigint_to_limbs, bool_from_normal_limbs, load_expected_leaf_file, parse_field_hex,
    to_mont_limbs, CompiledProgram, Trace, TraceLc, TraceOp, BOOL_FLAG,
};
use anyhow::{anyhow, bail, Context, Result};
use clap::Parser;
use num_bigint::BigUint;
use serde_json::{json, Value as JsonValue};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Read;
use std::path::PathBuf;
use std::pin::Pin;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::task::{Context as TaskContext, Poll};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::io::{
    AsyncBufReadExt, AsyncRead, AsyncWrite, AsyncWriteExt, BufReader, ReadHalf, ReadBuf, WriteHalf,
};
use tokio::net::TcpStream;
use tokio::sync::mpsc;
use tracing::{debug, error, info, warn};

use rand_chacha::rand_core::SeedableRng;
use rand_chacha::ChaChaRng;
use snarkvm_circuit_environment::with_trace_tape;
use snarkvm_circuit_network::AleoV0;
use snarkvm_console_account::Address;
use snarkvm_console_network::prelude::{FromBytes, ToBytes};
use snarkvm_console_network::MainnetV0 as Network;
use snarkvm_console_network::Network as NetworkTrait;
use snarkvm_ledger_puzzle::{PartialSolution, PuzzleTrait};
use snarkvm_ledger_puzzle_epoch::{EpochProgram, SynthesisPuzzle};

type BlockHash = <Network as NetworkTrait>::BlockHash;
const PROTOCOL_VERSION: &str = "AleoStratum/3.0.0";
const USER_AGENT: &str = "aleo-gpu-prover/0.1.0";

#[derive(Clone, Debug)]
struct Job {
    generation: u64,
    job_id: String,
    epoch_hash: BlockHash,
    pool_address: Address<Network>,
    epoch_number: Option<u64>,
}

#[derive(Default)]
struct SharedState {
    job: Option<Job>,
    share_target: u64,
    pool_address: Option<Address<Network>>,
    generation: u64,
}

#[derive(Default)]
struct GlobalStats {
    attempts: AtomicU64,
    submitted: AtomicU64,
    accepted: AtomicU64,
    rejected: AtomicU64,
}

#[derive(Clone, Debug)]
struct PendingShare {
    job_id: String,
    counter: u64,
    counter_text: String,
    proof_target: u64,
    target: u64,
}

struct Outbound {
    line: String,
    pending: PendingShare,
}

#[derive(Clone, Debug)]
struct PoolEndpoint {
    host: String,
    port: u16,
    tls: bool,
}

enum PoolStream {
    Plain(TcpStream),
    Tls(tokio_native_tls::TlsStream<TcpStream>),
}

impl AsyncRead for PoolStream {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut TaskContext<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<std::io::Result<()>> {
        match self.as_mut().get_mut() {
            PoolStream::Plain(s) => Pin::new(s).poll_read(cx, buf),
            PoolStream::Tls(s) => Pin::new(s).poll_read(cx, buf),
        }
    }
}

impl AsyncWrite for PoolStream {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut TaskContext<'_>,
        buf: &[u8],
    ) -> Poll<std::io::Result<usize>> {
        match self.as_mut().get_mut() {
            PoolStream::Plain(s) => Pin::new(s).poll_write(cx, buf),
            PoolStream::Tls(s) => Pin::new(s).poll_write(cx, buf),
        }
    }
    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<std::io::Result<()>> {
        match self.as_mut().get_mut() {
            PoolStream::Plain(s) => Pin::new(s).poll_flush(cx),
            PoolStream::Tls(s) => Pin::new(s).poll_flush(cx),
        }
    }
    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<std::io::Result<()>> {
        match self.as_mut().get_mut() {
            PoolStream::Plain(s) => Pin::new(s).poll_shutdown(cx),
            PoolStream::Tls(s) => Pin::new(s).poll_shutdown(cx),
        }
    }
}

fn parse_pool_endpoint(raw: &str) -> Result<PoolEndpoint> {
    let (tls, rest) = if let Some(r) = raw
        .strip_prefix("stratum+ssl://")
        .or_else(|| raw.strip_prefix("stratum+tls://"))
        .or_else(|| raw.strip_prefix("ssl://"))
        .or_else(|| raw.strip_prefix("tls://"))
    {
        (true, r)
    } else if let Some(r) = raw
        .strip_prefix("stratum+tcp://")
        .or_else(|| raw.strip_prefix("tcp://"))
    {
        (false, r)
    } else {
        (false, raw)
    };
    let rest = rest.split('/').next().unwrap_or(rest);
    let (host, port_str) = rest
        .rsplit_once(':')
        .ok_or_else(|| anyhow!("pool endpoint must be host:port, got {}", raw))?;
    let port: u16 = port_str.parse().with_context(|| format!("invalid port in {}", raw))?;
    Ok(PoolEndpoint { host: host.to_string(), port, tls })
}

async fn connect_pool(endpoint: &PoolEndpoint) -> Result<PoolStream> {
    let mut last_err: Option<anyhow::Error> = None;
    for attempt in 1..=4u32 {
        let res = tokio::time::timeout(Duration::from_secs(20), async {
            let tcp = TcpStream::connect((endpoint.host.as_str(), endpoint.port))
                .await
                .with_context(|| format!("connect {}:{} failed", endpoint.host, endpoint.port))?;
            tcp.set_nodelay(true).ok();
            if endpoint.tls {
                let connector = native_tls::TlsConnector::builder()
                    .danger_accept_invalid_certs(true)
                    .danger_accept_invalid_hostnames(true)
                    .build()
                    .context("build TLS connector failed")?;
                let connector = tokio_native_tls::TlsConnector::from(connector);
                let tls = connector
                    .connect(&endpoint.host, tcp)
                    .await
                    .with_context(|| format!("TLS handshake with {}:{} failed", endpoint.host, endpoint.port))?;
                Ok::<PoolStream, anyhow::Error>(PoolStream::Tls(tls))
            } else {
                Ok::<PoolStream, anyhow::Error>(PoolStream::Plain(tcp))
            }
        })
        .await;
        match res {
            Ok(Ok(stream)) => return Ok(stream),
            Ok(Err(e)) => {
                warn!("pool connect attempt {}/4 failed: {:#}", attempt, e);
                last_err = Some(e);
            }
            Err(_) => {
                warn!("pool connect attempt {}/4 timed out after 20s", attempt);
                last_err = Some(anyhow!("pool connect timeout"));
            }
        }
        if attempt < 4 {
            tokio::time::sleep(Duration::from_secs(2)).await;
        }
    }
    Err(last_err.unwrap_or_else(|| anyhow!("pool connect failed")))
}

async fn send_json<W: AsyncWrite + Unpin>(writer: &mut W, value: &JsonValue) -> Result<()> {
    let mut line = serde_json::to_string(value)?;
    line.push('\n');
    writer.write_all(line.as_bytes()).await?;
    writer.flush().await?;
    Ok(())
}

async fn read_json<R: AsyncRead + Unpin>(reader: &mut BufReader<R>) -> Result<JsonValue> {
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line).await?;
        if n == 0 {
            bail!("pool closed connection");
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        return serde_json::from_str(trimmed)
            .with_context(|| format!("invalid JSON from pool: {}", trimmed));
    }
}

struct HandshakeInfo {
    pool_address: Option<Address<Network>>,
    session_id: Option<String>,
    protocol_version: Option<u64>,
    pending: Vec<JsonValue>,
}

/// Read until we see the JSON-RPC response with the given id. F2Pool may push
/// `mining.notify` between our request and its response, so queue any method
/// messages for the main session loop instead of misreading them as responses.
async fn read_response<R: AsyncRead + Unpin>(
    reader: &mut BufReader<R>,
    expect_id: u64,
    pending: &mut Vec<JsonValue>,
) -> Result<JsonValue> {
    loop {
        let msg = read_json(reader).await?;
        let id = msg.get("id").and_then(JsonValue::as_u64);
        if id == Some(expect_id) {
            return Ok(msg);
        }
        if msg.get("method").is_some() {
            debug!("queue early pool notification while waiting id={}: {}", expect_id, msg);
            pending.push(msg);
        } else {
            debug!("ignore unexpected pool message while waiting id={}: {}", expect_id, msg);
        }
    }
}

async fn handshake(
    reader: &mut BufReader<ReadHalf<PoolStream>>,
    writer: &mut WriteHalf<PoolStream>,
    worker: &str,
) -> Result<HandshakeInfo> {
    let mut pending = Vec::new();
    send_json(
        writer,
        &json!({
            "id": 1, "jsonrpc": "2.0", "method": "mining.subscribe",
            "params": [USER_AGENT, PROTOCOL_VERSION, null],
        }),
    )
    .await?;
    let resp = read_response(reader, 1, &mut pending).await?;
    if let Some(err) = resp.get("error").filter(|e| !e.is_null()) {
        bail!("mining.subscribe failed: {}", err);
    }
    let result = resp
        .get("result")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| anyhow!("mining.subscribe response missing result: {}", resp))?;
    let session_id = result.get(1).and_then(JsonValue::as_str).map(str::to_string);
    let protocol_version = result.get(2).and_then(JsonValue::as_u64);
    info!(
        "subscribed: dialect=f2pool session_id={:?} protocol_version={:?}",
        session_id, protocol_version
    );

    send_json(
        writer,
        &json!({
            "id": 2, "jsonrpc": "2.0", "method": "mining.authorize",
            "params": [worker, "x"],
        }),
    )
    .await?;
    let auth = read_response(reader, 2, &mut pending).await?;
    if let Some(err) = auth.get("error").filter(|e| !e.is_null()) {
        bail!("mining.authorize failed: {}", err);
    }
    if auth.get("result").and_then(JsonValue::as_bool) != Some(true) {
        bail!("mining.authorize rejected for {}: {}", worker, auth);
    }
    info!("authorized worker={} dialect=F2Pool", worker);
    Ok(HandshakeInfo { pool_address: None, session_id, protocol_version, pending })
}

struct ParsedNotify {
    job: Job,
    target: u64,
    pool_address: Address<Network>,
    clean_jobs: bool,
}

fn parse_notify(state: &SharedState, params: &[JsonValue]) -> Result<ParsedNotify> {
    if params.len() < 6 {
        bail!("f2pool mining.notify expects 6 params, got {}", params.len());
    }
    let job_id = params[0].as_str().ok_or_else(|| anyhow!("job_id not string"))?.to_string();
    let epoch_number = params[1].as_u64();
    let target = params[2].as_u64().ok_or_else(|| anyhow!("share target not u64"))?;
    let epoch_hex = params[3].as_str().ok_or_else(|| anyhow!("epoch_hash not string"))?;
    let epoch_bytes = hex::decode(epoch_hex).context("epoch_hash hex decode failed")?;
    let epoch_hash = BlockHash::from_bytes_le(&epoch_bytes).context("epoch_hash deserialize failed")?;
    let pool_address = match params[4].as_str() {
        Some(addr_hex) => {
            let addr_bytes = hex::decode(addr_hex).context("pool_address hex decode failed")?;
            Address::<Network>::from_bytes_le(&addr_bytes).context("pool_address deserialize failed")?
        }
        None => state.pool_address.ok_or_else(|| anyhow!("notify has no pool address"))?,
    };
    let clean_jobs = params[5].as_bool().unwrap_or(true);
    Ok(ParsedNotify {
        job: Job {
            generation: state.generation + 1,
            job_id,
            epoch_hash,
            pool_address,
            epoch_number,
        },
        target,
        pool_address,
        clean_jobs,
    })
}

fn make_session_seed(session_id: Option<&str>) -> u64 {
    let session_bits = session_id.and_then(|s| u64::from_str_radix(s, 16).ok()).unwrap_or(0);
    let now_bits = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    session_bits.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ now_bits.rotate_left(17) ^ 0xA5A5_5A5A_DEAD_BEEF
}

fn format_proof_rate(rate: f64) -> String {
    if rate >= 1e6 {
        format!("{:.4} Mproof/s", rate / 1e6)
    } else if rate >= 1e3 {
        format!("{:.4} Kproof/s", rate / 1e3)
    } else {
        format!("{:.2} proof/s", rate)
    }
}

/// Convert tape (patched circuit trace) into our Trace representation.
fn trace_from_tape(tape: &snarkvm_circuit_environment::TraceTape) -> Result<Trace> {
    let mut public_values = HashMap::new();
    let mut private_values = HashMap::new();
    public_values.insert(0u64, BigUint::from(1u32));
    let mut public_len = 1u64;
    for var in &tape.variables {
        let val = parse_field_hex(&var.value_hex())?;
        if var.is_public {
            public_values.insert(var.index, val);
            public_len = public_len.max(var.index + 1);
        } else {
            private_values.insert(var.index, val);
        }
    }
    let convert_lc = |lc: &snarkvm_circuit_environment::TraceLc| -> Result<TraceLc> {
        let constant = parse_field_hex(&lc.constant_hex())?;
        let mut terms = Vec::with_capacity(lc.terms.len());
        for t in &lc.terms {
            terms.push((t.is_public, t.index, parse_field_hex(&t.coeff_hex())?));
        }
        Ok(TraceLc { constant, terms })
    };
    let mut ops = Vec::with_capacity(tape.ops.len());
    for op in &tape.ops {
        ops.push(TraceOp {
            op: op.op.to_string(),
            out_is_public: op.out.is_public,
            out_index: op.out.index,
            out_value: parse_field_hex(&op.out.value_hex())?,
            imm: op.imm,
            a: convert_lc(&op.a)?,
            b: convert_lc(&op.b)?,
            c: convert_lc(&op.c)?,
        });
    }
    let padded = {
        let mut v = 1usize;
        while v < public_len as usize + private_values.len() {
            v = v.checked_mul(8).ok_or_else(|| anyhow!("leaf overflow"))?;
        }
        v as u32
    };
    Ok(Trace { padded_leaves: padded, public_values, private_values, public_len, ops })
}

#[derive(Clone, Copy)]
enum InputBitsKind {
    Bool,
    I8,
    I16,
    I32,
    I64,
    I128,
}

enum InputLeafMap {
    Field { slot: usize },
    Bits { kind: InputBitsKind, slots: Vec<u32> },
}

struct PublicPackMeta {
    /// Concatenated bytes: epoch_hash[0..8] || address bytes_le (SHA256d prefix).
    prefix: Vec<u8>,
    /// Per input register: where its literal's field/bits land in public leaf storage.
    maps: Vec<InputLeafMap>,
    p: num_bigint::BigUint,
    r: num_bigint::BigUint,
    r_limbs: [u64; 4],
    zero: [u64; 4],
    one: [u64; 4],
    /// Bool storage slot for the constant-one leaf 0.
    const_bool_slot: u32,
}

struct EpochContext {
    program: EpochProgram<Network>,
    worker: GpuWorker,
    public_len: u32,
    raw_leaves: u32,
    public_leaf_desc: Vec<u32>,
    public_bool_count: u32,
    public_field_count: u32,
    pack_meta: PublicPackMeta,
}

fn build_epoch_context(
    epoch_hash: BlockHash,
    pool_address: Address<Network>,
    batch: u32,
    sample_trace_file: Option<&PathBuf>,
) -> Result<EpochContext> {
    let t0 = Instant::now();
    let puzzle_cache = SynthesisPuzzle::<Network, AleoV0>::new();
    let program = puzzle_cache
        .get_epoch_program(epoch_hash)
        .context("get_epoch_program failed")?;
    {
        let mut ih: BTreeMap<String, usize> = BTreeMap::new();
        if let Ok(instrs) = program.instructions() {
            for ins in instrs {
                let s = format!("{}", ins);
                let name = s.split_whitespace().next().unwrap_or("?").to_string();
                *ih.entry(name).or_insert(0) += 1;
            }
        }
        info!("epoch program instruction mix: {:?}", ih);
    }
    let trace = if let Some(path) = sample_trace_file {
        info!("using trace file {} for epoch trace", path.display());
        Trace::parse(path)?
    } else {
        let partial = PartialSolution::new(epoch_hash, pool_address, 0)?;
        let mut rng = ChaChaRng::seed_from_u64(*partial.id());
        let inputs = program.construct_inputs(&mut rng)?;
        let (leaves, stats, tape) = with_trace_tape(0, || program.to_leaves::<AleoV0>(inputs));
        let _leaves = leaves?;
        {
            let mut out_keys = HashSet::new();
            for op in &tape.ops {
                if !op.out.is_public {
                    out_keys.insert(op.out.index);
                }
            }
            let mut hist: BTreeMap<String, usize> = BTreeMap::new();
            let mut samples = Vec::new();
            let mut missing = 0usize;
            for v in &tape.variables {
                if !v.is_public && !out_keys.contains(&v.index) {
                    missing += 1;
                    *hist.entry(v.scope.clone()).or_insert(0) += 1;
                    if samples.len() < 8 {
                        samples.push(format!("idx={} scope={} val={}", v.index, v.scope, v.value_hex()));
                    }
                }
            }
            let mut miss_items: Vec<(u64, String)> = tape
                .variables
                .iter()
                .filter(|v| !v.is_public && !out_keys.contains(&v.index))
                .map(|v| (v.index, v.value_hex()))
                .collect();
            miss_items.sort();
            let idx_range = miss_items
                .first()
                .zip(miss_items.last())
                .map(|(a, b)| format!("{}-{}", a.0, b.0))
                .unwrap_or_default();
            let bits: String = miss_items
                .iter()
                .map(|(_, h)| {
                    if h.bytes().all(|c| c == b'0') {
                        '0'
                    } else if h.bytes().rev().next() == Some(b'1')
                        && h[..h.len() - 1].bytes().all(|c| c == b'0')
                    {
                        '1'
                    } else {
                        'X'
                    }
                })
                .collect();
            info!(
                "captured epoch trace: ops={} vars={} tape_constraints={} elapsed_ms={} | untraced_private_vars={} range={} scopes={:?} bits={} samples={:?}",
                tape.ops.len(),
                tape.variables.len(),
                tape.constraints.len(),
                t0.elapsed().as_millis(),
                missing,
                idx_range,
                hist,
                bits,
                samples
            );
            if missing != 0 {
                bail!(
                    "epoch trace has {} untraced private variables (range={}); refusing to mine invalid shares",
                    missing,
                    idx_range
                );
            }
        }
        let _ = stats;
        trace_from_tape(&tape)?
    };
    let t1 = Instant::now();
    let compiled = trace.compile()?;
    info!(
        "compiled epoch program: ops={} terms={} lcs={} raw_leaves={} field_leaves={} bool_leaves={} public_bool={} public_field={} compile_ms={}",
        compiled.ops.len(),
        compiled.terms.len(),
        compiled.lcs.len(),
        compiled.raw_leaves,
        compiled.field_count,
        compiled.bool_count,
        compiled.public_bool_count,
        compiled.public_field_count,
        t1.elapsed().as_millis()
    );
    let public_leaf_desc = compiled.leaf_desc[..compiled.public_len as usize].to_vec();
    let pack_meta = build_public_pack_meta(
        &program,
        epoch_hash,
        pool_address,
        &public_leaf_desc,
        compiled.public_len,
    )?;
    let worker = GpuWorker::load(&compiled, batch)?;
    info!(
        "GPU worker created batch={} requested_batch={} epoch_trace_total_ms={}",
        worker.batch,
        batch,
        t0.elapsed().as_millis()
    );
    // Validate the fast direct packer against the reference public leaf path.
    for &test_counter in &[0u64, 1u64, 0x1234_5678u64] {
        let normals = public_leaves_for_counter(&program, epoch_hash, pool_address, test_counter)?;
        let reference = worker.pack_public_leaves(&normals, 1, |v| {
            to_mont_limbs(&crate::trace::limbs_to_bigint(v))
        })?;
        let fast = pack_batch_public_leaves(
            &program,
            &pack_meta,
            compiled.public_bool_count,
            compiled.public_field_count,
            &[test_counter],
        )?;
        if fast.bools != reference.bools || fast.fields != reference.fields {
            bail!("fast public pack mismatch at counter {}", test_counter);
        }
    }
    Ok(EpochContext {
        program,
        worker,
        public_len: compiled.public_len,
        raw_leaves: compiled.raw_leaves,
        public_leaf_desc,
        public_bool_count: compiled.public_bool_count,
        public_field_count: compiled.public_field_count,
        pack_meta,
    })
}

fn build_public_pack_meta(
    program: &EpochProgram<Network>,
    epoch_hash: BlockHash,
    pool_address: Address<Network>,
    public_leaf_desc: &[u32],
    public_len: u32,
) -> Result<PublicPackMeta> {
    use snarkvm_console_network::prelude::{ToBits, ToBytes};

    let mut prefix = Vec::new();
    let eh_bytes = epoch_hash.to_bytes_le()?;
    prefix.extend_from_slice(&eh_bytes[..8]);
    prefix.extend_from_slice(&pool_address.to_bytes_le()?);

    let mut sample_rng = ChaChaRng::seed_from_u64(0);
    let sample_inputs = program.construct_inputs(&mut sample_rng)?;
    let mut maps = Vec::with_capacity(sample_inputs.len());
    let mut leaf = 1usize;
    for input in &sample_inputs {
        let value = match input {
            snarkvm_console_program::Value::Plaintext(
                snarkvm_console_program::Plaintext::Literal(lit, _),
            ) => lit,
            _ => bail!("unexpected non-literal input"),
        };
        match value {
            snarkvm_console_program::Literal::Field(_) => {
                let desc = *public_leaf_desc
                    .get(leaf)
                    .ok_or_else(|| anyhow!("public field leaf {} missing", leaf))?;
                if desc & BOOL_FLAG != 0 {
                    bail!("public field leaf {} classified as bool", leaf);
                }
                maps.push(InputLeafMap::Field { slot: desc as usize });
                leaf += 1;
            }
            snarkvm_console_program::Literal::Boolean(_)
            | snarkvm_console_program::Literal::I8(_)
            | snarkvm_console_program::Literal::I16(_)
            | snarkvm_console_program::Literal::I32(_)
            | snarkvm_console_program::Literal::I64(_)
            | snarkvm_console_program::Literal::I128(_) => {
                let kind = match value {
                    snarkvm_console_program::Literal::Boolean(_) => InputBitsKind::Bool,
                    snarkvm_console_program::Literal::I8(_) => InputBitsKind::I8,
                    snarkvm_console_program::Literal::I16(_) => InputBitsKind::I16,
                    snarkvm_console_program::Literal::I32(_) => InputBitsKind::I32,
                    snarkvm_console_program::Literal::I64(_) => InputBitsKind::I64,
                    snarkvm_console_program::Literal::I128(_) => InputBitsKind::I128,
                    _ => unreachable!(),
                };
                let width = match kind {
                    InputBitsKind::Bool => 1,
                    InputBitsKind::I8 => 8,
                    InputBitsKind::I16 => 16,
                    InputBitsKind::I32 => 32,
                    InputBitsKind::I64 => 64,
                    InputBitsKind::I128 => 128,
                };
                let bits = value.to_bits_le();
                if bits.len() != width {
                    bail!("public input bit width {} != expected {}", bits.len(), width);
                }
                let mut slots = Vec::with_capacity(width);
                for _ in 0..width {
                    let desc = *public_leaf_desc
                        .get(leaf)
                        .ok_or_else(|| anyhow!("public bool leaf {} missing", leaf))?;
                    if desc & BOOL_FLAG == 0 {
                        bail!("public bool leaf {} classified as field", leaf);
                    }
                    slots.push(desc & !BOOL_FLAG);
                    leaf += 1;
                }
                maps.push(InputLeafMap::Bits { kind, slots });
            }
            _ => bail!("unsupported input literal type"),
        }
    }
    if leaf != public_len as usize {
        bail!("public pack mapping covered {} leaves, expected {}", leaf, public_len);
    }
    let leaf0_desc = *public_leaf_desc.first().ok_or_else(|| anyhow!("missing public leaf 0"))?;
    if leaf0_desc & BOOL_FLAG == 0 {
        bail!("public constant-one leaf 0 is not boolean");
    }
    let const_bool_slot = leaf0_desc & !BOOL_FLAG;
    let p = crate::trace::p_big();
    let r = crate::trace::r_big();
    let r_limbs = bigint_to_limbs(&r);
    Ok(PublicPackMeta {
        prefix,
        maps,
        p,
        r,
        r_limbs,
        zero: [0u64; 4],
        one: [1u64, 0, 0, 0],
        const_bool_slot,
    })
}

/// Generate the 501 public leaf field values (normal domain) for a given counter.
pub fn public_leaves_for_counter(
    program: &EpochProgram<Network>,
    epoch_hash: BlockHash,
    pool_address: Address<Network>,
    counter: u64,
) -> Result<Vec<[u64; 4]>> {
    use snarkvm_console_network::prelude::ToBits;
    use snarkvm_console_network::prelude::ToBytes;

    let partial = PartialSolution::new(epoch_hash, pool_address, counter)?;
    let mut rng = ChaChaRng::seed_from_u64(*partial.id());
    let inputs = program.construct_inputs(&mut rng)?;
    let mut out: Vec<[u64; 4]> = Vec::with_capacity(501);
    out.push([1, 0, 0, 0]); // leaf 0 = public constant one (normal domain)
    let zero = [0u64; 4];
    let one = [1u64, 0, 0, 0];
    for input in &inputs {
        let value = match input {
            snarkvm_console_program::Value::Plaintext(
                snarkvm_console_program::Plaintext::Literal(lit, _),
            ) => lit,
            _ => bail!("unexpected non-literal input"),
        };
        match value {
            snarkvm_console_program::Literal::Field(f) => {
                let mut bytes = Vec::new();
                f.write_le(&mut bytes)?;
                bytes.resize(32, 0);
                let mut limbs = [0u64; 4];
                for i in 0..4 {
                    limbs[i] = u64::from_le_bytes(bytes[i * 8..(i + 1) * 8].try_into().unwrap());
                }
                out.push(limbs);
            }
            snarkvm_console_program::Literal::Boolean(_)
            | snarkvm_console_program::Literal::I8(_)
            | snarkvm_console_program::Literal::I16(_)
            | snarkvm_console_program::Literal::I32(_)
            | snarkvm_console_program::Literal::I64(_)
            | snarkvm_console_program::Literal::I128(_) => {
                for bit in value.to_bits_le() {
                    out.push(if bit { one } else { zero });
                }
            }
            _ => bail!("unsupported input literal type"),
        }
    }
    Ok(out)
}

fn pack_batch_public_leaves(
    _program: &EpochProgram<Network>,
    meta: &PublicPackMeta,
    public_bool_count: u32,
    public_field_count: u32,
    counters: &[u64],
) -> Result<PackedPublicLeaves> {
    use rand::RngExt;
    use snarkvm_console_network::prelude::ToBytes;
    use snarkvm_console_types::prelude::{Field, Uniform};

    let n = counters.len();
    let nwords = (n + 31) / 32;
    let nb = public_bool_count as usize;
    let nf = public_field_count as usize;
    let mut bools = vec![0u32; nb * nwords];
    let mut fields = vec![0u64; nf * n * 4];
    // Parallelize across CPU cores; each worker owns whole 32-witness bool words so
    // it can build bit-packed bool columns locally and publish disjoint word ranges.
    let avail = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(4);
    let raw_threads = (avail + 1).min(24).min(n).max(1);
    let chunk_words = ((n + raw_threads - 1) / raw_threads + 31) / 32;
    let chunk = chunk_words * 32;
    let threads = (n + chunk - 1) / chunk;
    let bools_ptr = bools.as_mut_ptr() as usize;
    let fields_ptr = fields.as_mut_ptr() as usize;
    let n_maps = meta.maps.len();
    std::thread::scope(|scope| -> Result<()> {
        let mut handles = Vec::new();
        for t in 0..threads {
            let start = t * chunk;
            let end = ((t + 1) * chunk).min(n);
            if start >= end {
                continue;
            }
            let counters = &counters[start..end];
            let word0 = start / 32;
            let local_nwords = (end - start + 31) / 32;
            handles.push(scope.spawn(move || -> Result<()> {
                let fptr = fields_ptr as *mut u64;
                let mut local_bools = vec![0u32; nb * local_nwords];
                let prefix_len = meta.prefix.len();
                let mut buf = meta.prefix.clone();
                buf.reserve(8);
                let mut bytes: Vec<u8> = Vec::with_capacity(32);
                // Stage integer/boolean literals for 32 witnesses, then transpose
                // them into one packed u32 word per bool slot (one store instead
                // of 32 read-modify-writes).
                let mut raw_vals = vec![0u128; n_maps * 32];
                for lw in 0..local_nwords {
                    let base = start + lw * 32;
                    let count = (end - base).min(32);
                    let mask = if count == 32 { u32::MAX } else { (1u32 << count) - 1 };
                    local_bools[meta.const_bool_slot as usize * local_nwords + lw] = mask;
                    for j in 0..count {
                        let counter = counters[lw * 32 + j];
                        let w = base + j;
                        buf.truncate(prefix_len);
                        buf.extend_from_slice(&counter.to_le_bytes());
                        let id = snarkvm_algorithms::crypto_hash::sha256d_to_u64(&buf);
                        let mut rng = ChaChaRng::seed_from_u64(id);
                        for (mi, map) in meta.maps.iter().enumerate() {
                            match map {
                                InputLeafMap::Field { slot } => {
                                    let field = Field::<Network>::rand(&mut rng);
                                    let mut normal = [0u64; 4];
                                    let mut zero = true;
                                    {
                                        bytes.clear();
                                        field.write_le(&mut bytes)?;
                                        bytes.resize(32, 0);
                                        for i in 0..4 {
                                            normal[i] = u64::from_le_bytes(
                                                bytes[i * 8..(i + 1) * 8].try_into().unwrap(),
                                            );
                                            zero &= normal[i] == 0;
                                        }
                                    }
                                    if zero {
                                        bail!("invalid zero field input");
                                    }
                                    let m = if normal == meta.zero {
                                        meta.zero
                                    } else if normal == meta.one {
                                        meta.r_limbs
                                    } else {
                                        let v = crate::trace::limbs_to_bigint(&normal);
                                        let mm = (v * &meta.r) % &meta.p;
                                        bigint_to_limbs(&mm)
                                    };
                                    let off = (*slot * n + w) * 4;
                                    unsafe {
                                        std::ptr::copy_nonoverlapping(m.as_ptr(), fptr.add(off), 4);
                                    }
                                }
                                InputLeafMap::Bits { kind, .. } => {
                                    let raw: u128 = match kind {
                                        InputBitsKind::Bool => {
                                            let v: bool = rng.random();
                                            v as u128
                                        }
                                        InputBitsKind::I8 => {
                                            let v: i8 = rng.random();
                                            (v as u8) as u128
                                        }
                                        InputBitsKind::I16 => {
                                            let v: i16 = rng.random();
                                            (v as u16) as u128
                                        }
                                        InputBitsKind::I32 => {
                                            let v: i32 = rng.random();
                                            (v as u32) as u128
                                        }
                                        InputBitsKind::I64 => {
                                            let v: i64 = rng.random();
                                            (v as u64) as u128
                                        }
                                        InputBitsKind::I128 => {
                                            let v: i128 = rng.random();
                                            v as u128
                                        }
                                    };
                                    raw_vals[mi * 32 + j] = raw;
                                }
                            }
                        }
                    }
                    for (mi, map) in meta.maps.iter().enumerate() {
                        if let InputLeafMap::Bits { slots, .. } = map {
                            for (i, &slot) in slots.iter().enumerate() {
                                let mut word = 0u32;
                                for j in 0..count {
                                    let bit = ((raw_vals[mi * 32 + j] >> i) & 1) as u32;
                                    word |= bit << j;
                                }
                                local_bools[slot as usize * local_nwords + lw] = word;
                            }
                        }
                    }
                }
                // Word-major layout: one row of all bool slots per 32-witness
                // word, so a warp's bool accesses stay contiguous in memory.
                let bptr = bools_ptr as *mut u32;
                for slot in 0..nb {
                    for k in 0..local_nwords {
                        unsafe {
                            *bptr.add((word0 + k) * nb + slot) =
                                local_bools[slot * local_nwords + k];
                        }
                    }
                }
                Ok(())
            }));
        }
        for h in handles {
            match h.join() {
                Ok(r) => r?,
                Err(_) => bail!("pack thread panicked"),
            }
        }
        Ok(())
    })?;
    Ok(PackedPublicLeaves { bools, fields })
}

pub fn run_verify_epoch(epoch_hash_hex: &str, address_str: &str, counter: u64) -> Result<()> {
    let epoch_bytes = hex::decode(epoch_hash_hex).context("epoch_hash hex decode")?;
    let epoch_hash = BlockHash::from_bytes_le(&epoch_bytes)?;
    let address = Address::<Network>::from_str(address_str)?;
    let cache = SynthesisPuzzle::<Network, AleoV0>::new();
    let program = cache.get_epoch_program(epoch_hash)?;
    let partial = PartialSolution::new(epoch_hash, address, counter)?;
    let mut rng = ChaChaRng::seed_from_u64(*partial.id());
    let inputs = program.construct_inputs(&mut rng)?;
    let (leaves_res, _stats, tape) = with_trace_tape(0, || program.to_leaves::<AleoV0>(inputs));
    let leaves_snarkvm = leaves_res?;
    let trace = trace_from_tape(&tape)?;
    if let Ok(p) = std::env::var("ALEO_DUMP_TRACE") {
        let path = PathBuf::from(&p);
        trace.write_zput1(&path)?;
        info!("dumped trace to {}", path.display());
    }
    // Stock (constraint-enforcing) synthesis reference for the same inputs.
    let stock_leaves = {
        let mut rng2 = ChaChaRng::seed_from_u64(*partial.id());
        let inputs2 = program.construct_inputs(&mut rng2)?;
        program.to_leaves::<AleoV0>(inputs2)?
    };

    let mut out_keys = HashSet::new();
    for op in &tape.ops {
        if !op.out.is_public {
            out_keys.insert(op.out.index);
        }
    }
    let untraced: Vec<&snarkvm_circuit_environment::TraceVariable> = tape
        .variables
        .iter()
        .filter(|v| !v.is_public && !out_keys.contains(&v.index))
        .collect();
    info!(
        "verify-epoch: ops={} vars={} untraced_private={}",
        tape.ops.len(),
        tape.variables.len(),
        untraced.len()
    );
    if !untraced.is_empty() {
        for v in untraced.iter().take(4) {
            info!("  untraced sample idx={} val={}", v.index, v.value_hex());
        }
        bail!("epoch trace still has {} untraced private variables", untraced.len());
    }
    let compiled = trace.compile()?;
    info!(
        "verify-epoch: compiled ops={} terms={} raw_leaves={} padded={}",
        compiled.ops.len(),
        compiled.terms.len(),
        compiled.raw_leaves,
        compiled.padded_leaves
    );
    let worker = GpuWorker::load(&compiled, 1)?;
    let normals = public_leaves_for_counter(&program, epoch_hash, address, counter)?;
    let pub_leaves = worker.pack_public_leaves(&normals, 1, |v| {
        to_mont_limbs(&crate::trace::limbs_to_bigint(v))
    })?;
    let res = worker.run(&pub_leaves, &[counter], 0, 0, true)?;
    let gpu_target = res.proof_targets.first().copied().unwrap_or(0);

    // Compare every raw leaf against trace values (trace sample used the same counter).
    let expected_normal = trace.all_leaf_values_normal(compiled.public_len);
    let mut mismatches = 0usize;
    for leaf in 0..compiled.raw_leaves as usize {
        let exp_m = to_mont_limbs(&crate::trace::limbs_to_bigint(&expected_normal[leaf]));
        let got = &res.leaves_out[leaf * 4..leaf * 4 + 4];
        if got != exp_m.as_slice() {
            if mismatches < 8 {
                info!(
                    "LEAF MISMATCH leaf={} expected_mont={:x?} got_mont={:x?}",
                    leaf, exp_m, got
                );
            }
            mismatches += 1;
        }
    }
    let cpu_target =
        merkle_cpu::proof_target_from_normals(&expected_normal, compiled.padded_leaves as usize)?;
    // Compare against snarkVM's own KaryMerkleTree proof target.
    let snark_target = {
        use snarkvm_console_algorithms::Sha3_256 as SnarkVmSha3;
        use snarkvm_console_collections::kary_merkle_tree::KaryMerkleTree;
        let hasher = SnarkVmSha3::default();
        let tree = KaryMerkleTree::<SnarkVmSha3, SnarkVmSha3, 9, 8>::new(
            &hasher,
            &hasher,
            &leaves_snarkvm,
        )?;
        let root_bits = &tree.root().0;
        let mut value: u64 = 0;
        for bit in &root_bits[0..64] {
            value = value.wrapping_shl(1) | (*bit as u64);
        }
        if value == 0 { u64::MAX } else { u64::MAX / value }
    };
    let stock_target = {
        use snarkvm_console_algorithms::Sha3_256 as SnarkVmSha3;
        use snarkvm_console_collections::kary_merkle_tree::KaryMerkleTree;
        let hasher = SnarkVmSha3::default();
        let tree = KaryMerkleTree::<SnarkVmSha3, SnarkVmSha3, 9, 8>::new(
            &hasher,
            &hasher,
            &stock_leaves,
        )?;
        let root_bits = &tree.root().0;
        let mut value: u64 = 0;
        for bit in &root_bits[0..64] {
            value = value.wrapping_shl(1) | (*bit as u64);
        }
        if value == 0 { u64::MAX } else { u64::MAX / value }
    };
    info!(
        "verify-epoch result: leaves_checked={} mismatches={} gpu_target={} cpu_target={} snarkvm_target={} stock_target={} target_match={}",
        compiled.raw_leaves,
        mismatches,
        gpu_target,
        cpu_target,
        snark_target,
        stock_target,
        gpu_target == cpu_target && gpu_target == snark_target && gpu_target == stock_target
    );
    if mismatches != 0 || gpu_target != cpu_target || gpu_target != snark_target || gpu_target != stock_target {
        bail!("verify-epoch failed");
    }
    info!("VERIFY EPOCH OK: all leaves bit-exact + proof_target matches CPU");
    Ok(())
}

pub fn run_check_public(
    trace_path: &PathBuf,
    epoch_hash_hex: &str,
    address_str: &str,
    counter: u64,
) -> Result<()> {
    let epoch_bytes = hex::decode(epoch_hash_hex).context("epoch_hash hex decode")?;
    let epoch_hash = BlockHash::from_bytes_le(&epoch_bytes)?;
    let address = Address::<Network>::from_str(address_str)?;
    let cache = SynthesisPuzzle::<Network, AleoV0>::new();
    let program = cache.get_epoch_program(epoch_hash)?;
    let got = public_leaves_for_counter(&program, epoch_hash, address, counter)?;
    let trace = Trace::parse(trace_path)?;
    let public_len = trace.public_len as usize;
    let mut mism = 0usize;
    for i in 0..public_len {
        let exp = trace
            .public_values
            .get(&(i as u64))
            .cloned()
            .unwrap_or_else(|| BigUint::from(0u32));
        let exp_limbs = bigint_to_limbs(&exp);
        if got.get(i).copied().unwrap_or([0; 4]) != exp_limbs {
            if mism < 10 {
                info!("public leaf mismatch i={} exp={:x?} got={:x?}", i, exp_limbs, got.get(i));
            }
            mism += 1;
        }
    }
    info!("public leaves check: total={} got={} mismatches={}", public_len, got.len(), mism);
    if mism != 0 {
        bail!("public leaf mapping mismatch");
    }
    info!("PUBLIC LEAVES OK");
    Ok(())
}

// ---------------------------------------------------------------------------
// Mining session
// ---------------------------------------------------------------------------
pub fn run_mine(
    pool: String,
    worker: String,
    batch: u32,
    report_secs: u64,
    trace_file: Option<PathBuf>,
    max_runtime_secs: Option<u64>,
) -> Result<()> {
    let worker = if worker.to_ascii_lowercase().contains("gpu") {
        worker
    } else {
        format!("{}.gpu", worker)
    };
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .context("build tokio runtime")?;
    rt.block_on(async move {
        loop {
            match run_session(
                pool.clone(),
                worker.clone(),
                batch,
                report_secs,
                trace_file.clone(),
                max_runtime_secs,
            )
            .await
            {
                Ok(()) => return Ok(()),
                Err(e) => {
                    if let Some(maxs) = max_runtime_secs {
                        if maxs > 0 {
                            // caller's wall-clock limit is enforced per session; retry only
                            // on connection errors while time remains would need shared start.
                        }
                    }
                    warn!("pool session ended with error: {:#}; reconnecting in 3s", e);
                    tokio::time::sleep(Duration::from_secs(3)).await;
                }
            }
        }
    })
}

async fn run_session(
    pool: String,
    worker: String,
    batch: u32,
    report_secs: u64,
    trace_file: Option<PathBuf>,
    max_runtime_secs: Option<u64>,
) -> Result<()> {
    let endpoint = parse_pool_endpoint(&pool)?;
    info!(
        "connecting pool {} ({}) worker={} (GPU miner: CUDA witness + on-GPU Merkle/target compare)",
        pool,
        if endpoint.tls { "TLS" } else { "TCP" },
        worker
    );
    let stream = connect_pool(&endpoint).await?;
    let (read_half, mut write_half) = tokio::io::split(stream);
    let mut reader = BufReader::new(read_half);
    let hs = handshake(&mut reader, &mut write_half, &worker).await?;
    let mut pending_msgs = hs.pending;
    let session_seed = make_session_seed(hs.session_id.as_deref());
    info!(
        "worker={} F2Pool session established protocol_version={:?} session_seed={:016x}",
        worker, hs.protocol_version, session_seed
    );

    let stop = Arc::new(AtomicBool::new(false));
    struct SessionStopGuard(Arc<AtomicBool>);
    impl Drop for SessionStopGuard {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Relaxed);
        }
    }
    let _stop_guard = SessionStopGuard(stop.clone());
    let pending = Arc::new(Mutex::new(HashMap::<u64, PendingShare>::new()));
    let global = Arc::new(GlobalStats::default());
    let (tx, mut rx) = mpsc::unbounded_channel::<Outbound>();

    // Pool writer task
    tokio::spawn(async move {
        while let Some(out) = rx.recv().await {
            let mut bytes = out.line.into_bytes();
            bytes.push(b'\n');
            if let Err(e) = write_half.write_all(&bytes).await {
                error!("write share to pool failed: {}", e);
                break;
            }
            if let Err(e) = write_half.flush().await {
                error!("flush share to pool failed: {}", e);
                break;
            }
        }
    });

    // Reporter task
    {
        let reporter_stop = stop.clone();
        let reporter_global = global.clone();
        let worker_name = worker.clone();
        let report_every = Duration::from_secs(report_secs.max(1));
        tokio::spawn(async move {
            let mut last = Instant::now();
            let mut last_attempts = 0u64;
            loop {
                tokio::time::sleep(report_every).await;
                if reporter_stop.load(Ordering::Relaxed) {
                    break;
                }
                let now = Instant::now();
                let attempts = reporter_global.attempts.load(Ordering::Relaxed);
                let delta = attempts.saturating_sub(last_attempts);
                let dt = now.duration_since(last).as_secs_f64().max(1e-9);
                info!(
                    "GLOBAL stats worker={} attempts={} (+{}) rate={:.4} attempts/s = {} | shares_found={} accepted={} rejected={} | gpu_batch={}",
                    worker_name,
                    attempts,
                    delta,
                    delta as f64 / dt,
                    format_proof_rate(delta as f64 / dt),
                    reporter_global.submitted.load(Ordering::Relaxed),
                    reporter_global.accepted.load(Ordering::Relaxed),
                    reporter_global.rejected.load(Ordering::Relaxed),
                    batch
                );
                last = now;
                last_attempts = attempts;
            }
        });
    }

    let shared = Arc::new(RwLock::new(SharedState {
        job: None,
        share_target: 0,
        pool_address: hs.pool_address,
        generation: 0,
    }));

    // GPU mining thread
    {
        let shared = shared.clone();
        let tx = tx.clone();
        let pending = pending.clone();
        let global = global.clone();
        let stop = stop.clone();
        let worker_name = worker.clone();
        let trace_file = trace_file.clone();
        std::thread::spawn(move || {
            if let Err(e) = mining_loop(
                shared,
                tx,
                pending,
                global,
                stop,
                worker_name,
                session_seed,
                batch,
                trace_file,
            ) {
                error!("mining thread failed: {:#}", e);
            }
        });
    }
    drop(tx);

    let mut lines = reader.lines();
    let session_start = Instant::now();
    loop {
        if let Some(maxs) = max_runtime_secs {
            if maxs > 0 && session_start.elapsed() >= Duration::from_secs(maxs) {
                info!("max runtime reached ({}s), exiting", maxs);
                break;
            }
        }
        let msg: JsonValue = if !pending_msgs.is_empty() {
            pending_msgs.remove(0)
        } else {
            let line = match lines.next_line().await {
                Ok(Some(line)) => line,
                Ok(None) => bail!("pool closed connection"),
                Err(e) => bail!("read from pool failed: {}", e),
            };
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            match serde_json::from_str(trimmed) {
                Ok(v) => v,
                Err(e) => {
                    warn!("invalid JSON from pool: {} ({})", trimmed, e);
                    continue;
                }
            }
        };
        if let Some(method) = msg.get("method").and_then(JsonValue::as_str) {
            let params = msg.get("params").and_then(JsonValue::as_array).cloned().unwrap_or_default();
            match method {
                "mining.set_target" => {
                    if let Some(target) = params
                        .first()
                        .and_then(JsonValue::as_u64)
                        .or_else(|| params.first().and_then(JsonValue::as_str).and_then(|s| s.parse().ok()))
                    {
                        let mut guard = shared.write().unwrap();
                        guard.share_target = target;
                        info!("mining.set_target = {}", target);
                    }
                }
                "mining.notify" => {
                    let mut guard = shared.write().unwrap();
                    match parse_notify(&guard, &params) {
                        Ok(parsed) => {
                            let generation = parsed.job.generation;
                            info!(
                                "mining.notify dialect=F2Pool job={} epoch={:?} generation={} target={} clean_jobs={} pool_address={} epoch_hash={}",
                                parsed.job.job_id,
                                parsed.job.epoch_number,
                                generation,
                                parsed.target,
                                parsed.clean_jobs,
                                parsed.pool_address,
                                hex::encode(parsed.job.epoch_hash.to_bytes_le()?),
                            );
                            guard.share_target = parsed.target;
                            guard.pool_address = Some(parsed.pool_address);
                            guard.job = Some(parsed.job);
                            guard.generation = generation;
                        }
                        Err(e) => warn!("bad mining.notify: {:#}", e),
                    }
                }
                other => debug!("unhandled pool method {}: {}", other, msg),
            }
        } else if let Some(id_val) = msg.get("id") {
            let id = id_val.as_u64().unwrap_or(0);
            let err = msg.get("error").filter(|e| !e.is_null());
            let ok = msg.get("result").and_then(JsonValue::as_bool) == Some(true) && err.is_none();
            let pending_info = pending.lock().unwrap().remove(&id);
            if ok {
                global.accepted.fetch_add(1, Ordering::Relaxed);
                if let Some(p) = pending_info {
                    info!(
                        "SHARE ACCEPTED id={} worker={} job={} counter={} counter_text={} proof_target={} target={}",
                        id, worker, p.job_id, p.counter, p.counter_text, p.proof_target, p.target
                    );
                } else {
                    info!("SHARE ACCEPTED id={}", id);
                }
            } else {
                global.rejected.fetch_add(1, Ordering::Relaxed);
                if let Some(p) = pending_info {
                    warn!(
                        "SHARE REJECTED id={} worker={} job={} counter={} counter_text={} proof_target={} target={} error={}",
                        id, worker, p.job_id, p.counter, p.counter_text, p.proof_target, p.target,
                        err.map(|v| v.to_string()).unwrap_or_else(|| "null".to_string())
                    );
                }
            }
        }
    }
    stop.store(true, Ordering::Relaxed);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn mining_loop(
    shared: Arc<RwLock<SharedState>>,
    tx: mpsc::UnboundedSender<Outbound>,
    pending: Arc<Mutex<HashMap<u64, PendingShare>>>,
    global: Arc<GlobalStats>,
    stop: Arc<AtomicBool>,
    worker: String,
    session_seed: u64,
    batch: u32,
    trace_file: Option<PathBuf>,
) -> Result<()> {
    struct PrefetchedBatch {
        epoch_hash: BlockHash,
        generation: u64,
        start_counter: u64,
        counters: Vec<u64>,
        pub_leaves: PackedPublicLeaves,
    }
    let mut cached: Option<(BlockHash, EpochContext)> = None;
    let mut prefetched: Option<PrefetchedBatch> = None;
    let mut last_generation = 0u64;
    let mut counter: u64 = 0;
    let mut next_req_id: u64 = 10;
    let mut last_report = Instant::now();
    let report_every = Duration::from_secs(5);
    let mut attempts_since_report = 0u64;

    info!("GPU mining thread started worker={} batch={}", worker, batch);
    while !stop.load(Ordering::Relaxed) {
        let snapshot = {
            let guard = shared.read().unwrap();
            guard.job.clone().map(|job| (job, guard.share_target))
        };
        let Some((job, target)) = snapshot else {
            std::thread::sleep(Duration::from_millis(100));
            continue;
        };
        if target == 0 {
            std::thread::sleep(Duration::from_millis(100));
            continue;
        }
        if job.generation != last_generation {
            last_generation = job.generation;
            // Keep counters below 2^48: some pool backends parse/validate counters
            // through JS-safe numeric paths (< 2^53).
            counter = (session_seed
                ^ job.generation.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ 0x4750_5500_0000_0000)
                & 0x0000_FFFF_FFFF_FFFF;
            info!(
                "GPU worker={} new job={} generation={} target={} counter_start={}",
                worker, job.job_id, job.generation, target, counter
            );
        }
        // Refresh epoch context if epoch hash changed.
        let need_new = match &cached {
            Some((h, _)) => *h != job.epoch_hash,
            None => true,
        };
        if need_new {
            info!(
                "GPU worker={} loading epoch hash={} (trace capture/compile may take a moment)",
                worker,
                hex::encode(job.epoch_hash.to_bytes_le()?)
            );
            // Release the previous epoch's GPU buffers before allocating the new ones
            // (batch=8192 uses most of the 24GB VRAM on a 4090).
            cached = None;
            prefetched = None;
            let ctx = build_epoch_context(
                job.epoch_hash,
                job.pool_address,
                batch,
                trace_file.as_ref(),
            )?;
            cached = Some((job.epoch_hash, ctx));
        }
        let ctx = &cached.as_ref().unwrap().1;
        let cur_batch = ctx.worker.batch;
        let prefetch_valid = prefetched.as_ref().map_or(false, |p| {
            p.epoch_hash == job.epoch_hash
                && p.generation == job.generation
                && p.start_counter == counter
                && p.counters.len() == cur_batch as usize
        });
        let (pub_buf, n_counters, pack_ms) = if prefetch_valid {
            let p = prefetched.take().unwrap();
            (p.pub_leaves, p.counters, 0.0)
        } else {
            prefetched = None;
            let counters: Vec<u64> = (0..cur_batch as u64).map(|i| counter.wrapping_add(i)).collect();
            let t_pack = Instant::now();
            let buf = pack_batch_public_leaves(
                &ctx.program,
                &ctx.pack_meta,
                ctx.public_bool_count,
                ctx.public_field_count,
                &counters,
            )?;
            let ms = t_pack.elapsed().as_secs_f64() * 1000.0;
            (buf, counters, ms)
        };
        // Pack the next batch on CPU while the GPU runs the current batch.
        let next_start = counter.wrapping_add(cur_batch as u64);
        let mut next_counters: Vec<u64> = (0..cur_batch as u64).map(|i| next_start.wrapping_add(i)).collect();
        let program_ref = &ctx.program;
        let meta_ref = &ctx.pack_meta;
        let public_bool_count = ctx.public_bool_count;
        let public_field_count = ctx.public_field_count;
        let worker_ref = &ctx.worker;
        let (res, next_counters_ret, next_pub, gpu_ms, next_pack_ms) = std::thread::scope(|scope| -> Result<_> {
            let handle = scope.spawn(move || -> Result<(Vec<u64>, PackedPublicLeaves, f64)> {
                let tp = Instant::now();
                let packed = pack_batch_public_leaves(
                    program_ref,
                    meta_ref,
                    public_bool_count,
                    public_field_count,
                    &next_counters,
                )?;
                let pms = tp.elapsed().as_secs_f64() * 1000.0;
                Ok((next_counters, packed, pms))
            });
            let tg = Instant::now();
            let res = worker_ref.run(&pub_buf, &n_counters, target, job.generation as u32, false)?;
            let gpu_only_ms = tg.elapsed().as_secs_f64() * 1000.0;
            let (next_counters_ret, next_pub, pms) = match handle.join() {
                Ok(r) => r?,
                Err(_) => bail!("pack thread panicked"),
            };
            Ok((res, next_counters_ret, next_pub, gpu_only_ms, pms))
        })?;
        let _ = pack_ms;
        let pack_ms = next_pack_ms;
        prefetched = Some(PrefetchedBatch {
            epoch_hash: job.epoch_hash,
            generation: job.generation,
            start_counter: next_start,
            counters: next_counters_ret,
            pub_leaves: next_pub,
        });
        attempts_since_report += cur_batch as u64;
        global.attempts.fetch_add(cur_batch as u64, Ordering::Relaxed);

        if res.hit_count > 0 {
            let n_hits = res.hit_count.min(64) as usize;
            // Submit against the latest job_id known for this epoch immediately
            // (never stall the GPU worker waiting for a possible job rotation).
            // A hit from an older epoch is stale.
            let submit_job: Option<(String, u64)> = match shared.read().unwrap().job.clone() {
                Some(latest_job) if latest_job.epoch_hash == job.epoch_hash => {
                    Some((latest_job.job_id, latest_job.generation))
                }
                _ => None,
            };
            for hit in &res.hits[..n_hits] {
                let Some((ref job_id, latest_generation)) = submit_job else {
                    info!(
                        "GPU HIT STALE EPOCH worker={} old_job={} counter={} proof_target={} (epoch changed before submit)",
                        worker, job.job_id, hit.counter, hit.proof_target
                    );
                    continue;
                };
                if hit.generation as u64 != job.generation {
                    continue;
                }
                info!(
                    "GPU HIT worker={} job={} (kernel_job={} kernel_gen={} latest_gen={}) counter={} proof_target={} target={} (hit {}/{})",
                    worker, job_id, job.job_id, hit.generation, latest_generation, hit.counter, hit.proof_target, target,
                    n_hits, res.hit_count
                );
                // Live F2Pool GPU protocol: mining.submit params are [job_id, counter_hex]
                // (worker is implicit from the authenticated connection; non-hex counters
                // are rejected). Verified live: [job, hex] -> result true, [job, "zzz"]
                // -> invalid-solution.
                let counter_text = format!("{:x}", hit.counter);
                let id = next_req_id;
                next_req_id += 1;
                let pending_info = PendingShare {
                    job_id: job_id.clone(),
                    counter: hit.counter,
                    counter_text: counter_text.clone(),
                    proof_target: hit.proof_target,
                    target,
                };
                pending.lock().unwrap().insert(id, pending_info.clone());
                let request = json!({
                    "id": id,
                    "jsonrpc": "2.0",
                    "method": "mining.submit",
                    "params": [job_id, counter_text],
                });
                info!(
                    "GPU SUBMIT worker={} job={} counter={} text={} proof_target={} target={}",
                    worker, job_id, hit.counter, counter_text, hit.proof_target, target
                );
                global.submitted.fetch_add(1, Ordering::Relaxed);
                let _ = tx.send(Outbound { line: request.to_string(), pending: pending_info });
            }
        }
        counter = counter.wrapping_add(cur_batch as u64);
        if last_report.elapsed() >= report_every {
            let dt = last_report.elapsed().as_secs_f64().max(1e-9);
            info!(
                "GPU WORKER stats worker={} batch={} pack_ms={:.1} gpu_ms={:.1} rate={:.1} proof/s job={}",
                worker,
                cur_batch,
                pack_ms,
                gpu_ms,
                attempts_since_report as f64 / dt,
                job.job_id
            );
            attempts_since_report = 0;
            last_report = Instant::now();
        }
    }
    Ok(())
}
