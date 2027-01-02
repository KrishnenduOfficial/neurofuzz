#![allow(dead_code)]

use std::collections::HashSet;
use std::fmt::Write as _;
use std::fs;
use std::io;
#[cfg(unix)]
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

static NEXT_WORK_DIR_ID: AtomicU64 = AtomicU64::new(1);
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::corpus::{Corpus, MAX_SEED_BYTES};
use crate::dict::TokenDictionary;

#[derive(Debug, Default, Clone, Serialize)]
pub struct StallContext<'a> {
    pub target: &'a str,
    pub total_execs: u64,
    pub total_edges: u64,
    pub corpus_size: usize,
    pub sample_seeds_hex: Vec<String>,
}

#[derive(Debug, Default, Clone, Deserialize)]
pub struct StrategistPayload {
    #[serde(default)]
    pub tokens: Vec<String>,
    #[serde(default)]
    pub seeds_hex: Vec<String>,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct StrategistIngestStats {
    pub seeds_added: usize,
    pub tokens_added: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct AsyncIngestReport {
    pub trigger_id: u64,
    pub elapsed: Duration,
    pub stats: StrategistIngestStats,
}

#[derive(Debug)]
struct AsyncJobOutcome {
    elapsed: Duration,
    payload_raw: io::Result<Option<String>>,
}

#[derive(Debug)]
struct InFlightJob {
    trigger_id: u64,
    rx: Receiver<AsyncJobOutcome>,
    cancel: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

#[derive(Debug)]
pub struct StrategistBridge {
    watch_dir: Option<PathBuf>,
    cmd: Option<String>,
    seen_files: HashSet<PathBuf>,
    trigger_count: u64,
    in_flight: Option<InFlightJob>,
}

impl Drop for StrategistBridge {
    fn drop(&mut self) {
        if let Some(mut job) = self.in_flight.take() {
            job.cancel.store(true, Ordering::Relaxed);
            if let Some(handle) = job.handle.take() {
                let _ = handle.join();
            }
        }
    }
}

impl StrategistBridge {
    pub fn new(watch_dir: Option<PathBuf>, cmd: Option<String>) -> Self {
        Self {
            watch_dir,
            cmd,
            seen_files: HashSet::new(),
            trigger_count: 0,
            in_flight: None,
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.watch_dir.is_some() || self.cmd.is_some()
    }

    pub fn has_cmd(&self) -> bool {
        self.cmd.is_some()
    }

    pub fn is_in_flight(&self) -> bool {
        self.in_flight.is_some()
    }

    pub fn trigger_count(&self) -> u64 {
        self.trigger_count
    }

    /// Dispatches the offline Strategist command onto a background worker thread without
    /// blocking the fuzzing hot loop. Returns `Ok(false)` if no command is configured or
    /// a worker is already in flight.
    pub fn trigger_async(
        &mut self,
        target: &str,
        total_execs: u64,
        total_edges: u64,
        corpus: &Corpus,
    ) -> io::Result<bool> {
        if self.in_flight.is_some() {
            return Ok(false);
        }
        let Some(cmd_str) = self.cmd.clone() else {
            return Ok(false);
        };

        self.trigger_count += 1;
        let trigger_id = self.trigger_count;
        let work_id = NEXT_WORK_DIR_ID.fetch_add(1, Ordering::Relaxed);
        let work_dir = std::env::temp_dir().join(format!(
            "neurofuzz_strategist_{}_{}",
            std::process::id(),
            work_id
        ));
        fs::create_dir_all(&work_dir)?;
        let ctx_path = work_dir.join("stall_context.json");
        let out_path = work_dir.join("strategist_out.json");

        let sample_seeds_hex: Vec<String> = corpus
            .seeds()
            .iter()
            .rev()
            .take(4)
            .map(|s| bytes_to_hex(&s[..s.len().min(128)]))
            .collect();

        let ctx = StallContext {
            target,
            total_execs,
            total_edges,
            corpus_size: corpus.len(),
            sample_seeds_hex,
        };
        let ctx_json = serde_json::to_string_pretty(&ctx)
            .map_err(|err| io::Error::other(format!("serialize stall context: {err}")))?;
        fs::write(&ctx_path, ctx_json)?;

        let expanded = cmd_str
            .replace("{context}", &ctx_path.to_string_lossy())
            .replace("{out}", &out_path.to_string_lossy());

        let (tx, rx) = mpsc::channel::<AsyncJobOutcome>();
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_worker = Arc::clone(&cancel);

        let handle = thread::Builder::new()
            .name(format!("nf-strategist-{trigger_id}"))
            .spawn(move || {
                let started = Instant::now();
                let payload_raw = run_strategist_worker(&expanded, &out_path, &cancel_worker);
                let _ = fs::remove_dir_all(&work_dir);
                let _ = tx.send(AsyncJobOutcome {
                    elapsed: started.elapsed(),
                    payload_raw,
                });
            })?;

        self.in_flight = Some(InFlightJob {
            trigger_id,
            rx,
            cancel,
            handle: Some(handle),
        });
        Ok(true)
    }

    /// Non-blocking check for a finished background Strategist job. Ingests any returned
    /// tokens/seeds into `corpus` and `dict` immediately when ready.
    pub fn poll_completed(
        &mut self,
        corpus: &mut Corpus,
        dict: &mut TokenDictionary,
        max_corpus: usize,
    ) -> io::Result<Option<AsyncIngestReport>> {
        let Some(job) = self.in_flight.as_ref() else {
            return Ok(None);
        };

        match job.rx.try_recv() {
            Ok(outcome) => {
                let mut finished = self.in_flight.take().expect("in_flight checked above");
                if let Some(handle) = finished.handle.take() {
                    let _ = handle.join();
                }
                let stats = match outcome.payload_raw? {
                    Some(raw) => ingest_json_payload(&raw, corpus, dict, max_corpus)?,
                    None => StrategistIngestStats::default(),
                };
                Ok(Some(AsyncIngestReport {
                    trigger_id: finished.trigger_id,
                    elapsed: outcome.elapsed,
                    stats,
                }))
            }
            Err(TryRecvError::Empty) => Ok(None),
            Err(TryRecvError::Disconnected) => {
                let mut finished = self.in_flight.take().expect("in_flight checked above");
                if let Some(handle) = finished.handle.take() {
                    let _ = handle.join();
                }
                Err(io::Error::other("async strategist worker disconnected"))
            }
        }
    }

    /// Polls `watch_dir` (if configured) for newly dropped `.json`, `.dict`, or raw seed files.
    pub fn poll_watch_dir(
        &mut self,
        corpus: &mut Corpus,
        dict: &mut TokenDictionary,
        max_corpus: usize,
    ) -> io::Result<StrategistIngestStats> {
        let Some(dir) = self.watch_dir.clone() else {
            return Ok(StrategistIngestStats::default());
        };
        if !dir.is_dir() {
            return Ok(StrategistIngestStats::default());
        }
        self.ingest_watch_dir(&dir, corpus, dict, max_corpus)
    }

    /// Synchronous stall hook kept for compatibility and deterministic tests.
    pub fn on_stall(
        &mut self,
        target: &str,
        total_execs: u64,
        total_edges: u64,
        corpus: &mut Corpus,
        dict: &mut TokenDictionary,
        max_corpus: usize,
    ) -> io::Result<StrategistIngestStats> {
        let mut stats = StrategistIngestStats::default();
        self.trigger_count += 1;

        if let Some(cmd_str) = self.cmd.clone() {
            let work_id = NEXT_WORK_DIR_ID.fetch_add(1, Ordering::Relaxed);
            let work_dir = std::env::temp_dir().join(format!(
                "neurofuzz_strategist_{}_{}",
                std::process::id(),
                work_id
            ));
            fs::create_dir_all(&work_dir)?;
            let ctx_path = work_dir.join("stall_context.json");
            let out_path = work_dir.join("strategist_out.json");

            let sample_seeds_hex: Vec<String> = corpus
                .seeds()
                .iter()
                .rev()
                .take(4)
                .map(|s| bytes_to_hex(&s[..s.len().min(128)]))
                .collect();

            let ctx = StallContext {
                target,
                total_execs,
                total_edges,
                corpus_size: corpus.len(),
                sample_seeds_hex,
            };
            let ctx_json = serde_json::to_string_pretty(&ctx)
                .map_err(|err| io::Error::other(format!("serialize stall context: {err}")))?;
            fs::write(&ctx_path, ctx_json)?;

            let expanded = cmd_str
                .replace("{context}", &ctx_path.to_string_lossy())
                .replace("{out}", &out_path.to_string_lossy());

            let status = Command::new("sh").arg("-c").arg(&expanded).status()?;
            if status.success() && out_path.is_file() {
                let raw = fs::read_to_string(&out_path)?;
                let added = ingest_json_payload(&raw, corpus, dict, max_corpus)?;
                stats.seeds_added += added.seeds_added;
                stats.tokens_added += added.tokens_added;
            }
            let _ = fs::remove_dir_all(&work_dir);
        }

        let dir_added = self.poll_watch_dir(corpus, dict, max_corpus)?;
        stats.seeds_added += dir_added.seeds_added;
        stats.tokens_added += dir_added.tokens_added;

        Ok(stats)
    }

    fn ingest_watch_dir(
        &mut self,
        dir: &Path,
        corpus: &mut Corpus,
        dict: &mut TokenDictionary,
        max_corpus: usize,
    ) -> io::Result<StrategistIngestStats> {
        let mut stats = StrategistIngestStats::default();
        let mut paths: Vec<PathBuf> = Vec::new();
        for entry in fs::read_dir(dir)? {
            let path = entry?.path();
            if path.is_file() && !self.seen_files.contains(&path) {
                paths.push(path);
            }
        }
        paths.sort();

        for path in paths {
            self.seen_files.insert(path.clone());
            let ext = path
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();

            match ext.as_str() {
                "json" => {
                    if let Ok(raw) = fs::read_to_string(&path) {
                        if let Ok(added) = ingest_json_payload(&raw, corpus, dict, max_corpus) {
                            stats.seeds_added += added.seeds_added;
                            stats.tokens_added += added.tokens_added;
                        }
                    }
                }
                "dict" => {
                    if let Ok(parsed) = TokenDictionary::from_file(&path) {
                        for tok in parsed.tokens() {
                            if dict.add_token(tok.clone()) {
                                stats.tokens_added += 1;
                            }
                        }
                    }
                }
                _ => {
                    if corpus.len() < max_corpus {
                        if let Ok(mut bytes) = fs::read(&path) {
                            if !bytes.is_empty() {
                                if bytes.len() > MAX_SEED_BYTES {
                                    bytes.truncate(MAX_SEED_BYTES);
                                }
                                if corpus.add_seed(bytes) {
                                    stats.seeds_added += 1;
                                }
                            }
                        }
                    }
                }
            }
        }

        Ok(stats)
    }
}

fn run_strategist_worker(
    expanded_cmd: &str,
    out_path: &Path,
    cancel: &AtomicBool,
) -> io::Result<Option<String>> {
    let mut cmd = Command::new("sh");
    cmd.arg("-c")
        .arg(expanded_cmd)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    #[cfg(unix)]
    cmd.process_group(0);

    let mut child = cmd.spawn()?;
    #[cfg(unix)]
    let child_pgid = child.id();

    loop {
        if cancel.load(Ordering::Relaxed) {
            #[cfg(unix)]
            crate::ffi::kill_process_group(child_pgid);
            let _ = child.kill();
            let _ = child.wait();
            return Ok(None);
        }
        match child.try_wait()? {
            Some(status) => {
                if !status.success() {
                    return Err(io::Error::other(format!(
                        "strategist command exited with status {status}"
                    )));
                }
                if out_path.is_file() {
                    return Ok(Some(fs::read_to_string(out_path)?));
                }
                return Ok(None);
            }
            None => thread::sleep(Duration::from_millis(50)),
        }
    }
}

pub fn ingest_json_payload(
    raw: &str,
    corpus: &mut Corpus,
    dict: &mut TokenDictionary,
    max_corpus: usize,
) -> io::Result<StrategistIngestStats> {
    let payload: StrategistPayload = serde_json::from_str(raw).map_err(|err| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid strategist JSON: {err}"),
        )
    })?;

    let mut stats = StrategistIngestStats::default();
    for tok in payload.tokens {
        if !tok.is_empty() && dict.add_token(tok.into_bytes()) {
            stats.tokens_added += 1;
        }
    }
    for hex_str in payload.seeds_hex {
        if corpus.len() >= max_corpus {
            break;
        }
        if let Some(mut bytes) = decode_hex(&hex_str) {
            if !bytes.is_empty() {
                if bytes.len() > MAX_SEED_BYTES {
                    bytes.truncate(MAX_SEED_BYTES);
                }
                if corpus.add_seed(bytes) {
                    stats.seeds_added += 1;
                }
            }
        }
    }
    Ok(stats)
}

fn bytes_to_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn decode_hex(s: &str) -> Option<Vec<u8>> {
    let trimmed = s.trim();
    if trimmed.is_empty() || !trimmed.len().is_multiple_of(2) {
        return None;
    }
    let mut out = Vec::with_capacity(trimmed.len() / 2);
    let bytes = trimmed.as_bytes();
    for chunk in bytes.as_chunks::<2>().0 {
        let hi = (chunk[0] as char).to_digit(16)?;
        let lo = (chunk[1] as char).to_digit(16)?;
        out.push(((hi << 4) | lo) as u8);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::corpus::DEFAULT_MAX_RAM_BYTES;

    #[test]
    fn test_ingest_json_payload_adds_tokens_and_seeds() {
        let mut corpus = Corpus::with_max_ram_bytes(DEFAULT_MAX_RAM_BYTES);
        let mut dict = TokenDictionary::new();
        let raw = r#"{"tokens": ["IHDR", "IDAT"], "seeds_hex": ["7b2261223a317d"]}"#;

        let stats = ingest_json_payload(raw, &mut corpus, &mut dict, 100).unwrap();
        assert_eq!(stats.tokens_added, 2);
        assert_eq!(stats.seeds_added, 1);
        assert_eq!(corpus.get(0), Some(br#"{"a":1}"#.as_slice()));
        assert_eq!(dict.len(), 2);
    }

    #[test]
    fn test_async_strategist_is_non_blocking_and_ingests_on_poll() {
        let mut corpus = Corpus::with_max_ram_bytes(DEFAULT_MAX_RAM_BYTES);
        corpus.add_seed(b"{}".to_vec());
        let mut dict = TokenDictionary::new();

        let cmd =
            r#"sleep 0.2 && printf '{"tokens":["NaN","1e309"],"seeds_hex":["5b5d"]}' > "{out}""#;
        let mut bridge = StrategistBridge::new(None, Some(cmd.to_string()));

        let t0 = Instant::now();
        let dispatched = bridge.trigger_async("cjson", 1000, 42, &corpus).unwrap();
        assert!(dispatched);
        assert!(t0.elapsed() < Duration::from_millis(120));
        assert!(bridge.is_in_flight());

        // Overlapping trigger while in-flight must be ignored cleanly
        let second = bridge.trigger_async("cjson", 2000, 42, &corpus).unwrap();
        assert!(!second);
        assert_eq!(bridge.trigger_count(), 1);

        // Wait until background worker completes and poll ingests result
        let mut report = None;
        for _ in 0..40 {
            if let Some(r) = bridge.poll_completed(&mut corpus, &mut dict, 100).unwrap() {
                report = Some(r);
                break;
            }
            thread::sleep(Duration::from_millis(25));
        }
        let report = report.expect("async strategist worker should complete");
        assert!(!bridge.is_in_flight());
        assert_eq!(report.trigger_id, 1);
        assert_eq!(report.stats.tokens_added, 2);
        assert_eq!(report.stats.seeds_added, 1);
        assert_eq!(dict.len(), 2);
        assert_eq!(corpus.len(), 2);
    }

    #[cfg(target_os = "linux")]
    fn is_pid_running(pid: u32) -> bool {
        let Ok(stat) = fs::read_to_string(format!("/proc/{pid}/stat")) else {
            return false;
        };
        stat.rsplit_once(") ")
            .and_then(|(_, rest)| rest.chars().next())
            .map(|state| state != 'Z' && state != 'X')
            .unwrap_or(false)
    }

    #[test]
    fn test_async_strategist_drop_cancels_slow_worker_quickly() {
        let mut corpus = Corpus::with_max_ram_bytes(DEFAULT_MAX_RAM_BYTES);
        corpus.add_seed(b"{}".to_vec());

        let pid_file = std::env::temp_dir().join(format!(
            "neurofuzz_strategist_desc_{}.pid",
            std::process::id()
        ));
        let _ = fs::remove_file(&pid_file);
        let cmd = format!("sleep 30 & echo $! > '{}'; wait", pid_file.display());
        let mut bridge = StrategistBridge::new(None, Some(cmd));

        assert!(bridge.trigger_async("cjson", 100, 10, &corpus).unwrap());

        // Wait for the background descendant process to start and record its PID.
        let wait_start = Instant::now();
        let desc_pid: u32 = loop {
            if let Ok(raw) = fs::read_to_string(&pid_file) {
                if let Ok(pid) = raw.trim().parse::<u32>() {
                    break pid;
                }
            }
            assert!(
                wait_start.elapsed() < Duration::from_secs(3),
                "timed out waiting for descendant PID file"
            );
            thread::sleep(Duration::from_millis(20));
        };

        #[cfg(target_os = "linux")]
        assert!(
            is_pid_running(desc_pid),
            "expected descendant PID {desc_pid} to be running before cancellation"
        );

        let t0 = Instant::now();
        drop(bridge);
        assert!(t0.elapsed() < Duration::from_secs(2));

        #[cfg(target_os = "linux")]
        {
            let reap_start = Instant::now();
            while is_pid_running(desc_pid) && reap_start.elapsed() < Duration::from_secs(2) {
                thread::sleep(Duration::from_millis(25));
            }
            assert!(
                !is_pid_running(desc_pid),
                "descendant PID {desc_pid} survived process-group cancellation"
            );
        }
        let _ = fs::remove_file(&pid_file);
    }
}
