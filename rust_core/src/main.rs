//! NeuroFuzz CLI entry point.
//!
//! Exposes the Phase 2 baseline subcommands (`warmup`, `triage`, `update`) while keeping
//! all unsafe C-FFI boundaries strictly isolated inside `ffi.rs`.

mod bandit;
mod corpus;
mod ffi;
mod mutator;
mod triage;
mod update;

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use clap::{Parser, Subcommand};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

use crate::corpus::Corpus;
use crate::ffi::BITMAP_SIZE;
use crate::mutator::HavocMutator;
use crate::triage::{CrashRecord, CrashTriager};

/// Default per-execution timeout guard in milliseconds (`P2-T4` spec).
const DEFAULT_TIMEOUT_MS: u32 = 100;
/// Default upper bound on saved warm-up pairs to keep local disk usage bounded on 8GB laptops.
const DEFAULT_MAX_WARMUP_PAIRS: usize = 15_000;
/// Sampling stride for checking distinct coverage-bitmap profiles when no brand-new global edge fired.
const PROFILE_SAMPLE_STRIDE: u64 = 8;
/// Live status reporting interval during warm-up fuzzing.
const STATS_INTERVAL: Duration = Duration::from_secs(5);

#[derive(Debug, Parser)]
#[command(
    name = "neurofuzz",
    version,
    about = "Offline-first, polyglot, coverage-guided fuzzer for open-source C/C++ QA targets"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Run baseline Havoc fuzzing without AI and harvest `(input, bitmap)` pairs for Brain 1 training.
    Warmup {
        /// Directory containing starter seed files (e.g., `targets/cjson/seeds`).
        #[arg(long)]
        seeds: PathBuf,

        /// Output directory where `input_NNNNNN.bin` and `bitmap_NNNNNN.bin` pairs are saved.
        #[arg(long)]
        out: PathBuf,

        /// Duration of the warm-up run in minutes (fractional values like `0.2` are supported).
        #[arg(long)]
        minutes: f64,

        /// Deterministic 64-bit RNG seed for reproducible mutation schedules.
        #[arg(long, default_value_t = 42)]
        seed: u64,

        /// Optional directory for deduplicated crash artifacts (defaults to `<out>/crashes`).
        #[arg(long)]
        crashes: Option<PathBuf>,

        /// Per-input execution timeout guard in milliseconds.
        #[arg(long, default_value_t = DEFAULT_TIMEOUT_MS)]
        timeout_ms: u32,

        /// Maximum number of unique `(input, bitmap)` pairs to write during warm-up.
        #[arg(long, default_value_t = DEFAULT_MAX_WARMUP_PAIRS)]
        max_pairs: usize,
    },

    /// Read deduplicated `*.json` crash metadata files and print a summary table.
    Triage {
        /// Directory containing crash `<hash>.json` metadata records.
        #[arg(long)]
        crashes: PathBuf,
    },

    /// Offline-safe update command stub reserved for v2.0 versioned Brain 2 LoRA adapters.
    Update,
}

fn main() -> ExitCode {
    let cli = Cli::parse();

    let result = match cli.command {
        Commands::Warmup {
            seeds,
            out,
            minutes,
            seed,
            crashes,
            timeout_ms,
            max_pairs,
        } => {
            let crashes_dir = crashes.unwrap_or_else(|| out.join("crashes"));
            run_warmup(
                &seeds,
                &out,
                &crashes_dir,
                minutes,
                seed,
                timeout_ms,
                max_pairs,
            )
        }
        Commands::Triage { crashes } => run_triage(&crashes),
        Commands::Update => {
            let code = update::run_update();
            if code == 0 {
                Ok(())
            } else {
                Err(io::Error::other(format!("update exited with code {code}")))
            }
        }
    };

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

/// Computes a fast 64-bit FNV-1a signature over the binarized (non-zero) edge mask
/// of a 64KB coverage bitmap by scanning 8 bytes at a time.
///
/// Binarizing hit counts ensures two inputs activating the exact same set of edges
/// collapse to one signature, giving Brain 1 distinct coverage profiles rather than
/// near-duplicate loop-count noise.
fn binarized_bitmap_signature(bitmap: &[u8; BITMAP_SIZE]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for (word_idx, chunk) in bitmap.as_chunks::<8>().0.iter().enumerate() {
        let word = u64::from_ne_bytes(*chunk);
        if word == 0 {
            continue;
        }
        let mut lane_mask: u64 = 0;
        for (byte_offset, &byte) in chunk.iter().enumerate() {
            if byte != 0 {
                lane_mask |= 1u64 << byte_offset;
            }
        }
        let token = ((word_idx as u64) << 8) | lane_mask;
        hash ^= token;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Runs the persistent-mode baseline Havoc fuzzing loop and writes unique `(input, bitmap)` pairs.
fn run_warmup(
    seeds_dir: &Path,
    out_dir: &Path,
    crashes_dir: &Path,
    minutes: f64,
    seed: u64,
    timeout_ms: u32,
    max_pairs: usize,
) -> io::Result<()> {
    if !minutes.is_finite() || minutes <= 0.0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("--minutes must be a positive finite number, got {minutes}"),
        ));
    }

    fs::create_dir_all(out_dir)?;

    let mut corpus = Corpus::load_seeds(seeds_dir)?;
    let init_rc = ffi::init_engine(timeout_ms);
    if init_rc != 0 {
        return Err(io::Error::other(format!(
            "nf_engine_init({timeout_ms}) failed with status {init_rc}"
        )));
    }

    // Install Ctrl+C flag so partial warm-up runs exit cleanly after completing the current write.
    let stop_flag = Arc::new(AtomicBool::new(false));
    let handler_flag = Arc::clone(&stop_flag);
    ctrlc::set_handler(move || {
        handler_flag.store(true, Ordering::SeqCst);
    })
    .map_err(|err| io::Error::other(format!("failed to install Ctrl+C handler: {err}")))?;

    let mut mutator = HavocMutator::new(seed);
    let mut selector_rng = StdRng::seed_from_u64(seed ^ 0x9E37_79B9_7F4A_7C15);
    let mut triager = CrashTriager::new();
    let mut seen_profiles: HashSet<u64> = HashSet::new();
    let mut bitmap_buf = [0u8; BITMAP_SIZE];

    let duration = Duration::from_secs_f64(minutes * 60.0);
    let start = Instant::now();
    let mut last_report = start;

    let mut total_execs: u64 = 0;
    let mut total_edges: u64 = 0;
    let mut saved_pairs: usize = 0;

    // 1. Prime coverage and warm-up dataset with initial starter seeds first.
    let initial_seeds = corpus.seeds().to_vec();
    for initial_input in &initial_seeds {
        if stop_flag.load(Ordering::Relaxed) || start.elapsed() >= duration {
            break;
        }
        let res = ffi::run_one(initial_input);
        total_execs += 1;
        total_edges += u64::from(res.new_edge_count);

        if res.crashed != 0 {
            let _ = triager.record_crash(crashes_dir, res.crash_hash, initial_input)?;
        }

        if res.new_edge_found != 0 && saved_pairs < max_pairs {
            ffi::copy_current_bitmap(&mut bitmap_buf);
            let sig = binarized_bitmap_signature(&bitmap_buf);
            seen_profiles.insert(sig);
            Corpus::save_warmup_pair(out_dir, saved_pairs, initial_input, &bitmap_buf)?;
            saved_pairs += 1;
        }
    }

    // 2. Persistent Havoc fuzzing loop until target duration expires or Ctrl+C is received.
    while !stop_flag.load(Ordering::Relaxed) && start.elapsed() < duration {
        let corpus_len = corpus.len();
        let base_idx = selector_rng.random_range(0..corpus_len);
        let donor_idx = selector_rng.random_range(0..corpus_len);

        let base_seed = corpus
            .get(base_idx)
            .expect("corpus is guaranteed non-empty after load_seeds");
        let splice_donor = if corpus_len > 1 && donor_idx != base_idx {
            corpus.get(donor_idx)
        } else {
            None
        };

        let candidate = mutator.mutate(base_seed, splice_donor);
        let res = ffi::run_one(&candidate);
        total_execs += 1;

        if res.crashed != 0 {
            let _ = triager.record_crash(crashes_dir, res.crash_hash, &candidate)?;
        }

        if res.new_edge_found != 0 {
            total_edges += u64::from(res.new_edge_count);
            let _ = corpus.add_seed(candidate.clone());

            if saved_pairs < max_pairs {
                ffi::copy_current_bitmap(&mut bitmap_buf);
                let sig = binarized_bitmap_signature(&bitmap_buf);
                seen_profiles.insert(sig);
                Corpus::save_warmup_pair(out_dir, saved_pairs, &candidate, &bitmap_buf)?;
                saved_pairs += 1;
            }
        } else if saved_pairs < max_pairs && total_execs.is_multiple_of(PROFILE_SAMPLE_STRIDE) {
            ffi::copy_current_bitmap(&mut bitmap_buf);
            let sig = binarized_bitmap_signature(&bitmap_buf);
            if seen_profiles.insert(sig) {
                Corpus::save_warmup_pair(out_dir, saved_pairs, &candidate, &bitmap_buf)?;
                saved_pairs += 1;
            }
        }

        if last_report.elapsed() >= STATS_INTERVAL {
            print_warmup_stats(
                start.elapsed(),
                total_execs,
                total_edges,
                saved_pairs,
                triager.unique_count(),
            );
            last_report = Instant::now();
        }
    }

    let interrupted = stop_flag.load(Ordering::Relaxed);
    print_warmup_stats(
        start.elapsed(),
        total_execs,
        total_edges,
        saved_pairs,
        triager.unique_count(),
    );

    if interrupted {
        println!(
            "warmup interrupted by Ctrl+C; all {saved_pairs} saved pairs on disk are complete."
        );
    } else {
        println!(
            "warmup complete: corpus_seeds={} saved_pairs={} out={}",
            corpus.len(),
            saved_pairs,
            out_dir.display()
        );
    }

    Ok(())
}

fn print_warmup_stats(
    elapsed: Duration,
    total_execs: u64,
    total_edges: u64,
    saved_pairs: usize,
    unique_crashes: usize,
) {
    let elapsed_sec = elapsed.as_secs_f64();
    let execs_per_sec = if elapsed_sec > 0.0 {
        (total_execs as f64) / elapsed_sec
    } else {
        0.0
    };
    println!(
        "elapsed_sec={elapsed_sec:.1} execs_per_sec={execs_per_sec:.1} total_edges={total_edges} saved_pairs={saved_pairs} unique_crashes={unique_crashes}"
    );
}

/// Loads all deduplicated `*.json` crash records from `crashes_dir` sorted by crash hash.
fn load_triage_records(crashes_dir: &Path) -> io::Result<Vec<CrashRecord>> {
    if !crashes_dir.exists() {
        return Ok(Vec::new());
    }

    let mut deduped: BTreeMap<String, CrashRecord> = BTreeMap::new();
    for entry in fs::read_dir(crashes_dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.extension().and_then(|ext| ext.to_str()) != Some("json") {
            continue;
        }
        let raw = fs::read_to_string(&path)?;
        let record: CrashRecord = serde_json::from_str(&raw).map_err(|err| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("failed to parse crash record {}: {err}", path.display()),
            )
        })?;
        deduped.entry(record.hash.clone()).or_insert(record);
    }

    Ok(deduped.into_values().collect())
}

/// Prints a deduplicated crash summary table for all `*.json` metadata files in `crashes_dir`.
fn run_triage(crashes_dir: &Path) -> io::Result<()> {
    let records = load_triage_records(crashes_dir)?;
    if records.is_empty() {
        println!("No crash records found in {}.", crashes_dir.display());
        return Ok(());
    }

    println!(
        "{:<18} {:<8} {:<10} {:<22} INPUT_SHA256",
        "CRASH_HASH", "SIGNAL", "INPUT_LEN", "TIMESTAMP_UTC"
    );
    println!("{}", "-".repeat(124));
    for rec in &records {
        println!(
            "{:<18} {:<8} {:<10} {:<22} {}",
            rec.hash, rec.signal, rec.input_len, rec.timestamp_utc, rec.input_sha256
        );
    }
    println!("Total unique crashes: {}", records.len());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "neurofuzz_cli_{label}_{}_{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn test_cli_parses_warmup_triage_and_update() {
        let warmup = Cli::try_parse_from([
            "neurofuzz",
            "warmup",
            "--seeds",
            "../targets/cjson/seeds",
            "--out",
            "../warmup_data/cjson",
            "--minutes",
            "0.2",
            "--seed",
            "42",
        ])
        .unwrap();
        assert!(matches!(warmup.command, Commands::Warmup { seed: 42, .. }));

        let triage =
            Cli::try_parse_from(["neurofuzz", "triage", "--crashes", "/tmp/crashes"]).unwrap();
        assert!(matches!(triage.command, Commands::Triage { .. }));

        let update = Cli::try_parse_from(["neurofuzz", "update"]).unwrap();
        assert!(matches!(update.command, Commands::Update));
    }

    #[test]
    fn test_binarized_bitmap_signature_ignores_hit_counts() {
        let mut a = [0u8; BITMAP_SIZE];
        let mut b = [0u8; BITMAP_SIZE];
        let mut c = [0u8; BITMAP_SIZE];

        a[12] = 1;
        a[4099] = 3;

        b[12] = 255;
        b[4099] = 42;

        c[12] = 1;
        c[4100] = 1;

        assert_eq!(
            binarized_bitmap_signature(&a),
            binarized_bitmap_signature(&b)
        );
        assert_ne!(
            binarized_bitmap_signature(&a),
            binarized_bitmap_signature(&c)
        );
    }

    #[test]
    fn test_load_triage_records_reads_and_sorts_json_files() {
        let dir = unique_temp_dir("triage");
        let mut triager = CrashTriager::new();
        assert!(triager.record_crash(&dir, 0x0002, b"payload_b").unwrap());
        assert!(triager.record_crash(&dir, 0x0001, b"payload_a").unwrap());

        let records = load_triage_records(&dir).unwrap();
        assert_eq!(records.len(), 2);
        assert_eq!(records[0].hash, "0000000000000001");
        assert_eq!(records[1].hash, "0000000000000002");

        let _ = fs::remove_dir_all(&dir);
    }
}
