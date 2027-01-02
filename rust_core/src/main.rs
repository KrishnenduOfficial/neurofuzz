//! NeuroFuzz CLI entry point.
//!
//! Exposes `warmup`, `fuzz`, `triage`, and `update` subcommands while keeping
//! all unsafe C-FFI boundaries strictly isolated inside `ffi.rs`.

mod bandit;
mod corpus;
mod dict;
mod ffi;
mod minimize;
mod mutator;
mod strategist;
mod triage;
mod update;

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use clap::{Parser, Subcommand, ValueEnum};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

use crate::bandit::{Arm, Ucb1Bandit};
use crate::corpus::Corpus;
use crate::dict::TokenDictionary;
use crate::ffi::{EngineMode, EngineSession, OnnxSaliencyHandle, BITMAP_SIZE};
use crate::mutator::HavocMutator;
use crate::strategist::StrategistBridge;
use crate::triage::{CrashRecord, CrashTriager};

/// Default per-execution timeout guard in milliseconds (`P2-T4` spec).
const DEFAULT_TIMEOUT_MS: u32 = 100;
/// Default timeout for single-input replay & minimization (allows cold sanitizer symbolization).
const DEFAULT_REPRO_TIMEOUT_MS: u32 = 1_000;
/// Default upper bound on saved warm-up pairs to keep local disk usage bounded on 8GB laptops.
const DEFAULT_MAX_WARMUP_PAIRS: usize = 15_000;
/// Default cap on in-memory corpus entries during long `neurofuzz fuzz` runs (`P4-T4` spec).
const DEFAULT_MAX_CORPUS_ENTRIES: usize = 10_000;
/// Number of target executions per UCB1 Bandit arm pull (`P4-T4` spec).
const BANDIT_BATCH_SIZE: usize = 32;
/// Sampling stride for checking distinct coverage-bitmap profiles when no brand-new global edge fired.
const PROFILE_SAMPLE_STRIDE: u64 = 8;
/// Live status reporting interval during fuzzing and warm-up runs.
const STATS_INTERVAL: Duration = Duration::from_secs(5);
/// Default minimum new edges per `stall_sec` window before triggering Brain 2 Strategist.
const DEFAULT_PLATEAU_EDGES: u64 = 5;
/// Exact 7-column CSV schema matching `docs/ARCHITECTURE.md` Section 4.
const TELEMETRY_CSV_HEADER: &str =
    "fuzzer_name,target,seed_id,elapsed_sec,total_edges,total_execs,unique_crashes";
const TELEMETRY_FUZZER_NAME: &str = "neurofuzz";

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum CliEngineMode {
    /// Automatically uses forkserver for sanitizer builds and in-process mode otherwise.
    Auto,
    /// Isolated persistent Linux forkserver worker (safe for ASan/UBSan and heap corruption).
    Forkserver,
    /// Fast in-process sigsetjmp/siglongjmp runner (non-sanitizer builds).
    Inproc,
}

impl CliEngineMode {
    fn resolve(self) -> EngineMode {
        match self {
            Self::Auto => {
                if ffi::has_sanitizer() {
                    EngineMode::Forkserver
                } else {
                    EngineMode::Inproc
                }
            }
            Self::Forkserver => EngineMode::Forkserver,
            Self::Inproc => EngineMode::Inproc,
        }
    }
}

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

        /// Execution isolation mode (`auto` picks `forkserver` for ASan/UBSan builds).
        #[arg(long, value_enum, default_value_t = CliEngineMode::Auto)]
        mode: CliEngineMode,

        /// Optional AFL/libFuzzer-format token dictionary file for structured mutations.
        #[arg(long)]
        dict: Option<PathBuf>,
    },

    /// Run neural-guided fuzzing combining Brain 1 ONNX saliency with the UCB1 Bandit scheduler.
    Fuzz {
        /// Directory containing starter seed files (e.g., `targets/cjson/seeds`).
        #[arg(long)]
        seeds: PathBuf,

        /// Path to trained Brain 1 combined forward+gradient ONNX model (`models/<target>/reflex.onnx`).
        #[arg(long)]
        model: PathBuf,

        /// Directory where deduplicated crash inputs and JSON metadata are written.
        #[arg(long)]
        crashes: PathBuf,

        /// Duration of the fuzzing run in minutes (fractional values like `0.2` are supported).
        #[arg(long)]
        minutes: f64,

        /// Deterministic 64-bit RNG seed for reproducible fuzzing runs.
        #[arg(long, default_value_t = 42)]
        seed: u64,

        /// Per-input execution timeout guard in milliseconds.
        #[arg(long, default_value_t = DEFAULT_TIMEOUT_MS)]
        timeout_ms: u32,

        /// Maximum number of entries retained in the in-memory corpus.
        #[arg(long, default_value_t = DEFAULT_MAX_CORPUS_ENTRIES)]
        max_corpus: usize,

        /// Optional path for 5-second flushed CSV benchmark telemetry.
        #[arg(long)]
        telemetry_csv: Option<PathBuf>,

        /// Target identifier written to the `target` column in CSV telemetry.
        #[arg(long, default_value = "cjson")]
        target_name: String,

        /// Optional latency benchmark mode: run N ONNX top-32 saliency calls on starter seeds and exit.
        #[arg(long)]
        bench_saliency: Option<usize>,

        /// Execution isolation mode (`auto` picks `forkserver` for ASan/UBSan builds).
        #[arg(long, value_enum, default_value_t = CliEngineMode::Auto)]
        mode: CliEngineMode,

        /// Optional AFL/libFuzzer-format token dictionary file for structured mutations.
        #[arg(long)]
        dict: Option<PathBuf>,

        /// Optional directory polled on coverage stalls for Brain 2 Strategist seeds/tokens.
        #[arg(long)]
        strategist_dir: Option<PathBuf>,

        /// Optional offline local Brain 2 Strategist command (`{context}` and `{out}` placeholders).
        #[arg(long)]
        strategist_cmd: Option<String>,

        /// Seconds per coverage-growth window before checking for a Brain 2 Strategist plateau.
        #[arg(long, default_value_t = 60)]
        stall_sec: u64,

        /// Trigger Brain 2 when fewer than this many new edges are found in `stall_sec` (1 = strict zero-edge stall).
        #[arg(long, default_value_t = DEFAULT_PLATEAU_EDGES)]
        plateau_edges: u64,
    },

    /// Read deduplicated `*.json` crash metadata files and print a summary table.
    Triage {
        /// Directory containing crash `<hash>.json` metadata records.
        #[arg(long)]
        crashes: PathBuf,
    },

    /// Offline-first Brain 2 (Strategist) adapter manifest verification and management.
    Update {
        /// Verify SHA-256 checksums of a local Brain 2 `manifest.json` bundle.
        #[arg(long)]
        verify_manifest: Option<PathBuf>,

        /// List and verify all Brain 2 adapter manifests under a directory.
        #[arg(long)]
        list_adapters: Option<PathBuf>,
    },

    /// Replay a single input file against the target and report crash/sanitizer details.
    Repro {
        /// Path to the input file to replay.
        #[arg(long)]
        input: PathBuf,

        /// Per-input execution timeout guard in milliseconds.
        #[arg(long, default_value_t = DEFAULT_REPRO_TIMEOUT_MS)]
        timeout_ms: u32,

        /// Execution isolation mode (`auto` picks `forkserver` for ASan/UBSan builds).
        #[arg(long, value_enum, default_value_t = CliEngineMode::Auto)]
        mode: CliEngineMode,

        /// Return a non-zero exit code if the input does not reproduce a crash.
        #[arg(long, default_value_t = false)]
        expect_crash: bool,
    },

    /// Shrink a crashing input into a minimal PoC using delta-debugging (`ddmin`).
    Minimize {
        /// Path to the crashing input file to minimize.
        #[arg(long)]
        input: PathBuf,

        /// Destination path for the minimized crashing PoC.
        #[arg(long)]
        out: PathBuf,

        /// Per-input execution timeout guard in milliseconds.
        #[arg(long, default_value_t = DEFAULT_REPRO_TIMEOUT_MS)]
        timeout_ms: u32,

        /// Execution isolation mode (`auto` picks `forkserver` for ASan/UBSan builds).
        #[arg(long, value_enum, default_value_t = CliEngineMode::Auto)]
        mode: CliEngineMode,

        /// Require minimized candidates to preserve the exact 64-bit crash hash (not just signal).
        #[arg(long, default_value_t = false)]
        same_hash: bool,

        /// Maximum target executions allowed during minimization.
        #[arg(long, default_value_t = 4_000)]
        max_iters: usize,
    },
}

#[derive(Debug)]
struct FuzzConfig {
    seeds_dir: PathBuf,
    model_path: PathBuf,
    crashes_dir: PathBuf,
    minutes: f64,
    seed: u64,
    timeout_ms: u32,
    max_corpus: usize,
    telemetry_csv: Option<PathBuf>,
    target_name: String,
    bench_saliency: Option<usize>,
    mode: CliEngineMode,
    dict_path: Option<PathBuf>,
    strategist_dir: Option<PathBuf>,
    strategist_cmd: Option<String>,
    stall_sec: u64,
    plateau_edges: u64,
}

#[derive(Debug, Clone, Copy)]
struct TelemetryRow<'a> {
    target: &'a str,
    seed_id: u64,
    elapsed_sec: f64,
    total_edges: u64,
    total_execs: u64,
    unique_crashes: usize,
}

struct TelemetryCsvWriter {
    writer: BufWriter<File>,
}

impl TelemetryCsvWriter {
    fn create(path: &Path) -> io::Result<Self> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);
        writeln!(writer, "{TELEMETRY_CSV_HEADER}")?;
        writer.flush()?;
        Ok(Self { writer })
    }

    fn write_row(&mut self, row: &TelemetryRow<'_>) -> io::Result<()> {
        let formatted = format_telemetry_row(row);
        writeln!(self.writer, "{formatted}")?;
        self.writer.flush()
    }
}

fn format_telemetry_row(row: &TelemetryRow<'_>) -> String {
    format!(
        "{TELEMETRY_FUZZER_NAME},{},{},{:.3},{},{},{}",
        row.target,
        row.seed_id,
        row.elapsed_sec,
        row.total_edges,
        row.total_execs,
        row.unique_crashes
    )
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
            mode,
            dict,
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
                mode,
                dict.as_deref(),
            )
        }
        Commands::Fuzz {
            seeds,
            model,
            crashes,
            minutes,
            seed,
            timeout_ms,
            max_corpus,
            telemetry_csv,
            target_name,
            bench_saliency,
            mode,
            dict,
            strategist_dir,
            strategist_cmd,
            stall_sec,
            plateau_edges,
        } => run_fuzz(&FuzzConfig {
            seeds_dir: seeds,
            model_path: model,
            crashes_dir: crashes,
            minutes,
            seed,
            timeout_ms,
            max_corpus,
            telemetry_csv,
            target_name,
            bench_saliency,
            mode,
            dict_path: dict,
            strategist_dir,
            strategist_cmd,
            stall_sec,
            plateau_edges,
        }),
        Commands::Triage { crashes } => run_triage(&crashes),
        Commands::Update {
            verify_manifest,
            list_adapters,
        } => {
            if let Some(mpath) = verify_manifest {
                update::verify_manifest(&mpath).map(|_| ())
            } else if let Some(dir) = list_adapters {
                update::list_adapters(&dir).map(|_| ())
            } else {
                let code = update::run_update();
                if code == 0 {
                    Ok(())
                } else {
                    Err(io::Error::other(format!("update exited with code {code}")))
                }
            }
        }
        Commands::Repro {
            input,
            timeout_ms,
            mode,
            expect_crash,
        } => minimize::run_repro(&input, timeout_ms, mode.resolve(), expect_crash),
        Commands::Minimize {
            input,
            out,
            timeout_ms,
            mode,
            same_hash,
            max_iters,
        } => minimize::run_minimize(
            &input,
            &out,
            timeout_ms,
            mode.resolve(),
            same_hash,
            max_iters,
        ),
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
#[allow(clippy::too_many_arguments)]
fn run_warmup(
    seeds_dir: &Path,
    out_dir: &Path,
    crashes_dir: &Path,
    minutes: f64,
    seed: u64,
    timeout_ms: u32,
    max_pairs: usize,
    mode: CliEngineMode,
    dict_path: Option<&Path>,
) -> io::Result<()> {
    if !minutes.is_finite() || minutes <= 0.0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("--minutes must be a positive finite number, got {minutes}"),
        ));
    }

    fs::create_dir_all(out_dir)?;

    let dict = match dict_path {
        Some(path) => Some(TokenDictionary::from_file(path)?),
        None => None,
    };
    let mut corpus = Corpus::load_seeds(seeds_dir)?;
    let resolved_mode = mode.resolve();
    let _engine_session =
        EngineSession::init(timeout_ms, resolved_mode).map_err(io::Error::other)?;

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
            let crash_log = ffi::last_crash_log();
            let _ = triager.record_crash_with_details(
                crashes_dir,
                res.crash_hash,
                i32::from(res.crash_signal),
                initial_input,
                crash_log.as_deref(),
            )?;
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

        let candidate = mutator.mutate_with_dict(base_seed, splice_donor, dict.as_ref());
        let res = ffi::run_one(&candidate);
        total_execs += 1;

        if res.crashed != 0 {
            let crash_log = ffi::last_crash_log();
            let _ = triager.record_crash_with_details(
                crashes_dir,
                res.crash_hash,
                i32::from(res.crash_signal),
                &candidate,
                crash_log.as_deref(),
            )?;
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

/// Validates `--model` and runs the Brain 1 ONNX saliency + UCB1 Bandit fuzzing loop.
/// Windowed coverage-plateau detector for Brain 2 Strategist triggering.
#[derive(Debug, Clone, Copy)]
struct PlateauTracker {
    window_start: Instant,
    window_edges: u64,
    window: Duration,
    min_new_edges: u64,
}

impl PlateauTracker {
    fn new(now: Instant, window: Duration, min_new_edges: u64) -> Self {
        Self {
            window_start: now,
            window_edges: 0,
            window,
            min_new_edges: min_new_edges.max(1),
        }
    }

    fn record_edges(&mut self, new_edges: u32) {
        self.window_edges = self.window_edges.saturating_add(u64::from(new_edges));
    }

    fn reset(&mut self, now: Instant) {
        self.window_start = now;
        self.window_edges = 0;
    }

    fn check_window(&mut self, now: Instant) -> bool {
        if now.duration_since(self.window_start) < self.window {
            return false;
        }
        let is_plateau = self.window_edges < self.min_new_edges;
        self.reset(now);
        is_plateau
    }
}

fn run_fuzz(cfg: &FuzzConfig) -> io::Result<()> {
    if !cfg.model_path.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!(
                "ONNX model not found at `{}`. Run Phase 3 training first (e.g., `modal run --detach modal_jobs/train_reflex.py --target cjson` and download `models/cjson/reflex.onnx`).",
                cfg.model_path.display()
            ),
        ));
    }

    if cfg.target_name.trim().is_empty() || cfg.target_name.contains([',', '\n', '\r']) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "--target-name must be a non-empty string without commas or newlines, got `{}`",
                cfg.target_name
            ),
        ));
    }

    let mut dict = match cfg.dict_path.as_deref() {
        Some(path) => TokenDictionary::from_file(path)?,
        None => TokenDictionary::new(),
    };
    let mut strategist =
        StrategistBridge::new(cfg.strategist_dir.clone(), cfg.strategist_cmd.clone());
    let stall_threshold = Duration::from_secs(cfg.stall_sec.max(1));
    let mut corpus = Corpus::load_seeds(&cfg.seeds_dir)?;

    if let Some(bench_iters) = cfg.bench_saliency {
        let onnx = OnnxSaliencyHandle::load(&cfg.model_path).map_err(io::Error::other)?;
        return run_saliency_benchmark(&onnx, corpus.seeds(), bench_iters);
    }

    if !cfg.minutes.is_finite() || cfg.minutes <= 0.0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "--minutes must be a positive finite number, got {}",
                cfg.minutes
            ),
        ));
    }

    if !cfg.model_path.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("ONNX model not found at `{}`", cfg.model_path.display()),
        ));
    }

    let mut telemetry = match cfg.telemetry_csv.as_deref() {
        Some(path) => Some(TelemetryCsvWriter::create(path)?),
        None => None,
    };

    // Spawn the forkserver while strictly single-threaded (before ONNX Runtime & Ctrl+C thread).
    let resolved_mode = cfg.mode.resolve();
    let _engine_session =
        EngineSession::init(cfg.timeout_ms, resolved_mode).map_err(io::Error::other)?;

    let onnx = OnnxSaliencyHandle::load(&cfg.model_path).map_err(io::Error::other)?;

    let stop_flag = Arc::new(AtomicBool::new(false));
    let handler_flag = Arc::clone(&stop_flag);
    ctrlc::set_handler(move || {
        handler_flag.store(true, Ordering::SeqCst);
    })
    .map_err(|err| io::Error::other(format!("failed to install Ctrl+C handler: {err}")))?;

    let mut bandit = Ucb1Bandit::default();
    let mut mutator = HavocMutator::new(cfg.seed);
    let mut selector_rng = StdRng::seed_from_u64(cfg.seed ^ 0x9E37_79B9_7F4A_7C15);
    let mut triager = CrashTriager::new();

    let duration = Duration::from_secs_f64(cfg.minutes * 60.0);
    let start = Instant::now();
    let mut last_report = start;
    let mut plateau = PlateauTracker::new(start, stall_threshold, cfg.plateau_edges);

    let mut total_execs: u64 = 0;
    let mut total_edges: u64 = 0;
    let mut total_saliency_ms: f64 = 0.0;
    let mut saliency_calls: u64 = 0;
    let mut saliency_cache_hits: u64 = 0;
    let havoc_only = std::env::var("NEUROFUZZ_HAVOC_ONLY").as_deref() == Ok("1");

    // 1. Prime coverage with all starter seeds before bandit-scheduled mutation begins.
    let initial_seeds = corpus.seeds().to_vec();
    for initial_input in &initial_seeds {
        if stop_flag.load(Ordering::Relaxed) || start.elapsed() >= duration {
            break;
        }
        let res = ffi::run_one(initial_input);
        total_execs += 1;
        total_edges += u64::from(res.new_edge_count);
        if res.crashed != 0 {
            let crash_log = ffi::last_crash_log();
            let _ = triager.record_crash_with_details(
                &cfg.crashes_dir,
                res.crash_hash,
                i32::from(res.crash_signal),
                initial_input,
                crash_log.as_deref(),
            )?;
        }
    }

    // 2. Main cost-aware UCB1 Bandit loop scheduling batches of 32 Havoc vs. NeuralSaliency mutations.
    while !stop_flag.load(Ordering::Relaxed) && start.elapsed() < duration {
        let arm = if havoc_only {
            Arm::Havoc
        } else {
            bandit.select_arm()
        };
        let mut batch_new_edges: u32 = 0;
        let mut batch_cycles: u64 = 0;

        match arm {
            Arm::Havoc => {
                for _ in 0..BANDIT_BATCH_SIZE {
                    let corpus_len = corpus.len();
                    let base_idx = corpus.select_energy_weighted(&mut selector_rng);
                    let donor_idx = selector_rng.random_range(0..corpus_len);

                    let base_seed = corpus
                        .get(base_idx)
                        .expect("corpus is guaranteed non-empty after load_seeds");
                    let splice_donor = if corpus_len > 1 && donor_idx != base_idx {
                        corpus.get(donor_idx)
                    } else {
                        None
                    };

                    let candidate = mutator.mutate_with_dict(
                        base_seed,
                        splice_donor,
                        if dict.is_empty() { None } else { Some(&dict) },
                    );
                    corpus.record_fuzzed(base_idx);
                    let res = ffi::run_one(&candidate);
                    total_execs += 1;
                    batch_cycles = batch_cycles.saturating_add(res.exec_cycles);

                    if res.crashed != 0 {
                        let crash_log = ffi::last_crash_log();
                        let _ = triager.record_crash_with_details(
                            &cfg.crashes_dir,
                            res.crash_hash,
                            i32::from(res.crash_signal),
                            &candidate,
                            crash_log.as_deref(),
                        )?;
                    }
                    if res.new_edge_found != 0 {
                        batch_new_edges = batch_new_edges.saturating_add(res.new_edge_count);
                        total_edges += u64::from(res.new_edge_count);
                        if corpus.len() < cfg.max_corpus {
                            let _ = corpus.add_seed_with_meta(
                                candidate,
                                res.exec_cycles,
                                res.new_edge_count,
                            );
                        }
                    }
                }
            }
            Arm::NeuralSaliency => {
                let base_idx = corpus.select_energy_weighted(&mut selector_rng);
                let base_seed = corpus
                    .get(base_idx)
                    .expect("corpus is guaranteed non-empty after load_seeds")
                    .to_vec();
                corpus.record_fuzzed(base_idx);

                let directives = if let Some(&cached) = corpus.cached_saliency(base_idx) {
                    saliency_cache_hits += 1;
                    cached
                } else {
                    let infer_cycle_start = ffi::read_rdtscp();
                    let infer_start = Instant::now();
                    let computed = onnx.top32_saliency(&base_seed).map_err(io::Error::other)?;
                    total_saliency_ms += infer_start.elapsed().as_secs_f64() * 1000.0;
                    let infer_cycle_end = ffi::read_rdtscp();
                    batch_cycles = batch_cycles
                        .saturating_add(infer_cycle_end.saturating_sub(infer_cycle_start));
                    saliency_calls += 1;
                    corpus.set_cached_saliency(base_idx, computed);
                    computed
                };

                for _ in 0..BANDIT_BATCH_SIZE {
                    let candidate = mutator.mutate_with_saliency(&base_seed, &directives);
                    let res = ffi::run_one(&candidate);
                    total_execs += 1;
                    batch_cycles = batch_cycles.saturating_add(res.exec_cycles);

                    if res.crashed != 0 {
                        let crash_log = ffi::last_crash_log();
                        let _ = triager.record_crash_with_details(
                            &cfg.crashes_dir,
                            res.crash_hash,
                            i32::from(res.crash_signal),
                            &candidate,
                            crash_log.as_deref(),
                        )?;
                    }
                    if res.new_edge_found != 0 {
                        batch_new_edges = batch_new_edges.saturating_add(res.new_edge_count);
                        total_edges += u64::from(res.new_edge_count);
                        if corpus.len() < cfg.max_corpus {
                            let _ = corpus.add_seed_with_meta(
                                candidate,
                                res.exec_cycles,
                                res.new_edge_count,
                            );
                        }
                    }
                }
            }
        }

        bandit.update(arm, batch_new_edges, batch_cycles);
        plateau.record_edges(batch_new_edges);
        if strategist.is_in_flight() {
            match strategist.poll_completed(&mut corpus, &mut dict, cfg.max_corpus) {
                Ok(Some(report)) => {
                    if report.stats.seeds_added > 0 || report.stats.tokens_added > 0 {
                        println!(
                            "strategist async #{} completed in {:.1}s: injected seeds={} tokens={} (corpus={} dict={})",
                            report.trigger_id,
                            report.elapsed.as_secs_f64(),
                            report.stats.seeds_added,
                            report.stats.tokens_added,
                            corpus.len(),
                            dict.len()
                        );
                    }
                    plateau.reset(Instant::now());
                }
                Ok(None) => {}
                Err(err) => {
                    eprintln!("warning: async strategist worker failed: {err}");
                    plateau.reset(Instant::now());
                }
            }
        } else if strategist.is_enabled() && plateau.check_window(Instant::now()) {
            match strategist.poll_watch_dir(&mut corpus, &mut dict, cfg.max_corpus) {
                Ok(st) if st.seeds_added > 0 || st.tokens_added > 0 => {
                    println!(
                        "strategist watch_dir: injected seeds={} tokens={} (corpus={} dict={})",
                        st.seeds_added,
                        st.tokens_added,
                        corpus.len(),
                        dict.len()
                    );
                }
                Ok(_) => {}
                Err(err) => eprintln!("warning: strategist watch_dir poll failed: {err}"),
            }
            if strategist.has_cmd() && !strategist.is_in_flight() {
                match strategist.trigger_async(&cfg.target_name, total_execs, total_edges, &corpus)
                {
                    Ok(true) => {
                        println!(
                            "strategist trigger #{}: dispatched async worker (corpus={} edges={})",
                            strategist.trigger_count(),
                            corpus.len(),
                            total_edges
                        );
                    }
                    Ok(false) => {}
                    Err(err) => eprintln!("warning: strategist async dispatch failed: {err}"),
                }
            }
        }

        if last_report.elapsed() >= STATS_INTERVAL {
            let elapsed = start.elapsed();
            let avg_saliency_ms = if saliency_calls > 0 {
                total_saliency_ms / (saliency_calls as f64)
            } else {
                0.0
            };
            print_fuzz_stats(
                elapsed,
                total_execs,
                total_edges,
                bandit.pulls(Arm::Havoc),
                bandit.pulls(Arm::NeuralSaliency),
                avg_saliency_ms,
                triager.unique_count(),
            );
            if let Some(csv) = telemetry.as_mut() {
                csv.write_row(&TelemetryRow {
                    target: &cfg.target_name,
                    seed_id: cfg.seed,
                    elapsed_sec: elapsed.as_secs_f64(),
                    total_edges,
                    total_execs,
                    unique_crashes: triager.unique_count(),
                })?;
            }
            last_report = Instant::now();
        }
    }

    let final_elapsed = start.elapsed();
    let avg_saliency_ms = if saliency_calls > 0 {
        total_saliency_ms / (saliency_calls as f64)
    } else {
        0.0
    };
    let interrupted = stop_flag.load(Ordering::Relaxed);
    print_fuzz_stats(
        final_elapsed,
        total_execs,
        total_edges,
        bandit.pulls(Arm::Havoc),
        bandit.pulls(Arm::NeuralSaliency),
        avg_saliency_ms,
        triager.unique_count(),
    );
    if let Some(csv) = telemetry.as_mut() {
        csv.write_row(&TelemetryRow {
            target: &cfg.target_name,
            seed_id: cfg.seed,
            elapsed_sec: final_elapsed.as_secs_f64(),
            total_edges,
            total_execs,
            unique_crashes: triager.unique_count(),
        })?;
    }

    if interrupted {
        println!(
            "fuzz interrupted by Ctrl+C: total_execs={total_execs} corpus_seeds={} unique_crashes={}",
            corpus.len(),
            triager.unique_count()
        );
    } else {
        println!(
            "fuzz complete: total_execs={total_execs} corpus_seeds={} corpus_bytes={} unique_crashes={} saliency_calls={saliency_calls} saliency_cache_hits={saliency_cache_hits}",
            corpus.len(),
            corpus.total_bytes(),
            triager.unique_count()
        );
    }

    Ok(())
}

fn run_saliency_benchmark(
    onnx: &OnnxSaliencyHandle,
    seeds: &[Vec<u8>],
    iters: usize,
) -> io::Result<()> {
    if iters == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "--bench-saliency must be >= 1",
        ));
    }

    // Warm up the ONNX Runtime CPU arena before measuring steady-state latency.
    for i in 0..3 {
        let _ = onnx
            .top32_saliency(&seeds[i % seeds.len()])
            .map_err(io::Error::other)?;
    }

    let mut samples_ms = Vec::with_capacity(iters);
    for i in 0..iters {
        let seed = &seeds[i % seeds.len()];
        let t0 = Instant::now();
        let _ = onnx.top32_saliency(seed).map_err(io::Error::other)?;
        samples_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }

    let sum_ms: f64 = samples_ms.iter().sum();
    let avg_ms = sum_ms / (iters as f64);
    samples_ms.sort_by(|a, b| a.total_cmp(b));
    let min_ms = samples_ms[0];
    let p50_ms = samples_ms[iters / 2];
    let p95_ms = samples_ms[((iters * 95) / 100).min(iters - 1)];
    let max_ms = samples_ms[iters - 1];

    println!(
        "saliency_bench iters={iters} avg_saliency_ms={avg_ms:.3} p50_ms={p50_ms:.3} p95_ms={p95_ms:.3} min_ms={min_ms:.3} max_ms={max_ms:.3} gate_under_5ms={}",
        avg_ms < 5.0
    );
    Ok(())
}

fn print_fuzz_stats(
    elapsed: Duration,
    total_execs: u64,
    total_edges: u64,
    havoc_pulls: u64,
    neural_pulls: u64,
    avg_saliency_ms: f64,
    unique_crashes: usize,
) {
    let elapsed_sec = elapsed.as_secs_f64();
    let execs_per_sec = if elapsed_sec > 0.0 {
        (total_execs as f64) / elapsed_sec
    } else {
        0.0
    };
    println!(
        "elapsed_sec={elapsed_sec:.1} execs_per_sec={execs_per_sec:.1} total_edges={total_edges} havoc_pulls={havoc_pulls} neural_pulls={neural_pulls} avg_saliency_ms={avg_saliency_ms:.3} unique_crashes={unique_crashes}"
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
        if let Some(summary) = rec.sanitizer_summary.as_deref() {
            println!("  -> {summary}");
        }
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
    fn test_cli_parses_warmup_fuzz_triage_and_update() {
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

        let fuzz_default = Cli::try_parse_from([
            "neurofuzz",
            "fuzz",
            "--seeds",
            "../targets/cjson/seeds",
            "--model",
            "../models/cjson/reflex.onnx",
            "--crashes",
            "../crashes/cjson",
            "--minutes",
            "10",
            "--seed",
            "42",
        ])
        .unwrap();
        match fuzz_default.command {
            Commands::Fuzz {
                seed,
                max_corpus,
                telemetry_csv,
                target_name,
                bench_saliency,
                ..
            } => {
                assert_eq!(seed, 42);
                assert_eq!(max_corpus, DEFAULT_MAX_CORPUS_ENTRIES);
                assert!(telemetry_csv.is_none());
                assert_eq!(target_name, "cjson");
                assert!(bench_saliency.is_none());
            }
            _ => panic!("expected Commands::Fuzz"),
        }

        let fuzz_csv = Cli::try_parse_from([
            "neurofuzz",
            "fuzz",
            "--seeds",
            "../targets/zlib/seeds",
            "--model",
            "../models/zlib/reflex.onnx",
            "--crashes",
            "../crashes/zlib",
            "--minutes",
            "5",
            "--telemetry-csv",
            "/tmp/nf_zlib.csv",
            "--target-name",
            "zlib",
        ])
        .unwrap();
        match fuzz_csv.command {
            Commands::Fuzz {
                telemetry_csv,
                target_name,
                ..
            } => {
                assert_eq!(telemetry_csv, Some(PathBuf::from("/tmp/nf_zlib.csv")));
                assert_eq!(target_name, "zlib");
            }
            _ => panic!("expected Commands::Fuzz"),
        }

        let triage =
            Cli::try_parse_from(["neurofuzz", "triage", "--crashes", "/tmp/crashes"]).unwrap();
        assert!(matches!(triage.command, Commands::Triage { .. }));

        let update = Cli::try_parse_from(["neurofuzz", "update"]).unwrap();
        assert!(matches!(update.command, Commands::Update { .. }));
    }

    #[test]
    fn test_telemetry_csv_header_and_row_format() {
        assert_eq!(TELEMETRY_CSV_HEADER.split(',').count(), 7);
        assert_eq!(
            TELEMETRY_CSV_HEADER,
            "fuzzer_name,target,seed_id,elapsed_sec,total_edges,total_execs,unique_crashes"
        );

        let dir = unique_temp_dir("telemetry");
        let csv_path = dir.join("nested").join("nf_test.csv");

        {
            let mut writer = TelemetryCsvWriter::create(&csv_path).unwrap();
            writer
                .write_row(&TelemetryRow {
                    target: "cjson",
                    seed_id: 42,
                    elapsed_sec: 5.012,
                    total_edges: 148,
                    total_execs: 150_000,
                    unique_crashes: 0,
                })
                .unwrap();
            writer
                .write_row(&TelemetryRow {
                    target: "zlib",
                    seed_id: 7,
                    elapsed_sec: 10.5,
                    total_edges: 274,
                    total_execs: 320_000,
                    unique_crashes: 1,
                })
                .unwrap();
        }

        let content = fs::read_to_string(&csv_path).unwrap();
        let lines: Vec<&str> = content.lines().collect();
        assert_eq!(lines.len(), 3);
        assert_eq!(lines[0], TELEMETRY_CSV_HEADER);
        assert_eq!(lines[1], "neurofuzz,cjson,42,5.012,148,150000,0");
        assert_eq!(lines[2], "neurofuzz,zlib,7,10.500,274,320000,1");
        for line in &lines {
            assert_eq!(line.split(',').count(), 7);
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_fuzz_missing_model_returns_helpful_error() {
        let err = run_fuzz(&FuzzConfig {
            seeds_dir: PathBuf::from("../targets/cjson/seeds"),
            model_path: PathBuf::from("/nonexistent/models/cjson/reflex.onnx"),
            crashes_dir: PathBuf::from("/tmp/neurofuzz_missing_model_crashes"),
            minutes: 0.1,
            seed: 42,
            timeout_ms: DEFAULT_TIMEOUT_MS,
            max_corpus: DEFAULT_MAX_CORPUS_ENTRIES,
            telemetry_csv: None,
            target_name: "cjson".to_string(),
            bench_saliency: None,
            mode: CliEngineMode::Auto,
            dict_path: None,
            strategist_dir: None,
            strategist_cmd: None,
            stall_sec: 60,
            plateau_edges: DEFAULT_PLATEAU_EDGES,
        })
        .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::NotFound);
        assert!(err.to_string().contains("Phase 3"));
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

    #[test]
    fn test_plateau_tracker_triggers_on_low_growth_and_resets_on_progress() {
        let t0 = Instant::now();
        let mut tracker = PlateauTracker::new(t0, Duration::from_secs(10), 5);

        // Before window elapses: never triggers
        tracker.record_edges(2);
        assert!(!tracker.check_window(t0 + Duration::from_secs(5)));

        // Healthy edge growth (>= 5) suppresses trigger and starts fresh window
        tracker.record_edges(4);
        assert!(!tracker.check_window(t0 + Duration::from_secs(10)));

        // Low trickle (3 < 5) over next window triggers plateau
        tracker.record_edges(3);
        assert!(tracker.check_window(t0 + Duration::from_secs(20)));

        // Immediately after reset, does not re-trigger before next window expires
        assert!(!tracker.check_window(t0 + Duration::from_secs(25)));
    }
}
