//! End-to-end CLI integration tests for the compiled `neurofuzz` binary (`P6-T1`).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// RAII temporary directory ensuring parallel integration tests never collide and always clean up.
struct TempTestDir {
    path: PathBuf,
}

impl TempTestDir {
    fn new(label: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock before UNIX_EPOCH")
            .as_nanos();
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "neurofuzz_it_{label}_{}_{nanos}_{seq}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("failed to create temp test directory");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempTestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn neurofuzz_bin() -> &'static str {
    env!("CARGO_BIN_EXE_neurofuzz")
}

fn cjson_seeds_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("targets")
        .join("cjson")
        .join("seeds")
}

#[test]
fn test_cli_update_offline() {
    let output = Command::new(neurofuzz_bin())
        .arg("update")
        .output()
        .expect("failed to execute `neurofuzz update`");

    assert!(
        output.status.success(),
        "`neurofuzz update` failed with status {:?}, stderr={}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );

    let stdout = String::from_utf8_lossy(&output.stdout);
    let lower = stdout.to_ascii_lowercase();
    assert!(
        lower.contains("offline"),
        "expected offline notice in stdout, got: {stdout}"
    );
    assert!(
        lower.contains("v2.0") && lower.contains("reserved"),
        "expected v2.0 reserved adapter notice in stdout, got: {stdout}"
    );
}

#[test]
fn test_cli_warmup_produces_pairs() {
    let tmp = TempTestDir::new("warmup");
    let out_dir = tmp.path().join("warmup_out");

    let output = Command::new(neurofuzz_bin())
        .args([
            "warmup",
            "--seeds",
            cjson_seeds_dir().to_str().unwrap(),
            "--out",
            out_dir.to_str().unwrap(),
            "--minutes",
            "0.05",
            "--seed",
            "42",
        ])
        .output()
        .expect("failed to execute `neurofuzz warmup`");

    assert!(
        output.status.success(),
        "`neurofuzz warmup` failed with status {:?}
stdout: {}
stderr: {}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    let mut input_count = 0usize;
    let mut exact_bitmap_count = 0usize;

    for entry in fs::read_dir(&out_dir).expect("failed to read warmup output directory") {
        let entry = entry.expect("failed to read dir entry");
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str.starts_with("input_") && name_str.ends_with(".bin") {
            input_count += 1;
        } else if name_str.starts_with("bitmap_") && name_str.ends_with(".bin") {
            let len = entry.metadata().expect("failed to stat bitmap file").len();
            assert_eq!(
                len, 65_536,
                "expected exact 65536-byte bitmap for {name_str}, got {len}"
            );
            exact_bitmap_count += 1;
        }
    }

    assert!(
        input_count >= 1,
        "expected at least 1 input_*.bin file in {}",
        out_dir.display()
    );
    assert!(
        exact_bitmap_count >= 1,
        "expected at least 1 exact 65536-byte bitmap_*.bin file in {}",
        out_dir.display()
    );
}

#[test]
fn test_cli_triage_reads_crash_json() {
    let tmp = TempTestDir::new("triage");
    let crashes_dir = tmp.path().join("crashes");
    fs::create_dir_all(&crashes_dir).expect("failed to create crashes dir");

    let synthetic_json = r#"{
  "hash": "deadbeef",
  "signal": 11,
  "input_len": 12,
  "timestamp_utc": "2026-12-31T00:00:00Z",
  "input_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
}"#;
    fs::write(crashes_dir.join("deadbeef.json"), synthetic_json)
        .expect("failed to write synthetic crash json");

    let output = Command::new(neurofuzz_bin())
        .args(["triage", "--crashes", crashes_dir.to_str().unwrap()])
        .output()
        .expect("failed to execute `neurofuzz triage`");

    assert!(
        output.status.success(),
        "`neurofuzz triage` failed with status {:?}, stderr={}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );

    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains("deadbeef"),
        "expected `deadbeef` in triage stdout, got: {stdout}"
    );
}

#[test]
fn test_cli_fuzz_missing_model_errors_cleanly() {
    let tmp = TempTestDir::new("fuzz_missing_model");
    let crashes_dir = tmp.path().join("crashes");
    let missing_model = tmp.path().join("nonexistent.onnx");

    let output = Command::new(neurofuzz_bin())
        .args([
            "fuzz",
            "--seeds",
            cjson_seeds_dir().to_str().unwrap(),
            "--model",
            missing_model.to_str().unwrap(),
            "--crashes",
            crashes_dir.to_str().unwrap(),
            "--minutes",
            "0.05",
            "--seed",
            "42",
        ])
        .output()
        .expect("failed to execute `neurofuzz fuzz`");

    assert!(
        !output.status.success(),
        "expected non-zero exit code when --model is missing"
    );

    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("ONNX model not found") || stderr.contains("error:"),
        "expected clear missing-model error on stderr, got: {stderr}"
    );
    assert!(
        !stderr.contains("panicked at"),
        "expected clean error exit without Rust panic backtrace, got: {stderr}"
    );
}
