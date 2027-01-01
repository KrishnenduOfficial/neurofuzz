#![allow(dead_code)]

use std::collections::HashSet;
use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CrashRecord {
    pub hash: String,
    pub input_sha256: String,
    pub signal: i32,
    pub input_len: usize,
    pub timestamp_utc: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sanitizer_summary: Option<String>,
}

#[derive(Debug, Default)]
pub struct CrashTriager {
    seen_hashes: HashSet<u64>,
}

impl CrashTriager {
    pub fn new() -> Self {
        Self {
            seen_hashes: HashSet::new(),
        }
    }

    pub fn unique_count(&self) -> usize {
        self.seen_hashes.len()
    }

    /// Records a crash input and metadata JSON inside `out_dir` if `crash_hash` is unseen.
    /// Returns `Ok(true)` only for newly discovered unique crashes; never overwrites existing files.
    pub fn record_crash(
        &mut self,
        out_dir: &Path,
        crash_hash: u64,
        input: &[u8],
    ) -> io::Result<bool> {
        self.record_crash_with_signal(out_dir, crash_hash, 0, input)
    }

    pub fn record_crash_with_signal(
        &mut self,
        out_dir: &Path,
        crash_hash: u64,
        signal: i32,
        input: &[u8],
    ) -> io::Result<bool> {
        self.record_crash_with_details(out_dir, crash_hash, signal, input, None)
    }

    pub fn record_crash_with_details(
        &mut self,
        out_dir: &Path,
        crash_hash: u64,
        signal: i32,
        input: &[u8],
        crash_log: Option<&str>,
    ) -> io::Result<bool> {
        if !self.seen_hashes.insert(crash_hash) {
            return Ok(false);
        }

        fs::create_dir_all(out_dir)?;

        let hash_hex = format!("{crash_hash:016x}");
        let bin_path = out_dir.join(format!("{hash_hex}.bin"));
        let json_path = out_dir.join(format!("{hash_hex}.json"));
        let log_path = out_dir.join(format!("{hash_hex}.log"));

        if bin_path.exists() || json_path.exists() {
            return Ok(false);
        }

        let sanitizer_summary = crash_log.and_then(extract_sanitizer_summary);
        let record = CrashRecord {
            hash: hash_hex,
            input_sha256: sha256_hex(input),
            signal,
            input_len: input.len(),
            timestamp_utc: utc_iso8601_now(),
            sanitizer_summary,
        };

        let json = serde_json::to_string_pretty(&record)
            .map_err(|err| io::Error::other(format!("failed to serialize crash record: {err}")))?;

        fs::write(&bin_path, input)?;
        fs::write(&json_path, json)?;
        if let Some(log) = crash_log {
            if !log.trim().is_empty() {
                fs::write(&log_path, log)?;
            }
        }

        Ok(true)
    }
}

fn extract_sanitizer_summary(log: &str) -> Option<String> {
    for line in log.lines() {
        let trimmed = line.trim();
        if trimmed.contains("SUMMARY:")
            || trimmed.contains("ERROR: AddressSanitizer:")
            || trimmed.contains("runtime error:")
        {
            return Some(trimmed.chars().take(180).collect());
        }
    }
    log.lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .map(|l| l.chars().take(180).collect())
}

fn sha256_hex(data: &[u8]) -> String {
    let digest = Sha256::digest(data);
    let mut hex = String::with_capacity(digest.len() * 2);
    for byte in digest {
        let _ = write!(&mut hex, "{byte:02x}");
    }
    hex
}

fn utc_iso8601_now() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();

    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = rem / 3_600;
    let minute = (rem % 3_600) / 60;
    let second = rem % 60;

    let (year, month, day) = civil_from_days(days);
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z")
}

/// Converts days since 1970-01-01 to proleptic Gregorian `(year, month, day)`.
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);
    (year, m as u32, d as u32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn unique_temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "neurofuzz_triage_{label}_{}_{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn test_record_crash_deduplicates_and_preserves_existing_file() {
        let dir = unique_temp_dir("dedup");
        let mut triager = CrashTriager::new();

        let hash = 0xDEAD_BEEF_CAFE_BABEu64;
        let first_input = b"crash_payload_1";
        let second_input = b"crash_payload_2_should_not_overwrite";

        assert!(triager.record_crash(&dir, hash, first_input).unwrap());
        assert!(!triager.record_crash(&dir, hash, second_input).unwrap());
        assert_eq!(triager.unique_count(), 1);

        let bin_path = dir.join(format!("{hash:016x}.bin"));
        let json_path = dir.join(format!("{hash:016x}.json"));

        assert_eq!(fs::read(&bin_path).unwrap(), first_input);

        let parsed: CrashRecord =
            serde_json::from_str(&fs::read_to_string(&json_path).unwrap()).unwrap();
        assert_eq!(parsed.hash, format!("{hash:016x}"));
        assert_eq!(parsed.input_len, first_input.len());
        assert_eq!(parsed.input_sha256.len(), 64);
        assert!(parsed.timestamp_utc.ends_with('Z'));

        let _ = fs::remove_dir_all(&dir);
    }
}
