#![allow(dead_code)]

use std::fs;
use std::io;
use std::path::Path;

use crate::ffi::{self, EngineMode, EngineSession};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MinimizeOutcome {
    pub minimized: Vec<u8>,
    pub original_len: usize,
    pub minimized_len: usize,
    pub execs: usize,
}

/// Zeller's delta-debugging (`ddmin`) over raw bytes, preserving `predicate(&candidate) == true`.
pub fn minimize_bytes<F>(initial: &[u8], max_iters: usize, mut predicate: F) -> MinimizeOutcome
where
    F: FnMut(&[u8]) -> bool,
{
    let original_len = initial.len();
    let mut current = initial.to_vec();
    let mut execs: usize = 0;

    if current.len() <= 1 || max_iters == 0 {
        return MinimizeOutcome {
            minimized_len: current.len(),
            minimized: current,
            original_len,
            execs,
        };
    }

    let mut n: usize = 2;
    while current.len() > 1 && execs < max_iters {
        let len = current.len();
        let n_clamped = n.min(len);
        let chunk_size = len.div_ceil(n_clamped);
        let mut shrunk = false;

        // 1. Try keeping only a single chunk (fast exponential shrink on padded files).
        let mut start = 0;
        while start < len && execs < max_iters {
            let end = (start + chunk_size).min(len);
            if end - start < len {
                execs += 1;
                if predicate(&current[start..end]) {
                    current = current[start..end].to_vec();
                    n = 2;
                    shrunk = true;
                    break;
                }
            }
            start = end;
        }
        if shrunk {
            continue;
        }

        // 2. Try removing one chunk at a time (complement pass).
        if n_clamped > 2 {
            let mut start = 0;
            while start < len && execs < max_iters {
                let end = (start + chunk_size).min(len);
                let mut complement = Vec::with_capacity(len - (end - start));
                complement.extend_from_slice(&current[..start]);
                complement.extend_from_slice(&current[end..]);
                if !complement.is_empty() {
                    execs += 1;
                    if predicate(&complement) {
                        current = complement;
                        n = (n_clamped - 1).max(2);
                        shrunk = true;
                        break;
                    }
                }
                start = end;
            }
            if shrunk {
                continue;
            }
        }

        // 3. Increase granularity until single-byte resolution is exhausted.
        if n_clamped >= len {
            break;
        }
        n = (n_clamped * 2).min(len);
    }

    MinimizeOutcome {
        minimized_len: current.len(),
        minimized: current,
        original_len,
        execs,
    }
}

pub fn run_repro(
    input_path: &Path,
    timeout_ms: u32,
    mode: EngineMode,
    expect_crash: bool,
) -> io::Result<()> {
    let data = fs::read(input_path)?;
    let _session = EngineSession::init(timeout_ms, mode).map_err(io::Error::other)?;
    let res = ffi::run_one(&data);
    let log = ffi::last_crash_log();

    if res.crashed != 0 {
        println!(
            "REPRODUCED: input={} len={} signal={} hash={:016x} exec_cycles={}",
            input_path.display(),
            data.len(),
            res.crash_signal,
            res.crash_hash,
            res.exec_cycles
        );
        if let Some(ref text) = log {
            println!("--- sanitizer / crash log ---");
            print!("{text}");
            if !text.ends_with('\n') {
                println!();
            }
        }
        Ok(())
    } else {
        println!(
            "NO_CRASH: input={} len={} new_edges={} exec_cycles={}",
            input_path.display(),
            data.len(),
            res.new_edge_count,
            res.exec_cycles
        );
        if expect_crash {
            Err(io::Error::other(format!(
                "input `{}` did not reproduce a crash",
                input_path.display()
            )))
        } else {
            Ok(())
        }
    }
}

pub fn run_minimize(
    input_path: &Path,
    out_path: &Path,
    timeout_ms: u32,
    mode: EngineMode,
    same_hash: bool,
    max_iters: usize,
) -> io::Result<()> {
    let initial = fs::read(input_path)?;
    if initial.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("input file `{}` is empty", input_path.display()),
        ));
    }

    let _session = EngineSession::init(timeout_ms, mode).map_err(io::Error::other)?;
    let baseline = ffi::run_one(&initial);
    if baseline.crashed == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "baseline input `{}` did not crash; cannot minimize",
                input_path.display()
            ),
        ));
    }

    let target_signal = baseline.crash_signal;
    let target_hash = baseline.crash_hash;

    let outcome = minimize_bytes(&initial, max_iters, |cand| {
        let res = ffi::run_one(cand);
        res.crashed != 0
            && res.crash_signal == target_signal
            && (!same_hash || res.crash_hash == target_hash)
    });

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    fs::write(out_path, &outcome.minimized)?;

    let pct = if outcome.original_len > 0 {
        100.0 * (1.0 - (outcome.minimized_len as f64) / (outcome.original_len as f64))
    } else {
        0.0
    };
    println!(
        "minimized: {} -> {} bytes ({pct:.1}% reduction) in {} execs | signal={target_signal} hash={target_hash:016x} out={}",
        outcome.original_len,
        outcome.minimized_len,
        outcome.execs,
        out_path.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ddmin_shrinks_contiguous_trigger_to_exact_4_bytes() {
        let mut padded = vec![b'X'; 250];
        padded.extend_from_slice(b"OOB!");
        padded.extend_from_slice(&vec![b'Y'; 258]);

        let out = minimize_bytes(&padded, 2_000, |cand| cand.windows(4).any(|w| w == b"OOB!"));
        assert_eq!(out.minimized, b"OOB!");
        assert_eq!(out.minimized_len, 4);
        assert!(
            out.execs < 100,
            "expected fast shrink, took {} execs",
            out.execs
        );
    }

    #[test]
    fn test_ddmin_preserves_disjoint_required_bytes() {
        // Requires both '[' before ']' AND '9' somewhere in the buffer.
        let input = b"aaa[bbbbbbbb9ccccccc]ddddddd";
        let out = minimize_bytes(input, 2_000, |cand| {
            let open = cand.iter().position(|&b| b == b'[');
            let close = cand.iter().rposition(|&b| b == b']');
            let nine = cand.contains(&b'9');
            matches!((open, close), (Some(o), Some(c)) if o < c && nine)
        });
        assert_eq!(out.minimized, b"[9]");
    }
}
