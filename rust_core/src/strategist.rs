#![allow(dead_code)]

use std::collections::HashSet;
use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;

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

#[derive(Debug)]
pub struct StrategistBridge {
    watch_dir: Option<PathBuf>,
    cmd: Option<String>,
    seen_files: HashSet<PathBuf>,
    trigger_count: u64,
}

impl StrategistBridge {
    pub fn new(watch_dir: Option<PathBuf>, cmd: Option<String>) -> Self {
        Self {
            watch_dir,
            cmd,
            seen_files: HashSet::new(),
            trigger_count: 0,
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.watch_dir.is_some() || self.cmd.is_some()
    }

    pub fn trigger_count(&self) -> u64 {
        self.trigger_count
    }

    /// Invokes the offline Strategist command (if configured) and ingests any new seeds/tokens
    /// from both the command output and `watch_dir`.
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
            let work_dir = std::env::temp_dir().join(format!(
                "neurofuzz_strategist_{}_{}",
                std::process::id(),
                self.trigger_count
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

        if let Some(dir) = self.watch_dir.clone() {
            if dir.is_dir() {
                let added = self.ingest_watch_dir(&dir, corpus, dict, max_corpus)?;
                stats.seeds_added += added.seeds_added;
                stats.tokens_added += added.tokens_added;
            }
        }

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
}
