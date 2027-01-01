//! Offline-first Brain 2 (Strategist) adapter manifest verification and management.
//!
//! Security policy:
//! - Runs 100% offline by default with zero outbound network calls.
//! - Verifies SHA-256 checksums of local Brain 2 LoRA/GGUF bundles against `manifest.json`.

use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::Path;

use serde::Deserialize;
use sha2::{Digest, Sha256};

#[derive(Debug, Deserialize)]
pub struct AdapterArtifact {
    pub filename: String,
    pub bytes: u64,
    pub sha256: String,
}

#[derive(Debug, Deserialize)]
pub struct AdapterManifest {
    pub schema_version: u32,
    pub target: String,
    pub version: String,
    pub base_model: String,
    pub created_utc: String,
    pub artifacts: Vec<AdapterArtifact>,
}

/// Returns the offline-safe status notice displayed by `neurofuzz update`.
pub fn offline_notice() -> &'static str {
    concat!(
        "NeuroFuzz v2.0 runs 100% offline by default (zero network calls or telemetry).\n",
        "Brain 1 (The Reflex) trains and updates locally per target binary from warm-up data.\n",
        "Manual, versioned Brain 2 LoRA adapter verification is available via `--verify-manifest` and `--list-adapters` (remote downloads reserved).\n",
        "No network request was made."
    )
}

/// Executes the offline-safe default `update` subcommand and returns exit code `0`.
pub fn run_update() -> i32 {
    println!("{}", offline_notice());
    0
}

pub fn verify_manifest(manifest_path: &Path) -> io::Result<AdapterManifest> {
    let raw = fs::read_to_string(manifest_path)?;
    let manifest: AdapterManifest = serde_json::from_str(&raw).map_err(|err| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "invalid adapter manifest `{}`: {err}",
                manifest_path.display()
            ),
        )
    })?;

    if manifest.schema_version != 1 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "unsupported adapter manifest schema_version {}",
                manifest.schema_version
            ),
        ));
    }

    let base_dir = manifest_path.parent().unwrap_or_else(|| Path::new("."));
    for art in &manifest.artifacts {
        let candidates = [
            base_dir.join(&art.filename),
            base_dir.join("adapter").join(&art.filename),
        ];
        let file_path = candidates.iter().find(|p| p.is_file()).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::NotFound,
                format!(
                    "manifest artifact `{}` not found near {}",
                    art.filename,
                    manifest_path.display()
                ),
            )
        })?;

        let data = fs::read(file_path)?;
        if data.len() as u64 != art.bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "size mismatch for `{}`: expected {} bytes, got {}",
                    art.filename,
                    art.bytes,
                    data.len()
                ),
            ));
        }
        let actual_sha = sha256_hex(&data);
        if actual_sha != art.sha256.to_ascii_lowercase() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "SHA-256 mismatch for `{}`: expected {}, got {actual_sha}",
                    art.filename, art.sha256
                ),
            ));
        }
    }

    println!(
        "VERIFIED Brain 2 adapter: target={} version={} base_model={} created={} artifacts={}",
        manifest.target,
        manifest.version,
        manifest.base_model,
        manifest.created_utc,
        manifest.artifacts.len()
    );
    Ok(manifest)
}

pub fn list_adapters(root_dir: &Path) -> io::Result<usize> {
    if !root_dir.is_dir() {
        println!("No adapter directory found at {}", root_dir.display());
        return Ok(0);
    }

    let mut manifests = Vec::new();
    collect_manifests(root_dir, &mut manifests)?;
    manifests.sort();

    if manifests.is_empty() {
        println!(
            "No Brain 2 adapter manifests found under {}",
            root_dir.display()
        );
        return Ok(0);
    }

    for path in &manifests {
        match verify_manifest(path) {
            Ok(_) => {}
            Err(err) => println!("INVALID {}: {err}", path.display()),
        }
    }
    Ok(manifests.len())
}

fn collect_manifests(dir: &Path, out: &mut Vec<std::path::PathBuf>) -> io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_dir() {
            collect_manifests(&path, out)?;
        } else if path.file_name().and_then(|n| n.to_str()) == Some("manifest.json") {
            out.push(path);
        }
    }
    Ok(())
}

fn sha256_hex(data: &[u8]) -> String {
    let digest = Sha256::digest(data);
    let mut hex = String::with_capacity(digest.len() * 2);
    for byte in digest {
        let _ = write!(&mut hex, "{byte:02x}");
    }
    hex
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn test_update_stub_is_offline_and_succeeds() {
        let msg = offline_notice();
        assert!(msg.contains("100% offline"));
        assert!(msg.contains("v2.0"));
        assert_eq!(run_update(), 0);
    }

    #[test]
    fn test_verify_manifest_valid_and_tampered() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("nf_update_test_{}_{nanos}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();

        let payload = b"{\"r\":16}\n";
        let cfg_path = dir.join("adapter_config.json");
        fs::write(&cfg_path, payload).unwrap();

        let manifest = format!(
            r#"{{
  "schema_version": 1,
  "target": "cjson",
  "version": "v2.0.0",
  "base_model": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
  "created_utc": "2027-01-01T00:00:00Z",
  "artifacts": [
    {{"filename": "adapter_config.json", "bytes": {}, "sha256": "{}"}}
  ]
}}"#,
            payload.len(),
            sha256_hex(payload)
        );
        let mpath = dir.join("manifest.json");
        fs::write(&mpath, manifest).unwrap();

        assert!(verify_manifest(&mpath).is_ok());

        // Tamper with artifact -> must reject
        fs::write(&cfg_path, b"{\"r\":99}\n").unwrap();
        assert!(verify_manifest(&mpath).is_err());

        let _ = fs::remove_dir_all(&dir);
    }
}
