#![allow(dead_code)]

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use crate::ffi::{NfSaliencyDirective, BITMAP_SIZE, TOP_K_SALIENCY};
use rand::rngs::StdRng;
use rand::RngExt;

pub const MAX_SEED_BYTES: usize = 10_240;
pub const DEFAULT_MAX_RAM_BYTES: usize = 64 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct Corpus {
    seeds: Vec<Vec<u8>>,
    saliency_cache: Vec<Option<[NfSaliencyDirective; TOP_K_SALIENCY]>>,
    exec_cycles: Vec<u64>,
    discovery_edges: Vec<u32>,
    fuzz_count: Vec<u64>,
    total_bytes: usize,
    max_ram_bytes: usize,
}

impl Corpus {
    pub fn with_max_ram_bytes(max_ram_bytes: usize) -> Self {
        Self {
            seeds: Vec::new(),
            saliency_cache: Vec::new(),
            exec_cycles: Vec::new(),
            discovery_edges: Vec::new(),
            fuzz_count: Vec::new(),
            total_bytes: 0,
            max_ram_bytes,
        }
    }

    /// Loads all non-hidden, non-empty seed files from `dir` in deterministic filename order.
    /// Each seed is capped at `MAX_SEED_BYTES` (10 KB) and bounded by `DEFAULT_MAX_RAM_BYTES`.
    pub fn load_seeds(dir: &Path) -> io::Result<Self> {
        Self::load_seeds_with_budget(dir, DEFAULT_MAX_RAM_BYTES)
    }

    pub fn load_seeds_with_budget(dir: &Path, max_ram_bytes: usize) -> io::Result<Self> {
        let mut paths: Vec<PathBuf> = Vec::new();
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                if name.starts_with('.') {
                    continue;
                }
            }
            paths.push(path);
        }

        paths.sort();

        let mut corpus = Self::with_max_ram_bytes(max_ram_bytes);
        for path in paths {
            let mut bytes = fs::read(&path)?;
            if bytes.is_empty() {
                continue;
            }
            if bytes.len() > MAX_SEED_BYTES {
                bytes.truncate(MAX_SEED_BYTES);
            }
            let _ = corpus.add_seed(bytes);
        }

        if corpus.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("no non-empty seed files found in {}", dir.display()),
            ));
        }

        Ok(corpus)
    }

    pub fn add_seed(&mut self, data: Vec<u8>) -> bool {
        self.add_seed_with_meta(data, 10_000, 1)
    }

    pub fn add_seed_with_meta(
        &mut self,
        mut data: Vec<u8>,
        exec_cycles: u64,
        discovery_edges: u32,
    ) -> bool {
        if data.is_empty() {
            return false;
        }
        if data.len() > MAX_SEED_BYTES {
            data.truncate(MAX_SEED_BYTES);
        }
        if self.total_bytes.saturating_add(data.len()) > self.max_ram_bytes {
            return false;
        }
        self.total_bytes += data.len();
        self.seeds.push(data);
        self.saliency_cache.push(None);
        self.exec_cycles.push(exec_cycles.max(1));
        self.discovery_edges.push(discovery_edges.max(1));
        self.fuzz_count.push(0);
        true
    }

    pub fn cached_saliency(&self, idx: usize) -> Option<&[NfSaliencyDirective; TOP_K_SALIENCY]> {
        self.saliency_cache.get(idx).and_then(|opt| opt.as_ref())
    }

    pub fn set_cached_saliency(
        &mut self,
        idx: usize,
        directives: [NfSaliencyDirective; TOP_K_SALIENCY],
    ) {
        if let Some(slot) = self.saliency_cache.get_mut(idx) {
            *slot = Some(directives);
        }
    }

    pub fn record_fuzzed(&mut self, idx: usize) {
        if let Some(cnt) = self.fuzz_count.get_mut(idx) {
            *cnt = cnt.saturating_add(1);
        }
    }

    fn seed_energy(&self, idx: usize) -> f64 {
        let len = self.seeds[idx].len().max(16) as f64;
        let cycles = self.exec_cycles[idx].max(1_000) as f64;
        let edges = f64::from(self.discovery_edges[idx].max(1));
        let fuzzed = self.fuzz_count[idx] as f64;

        let edge_bonus = 1.0 + edges.ln_1p();
        let size_factor = 1.0 / len.ln();
        let speed_factor = 1.0 / (1.0 + cycles / 200_000.0);
        let freshness = 1.0 / (1.0 + fuzzed.sqrt());
        edge_bonus * size_factor * speed_factor * freshness
    }

    /// O(1) 4-way energy tournament selection favoring compact, fast, newly discovered seeds,
    /// with 15% uniform exploration so older seeds never starve.
    pub fn select_energy_weighted(&self, rng: &mut StdRng) -> usize {
        let n = self.seeds.len();
        debug_assert!(n > 0);
        if n <= 1 {
            return 0;
        }
        if rng.random_range(0u8..20u8) < 3 {
            return rng.random_range(0..n);
        }

        let mut best_idx = rng.random_range(0..n);
        let mut best_score = self.seed_energy(best_idx);
        let k = n.min(4);
        for _ in 1..k {
            let cand = rng.random_range(0..n);
            let score = self.seed_energy(cand);
            if score > best_score {
                best_score = score;
                best_idx = cand;
            }
        }
        best_idx
    }

    pub fn len(&self) -> usize {
        self.seeds.len()
    }

    pub fn is_empty(&self) -> bool {
        self.seeds.is_empty()
    }

    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    pub fn get(&self, idx: usize) -> Option<&[u8]> {
        self.seeds.get(idx).map(Vec::as_slice)
    }

    pub fn seeds(&self) -> &[Vec<u8>] {
        &self.seeds
    }

    /// Writes `input_{id:06}.bin` and exact 65,536-byte `bitmap_{id:06}.bin` into `out_dir`.
    pub fn save_warmup_pair(
        out_dir: &Path,
        id: usize,
        input: &[u8],
        bitmap: &[u8; BITMAP_SIZE],
    ) -> io::Result<()> {
        fs::create_dir_all(out_dir)?;
        let capped_len = input.len().min(MAX_SEED_BYTES);
        let input_path = out_dir.join(format!("input_{id:06}.bin"));
        let bitmap_path = out_dir.join(format!("bitmap_{id:06}.bin"));

        fs::write(&input_path, &input[..capped_len])?;
        fs::write(&bitmap_path, bitmap)?;
        Ok(())
    }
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
            "neurofuzz_corpus_{label}_{}_{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn test_load_seeds_empty_dir_returns_error() {
        let dir = unique_temp_dir("empty");
        fs::write(dir.join(".gitkeep"), b"").unwrap();

        let err = Corpus::load_seeds(&dir).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_load_seeds_caps_size_and_respects_ram_budget() {
        let dir = unique_temp_dir("budget");
        fs::write(dir.join("seed_a.bin"), vec![b'A'; MAX_SEED_BYTES + 500]).unwrap();
        fs::write(dir.join("seed_b.bin"), b"{\"b\": 2}").unwrap();

        let corpus = Corpus::load_seeds_with_budget(&dir, MAX_SEED_BYTES).unwrap();
        assert_eq!(corpus.len(), 1);
        assert_eq!(corpus.get(0).unwrap().len(), MAX_SEED_BYTES);
        assert_eq!(corpus.total_bytes(), MAX_SEED_BYTES);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_save_warmup_pair_writes_exact_65536_byte_bitmap() {
        let dir = unique_temp_dir("warmup_pair");
        let input = br#"{"a": 1}"#;
        let mut bitmap = [0u8; BITMAP_SIZE];
        bitmap[0] = 1;
        bitmap[65_535] = 42;

        Corpus::save_warmup_pair(&dir, 7, input, &bitmap).unwrap();

        let saved_input = fs::read(dir.join("input_000007.bin")).unwrap();
        let saved_bitmap = fs::read(dir.join("bitmap_000007.bin")).unwrap();

        assert_eq!(saved_input, input);
        assert_eq!(saved_bitmap.len(), BITMAP_SIZE);
        assert_eq!(saved_bitmap[0], 1);
        assert_eq!(saved_bitmap[65_535], 42);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_saliency_cache_roundtrip() {
        let mut corpus = Corpus::with_max_ram_bytes(DEFAULT_MAX_RAM_BYTES);
        assert!(corpus.add_seed(br#"{"a":1}"#.to_vec()));
        assert!(corpus.cached_saliency(0).is_none());

        let mut dirs = [NfSaliencyDirective::default(); TOP_K_SALIENCY];
        dirs[0] = NfSaliencyDirective {
            byte_offset: 2,
            direction: 1,
            reserved: 0,
        };
        corpus.set_cached_saliency(0, dirs);

        let got = corpus
            .cached_saliency(0)
            .expect("cached saliency must exist");
        assert_eq!(got[0].byte_offset, 2);
        assert_eq!(got[0].direction, 1);
    }

    #[test]
    fn test_energy_weighted_prefers_fast_fresh_compact_seed() {
        use rand::SeedableRng;

        let mut corpus = Corpus::with_max_ram_bytes(DEFAULT_MAX_RAM_BYTES);
        assert!(corpus.add_seed_with_meta(vec![b'A'; 4096], 5_000_000, 1));
        for _ in 0..500 {
            corpus.record_fuzzed(0);
        }
        assert!(corpus.add_seed_with_meta(br#"{"x":1}"#.to_vec(), 5_000, 8));

        let mut rng = StdRng::seed_from_u64(42);
        let mut fresh_picks = 0usize;
        for _ in 0..200 {
            if corpus.select_energy_weighted(&mut rng) == 1 {
                fresh_picks += 1;
            }
        }
        assert!(
            fresh_picks > 140,
            "expected fast/fresh compact seed to dominate selection, got {fresh_picks}/200"
        );
    }
}
