#![allow(dead_code)]

use crate::ffi::{NfSaliencyDirective, TOP_K_SALIENCY};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

pub const MIN_MUTATED_LEN: usize = 1;
pub const MAX_MUTATED_LEN: usize = 10_240;

const INTERESTING_BYTES: [u8; 4] = [0x00, 0xFF, 0x7F, 0x80];

#[derive(Debug)]
pub struct HavocMutator {
    rng: StdRng,
}

impl HavocMutator {
    pub fn new(seed: u64) -> Self {
        Self {
            rng: StdRng::seed_from_u64(seed),
        }
    }

    /// Applies stacked Havoc mutations while strictly enforcing `1 <= len <= 10_240`.
    pub fn mutate(&mut self, input: &[u8], splice_donor: Option<&[u8]>) -> Vec<u8> {
        let mut buf = if input.is_empty() {
            vec![self.rng.random::<u8>()]
        } else {
            let cap = input.len().min(MAX_MUTATED_LEN);
            input[..cap].to_vec()
        };

        let num_ops = self.rng.random_range(1u8..=8u8);
        for _ in 0..num_ops {
            let op = self.rng.random_range(0u8..7u8);
            match op {
                0 => self.bit_flip(&mut buf),
                1 => self.byte_flip(&mut buf),
                2 => self.interesting_byte(&mut buf),
                3 => self.byte_arith(&mut buf),
                4 => self.insert_byte(&mut buf),
                5 => self.delete_byte(&mut buf),
                _ => self.chunk_splice(&mut buf, splice_donor),
            }
        }

        if buf.is_empty() {
            buf.push(self.rng.random::<u8>());
        } else if buf.len() > MAX_MUTATED_LEN {
            buf.truncate(MAX_MUTATED_LEN);
        }

        buf
    }

    /// Mutates a random subset (`1..=8`) of top-32 gradient-sensitive byte offsets in their
    /// directive sign directions while enforcing `1 <= len <= 10_240`.
    ///
    /// If every directive offset exceeds `seed.len()`, falls back to mutating 1 random byte
    /// within `0..out.len()` so the mutation is never a wasted no-op.
    pub fn mutate_with_saliency(
        &mut self,
        seed: &[u8],
        directives: &[NfSaliencyDirective; TOP_K_SALIENCY],
    ) -> Vec<u8> {
        let mut out = if seed.is_empty() {
            vec![self.rng.random::<u8>()]
        } else {
            let cap = seed.len().min(MAX_MUTATED_LEN);
            seed[..cap].to_vec()
        };

        // Collect unique in-bounds directives, preserving priority order from `directives`.
        let mut valid: Vec<NfSaliencyDirective> = Vec::with_capacity(TOP_K_SALIENCY);
        for &directive in directives {
            let idx = directive.byte_offset as usize;
            if idx < out.len() && !valid.iter().any(|d| d.byte_offset == directive.byte_offset) {
                valid.push(directive);
            }
        }

        if valid.is_empty() {
            // Fallback when all 32 offsets exceed `out.len()` (e.g. a very short seed).
            let idx = self.rng.random_range(0..out.len());
            let step = self.rng.random_range(1u8..=32u8);
            if self.rng.random::<bool>() {
                out[idx] = out[idx].wrapping_add(step);
            } else {
                out[idx] = out[idx].wrapping_sub(step);
            }
            return out;
        }

        let max_picks = valid.len().min(8);
        let num_picks = self.rng.random_range(1..=max_picks);

        // Partial Fisher-Yates shuffle to select `num_picks` distinct in-bounds directives.
        for i in 0..num_picks {
            let j = self.rng.random_range(i..valid.len());
            valid.swap(i, j);
            let directive = valid[i];
            let idx = directive.byte_offset as usize;
            let step = self.rng.random_range(1u8..=32u8);
            if directive.direction > 0 {
                out[idx] = out[idx].wrapping_add(step);
            } else if directive.direction < 0 {
                out[idx] = out[idx].wrapping_sub(step);
            } else if self.rng.random::<bool>() {
                out[idx] = out[idx].wrapping_add(step);
            } else {
                out[idx] = out[idx].wrapping_sub(step);
            }
        }

        out
    }

    fn bit_flip(&mut self, buf: &mut [u8]) {
        let idx = self.rng.random_range(0..buf.len());
        let bit = self.rng.random_range(0u8..8u8);
        buf[idx] ^= 1u8 << bit;
    }

    fn byte_flip(&mut self, buf: &mut [u8]) {
        let idx = self.rng.random_range(0..buf.len());
        buf[idx] = !buf[idx];
    }

    fn interesting_byte(&mut self, buf: &mut [u8]) {
        let idx = self.rng.random_range(0..buf.len());
        let choice = self.rng.random_range(0..INTERESTING_BYTES.len());
        buf[idx] = INTERESTING_BYTES[choice];
    }

    fn byte_arith(&mut self, buf: &mut [u8]) {
        let idx = self.rng.random_range(0..buf.len());
        let delta = self.rng.random_range(1u8..=35u8);
        if self.rng.random::<bool>() {
            buf[idx] = buf[idx].wrapping_add(delta);
        } else {
            buf[idx] = buf[idx].wrapping_sub(delta);
        }
    }

    fn insert_byte(&mut self, buf: &mut Vec<u8>) {
        if buf.len() >= MAX_MUTATED_LEN {
            return;
        }
        let idx = self.rng.random_range(0..=buf.len());
        let val = self.rng.random::<u8>();
        buf.insert(idx, val);
    }

    fn delete_byte(&mut self, buf: &mut Vec<u8>) {
        if buf.len() <= MIN_MUTATED_LEN {
            return;
        }
        let idx = self.rng.random_range(0..buf.len());
        buf.remove(idx);
    }

    fn chunk_splice(&mut self, buf: &mut Vec<u8>, donor: Option<&[u8]>) {
        let src: Vec<u8> = match donor {
            Some(other) if !other.is_empty() => other.to_vec(),
            _ => buf.clone(),
        };

        let max_chunk = src.len().min(64);
        let chunk_len = self.rng.random_range(1..=max_chunk);
        let src_start = self.rng.random_range(0..=(src.len() - chunk_len));
        let chunk = &src[src_start..src_start + chunk_len];

        let split_at = self.rng.random_range(0..=buf.len());
        let mut spliced = Vec::with_capacity((split_at + chunk.len()).min(MAX_MUTATED_LEN));
        spliced.extend_from_slice(&buf[..split_at]);

        let remaining = MAX_MUTATED_LEN.saturating_sub(spliced.len());
        if remaining > 0 {
            let take = chunk.len().min(remaining);
            spliced.extend_from_slice(&chunk[..take]);
        }

        if spliced.is_empty() {
            spliced.push(src[0]);
        }

        *buf = spliced;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_directives(pairs: &[(u16, i8)]) -> [NfSaliencyDirective; TOP_K_SALIENCY] {
        let mut out = [NfSaliencyDirective {
            byte_offset: 900,
            direction: 1,
            reserved: 0,
        }; TOP_K_SALIENCY];
        for (slot, &(offset, dir)) in out.iter_mut().zip(pairs.iter()) {
            *slot = NfSaliencyDirective {
                byte_offset: offset,
                direction: dir,
                reserved: 0,
            };
        }
        out
    }

    #[test]
    fn test_havoc_mutator_deterministic_for_identical_seeds() {
        let seed_input = br#"{"a": 1, "b": [true, "hi"]}"#;
        let donor = br#"{"nested": {"k": 42}}"#;

        let mut m1 = HavocMutator::new(1337);
        let mut m2 = HavocMutator::new(1337);

        for _ in 0..100 {
            assert_eq!(
                m1.mutate(seed_input, Some(donor)),
                m2.mutate(seed_input, Some(donor))
            );
        }
    }

    #[test]
    fn test_havoc_mutator_enforces_length_bounds_over_1000_iterations() {
        let mut mutator = HavocMutator::new(42);
        let mut current = b"x".to_vec();
        let max_seed = vec![b'Z'; MAX_MUTATED_LEN];

        for i in 0..1_000 {
            let input: &[u8] = match i % 4 {
                0 => &[],
                1 => b"a",
                2 => &max_seed,
                _ => &current,
            };
            let donor = if i % 2 == 0 {
                Some(b"{\"donor\": [1, 2, 3]}".as_slice())
            } else {
                None
            };

            let out = mutator.mutate(input, donor);
            assert!(
                (MIN_MUTATED_LEN..=MAX_MUTATED_LEN).contains(&out.len()),
                "mutated length {} out of bounds",
                out.len()
            );
            current = out;
        }
    }

    #[test]
    fn test_mutate_with_saliency_only_modifies_directive_offsets() {
        let seed = vec![100u8; 64];
        let allowed: [u16; 4] = [3, 12, 27, 50];
        let directives = make_directives(&[(3, 1), (12, -1), (27, 1), (50, -1)]);

        let mut mutator = HavocMutator::new(77);
        for _ in 0..100 {
            let out = mutator.mutate_with_saliency(&seed, &directives);
            assert_eq!(out.len(), seed.len());

            let mut changed_count = 0usize;
            for (idx, (&orig, &mutated)) in seed.iter().zip(out.iter()).enumerate() {
                if orig != mutated {
                    assert!(
                        allowed.contains(&(idx as u16)),
                        "byte at offset {idx} was modified but is not in directives"
                    );
                    changed_count += 1;
                }
            }
            assert!(
                (1..=allowed.len()).contains(&changed_count),
                "expected 1..={} mutated bytes, got {changed_count}",
                allowed.len()
            );
        }
    }

    #[test]
    fn test_mutate_with_saliency_respects_gradient_direction() {
        let seed = vec![100u8; 32];
        let directives = make_directives(&[(2, 1), (5, 1), (10, -1), (15, -1)]);

        let mut mutator = HavocMutator::new(99);
        let mut saw_positive = false;
        let mut saw_negative = false;

        for _ in 0..100 {
            let out = mutator.mutate_with_saliency(&seed, &directives);

            for &pos_idx in &[2usize, 5] {
                if out[pos_idx] != seed[pos_idx] {
                    let delta = out[pos_idx].wrapping_sub(seed[pos_idx]);
                    assert!(
                        (1..=32).contains(&delta),
                        "positive direction expected increment in 1..=32, got delta={delta}"
                    );
                    assert!(out[pos_idx] > seed[pos_idx]);
                    saw_positive = true;
                }
            }

            for &neg_idx in &[10usize, 15] {
                if out[neg_idx] != seed[neg_idx] {
                    let delta = seed[neg_idx].wrapping_sub(out[neg_idx]);
                    assert!(
                        (1..=32).contains(&delta),
                        "negative direction expected decrement in 1..=32, got delta={delta}"
                    );
                    assert!(out[neg_idx] < seed[neg_idx]);
                    saw_negative = true;
                }
            }
        }

        assert!(
            saw_positive,
            "expected at least one positive-direction mutation"
        );
        assert!(
            saw_negative,
            "expected at least one negative-direction mutation"
        );
    }

    #[test]
    fn test_mutate_with_saliency_out_of_range_offsets_safe() {
        let short_seed = b"json";
        let mut all_oob = [NfSaliencyDirective::default(); TOP_K_SALIENCY];
        for (i, slot) in all_oob.iter_mut().enumerate() {
            slot.byte_offset = (short_seed.len() + i + 10) as u16;
            slot.direction = if i % 2 == 0 { 1 } else { -1 };
        }

        let mut mutator = HavocMutator::new(42);
        for _ in 0..50 {
            let out = mutator.mutate_with_saliency(short_seed, &all_oob);
            assert_eq!(out.len(), short_seed.len());
            assert_ne!(
                out.as_slice(),
                short_seed,
                "out-of-range fallback must still mutate 1 byte rather than returning a no-op"
            );
            let diff_bytes = out
                .iter()
                .zip(short_seed.iter())
                .filter(|(a, b)| a != b)
                .count();
            assert_eq!(diff_bytes, 1);
        }

        // Empty seed must also produce a valid 1-byte output without panicking.
        let empty_out = mutator.mutate_with_saliency(&[], &all_oob);
        assert!((MIN_MUTATED_LEN..=MAX_MUTATED_LEN).contains(&empty_out.len()));
    }
}
