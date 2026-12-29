#![allow(dead_code)]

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
}
