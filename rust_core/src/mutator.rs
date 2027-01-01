#![allow(dead_code)]

use crate::dict::TokenDictionary;
use crate::ffi::{NfSaliencyDirective, TOP_K_SALIENCY};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

pub const MIN_MUTATED_LEN: usize = 1;
pub const MAX_MUTATED_LEN: usize = 10_240;

const INTERESTING_8: [i8; 9] = [-128, -1, 0, 1, 16, 32, 64, 100, 127];
const INTERESTING_16: [i16; 11] = [
    -32768, -129, 128, 255, 256, 512, 1000, 1024, 4096, 32767, -1,
];
const INTERESTING_32: [i32; 9] = [
    -2_147_483_648,
    -100_663_046,
    -32_769,
    32_768,
    65_535,
    65_536,
    100_663_045,
    2_147_483_647,
    -1,
];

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
        self.mutate_with_dict(input, splice_donor, None)
    }

    /// Applies stacked Havoc mutations with optional token dictionary insert/overwrite ops.
    pub fn mutate_with_dict(
        &mut self,
        input: &[u8],
        splice_donor: Option<&[u8]>,
        dict: Option<&TokenDictionary>,
    ) -> Vec<u8> {
        let mut buf = if input.is_empty() {
            vec![self.rng.random::<u8>()]
        } else {
            let cap = input.len().min(MAX_MUTATED_LEN);
            input[..cap].to_vec()
        };

        let has_dict = dict.is_some_and(|d| !d.is_empty());
        let op_count: u8 = if has_dict { 13 } else { 11 };

        let num_ops = self.rng.random_range(1u8..=8u8);
        for _ in 0..num_ops {
            let op = self.rng.random_range(0u8..op_count);
            match op {
                0 => self.bit_flip(&mut buf),
                1 => self.byte_flip(&mut buf),
                2 => self.interesting_byte(&mut buf),
                3 => self.interesting_16_32(&mut buf),
                4 => self.byte_arith(&mut buf),
                5 => self.word_arith(&mut buf),
                6 => self.insert_byte(&mut buf),
                7 => self.delete_byte(&mut buf),
                8 => self.block_delete(&mut buf),
                9 => self.block_clone_or_overwrite(&mut buf),
                10 => self.chunk_splice(&mut buf, splice_donor),
                11 => {
                    if let Some(d) = dict {
                        self.dict_overwrite(&mut buf, d);
                    }
                }
                _ => {
                    if let Some(d) = dict {
                        self.dict_insert(&mut buf, d);
                    }
                }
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
        let choice = self.rng.random_range(0..INTERESTING_8.len());
        buf[idx] = INTERESTING_8[choice] as u8;
    }

    fn interesting_16_32(&mut self, buf: &mut [u8]) {
        if buf.len() >= 4 && self.rng.random::<bool>() {
            let idx = self.rng.random_range(0..=(buf.len() - 4));
            let val = INTERESTING_32[self.rng.random_range(0..INTERESTING_32.len())];
            let bytes = if self.rng.random::<bool>() {
                val.to_le_bytes()
            } else {
                val.to_be_bytes()
            };
            buf[idx..idx + 4].copy_from_slice(&bytes);
        } else if buf.len() >= 2 {
            let idx = self.rng.random_range(0..=(buf.len() - 2));
            let val = INTERESTING_16[self.rng.random_range(0..INTERESTING_16.len())];
            let bytes = if self.rng.random::<bool>() {
                val.to_le_bytes()
            } else {
                val.to_be_bytes()
            };
            buf[idx..idx + 2].copy_from_slice(&bytes);
        } else {
            self.interesting_byte(buf);
        }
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

    fn word_arith(&mut self, buf: &mut [u8]) {
        if buf.len() >= 4 && self.rng.random::<bool>() {
            let idx = self.rng.random_range(0..=(buf.len() - 4));
            let delta = self.rng.random_range(1u32..=35u32);
            let big_endian = self.rng.random::<bool>();
            let arr: [u8; 4] = [buf[idx], buf[idx + 1], buf[idx + 2], buf[idx + 3]];
            let cur = if big_endian {
                u32::from_be_bytes(arr)
            } else {
                u32::from_le_bytes(arr)
            };
            let next = if self.rng.random::<bool>() {
                cur.wrapping_add(delta)
            } else {
                cur.wrapping_sub(delta)
            };
            let out = if big_endian {
                next.to_be_bytes()
            } else {
                next.to_le_bytes()
            };
            buf[idx..idx + 4].copy_from_slice(&out);
        } else if buf.len() >= 2 {
            let idx = self.rng.random_range(0..=(buf.len() - 2));
            let delta = self.rng.random_range(1u16..=35u16);
            let big_endian = self.rng.random::<bool>();
            let arr: [u8; 2] = [buf[idx], buf[idx + 1]];
            let cur = if big_endian {
                u16::from_be_bytes(arr)
            } else {
                u16::from_le_bytes(arr)
            };
            let next = if self.rng.random::<bool>() {
                cur.wrapping_add(delta)
            } else {
                cur.wrapping_sub(delta)
            };
            let out = if big_endian {
                next.to_be_bytes()
            } else {
                next.to_le_bytes()
            };
            buf[idx..idx + 2].copy_from_slice(&out);
        } else {
            self.byte_arith(buf);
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

    fn block_delete(&mut self, buf: &mut Vec<u8>) {
        if buf.len() <= 2 {
            return;
        }
        let max_del = (buf.len() - MIN_MUTATED_LEN).min(64);
        let del_len = self.rng.random_range(1..=max_del);
        let start = self.rng.random_range(0..=(buf.len() - del_len));
        buf.drain(start..start + del_len);
    }

    fn block_clone_or_overwrite(&mut self, buf: &mut Vec<u8>) {
        if buf.is_empty() {
            return;
        }
        let max_blk = buf.len().min(32);
        let blk_len = self.rng.random_range(1..=max_blk);
        let src_start = self.rng.random_range(0..=(buf.len() - blk_len));
        let block = buf[src_start..src_start + blk_len].to_vec();

        if self.rng.random::<bool>() && buf.len() + blk_len <= MAX_MUTATED_LEN {
            // Insert cloned block (helps trigger deep recursion/length bugs)
            let dst = self.rng.random_range(0..=buf.len());
            buf.splice(dst..dst, block);
        } else {
            // Overwrite slice either with cloned block or repeated constant byte
            let dst = self.rng.random_range(0..=(buf.len() - blk_len));
            if self.rng.random::<bool>() {
                buf[dst..dst + blk_len].copy_from_slice(&block);
            } else {
                let fill = self.rng.random::<u8>();
                buf[dst..dst + blk_len].fill(fill);
            }
        }
    }

    fn dict_overwrite(&mut self, buf: &mut [u8], dict: &TokenDictionary) {
        let tokens = dict.tokens();
        if tokens.is_empty() || buf.is_empty() {
            return;
        }
        let tok = &tokens[self.rng.random_range(0..tokens.len())];
        let copy_len = tok.len().min(buf.len());
        let dst = self.rng.random_range(0..=(buf.len() - copy_len));
        buf[dst..dst + copy_len].copy_from_slice(&tok[..copy_len]);
    }

    fn dict_insert(&mut self, buf: &mut Vec<u8>, dict: &TokenDictionary) {
        let tokens = dict.tokens();
        if tokens.is_empty() || buf.len() >= MAX_MUTATED_LEN {
            return;
        }
        let tok = &tokens[self.rng.random_range(0..tokens.len())];
        let room = MAX_MUTATED_LEN.saturating_sub(buf.len());
        let take = tok.len().min(room);
        if take == 0 {
            return;
        }
        let dst = self.rng.random_range(0..=buf.len());
        buf.splice(dst..dst, tok[..take].iter().copied());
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
        let donor = vec![b'D'; 128];

        for _ in 0..1_000 {
            current = mutator.mutate(&current, Some(&donor));
            assert!(
                (MIN_MUTATED_LEN..=MAX_MUTATED_LEN).contains(&current.len()),
                "mutated len {} out of bounds",
                current.len()
            );
        }
    }

    #[test]
    fn test_havoc_mutator_injects_dictionary_tokens() {
        let dict = TokenDictionary::parse_str("magic=\"MAGIC_TOK_99\"").unwrap();
        let mut mutator = HavocMutator::new(99);
        let mut saw_token = false;
        for _ in 0..200 {
            let out = mutator.mutate_with_dict(b"aaaaaaaaaaaa", None, Some(&dict));
            if out.windows(12).any(|w| w == b"MAGIC_TOK_99") {
                saw_token = true;
                break;
            }
        }
        assert!(
            saw_token,
            "expected dictionary token injection within 200 mutations"
        );
    }

    #[test]
    fn test_mutate_with_saliency_only_modifies_directive_offsets() {
        let seed = b"0123456789abcdef";
        let directives = make_directives(&[(2, 1), (7, -1), (12, 1)]);
        let allowed = [2usize, 7, 12];
        let mut mutator = HavocMutator::new(7);

        for _ in 0..100 {
            let mutated = mutator.mutate_with_saliency(seed, &directives);
            assert_eq!(mutated.len(), seed.len());
            let mut changed = 0usize;
            for (idx, (&orig, &now)) in seed.iter().zip(mutated.iter()).enumerate() {
                if orig != now {
                    assert!(
                        allowed.contains(&idx),
                        "modified non-directive offset {idx}"
                    );
                    changed += 1;
                }
            }
            assert!(changed >= 1, "expected at least one directive byte mutated");
        }
    }

    #[test]
    fn test_mutate_with_saliency_respects_gradient_direction() {
        let seed = vec![100u8; 16];
        let directives = make_directives(&[(4, 1), (9, -1)]);
        let mut mutator = HavocMutator::new(123);

        for _ in 0..100 {
            let mutated = mutator.mutate_with_saliency(&seed, &directives);
            if mutated[4] != 100 {
                assert!(mutated[4] > 100 && mutated[4] <= 132);
            }
            if mutated[9] != 100 {
                assert!(mutated[9] < 100 && mutated[9] >= 68);
            }
        }
    }

    #[test]
    fn test_mutate_with_saliency_out_of_range_offsets_safe() {
        let seed = b"tiny";
        let directives = make_directives(&[(500, 1), (600, -1)]);
        let mut mutator = HavocMutator::new(55);

        let mutated = mutator.mutate_with_saliency(seed, &directives);
        assert_eq!(mutated.len(), seed.len());
        assert_ne!(mutated.as_slice(), seed);
    }
}
