#![allow(dead_code)]

pub const BITMAP_SIZE: usize = 65_536;

/// Compares `current_map` against `global_map`, merges newly discovered edges into
/// `global_map` in place, and returns the exact number of newly discovered edges.
pub fn bitmap_diff_avx2(
    global_map: &mut [u8; BITMAP_SIZE],
    current_map: &[u8; BITMAP_SIZE],
) -> u32 {
    // SAFETY: Both references point to valid, non-null 65,536-byte buffers matching
    // the exact length expected by `nf_bitmap_diff_avx2`.
    unsafe { nf_bitmap_diff_avx2(global_map.as_mut_ptr(), current_map.as_ptr()) }
}
use std::ptr;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NfExecResult {
    pub new_edge_found: u8,
    pub crashed: u8,
    pub reserved: u16,
    pub new_edge_count: u32,
    pub exec_cycles: u64,
    pub crash_hash: u64,
}

extern "C" {
    fn nf_bitmap_diff_avx2(global_map: *mut u8, current_map: *const u8) -> u32;
    fn nf_read_rdtscp() -> u64;
    fn nf_engine_init(timeout_ms: u32) -> i32;
    fn nf_engine_run_one(data: *const u8, len: usize) -> NfExecResult;
    fn nf_engine_get_current_bitmap() -> *const u8;
}

pub fn read_rdtscp() -> u64 {
    // SAFETY: `nf_read_rdtscp` executes `rdtscp` with no memory dereferences.
    unsafe { nf_read_rdtscp() }
}

pub fn init_engine(timeout_ms: u32) -> i32 {
    // SAFETY: `nf_engine_init` takes a plain integer and updates an atomic timeout.
    unsafe { nf_engine_init(timeout_ms) }
}

pub fn run_one(data: &[u8]) -> NfExecResult {
    static EMPTY_SENTINEL: u8 = 0;
    let (ptr, len) = if data.is_empty() {
        (ptr::from_ref(&EMPTY_SENTINEL), 0)
    } else {
        (data.as_ptr(), data.len())
    };

    // SAFETY: `ptr` is guaranteed non-null and valid for `len` bytes.
    unsafe { nf_engine_run_one(ptr, len) }
}

pub fn current_bitmap_ptr() -> *const u8 {
    // SAFETY: Returns a pointer to a static 32-byte-aligned 65,536-byte buffer in C++.
    unsafe { nf_engine_get_current_bitmap() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_read_rdtscp_monotonic() {
        let t1 = read_rdtscp();
        let t2 = read_rdtscp();
        assert!(t1 > 0, "expected non-zero RDTSCP value, got {t1}");
        assert!(
            t2 > t1,
            "expected monotonically increasing RDTSCP values, got t1={t1}, t2={t2}"
        );
    }

    #[test]
    fn test_init_engine_returns_zero() {
        assert_eq!(init_engine(1000), 0);
    }

    #[test]
    fn test_run_one_smoke() {
        let res = run_one(b"test");
        assert_eq!(res.crashed, 0);
        assert!(
            res.exec_cycles > 0,
            "expected positive exec_cycles, got {}",
            res.exec_cycles
        );
    }

    #[test]
    fn test_run_one_empty_slice() {
        let res = run_one(&[]);
        assert_eq!(res.crashed, 0);
        assert!(res.exec_cycles > 0);
    }

    #[test]
    fn test_current_bitmap_aligned() {
        let ptr = current_bitmap_ptr();
        assert!(!ptr.is_null());
        assert_eq!(ptr.align_offset(32), 0);
    }

    #[test]
    fn test_bitmap_diff_all_zero_returns_zero() {
        let mut global_map = [0u8; BITMAP_SIZE];
        let current_map = [0u8; BITMAP_SIZE];

        let new_edges = bitmap_diff_avx2(&mut global_map, &current_map);
        assert_eq!(new_edges, 0);
        assert!(global_map.iter().all(|&b| b == 0));
    }

    #[test]
    fn test_bitmap_diff_new_edges_and_global_update() {
        let mut global_map = [0u8; BITMAP_SIZE];
        let mut current_map = [0u8; BITMAP_SIZE];

        let indices = [0usize, 1, 31, 1024, 32_768];
        let values = [0x01u8, 0x02, 0x7F, 0x80, 0xFF];
        for (&idx, &val) in indices.iter().zip(values.iter()) {
            current_map[idx] = val;
        }

        let new_edges = bitmap_diff_avx2(&mut global_map, &current_map);
        assert_eq!(new_edges, 5);

        for (&idx, &val) in indices.iter().zip(values.iter()) {
            assert_eq!(global_map[idx], val);
        }
    }

    #[test]
    fn test_bitmap_diff_repeat_call_returns_zero() {
        let mut global_map = [0u8; BITMAP_SIZE];
        let mut current_map = [0u8; BITMAP_SIZE];

        for idx in [3usize, 17, 256, 4096, 12_345] {
            current_map[idx] = 1;
        }

        assert_eq!(bitmap_diff_avx2(&mut global_map, &current_map), 5);
        assert_eq!(bitmap_diff_avx2(&mut global_map, &current_map), 0);
    }

    #[test]
    fn test_bitmap_diff_boundary_offset_65535() {
        let mut global_map = [0u8; BITMAP_SIZE];
        let mut current_map = [0u8; BITMAP_SIZE];

        current_map[65_535] = 1;

        assert_eq!(bitmap_diff_avx2(&mut global_map, &current_map), 1);
        assert_eq!(global_map[65_535], 1);
        assert_eq!(bitmap_diff_avx2(&mut global_map, &current_map), 0);
    }
}
