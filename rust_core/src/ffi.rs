#![allow(dead_code)]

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
}
