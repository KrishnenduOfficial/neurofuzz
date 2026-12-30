#![allow(dead_code)]

pub const BITMAP_SIZE: usize = 65_536;

#[repr(C)]
#[derive(Debug, Default, Copy, Clone, PartialEq, Eq)]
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

pub fn read_rdtscp() -> u64 {
    // SAFETY: `nf_read_rdtscp` reads CPU timestamp counters with no pointer inputs.
    unsafe { nf_read_rdtscp() }
}

pub fn init_engine(timeout_ms: u32) -> i32 {
    // SAFETY: Installs POSIX signal handlers and zeroes internal 64KB coverage bitmaps.
    unsafe { nf_engine_init(timeout_ms) }
}

pub fn run_one(data: &[u8]) -> NfExecResult {
    let ptr = if data.is_empty() {
        std::ptr::null()
    } else {
        data.as_ptr()
    };
    // SAFETY: `ptr` is either null with `len == 0` or valid for `data.len()` readable bytes.
    unsafe { nf_engine_run_one(ptr, data.len()) }
}

pub fn current_bitmap_ptr() -> *const u8 {
    // SAFETY: Returns pointer to static 32-byte aligned 64KB `g_current_bitmap`.
    unsafe { nf_engine_get_current_bitmap() }
}

/// Copies the latest 64KB execution coverage bitmap into a caller-owned buffer.
/// Isolates all raw-pointer dereferences inside `ffi.rs` so the rest of `rust_core`
/// stays 100% safe Rust.
pub fn copy_current_bitmap(out: &mut [u8; BITMAP_SIZE]) {
    let ptr = current_bitmap_ptr();
    assert!(
        !ptr.is_null(),
        "nf_engine_get_current_bitmap returned a null pointer"
    );
    // SAFETY: `ptr` points to the static 65,536-byte `g_current_bitmap` array in C++,
    // and `out` is a distinct, valid 65,536-byte mutable buffer owned by the caller.
    unsafe {
        std::ptr::copy_nonoverlapping(ptr, out.as_mut_ptr(), BITMAP_SIZE);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    // Serialize tests that touch process-global coverage bitmaps and signal handlers.
    static ENGINE_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn test_read_rdtscp_monotonic() {
        let t1 = read_rdtscp();
        let t2 = read_rdtscp();
        assert!(t2 >= t1);
    }

    #[test]
    fn test_init_engine_returns_zero() {
        let _guard = ENGINE_LOCK.lock().unwrap();
        assert_eq!(init_engine(100), 0);
    }

    #[test]
    fn test_run_one_empty_slice() {
        let _guard = ENGINE_LOCK.lock().unwrap();
        assert_eq!(init_engine(100), 0);
        let res = run_one(&[]);
        assert_eq!(res.crashed, 0);
        assert_eq!(res.new_edge_found, 0);
        assert_eq!(res.new_edge_count, 0);
    }

    #[test]
    fn test_run_one_smoke() {
        let _guard = ENGINE_LOCK.lock().unwrap();
        assert_eq!(init_engine(100), 0);
        let res = run_one(b"{\"smoke\": true}");
        assert_eq!(res.crashed, 0);
        assert!(res.exec_cycles > 0);
    }

    #[test]
    fn test_cjson_real_coverage_edges() {
        let _guard = ENGINE_LOCK.lock().unwrap();
        assert_eq!(init_engine(100), 0);

        let first = run_one(br#"{"a": 1}"#);
        assert_eq!(first.crashed, 0);
        assert_eq!(first.new_edge_found, 1);
        assert!(first.new_edge_count > 0);

        let repeat = run_one(br#"{"a": 1}"#);
        assert_eq!(repeat.crashed, 0);
        assert_eq!(repeat.new_edge_found, 0);
        assert_eq!(repeat.new_edge_count, 0);

        let array_input = run_one(b"[1, 2, 3]");
        assert_eq!(array_input.crashed, 0);
        assert_eq!(array_input.new_edge_found, 1);
        assert!(array_input.new_edge_count > 0);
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
