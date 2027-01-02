#![allow(dead_code)]

use std::ffi::{c_char, CStr, CString};
use std::path::Path;

pub const BITMAP_SIZE: usize = 65_536;
pub const TOP_K_SALIENCY: usize = 32;

#[repr(C)]
#[derive(Debug, Default, Copy, Clone, PartialEq, Eq)]
pub struct NfExecResult {
    pub new_edge_found: u8,
    pub crashed: u8,
    pub crash_signal: u16,
    pub new_edge_count: u32,
    pub exec_cycles: u64,
    pub crash_hash: u64,
}

#[repr(C)]
#[derive(Debug, Default, Copy, Clone, PartialEq, Eq)]
pub struct NfSaliencyDirective {
    pub byte_offset: u16,
    pub direction: i8,
    pub reserved: u8,
}

extern "C" {
    fn nf_bitmap_diff_avx2(global_map: *mut u8, current_map: *const u8) -> u32;
    fn nf_read_rdtscp() -> u64;
    fn nf_engine_init(timeout_ms: u32) -> i32;
    fn nf_engine_init_with_mode(timeout_ms: u32, mode: i32) -> i32;
    fn nf_engine_shutdown();
    fn nf_engine_has_sanitizer() -> i32;
    fn nf_engine_run_one(data: *const u8, len: usize) -> NfExecResult;
    fn nf_engine_get_current_bitmap() -> *const u8;
    fn nf_engine_get_last_crash_log() -> *const c_char;

    fn nf_onnx_load(model_path: *const c_char) -> i32;
    fn nf_onnx_top32_saliency(
        input_data: *const u8,
        input_len: usize,
        out_directives: *mut NfSaliencyDirective,
    ) -> i32;
    fn nf_onnx_unload();
}

/// Safe RAII handle wrapping the native C++ ONNX Runtime Brain 1 saliency session.
#[derive(Debug)]
pub struct OnnxSaliencyHandle {
    _private: (),
}

impl OnnxSaliencyHandle {
    /// Loads a combined forward + input-gradient `reflex.onnx` model via C++ ONNX Runtime.
    pub fn load(path: &Path) -> Result<Self, String> {
        let path_str = path.to_str().ok_or_else(|| {
            format!(
                "ONNX model path `{}` contains invalid UTF-8",
                path.display()
            )
        })?;
        let c_path = CString::new(path_str).map_err(|err| {
            format!(
                "ONNX model path `{}` contains an interior NUL byte: {err}",
                path.display()
            )
        })?;

        // SAFETY: `c_path` is a valid NUL-terminated C string; `nf_onnx_load` catches all C++
        // exceptions internally and returns 0 on success or -1 on failure.
        let rc = unsafe { nf_onnx_load(c_path.as_ptr()) };
        if rc == 0 {
            Ok(Self { _private: () })
        } else {
            Err(format!(
                "failed to load ONNX model `{}` (nf_onnx_load returned {rc})",
                path.display()
            ))
        }
    }

    /// Computes the top-32 most salient byte offsets and gradient signs for `input`.
    pub fn top32_saliency(
        &self,
        input: &[u8],
    ) -> Result<[NfSaliencyDirective; TOP_K_SALIENCY], String> {
        let mut directives = [NfSaliencyDirective::default(); TOP_K_SALIENCY];
        let ptr = if input.is_empty() {
            std::ptr::null()
        } else {
            input.as_ptr()
        };

        // SAFETY: `ptr` is either null with `len == 0` or valid for `input.len()` readable bytes,
        // and `directives` is a valid mutable array of exactly 32 `NfSaliencyDirective` structs.
        let count = unsafe { nf_onnx_top32_saliency(ptr, input.len(), directives.as_mut_ptr()) };
        if count == TOP_K_SALIENCY as i32 {
            Ok(directives)
        } else {
            Err(format!(
                "nf_onnx_top32_saliency failed (returned {count}, expected {TOP_K_SALIENCY})"
            ))
        }
    }
}

impl Drop for OnnxSaliencyHandle {
    fn drop(&mut self) {
        // SAFETY: `nf_onnx_unload` safely resets the C++ `Ort::Session` without throwing.
        unsafe { nf_onnx_unload() };
    }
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngineMode {
    Inproc = 0,
    Forkserver = 1,
}

/// RAII session guard ensuring any active forkserver worker/zygote is cleanly shut down.
#[derive(Debug)]
pub struct EngineSession {
    mode: EngineMode,
}

impl EngineSession {
    pub fn init(timeout_ms: u32, mode: EngineMode) -> Result<Self, String> {
        let rc = init_engine_with_mode(timeout_ms, mode);
        if rc == 0 {
            Ok(Self { mode })
        } else {
            Err(format!(
                "nf_engine_init_with_mode({timeout_ms}, {:?}) failed with status {rc}",
                mode
            ))
        }
    }

    pub fn mode(&self) -> EngineMode {
        self.mode
    }
}

impl Drop for EngineSession {
    fn drop(&mut self) {
        shutdown_engine();
    }
}

pub fn init_engine(timeout_ms: u32) -> i32 {
    // SAFETY: Installs POSIX signal handlers and zeroes internal 64KB coverage bitmaps.
    unsafe { nf_engine_init(timeout_ms) }
}

pub fn init_engine_with_mode(timeout_ms: u32, mode: EngineMode) -> i32 {
    // SAFETY: Initializes either the in-process runner or the single-threaded Linux forkserver.
    unsafe { nf_engine_init_with_mode(timeout_ms, mode as i32) }
}

pub fn shutdown_engine() {
    // SAFETY: Safely tears down forkserver child processes and unmaps shared memory if active.
    unsafe { nf_engine_shutdown() }
}

pub fn has_sanitizer() -> bool {
    // SAFETY: Pure compile-time feature query returning 0 or 1.
    unsafe { nf_engine_has_sanitizer() != 0 }
}

pub fn last_crash_log() -> Option<String> {
    // SAFETY: `nf_engine_get_last_crash_log` always returns a valid NUL-terminated static C string.
    let ptr = unsafe { nf_engine_get_last_crash_log() };
    if ptr.is_null() {
        return None;
    }
    let s = unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned();
    if s.trim().is_empty() {
        None
    } else {
        Some(s)
    }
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

#[cfg(unix)]
extern "C" {
    fn kill(pid: std::ffi::c_int, sig: std::ffi::c_int) -> std::ffi::c_int;
}

/// Terminates an entire Unix process group (`-pgid`) with `SIGKILL` (`9`).
/// Isolates the POSIX `kill(2)` FFI call inside `ffi.rs`.
#[cfg(unix)]
pub fn kill_process_group(pgid: u32) {
    if pgid == 0 || pgid > i32::MAX as u32 {
        return;
    }
    const SIGKILL: std::ffi::c_int = 9;
    // SAFETY: `kill(-pgid, SIGKILL)` is a standard POSIX syscall; `pgid > 0`
    // guarantees we never signal PID 0 (caller's group) or PID -1 (all processes).
    unsafe {
        let _ = kill(-(pgid as std::ffi::c_int), SIGKILL);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    // Serialize tests that touch process-global coverage bitmaps and signal handlers.
    static ENGINE_LOCK: Mutex<()> = Mutex::new(());
    static ONNX_LOCK: Mutex<()> = Mutex::new(());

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

    #[test]
    fn test_onnx_load_nonexistent_and_error_guards() {
        let _guard = ONNX_LOCK.lock().unwrap();
        let mut directives = [NfSaliencyDirective::default(); TOP_K_SALIENCY];

        unsafe {
            nf_onnx_unload();
            assert_eq!(nf_onnx_load(std::ptr::null()), -1);
            assert_eq!(
                nf_onnx_load(c"/nonexistent/neurofuzz_missing.onnx".as_ptr()),
                -1
            );
            assert_eq!(
                nf_onnx_top32_saliency(b"{}".as_ptr(), 2, directives.as_mut_ptr()),
                -1
            );
            assert_eq!(
                nf_onnx_top32_saliency(b"{}".as_ptr(), 2, std::ptr::null_mut()),
                -1
            );
            nf_onnx_unload();
        }
    }

    #[test]
    fn test_onnx_handle_rejects_missing_and_interior_nul_paths() {
        let _guard = ONNX_LOCK.lock().unwrap();

        let missing = OnnxSaliencyHandle::load(Path::new("/nonexistent/neurofuzz_missing.onnx"));
        assert!(missing.is_err());

        let nul_path = OnnxSaliencyHandle::load(Path::new("bad\0model.onnx"));
        assert!(nul_path.is_err());
        assert!(nul_path.unwrap_err().contains("NUL"));
    }

    #[test]
    fn test_onnx_handle_top32_saliency_local_reflex_if_present() {
        let _guard = ONNX_LOCK.lock().unwrap();
        let model_path = Path::new("../models/cjson/reflex.onnx");
        if !model_path.is_file() {
            return;
        }

        let handle = OnnxSaliencyHandle::load(model_path).expect("local reflex.onnx should load");
        let empty_dirs = handle
            .top32_saliency(&[])
            .expect("empty input should zero-pad safely");
        assert_eq!(empty_dirs.len(), TOP_K_SALIENCY);

        let sample = br#"{"key": [1, 2, 3], "ok": true}"#;
        let directives = handle
            .top32_saliency(sample)
            .expect("top32_saliency should succeed");
        for d in &directives {
            assert!(
                (d.byte_offset as usize) < sample.len(),
                "directive offset {} exceeded sample len {}",
                d.byte_offset,
                sample.len()
            );
            assert!(d.direction == 1 || d.direction == -1);
            assert_eq!(d.reserved, 0);
        }
    }

    #[test]
    fn test_bitmap_diff_hit_bucket_transition() {
        let mut global_map = [0u8; BITMAP_SIZE];
        let mut current_map = [0u8; BITMAP_SIZE];

        // First hit in bucket 0x01 (count = 1)
        current_map[42] = 0x01;
        assert_eq!(bitmap_diff_avx2(&mut global_map, &current_map), 1);
        assert_eq!(global_map[42], 0x01);

        // Repeat same bucket -> 0 new transitions
        assert_eq!(bitmap_diff_avx2(&mut global_map, &current_map), 0);

        // Same edge now hits deeper loop bucket 0x08 (count 4..7) -> 1 new transition!
        current_map[42] = 0x08;
        assert_eq!(bitmap_diff_avx2(&mut global_map, &current_map), 1);
        assert_eq!(global_map[42], 0x09);

        // Repeat bucket 0x08 -> 0 new transitions
        assert_eq!(bitmap_diff_avx2(&mut global_map, &current_map), 0);
    }

    #[test]
    fn test_forkserver_mode_real_coverage_and_shutdown() {
        let _guard = ENGINE_LOCK.lock().unwrap();
        let session = EngineSession::init(100, EngineMode::Forkserver)
            .expect("forkserver should initialize cleanly");
        assert_eq!(session.mode(), EngineMode::Forkserver);

        let first = run_one(br#"{"forkserver": true}"#);
        assert_eq!(first.crashed, 0);
        assert_eq!(first.new_edge_found, 1);
        assert!(first.new_edge_count > 0);
        assert!(first.exec_cycles > 0);

        let repeat = run_one(br#"{"forkserver": true}"#);
        assert_eq!(repeat.crashed, 0);
        assert_eq!(repeat.new_edge_found, 0);
        assert_eq!(repeat.new_edge_count, 0);

        let second = run_one(b"[10, 20, 30]");
        assert_eq!(second.crashed, 0);
        assert_eq!(second.new_edge_found, 1);
        assert!(second.new_edge_count > 0);

        drop(session);
    }
}
