use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

const DEFAULT_ORT_DIR_NAME: &str = "onnxruntime-linux-x64-1.32.0";

const ZLIB_C_SOURCES: &[&str] = &[
    "adler32.c",
    "compress.c",
    "crc32.c",
    "deflate.c",
    "infback.c",
    "inffast.c",
    "inflate.c",
    "inftrees.c",
    "trees.c",
    "uncompr.c",
    "zutil.c",
];

const LIBPNG_C_SOURCES: &[&str] = &[
    "png.c",
    "pngerror.c",
    "pngget.c",
    "pngmem.c",
    "pngpread.c",
    "pngread.c",
    "pngrio.c",
    "pngrtran.c",
    "pngrutil.c",
    "pngset.c",
    "pngtrans.c",
    "pngwio.c",
    "pngwrite.c",
    "pngwtran.c",
    "pngwutil.c",
];

fn run_tool(cmd: &mut Command, tool_name: &str) {
    let output = cmd
        .output()
        .unwrap_or_else(|err| panic!("failed to spawn `{tool_name}`: {err}"));

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        panic!(
            "`{tool_name}` exited with status {}\nstdout:\n{stdout}\nstderr:\n{stderr}",
            output.status
        );
    }
}

fn assemble_nasm(src: &Path, out_obj: &Path) {
    let mut cmd = Command::new("nasm");
    cmd.args(["-f", "elf64"]).arg(src).arg("-o").arg(out_obj);
    run_tool(&mut cmd, "nasm");
}

fn compile_cpp(
    src: &Path,
    include_dirs: &[&Path],
    system_include_dir: Option<&Path>,
    out_obj: &Path,
    sancov: bool,
) {
    let mut cmd = Command::new("clang++");
    cmd.args(["-std=c++20", "-O2", "-Wall", "-Wextra"]);
    if sancov {
        cmd.arg("-fsanitize-coverage=trace-pc-guard");
    }
    cmd.arg("-c");
    for inc in include_dirs {
        cmd.arg("-I").arg(inc);
    }
    if let Some(sys_inc) = system_include_dir {
        cmd.arg("-isystem").arg(sys_inc);
    }
    cmd.arg(src).arg("-o").arg(out_obj);
    run_tool(&mut cmd, "clang++");
}

fn compile_c(
    src: &Path,
    include_dirs: &[&Path],
    extra_flags: &[&str],
    out_obj: &Path,
    sancov: bool,
) {
    let mut cmd = Command::new("clang");
    cmd.arg("-O2");
    if sancov {
        cmd.arg("-fsanitize-coverage=trace-pc-guard");
    }
    for flag in extra_flags {
        cmd.arg(flag);
    }
    cmd.arg("-c");
    for inc in include_dirs {
        cmd.arg("-I").arg(inc);
    }
    cmd.arg(src).arg("-o").arg(out_obj);
    run_tool(&mut cmd, "clang");
}

fn resolve_ort_root() -> PathBuf {
    println!("cargo:rerun-if-env-changed=ORT_ROOT");
    if let Ok(ort_root) = env::var("ORT_ROOT") {
        if !ort_root.trim().is_empty() {
            return PathBuf::from(ort_root);
        }
    }
    let home = env::var("HOME")
        .expect("ORT_ROOT is unset and HOME environment variable could not be resolved");
    PathBuf::from(home)
        .join(".local/opt")
        .join(DEFAULT_ORT_DIR_NAME)
}

fn resolve_target() -> String {
    println!("cargo:rerun-if-env-changed=NEUROFUZZ_TARGET");
    let raw = env::var("NEUROFUZZ_TARGET").unwrap_or_else(|_| "cjson".to_string());
    let normalized = raw.trim().to_ascii_lowercase();
    if normalized.is_empty() {
        "cjson".to_string()
    } else {
        normalized
    }
}

fn compile_zlib_objects(
    zlib_vendor_dir: &Path,
    out_dir: &Path,
    prefix: &str,
    sancov: bool,
) -> Vec<PathBuf> {
    let mut objs = Vec::with_capacity(ZLIB_C_SOURCES.len());
    for src_name in ZLIB_C_SOURCES {
        let src_path = zlib_vendor_dir.join(src_name);
        println!("cargo:rerun-if-changed={}", src_path.display());
        let stem = src_name.trim_end_matches(".c");
        let obj_path = out_dir.join(format!("{prefix}_{stem}.o"));
        compile_c(&src_path, &[zlib_vendor_dir], &[], &obj_path, sancov);
        objs.push(obj_path);
    }
    objs
}

fn main() {
    let manifest_dir = PathBuf::from(
        env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR environment variable not set"),
    );
    let repo_root = manifest_dir
        .parent()
        .expect("rust_core directory must live inside the repository root");
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR environment variable not set"));

    let ort_root = resolve_ort_root();
    let ort_include = ort_root.join("include");
    let ort_lib = ort_root.join("lib");
    assert!(
        ort_include.join("onnxruntime_cxx_api.h").is_file(),
        "ONNX Runtime header not found at {}. Set ORT_ROOT or install {} into ~/.local/opt.",
        ort_include.display(),
        DEFAULT_ORT_DIR_NAME
    );
    assert!(
        ort_lib.join("libonnxruntime.so").exists(),
        "libonnxruntime.so not found in {}. Set ORT_ROOT or install {} into ~/.local/opt.",
        ort_lib.display(),
        DEFAULT_ORT_DIR_NAME
    );

    let target = resolve_target();

    let rdtscp_asm = repo_root.join("asm/rdtscp_timer.asm");
    let bitmap_asm = repo_root.join("asm/bitmap_diff_avx2.asm");
    let cpp_include = repo_root.join("cpp_engine/include");
    let ffi_header = cpp_include.join("neurofuzz_ffi.h");
    let onnx_header = cpp_include.join("onnx_saliency.h");
    let coverage_cpp = repo_root.join("cpp_engine/src/coverage_callback.cpp");
    let target_runner_cpp = repo_root.join("cpp_engine/src/target_runner.cpp");
    let onnx_saliency_cpp = repo_root.join("cpp_engine/src/onnx_saliency.cpp");

    for path in [
        Path::new("build.rs"),
        rdtscp_asm.as_path(),
        bitmap_asm.as_path(),
        ffi_header.as_path(),
        onnx_header.as_path(),
        coverage_cpp.as_path(),
        target_runner_cpp.as_path(),
        onnx_saliency_cpp.as_path(),
    ] {
        println!("cargo:rerun-if-changed={}", path.display());
    }

    let rdtscp_obj = out_dir.join("rdtscp_timer.o");
    let bitmap_obj = out_dir.join("bitmap_diff_avx2.o");
    let coverage_obj = out_dir.join("coverage_callback.o");
    let runner_obj = out_dir.join("target_runner.o");
    let onnx_obj = out_dir.join("onnx_saliency.o");

    assemble_nasm(&rdtscp_asm, &rdtscp_obj);
    assemble_nasm(&bitmap_asm, &bitmap_obj);
    compile_cpp(&coverage_cpp, &[&cpp_include], None, &coverage_obj, false);
    compile_cpp(
        &target_runner_cpp,
        &[&cpp_include],
        None,
        &runner_obj,
        false,
    );
    compile_cpp(
        &onnx_saliency_cpp,
        &[&cpp_include],
        Some(&ort_include),
        &onnx_obj,
        false,
    );

    let mut target_objs: Vec<PathBuf> = Vec::new();
    match target.as_str() {
        "cjson" => {
            let cjson_dir = repo_root.join("targets/cjson");
            let cjson_vendor_dir = cjson_dir.join("vendor");
            let cjson_harness_cpp = cjson_dir.join("harness.cpp");
            let cjson_c = cjson_vendor_dir.join("cJSON.c");
            let cjson_h = cjson_vendor_dir.join("cJSON.h");

            for path in [
                cjson_harness_cpp.as_path(),
                cjson_c.as_path(),
                cjson_h.as_path(),
            ] {
                println!("cargo:rerun-if-changed={}", path.display());
            }

            let harness_obj = out_dir.join("cjson_harness.o");
            let cjson_obj = out_dir.join("cjson.o");
            compile_cpp(&cjson_harness_cpp, &[&cjson_dir], None, &harness_obj, true);
            compile_c(&cjson_c, &[&cjson_vendor_dir], &[], &cjson_obj, true);
            target_objs.push(harness_obj);
            target_objs.push(cjson_obj);
        }
        "zlib" => {
            let zlib_dir = repo_root.join("targets/zlib");
            let zlib_vendor_dir = zlib_dir.join("vendor");
            let zlib_harness_cpp = zlib_dir.join("harness.cpp");

            println!("cargo:rerun-if-changed={}", zlib_harness_cpp.display());
            println!(
                "cargo:rerun-if-changed={}",
                zlib_vendor_dir.join("zlib.h").display()
            );

            let harness_obj = out_dir.join("zlib_harness.o");
            compile_cpp(
                &zlib_harness_cpp,
                &[&zlib_dir, &zlib_vendor_dir],
                None,
                &harness_obj,
                true,
            );
            target_objs.push(harness_obj);
            target_objs.extend(compile_zlib_objects(
                &zlib_vendor_dir,
                &out_dir,
                "zlib",
                true,
            ));
        }
        "libpng" => {
            let png_dir = repo_root.join("targets/libpng");
            let png_vendor_dir = png_dir.join("vendor");
            let png_harness_cpp = png_dir.join("harness.cpp");
            let zlib_vendor_dir = repo_root.join("targets/zlib/vendor");

            println!("cargo:rerun-if-changed={}", png_harness_cpp.display());
            println!(
                "cargo:rerun-if-changed={}",
                png_vendor_dir.join("png.h").display()
            );
            println!(
                "cargo:rerun-if-changed={}",
                png_vendor_dir.join("pnglibconf.h").display()
            );

            let harness_obj = out_dir.join("libpng_harness.o");
            compile_cpp(
                &png_harness_cpp,
                &[&png_dir, &png_vendor_dir, &zlib_vendor_dir],
                None,
                &harness_obj,
                true,
            );
            target_objs.push(harness_obj);

            for src_name in LIBPNG_C_SOURCES {
                let src_path = png_vendor_dir.join(src_name);
                println!("cargo:rerun-if-changed={}", src_path.display());
                let stem = src_name.trim_end_matches(".c");
                let obj_path = out_dir.join(format!("libpng_{stem}.o"));
                compile_c(
                    &src_path,
                    &[&png_vendor_dir, &zlib_vendor_dir],
                    &["-DPNG_INTEL_SSE_OPT=0"],
                    &obj_path,
                    true,
                );
                target_objs.push(obj_path);
            }

            // Link vendored zlib without SanitizerCoverage so coverage tracks libpng edges cleanly.
            target_objs.extend(compile_zlib_objects(
                &zlib_vendor_dir,
                &out_dir,
                "libpng_zlib",
                false,
            ));
        }
        other => {
            panic!(
                "Unknown NEUROFUZZ_TARGET='{other}'. Supported targets are: cjson, zlib, libpng."
            );
        }
    }

    let static_lib = out_dir.join("libneurofuzz_native.a");
    if static_lib.exists() {
        let _ = std::fs::remove_file(&static_lib);
    }

    let mut ar_cmd = Command::new("ar");
    ar_cmd
        .arg("rcs")
        .arg(&static_lib)
        .arg(&runner_obj)
        .arg(&onnx_obj);
    for obj in &target_objs {
        ar_cmd.arg(obj);
    }
    ar_cmd.arg(&coverage_obj).arg(&bitmap_obj).arg(&rdtscp_obj);
    run_tool(&mut ar_cmd, "ar");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-search=native={}", ort_lib.display());
    println!("cargo:rustc-link-lib=static=neurofuzz_native");
    println!("cargo:rustc-link-lib=dylib=onnxruntime");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", ort_lib.display());
    println!("cargo:rustc-link-lib=stdc++");
    println!("cargo:rustc-link-lib=m");
}
