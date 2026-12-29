use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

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

fn compile_cpp(src: &Path, include_dir: &Path, out_obj: &Path) {
    let mut cmd = Command::new("clang++");
    cmd.args(["-std=c++20", "-O2", "-Wall", "-Wextra", "-c"])
        .arg("-I")
        .arg(include_dir)
        .arg(src)
        .arg("-o")
        .arg(out_obj);
    run_tool(&mut cmd, "clang++");
}

fn main() {
    let manifest_dir = PathBuf::from(
        env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR environment variable not set"),
    );
    let repo_root = manifest_dir
        .parent()
        .expect("rust_core directory must live inside the repository root");
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR environment variable not set"));

    let rdtscp_asm = repo_root.join("asm/rdtscp_timer.asm");
    let bitmap_asm = repo_root.join("asm/bitmap_diff_avx2.asm");
    let cpp_include = repo_root.join("cpp_engine/include");
    let ffi_header = cpp_include.join("neurofuzz_ffi.h");
    let target_runner_cpp = repo_root.join("cpp_engine/src/target_runner.cpp");

    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed={}", rdtscp_asm.display());
    println!("cargo:rerun-if-changed={}", bitmap_asm.display());
    println!("cargo:rerun-if-changed={}", ffi_header.display());
    println!("cargo:rerun-if-changed={}", target_runner_cpp.display());

    let rdtscp_obj = out_dir.join("rdtscp_timer.o");
    let bitmap_obj = out_dir.join("bitmap_diff_avx2.o");
    let runner_obj = out_dir.join("target_runner.o");
    let static_lib = out_dir.join("libneurofuzz_native.a");

    assemble_nasm(&rdtscp_asm, &rdtscp_obj);
    assemble_nasm(&bitmap_asm, &bitmap_obj);
    compile_cpp(&target_runner_cpp, &cpp_include, &runner_obj);

    let mut ar_cmd = Command::new("ar");
    ar_cmd
        .arg("rcs")
        .arg(&static_lib)
        .arg(&rdtscp_obj)
        .arg(&bitmap_obj)
        .arg(&runner_obj);
    run_tool(&mut ar_cmd, "ar");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=neurofuzz_native");
    println!("cargo:rustc-link-lib=stdc++");
}
