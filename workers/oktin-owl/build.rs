use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=vision.cu");
    println!("cargo:rerun-if-changed=qwen35.cuh");
    println!("cargo:rerun-if-changed=point_decode.cuh");
    println!("cargo:rerun-if-changed=verify.cuh");
    println!("cargo:rerun-if-changed=short_q4.cuh");
    println!("cargo:rerun-if-changed=flash.cuh");
    println!("cargo:rerun-if-changed=tiled.cuh");
    println!("cargo:rerun-if-changed=resize.cuh");
    if std::env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }
    let dir = std::env::var("OUT_DIR").unwrap();
    let obj = format!("{dir}/vision.o");
    assert!(
        Command::new("nvcc")
            .args([
                "-std=c++17",
                "-arch=sm_86",
                "-O3",
                "--use_fast_math",
                "-Xcompiler",
                "-fPIC",
                "-c",
                "vision.cu",
                "-o",
                &obj
            ])
            .status()
            .unwrap()
            .success()
    );
    println!("cargo:rustc-link-arg={obj}");
    println!("cargo:rustc-link-lib=cudart");
}
