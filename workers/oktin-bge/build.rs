use std::process::Command;

fn main() {
    for src in ["encoder.cu", "linear.cuh", "attention.cuh"] {
        println!("cargo:rerun-if-changed={src}");
    }
    if std::env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }
    let dir = std::env::var("OUT_DIR").unwrap();
    let obj = format!("{dir}/encoder.o");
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
                "encoder.cu",
                "-o",
                &obj
            ])
            .status()
            .unwrap()
            .success()
    );
    println!("cargo:rustc-link-arg={obj}");
    println!("cargo:rustc-link-search=native=/usr/local/cuda/lib64");
    println!("cargo:rustc-link-lib=cudart");
    println!("cargo:rustc-link-lib=stdc++");
}
