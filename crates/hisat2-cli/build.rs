use std::{env, process::Command};

fn main() {
    let rustc = env::var_os("RUSTC").expect("Cargo supplies RUSTC");
    let output = Command::new(rustc)
        .arg("--version")
        .output()
        .expect("query the Rust compiler version");
    assert!(output.status.success(), "rustc --version failed");
    let version = String::from_utf8(output.stdout).expect("rustc version is UTF-8");
    println!(
        "cargo:rustc-env=HISAT2_RUSTC_VERSION={}",
        version.trim_end()
    );

    for name in ["HOST", "TARGET", "OPT_LEVEL", "DEBUG"] {
        let value = env::var(name).unwrap_or_else(|_| panic!("Cargo supplies {name}"));
        println!("cargo:rustc-env=HISAT2_BUILD_{name}={value}");
    }
    println!("cargo:rerun-if-changed=build.rs");
}
