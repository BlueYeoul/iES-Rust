use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=csrc/metal_es_bridge.m");
    println!("cargo:rerun-if-changed=csrc/metal_es_kernels.metal");

    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR must be set"));
    let obj_path = out_dir.join("metal_es_bridge.o");
    let lib_path = out_dir.join("libies_metal_bridge.a");

    let status = Command::new("clang")
        .args([
            "-O3",
            "-fobjc-arc",
            "-fPIC",
            "-c",
            "csrc/metal_es_bridge.m",
            "-o",
        ])
        .arg(&obj_path)
        .status()
        .expect("failed to invoke clang for metal_es_bridge.m");
    assert!(status.success(), "clang failed compiling metal_es_bridge.m");

    let ar_status = Command::new("ar")
        .args(["rcs"])
        .arg(&lib_path)
        .arg(&obj_path)
        .status()
        .expect("failed to invoke ar");
    assert!(
        ar_status.success(),
        "ar failed archiving libies_metal_bridge.a"
    );

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=ies_metal_bridge");
    println!("cargo:rustc-link-lib=framework=Foundation");
    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=MetalPerformanceShaders");
    println!("cargo:rustc-link-lib=framework=MetalPerformanceShadersGraph");
}
