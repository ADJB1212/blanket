use std::path::PathBuf;
use std::process::Command;
use std::{env, fs};

const LIB: &str = "libvvdec";
const VERSION: &str = "3.3.0";
const REPO: &str = "https://github.com/fraunhoferhhi/vvdec.git";

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=VVDEC_STATIC");
    println!("cargo:rerun-if-env-changed=PKG_CONFIG_PATH");
    println!("cargo:rerun-if-env-changed=PKG_CONFIG_LIBDIR");

    let mut config = pkg_config::Config::new();
    if matches!(pkg_config::get_variable(LIB, "blanket_static").as_deref(), Ok("1")) || env::var("VVDEC_STATIC").as_deref() == Ok("1") {
        config.statik(true);
    }
    if config.atleast_version(VERSION).probe(LIB).is_err() {
        println!("cargo:warning={LIB} {VERSION} not found through pkg-config; building from source");
        build_from_source();
    }
}

fn build_from_source() {
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo must set OUT_DIR"));
    let tag = format!("v{VERSION}");
    let source = out_dir.join(format!("vvdec-{tag}"));
    if !source.is_dir() {
        let staging = out_dir.join("vvdec-clone");
        if staging.exists() {
            fs::remove_dir_all(&staging).expect("failed to remove incomplete vvdec clone");
        }
        let status = Command::new("git")
            .args(["clone", "--depth", "1", "--branch", &tag, REPO])
            .arg(&staging)
            .status()
            .expect("failed to run git to clone vvdec");
        assert!(status.success(), "failed to clone vvdec {tag}: {status}");
        fs::rename(&staging, &source).expect("failed to move vvdec source into place");
    }
    let jobs = env::var("NUM_JOBS").expect("Cargo must set NUM_JOBS");
    let install = cmake::Config::new(&source)
        .out_dir(out_dir.join(format!("vvdec-build-{tag}")))
        .profile("Release")
        .define("CMAKE_INSTALL_LIBDIR", "lib")
        .define("CMAKE_POSITION_INDEPENDENT_CODE", "ON")
        .define("BUILD_SHARED_LIBS", "OFF")
        .define("VVDEC_ENABLE_LINK_TIME_OPT", "OFF")
        .define("VVDEC_ENABLE_WERROR", "OFF")
        .define("VVDEC_TOPLEVEL_OUTPUT_DIRS", "OFF")
        .define("VVDEC_LIBRARY_ONLY", "OFF")
        .env("CMAKE_BUILD_PARALLEL_LEVEL", jobs)
        .build();

    println!("cargo:rustc-link-search=native={}", install.join("lib").display());
    println!("cargo:rustc-link-lib=static=vvdec");
    if env::var("CARGO_CFG_TARGET_ENV").as_deref() != Ok("msvc") {
        let cxx_stdlib = if env::var("CARGO_CFG_TARGET_VENDOR").as_deref() == Ok("apple") { "c++" } else { "stdc++" };
        println!("cargo:rustc-link-lib={cxx_stdlib}");
    }
}
