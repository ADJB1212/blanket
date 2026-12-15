use std::path::PathBuf;
use std::process::Command;
use std::{env, fs};

const LIB: &str = "libde265";
const VERSION: &str = "1.1.3";
const REPO: &str = "https://github.com/strukturag/libde265.git";

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=LIBDE265_STATIC");
    println!("cargo:rerun-if-env-changed=PKG_CONFIG_PATH");
    println!("cargo:rerun-if-env-changed=PKG_CONFIG_LIBDIR");

    let mut config = pkg_config::Config::new();
    if matches!(pkg_config::get_variable(LIB, "blanket_static").as_deref(), Ok("1")) || env::var("LIBDE265_STATIC").as_deref() == Ok("1") {
        config.statik(true);
    }
    if config.atleast_version("1.0").probe(LIB).is_err() {
        println!("cargo:warning={LIB} not found through pkg-config; building {VERSION} from source");
        build_from_source();
    }
}

fn build_from_source() {
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo must set OUT_DIR"));
    let tag = format!("v{VERSION}");
    let source = out_dir.join(format!("libde265-{tag}"));
    if !source.is_dir() {
        let staging = out_dir.join("libde265-clone");
        if staging.exists() {
            fs::remove_dir_all(&staging).expect("failed to remove incomplete libde265 clone");
        }
        let status = Command::new("git")
            .args(["clone", "--depth", "1", "--branch", &tag, REPO])
            .arg(&staging)
            .status()
            .expect("failed to run git to clone libde265");
        assert!(status.success(), "failed to clone libde265 {tag}: {status}");
        fs::rename(&staging, &source).expect("failed to move libde265 source into place");
    }
    let jobs = env::var("NUM_JOBS").expect("Cargo must set NUM_JOBS");
    let install = cmake::Config::new(&source)
        .out_dir(out_dir.join(format!("libde265-build-{tag}")))
        .profile("Release")
        .define("CMAKE_INSTALL_LIBDIR", "lib")
        .define("CMAKE_POSITION_INDEPENDENT_CODE", "ON")
        .define("BUILD_SHARED_LIBS", "OFF")
        .define("ENABLE_DECODER", "OFF")
        .define("ENABLE_SDL", "OFF")
        .define("ENABLE_SHERLOCK265", "OFF")
        .env("CMAKE_BUILD_PARALLEL_LEVEL", jobs)
        .build();

    println!("cargo:rustc-link-search=native={}", install.join("lib").display());
    if env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        println!("cargo:rustc-link-lib=static=libde265");
    } else {
        println!("cargo:rustc-link-lib=static=de265");
        let cxx_stdlib = if env::var("CARGO_CFG_TARGET_VENDOR").as_deref() == Ok("apple") { "c++" } else { "stdc++" };
        println!("cargo:rustc-link-lib={cxx_stdlib}");
    }
    if env::var("CARGO_CFG_TARGET_FAMILY").as_deref() == Ok("unix") {
        println!("cargo:rustc-link-lib=pthread");
        println!("cargo:rustc-link-lib=m");
    }
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") && env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("x86_64") {
        // The AVX dispatch uses CPU detection symbols from the compiler runtime.
        println!("cargo:rustc-link-lib=gcc");
    }
}
