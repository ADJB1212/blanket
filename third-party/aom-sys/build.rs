use std::path::PathBuf;
use std::process::Command;
use std::{env, fs};

const LIB: &str = "aom";
const VERSION: &str = "3.15.3";
const REPO: &str = "https://aomedia.googlesource.com/aom";

fn main() {
    println!("cargo:rerun-if-changed=build.rs");

    let mut config = pkg_config::Config::new();
    if matches!(pkg_config::get_variable(LIB, "blanket_static").as_deref(), Ok("1")) {
        config.statik(true);
    }
    if config.atleast_version(VERSION).probe(LIB).is_err() {
        println!("cargo:warning={LIB} {VERSION} or newer not found through pkg-config; building {VERSION} from source");
        build_from_source();
    }
}

fn build_from_source() {
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo must set OUT_DIR"));
    let tag = format!("v{VERSION}");
    let source = out_dir.join(format!("aom-{tag}"));
    if !source.is_dir() {
        let staging = out_dir.join("aom-clone");
        if staging.exists() {
            fs::remove_dir_all(&staging).expect("failed to remove incomplete aom clone");
        }
        let status = Command::new("git")
            .args(["clone", "--depth", "1", "--branch", &tag, REPO])
            .arg(&staging)
            .status()
            .expect("failed to run git to clone aom");
        assert!(status.success(), "failed to clone aom {tag}: {status}");
        fs::rename(&staging, &source).expect("failed to move aom source into place");
    }
    let jobs = env::var("NUM_JOBS").expect("Cargo must set NUM_JOBS");
    let install = cmake::Config::new(&source)
        .out_dir(out_dir.join(format!("aom-build-{tag}")))
        .profile("Release")
        .define("CMAKE_INSTALL_LIBDIR", "lib")
        .define("CMAKE_POSITION_INDEPENDENT_CODE", "ON")
        .define("BUILD_SHARED_LIBS", "OFF")
        .define("CONFIG_PIC", "1")
        .define("ENABLE_APPS", "OFF")
        .define("ENABLE_DOCS", "OFF")
        .define("ENABLE_EXAMPLES", "OFF")
        .define("ENABLE_TESTS", "OFF")
        .define("ENABLE_TOOLS", "OFF")
        .env("CMAKE_BUILD_PARALLEL_LEVEL", jobs)
        .build();

    println!("cargo:rustc-link-search=native={}", install.join("lib").display());
    println!("cargo:rustc-link-lib=static=aom");
    if env::var("CARGO_CFG_TARGET_FAMILY").as_deref() == Ok("unix") && env::var("CARGO_CFG_TARGET_VENDOR").as_deref() != Ok("apple") {
        println!("cargo:rustc-link-lib=m");
        println!("cargo:rustc-link-lib=pthread");
    }
}
