use std::path::PathBuf;
use std::process::Command;
use std::{env, fs};

const LIB: &str = "x264";
const VERSION: &str = "0.165.3222";
const REVISION: &str = "b35605ace3ddf7c1a5d67a2eb553f034aef41d55";
const REPO: &str = "https://code.videolan.org/videolan/x264.git";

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
    let source = out_dir.join(format!("x264-{REVISION}"));
    if !source.is_dir() {
        let staging = out_dir.join("x264-clone");
        if staging.exists() {
            fs::remove_dir_all(&staging).expect("failed to remove incomplete x264 clone");
        }
        run(Command::new("git").arg("init").arg(&staging));
        run(Command::new("git").current_dir(&staging).args(["fetch", "--depth", "1", REPO, REVISION]));
        run(Command::new("git").current_dir(&staging).args(["checkout", "--detach", REVISION]));
        fs::rename(&staging, &source).expect("failed to move x264 source into place");
    }

    run(Command::new("./configure").current_dir(&source).args([
        "--enable-static",
        "--enable-pic",
        "--disable-cli",
        "--disable-opencl",
        "--disable-bashcompletion",
        "--enable-strip",
    ]));
    let jobs = env::var("NUM_JOBS").expect("Cargo must set NUM_JOBS");
    run(Command::new("make").current_dir(&source).args(["-j", &jobs, "libx264.a"]));

    println!("cargo:rustc-link-search=native={}", source.display());
    println!("cargo:rustc-link-lib=static=x264");
    if env::var("CARGO_CFG_TARGET_FAMILY").as_deref() == Ok("unix") && env::var("CARGO_CFG_TARGET_VENDOR").as_deref() != Ok("apple") {
        println!("cargo:rustc-link-lib=m");
        println!("cargo:rustc-link-lib=pthread");
    }
}

fn run(command: &mut Command) {
    let status = command.status().unwrap_or_else(|error| panic!("failed to run {command:?}: {error}"));
    assert!(status.success(), "{command:?} failed: {status}");
}
