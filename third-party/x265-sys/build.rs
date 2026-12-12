use std::path::PathBuf;
use std::process::Command;
use std::{env, fs};

const LIB: &str = "x265";
const VERSION: &str = "4.3";
const REPO: &str = "https://github.com/Multicorewareinc/x265.git";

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
    let source = out_dir.join(format!("x265-{VERSION}"));
    if !source.is_dir() {
        let staging = out_dir.join("x265-clone");
        if staging.exists() {
            fs::remove_dir_all(&staging).expect("failed to remove incomplete x265 clone");
        }
        run(Command::new("git").args(["clone", "--depth", "1", "--branch", VERSION, REPO]).arg(&staging));
        fs::rename(&staging, &source).expect("failed to move x265 source into place");
    }

    let jobs = env::var("NUM_JOBS").expect("Cargo must set NUM_JOBS");
    for depth in [12, 10, 8] {
        let build = source.join(format!("build-{depth}"));
        let mut configure = Command::new("cmake");
        configure.arg("-S").arg(source.join("source")).arg("-B").arg(&build).args([
            "-G",
            "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DCMAKE_POSITION_INDEPENDENT_CODE=ON",
            "-DENABLE_SHARED=OFF",
            "-DBUILD_SHARED_LIBS=OFF",
            "-DENABLE_CLI=OFF",
        ]);
        if depth == 8 {
            configure.args(["-DHIGH_BIT_DEPTH=OFF", "-DLINKED_10BIT=ON", "-DLINKED_12BIT=ON"]);
            configure.arg(format!("-DEXTRA_LIB={0}/build-10/libx265.a;{0}/build-12/libx265.a", source.display()));
        } else {
            configure.args(["-DHIGH_BIT_DEPTH=ON", "-DENABLE_HDR10_PLUS=ON", "-DEXPORT_C_API=OFF"]);
            configure.arg(if depth == 12 { "-DMAIN12=ON" } else { "-DMAIN12=OFF" });
        }
        run(&mut configure);
        run(Command::new("cmake").arg("--build").arg(&build).args(["--parallel", &jobs]));
    }

    // CMake's static target does not include the linked high-depth archives.
    let archive = source.join("libx265.a");
    if archive.exists() {
        fs::remove_file(&archive).expect("failed to remove old x265 archive");
    }
    run(Command::new("llvm-ar").current_dir(&source).args(["qcLs", "libx265.a", "build-8/libx265.a", "build-10/libx265.a", "build-12/libx265.a"]));

    println!("cargo:rustc-link-search=native={}", source.display());
    println!("cargo:rustc-link-lib=static=x265");
    // Use CMake's detected C++ runtime and optional libraries even without pkg-config.
    let metadata = fs::read_to_string(source.join("build-8/x265.pc")).expect("failed to read generated x265.pc");
    let private = metadata.lines().find_map(|line| line.strip_prefix("Libs.private:")).expect("missing x265 private libraries");
    for lib in private.split_whitespace().filter_map(|flag| flag.strip_prefix("-l")) {
        println!("cargo:rustc-link-lib={lib}");
    }
}

fn run(command: &mut Command) {
    let status = command.status().unwrap_or_else(|error| panic!("failed to run {command:?}: {error}"));
    assert!(status.success(), "{command:?} failed: {status}");
}
