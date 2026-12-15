/*
 * This file is part of jpegxl-rs.
 *
 * jpegxl-rs is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * jpegxl-rs is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with jpegxl-rs.  If not, see <https://www.gnu.org/licenses/>.
 */

#![cfg_attr(coverage_nightly, feature(coverage_attribute))]

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

const TAG: &str = concat!("v", env!("CARGO_PKG_VERSION"));
const REPO: &str = "https://github.com/libjxl/libjxl.git";

fn run_git(command: &mut Command) {
    let status = command.status().expect("failed to run git for libjxl");
    assert!(status.success(), "{command:?} exited with {status}");
}

fn source_dir(local: Option<PathBuf>) -> PathBuf {
    if let Some(path) = local {
        return path;
    }

    let source = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo output directory")).join(format!("libjxl-{TAG}"));
    if !source.join(".git").is_dir() {
        run_git(Command::new("git").args(["clone", "--depth", "1", "--branch", TAG, REPO]).arg(&source));
    }
    run_git(Command::new("git").current_dir(&source).args([
        "submodule",
        "update",
        "--init",
        "--depth",
        "1",
        "--",
        "third_party/brotli",
        "third_party/highway",
        "third_party/lcms",
        "third_party/skcms",
    ]));
    source
}

fn cpp_runtime(os: &str, vendor: &str, environment: &str, abi: &str) -> Option<&'static str> {
    match (os, vendor, environment, abi) {
        (_, "apple", _, _) | ("freebsd", _, _, _) | ("windows", _, "gnu", "llvm") => Some("c++"),
        ("linux", _, _, _) | ("windows", _, "gnu", _) => Some("stdc++"),
        _ => None,
    }
}

#[cfg_attr(coverage_nightly, coverage(off))]
/// Builds the JPEG XL library.
///
/// # Panics
///
/// Panics if the sources cannot be obtained or the build fails.
pub fn build() {
    let source = source_dir(env::var_os("DEP_JXL_PATH").map(PathBuf::from));
    assert!(source.is_dir(), "Source directory {} does not exist", source.display());

    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let source = env::current_dir().expect("build script working directory").join(source);
    let jobs = env::var("NUM_JOBS").expect("Cargo must set NUM_JOBS");
    println!("cargo:rerun-if-env-changed=DEP_JXL_PATH");
    println!("cargo:rerun-if-changed={}", root.join("CMakeLists.txt").display());
    println!("cargo:rerun-if-changed={}", source.display());
    let prefix = cmake::Config::new(root)
        .profile("Release")
        .define("CMAKE_POSITION_INDEPENDENT_CODE", "ON")
        .define("LIBJXL_SOURCE_DIR", source)
        .env("CMAKE_BUILD_PARALLEL_LEVEL", jobs)
        .build();

    let target_os = env::var("CARGO_CFG_TARGET_OS").expect("Cargo target OS");
    let target_env = env::var("CARGO_CFG_TARGET_ENV").expect("Cargo target environment");
    let target_vendor = env::var("CARGO_CFG_TARGET_VENDOR").expect("Cargo target vendor");

    let lib_dir = [prefix.join("lib"), prefix.join("lib64")]
        .into_iter()
        .find(|dir| dir.is_dir())
        .unwrap_or_else(|| panic!("Could not find lib or lib64 in {}", prefix.display()));
    println!("cargo:rustc-link-search=native={}", lib_dir.display());

    for library in ["jxl", "jxl_cms", "jxl_threads", "hwy", "brotlidec", "brotlienc", "brotlicommon"] {
        println!("cargo:rustc-link-lib=static={library}");
    }

    let target_abi = env::var("CARGO_CFG_TARGET_ABI").unwrap_or_default();
    if let Some(runtime) = cpp_runtime(&target_os, &target_vendor, &target_env, &target_abi) {
        println!("cargo:rustc-link-lib={runtime}");
    }
}
