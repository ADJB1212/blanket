use std::env;
use std::process::Command;

const VERSION: &str = "1.6.0";

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo:rerun-if-changed=build.rs");
    if cfg!(feature = "force-build") {
        return build_from_source();
    }

    if cfg!(feature = "fallback") {
        let libraries = ["libwebpmux", "libwebpdemux", "libwebp"];
        let mut config = pkg_config::Config::new();
        config.range_version(VERSION..=VERSION);
        // Avoid emitting partial system link flags before falling back.
        config.cargo_metadata(false);
        if libraries.iter().all(|name| config.probe(name).is_ok()) {
            config.cargo_metadata(true);
            for name in libraries {
                config.probe(name)?;
            }
            return Ok(());
        }
    } else if cfg!(feature = "system-dylib") {
        pkg_config::Config::new().probe("libwebp")?;
        return Ok(());
    }

    build_from_source()
}

fn build_from_source() -> Result<(), Box<dyn std::error::Error>> {
    let tag = format!("v{VERSION}");
    let out = std::path::PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"));
    let source = out.join(format!("libwebp-{tag}"));
    if !source.is_dir() {
        let checkout = out.join("libwebp-clone");
        if checkout.exists() {
            std::fs::remove_dir_all(&checkout)?;
        }
        let status = Command::new("git")
            .args(["clone", "--depth", "1", "--branch", &tag])
            .arg("https://chromium.googlesource.com/webm/libwebp")
            .arg(&checkout)
            .status()
            .map_err(|err| format!("failed to run git clone for libwebp: {err}"))?;
        if !status.success() {
            return Err(format!("git clone for libwebp {tag} failed with {status}").into());
        }
        std::fs::rename(checkout, &source)?;
    }
    println!("cargo:warning=building libwebp {tag} from source");
    let jobs = env::var("NUM_JOBS").expect("Cargo must set NUM_JOBS");
    let install = cmake::Config::new(&source)
        .out_dir(out.join(format!("libwebp-build-{tag}")))
        .profile("Release")
        .define("CMAKE_INSTALL_LIBDIR", "lib")
        .define("CMAKE_POSITION_INDEPENDENT_CODE", "ON")
        .define("BUILD_SHARED_LIBS", "OFF")
        .define("WEBP_ENABLE_SIMD", "ON")
        .define("WEBP_USE_THREAD", "ON")
        .define("WEBP_BUILD_ANIM_UTILS", "OFF")
        .define("WEBP_BUILD_CWEBP", "OFF")
        .define("WEBP_BUILD_DWEBP", "OFF")
        .define("WEBP_BUILD_GIF2WEBP", "OFF")
        .define("WEBP_BUILD_IMG2WEBP", "OFF")
        .define("WEBP_BUILD_VWEBP", "OFF")
        .define("WEBP_BUILD_LIBWEBPMUX", "ON")
        .define("WEBP_BUILD_WEBPMUX", "OFF")
        .define("WEBP_BUILD_EXTRAS", "OFF")
        .define("WEBP_BUILD_WEBPINFO", "OFF")
        .define("WEBP_BUILD_WEBP_JS", "OFF")
        .define("WEBP_BUILD_FUZZTEST", "OFF")
        .env("CMAKE_BUILD_PARALLEL_LEVEL", jobs)
        .build();

    println!("cargo:rustc-link-search=native={}", install.join("lib").display());
    let prefix = if env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") { "lib" } else { "" };
    for library in ["webpmux", "webpdemux", "webp", "sharpyuv"] {
        println!("cargo:rustc-link-lib=static={prefix}{library}");
    }
    Ok(())
}
