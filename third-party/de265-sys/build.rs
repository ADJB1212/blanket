fn main() {
    println!("cargo:rerun-if-env-changed=LIBDE265_STATIC");
    println!("cargo:rerun-if-env-changed=PKG_CONFIG_PATH");
    println!("cargo:rerun-if-env-changed=PKG_CONFIG_LIBDIR");
    let mut config = pkg_config::Config::new();
    if matches!(pkg_config::get_variable("libde265", "blanket_static").as_deref(), Ok("1")) || std::env::var("LIBDE265_STATIC").as_deref() == Ok("1")
    {
        config.statik(true);
    }
    config.atleast_version("1.0").probe("libde265").expect("libde265 must be available through pkg-config");
}
