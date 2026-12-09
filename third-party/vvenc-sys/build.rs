fn main() {
    let mut config = pkg_config::Config::new();
    if matches!(pkg_config::get_variable("libvvenc", "blanket_static").as_deref(), Ok("1")) {
        config.statik(true);
    }
    config.range_version("1.14.0"..="1.14.0").probe("libvvenc").expect("libvvenc 1.14.0 must be available through pkg-config");
}
