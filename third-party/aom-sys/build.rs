fn main() {
    let mut config = pkg_config::Config::new();
    if matches!(pkg_config::get_variable("aom", "blanket_static").as_deref(), Ok("1")) {
        config.statik(true);
    }
    config.atleast_version("3.15.3").probe("aom").expect("aom 3.15.3 must be available through pkg-config");
}
