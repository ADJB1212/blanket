fn main() {
    let mut config = pkg_config::Config::new();
    if matches!(pkg_config::get_variable("x265", "blanket_static").as_deref(), Ok("1")) {
        config.statik(true);
    }
    config.atleast_version("4.3").probe("x265").expect("x265 4.3 must be available through pkg-config");
}
