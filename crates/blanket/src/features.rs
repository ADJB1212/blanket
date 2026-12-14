use pyo3::prelude::*;

#[pyfunction]
pub(crate) fn _feature_info(feature: &str) -> Option<(bool, Option<String>)> {
    let version = match feature {
        "blanket" => Some(env!("CARGO_PKG_VERSION").to_owned()),
        "png" => Some(format!("png {}", env!("BLANKET_BACKEND_PNG"))),
        "jpg" | "libjpeg_turbo" => Some(format!("turbojpeg {}", env!("BLANKET_BACKEND_TURBOJPEG"))),
        "libtiff" => Some(format!("tiff {}", env!("BLANKET_BACKEND_TIFF"))),
        "exr" => Some(format!("exr {}", env!("BLANKET_BACKEND_EXR"))),
        "gif" => Some(format!("gif {}", env!("BLANKET_BACKEND_GIF"))),
        "svg" => Some(format!("resvg {}", env!("BLANKET_BACKEND_RESVG"))),
        "bmp" | "ico" | "ppm" | "pam" | "tga" | "dds" | "qoi" => Some(format!("image {}", env!("BLANKET_BACKEND_IMAGE"))),
        "jpg_2000" => Some(blanket_codec_jpeg2000::backend_version()),
        "eps" => return Some((blanket_codec_extended::ghostscript_available(), None)),
        "avif" => Some(format!("{}; dav1d {}", blanket_codecs::avif_encoder_version(), env!("BLANKET_BACKEND_DAV1D"))),
        "jxl" => Some(blanket_codecs::jxl_backend_version()),
        "webp" => Some(blanket_codecs::webp_backend_version()),
        "littlecms2" => Some(blanket_cms::littlecms_version()),
        "libheif" | "heif" | "heif_decoder" | "heif_encoder" => {
            let backend = blanket_codecs::heif_backend_info();
            let available = match feature {
                "libheif" => true,
                "heif_decoder" => backend.decode,
                "heif_encoder" => backend.encode,
                _ => backend.decode && backend.encode,
            };
            return Some((available, available.then_some(backend.version)));
        }
        "pdf" | "pcx" | "sgi" | "xbm" | "xpm" | "fits" | "dicom" | "spider" | "pixar" | "msp" | "palm" | "sun" => None,
        "pil" | "tkinter" | "freetype2" | "zlib" | "raqm" | "fribidi" | "harfbuzz" | "mozjpeg" | "zlib_ng" | "libimagequant" | "xcb" => {
            return Some((false, None));
        }
        _ => return None,
    };
    Some((true, version))
}
