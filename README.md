# Blanket

**Image processing in Python. Pixel work in Rust.**

[![CI](https://github.com/ADJB1212/blanket/actions/workflows/CI.yml/badge.svg)](https://github.com/ADJB1212/blanket/actions/workflows/CI.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)
[![Source license: MIT](https://img.shields.io/badge/source_license-MIT-green)](LICENSE)
[![PyPI Downloads](https://static.pepy.tech/personalized-badge/pyblanket?period=total&units=INTERNATIONAL_SYSTEM&left_color=BLUE&right_color=BLACK&left_text=downloads)](https://pepy.tech/projects/pyblanket)

<p align="center">
    <img src="assets/benchmark.svg" width="800"/>
</p>

If you’ve used Pillow, you’ll feel right at home. You write Python. Blanket
puts Rust, SIMD, and multiple CPU cores to work on the pixels. The CPU path
has no runtime Python dependencies.

Let’s make a thumbnail. Your phone knows which way is up, but sometimes it
leaves that detail in the EXIF metadata.

```python
from blanket import Image, ImageOps

with Image.open("photo.jpg") as image:
    upright = ImageOps.exif_transpose(image)
    thumbnail = ImageOps.fit(upright, (256, 256), method=Image.Resampling.LANCZOS)
    thumbnail.save("thumbnail.webp", quality=85)
```

[Documentation](https://adjb1212.github.io/blanket-docs/) ·
[API reference](https://adjb1212.github.io/blanket-docs/Image/) ·
[Examples](examples/) ·
[Roadmap](ROADMAP.md) ·
[Issues](https://github.com/ADJB1212/blanket/issues)

## Installation

With **Python 3.12+**, you’re one command away.

```sh
pip install pyblanket
```

That’s it for CPU work. The same wheels include Metal on macOS and CUDA on
Linux. You choose when to use the GPU. If the hardware or runtime is missing,
Blanket raises an error. See the
[GPU guide](https://adjb1212.github.io/blanket-docs/gpu/).

**Blanket is in beta.** If you’re coming from Pillow, check the
[interoperability guide](https://adjb1212.github.io/blanket-docs/pillow-interop/)
to see which parts of the API we support. Modes and
[precision](https://adjb1212.github.io/blanket-docs/high-bit-depth/) vary by
operation, and GPU results can differ from Pillow’s.
[Get started with Blanket](https://adjb1212.github.io/blanket-docs/usage/).

## Capabilities

### Editing and rendering

- **Image operations.** Resize, crop, draw, filter, enhance, composite,
  quantize, and compute image statistics.
- **Contact sheets and sprite atlases.** `ImageOps.contact_sheet()` arranges
  images in a grid. `ImageOps.sprite_atlas()` packs them into shelves. Both
  return the image and crop boxes in input order.
- **Precision.** Selected operations preserve 10/12/16-bit samples and float
  color, with linear-light resizing and compositing where supported.
- **Content-aware resizing.** Need a narrower photo without cropping out
  Uncle Ed? `image.seam_carve(size)` shrinks or enlarges images while
  favoring prominent color and alpha edges.
- **Polar resampling.** `image.polar()` maps radius to columns and angle to
  rows. Reuse linear or log-polar maps from `image.polar_map()` with constant,
  clamp, reflect, or wrap borders.
- **Procedural graphics.** `ImageProcedural` generates seeded grayscale noise
  (including fBm), Gray-Scott patterns, Voronoi labels, L-systems, and signed
  distance fields.
- **Restoration and alignment.** `ImageFilter` fills small masked holes and
  deblurs float images with a point-spread kernel. `ImageOps` trims margins,
  deskews text, rectifies pages, and stitches overlapping images with
  projective warping and feathered blending.

### Analysis and scientific imaging

- **Multiband images.** `Image.stack(bands)` combines equal-sized planes,
  preserving mode and depth even beyond four bands. Select, reorder, or
  split planes. `statistics()` reports count, extrema, mean, and population
  variance per band.
- **Scientific imaging.** `ImageScientific` selects FITS HDUs and planes and
  renders single-frame monochrome DICOM with window and level.
  `ImageMetadata.get_geotiff()` reads model and CRS tags. Analysis tools include
  scientific colormaps, Radon and Hough transforms, and color scopes.
- **Sample bits.** `ImageOps.bit_plane()` visualizes one band’s selected bit.
  `extract_lsb()` and `embed_lsb()` read and write test payloads.
- **Quality and focus.** `ImageMetrics` computes native SSIM, MS-SSIM, and
  SSIMULACRA2 at the original integer depth. `focus_measure()` ranks local sharpness.
- **Geometry.** Trace Canny edges and marching-squares isolines. Locate
  Harris and FAST-9 corners with subpixel precision.
- **Near-duplicates.** Compare `final.jpg`, `final-2.jpg`, and
  `final-actually-final.jpg`. `ImageHash` supports average, difference, perceptual,
  color-distribution, and crop-resistant local-texture hashes, hex serialization,
  and Hamming distance. Find radius matches with `nearest_neighbors()`, group
  connected matches with `group_hashes()`, or verify pHash candidates with
  SSIM or SSIMULACRA2 using `cluster_images()`.

### Files, color, and video

- **Frames and pages.** Read GIF, WebP, APNG, and TIFF eagerly or on demand.
  Hold, duplicate, reverse, and retime frames or preview playback with
  `ImageSequence.contact_sheet()`. Write animations and multi-page PDFs.
- **TIFF layout.** Use `big_tiff=True` for 64-bit offsets and `tile_size` for
  tiled output. LZW and Deflate support horizontal prediction for integers
  and floating-point prediction for floats.
- **Color and metadata.** Apply ICC transforms and HDR tone mapping, edit
  EXIF, parse XMP, and rewrite metadata without changing pixels.
- **Compression.** Tune JPEG settings, transform coefficients without
  recompression, or let Blanket search for a smaller file on save. Set
  `return_report=True` on the compressor to see the winning settings,
  candidate sizes, measured error, and search time.
- **MP4 encoding.** `Video.write()` accepts equal-sized images or frame-first
  arrays in display order. Write H.264, H.265, H.266, or AV1 to a stream or
  replace a file on success. `Video.encode()` keeps the MP4 in memory for
  `write()` or `tobytes()`. Use `Fraction` for exact frame rates. H.264 requires
  positive even dimensions and outputs 8-bit 4:2:0 (`crf` 1–51, lower is
  higher quality). Compatible x265 builds also support 10/12-bit HEVC 4:2:0
  via `bit_depth`.
- **MP4 decoding.** Stream RGB images in display order with `Video.iter_frames()`
  or load `Video.decode(...).frames`. All four codecs work without NumPy or
  FFmpeg. OpenH264 handles 8-bit 4:2:0 AVC (`avc1` and `avc3`). Higher depths
  decode to 16-bit RGB.

### Pipelines and interoperability

- **CPU processing plans.** `ImageBatch.ProcessingPlan` fuses ordered 8-bit
  point and tone lookups into one native pass. Reuse plans across images or
  within a pipeline.
- **Batch processing.** `ImageBatch.Pipeline` processes images or paths in
  parallel, bounds pending work, and streams results in order. Seed random resized
  crops, affine transforms, color jitter, and erasing. Replay sampled steps
  on boxes, keypoints, and label masks with `apply_with_replay`,
  `iter_with_replay`, or `map_with_replay`.
- **Model inputs.** `ImageBatch.Letterbox` centers RGB or L images at their
  original aspect ratio and returns CHW float32 tensors and content boxes.
  `ImageBatch.TilePlan` creates NCHW patches with optional overlap and halo,
  then blends predictions with Hann or feather weights. Both support NumPy
  and CPU PyTorch.
- **Interoperability.** Import arrays including float16, use fused NumPy/PyTorch
  exports, binary streams, perceptual hashes, a shared Pillow bridge, native
  capsules, and explicit Metal/CUDA pipelines.
- **Progress and cancellation.** `progress=callback` receives checkpoints
  starting at zero. Return `False` to cancel. With tqdm installed,
  `show_progress=True` displays progress for `open()`, `decode()`, `open_region()`,
  `load()`, `seek()`, `resize()`, `seam_carve()`, and video encoding and writing.
  Video shows frame totals when known. For `Image.save()` and `Image.encode()`,
  set progress on the compressor.

## Arrow, Polars and DuckDB

Install `pyarrow>=24` and optionally `polars>=2` or `duckdb>=2`.

- **Mixed images.** `ImageArrow.to_arrow()`, `to_polars()`, and `to_duckdb()`
  store nullable structs with mode, dimensions, bit depth, palette mode,
  palette, and packed pixels. Only the current frame is stored. File metadata
  and `image.info` (including transparency keys) are excluded.
- **Numeric samples.** For matching dimensions, mode, and depth, `tensor=True`
  exposes fixed-size, row-major, channels-last pixels for direct queries.
  `from_arrow()`, `from_polars()`, and `from_duckdb()` return independent images
  and preserve nulls as `None`.
- **Standalone tensors.** `ImageArrow.to_tensor()` and `from_tensor(column, mode)`
  use HW or HWC shapes. Specify `bit_depth=10` or `12` for reduced-precision
  uint16. Indexed tensors store only palette indices.

Tensor export requires at least one non-null, nonempty image and byte-aligned
little-endian samples. Use binary storage for `1` and `I;16B`.

## Supported formats

| Support        | Formats                                                                                                                                |
| -------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| Read and write | PNG/APNG, JPEG, JPEG XL, TIFF, OpenEXR, WebP, AVIF, HEIC/HEIF, BMP, GIF, ICO, Netpbm/PAM, TGA, QOI, JPEG 2000, PCX, SGI, XBM, XPM, MSP |
| Read only      | DDS, EPS, FITS, SPIDER, Pixar, Sun raster                                                                                              |
| Write only     | PDF, PALM                                                                                                                              |
| Read and trace | SVG                                                                                                                                    |

What can your build open? Run `features.blanketinfo()` and check the
[format guide](https://adjb1212.github.io/blanket-docs/formats/) for mode,
depth, and backend limits.
EPS requires Ghostscript. TIFF output is single-page.

JPEG saves retain EXIF and ICC. Pass `xmp=image.info.get("xmp")` to retain XMP.
`ImageMetadata.get_c2pa()` reads Content Credentials from JPEG, PNG, WebP,
HEIF, and AVIF, including the active manifest label, COSE algorithm, signer
certificate chain, and encoded assertions. It does not verify authenticity.
See the [metadata guide](https://adjb1212.github.io/blanket-docs/metadata/).

## Runtime configuration

Set process-wide options before starting concurrent work.

```python
from blanket import config

config.set_max_image_pixels("10M")
config.set_max_gpu_pixels(50_000_000)
config.set_max_decoded_bytes("2GiB")
config.set_decode_profile("strict")
config.set_lazy_loading(True)
config.set_frame_cache_size(4)
```

| Setting        | Behavior                                                                                                                                                                                              |
| -------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Decode profile | `"strict"` loads stills immediately and checks JPEG, PNG/APNG, GIF, and WebP for truncation and unexpected chunks. `"permissive"` (default) allows recovery. Read with `config.get_decode_profile()`. |
| Image pixels   | Applies to single images and cumulative sequence pixels. Defaults warn above 89,478,485 and reject above 178,956,970. Setting a limit also sets `Image.MAX_IMAGE_PIXELS`. Maximum 4,294,967,295.      |
| GPU pixels     | Images and batches default to 178,956,970 pixels. Maximum 1,073,741,823.                                                                                                                              |
| Decoded video  | Defaults to 5 GiB. `Video.iter_frames()` streams outside this budget.                                                                                                                                 |

Limits accept positive integers or whole-number strings with case-insensitive
suffixes (`K` thousand, `M` million, `B` or `G` billion). Video also accepts decimal
and binary units such as `GB` and `GiB`. Higher limits can increase memory use.
Codec and device limits still apply. `config.reset()` restores import-time settings.

### Deterministic execution

Use `config.enable_determinism()` or set `BLANKET_DETERMINISTIC=1` before
starting Python. Check with `config.is_deterministic()` and disable with
`config.disable_determinism()`.

Pixel partitions, compression candidates, and batch inputs run serially,
regardless of `max_workers`. `image.effect_spread()`, `ImagePalette.random()`,
and built-in batch augmentations use repeatable default seeds.

Outside deterministic mode, CPU operations split work across threads once a
buffer reaches 256 KiB. Tune this with `config.set_min_parallel_bytes()`.

Serial execution can be slower. Compare results on the same build, platform,
codecs, inputs, and options. GPU work, internal codec scheduling without
thread controls, and user-defined randomness are outside this setting.

## Development

Install the [native prerequisites](https://adjb1212.github.io/blanket-docs/development/)
and use the nightly Rust toolchain pinned in `rust-toolchain.toml` for portable SIMD.

```sh
uv sync --no-install-project --dev
uv run --no-sync maturin develop -G dev --uv
uv run --no-sync pytest tests/test_api.py
uv run --no-sync scripts/verify_behavior.py
```

Following a pixel through the code? Start in [python/blanket/](python/blanket/)
for the public API and [crates/](crates/) for the native work. If you’re
fixing a bug, give it a permanent home in [tests/](tests/).
Use a release build for [benchmarks](https://adjb1212.github.io/blanket-docs/benchmarking/).

<details>
<summary>Video build dependencies</summary>

Source builds use pkg-config to find x264 0.165.3222, x265 4.3, libvvenc 1.14.0,
and libaom 3.15.3 or newer. Missing x264 builds from a pinned revision with
Make. Missing libvvenc or libaom builds from pinned sources with Git, CMake,
and a C/C++ toolchain. libaom also needs Perl and, on x86, NASM or Yasm.

</details>

## License

Original source is [MIT](LICENSE). Official wheels bundle GPL components and
ship as GPL-3.0-or-later, with third-party notices and license texts.
Details are in [distribution licenses](THIRD_PARTY_LICENSES.md).
