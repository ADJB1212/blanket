# Blanket

**Image processing in Python. Pixel work in Rust.**

[![CI](https://github.com/ADJB1212/blanket/actions/workflows/CI.yml/badge.svg)](https://github.com/ADJB1212/blanket/actions/workflows/CI.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)
[![Source license: MIT](https://img.shields.io/badge/source_license-MIT-green)](LICENSE)
[![PyPI Downloads](https://static.pepy.tech/personalized-badge/pyblanket?period=total&units=INTERNATIONAL_SYSTEM&left_color=BLUE&right_color=BLACK&left_text=downloads)](https://pepy.tech/projects/pyblanket)

<p align="center">
    <img src="assets/benchmark.svg" width="800"/>
</p>

Blanket is for when you want to write `image.resize(...)` and get on with your
day. The API feels like Pillow, and Rust does the heavy lifting with SIMD kernels
and parallel execution. Open, transform, and save images on the CPU with no
runtime Python dependencies.

Start with a sideways photo. Give it a turn, fit it to a square, and save it
as a WebP thumbnail.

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

With Python **3.12+**, one install gets you going.

```sh
pip install pyblanket
```

For CPU work, you're ready to go. The same wheels include Metal on macOS and
CUDA on Linux. Ask for the GPU and Blanket raises an error if the hardware or
runtime is missing. See setup and diagnostics in the
[GPU guide](https://adjb1212.github.io/blanket-docs/gpu/).

## Capabilities

- **Reach for the familiar tools.** Resize, crop, draw, filter, enhance,
  composite, quantize, and gather image statistics through Pillow-shaped modules.
- **Reuse CPU processing plans.** `ImageBatch.ProcessingPlan` combines ordered
  8-bit point and tone lookups into one native pixel pass. Apply the same plan
  to multiple images or use it as a step in an `ImageBatch.Pipeline`.
- **Keep the extra bits.** Selected operations preserve 10/12/16-bit samples and
  float color. Resize and composite in linear light where supported.
- **Work with more than four bands.** `Image.stack(bands)` stores equal-sized
  single-band images with their original sample modes and depths. Use
  `select(indices)`, `reorder(indices)`, and `split()` to work with the planes.
  `statistics()` returns count, extrema, mean, and population variance per band.
- **Read and inspect scientific images.** Select FITS HDUs and planes with
  `ImageScientific`, render single-frame monochrome DICOM with window and
  level, and read GeoTIFF model and CRS tags with `ImageMetadata.get_geotiff()`.
  Scientific colormaps, Radon and Hough transforms, and color scopes operate on
  the resulting rasters and bands.
- **Generate textures and shapes.** `ImageProcedural.noise((512, 512), "fbm", seed=7)`
  creates a repeatable grayscale texture. The module also renders Gray-Scott
  patterns, Voronoi labels, L-systems, and signed distance fields.
- **Make room around the subject.** `image.seam_carve(size)` shrinks or enlarges
  images while favoring prominent color and alpha edges.
- **Polar resampling.** `image.polar(size, scaling="log")` unwraps
  radius into columns and angle into rows; `image.polar_map()` builds reusable
  linear or log-polar coordinate maps for sampling with constant, clamp,
  reflect, or wrap borders.
- **Flip through frames and pages.** Read GIF, WebP, APNG, and TIFF all at once
  or on demand. Write animations and multi-page PDFs.
- **Choose a TIFF layout.** Use `big_tiff=True` for 64-bit offsets and
  `tile_size=(width, height)` for tiled output. LZW and Deflate support
  horizontal prediction for integer samples and floating-point prediction
  for float samples.
- **Encode H.264, H.265, H.266, or AV1 video.** Pass an iterable of equal-sized images or
  a stacked pixel array to `Video.write(frames, "clip.mp4", fps=30)`. For a
  filesystem path, packets go to a temporary file during encoding. The finished
  MP4 replaces the destination on success.
  Stack arrays along the first axis in display order.
  For H.264, use `codec=Video.Codec.H264` with positive even dimensions,
  8-bit 4:2:0 output, and `crf` from 1 to 51. Lower values give higher quality.
  For 10-bit or 12-bit HEVC 4:2:0, pass `bit_depth=10` or `bit_depth=12`
  to `Video.encode()` or `Video.write()`. The linked x265 library must support
  the requested bit depth.
  Set `codec=Video.Codec.VVC` for H.266 or `codec=Video.Codec.AV1` for AV1. Pass a `Fraction` for
  an exact fractional frame rate. Use `Video.encode()` to keep the MP4 in
  memory. The returned video can also write to a
  binary stream or return MP4 bytes with `tobytes()`. Use
  `Video.write(frames, "clip.mp4", show_progress=True)` to display progress with
  tqdm. `Video.encode()` and `Video.write()` show a frame total when the input
  has a length. The encoded video's `write()` method also accepts
  `show_progress=True`. Pass `progress=callback` to
  receive checkpoints and return `False` to cancel. Source builds look up
  x264 0.165.3222, x265 4.3, libvvenc 1.14.0, and libaom 3.15.3 or newer via pkg-config.
  If x264 is unavailable, the build fetches a pinned revision and builds it with Make.
  If libvvenc or libaom is unavailable, the build fetches the pinned version with
  Git and compiles it with CMake and a C/C++ toolchain. The libaom source build
  also requires Perl and, on x86, NASM or Yasm.
- **Decode MP4 video.** Use `Video.iter_frames("clip.mp4")` to stream RGB
  Blanket images in display order, or load the video with
  `video = Video.decode("clip.mp4")` and access an image with `video.frames[0]`.
  Native H.264, H.265, H.266, and AV1 decoding works without NumPy or `ffmpeg`.
  The bundled OpenH264 decoder handles 8-bit 4:2:0 AVC tracks (`avc1` and `avc3`).
  Higher-depth videos decode to 16-bit RGB.
- **Color and metadata.** ICC transforms, HDR tone mapping, editable EXIF,
  XMP parsing, and metadata rewrites that leave the pixels alone.
- **Inspect sample bits.** `ImageOps.bit_plane()` visualizes a selected
  bit in one band. `ImageOps.extract_lsb()` and `ImageOps.embed_lsb()` read
  and write explicit test payloads in that band's least significant bits.
- **Make every byte count.** Tune JPEG encoding, transform coefficients without
  recompressing, or have Blanket search for a smaller encoding when you save.
  Set `return_report=True` on your compressor to inspect the selected settings,
  candidate sizes, measured error, and search time.
- **Progress and cancellation.** Pass `progress=callback` to receive checkpoint
  numbers starting at zero. Set `show_progress=True` on `open()`, `decode()`,
  `open_region()`, `load()`, `seek()`, `resize()`, or `seam_carve()` to show a tqdm
  checkpoint counter. For `Image.save()` and `Image.encode()`, set it on the compressor.
  If tqdm is unavailable, the operation proceeds without a display.
- **Quality scoring.** Native SSIM, MS-SSIM, and SSIMULACRA2 through
  `ImageMetrics`, preserving integer sample depth. Use
  `ImageMetrics.focus_measure` to rank frames by local sharpness.
- **Extract image geometry.** Trace Canny edges and marching-squares
  isolines, or locate Harris and FAST-9 corners at subpixel coordinates.
- **Restore and align images.** Fill small masked holes or deblur float images
  with a supplied point-spread kernel in `ImageFilter`. Use `ImageOps` to trim
  margins, deskew text, rectify page boundaries, or stitch two overlapping
  images with a projective warp and feathered blending.
- **Find the near-duplicates.** `ImageHash` provides average, difference,
  perceptual, color-distribution, and crop-resistant local-texture hashes with
  hexadecimal serialization and Hamming distance. Use
  `ImageHash.nearest_neighbors` to find matches within a Hamming radius and
  `ImageHash.group_hashes` to group hashes connected by matches.
  Use `ImageHash.cluster_images` to verify pHash candidates with native SSIM
  or SSIMULACRA2 before grouping images.
- **Set up the edit once.** Give `ImageBatch.Pipeline` a stack of images or file
  paths. It can run transforms in parallel and stream results in input order,
  with a cap on pending work. For training batches, compose random resized crop,
  affine, color jitter, and erase with an optional seed. Use
  `apply_with_replay`, `iter_with_replay`, or `map_with_replay` to get the
  sampled steps and transform boxes, keypoints, and label masks alongside images.
- **Prepare model inputs.** `ImageBatch.Letterbox` writes centered, aspect-preserving
  RGB or L inputs as CHW float32 tensors and reports the content box.
  `ImageBatch.TilePlan` writes NCHW patches with optional overlap and halo, then
  blends predictions back onto the source canvas with Hann or feather weights.
  Both support NumPy and CPU PyTorch.
- **Interop.** Array imports (including float16), fused NumPy/PyTorch exports,
  binary streams, perceptual hashes, a shared Pillow bridge, native capsules,
  and explicit Metal/CUDA pipelines.

Blanket is **alpha**. Mode and precision limits are operation-specific, the
API covers a subset of Pillow, and it is not a drop-in for `PIL` (yet). GPU paths
do not promise byte-exact Pillow output. Start with
[getting started](https://adjb1212.github.io/blanket-docs/usage/),
[sample precision](https://adjb1212.github.io/blanket-docs/high-bit-depth/), and
[Pillow interoperability](https://adjb1212.github.io/blanket-docs/pillow-interop/).

## Arrow, Polars and DuckDB

Install `pyarrow>=24` and optionally `polars>=2` or `duckdb>=2`.
`ImageArrow.to_arrow(images)` returns a nullable struct column. Each row
stores mode, width, height, bit depth, palette mode, palette and packed pixels.
Images can differ in size and mode. The snapshot covers the current frame and
excludes file metadata and `image.info`, including transparency keys.

For equal-size images with the same mode and depth, `tensor=True` exposes
`pixels` as a fixed-size numeric array in row-major, channels-last order.
Polars and DuckDB can then operate directly on the samples.

```python
import polars as pl
from blanket import Image, ImageArrow

images = [Image.frombytes("L", (2, 1), b"\x01\x02"), None, Image.new("L", (2, 1), 5)]
frame = ImageArrow.to_polars(images, tensor=True).to_frame()
image = pl.col("image")
pixels = image.struct.field("pixels")
flipped = frame.filter(image.struct.field("width") == 2).select(image.struct.with_fields(pixels=pixels.arr.reverse()))
restored = list(ImageArrow.from_polars(flipped["image"]))

relation = ImageArrow.to_duckdb(images, tensor=True)
total = relation.filter("image.width = 2").aggregate("sum(list_sum(image.pixels))")
assert total.fetchall() == [(13,)]
```

`from_arrow`, `from_polars` and `from_duckdb` yield independent images and
preserve nulls as `None`. For a standalone Arrow fixed-shape tensor column,
use `ImageArrow.to_tensor(images)` and `ImageArrow.from_tensor(column, mode)`.
The shape is HW or HWC. Supply `bit_depth=10` or `12` for reduced-precision
uint16 samples. Standalone tensors carry palette indices only. Tensor export
requires at least one non-null, nonempty image and byte-aligned little-endian
samples. Use the default binary column for modes `1` and `I;16B`.

## Supported formats

| Support        | Formats                                                                                                                                |
| -------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| Read and write | PNG/APNG, JPEG, JPEG XL, TIFF, OpenEXR, WebP, AVIF, HEIC/HEIF, BMP, GIF, ICO, Netpbm/PAM, TGA, QOI, JPEG 2000, PCX, SGI, XBM, XPM, MSP |
| Read only      | DDS, EPS, FITS, SPIDER, Pixar, Sun raster                                                                                              |
| Write only     | PDF, PALM                                                                                                                              |
| Read and trace | SVG                                                                                                                                    |

The file extension only tells part of the story. Support also depends on mode,
depth, and the codec backends in your build. EPS needs Ghostscript. TIFF writes
a single page, while PDF can write many.
Curious what your build can handle? Run `features.blanketinfo()`. For encoder
settings and limits, see the
[format guide](https://adjb1212.github.io/blanket-docs/formats/).

JPEG saves keep EXIF and ICC profiles. Pass `xmp=image.info.get("xmp")` if
you want XMP to come along. Retention rules and pixel-preserving edits are
in the [metadata guide](https://adjb1212.github.io/blanket-docs/metadata/).
Use `ImageMetadata.get_c2pa("photo.jpg")` to inspect embedded Content
Credentials in JPEG, PNG, WebP, HEIF, and AVIF. The report includes the active
manifest label, COSE algorithm, signer certificate chain, and encoded
assertions. Inspection is read-only and reports unverified metadata.

## Runtime configuration

Use `blanket.config` to change process-wide settings before starting work.

```python
from blanket import config

config.set_max_image_pixels("10M")
config.set_max_gpu_pixels(50_000_000)
config.set_max_decoded_bytes("2GiB")
config.set_decode_profile("strict")
config.enable_determinism()

# Process images here.

config.disable_determinism()
config.reset()  # Restore all settings to their import-time values.
```

Limits accept positive integers or whole-number strings. Suffixes ignore
case. `K` means thousand, `M` million, and `B` or `G` billion. Video also
accepts decimal bytes (`1GB` = 1,000,000,000) and binary bytes
(`1GiB` = 1,073,741,824).

- `set_decode_profile("strict")` makes `Image.open()` and `Image.decode()`
  reject truncated containers and unexpected optional chunks in JPEG,
  PNG/APNG, GIF, and WebP. Strict mode loads still images immediately.
  `"permissive"` restores the default recovery behavior.
  Use `config.get_decode_profile()` to read the current setting.
- `set_max_image_pixels` sets a hard decode limit for images and cumulative
  sequence pixels. It also sets `Image.MAX_IMAGE_PIXELS` to the same value.
  By default Blanket warns above 89,478,485 pixels and rejects above
  178,956,970. The largest configurable limit is 4,294,967,295 pixels.
- `set_max_gpu_pixels` limits GPU images and batches. The default is
  178,956,970 pixels. GPU indexing allows up to 1,073,741,823 pixels.
- `set_max_decoded_bytes` limits fully decoded videos (default 5 GiB).
  Use `Video.iter_frames()` to stream frames outside this budget.

Codec and device limits still apply. Raising limits increases potential
memory use. Configure them before starting concurrent operations.

### Deterministic execution

Call `config.enable_determinism()` or set `BLANKET_DETERMINISTIC=1` before
starting Python. Check the current mode with `config.is_deterministic()`.
Blanket works through pixel partitions and compression
candidates in serial order. `ImageBatch.Pipeline` takes sources one
at a time in input order, even when given a larger `max_workers`. Each call to
`image.effect_spread()` or `ImagePalette.random()` starts from the same seed.
Built-in batch augmentations use a repeatable seed when one is omitted.

```sh
BLANKET_DETERMINISTIC=1 python process_images.py
```

Serial execution can be slower. Use the same Blanket build, platform, codec
backends, inputs, and options when comparing results. GPU execution, worker
scheduling internal to codecs without thread controls, and randomness inside
user-supplied pipeline steps are outside this setting.

## Development

Source builds use the nightly Rust toolchain pinned in `rust-toolchain.toml`
for portable SIMD. Install the
[native prerequisites](https://adjb1212.github.io/blanket-docs/development/), then:

```sh
uv sync --no-install-project --dev
uv run --no-sync maturin develop -G dev --uv
uv run --no-sync pytest tests/test_api.py
uv run --no-sync scripts/verify_behavior.py
```

Follow a pixel into [`crates/`](crates/) for native code, or start in
[`python/blanket/`](python/blanket/) for the public API. Add a focused regression
test in [`tests/`](tests/) with your fix or feature. For build options, see the
[development guide](https://adjb1212.github.io/blanket-docs/development/).
If you're bringing a stopwatch, use a release build and follow the
[benchmark guide](https://adjb1212.github.io/blanket-docs/benchmarking/).

## License

Original source is [MIT](LICENSE). Official wheels bundle GPL components and
ship as GPL-3.0-or-later, with third-party notices and license texts.
Details are in [distribution licenses](THIRD_PARTY_LICENSES.md).
