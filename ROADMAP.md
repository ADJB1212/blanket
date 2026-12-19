# Roadmap

Blanket's path from a focused Pillow-shaped library to a full drop-in
replacement — and beyond.

Each phase builds on the previous one. Items within a phase are roughly ordered
by priority but can ship independently.

---

## Phase 0 — Complete

The foundation is in place: native Rust pixel kernels with SIMD and parallel
execution, a Pillow-shaped Python API across seven modules, and read/write
support for eleven image formats.

### Modules

- [x] `Image` — constructors, conversions, pixel access, transforms, compositing, save
- [x] `ImageOps` — all 18 operations including `exif_transpose`
- [x] `ImageChops` — 18 channel operations (arithmetic, blend modes, utility)
- [x] `ImageEnhance` — Color, Contrast, Brightness, Sharpness
- [x] `ImageFilter` — convolution kernels, rank filters, blurs, unsharp mask, `Color3DLUT`
- [x] `ImageStat` — per-band statistics (extrema, mean, median, stddev, etc.)
- [x] `ImagePalette` — palette creation, loading, and manipulation
- [x] `Compressor` — lossless and lossy save-time optimization (Blanket extra)

### Modes

- [x] `L` (8-bit grayscale)
- [x] `RGB` (8-bit truecolor)
- [x] `RGBA` (8-bit truecolor with alpha)
- [x] `P` (indexed palette, via quantization)
- [x] High bit depth (10, 12, 16-bit) for storage, conversion, crop, transpose, resize

### Formats

- [x] PNG, JPEG, JPEG XL, TIFF, WebP, AVIF, HEIC/HEIF, BMP, GIF, ICO (read/write)
- [x] PDF (write-only)

### Core Capabilities

- [x] CPU resize with all eight Pillow 13 `Resampling` filters, including MKS2013/MKS2021
- [x] Affine, perspective, quad, extent, and mesh transforms
- [x] Arbitrary-angle rotation
- [x] Alpha compositing, paste with mask, blend
- [x] Quantization (median cut, max coverage, fast octree) with dithering
- [x] EXIF/XMP orientation detection and correction
- [x] `fromarray` / `tobytes` / NumPy interop
- [x] `to_pillow()` explicit bridge

---

## Phase 1 — Mode Parity — Complete

Add the missing Pillow image modes so that code written for Pillow can work
unchanged. Each new mode needs storage, conversion to/from existing modes,
pixel access, and compatibility across existing operations.

- [x] `1` — bilevel (1-bit per pixel, packed or unpacked)
- [x] `LA` — grayscale with alpha
- [x] `PA` — indexed palette with alpha
- [x] `I` — 32-bit signed integer pixels
- [x] `I;16` / `I;16L` / `I;16B` / `I;16N` — 16-bit integer with explicit or native byte order
- [x] `La` / `RGBa` — premultiplied alpha storage, conversion, and channel operations
- [x] `RGBX` — four-channel RGB storage with Pillow-compatible X-channel conversion
- [x] `F` — 32-bit floating-point pixels
- [x] `CMYK` — 4-channel print color (no ICC transform required; raw channel storage)
- [x] `YCbCr` — luma/chroma (used internally by JPEG; expose for user code)
- [x] `LAB` — CIE L\*a\*b\*
- [x] `HSV` — hue, saturation, value

### Depends on

- `ImageChops.logical_and`, `logical_or`, `logical_xor` require mode `1`

---

## Phase 2 — ImageDraw — Complete

Drawing primitives are the most-requested missing module for real-world Pillow
replacement. This is a substantial feature that warrants its own phase.

The public `ImageDraw` module and `blanket-draw` crate provide in-place geometry,
optional supersampled edges, bitmap text, font-object interoperability, and
four-connected flood filling. Default text uses a small built-in bitmap font;
font loading and advanced text rendering remain in Phase 3. Drawing uses
Blanket's rasterization rules; curved edges and wide strokes can differ from
Pillow. See the ImageDraw reference for supported modes and text limitations.

- [x] `ImageDraw.Draw(image, mode=None)` context
- [x] `point`, `rectangle`, with color fills and rectangle outline widths
- [x] Remaining geometric primitives: `line`, `rounded_rectangle`, `ellipse`, `arc`, `chord`, `pieslice`, `polygon`, `regular_polygon`
- [x] Fill, outline, and width control for remaining primitives
- [x] Anti-aliased drawing
- [x] `textbbox`, `textlength`, `multiline_textbbox`
- [x] `text`, `multiline_text` (bitmap fallback and supplied font objects)
- [x] Flood fill (`floodfill`)

---

## Phase 3 — ImageFont & Text Rendering — Complete

The public `ImageFont` module uses `ab_glyph` rasterization, `rustybuzz`
OpenType shaping, and Unicode bidirectional/script runs without linking
FreeType. Fonts integrate with `ImageDraw` masks, strokes, anchors, and
multiline alignment. See the ImageFont reference for layout limitations.

- [x] `ImageFont.truetype(font, size, ...)` — load `.ttf`/`.otf` files
- [x] `ImageFont.load_default(size=None)` — built-in fallback font
- [x] Glyph rasterization and layout (horizontal, basic vertical)
- [x] Font metrics: `getbbox`, `getlength`, `getmetrics`
- [x] Bitmap font support (`ImageFont.load`)
- [x] Unicode and multi-script rendering
- [x] Text anchors and alignment
- [x] `ImageText.Text` — reusable styling, measurement, and wrapping for `ImageDraw`

---

## Phase 4 — Missing Image Methods & Module Gaps — Complete

Fill in the remaining `Image` methods and small utility modules that Pillow
users expect.

### Image Methods

- [x] `show()` — display via system viewer or configurable backend
- [x] `effect_spread(distance)` — randomly displace pixels
- [x] `remap_palette(dest_map, source_palette=None)` — reorder palette indices
- [x] `verify()` — check deferred PNG chunk checksums or decoded pixel availability
- [x] `draft(mode, size)` — reduced JPEG decoding before pixel access
- [x] `getim()` / `im` — internal image core access (compatibility shim)
- [x] `tobitmap(name="image")` — X11 bitmap string (mode `1`)
- [x] `entropy(mask, extrema)` on high-bit-depth images

### ImageColor Module

- [x] `getrgb(color)` — public API (currently internal `_color.py`)
- [x] `getcolor(color, mode)` — convert color string to mode-specific value
- [x] CSS4 absolute color literals, including modern syntax, Lab/OKLab, predefined spaces, and sRGB gamut mapping (see the ImageColor reference for contextual CSS exclusions and Pillow's integer-alpha extension)

### ImagePath Module

- [x] `Path` object with `compact`, `getbbox`, `map`, `tolist`, `transform`
- [x] Integration with `ImageDraw` for path-based drawing

### ImageMath Module

- [x] `eval(expression, **operands)` and `unsafe_eval` — per-pixel math expressions
- [x] `lambda_eval(function, **operands)` — lambda-based evaluation
- [x] Operator support: arithmetic, bitwise, logical, comparison
- [x] Mode coercion rules matching Pillow

### features Module

- [x] `features.check(feature)` — runtime feature detection
- [x] `features.version(feature)` — version strings for codec backends
- [x] `features.blanketinfo()` — diagnostic output

---

## Phase 5 — Animation & Multi-Frame Support — Complete

Support reading and writing animated and multi-page images. This is a large
architectural change that touches codecs, the `Image` struct, and the Python
API.

Still JPEG, WebP, and 8-bit non-indexed PNG images decode pixels on first access;
header and metadata queries avoid raster decoding. Corrupt pixel data raises on
load. Other formats and sequence frames decode eagerly by default, with opt-in
lazy frame access described below. GIFs retain
the first frame's palette and expose later composited frames as RGB or RGBA.
Navigation retains frame edits; copies and transforms operate on
the current frame. Sequence saving uses `save_all` and `append_images`, with
format-specific timing and composition controls. See the formats guide for
memory limits, APNG sample precision and blending, and compatibility details.

- [x] `Image.seek(frame)` / `Image.tell()` — frame navigation
- [x] `Image.n_frames` property, `is_animated` reflecting actual frame count
- [x] `ImageSequence.Iterator(image)` — frame iteration protocol
- [x] `ImageSequence.all_frames(image, func=None)`
- [x] Animated GIF read/write (frame delays, disposal, loop count)
- [x] Animated WebP read/write
- [x] APNG read/write
- [x] Multi-page TIFF read
- [x] Multi-page PDF write

---

## Phase 6 — Metadata Preservation — Complete

JPEG, PNG/APNG, WebP, JPEG XL, HEIF, and TIFF preserve EXIF, XMP, and ICC
profiles when saving. Explicit save arguments override or remove metadata.
EXIF IFDs and JPEG thumbnails are editable without Pillow. PNG text supports
Latin-1, Unicode, compression, language, and translated keywords. See the
metadata guide for container limits and opaque MakerNote behavior.

- [x] Preserve EXIF on save (JPEG, PNG, WebP, JXL, HEIF, TIFF)
- [x] Preserve XMP on save
- [x] Preserve ICC profiles on save
- [x] `Exif` class for reading and modifying EXIF IFDs (matching `PIL.Image.Exif`)
- [x] `image.getexif()` / `image.info["exif"]` parity
- [x] Thumbnail embedding in EXIF
- [x] `PngInfo` for custom PNG text chunks

---

## Phase 7 — ICC Color Management (ImageCms) — Complete

ICC color management enables accurate color conversion between devices and
color spaces.

The public `ImageCms` module uses LittleCMS through Rust bindings for profile
parsing, reusable transforms, and soft proofing. Transforms support 8-bit `L`,
`RGB`, `RGBA`, `CMYK`, and `LAB` with compatible profiles, preserve RGBA alpha,
and embed the output profile in image metadata. In-place transforms affect only
the current frame and require matching input/output modes. Profiles load from
paths or binary streams and serialize with `ImageCmsProfile.tobytes()`.

- [x] `ImageCms.profileToProfile(image, inputProfile, outputProfile, ...)`
- [x] `ImageCms.buildTransform` / `buildProofTransform`
- [x] `ImageCms.createProfile(colorSpace)` — sRGB, Adobe RGB, display P3 (plus LAB and XYZ)
- [x] `ImageCms.getProfileInfo`, `getProfileName`, `getProfileDescription`
- [x] `ImageCms.applyTransform(image, transform, inPlace=True)` — in-place transform
- [x] Intent support (perceptual, relative colorimetric, saturation, absolute)
- [x] Rust-native ICC parsing through `lcms2` bindings

---

## Phase 8 — Extended Format Support

Add formats that Pillow supports but Blanket does not, ordered by real-world
usage.

### High Priority

- [x] PPM / PGM / PBM / PAM (Netpbm family) — read/write
- [x] TGA — read/write
- [x] DDS — read (DXT1/DXT3/DXT5 textures, first surface)
- [x] EPS — read (requires Ghostscript)
- [x] QOI — read/write (simple lossless format)
- [x] JPEG 2000 — read/write (grayscale/RGB, lossless JP2 output)

### Medium Priority

- [x] TIFF compressed (LZW, Deflate, JPEG) — read/write
- [x] PCX — read/write
- [x] SGI — read/write
- [x] XBM / XPM — read/write
- [x] FITS — read (primary image, first plane; uncompressed samples)

### Lower Priority

- [x] SPIDER — read (2D images and first stack image)
- [x] Pixar — read (uncompressed RGB)
- [x] MSP — read/write
- [x] PALM — write
- [x] Sun raster — read

---

## Phase 10 — Blanket Extras

Features unique to Blanket that go beyond Pillow's capabilities, leveraging the
Rust backend for performance and functionality Pillow doesn't offer.

### Already Shipped

- [x] **Save-time compression** — `LosslessImageCompressor` and `LossyImageCompressor`
      for automatic encoding optimization with bounded error
- [x] **High bit depth** — 10, 12, and 16-bit sample retention across
      operations and formats
- [x] **Modern format defaults** — JPEG XL, AVIF, HEIC as first-class citizens,
      not plugin extras
- [x] **SIMD-accelerated pixel kernels** — nightly portable SIMD
      for owned pixel operations; external codecs manage their own SIMD
- [x] **Parallel execution** — automatic rayon-based parallelism with
      small-buffer fast paths
- [x] **3D color LUTs** — `Color3DLUT` with trilinear interpolation,
      generation, and chained transforms
- [x] **SIMD filter kernels** — portable SIMD 3x3/5x5 convolution,
      3x3 median, and 3x3/5x5 min/max morphology, with scalar edges and tails;
      larger rank and morphology windows retain histogram and sliding-window paths
- [x] **Streaming decode/encode** — progressive JXL input through
      `ImageFile.Parser` and incremental PNG row output through `ImageFile.PngWriter`
- [x] **Progressive JPEG streaming decode** — consume 8-bit Huffman JPEG chunks
      with bounded encoded input storage and independent previews after completed scans
- [x] **Image hashing** — `ImageHash.average_hash`, `dhash`, and `phash` with
      configurable sizes, hexadecimal serialization, and Hamming distance
- [x] **GPU acceleration foundation** — Metal and CUDA backends
      with resident image operations and PyTorch tensor pipelines.
      See [GPU Roadmap](#gpu-roadmap) for shipped coverage and subsequent phases,
      and [GPU images](GPU.md) for the current API and restrictions.

### Planned

- [x] **SVG support** — read static SVG as raster images
- [x] **SVG tracing export** — trace rasters into colored pixel, polygon, or
      spline paths with configurable color, speckle, and curve fitting controls
- [x] **Batch processing API** — `ImageBatch.Pipeline` applies shared transforms
      to images or paths in parallel, with ordered results and bounded streaming
- [x] **Smart cropping** — `ImageOps.smart_crop` fits a requested size using
      native color/edge/alpha saliency on a bounded thumbnail, with centered
      fallback for flat images and no model dependencies
- [ ] **Advanced quantization** — neural-network-based color quantization,
      perceptual palette optimization
- [ ] **Raw photo support** — decode camera raw formats (CR2, NEF, ARW, DNG)
      via `rawler` or `libraw` bindings
- [x] **HDR pipeline** — `ImageHdr.tone_map` with Reinhard, ACES, and filmic
      operators, PQ/HLG transfer decoding, BT.2020-to-sRGB rendering, and
      PNG/APNG HDR10/PQ/HLG metadata (`cICP`, `mDCV`, `cLLI`) handling
- [ ] **WebAssembly target** — compile to Wasm for browser-side image processing

### Future Ideas

Exploratory candidates beyond the planned work above. These are not release
commitments; scope and priority depend on use cases, backend support, and
measured benefits. Existing Pillow-shaped APIs should retain their behavior,
with new processing semantics exposed explicitly.

#### Precision and Color

- [x] **High-bit-depth processing coverage** — filters (including 3D LUTs),
      enhancement, blending, masked paste, alpha compositing, and full-range
      statistics retain 10/12/16-bit samples without an 8-bit conversion;
      unsigned `I;16` variants retain their storage mode and byte order.
      Portable SIMD covers sample packing, enhancement, convolution, small
      ranks, blur, unsharp masking, LUTs, compositing, and statistical moments
- [x] **Floating-point color images** — `RGB;F`/`RGBA;F` float32 storage,
      array exchange, conversion, crop/transpose, resize, paste, source-over,
      and TIFF I/O, with defined negative and nonfinite sample handling
- [x] **Linear-light processing** — opt-in resizing and source-over compositing
      with sRGB/linear transfer selection and explicit resize alpha premultiplication
- [x] **Wide ICC transforms** — apply profiles to 16-bit and float images
      without an 8-bit quantization step, including HDR transfer curves
      where LittleCMS can represent them

#### Large Images and Resource Control

- [x] **Region and tile decoding** — `Image.open_region` reads intersecting
      TIFF strips/tiles for unsigned 8/16-bit chunky L/RGB/straight RGBA;
      other layouts/codecs require explicit `fallback="full"`
- [x] **Lazy frame access** — `Image.open(..., lazy=True, frame_cache_size=1)`
      decodes animation frames and TIFF pages on demand with a bounded LRU cache;
      evicted frame edits are discarded and animation cache misses replay originals
- [ ] **Processing budgets** — configurable memory, decoded-pixel, frame-count,
      and worker limits for applications handling many images concurrently
- [x] **Reusable processing plans** — `ImageBatch.ProcessingPlan` combines
      8-bit point and tone lookups into a single CPU pass while preserving
      per-operation rounding, order, and transparency key mapping
- [ ] **Tiled and chunked image pyramids** — generate Deep Zoom (DZI) or
      slippy-map tile trees from large rasters or `open_region` sources without
      materializing full-canvas intermediates
- [ ] **Disk-backed swap storage** — spill oversized temporary rasters or batch
      intermediates to bounded temporary files when decoded pixel budgets are tight

#### Format and Sequence Extensions

- [ ] **Multi-page TIFF writing** — save pages with independent dimensions,
      supported modes, sample depths, metadata, and compression settings
- [ ] **AVIF and JPEG XL animation** — expose frame timing and loop controls
      through the existing sequence API where codec backends support them
- [ ] **Multi-resolution containers** — select and write multiple ICO sizes,
      and expose TIFF pyramid levels without treating them as animation frames
- [x] **OpenEXR support** — read and write half/float RGB and alpha samples,
      building on floating-point color storage
- [ ] **Streaming sequence transcoding** — convert between animated GIF, APNG,
      and animated WebP by streaming frames through disposal normalization and
      timing rounding without holding every decoded frame in memory
- [ ] **Farbfeld and KTX2 container support** — read and write 16-bit RGBA
      Farbfeld, and read KTX2 texture headers and uncompressed mip levels

#### Drawing and Analysis

- [x] **Font fallback and variable fonts** — explicit fallback chains,
      variation-axis selection, and metrics consistent with rendered glyphs
- [x] **Paragraph layout** — width-constrained wrapping, Unicode line breaking,
      and justification integrated with shaping and bidirectional text
- [x] **Morphology and segmentation** — explicit erosion, dilation, opening,
      closing, connected components, and adaptive thresholding APIs
- [x] **Image comparison metrics** — sample-aware error metrics and difference
      maps with documented alpha and color-space handling

#### Interoperability

- [x] **Buffer views and array exchange** — read-only `buffer_view` / `array_view`
      exports and `fromarray(copy=False)` imports, with retained owners,
      copy-on-write native storage, and explicit layout and mutation rules
- [x] **Compressed-domain JPEG transforms** — lossless rotation, flips, and
      aligned cropping of encoded JPEGs with explicit metadata handling
- [x] **Fused tensor export** — `Image.to_torch` / `Image.to_numpy` float32 snapshots with
      fused channel transposition (HWC to CHW), float normalization, and
      standardization (`(x - mean) / std`) in native Rust kernels
- [ ] **Memory-mapped inputs** — opt-in `mmap` backing for reading uncompressed
      rasters or large container slices directly from disk without redundant copies

#### Machine Learning and Pipeline Acceleration

- [x] **Batched data augmentation** — `ImageBatch.Pipeline` composes random resized
      crop, affine, color jitter, and erase with native pixel operations and
      reproducible per-input randomness across training workers
- [x] **Letterbox and aspect-preserving model preprocessing** — `ImageBatch.Letterbox`
      fuses resize, centered padding, RGB or L conversion, and CHW normalization
      for NumPy or PyTorch and returns the source placement
- [x] **Patchify and sliding-window tiling** — `ImageBatch.TilePlan` extracts
      overlapping tiles with halo padding directly into batched NumPy/PyTorch
      tensors and reassembles predictions with Hann or feather blending
- [x] **Geometry-aware augmentation replay** — `ImageBatch.Pipeline` returns
      sampled crop, affine, jitter, and erase parameters alongside augmented
      images and replays geometry on bounding boxes, keypoints, and masks

#### Codec Controls and Inspection

- [x] **Header-only inspection** — `Image.inspect` reports dimensions, mode,
      sample depth, and available container metadata without allocating decoded
      image rasters
- [x] **Decode-time thumbnails** — `thumbnail` requests native JPEG or still
      WebP reduction through `draft` before raster allocation; other inputs
      retain normal full-decode resizing and source dimension limits
- [x] **Encoding capability queries** — report supported modes, sample depths,
      compression methods, and animation options for each installed backend
- [x] **Structured codec errors** — distinguish unsupported features, corrupt
      input, missing backends, and resource-limit failures for callers
- [x] **Additional TIFF layouts** — BigTIFF and tiled output with configurable
      tile sizes, predictors, and explicit compression compatibility checks
- [ ] **Texture container access** — expose DDS mip levels, array layers, and
      cubemap faces through a dedicated surface API

#### Metadata Workflows

- [x] **Metadata-only rewrites** — `ImageMetadata.rewrite` edits JPEG, PNG/APNG,
      WebP, and JPEG XL metadata while retaining compressed image data
- [x] **Metadata policies** — `MetadataPolicy` selects EXIF, XMP, PNG text, and
      known location fields, with independent ICC profile control
- [x] **Resolution and physical units** — `ImageMetadata.get_resolution`
      normalizes DPI and pixel aspect with explicit units and conflict rules
- [x] **Embedded preview access** — `ImageMetadata.get_previews` extracts EXIF
      thumbnails, HEIF/AVIF thumbnails, and binary EPS previews

#### Drawing and Compositing Extensions

- [x] **Bezier curves** — stroke quadratic and cubic curves with
      `ImageDraw.bezier`, including optional antialiasing
- [x] **Bezier paths** — connect lines and curves with `ImageDraw.BezierPath`
      and draw them with configurable stroke joins, caps, dash patterns, and fill rules
- [x] **Gradient and pattern fills** — `ImageDraw.LinearGradient`,
      `RadialGradient`, and `ImagePattern` fill closed shapes.
      `ImageDraw.ImageDraw.clip` applies reusable coverage masks to drawing groups.
- [x] **Vector export** — serialize path geometry, text runs, and basic shapes
      to clean SVG documents
- [x] **Extended blend modes** — `Image.alpha_composite` supports multiply,
      screen, overlay, and soft light with straight-alpha source-over.
- [x] **Color glyph rendering** — `ImageDraw.text` renders COLR v0 and embedded
      PNG bitmap glyphs, with outline fallback for unsupported representations.
- [x] **Distance-field masks** — `ImageFilter.distance_field` builds signed
      Euclidean distance fields from bilevel, grayscale, and alpha masks.
- [ ] **Porter-Duff compositing operators** — expose `src_in`, `src_out`,
      `src_atop`, `dst_in`, `dst_out`, `xor`, and `plus` alongside
      `alpha_composite`, with explicit premultiplied and straight-alpha contracts
- [ ] **Drop shadow and outer glow layer effects** — fast separable blur,
      offset, and tint helpers for masks, text runs, and alpha cutouts
- [ ] **Dithered and ordered halftoning** — Bayer ordered dithering, blue-noise
      thresholding, and Stucki/Atkinson error diffusion for `1`, `L`, and `P`
      outputs
- [ ] **Nine-patch and slice-preserving scaling** — stretch UI and sprite
      assets while preserving corner and border thickness across target sizes

#### Filtering and Restoration

- [x] **Edge-preserving smoothing** — `ImageFilter.bilateral` provides Gaussian
      spatial and range weights with configurable radius and border behavior.
- [x] **Local contrast adjustment** — `ImageFilter.clahe` provides contrast-limited
      adaptive histogram equalization with a configurable tile grid and clip limit.
- [x] **Edge detection** — `ImageFilter.sobel` and `scharr` return signed float
      gradients; `canny` returns binary masks with normalized thresholds,
      Gaussian smoothing, nonmaximum suppression, and connected hysteresis
- [x] **Perceptual distortion metrics** — native SSIM, MS-SSIM, and SSIMULACRA2
      scoring for image quality evaluation and compressor tuning
- [x] **Content-aware seam carving** — `Image.seam_carve(size)` shrinks or enlarges
      images using low-energy connected seams, preserving sample precision and
      favoring high-energy color/alpha edges
- [x] **Lens correction and remapping** — `Image.lens_correct` and reusable
      `Image.lens_map` / `Image.remap` coordinate maps, with nearest, bilinear,
      or bicubic interpolation and constant, clamp, reflect, or wrap borders
- [x] **Frequency-domain filtering** — `ImageFilter.fft2`, `ifft2`, and
      `power_spectrum` analyze float planes. `frequency_mask` and
      `frequency_filter` apply notch and bandpass masks for periodic noise removal.
- [x] **Guided and domain-transform filters** — `ImageFilter.guided` and
      `domain_transform` smooth with an optional guide and cost independent of
      radius. `guided` also supports joint upsampling to the guide dimensions.
- [x] **Non-local means denoising** — `ImageFilter.non_local_means` performs
      patch-based luminance and chroma denoising with configurable patch size,
      search window, and strength.
- [x] **Chromatic aberration and vignetting estimation** — fit channel scales
      from matched RGB edge samples and radial falloff from a flat field, then
      apply both profiles with `Image.lens_correct`.
- [x] **Focus stacking** — `ImageFilter.focus_stack` registers frames by
      translation and blends bracket overlap using local focus measures and
      multiband pyramid blending.
- [x] **Exposure fusion (Mertens)** — `ImageFilter.exposure_fusion` combines
      an exposure bracket into an SDR image using contrast, saturation, and
      well-exposedness weights without requiring HDR calibration.

#### Compression and Animation Optimization

- [x] **Target-size encoding** — search supported encoder settings for a byte
      budget and report when the requested size cannot be reached
- [x] **Compression reports** — compressors accept `return_report=True`
      to show the selected settings, candidate sizes,
      measured error, and elapsed search time
- [x] **Animation delta optimization** — `optimize_frames=True` selects
      frame rectangles and disposal for GIF and APNG while preserving rendered
      frames and timing
- [x] **Shared animation palettes** — `ImageSequence.shared_palette` and the
      GIF/APNG `shared_palette` save option use a single palette with stable
      indices and an explicit alpha threshold for partial transparency
- [x] **Sequence editing helpers** — `ImageSequence.trim`, `concatenate`, and
      `retime` preserve source positions and validate frame compatibility

#### Perceptual Color Editing

- [x] **OKLab and Oklch working conversions** — `ImageOps.adjust_oklch`
      scales chroma and rotates hue. `ImageOps.blend_oklab` interpolates in
      OKLab. Both reduce out-of-gamut chroma and retain the source sample depth.
- [x] **White balance** — `ImageOps.white_balance` adapts temperature/tint or a
      sampled neutral to D65 with Bradford adaptation and clips in linear sRGB
- [x] **Histogram matching and color transfer** — match per-channel or
      luminance histograms to a reference image, or apply a mean/variance
      transfer, without changing geometry (`ImageOps.match_histogram` and
      `ImageOps.color_transfer`; unsigned grayscale/RGB through 16 bits)
- [ ] **LUT file import** — load `.cube` (and similarly sized 3D tables) into
      `Color3DLUT`, with trilinear interpolation by default and tetrahedral
      interpolation as an explicit option
- [ ] **Color-vision-deficiency preview** — protan, deutan, and tritan
      simulation as a viewing transform, separate from any correction
- [x] **Split-toning and color wheels** — `ImageOps.color_wheels` and
      `ImageOps.split_tone` apply per-channel lift/gamma/gain and smooth
      shadow/highlight tinting in linear light on 8/10/12/16-bit RGB and RGBA
- [x] **Gamut warning and out-of-gamut mask** — `ImageCms.gamut_warning` and
      `ImageCms.gamut_mask` mark pixels outside sRGB, Display P3, or a target
      ICC profile's proofing gamut
- [x] **Automated white-balance and exposure heuristics** — `ImageOps.auto_white_balance`
      supports gray-world and white-patch estimates. `ImageOps.auto_levels`
      stretches luminance or individual channels with configurable percentile limits.

#### Gain Maps and Auxiliary Images

- [x] **Ultra HDR gain maps** — `ImageHdr.open_ultra_hdr` reconstructs linear
      float RGB from ISO 21496-1 JPEG and HEIF/AVIF gain maps.
      `ImageHdr.save_ultra_hdr` writes a gain-map JPEG with a tone-mapped SDR base
- [x] **Auxiliary image access** — open HEIF, AVIF, and JPEG MPF depth maps,
      gain maps, alpha planes, and stereo pairs as their own images, distinct
      from embedded preview blobs
- [ ] **Reversible JPEG XL recompression** — transcode a JPEG bitstream to
      JPEG XL without a pixel decode, and restore the original JPEG bytes when
      the transcode is reversible
- [ ] **Radiance RGBE** — read and write `.hdr` on the float HDR pipeline,
      including the exposure header
- [ ] **PSD/PSB composite read** — decode the flattened composite only;
      layers, adjustment stacks, and smart objects stay out of this item
- [ ] **CUR read** — Windows cursors through the ICO decoder, exposing the
      hotspot alongside the raster

#### Multi-band and Scientific Images

- [x] **N-band images** — `Image.stack` stores any number of equally sized
      sample bands with their original modes and depths. Select, reorder, and
      compute statistics directly per band.
- [x] **GeoTIFF tags** — `ImageMetadata.get_geotiff` reads pixel scale, tie
      points, model transformation, CRS citation, and EPSG code by TIFF page.
- [x] **FITS image HDUs** — `ImageScientific.fits_hdus` lists image HDUs.
      `ImageScientific.open_fits` selects a plane by HDU and applies
      `BSCALE`, `BZERO`, and `BLANK`.
- [x] **Single-frame DICOM** — `Image.open` and `ImageScientific.open_dicom`
      render monochrome Part 10 files from native and Baseline JPEG pixels.
      The explicit reader accepts window/level and 8- or 16-bit grayscale output.
- [x] **False-color colormaps** — `ImageOps.colorize_scientific` applies
      Viridis, Magma, Turbo, and RdBu to `F`, `I`, `I;16`, and `L` rasters
      with explicit min/max normalization and NaN coloring.
- [x] **Radon transform and Hough detection** — `ImageFilter.radon` produces
      sinograms. `hough_lines` and `hough_circles` detect peaks on edge masks
      and return parameters, votes, and confidence scores.
- [x] **2D histogram and vectorscope** — `ImageStat.histogram2d`,
      `rgb_parade`, and `vectorscope` compute joint channel, horizontal
      intensity, and chroma distributions.

#### Geometry and Restoration

- [x] **Exemplar inpainting** — `ImageFilter.inpaint` fills a mask of small
      holes using nearby unmasked patches and a configurable search window
- [x] **Phase-correlation alignment** — estimate translation, and optionally
      a small rotation, between two images and return a confidence score
      (`ImageOps.phase_correlate`; subpixel translation and bounded rotation search)
- [x] **Polar resampling** — polar and log-polar mappings through the existing
      coordinate-map path and border modes
- [x] **Richardson-Lucy deconvolution** — `ImageFilter.richardson_lucy` iterates
      a supplied point-spread kernel on float images, preserves nonfinite
      samples, and bounds the iteration count
- [x] **Border and alpha trim** — `ImageOps.trim_border` and `trim_alpha`
      return the bounds and crop of non-border or visible samples
- [x] **Content-aware deskew and document rectification** — `ImageOps.deskew`
      estimates text or grid skew, and `document_corners` and `rectify_document`
      detect and project a contrasting page onto an upright canvas
- [x] **Homography estimation and image stitching** — `ImageOps.estimate_homography`
      fits explicit correspondences, `match_homography` matches local image
      patches, and `stitch` feathers two projectively aligned images
- [x] **Subpixel contour and corner extraction** — `ImageFilter.edge_paths`,
      `corners`, and `isolines` return Canny polylines, Harris/FAST-9 corner
      points, and marching-squares isolines as `ImagePath.Path` objects

#### Text Layout Details

- [x] **OpenType feature selection** — `liga`, `kern`, `calt`, stylistic sets,
      and character variants on the current shaper, with metrics that match
      the glyphs that are drawn
- [x] **Text on a path** — draw a shaped run along a quadratic or cubic curve,
      with start offset and side (`ImageDraw.text_on_path`)
- [x] **Embedded bitmap strikes** — prefer a matching bitmap strike in an
      OpenType or CFF collection when the requested size has one

#### Assembly and Sequences

- [x] **Contact sheets and sprite atlases** — `ImageOps.contact_sheet` and
      `sprite_atlas` arrange images in a grid or shelves and return crop
      rectangles in source order
- [x] **Hold, duplicate, and reverse** — `ImageSequence.hold`, `duplicate`,
      and `reverse` compose with trim, concatenate, and retime and validate
      frame modes, sizes, and sample depths
- [x] **Animation contact sheets** — `ImageSequence.contact_sheet` stamps
      composited playback frames after disposal and blend, skipping separate
      APNG fallback images

#### Metadata Ergonomics

- [x] **GPS and capture time** — read and write EXIF GPS and datetime fields
      with explicit timezones and a defined result when a field is absent
- [x] **IPTC IIM** — read and write the legacy IIM record in JPEG and TIFF
      when the container already carries it
- [x] **XMP sidecars** — read and write a sibling `.xmp` through the same
      metadata policy as embedded XMP
- [x] **Clean aperture and pixel aspect** — report TIFF, JPEG, and HEIF
      aperture boxes and pixel aspect without applying them
- [x] **C2PA Content Credentials inspection** — `ImageMetadata.get_c2pa`
      reports embedded manifests, signer certificate chains, and encoded
      assertions in JPEG, PNG, WebP, and HEIF without modifying the source.
      Compressed manifests are reported with their original Brotli payload.
- [x] **Steganographic and LSB diagnostics** — bit-plane visualization and
      explicit LSB payload inspection/embedding for provenance testing
- [ ] **Privacy redaction presets** — pixelate, blur, or solid-fill sensitive
      regions while stripping identifying EXIF, XMP, and ICC fields in a single
      safe-export call

#### Runtime Control

- [x] **Progress and cancellation** — callbacks for decode, resize, seam
      carving, and compressor search, polled at tile or candidate boundaries
      and safe to invoke from a worker
- [x] **Deterministic execution** — a mode that fixes worker ordering and the
      seed for `effect_spread` and other stochastic helpers
- [ ] **Free-threaded Python** — document which objects release the GIL, which
      are safe to share across threads, and which operations require the caller
      to copy first
- [x] **Decode profiles** — `config.set_decode_profile("strict")` checks
      JPEG, PNG/APNG, GIF, and WebP framing and optional chunks.
      `permissive` keeps the existing recovery behavior by default.
- [x] **Async I/O stream wrappers** — `ImageFile.decode_async` feeds JPEG
      and JPEG XL chunks to a dedicated worker. `ImageFile.encode_png_async`
      encodes row batches off the event loop and awaits stream drainage.
- [ ] **Structured telemetry and memory profiling hooks** — optional
      per-operation counters for peak scratch bytes, SIMD/scalar fallback paths,
      and codec decode timings

#### Interoperability

- [x] **`Image.from_pillow`** — share or copy a Pillow image, copying only when
      the mode or stride cannot be viewed, matching `to_pillow`
- [x] **Native capsule export** — hand the Rust image to other extension
      modules through a PyCapsule with an explicit lifetime and a copy-out
      fallback
- [x] **`float16` array exchange** — import and export half-precision NumPy
      arrays by converting at the boundary, leaving storage as float32

#### Hashes and Search

- [x] **Color and crop-resistant hashes** — additional `ImageHash` algorithms
      with the same hexadecimal form and Hamming distance
- [x] **Focus measure** — `ImageMetrics.focus_measure` uses variance of the
      grayscale Laplacian to rank frames or reject blurry captures
- [x] **Hash nearest neighbors** — group or query a list of hashes by Hamming
      ball, for duplicate detection on top of the existing hash types
- [x] **Perceptual deduplication clustering** — two-stage pipeline combining
      fast hash Hamming-ball prefiltering with native SSIM/SSIMULACRA2
      verification to cluster near-duplicate image sets
- [ ] **Template matching** — normalized cross-correlation (NCC) and SAD/SSD
      sliding-window search to locate a template inside a larger image,
      returning peak coordinates and confidence scores

---

## GPU Roadmap

GPU development follows a separate track from the Pillow compatibility phases.
Metal on Apple Silicon and CUDA on NVIDIA are implemented backends.
Keep backend-specific allocation, synchronization, and kernels in dedicated
workspace crates, with common operation contracts and Python validation shared
across backends. Existing CPU APIs retain their behavior.

GPU processing remains explicit: upload CPU images when requested, keep GPU
inputs and intermediate results resident, and download only through an explicit
CPU export. Unsupported operations must report their limitations rather than
silently staging pixels through CPU memory. Zero-copy sharing requires compatible
devices, layouts, ownership, and synchronization; GPU copies may be needed.

CPU-only builds must remain usable without GPU drivers or Python GPU packages.

### GPU Phase 0 — Apple Silicon Foundation — Complete

- [x] Separate `blanket-gpu`, `blanket-gpu-metal`, and `blanket-gpu-python`
      crates, with optional Metal support through `objc2`/`objc2-metal`
- [x] Explicit `ImageGpu` upload/download, resident results, capability queries,
      synchronization, and resource ownership
- [x] Uint8 L/LA/RGB/RGBA and float32 F/RGB;F/RGBA;F storage
- [x] All six resize filters, crop, transpose, wrapped offset, 3x3/5x5
      convolution, brightness, inversion, channel LUTs, solarize, posterize,
      channel arithmetic, blending, and straight-alpha source-over
- [x] Optional PyTorch MPS import/export with HW/HWC/CHW layouts, retained
      tensor ownership, and GPU packing of views without CPU pixel staging
- [x] Native Metal and MPS hardware tests for CPU parity, documented float
      semantics, geometry, lifetime handling, validation, and residency

Native Metal and PyTorch allocations use separate execution contexts. Explicit
GPU copies connect them through `to_torch()` and
`from_torch(..., runtime="native")`, as described in GPU Phase 4.

The native backend uses Metal 4 command submission and MSL 4.0 on macOS 26 or
later. It owns resource residency and argument tables explicitly, orders GPU
dependencies with barriers, and releases submitted resources after commit feedback.

### GPU Phase 1 — Operation and Precision Coverage — Complete

- [x] Mode conversion between supported uint8/float32 GPU modes, channel
      extraction/merge, grayscale, and alpha replacement with resident results
- [x] Gaussian/box blur, unsharp masking, and min/max morphology and median/rank
      filters with odd 1x1 through 7x7 windows, on native Metal and PyTorch MPS
- [x] Color, contrast, and sharpness enhancement with resident contrast reduction;
      3D LUTs and explicit linear-light resize/compositing on native Metal and MPS
- [x] Automatic enhancement matching `ImageEnhance.auto`, with resident pixel
      stages and compact analysis readback, on native Metal, MPS, and CUDA
- [x] Masked paste/compositing, affine and perspective transforms, arbitrary
      rotation, and reusable coordinate remapping
- [x] Resident reductions for histograms, extrema, moments, and statistics;
      return small CPU results only when explicitly requested
- [x] Unsigned 10/12/16-bit processing with retained sample precision and
      documented rounding, saturation, alpha, and nonfinite behavior

Geometry and reductions run on native Metal and MPS. Histograms cover uint8;
statistics cover all working formats. Unsigned L/RGB/RGBA use normalized
float32 storage and quantize resident public results to their original depth.
GPU.md and `ImageGpu.capabilities()` specify the unsigned operation subset
and numerical contracts; unsupported operations never use a CPU fallback.

Add operations through shared contracts, then implement and validate them on
each backend. Capability queries must distinguish missing kernels from missing
hardware; partial coverage must not trigger an implicit CPU fallback.

### GPU Phase 2 — NVIDIA and CUDA Tensor Pipelines

- [x] Add an optional CUDA backend in dedicated workspace crates, reusing
      descriptors, validation, and operation contracts
- [ ] Reach the shipped Metal operation and sample-format coverage on NVIDIA
      hardware, with explicit backend and device selection
- [x] Upload CPU images once, retain intermediate allocations on the selected
      CUDA device, and make CPU downloads explicit
- [x] Import/export compatible PyTorch CUDA tensors through DLPack, honoring
      device identity, storage offsets, strides, ownership, and producer/consumer
      stream ordering without CPU pixel staging
- [x] Report missing drivers, unsupported devices, allocation failures, and
      backend-specific capabilities through actionable errors and diagnostics
- [ ] Add NVIDIA hardware CI and cross-backend parity tests, including tensor
      views, source lifetimes, chained operations, and transfer boundaries

The optional `gpu-cuda` build feature supplies CUDA kernels through
`blanket-gpu-cuda`, sharing Metal's pixel contracts. CuPy handles CUDA
allocations, precompiled fatbinary loading, and DLPack stream negotiation. Native CUDA
execution needs CuPy but does not need PyTorch. Shared numeric contracts and
CUDA ownership/stream tests are available for manual NVIDIA runs. The CUDA
workflow compiles CUDA kernels with nvcc, embeds them in a dev-profile wheel
on hosted Ubuntu, and uploads it as a
downloadable artifact. Hardware CI and coverage remain unchecked until that
suite runs on NVIDIA; compilation cannot establish CUDA parity. See GPU.md
for setup.

### GPU Phase 3 — Pipeline Efficiency and Resource Control — Complete

- [x] Reuse allocations, compiled pipelines, coefficient buffers, and LUTs with
      bounded caches and explicit memory limits
- [x] Batch execution and reusable processing plans that reduce command
      overhead and intermediate allocations
- [x] Fuse compatible operations only when their rounding, saturation, alpha,
      and evaluation-order contracts remain satisfied
- [x] Stream/event synchronization and asynchronous transfers with explicit
      completion, cancellation, and error propagation rules
- [x] Tile processing for images exceeding working-memory budgets, with correct
      filter halos and no unnecessary CPU round trips

Native Metal provides configurable bounded image/control caches and reusable
`ProcessingPlan` command batches for same-size unary operations. Plans reuse two
scratch buffers within an explicit per-execution budget, tile with cumulative
filter halos, and compose adjacent uint8 inversion/channel LUTs exactly.
Uint8, float32, and unsigned 10/12/16-bit plans retain public operation rounding;
float arithmetic and unsigned quantization boundaries are not fused. Input/output
rasters and prepared controls are separate from the scratch budget. Plans cover
brightness, inversion, channel LUTs, convolution, box/Gaussian blur, and rank
filters; capabilities report this subset. CUDA also implements these plans,
per-device scratch/control caches, resident tiling, and stream-ordered batches
with shared completion events. CUDA launches individual kernels without graph
capture; NVIDIA hardware validation remains pending. PyTorch MPS execution
retains its eager/async APIs. See GPU.md
for cache limits, ownership, completion, and error contracts.

### GPU Phase 4 — Broader Interoperability and Backends

- [x] Native Metal/PyTorch buffer exchange where supported, with safe ownership
      and synchronization; use explicit GPU copies when aliasing is unavailable
- [ ] Extend tensor exchange to other DLPack producers with per-device layout
      and stream compatibility checks
- [ ] Add further backends, such as Vulkan/WebGPU or ROCm, behind the shared
      operation contracts without requiring changes to CPU image storage
- [ ] Define explicit cross-device transfers and capability negotiation for
      applications using multiple GPUs or backend types
- [ ] Direct video and surface import — zero-copy ingestion of hardware video
      decoder frames and platform surfaces (such as Apple IOSurface, Linux DMA-BUF,
      or CUDA IPC pointers) directly into `ImageGpu`
- [x] Fused GPU batch augmentations — `ImageGpu.augment_batch` combines crop,
      bilinear resize, affine sampling, layout conversion, and normalization
      in one kernel for resident PyTorch MPS and CUDA batches
- [ ] Release-build benchmarks for cold/warm execution, CPU upload plus download,
      and already-resident tensor pipelines; publish measured crossover sizes

### GPU Future Ideas

Same status as the CPU future ideas: exploratory, explicit opt-in, and no
silent CPU fallback when a kernel is missing.

- [x] **Half-precision residency** — opt-in `float16` storage for HDR and tensor
      pipelines, with on-device float32 promotion for existing image kernels
- [ ] **Resident tone mapping and gain maps** — run the CPU HDR operators and
      ISO 21496-1 gain-map application on an already-resident image
- [ ] **Resident perceptual color** — OKLab conversions, white balance, and
      3D LUT application without a download between steps
- [x] **Async upload and download** — await native Metal and CUDA transfers
      in an `asyncio` event loop, or call `result()` from synchronous code
- [ ] **Preview quantization** — GPU palette and dither for preview-sized
      images, with the CPU quantizers remaining the reference result
- [ ] **Platform still decode** — accept a VideoToolbox or NVDEC surface for
      still JPEG and WebP through the direct-surface import path, so the
      pixels are not uploaded a second time
- [x] **Multi-image GPU batching for `ImageBatch.Pipeline`** — selecting
      Metal or CUDA keeps resize, crop, brightness/contrast/saturation jitter,
      and normalization resident while workers overlap transfers and kernels
- [ ] **GPU bilateral and guided filtering** — resident edge-preserving
      smoothing and joint upsampling kernels on Metal and CUDA for
      high-resolution photography and mask refinement
- [ ] **GPU optical flow and block matching** — dense motion vector estimation
      between consecutive frames on Metal and CUDA to support animation
      stabilization and temporal denoising

---

## New Horizons

Transformative directions that expand Blanket from a fast Pillow replacement
into a full-spectrum visual computing platform.

### Lazy Execution, Compilers, and Distributed Pipelines

- [ ] **Demand-driven DAG execution engine** — build lazy, non-materializing
      operation graphs (inspired by libvips and Halide) that fuse, tile, and
      stream pixels end-to-end with bounded memory on arbitrarily large images
- [ ] **Portable user-kernel JIT** — compile a safe expression/neighborhood DSL
      or WGSL subset directly to both native CPU SIMD and Metal/CUDA/WebGPU
      kernels without writing Rust or C++
- [ ] **Differentiable imaging pipelines** — reverse-mode autodiff through
      selected Blanket color, filter, and warp kernels for inverse imaging,
      camera calibration, and end-to-end ML loss optimization
- [ ] **Cloud-native byte-range I/O** — stream tiles directly from S3, GCS,
      and HTTP range requests (COG, Zarr, JXL, TIFF) without downloading full
      objects to local disk
- [ ] **Distributed graph execution** — serialize and schedule imaging DAGs
      across worker pools or clusters with Arrow/IPC transport and deterministic
      tile partitioning
- [x] **Apache Arrow, Polars, and DuckDB integration** — first-class Arrow
      image/tensor column adapters so DataFrames and analytical SQL engines can
      filter, transform, and aggregate media natively

### Built-In Neural & Computational Photography

- [ ] **Zero-dependency neural runtime** — embed lightweight ONNX/Candle/Burn
      inference on CPU, Metal, CUDA, and NPU backends for super-resolution,
      background matting, monocular depth, and denoising
- [ ] **Computational photography burst stack** — raw burst alignment,
      handheld super-resolution drizzle, synthetic bokeh from depth maps, and
      rolling-shutter correction
- [ ] **Photogrammetry and multi-view geometry** — feature matching, bundle
      adjustment, dense stereo disparity, and orthographic texture-atlas
      projection from multi-camera captures
- [ ] **Physically based camera/sensor simulator** — realistic shot/read noise,
      Bayer CFA mosaicing, hot pixels, motion blur, and optical aberration
      synthesis for ML robustness testing and synthetic dataset generation
- [ ] **Document intelligence engine** — native OCR, table/column layout
      analysis, 3D page dewarping, and searchable PDF/A generation

### Video, Live Streams, and Audio-Visual

- [ ] **Native video timeline engine** — frame-accurate demux, decode, and
      encode (AV1/HEVC/H.264/ProRes) with keyframe-indexed scrubbing, temporal
      denoising, and optical-flow retiming
- [ ] **Zero-copy camera and screen ingestion** — ingest live frames from
      AVFoundation, ScreenCaptureKit, V4L2, PipeWire, and MediaFoundation
      directly into `ImageGpu`
- [ ] **Audio-visual spectrogram round-trips** — STFT/mel-spectrogram image
      synthesis and Griffin-Lim / phase-vocoder reconstruction for visual audio
      editing and ML audio pipelines

### Generative, 2.5D, and PBR Graphics

- [x] **Procedural synthesis engine** — deterministic Perlin/Simplex/Worley/FBM
      noise, reaction-diffusion, Voronoi diagrams, L-systems, and 2D SDF
      boolean modeling
- [ ] **Non-destructive layer and scene graph** — live layer stacks with
      adjustment layers, blend modes, vector masks, and resolution-independent
      smart objects
- [ ] **2.5D relighting canvas** — treat height, normal, albedo, and roughness
      maps as relightable surfaces with analytical area/point lights and soft
      shadows
- [ ] **PBR material and environment-map baker** — equirectangular/cubemap/
      octahedral convolutions, irradiance/specular mipmap prefiltering, and
      normal/AO/curvature synthesis from heightfields

### Color Science, Print, and Scientific Domains

- [ ] **OpenColorIO (OCIO) and spectral color** — `.ocio` config parsing,
      ACES2/AgX display transforms, spectral reflectance/illuminant math, and
      invertible 3D LUT fitting
- [ ] **Prepress and RIP screening engine** — stochastic FM halftoning,
      total-area-coverage (TAC) ink limiting, spot-color separations, trapping,
      and PDF/X imposition
- [ ] **Bioimaging and volumetric OME-Zarr/NIfTI** — 3D/4D/5D (`XYZCT`)
      chunked volume slicing, orthogonal projections, and multi-scale pyramidal
      overlay inspection
- [ ] **Geospatial Earth-observation toolkit** — pan-sharpening, spectral
      index math (NDVI/NDWI), CRS reprojection, orthorectification, and
      vector-tile rasterization

### Trust, Provenance, and Media Infrastructure

- [ ] **End-to-end C2PA signing and redactable proofs** — sign, verify, and
      cryptographically attest edits (crops, blurs, redactions) so downstream
      consumers can verify authenticity even after privacy redactions
- [ ] **Content-addressed media store (CAS)** — deduplicated storage keyed by
      cryptographic and perceptual hashes with delta-encoded edit recipes and
      on-the-fly variant serving
- [ ] **Visual regression and perceptual CI runner** — golden-image diffing
      with semantic ignore masks, SSIMULACRA2 gates, and self-contained HTML
      triage reports

### Ecosystem, Tooling, and Multi-Platform Reach

- [ ] **Multi-language native SDKs** — first-class C ABI, Node.js (N-API),
      Swift, Go, and WebAssembly/WebGPU bindings sharing the exact same Rust
      engine
- [ ] **Standalone CLI and pipeline DSL** — zero-install `blanket` binary with
      a composable YAML/expression pipeline language, watch mode, and stdin/stdout
      streaming
- [ ] **Shared-memory studio daemon** — local IPC server over POSIX shared
      memory and Unix sockets so polyglot processes can manipulate live images
      without serialization copies
- [ ] **Interactive terminal and notebook inspector** — native Kitty/Sixel/iTerm2
      graphics output and a Jupyter widget with pan/zoom, pixel probing, and
      channel/gamut overlays
- [ ] **Visual pipeline debugger and profiler** — export step-by-step DAG
      thumbnails, memory high-water marks, SIMD/GPU utilization, and timeline
      flamegraphs
- [ ] **Accessibility auditing and tactile export** — automated WCAG contrast
      checking across rendered text/UI screenshots, readability heatmaps, and
      embossed tactile/Braille heightmap export
- [ ] **WebGPU browser studio runtime** — compile Blanket's core, codecs, and
      WGSL shaders to Wasm + WebGPU for zero-server, client-side creative and
      scientific tools
- [ ] **Neural-codec and generative-compression bridge** — pluggable learned
      image/latent compression backends for ultra-low-bitrate archival and
      semantic thumbnailing

---

## Non-Goals

These items are explicitly out of scope:

- **Pillow plugin system** — Blanket uses compiled Rust codecs, not runtime
  Python decoder/encoder plugins
- **PIL.ImageTk / PIL.ImageQt** — GUI toolkit integration is left to wrapper
  libraries
- **Backwards compatibility with PIL 1.x** — only modern Pillow (10+) API is
  targeted
- **Python < 3.12** — Blanket targets current Python releases
