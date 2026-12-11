# Distribution licenses and third-party components

Blanket's original source files remain available under the MIT license in
`LICENSE`. Official binary wheels include x265 and are distributed as a
combined work under GPL-3.0-or-later, retaining the notices and permissions of
each component. Package metadata uses `MIT AND GPL-3.0-or-later` to describe
these combined distribution requirements. This does not replace the MIT
license on Blanket's original source. The GPL and LGPL texts are included in
`licenses/libheif-COPYING`.

Pillow-derived raster geometry and median-cut quantization are covered by the MIT-CMU terms and copyright
notices in `licenses/Pillow-LICENSE`.
Copied Pillow compatibility tests, helpers, and image fixtures are also covered
by those terms. Their source revision and local adaptations are recorded in
`tests/PILLOW_TESTS.md`.
Pillow-derived octree quantization is covered by the MIT terms and copyright
notice in `licenses/Pillow-QuantOctree-LICENSE`.

The scientific palette tables are quantized to 8-bit sRGB.

- Viridis and Magma by Nathaniel J. Smith and Stefan van der Walt, with
  Eric Firing contributing to Viridis, are available under CC0 1.0.
  [Source](https://github.com/BIDS/colormap/blob/master/colormaps.py)
- Turbo by Anton Mikhailov, copyright 2019 Google LLC, uses
  [Apache 2.0](licenses/Apache-2.0-LICENSE).
  [Source](https://gist.github.com/mikhailov-work/ee72ba4191942acecc03fe6da94fc73f)
- RdBu uses the 11-color [ColorBrewer](https://colorbrewer2.org/export/colorbrewer.json)
  palette under the [ColorBrewer license](licenses/ColorBrewer-LICENSE).
  This product includes color specifications and designs developed by Cynthia
  Brewer ([colorbrewer.org](https://colorbrewer.org/)).

The binary wheels include complete third-party license and notice files under
their `.dist-info/licenses/licenses/third-party/` directory. This includes
the Rust dependency notices and notices for nested native dependencies.

Pre-built binary release wheels bundle or link against the following native
codec dependencies:

- aom: BSD-2-Clause
- dav1d: BSD-2-Clause
- libde265: LGPL-3.0-or-later
- libheif: LGPL-3.0-or-later
- libjxl: BSD-3-Clause
- libwebp: BSD-3-Clause
- LittleCMS: MIT
- libjpeg-turbo: IJG, BSD-3-Clause, and Zlib
- OpenJPEG (via openjpeg-sys): BSD-2-Clause
- vvdec: BSD-3-Clause-Clear
- vvenc: BSD-3-Clause-Clear
- x265: GPL-2.0-or-later

This software is based in part on the work of the Independent JPEG Group.
JPEG XL's nested dependencies include Brotli (MIT), Highway (Apache-2.0),
and LittleCMS (MIT). AVIF encoding also uses rav1e (BSD-2-Clause), and AVIF
container parsing uses mp4parse (MPL-2.0). The generated notice directory
contains the dependency license files.

Outline font rendering and layout also use these Rust dependencies:

The default bitmap font is font8x8 Basic Latin by Daniel Hepper, based on
Marcel Sondaar's public-domain IBM VGA fonts. It is in the public domain.
Source: https://github.com/dhepper/font8x8/blob/master/font8x8_basic.h

- ab_glyph and ab_glyph_rasterizer: Apache-2.0
- rustybuzz: MIT
- ttf-parser and owned_ttf_parser: MIT OR Apache-2.0
- unicode-bidi and unicode-script: MIT OR Apache-2.0

Their full license texts accompany the wheels.

Perceptual quality scoring uses ssimulacra2 (BSD-2-Clause), with yuvxyb and
yuvxyb-math (MIT). Their license texts accompany the wheels.

Phase-correlation alignment uses RustFFT (MIT OR Apache-2.0) with its
architecture-specific SIMD features disabled. Blanket's sample preparation and
cross-power normalization use portable SIMD.

SVG tracing uses visioncortex (MIT OR Apache-2.0) for hierarchical color
clustering and curve fitting.
