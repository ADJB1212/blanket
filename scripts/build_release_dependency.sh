#!/usr/bin/env bash
set -euo pipefail

name=$1
version=$2
deps_dir="$HOME/deps"
prefix="$deps_dir/$name"
source_dir="$RUNNER_TEMP/$name"
case "$RUNNER_ARCH" in
X64)
	export CFLAGS="${CFLAGS:-} -O3"
	export CXXFLAGS="${CXXFLAGS:-} -O3"
	;;
ARM64)
	if [[ $RUNNER_OS == macOS ]]; then
		export CFLAGS="${CFLAGS:-} -O3"
		export CXXFLAGS="${CXXFLAGS:-} -O3"
	else
		export CFLAGS="${CFLAGS:-} -O3"
		export CXXFLAGS="${CXXFLAGS:-} -O3"
	fi
	;;
esac

clone_flags=()
case "$name" in
aom)
	repository=https://aomedia.googlesource.com/aom
	clone_flags=(--depth 1)
	;;
x265)
	repository=https://github.com/Multicorewareinc/x265.git
	clone_flags=(--depth 1)
	;;
vvenc)
	repository=https://github.com/fraunhoferhhi/vvenc.git
	clone_flags=(--depth 1)
	;;
libde265)
	repository=https://github.com/strukturag/libde265.git
	clone_flags=(--depth 1)
	;;
dav1d)
	repository=https://code.videolan.org/videolan/dav1d.git
	clone_flags=(--depth 1)
	;;
libheif)
	repository=https://github.com/strukturag/libheif.git
	clone_flags=(--depth 1)
	;;
libwebp)
	repository=https://chromium.googlesource.com/webm/libwebp
	clone_flags=(--depth 1)
	;;
libjxl)
	repository=https://github.com/libjxl/libjxl.git
	clone_flags=(--depth 1)
	;;
*)
	echo "Unknown dependency: $name" >&2
	exit 1
	;;
esac

if [[ -n ${BLANKET_SOURCE_ROOT:-} ]]; then
	cp -R "$BLANKET_SOURCE_ROOT/$name" "$source_dir"
else
	git clone --branch "$version" "${clone_flags[@]}" "$repository" "$source_dir"
	if [[ $name == libjxl ]]; then
		git -C "$source_dir" submodule update --init --force --depth 1 -- \
			third_party/brotli third_party/highway third_party/lcms
	fi
fi
bash scripts/collect_release_licenses.sh "$source_dir" "$prefix/share/blanket-licenses/$name"

case "$name" in
x265)
	x265_neon_flag=()
	if [[ $RUNNER_ARCH == "ARM64" ]]; then
		x265_neon_flag=(-DHAVE_NEON=1)
	fi
	for depth in 12 10; do
		main12=OFF
		if [[ $depth == 12 ]]; then main12=ON; fi
		cmake -S "$source_dir/source" -B "$source_dir/build-$depth" -G Ninja \
			-DCMAKE_BUILD_TYPE=Release -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
			-DHIGH_BIT_DEPTH=ON -DENABLE_HDR10_PLUS=ON -DMAIN12="$main12" \
			-DEXPORT_C_API=OFF -DENABLE_SHARED=OFF -DBUILD_SHARED_LIBS=OFF -DENABLE_CLI=OFF \
			"${x265_neon_flag[@]}"
		cmake --build "$source_dir/build-$depth" --parallel
	done
	cmake -S "$source_dir/source" -B "$source_dir/build" -G Ninja \
		-DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$prefix" \
		-DCMAKE_POSITION_INDEPENDENT_CODE=ON -DLIB_INSTALL_DIR=lib \
		-DENABLE_SHARED=OFF -DENABLE_CLI=OFF \
		-DHIGH_BIT_DEPTH=OFF -DLINKED_10BIT=ON -DLINKED_12BIT=ON \
		-DEXTRA_LIB="$source_dir/build-10/libx265.a;$source_dir/build-12/libx265.a" \
		"${x265_neon_flag[@]}"
	;;
dav1d)
	meson setup "$source_dir/build" "$source_dir" \
		-Denable_tools=false -Denable_tests=false -Denable_docs=false \
		--prefix="$prefix" --libdir=lib --buildtype=release --default-library=static -Db_staticpic=true
	;;
vvenc)
	cmake -S "$source_dir" -B "$source_dir/build" -G Ninja \
		-DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$prefix" \
		-DCMAKE_INSTALL_LIBDIR=lib -DBUILD_SHARED_LIBS=OFF -DVVENC_LIBRARY_ONLY=ON \
		-DVVENC_ENABLE_LINK_TIME_OPT=OFF -DVVENC_ENABLE_WERROR=OFF -DVVENC_OPT_TARGET_ARCH=ON
	;;
aom)
	cmake -S "$source_dir" -B "$source_dir/build" -G Ninja \
		-DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$prefix" \
		-DCMAKE_INSTALL_LIBDIR=lib -DBUILD_SHARED_LIBS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
		-DENABLE_TESTS=OFF -DENABLE_EXAMPLES=OFF -DENABLE_DOCS=OFF
	;;
libde265)
	cmake -S "$source_dir" -B "$source_dir/build" -G Ninja \
		-DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$prefix" \
		-DCMAKE_INSTALL_LIBDIR=lib -DBUILD_SHARED_LIBS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
		-DENABLE_DECODER=OFF -DENABLE_SDL=OFF -DENABLE_SHERLOCK265=OFF
	;;
libheif)
	for dependency in libde265 aom x265 dav1d; do
		test -s "$deps_dir/$dependency/lib/lib${dependency#lib}.a"
	done
	x265_pkg_config="$deps_dir/x265/lib/pkgconfig"
	x265_libdir=$(PKG_CONFIG_PATH= PKG_CONFIG_LIBDIR="$x265_pkg_config" pkg-config --variable=libdir x265)
	x265_includedir=$(PKG_CONFIG_PATH= PKG_CONFIG_LIBDIR="$x265_pkg_config" pkg-config --variable=includedir x265)
	test -s "$x265_libdir/libx265.a"
	test -s "$x265_includedir/x265.h"
	PKG_CONFIG_PATH="$x265_pkg_config${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}" \
		cmake --preset=release-noplugins -S "$source_dir" -B "$source_dir/build" -G Ninja \
		-DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$prefix" \
		-DCMAKE_INSTALL_LIBDIR=lib -DBUILD_SHARED_LIBS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
		-DWITH_DAV1D=ON \
		-DENABLE_MULTITHREADING_SUPPORT=ON -DENABLE_PARALLEL_TILE_DECODING=ON \
		-DWITH_LIBSHARPYUV=OFF -DWITH_X264=OFF -DBUILD_TESTING=OFF \
		-DWITH_X265=ON -DWITH_X265_PLUGIN=OFF \
		-DWITH_EXAMPLES=OFF -DBUILD_DOCUMENTATION=OFF \
		-DWITH_EXAMPLE_HEIF_THUMB=OFF -DWITH_EXAMPLE_HEIF_VIEW=OFF \
		-DWITH_GDK_PIXBUF=OFF \
		-DLIBDE265_INCLUDE_DIR="$deps_dir/libde265/include" \
		-DLIBDE265_LIBRARY="$deps_dir/libde265/lib/libde265.a" \
		-DX265_INCLUDE_DIR="$x265_includedir" \
		-DX265_LIBRARY="$x265_libdir/libx265.a" \
		-DDAV1D_INCLUDE_DIR="$deps_dir/dav1d/include" \
		-DDAV1D_LIBRARY="$deps_dir/dav1d/lib/libdav1d.a" \
		-DAOM_INCLUDE_DIR="$deps_dir/aom/include" \
		-DAOM_LIBRARY="$deps_dir/aom/lib/libaom.a"
	;;
libwebp)
	cmake -S "$source_dir" -B "$source_dir/build" -G Ninja \
		-DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$prefix" \
		-DCMAKE_INSTALL_LIBDIR=lib -DBUILD_SHARED_LIBS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
		-DWEBP_BUILD_ANIM_UTILS=OFF -DWEBP_BUILD_CWEBP=OFF \
		-DWEBP_BUILD_DWEBP=OFF -DWEBP_BUILD_GIF2WEBP=OFF \
		-DWEBP_BUILD_IMG2WEBP=OFF -DWEBP_BUILD_VWEBP=OFF \
		-DWEBP_BUILD_WEBPINFO=OFF -DWEBP_BUILD_WEBPMUX=OFF \
		-DWEBP_BUILD_LIBWEBPMUX=ON -DWEBP_BUILD_EXTRAS=OFF \
		-DWEBP_BUILD_WEBP_JS=OFF -DWEBP_BUILD_FUZZTEST=OFF \
		-DWEBP_ENABLE_SIMD=ON -DWEBP_USE_THREAD=ON
	;;
libjxl)
	libjxl_macos_flags=()
	if [[ $RUNNER_OS == macOS ]]; then
		libjxl_macos_flags=(-DCMAKE_AR="$(brew --prefix llvm)/bin/llvm-ar" -DCMAKE_RANLIB="$(brew --prefix llvm)/bin/llvm-ranlib")
	fi

	cmake -S "$source_dir" -B "$source_dir/build" -G Ninja \
		-DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$prefix" -DBUILD_TESTING=OFF \
		-DCMAKE_INSTALL_LIBDIR=lib \
		-DCMAKE_PROJECT_LIBJXL_INCLUDE="$PWD/scripts/release_jxl_cms.cmake" \
		-DBUILD_SHARED_LIBS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DJPEGXL_ENABLE_TOOLS=OFF \
		-DJPEGXL_ENABLE_DOXYGEN=OFF -DJPEGXL_ENABLE_MANPAGES=OFF \
		-DJPEGXL_ENABLE_BENCHMARK=OFF -DJPEGXL_ENABLE_EXAMPLES=OFF \
		-DJPEGXL_ENABLE_JNI=OFF -DJPEGXL_ENABLE_SJPEG=OFF \
		-DJPEGXL_ENABLE_OPENEXR=OFF -DJPEGXL_BUNDLE_LIBPNG=OFF \
		-DJPEGXL_ENABLE_FUZZERS=OFF -DJPEGXL_ENABLE_DEVTOOLS=OFF \
		-DJPEGXL_ENABLE_VIEWERS=OFF -DJPEGXL_ENABLE_PLUGINS=OFF \
		-DJPEGXL_ENABLE_COVERAGE=OFF -DJPEGXL_TEST_TOOLS=OFF \
		-DJPEGXL_ENABLE_WASM_THREADS=OFF -DJPEGXL_ENABLE_LTO=ON \
		-DJPEGXL_ENABLE_SKCMS=OFF "${libjxl_macos_flags[@]}"
	;;
esac

if [[ $name == dav1d ]]; then
	ninja -C "$source_dir/build" install
else
	cmake --build "$source_dir/build" --parallel
	cmake --install "$source_dir/build"
fi

if [[ $name == x265 ]]; then
	# CMake links the extra depths into shared builds but does not merge static archives.
	llvm-ar qcLs "$source_dir/libx265.a" "$source_dir/build/libx265.a" \
		"$source_dir/build-10/libx265.a" "$source_dir/build-12/libx265.a"
	mv "$source_dir/libx265.a" "$prefix/lib/libx265.a"
fi

if [[ $name == aom || $name == x265 || $name == vvenc ]]; then
	# Let the Rust bindings request the archive and its private link dependencies.
	codec_pkg=$name
	if [[ $name == vvenc ]]; then codec_pkg=libvvenc; fi
	codec_pc="$prefix/lib/pkgconfig/$codec_pkg.pc"
	test -s "$codec_pc"
	printf '\nblanket_static=1\n' >>"$codec_pc"
	PKG_CONFIG_PATH="$prefix/lib/pkgconfig" pkg-config --static --exists "$codec_pkg"
fi

test -s "$prefix/lib/lib${name#lib}.a"
case "$name" in
libde265)
	if [[ $RUNNER_OS == Linux && $RUNNER_ARCH == X64 ]]; then
		# Resolve Clang's x86 CPU detection symbols when rustc links without default libraries.
		gcc_runtime=$("${CC:-clang}" --print-libgcc-file-name)
		cpu_features="$source_dir/de265_cpu_features.o"
		ld.lld -r --undefined=__cpu_indicator_init --undefined=__cpu_model "$gcc_runtime" -o "$cpu_features"
		llvm-ar rcs "$prefix/lib/libde265.a" "$cpu_features"
	fi
	;;
libwebp)
	PKG_CONFIG_PATH="$prefix/lib/pkgconfig" pkg-config --static --exists libwebp libwebpmux libwebpdemux
	;;
libjxl)
	# Keep JPEG XL's vendored Little CMS separate from Blanket's Little CMS.
	lcms_archive="$source_dir/build/third_party/liblcms2.a"
	cms_archive="$prefix/lib/libjxl_cms.a"
	symbols="$source_dir/lcms-symbols.txt"
	symbol_prefix=blanket_jxl_
	if [[ $RUNNER_OS == macOS ]]; then
		symbol_prefix=_blanket_jxl
	fi
	llvm-nm --extern-only --defined-only --just-symbol-name "$lcms_archive" |
		awk -v prefix="$symbol_prefix" 'NF == 1 && $1 !~ /:$/ {print $1, prefix $1}' >"$symbols"
	test -s "$symbols"
	llvm-objcopy --redefine-syms="$symbols" "$lcms_archive" "$source_dir/liblcms2.a"
	llvm-objcopy --redefine-syms="$symbols" "$cms_archive" "$source_dir/libjxl_cms_objects.a"
	llvm-ar qcLs "$source_dir/libjxl_cms.a" "$source_dir/libjxl_cms_objects.a" "$source_dir/liblcms2.a"
	mv "$source_dir/libjxl_cms.a" "$cms_archive"
	PKG_CONFIG_PATH="$prefix/lib/pkgconfig" pkg-config --static --exists libjxl libjxl_threads libjxl_cms
	;;
esac
