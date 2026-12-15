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

case "$name" in
aom)
	repository=https://aomedia.googlesource.com/aom
	;;
x265)
	repository=https://github.com/Multicorewareinc/x265.git
	;;
libde265)
	repository=https://github.com/strukturag/libde265.git
	;;
dav1d)
	repository=https://code.videolan.org/videolan/dav1d.git
	;;
libheif)
	repository=https://github.com/strukturag/libheif.git
	;;
*)
	echo "Unknown dependency: $name" >&2
	exit 1
	;;
esac

if [[ -n ${BLANKET_SOURCE_ROOT:-} ]]; then
	cp -R "$BLANKET_SOURCE_ROOT/$name" "$source_dir"
else
	git clone --branch "$version" --depth 1 "$repository" "$source_dir"
fi
bash scripts/collect_release_licenses.sh "$source_dir" "$prefix/share/blanket-licenses/$name"

case "$name" in
x265)
	x265_archiver=llvm-ar
	cmake -S "$source_dir/source" -B "$source_dir/build" -G Ninja \
		-DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$prefix" \
		-DCMAKE_POSITION_INDEPENDENT_CODE=ON -DLIB_INSTALL_DIR=lib \
		-DENABLE_SHARED=OFF -DENABLE_CLI=OFF \
		-DENABLE_MULTILIB=ON -DMULTILIB_ARCHIVER="$x265_archiver" -DENABLE_HDR10_PLUS=ON -DENABLE_LIBNUMA=OFF
	;;
dav1d)
	meson setup "$source_dir/build" "$source_dir" \
		-Denable_tools=false -Denable_tests=false -Denable_docs=false \
		--prefix="$prefix" --libdir=lib --buildtype=release --default-library=static -Db_staticpic=true
	;;
aom)
	cmake -S "$source_dir" -B "$source_dir/build" -G Ninja \
		-DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$prefix" \
		-DCMAKE_INSTALL_LIBDIR=lib -DBUILD_SHARED_LIBS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
		-DENABLE_TESTS=OFF -DENABLE_EXAMPLES=OFF -DENABLE_DOCS=OFF -DENABLE_TOOLS=OFF -DENABLE_APPS=OFF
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
		-DENABLE_MULTITHREADING_SUPPORT=ON -DENABLE_PARALLEL_TILE_DECODING=ON \
		-DWITH_LIBSHARPYUV=OFF -DWITH_X264=OFF -DBUILD_TESTING=OFF \
		-DWITH_X265=ON -DWITH_X265_PLUGIN=OFF \
		-DWITH_EXAMPLES=OFF -DBUILD_DOCUMENTATION=OFF \
		-DWITH_EXAMPLE_HEIF_THUMB=OFF -DWITH_EXAMPLE_HEIF_VIEW=OFF \
		-DWITH_GDK_PIXBUF=OFF -DWITH_DAV1D=ON \
		-DLIBDE265_INCLUDE_DIR="$deps_dir/libde265/include" \
		-DLIBDE265_LIBRARY="$deps_dir/libde265/lib/libde265.a" \
		-DX265_INCLUDE_DIR="$x265_includedir" \
		-DX265_LIBRARY="$x265_libdir/libx265.a" \
		-DDAV1D_INCLUDE_DIR="$deps_dir/dav1d/include" \
		-DDAV1D_LIBRARY="$deps_dir/dav1d/lib/libdav1d.a" \
		-DAOM_INCLUDE_DIR="$deps_dir/aom/include" \
		-DAOM_LIBRARY="$deps_dir/aom/lib/libaom.a"
	;;
esac

if [[ $name == dav1d ]]; then
	ninja -C "$source_dir/build" install
else
	cmake --build "$source_dir/build" --parallel
	cmake --install "$source_dir/build"
fi

if [[ $name == aom || $name == x265 ]]; then
	# Let the Rust bindings request the archive and its private link dependencies.
	codec_pc="$prefix/lib/pkgconfig/$name.pc"
	test -s "$codec_pc"
	printf '\nblanket_static=1\n' >>"$codec_pc"
	PKG_CONFIG_PATH="$prefix/lib/pkgconfig" pkg-config --static --exists "$name"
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
esac
