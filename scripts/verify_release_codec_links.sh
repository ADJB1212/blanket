#!/usr/bin/env bash
set -euo pipefail

binary=$(mktemp "${RUNNER_TEMP:-${TMPDIR:-/tmp}}/blanket-codec-links.XXXXXX")
trap 'rm -f "$binary"' EXIT
codec_library='lib(aom|brotlicommon|brotlidec|brotlienc|dav1d|de265|heif|hwy|jxl|jxl_cms|jxl_threads|lcms2|sharpyuv|vvdec|vvenc|webp|webpdemux|webpmux|x265)[.-]'

for wheel in "$@"; do
	unzip -p "$wheel" 'blanket/_blanket*.so' >"$binary"
	if [[ $RUNNER_OS == macOS ]]; then
		dependencies=$(otool -L "$binary")
	else
		dependencies=$(readelf -d "$binary" | awk '/\(NEEDED\)/')
	fi
	if [[ $dependencies =~ $codec_library ]]; then
		printf 'Unexpected shared codec library in %s\n%s\n' "$wheel" "$dependencies" >&2
		exit 1
	fi
done
