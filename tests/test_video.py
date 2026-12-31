from __future__ import annotations

import builtins
import json
import shutil
import subprocess
import sys
import zlib
from base64 import b85decode
from fractions import Fraction
from io import BytesIO
from random import Random
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

from blanket import CodecResourceLimitError, CorruptImageError, Image, OperationCancelledError, UnidentifiedImageError, UnsupportedCodecError, Video

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path
    from typing import Any, Literal

    from blanket._typing import ProgressCallback


@pytest.mark.parametrize("codec, depth", [(codec, 8) for codec in Video.Codec] + [(Video.Codec.HEVC, 10), (Video.Codec.HEVC, 12)])
def test_video_resolves_palette_and_premultiplied_gray(codec: Video.Codec, depth: int) -> None:
    indexed = Image.new("P", (64, 64), 0)
    indexed.putpalette([255, 0, 0] + [0] * 765)
    gray = Image.new("La", (64, 64), (64, 128))
    expected = Video.encode([indexed.convert("RGB"), gray.convert("LA")], codec=codec, bit_depth=depth)
    actual = Video.encode([indexed, gray], codec=codec, bit_depth=depth)
    assert bytes(actual) == bytes(expected)


@pytest.mark.parametrize("depth", [8, 10])
def test_video_decoded_byte_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, depth: int) -> None:
    path = tmp_path / "budget.mp4"
    video = Video.write([Image.new("RGB", (64, 64))] * 2, path, codec="hevc", bit_depth=depth)
    total = 2 * 64 * 64 * 3 * (1 if depth == 8 else 2)
    monkeypatch.setattr(Video, "MAX_DECODED_BYTES", total - 1)
    with pytest.raises(CodecResourceLimitError, match="MAX_DECODED_BYTES"):
        Video.decode(path)
    with pytest.raises(CodecResourceLimitError, match="MAX_DECODED_BYTES"):
        _ = video.frames
    assert video._frames is None
    assert len(list(Video.iter_frames(path))) == 2
    monkeypatch.setattr(Video, "MAX_DECODED_BYTES", total)
    assert len(video.frames) == 2
    monkeypatch.setattr(Video, "MAX_DECODED_BYTES", None)
    assert len(Video.decode(path).frames) == 2


@pytest.mark.parametrize("file_backed", [False, True])
def test_reencode_video_streams_uncached_frames_and_uses_cached_edits(tmp_path: Path, file_backed: bool) -> None:
    frames = (Image.new("RGB", (66, 64), color) for color in ("red", "green", "blue"))
    source = Video.write(frames, tmp_path / "source.mp4", codec=Video.Codec.AV1) if file_backed else Video.encode(frames, codec=Video.Codec.AV1)

    streamed = Video.encode(source, codec=Video.Codec.HEVC)
    assert source._frames is None
    assert bytes(streamed) == bytes(Video.encode(source.frames, codec=Video.Codec.HEVC))

    fresh = Video.encode(source, codec=Video.Codec.AV1)

    def edit_first_frame(checkpoint: int) -> None:
        if checkpoint == 0:
            fresh.frames[0].paste("white", (0, 0, 66, 64))

    edited = Video.encode(fresh, codec=Video.Codec.HEVC, progress=edit_first_frame)
    assert bytes(edited) == bytes(Video.encode(fresh.frames, codec=Video.Codec.HEVC))
    assert edited.frames[0].getpixel((0, 0)) == (255, 255, 255)


@pytest.mark.parametrize("codec", list(Video.Codec))
def test_decode_video_returns_indexable_images(tmp_path: Path, codec: Video.Codec) -> None:
    size = (70, 66)
    colors = [(220, 30, 30), (30, 220, 30), (30, 30, 220), *((level,) * 3 for level in range(40, 200, 4))]
    path = tmp_path / "frames.mp4"
    rate = Fraction(30_000, 1001)
    written = Video.write((Image.new("RGB", size, color) for color in colors), path, codec=codec, crf=18, fps=rate)

    frames = list(Video.iter_frames(path))
    assert len(frames) == len(colors)
    depth = 16 if codec == Video.Codec.VVC else 8
    scale = 257 if depth == 16 else 1
    for frame, color in zip(frames, colors, strict=True):
        assert isinstance(frame, Image.Image)
        assert (frame.mode, frame.size, frame.bit_depth) == ("RGB", size, depth)
        assert frame.getpixel((0, 0)) == pytest.approx(tuple(channel * scale for channel in color), abs=6 * scale)
    video = Video.decode(str(path))
    assert isinstance(video, Video.Video)
    assert video.size == size
    assert video.codec == codec
    assert video.fps == rate
    assert video.duration == pytest.approx(len(frames) / rate)
    assert video.frame_count == len(video.frames) == len(frames)
    assert bytes(video) == path.read_bytes()
    assert video.frames[-1] is video.frames[len(frames) - 1]
    with pytest.raises(IndexError):
        video.frames[len(frames)]
    for actual, expected, from_write in zip(video.frames, frames, written.frames, strict=True):
        assert isinstance(actual, Image.Image)
        assert (actual.mode, actual.size, actual.bit_depth) == ("RGB", size, depth)
        assert actual.tobytes() == expected.tobytes() == from_write.tobytes()


@pytest.mark.parametrize("depth", (10, 12))
def test_decode_video_uses_wide_rgb_for_high_depth_hevc(tmp_path: Path, depth: int) -> None:
    size = (70, 66)
    level = (1 << (depth - 1)) + 1
    path = tmp_path / "wide.mp4"
    frame = Image.frombytes("L", size, level.to_bytes(2, "little") * (size[0] * size[1]), bit_depth=depth)
    Video.write([frame], path, bit_depth=depth, crf=0)

    (decoded,) = Video.iter_frames(path)
    assert decoded.bit_depth == 16
    expected = level << (16 - depth)
    assert decoded.getpixel((0, 0)) == pytest.approx((expected,) * 3, abs=64)
    frame = Video.decode(path).frames[0]
    assert frame.bit_depth == 16
    assert frame.tobytes() == decoded.tobytes()


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX permissions and symlinks")
def test_write_keeps_links_and_permissions(tmp_path: Path) -> None:
    plain, target, link = (tmp_path / name for name in ("plain", "target.mp4", "link.mp4"))
    plain.touch()
    frames = [Image.new("RGB", (64, 64))]
    link.symlink_to(target.name)
    video = Video.write(frames, link, codec="hevc")
    assert link.is_symlink()
    assert target.stat().st_mode == plain.stat().st_mode
    target.chmod(0o640)
    Video.write(frames, link, codec="hevc")
    video.write(link)
    assert link.is_symlink()
    assert target.stat().st_mode & 0o777 == 0o640
    assert target.read_bytes() == bytes(video)


def test_video_iterator_is_lazy_and_keeps_yielded_frames(tmp_path: Path) -> None:
    path = tmp_path / "lazy.mp4"
    decoder = Video.iter_frames(path)
    Video.write([Image.new("RGB", (64, 64), (200, 200, 200))] * 3, path, codec=Video.Codec.AV1)
    first = next(decoder)
    decoder.close()
    assert list(decoder) == []
    assert first.getpixel((0, 0)) == pytest.approx((200, 200, 200), abs=3)


def test_decode_accepts_a_terminated_sample_entry(tmp_path: Path) -> None:
    path = tmp_path / "terminated.mov"
    source = Video.encode([Image.new("RGB", (64, 64), (200, 30, 40))], codec="h264")
    path.write_bytes(edit_h264_entry(bytes(source), matrix=6, after=bytes(4)))
    assert Video.decode(path).frames[0] == source.frames[0]


def test_decode_rejects_invalid_video(tmp_path: Path) -> None:
    path = tmp_path / "invalid.mp4"
    with pytest.raises(FileNotFoundError):
        next(Video.iter_frames(path))
    path.write_bytes(b"not a video")
    with pytest.raises(UnidentifiedImageError):
        Video.decode(path)


def test_decode_rejects_mixed_hevc_sample_depths(tmp_path: Path) -> None:
    # A 64x64 gray stream whose SPS declares 8-bit luma and 10-bit chroma.
    encoded = "c-muNV30{GsVvAW&d+6FU}6B#Kx~v-U}DI?z`&TBl32n30X9I)rNOwKBjIO#kWvDW$HT;UK`^|<utnhS`3)dh2F3>}``bhgJU0fK^*uK~zYHjvlUtUN!hj0ofS8$qkpYAdfDug<8sC8dFJJ<q=8~esY#=+PBpYleI~LQJF?14RuLF$1B%hm-nFwSk<fdTvSLhKiTQ?&mrwArdmYI@@tS}77&-X~oOUX$EsbM^oo0*peWQdgIf(=D>f=UWRP9~)&H4Vv$Jf%fB3J^A9S8+*F4v>AXxTH7*NzJ*8vSdRX-UNBbfx!bvd*D=o4kZ5n2a**)Q=J(ZL1|zD#NQtn{`~#%gMq=Hc>&NA2?s_V#{d683YbAEm_bNx>I}|>KuK*UMn*K51qzL<sZ(cp8tvR6AYiJ{01^Ze{49%r>e*cw4;F1v0tLQAaY;!rl3SUfv_>*eoDmVdj7Vz0`2T;fyG4MZQ;a4j0~AX}6N8zd0F<jj@;ykL4~PYzG|;@{d?dX(0Au-TcK"
    path = tmp_path / "mixed.mp4"
    path.write_bytes(zlib.decompress(b85decode(encoded)))
    with pytest.raises(UnsupportedCodecError, match="chroma bit depth"):
        Video.decode(path)


@pytest.mark.parametrize("codec", list(Video.Codec))
def test_decode_does_not_require_numpy_or_ffmpeg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, codec: Video.Codec) -> None:
    path = tmp_path / f"{codec}.mp4"
    Video.write([Image.new("RGB", (64, 64), (40, 120, 200))], path, codec=codec)
    real_import = builtins.__import__

    def without_numpy(name: str, *args: Any, **kwargs: Any):
        if name.partition(".")[0] == "numpy":
            raise ImportError("NumPy is unavailable")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_numpy)
    monkeypatch.setitem(sys.modules, "numpy", None)
    monkeypatch.setenv("PATH", str(tmp_path))
    video = Video.decode(path)
    (frame,) = video.frames
    assert isinstance(frame, Image.Image)
    assert frame.size == (64, 64)


@pytest.mark.parametrize(("tag", "profile"), [("avc1", "baseline"), ("avc1", "main"), ("avc3", "high")])
def test_decode_external_h264(tmp_path: Path, tag: str, profile: str) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("FFmpeg is required")
    encoders = subprocess.run([ffmpeg, "-hide_banner", "-encoders"], capture_output=True, check=True, text=True, timeout=10).stdout
    if not any(line.split()[1:2] == ["libx264"] for line in encoders.splitlines()):
        pytest.skip("FFmpeg needs a libx264 encoder")
    path = tmp_path / "external.mp4"
    size = (66, 50)
    levels = list(range(16, 236, 11))
    pixels = b"".join(bytes([level]) * (66 * 50) + bytes([128]) * (66 * 25) for level in levels)
    subprocess.run(
        [ffmpeg, "-v", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", "66x50", "-r", "24", "-i", "pipe:0", "-c:v", "libx264", "-tag:v", tag, "-profile:v", profile, "-crf", "12", "-movflags", "+faststart", str(path)],
        input=pixels,
        check=True,
        timeout=30,
    )
    video = Video.decode(path)
    assert (video.codec, video.size, video.fps) == ("h264", size, 24)
    for frame, level in zip(video.frames, levels, strict=True):
        expected = (level - 16) * 255 / 219
        assert frame.getpixel((65, 49)) == pytest.approx((expected,) * 3, abs=3)


def edit_h264_entry(data: bytes, *, matrix: int, before: bytes = b"", after: bytes = b"") -> bytes:
    """Change the coded matrix and add boxes around the decoder configuration."""
    # Primaries and transfer are 2 (unspecified), and the matrix is 6. These fields start one bit into a byte.
    coded = bytes.fromhex("81010352")
    assert data.count(coded) == 1
    data = data.replace(coded, b"\x81\x01" + ((matrix << 7) | 0x52).to_bytes(2, "big"))
    start = data.rindex(b"avcC") - 4
    end = start + int.from_bytes(data[start : start + 4], "big")
    edited = bytearray(data[:start] + before + data[start:end] + after + data[end:])
    for tag in (b"moov", b"trak", b"mdia", b"minf", b"stbl", b"stsd", b"avc1"):
        size = data.rindex(tag) - 4
        edited[size : size + 4] = (int.from_bytes(data[size : size + 4], "big") + len(before) + len(after)).to_bytes(4, "big")
    return bytes(edited)


def colr_box(kind: bytes, payload: bytes) -> bytes:
    return (12 + len(payload)).to_bytes(4, "big") + b"colr" + kind + payload


def test_h264_unspecified_matrix_uses_the_container(tmp_path: Path) -> None:
    path = tmp_path / "color.mp4"
    source = bytes(Video.encode([Image.new("RGB", (64, 64), (200, 30, 40))], codec="h264"))
    path.write_bytes(edit_h264_entry(source, matrix=1))
    expected = Video.decode(path).frames[0]
    path.write_bytes(edit_h264_entry(source, matrix=2))
    assert Video.decode(path).frames[0] != expected
    path.write_bytes(edit_h264_entry(source, matrix=2, before=colr_box(b"nclx", bytes((0, 1, 0, 1, 0, 1, 0)))))
    assert Video.decode(path).frames[0] == expected


def test_h264_rejects_invalid_parameters() -> None:
    image = Image.new("RGB", (64, 64))
    for crf in (0, 52):
        with pytest.raises(ValueError, match="crf"):
            Video.encode([image], codec="h264", crf=crf)
    with pytest.raises(ValueError, match="bit_depth"):
        Video.encode([image], codec="h264", bit_depth=10)
    with pytest.raises(ValueError, match="even"):
        Video.encode([Image.new("L", (65, 64))], codec="h264")


@pytest.mark.parametrize("matrix", [8, 14])
def test_decode_rejects_unsupported_matrix_coefficients(tmp_path: Path, matrix: int) -> None:
    path = tmp_path / "matrix.mp4"
    path.write_bytes(edit_h264_entry(bytes(Video.encode([Image.new("RGB", (64, 64))], codec="h264")), matrix=matrix))
    with pytest.raises(UnsupportedCodecError, match=f"matrix coefficients: {matrix}"):
        Video.decode(path)


def test_h264_rejects_malformed_mp4(tmp_path: Path) -> None:
    path = tmp_path / "bad.mp4"
    data = bytearray(bytes(Video.encode([Image.new("L", (64, 64))], codec="h264")))
    config = data.index(b"avcC") + 4
    data[config + 4] = 0xFE
    path.write_bytes(data)
    with pytest.raises(CorruptImageError, match="avcC"):
        Video.decode(path)
    data[config + 4] = 0xFF
    broken = data.copy()
    broken[config + 12 : config + 16] = bytes(4)
    path.write_bytes(broken)
    with pytest.raises(CorruptImageError, match="sequence parameter set"):
        Video.decode(path)
    sample = data.index(b"mdat") + 12
    data[sample : sample + 4] = b"\xff" * 4
    path.write_bytes(data)
    with pytest.raises(CorruptImageError, match="NAL"):
        next(Video.iter_frames(path))


@pytest.mark.parametrize("color", [colr_box(b"nclc", bytes((0, 1, 0, 1, 0, 1))), colr_box(b"prof", bytes(132)) + colr_box(b"nclx", bytes((0, 1, 0, 1, 0, 1, 0)))])
def test_decode_reads_every_container_color_box(tmp_path: Path, color: bytes) -> None:
    path = tmp_path / "color.mp4"
    source = bytes(Video.encode([Image.new("RGB", (64, 64), (200, 30, 40))], codec="h264"))
    path.write_bytes(edit_h264_entry(source, matrix=1))
    expected = Video.decode(path).frames[0]
    path.write_bytes(edit_h264_entry(source, matrix=2, before=color))
    assert Video.decode(path).frames[0] == expected


def test_decode_rejects_unsupported_codec(tmp_path: Path) -> None:
    path = tmp_path / "vp9.mp4"
    data = bytes(Video.encode([Image.new("RGB", (64, 64), (10, 20, 30))], codec=Video.Codec.HEVC))
    path.write_bytes(data.replace(b"hvc1", b"vp09", 1))
    with pytest.raises(UnsupportedCodecError, match="unsupported MP4 video codec 'vp09'"):
        next(Video.iter_frames(path))


@pytest.mark.parametrize(("codec", "box"), [("h264", b"avcC"), ("hevc", b"hvcC"), ("av1", b"av1C"), ("vvc", b"vvcC")])
def test_encode_returns_video_with_metadata(tmp_path: Path, codec: Literal["h264", "hevc", "av1", "vvc"], box: bytes) -> None:
    image = Image.new("L", (64, 64), 128)
    video = Video.encode((image for _ in range(6)), codec=codec)
    assert isinstance(video, Video.Video)
    assert video.size == (video.width, video.height) == (64, 64)
    assert video.fps == 30
    assert video.codec == codec
    assert video.format == "MP4"
    assert video.frame_count == 6
    assert video.duration == pytest.approx(0.2)

    first = tmp_path / "first.mp4"
    second = tmp_path / "second.mp4"
    video.write(first)
    video.write(str(second))
    data = first.read_bytes()
    assert video.nbytes == len(data)
    assert bytes(video) == video.tobytes() == data
    assert data[4:8] == b"ftyp"
    assert box in data
    assert len(video.frames) == 6
    assert video.frames[0].tobytes() == next(Video.iter_frames(first)).tobytes()
    if codec == "av1":
        ftyp_size = int.from_bytes(data[:4], "big")
        assert b"av01" in data[16:ftyp_size]
    if codec == "vvc":
        ftyp_size = int.from_bytes(data[:4], "big")
        assert b"vvc1" in data[16:ftyp_size]
    assert second.read_bytes() == data


@pytest.mark.parametrize("codec", list(Video.Codec))
@pytest.mark.parametrize(("dtype", "shape"), [("uint16", (3, 64, 128)), ("uint8", (3, 64, 128, 3))])
def test_encode_and_write_frame_arrays(codec: Video.Codec, dtype: str, shape: tuple[int, ...]) -> None:
    frames = np.arange(np.prod(shape), dtype=np.int64).astype(dtype).reshape(shape)[::-1, :, ::2]
    expected = Video.encode([Image.fromarray(frame) for frame in frames], codec=codec)

    encoded = Video.encode(frames, codec=codec)
    assert encoded.frame_count == 3
    assert encoded.size == (64, 64)
    assert bytes(encoded) == bytes(expected)

    with BytesIO() as stream:
        written = Video.write(frames, stream, codec=codec)
        assert stream.getvalue() == bytes(written) == bytes(expected)


@pytest.mark.parametrize(("codec", "tag"), [("h264", "avc1"), ("hevc", "hvc1"), ("av1", "av01"), ("vvc", "vvc1")])
@pytest.mark.parametrize("rate", [29, Fraction(30_000, 1001)])
def test_encode_video_interoperability(tmp_path: Path, codec: Literal["h264", "hevc", "av1", "vvc"], tag: str, rate: int | Fraction) -> None:
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if ffmpeg is None or ffprobe is None:
        pytest.skip("FFmpeg and ffprobe are required")
    if codec == "vvc":
        decoders = subprocess.run([ffmpeg, "-hide_banner", "-decoders"], capture_output=True, check=True, text=True, timeout=10).stdout
        if not any(line.split()[1:2] == ["vvc"] for line in decoders.splitlines()):
            pytest.skip("FFmpeg needs a VVC decoder")
    size = (70, 66)
    colors = [(220, 30, 30), (30, 220, 30), (30, 30, 220)]
    frames = [Image.new("RGBA", size, (*colors[0], 0)), Image.new("RGB", size, colors[1]).convert("RGB", bit_depth=16), Image.new("RGB", size, colors[2]).convert("YCbCr")]
    gray_colors = [(level,) * 3 for level in range(40, 200, 4)]
    colors.extend(gray_colors)
    frames.extend(Image.new("RGB", size, color) for color in gray_colors)
    path = tmp_path / "video.mp4"
    video = Video.write(iter(frames), path, fps=rate, crf=18, codec=codec)
    assert video.fps == rate
    assert video.duration == pytest.approx(len(colors) / rate)
    probe = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "stream=codec_name,codec_tag_string,width,height,r_frame_rate,time_base,start_time,duration,nb_frames:frame=pict_type,pts", "-of", "json", str(path)], capture_output=True, check=True, timeout=30
    )
    info = json.loads(probe.stdout)
    (stream,) = info["streams"]
    assert (stream["codec_name"], stream["codec_tag_string"]) == (codec, tag)
    assert (stream["width"], stream["height"]) == size
    assert stream["r_frame_rate"] == f"{rate.numerator}/{rate.denominator}"
    assert stream["time_base"] == f"1/{rate.numerator}"
    assert stream["nb_frames"] == str(len(colors))
    assert float(stream["start_time"]) == 0
    assert float(stream["duration"]) == pytest.approx(len(colors) / rate)
    assert [frame["pts"] for frame in info["frames"]] == [i * rate.denominator for i in range(len(colors))]
    if codec in ("h264", "hevc"):
        assert any(frame["pict_type"] == "B" for frame in info["frames"])
    decoded = subprocess.run([ffmpeg, "-v", "error", "-i", str(path), "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"], capture_output=True, check=True, timeout=30).stdout
    frame_bytes = size[0] * size[1] * 3
    assert len(decoded) == len(colors) * frame_bytes
    for index, color in enumerate(colors):
        start = index * frame_bytes
        assert tuple(decoded[start : start + 3]) == pytest.approx(color, abs=6)


@pytest.mark.parametrize("depth", [10, 12])
def test_encode_high_depth_hevc_interoperability(tmp_path: Path, depth: int) -> None:
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if ffmpeg is None or ffprobe is None:
        pytest.skip("FFmpeg and ffprobe are required")

    width, height = 70, 66
    center = 1 << (depth - 1)
    levels = (center + 1, center + (1 << (depth - 9)) + 1)
    low = Image.fromarray(np.full((height, width), levels[0], dtype=np.uint16), mode="L", bit_depth=depth)
    high = np.full((height, width), levels[1] << (16 - depth), dtype=np.uint16)
    red = np.full((height, width, 3), (65535, 0, 0), dtype=np.uint16)
    frames = [low, high, red]
    path = tmp_path / "high_depth.mp4"
    video = Video.write(frames, path, codec="x265", bit_depth=depth, crf=0)
    assert video.frame_count == len(frames)
    data = path.read_bytes()
    config = data.index(b"hvcC") + 4
    assert data[config + 17 : config + 19] == bytes([0xF8 | (depth - 8)] * 2)

    pixel_format = f"yuv420p{depth}le"
    probe = subprocess.run([ffprobe, "-v", "error", "-show_entries", "stream=pix_fmt,color_range", "-of", "json", str(path)], capture_output=True, check=True, timeout=30)
    assert json.loads(probe.stdout)["streams"] == [{"pix_fmt": pixel_format, "color_range": "pc"}]
    decoded = subprocess.run([ffmpeg, "-v", "error", "-i", str(path), "-pix_fmt", pixel_format, "-f", "rawvideo", "pipe:1"], capture_output=True, check=True, timeout=30).stdout
    luma_samples = width * height
    chroma_samples = luma_samples // 4
    first, second, third = np.frombuffer(decoded, dtype="<u2").reshape((len(frames), luma_samples + 2 * chroma_samples))
    for frame, level in zip((first, second), levels, strict=True):
        np.testing.assert_array_equal(frame[:luma_samples], level)
        np.testing.assert_array_equal(frame[luma_samples:], center)
    maximum = 2 * center - 1
    assert int(third[0]) == pytest.approx(round(maximum * 0.299), abs=2)
    assert int(third[luma_samples]) == pytest.approx(round(center - maximum * 0.16874), abs=2)
    assert int(third[luma_samples + chroma_samples]) == pytest.approx(maximum, abs=2)


def test_encode_hevc_rejects_invalid_input() -> None:
    image = Image.new("RGB", (64, 64))
    with pytest.raises(ValueError, match="at least one"):
        Video.encode([])
    with pytest.raises(ValueError, match="at least one"):
        Video.encode(np.zeros((0, 64, 64), dtype=np.uint8))
    with pytest.raises(TypeError, match="frame 1 must be a Blanket Image or pixel array"):
        Video.encode([image, cast("Image.Image", None)])
    with pytest.raises(ValueError, match="even dimensions"):
        Video.encode([Image.new("RGB", (65, 64))])
    with pytest.raises(ValueError, match="at least 64"):
        Video.encode([Image.new("RGB", (32, 64))])
    with pytest.raises(ValueError, match="frame 1 has size"):
        Video.encode([image, Image.new("RGB", (66, 64))])
    with pytest.raises(ValueError, match="fps"):
        Video.encode([image], fps=0)
    for rate in (Fraction(10**9 + 1, 10**6), Fraction(2**32 - 1, 2**27)):
        with pytest.raises(ValueError, match="fps terms are too large"):
            Video.encode([image], fps=rate, codec="av1")
    with pytest.raises(ValueError, match="crf"):
        Video.encode([image], crf=52)
    with pytest.raises(ValueError, match="HEVC bit_depth must be 8, 10, or 12"):
        Video.encode([image], bit_depth=16)


@pytest.mark.parametrize("codec", [Video.Codec.AV1, Video.Codec.VVC])
def test_encode_rejects_high_depth_for_other_codecs(codec: Video.Codec) -> None:
    with pytest.raises(ValueError, match="bit_depth must be 8"):
        Video.encode([Image.new("L", (64, 64))], codec=codec, bit_depth=10)


def test_encode_av1_small_frame_and_invalid_options() -> None:
    image = Image.new("RGB", (16, 18))
    video = Video.encode([image], codec="av1", crf=63)
    assert video.size == (16, 18)
    assert video.frame_count == 1
    with pytest.raises(ValueError, match="even dimensions"):
        Video.encode([Image.new("RGB", (17, 18))], codec="av1")
    with pytest.raises(ValueError, match="crf"):
        Video.encode([image], codec="av1", crf=64)


def test_encode_vvc_dimensions_and_quality_bounds() -> None:
    image = Image.new("RGB", (16, 18))
    for qp in (0, 63):
        video = Video.encode([image], codec=Video.Codec.VVC, fps=Fraction(1, 2), crf=qp)
        assert video.frame_count == 1
        assert video.size == (16, 18)
        assert video.fps == Fraction(1, 2)
    with pytest.raises(ValueError, match="positive even dimensions"):
        Video.encode([Image.new("RGB", (17, 18))], codec=Video.Codec.VVC)
    with pytest.raises(ValueError, match="crf"):
        Video.encode([image], codec=Video.Codec.VVC, crf=64)


@pytest.mark.parametrize("dtype", ["uint8", "uint16"])
def test_strided_video_frames_and_repeated_exports(dtype: str) -> None:
    storage = bytearray(1 + 2 * 66 * 132 * 3 * np.dtype(dtype).itemsize)
    pixels = np.ndarray((2, 66, 132, 3), dtype=dtype, buffer=storage, offset=1)
    pixels[:] = np.random.default_rng(5).integers(0, 1 << (8 * pixels.itemsize), pixels.shape, dtype=dtype)
    frames = pixels[::-1, 64:0:-1, ::-2]
    video = Video.encode(frames)
    data = bytes(video)
    assert video.tobytes() is data
    assert data == bytes(Video.encode(list(frames))) == bytes(Video.encode(frames.copy()))
    assert len(video.frames) == 2


def test_write_to_binary_streams() -> None:
    image = Image.new("RGB", (64, 64))
    with BytesIO() as stream:

        class ShortWriter:
            def write(self, data: bytes, /) -> int:
                return stream.write(data[:7])

        stream.write(b"prefix")
        video = Video.write([image], ShortWriter(), codec=Video.Codec.AV1)
        assert not stream.closed
        assert stream.getvalue() == b"prefix" + video.tobytes()
    with BytesIO() as stream:
        checkpoints: list[int] = []
        video.write(stream, progress=checkpoints.append)
        assert stream.getvalue() == bytes(video)
        assert checkpoints == [0]


@pytest.mark.parametrize("codec", list(Video.Codec))
def test_encode_progress_reports_submission_and_finalization(codec: Video.Codec) -> None:
    image = Image.new("RGB", (64, 64))
    checkpoints: list[int] = []

    def frames() -> Iterator[Image.Image]:
        for position in range(3):
            assert checkpoints == list(range(position + 1))
            yield image

    video = Video.encode(frames(), codec=codec, progress=checkpoints.append)
    assert checkpoints == list(range(len(checkpoints)))
    assert len(checkpoints) >= 5
    assert bytes(video) == bytes(Video.encode([image] * 3, codec=codec))


def test_write_progress_continues_after_encoding() -> None:
    frames = [Image.new("RGB", (64, 64))] * 3
    encoding: list[int] = []
    Video.encode(frames, codec=Video.Codec.AV1, progress=encoding.append)

    checkpoints: list[int] = []
    with BytesIO() as stream:
        video = Video.write(frames, stream, codec=Video.Codec.AV1, progress=checkpoints.append)
        assert stream.getvalue() == bytes(video)
    assert checkpoints == [*encoding, len(encoding)]


@pytest.mark.parametrize("codec", list(Video.Codec))
def test_write_streams_packets_to_disk_during_encoding(tmp_path: Path, codec: Video.Codec) -> None:
    image = Image.new("RGB", (64, 64))
    path = tmp_path / "video.mp4"
    path.write_bytes(b"original")

    def frames() -> Iterator[Image.Image]:
        for _ in range(160):
            yield image
        assert path.read_bytes() == b"original"
        (staged,) = (file for file in tmp_path.iterdir() if file != path)
        with staged.open("rb") as source:
            header_size = int.from_bytes(source.read(4), "big") + 16
        assert staged.stat().st_size > header_size
        yield image

    video = Video.write(frames(), path, codec=codec)
    original = path.read_bytes()
    assert video.frame_count == 161
    assert video.nbytes == len(original)
    assert bytes(video) == original
    assert list(tmp_path.iterdir()) == [path]

    video.write(path)
    assert path.read_bytes() == original
    with BytesIO() as stream:
        video.write(stream)
        assert stream.getvalue() == original


def test_video_progress_cancellation_and_errors_preserve_destination(tmp_path: Path) -> None:
    image = Image.new("RGB", (64, 64))
    path = tmp_path / "existing.mp4"
    path.write_bytes(b"original")
    video = Video.encode([image], codec=Video.Codec.AV1)
    encoding: list[int] = []
    Video.encode([image], codec=Video.Codec.AV1, progress=encoding.append)
    for stop in (0, 1, 2, len(encoding)):
        consumed: list[Image.Image] = []

        def frames() -> Iterator[Image.Image]:
            consumed.append(image)
            yield image

        with pytest.raises(OperationCancelledError):
            Video.write(frames(), path, codec=Video.Codec.AV1, progress=lambda completed: completed < stop)
        assert consumed == ([image] if stop else [])
        assert path.read_bytes() == b"original"
        assert list(tmp_path.iterdir()) == [path]

    error = RuntimeError("callback failed")

    def fail(_completed: int) -> None:
        raise error

    with pytest.raises(RuntimeError) as raised:
        video.write(path, progress=fail)
    assert raised.value is error
    assert path.read_bytes() == b"original"

    with pytest.raises(TypeError, match="progress must be callable"):
        Video.encode([image], progress=cast("ProgressCallback", 1))


def test_write_progress_can_cancel_between_chunks(tmp_path: Path) -> None:
    size = (1024, 1024)
    image = Image.frombytes("L", size, Random(0).randbytes(size[0] * size[1]))
    video = Video.encode([image], codec=Video.Codec.AV1, crf=0)
    data = bytes(video)
    path = tmp_path / "partial.mp4"

    with BytesIO() as stream:
        for destination in (path, stream):
            with pytest.raises(OperationCancelledError):
                video.write(destination, progress=lambda completed: completed == 0)
        partial = stream.getvalue()
        assert partial == path.read_bytes()
    assert 0 < len(partial) < len(data)
    assert data.startswith(partial)
    video.write(path, progress=lambda _: None)
    assert path.read_bytes() == data


@pytest.mark.parametrize(
    ("name", "codec"),
    [
        ("av1", Video.Codec.AV1),
        ("h264", Video.Codec.H264),
        ("H.264", Video.Codec.H264),
        ("x264", Video.Codec.H264),
        ("avc", Video.Codec.AVC),
        ("hevc", Video.Codec.HEVC),
        ("x265", Video.Codec.HEVC),
        ("h265", Video.Codec.HEVC),
        ("H.265", Video.Codec.HEVC),
        ("vvc", Video.Codec.VVC),
        ("vvenc", Video.Codec.VVC),
        ("libvvenc", Video.Codec.VVC),
        ("h266", Video.Codec.VVC),
        ("H.266", Video.Codec.VVC),
    ],
)
def test_video_codec_names(name: str, codec: Video.Codec) -> None:
    image = Image.new("RGB", (64, 64))
    assert Video.encode([image], codec=name).codec == codec


def test_video_invalid_codec_and_frame_rates() -> None:
    image = Image.new("RGB", (64, 64))
    assert Video.encode([image], codec="AV1", fps=Fraction(48, 2)).fps == 24
    with pytest.raises(ValueError, match="unsupported video codec"):
        Video.encode([image], codec="vp9")
    with pytest.raises(ValueError, match="fps"):
        Video.encode([image], fps=Fraction(-30000, 1001))
    with pytest.raises(ValueError, match="fps"):
        Video.encode([image], fps=Fraction(1, 2**32))


@pytest.mark.parametrize(("dtype", "shape"), [("uint8", (3, 64, 66)), ("uint8", (3, 64, 66, 2)), ("uint8", (3, 64, 66, 3)), ("uint8", (3, 64, 66, 4)), ("uint16", (3, 64, 66)), ("uint16", (3, 64, 66, 3)), ("uint16", (3, 64, 66, 4))])
def test_encode_contiguous_and_readonly_arrays_and_mapped_images(dtype: str, shape: tuple[int, ...]) -> None:
    frames = (np.arange(np.prod(shape), dtype=np.int64) * 19).astype(dtype).reshape(shape)
    expected = Video.encode([Image.fromarray(frame) for frame in frames], codec=Video.Codec.HEVC)
    assert bytes(Video.encode(frames, codec=Video.Codec.HEVC)) == bytes(expected)
    assert bytes(Video.encode(list(frames), codec=Video.Codec.HEVC)) == bytes(expected)

    readonly = frames.copy()
    readonly.setflags(write=False)
    assert bytes(Video.encode(readonly, codec=Video.Codec.HEVC)) == bytes(expected)

    if len(shape) != 4 or shape[-1] != 2 or dtype != "uint16":
        mapped = [Image.fromarray(frame, copy=False) for frame in frames]
        assert bytes(Video.encode(mapped, codec=Video.Codec.HEVC)) == bytes(expected)


@pytest.mark.parametrize("depth", [10, 12])
def test_encode_direct_wide_and_alpha_modes_match_rgb_conversion(depth: int) -> None:
    size = (66, 64)
    rng = np.random.default_rng(7)
    l16 = rng.integers(0, 65536, (64, 66), dtype=np.uint16)
    rgb16 = rng.integers(0, 65536, (64, 66, 3), dtype=np.uint16)
    rgba16 = np.concatenate([rgb16, np.full((64, 66, 1), 12345, dtype=np.uint16)], axis=-1)
    la8 = np.stack([rng.integers(0, 256, (64, 66), dtype=np.uint8), np.full((64, 66), 77, dtype=np.uint8)], axis=-1)

    for source in [
        Image.fromarray(l16, mode="L", bit_depth=16),
        Image.fromarray(l16 >> (16 - depth), mode="L", bit_depth=depth),
        Image.fromarray(l16),
        Image.fromarray(rgb16, mode="RGB", bit_depth=16),
        Image.fromarray(rgba16, mode="RGBA", bit_depth=16),
        Image.fromarray(rgba16 >> (16 - depth), mode="RGBA", bit_depth=depth),
        Image.fromarray(la8, mode="LA"),
        Image.new("RGBX", size, (10, 20, 30, 99)),
    ]:
        direct = Video.encode([source], codec=Video.Codec.HEVC, bit_depth=depth)
        if source.mode == "I;16":
            converted = source.convert("L", bit_depth=16).convert("RGB", bit_depth=depth)
        elif source.mode in ("LA", "RGBX"):
            converted = source.convert("RGB").convert("RGB", bit_depth=depth)
        else:
            converted = source.convert("RGB", bit_depth=depth)
        via_rgb = Video.encode([converted], codec=Video.Codec.HEVC, bit_depth=depth)
        assert bytes(direct) == bytes(via_rgb), f"mismatch for {source.mode} ({source.bit_depth}-bit) -> {depth}-bit"

    rgbx = Image.new("RGBX", size, (40, 80, 120, 255))
    assert bytes(Video.encode([rgbx], codec=Video.Codec.AV1)) == bytes(Video.encode([rgbx.convert("RGB")], codec=Video.Codec.AV1))
    la = Image.fromarray(la8, mode="LA")
    assert bytes(Video.encode([la], codec=Video.Codec.AV1)) == bytes(Video.encode([la.convert("L")], codec=Video.Codec.AV1))
