from __future__ import annotations

import json
import shutil
import subprocess
from fractions import Fraction
from io import BytesIO
from typing import TYPE_CHECKING

import pytest

from blanket import Image, Video

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Literal


@pytest.mark.parametrize(("codec", "box"), [("hevc", b"hvcC"), ("av1", b"av1C"), ("vvc", b"vvcC")])
def test_encode_returns_video_with_metadata(tmp_path: Path, codec: Literal["hevc", "av1", "vvc"], box: bytes) -> None:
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
    if codec == "av1":
        ftyp_size = int.from_bytes(data[:4], "big")
        assert b"av01" in data[16:ftyp_size]
    if codec == "vvc":
        ftyp_size = int.from_bytes(data[:4], "big")
        assert b"vvc1" in data[16:ftyp_size]
    assert second.read_bytes() == data


@pytest.mark.parametrize(("codec", "tag"), [("hevc", "hvc1"), ("av1", "av01"), ("vvc", "vvc1")])
@pytest.mark.parametrize("rate", [29, Fraction(30_000, 1001)])
def test_encode_video_interoperability(tmp_path: Path, codec: Literal["hevc", "av1", "vvc"], tag: str, rate: int | Fraction) -> None:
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
    if codec == "hevc":
        assert any(frame["pict_type"] == "B" for frame in info["frames"])
    decoded = subprocess.run([ffmpeg, "-v", "error", "-i", str(path), "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"], capture_output=True, check=True, timeout=30).stdout
    frame_bytes = size[0] * size[1] * 3
    assert len(decoded) == len(colors) * frame_bytes
    for index, color in enumerate(colors):
        start = index * frame_bytes
        assert tuple(decoded[start : start + 3]) == pytest.approx(color, abs=6)


def test_encode_hevc_rejects_invalid_input() -> None:
    image = Image.new("RGB", (64, 64))
    with pytest.raises(ValueError, match="at least one"):
        Video.encode([])
    with pytest.raises(ValueError, match="even dimensions"):
        Video.encode([Image.new("RGB", (65, 64))])
    with pytest.raises(ValueError, match="at least 64"):
        Video.encode([Image.new("RGB", (32, 64))])
    with pytest.raises(ValueError, match="frame 1 has size"):
        Video.encode([image, Image.new("RGB", (66, 64))])
    with pytest.raises(ValueError, match="fps"):
        Video.encode([image], fps=0)
    with pytest.raises(ValueError, match="crf"):
        Video.encode([image], crf=52)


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
        video.write(stream)
        assert stream.getvalue() == bytes(video)


@pytest.mark.parametrize(
    ("name", "codec"),
    [
        ("av1", Video.Codec.AV1),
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
