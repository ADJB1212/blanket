"""Turn a sequence of still photos into an MP4 time-lapse."""

import argparse
from pathlib import Path

from blanket import Image, ImageBatch, ImageOps, Video


def prepare_frame(photo: Image.Image) -> Image.Image:
    """Fit the photo on a 720p canvas while preserving its aspect ratio."""
    upright = ImageOps.exif_transpose(photo).convert("RGB", bit_depth=8)
    return ImageOps.pad(upright, (1280, 720), Image.Resampling.LANCZOS, color="black")


def main() -> None:
    """Stream the photos to the AV1 encoder in command-line order."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="MP4 destination")
    parser.add_argument("photos", type=Path, nargs="+")
    parser.add_argument("--fps", type=int, default=24)
    args = parser.parse_args()
    if args.output.resolve() in {path.resolve() for path in args.photos}:
        parser.error("output must be separate from the input photos")

    pipeline = ImageBatch.Pipeline([prepare_frame])
    frames = pipeline.iter(args.photos, max_workers=2)
    Video.write(frames, args.output, fps=args.fps, codec=Video.Codec.AV1)


if __name__ == "__main__":
    main()
