"""Make square WebP thumbnails under a per-file upload limit."""

import argparse
from pathlib import Path

from blanket import Image, ImageOps
from blanket.Compressor import LossyImageCompressor


def main() -> None:
    """Make two square WebP thumbnails per photo."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Directory of JPEG, PNG, or WebP photos")
    parser.add_argument("output", type=Path, help="Directory for the generated thumbnails")
    parser.add_argument("--max-bytes", type=int, default=100_000)
    args = parser.parse_args()
    if args.max_bytes <= 0:
        parser.error("--max-bytes must be positive")
    if args.source.resolve() == args.output.resolve():
        parser.error("use a separate output directory")

    extensions = {".jpg", ".jpeg", ".png", ".webp"}
    photos = sorted(path for path in args.source.iterdir() if path.is_file() and path.suffix.lower() in extensions)
    if not photos:
        parser.error("source contains no JPEG, PNG, or WebP files")
    compressor = LossyImageCompressor(target_size=args.max_bytes, max_rmse=6, effort=5)

    for side in (256, 640):
        (args.output / str(side)).mkdir(parents=True, exist_ok=True)

    for photo in photos:
        print(f"Processing {photo}", flush=True)
        with Image.open(photo) as image:
            upright = ImageOps.exif_transpose(image)
            mode = "RGBA" if upright.has_transparency_data else "RGB"
            color = upright.convert(mode, bit_depth=8)
            for side in (256, 640):
                thumb = ImageOps.fit(color, (side, side), method=Image.Resampling.LANCZOS)
                destination = args.output / str(side) / f"{photo.name}.webp"
                thumb.save(destination, quality=85, compressor=compressor)
                print(f"  {destination} ({destination.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
