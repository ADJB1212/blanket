"""Compare JPEG and WebP sizes and fidelity at several quality settings."""

import argparse
import csv
import sys
from pathlib import Path

from blanket import Image, ImageMetrics, ImageOps


def main() -> None:
    """Encode, decode, and score each candidate against the same reference."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo", type=Path, help="Opaque sRGB photo at least 8 by 8 pixels")
    args = parser.parse_args()

    with Image.open(args.photo) as photo:
        reference = ImageOps.exif_transpose(photo).convert("RGB", bit_depth=8)

    report = csv.writer(sys.stdout)
    report.writerow(["format", "quality", "bytes", "ssimulacra2"])
    for format_name in ("JPEG", "WEBP"):
        for quality in (60, 75, 90):
            encoded = reference.encode(format_name, quality=quality, exif=None, xmp=None, icc_profile=None)
            with Image.decode(encoded) as decoded:
                score = ImageMetrics.ssimulacra2(reference, decoded)
            report.writerow([format_name, quality, len(encoded), f"{score:.2f}"])


if __name__ == "__main__":
    main()
