"""Turn photographed receipts or pages into one upright PDF."""

import argparse
from pathlib import Path

from blanket import Image, ImageOps


def main() -> None:
    """Detect each page boundary and write pages in command-line order."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New PDF file")
    parser.add_argument("photos", type=Path, nargs="+", help="Photographs in page order")
    args = parser.parse_args()

    pages = []
    for path in args.photos:
        with Image.open(path) as photo:
            upright = ImageOps.exif_transpose(photo).convert("RGB", bit_depth=8)
            page = ImageOps.rectify_document(upright, resample=Image.Resampling.BICUBIC)
            pages.append(page)

    first, *remaining = pages
    encoded = first.encode("PDF", save_all=True, append_images=remaining, dpi=300)
    with args.output.open("xb") as output:
        output.write(encoded)


if __name__ == "__main__":
    main()
