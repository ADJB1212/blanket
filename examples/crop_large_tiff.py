"""Export a small crop from a large TIFF using region decoding."""

import argparse
from pathlib import Path

from blanket import Image


def main() -> None:
    """Read only the raster strips or tiles that intersect the requested box."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="TIFF with unsigned 8- or 16-bit grayscale, RGB, or RGBA samples")
    parser.add_argument("output", type=Path, help="New PNG file")
    parser.add_argument("box", nargs=4, type=int, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"))
    args = parser.parse_args()

    left, top, right, bottom = args.box
    region = Image.open_region(args.source, (left, top, right, bottom), formats=("TIFF",))
    with args.output.open("xb") as output:
        region.save(output, "PNG")


if __name__ == "__main__":
    main()
