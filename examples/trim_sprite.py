"""Trim transparent padding from a game sprite and report its original offset."""

import argparse
import json
from pathlib import Path

from blanket import Image, ImageOps


def main() -> None:
    """Keep the tight crop and print the placement needed to restore it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Sprite PNG")
    parser.add_argument("output", type=Path, help="New trimmed PNG file")
    args = parser.parse_args()

    with Image.open(args.source, formats=("PNG",)) as sprite:
        original_size = sprite.size
        bounds, trimmed = ImageOps.trim_alpha(sprite)
    if bounds is None:
        parser.error("sprite has no visible pixels")

    with args.output.open("xb") as output:
        trimmed.save(output, "PNG")
    print(json.dumps({"original_size": original_size, "offset": bounds[:2], "trimmed_size": trimmed.size}))


if __name__ == "__main__":
    main()
