"""Place a translucent logo in the lower-right corner of a photo."""

import argparse
from pathlib import Path

from blanket import Image, ImageOps


def main() -> None:
    """Scale the logo, lower its opacity, and composite it over the photo."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo", type=Path)
    parser.add_argument("logo", type=Path, help="Logo image, ideally a transparent PNG")
    parser.add_argument("output", type=Path, help="New PNG file")
    args = parser.parse_args()

    with Image.open(args.photo) as photo, Image.open(args.logo) as logo:
        canvas = ImageOps.exif_transpose(photo).convert("RGBA", bit_depth=8)
        mark = logo.convert("RGBA", bit_depth=8)
        mark.thumbnail((max(1, canvas.width // 5), max(1, canvas.height // 5)), Image.Resampling.LANCZOS)
        mark.putalpha(mark.getchannel("A").point(lambda alpha: round(alpha * 0.6)))

        margin = min(canvas.size) // 40
        position = (canvas.width - mark.width - margin, canvas.height - mark.height - margin)
        canvas.alpha_composite(mark, dest=position)

    with args.output.open("xb") as output:
        canvas.save(output, "PNG")


if __name__ == "__main__":
    main()
