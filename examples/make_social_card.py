"""Make a social preview card from a headline and a photo."""

import argparse
from pathlib import Path

from blanket import Image, ImageDraw, ImageFont, ImageOps, ImageText


def main() -> None:
    """Crop the photo to the card and fit the headline in the text area."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo", type=Path)
    parser.add_argument("output", type=Path, help="New PNG file")
    parser.add_argument("headline")
    parser.add_argument("--font", type=Path, required=True, help="TrueType or OpenType font file")
    args = parser.parse_args()

    card = Image.new("RGB", (1200, 630), "#17243a")
    with Image.open(args.photo) as photo:
        upright = ImageOps.exif_transpose(photo).convert("RGB", bit_depth=8)
        panel = ImageOps.fit(upright, (560, 630), Image.Resampling.LANCZOS)
    card.paste(panel, (640, 0))

    title = ImageText.Text(args.headline, font=ImageFont.truetype(args.font, 72), spacing=12)
    title.wrap(520, height=490, scaling="shrink")
    ImageDraw.Draw(card).text((60, 315), title, fill="white", anchor="lm")

    with args.output.open("xb") as output:
        card.save(output, "PNG")


if __name__ == "__main__":
    main()
