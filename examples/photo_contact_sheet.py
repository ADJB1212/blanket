"""Make a numbered proof sheet for reviewing a photo shoot."""

import argparse
from pathlib import Path

from blanket import Image, ImageDraw, ImageOps


def main() -> None:
    """Arrange photos in a grid and print the source path for each number."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New PNG file")
    parser.add_argument("photos", type=Path, nargs="+")
    parser.add_argument("--columns", type=int, default=4)
    args = parser.parse_args()
    if args.columns < 1:
        parser.error("--columns must be positive")

    columns = min(args.columns, len(args.photos))
    rows = (len(args.photos) + columns - 1) // columns
    cell_width, cell_height = 192, 168
    sheet = Image.new("RGB", (columns * cell_width, rows * cell_height), "#242424")
    draw = ImageDraw.Draw(sheet)
    for index, path in enumerate(args.photos):
        row, column = divmod(index, columns)
        left, top = column * cell_width, row * cell_height
        with Image.open(path) as photo:
            preview = ImageOps.exif_transpose(photo).convert("RGBA", bit_depth=8)
            preview.thumbnail((176, 136), resample=Image.Resampling.LANCZOS)

        x = left + (cell_width - preview.width) // 2
        y = top + 8 + (136 - preview.height) // 2
        sheet.paste(preview, (x, y), preview.getchannel("A"))
        draw.text((left + cell_width // 2, top + 154), str(index + 1), fill="white", anchor="mm")

    encoded = sheet.encode("PNG")
    with args.output.open("xb") as output:
        output.write(encoded)
    for number, path in enumerate(args.photos, start=1):
        print(f"{number:>3}  {path}")


if __name__ == "__main__":
    main()
