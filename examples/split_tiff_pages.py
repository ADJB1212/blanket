"""Export individual PNG pages from a multi-page TIFF scan."""

import argparse
from pathlib import Path

from blanket import Image


def main() -> None:
    """Decode and write one page at a time in document order."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Multi-page TIFF with grayscale or RGB pages")
    parser.add_argument("output_dir", type=Path, help="Directory for the PNG pages")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with Image.open(args.source, formats=("TIFF",), lazy=True, frame_cache_size=1) as document:
        for page in range(document.n_frames):
            document.seek(page)
            path = args.output_dir / f"page-{page + 1:04}.png"
            with path.open("xb") as output:
                document.save(output, "PNG")


if __name__ == "__main__":
    main()
