"""Convert a GIF or APNG to animated WebP at a chosen playback speed."""

import argparse
from pathlib import Path

from blanket import Image, ImageSequence


def main() -> None:
    """Convert composited playback frames while carrying frame delays and loop count."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Animated GIF or PNG")
    parser.add_argument("output", type=Path, help="New WebP file")
    parser.add_argument("--speed", type=float, default=1.0, help="Playback multiplier, such as 1.5")
    args = parser.parse_args()

    with Image.open(args.source, formats=("GIF", "PNG")) as animation:
        if not animation.is_animated:
            parser.error("source must be animated")
        frames = ImageSequence.retime(animation, speed=args.speed)
        loop = animation.info.get("loop", 1)

    if len(frames) < 2:
        parser.error("source must contain at least two playback frames")
    first, *remaining = frames
    encoded = first.encode("WEBP", save_all=True, append_images=remaining, loop=loop, lossless=True)
    with args.output.open("xb") as output:
        output.write(encoded)


if __name__ == "__main__":
    main()
