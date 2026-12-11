"""Convert an ICC-tagged RGB photo to sRGB for web use."""

import argparse
from io import BytesIO
from pathlib import Path

from blanket import Image, ImageCms, ImageOps


def main() -> None:
    """Convert the colors and write a JPEG tagged with the destination profile."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="8-bit RGB photo with an embedded ICC profile")
    parser.add_argument("output", type=Path, help="New JPEG file")
    args = parser.parse_args()

    with Image.open(args.source) as photo:
        profile = photo.info.get("icc_profile")
        if photo.mode != "RGB" or photo.bit_depth != 8 or not isinstance(profile, bytes):
            parser.error("source must be an 8-bit RGB photo with an embedded ICC profile")
        upright = ImageOps.exif_transpose(photo)

    srgb = ImageCms.createProfile("sRGB")
    ImageCms.profileToProfile(upright, BytesIO(profile), srgb, inPlace=True)
    with args.output.open("xb") as output:
        upright.save(output, "JPEG", quality=93, icc_profile=srgb.tobytes())


if __name__ == "__main__":
    main()
