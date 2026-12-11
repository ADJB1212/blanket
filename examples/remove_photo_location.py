"""Remove recognized location metadata before sharing a photo."""

import argparse
from pathlib import Path

from blanket import ImageMetadata


def main() -> None:
    """Write a separate copy with metadata edited in the encoded container."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="JPEG, PNG, WebP, or JPEG XL input")
    parser.add_argument("output", type=Path, help="New file with the same format as the input")
    args = parser.parse_args()

    policy = ImageMetadata.MetadataPolicy(location=False)
    encoded = ImageMetadata.rewrite(args.source, policy=policy)
    with args.output.open("xb") as output:
        output.write(encoded)


if __name__ == "__main__":
    main()
