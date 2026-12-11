"""List likely duplicate photos for review using perceptual hashes."""

import argparse
from pathlib import Path

from blanket import Image, ImageHash, ImageOps


def main() -> None:
    """Hash each photo once and print groups of similar files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--max-distance", type=int, default=6, help="Maximum differing hash bits for a pair")
    args = parser.parse_args()

    extensions = {".jpg", ".jpeg", ".png", ".webp"}
    paths = sorted(path for path in args.directory.iterdir() if path.is_file() and path.suffix.lower() in extensions)
    hashes = []
    for path in paths:
        with Image.open(path) as photo:
            hashes.append(ImageHash.phash(ImageOps.exif_transpose(photo)))

    matches = [group for group in ImageHash.group_hashes(hashes, args.max_distance) if len(group) > 1]
    for number, group in enumerate(matches, start=1):
        print(f"Group {number}")
        for index in group:
            print(f"  {paths[index]}")
    print(f"{len(paths)} photos checked, {len(matches)} candidate groups")


if __name__ == "__main__":
    main()
