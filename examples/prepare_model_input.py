"""Prepare a padded RGB tensor for an image model and report its geometry."""

import argparse
import json
from pathlib import Path

import numpy as np

from blanket import Image, ImageBatch, ImageOps


def main() -> None:
    """Save an aspect-preserving CHW float32 tensor as a NumPy array."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path, help="New .npy file")
    parser.add_argument("--size", type=int, default=640, help="Width and height of the model input")
    args = parser.parse_args()
    if args.size < 1:
        parser.error("--size must be positive")

    preprocess = ImageBatch.Letterbox((args.size, args.size), fill=114 / 255)
    with Image.open(args.source) as image:
        tensor, geometry = preprocess.to_numpy(ImageOps.exif_transpose(image))
    with args.output.open("xb") as output:
        np.save(output, tensor, allow_pickle=False)
    print(json.dumps({"shape": tensor.shape, "source_size": geometry.source_size, "content_box": geometry.content_box, "scale": geometry.scale}))


if __name__ == "__main__":
    main()
