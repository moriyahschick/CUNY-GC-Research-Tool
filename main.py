"""Detect doors in an RGB image and optionally display the processing stages"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from src.door_detection import detect_doors
from src.visualization import show_pipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path, help="Input RGB JPEG or JPG")
    parser.add_argument("--output", type=Path, help="Save the final overlay as PNG or JPEG")
    parser.add_argument("--visualize", action="store_true", help="Show the nine processing stages in a 3x3 grid")
    args = parser.parse_args()

    if not args.image.is_file():
        parser.error(f"Input file does not exist: {args.image}")
    if args.output is not None:
        if args.output.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            parser.error("Use a .png, .jpg, or .jpeg output filename.")
        if args.output.exists() and args.output.samefile(args.image):
            parser.error("Choose an output file different from the input image.")

    stages = [] if args.visualize else None
    image = detect_doors(str(args.image), stages)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        plt.imsave(args.output, image)

    if args.visualize:
        show_pipeline(stages)
    elif args.output is None:
        plt.imshow(image)
        plt.show()


if __name__ == "__main__":
    main()
