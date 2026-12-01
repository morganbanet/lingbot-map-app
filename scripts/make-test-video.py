"""Turn a folder of images into a video file, for testing "Open video".

    python make-test-video.py <image folder> <output.mp4> [--fps 10] [--portrait]

``--portrait`` crops each frame to a tall 9:16 strip, like a phone held upright.
"""

import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "worker"))
import sources  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("images")
parser.add_argument("output")
parser.add_argument("--fps", type=float, default=10.0)
parser.add_argument("--portrait", action="store_true")
parser.add_argument("--frames", type=int)
args = parser.parse_args()

files = [f for f in sources.expand([args.images]) if sources.is_image(f)][: args.frames]
writer = None
for path in files:
    image = cv2.imread(str(path))
    if args.portrait:
        height, width = image.shape[:2]
        strip = height * 9 // 16
        left = (width - strip) // 2
        image = image[:, left : left + strip]
    image = image[: image.shape[0] // 2 * 2, : image.shape[1] // 2 * 2]
    if writer is None:
        size = (image.shape[1], image.shape[0])
        writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, size)
        if not writer.isOpened():
            raise SystemExit("could not open the output video for writing")
    writer.write(image)
writer.release()
print(f"{len(files)} frames, {size[0]}x{size[1]} at {args.fps} fps -> {args.output}")
