"""Read camera frames from video and image files instead of a live phone.

Videos are decoded with OpenCV's bundled FFmpeg, which handles what phones
record (H.264 and HEVC in .mp4/.mov) and applies their rotation flag, so a
portrait clip comes out upright.
"""

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm", ".3gp", ".mts"}


@dataclass
class SourceFrame:
    rgb: np.ndarray   # uint8 [height, width, 3]
    timestamp: float  # seconds; spacing matches how the frames were captured
    done: int         # frames produced so far, including this one
    total: int        # estimate of how many there will be


def is_video(path):
    return Path(path).suffix.lower() in VIDEO_EXTENSIONS


def is_image(path):
    return Path(path).suffix.lower() in IMAGE_EXTENSIONS


def natural_key(path):
    """Sort key that puts frame2 before frame10."""
    return [int(part) if part.isdigit() else part.lower()
            for part in re.split(r"(\d+)", Path(path).name)]


def expand(paths):
    """Files to read, in order: folders become their images, sorted naturally."""
    files = []
    for path in map(Path, paths):
        if path.is_dir():
            inside = [p for p in path.iterdir() if p.is_file() and (is_image(p) or is_video(p))]
            files.extend(sorted(inside, key=natural_key))
        elif is_image(path) or is_video(path):
            files.append(path)
    return files


def _video_plan(path, video_fps):
    """(capture, keep every N-th frame, native fps, frames expected) for one video."""
    import cv2

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Could not open the video {Path(path).name}")
    native = capture.get(cv2.CAP_PROP_FPS)
    if not native or native != native or native > 480:  # missing, NaN or nonsense
        native = 30.0
    step = max(1, round(native / max(video_fps, 0.1)))
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    return capture, step, native, max(1, count // step)


def read_frames(paths, video_fps=3.0):
    """Yield a :class:`SourceFrame` for every image and every sampled video frame.

    ``video_fps`` is how many frames per second of footage to keep from videos.
    Unreadable images are skipped; a video that cannot be opened raises
    ``ValueError`` naming it.
    """
    import cv2

    files = expand(paths)
    if not files:
        raise ValueError("No videos or images were found in what was opened")
    plans, total = [], 0
    for path in files:
        if is_video(path):
            plan = _video_plan(path, video_fps)
            plans.append((path, plan))
            total += plan[3]
        else:
            plans.append((path, None))
            total += 1

    done, clock = 0, 0.0
    for path, plan in plans:
        if plan is None:
            # imread applies the EXIF orientation that phone photos rely on.
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                total = max(done + 1, total - 1)
                continue
            done += 1
            clock += 1.0
            yield SourceFrame(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), clock, done, max(total, done))
            continue
        capture, step, native, _ = plan
        index, start = 0, clock
        try:
            while capture.grab():
                if index % step == 0:
                    ok, image = capture.retrieve()
                    if ok and image is not None:
                        done += 1
                        clock = start + index / native
                        yield SourceFrame(
                            cv2.cvtColor(image, cv2.COLOR_BGR2RGB), clock, done, max(total, done)
                        )
                index += 1
        finally:
            capture.release()
        clock += 1.0
