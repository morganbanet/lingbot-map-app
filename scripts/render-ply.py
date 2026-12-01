"""Render a PLY point cloud to a PNG from two viewpoints, for a quick visual check.

    python render-ply.py cloud.ply out.png

Left: seen from the first camera (which sits at the origin looking along +z in
the model's OpenCV axes). Right: top-down plan view.
"""

import sys

import cv2
import numpy as np


def read_ply(path):
    with open(path, "rb") as file:
        header = b""
        while not header.endswith(b"end_header\n"):
            header += file.readline()
        count = int([l for l in header.decode().splitlines() if l.startswith("element vertex")][0].split()[-1])
        data = np.frombuffer(
            file.read(count * 15),
            dtype=[("xyz", "<f4", 3), ("rgb", "u1", 3)],
        )
    return data["xyz"].astype(np.float32), data["rgb"]


def splat(u, v, depth, rgb, width, height):
    image = np.full((height, width, 3), 18, dtype=np.uint8)
    keep = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    u, v, depth, rgb = u[keep], v[keep], depth[keep], rgb[keep]
    order = np.argsort(-depth)  # far first, so near points overwrite
    image[v[order], u[order]] = rgb[order]
    return image


def main(path, output):
    xyz, rgb = read_ply(path)
    width, height = 960, 540

    # Perspective view from just behind the first camera.
    eye = np.array([0.0, 0.0, -0.15 * np.median(np.abs(xyz[:, 2]))], dtype=np.float32)
    local = xyz - eye
    front = local[:, 2] > 1e-3
    focal = 0.8 * width
    u = (local[front, 0] / local[front, 2] * focal + width / 2).astype(np.int32)
    v = (local[front, 1] / local[front, 2] * focal + height / 2).astype(np.int32)
    perspective = splat(u, v, local[front, 2], rgb[front], width, height)

    # Plan view: x across, z up the image, looking down the y axis.
    low, high = np.percentile(xyz, [2, 98], axis=0)
    span = max(high[0] - low[0], high[2] - low[2]) * 1.1
    centre = (low + high) / 2
    u = ((xyz[:, 0] - centre[0]) / span * height + width / 2).astype(np.int32)
    v = (height / 2 - (xyz[:, 2] - centre[2]) / span * height).astype(np.int32)
    plan = splat(u, v, -xyz[:, 1], rgb, width, height)

    sheet = np.concatenate([perspective, plan], axis=1)
    cv2.imwrite(output, cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    print(f"{len(xyz)} points -> {output}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
