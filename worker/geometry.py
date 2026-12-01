"""Depth maps and poses to coloured world-space points. NumPy only.

Conventions follow LingBot-Map 2.0's outputs: camera-to-world poses in OpenCV
axes (x right, y down, z forward), intrinsics in pixels of the processed image,
depth along the camera z axis, arbitrary scene scale.
"""

from pathlib import Path

import numpy as np


def depth_edge_mask(depth, relative_jump=0.04):
    """True where depth is locally continuous.

    Pixels on a depth discontinuity unproject to "flying" points that hang
    between foreground and background, so they are dropped. A pixel is rejected
    when it differs from a 4-neighbour by more than ``relative_jump`` of its depth.
    """
    depth = np.asarray(depth, dtype=np.float32)
    jump = np.zeros(depth.shape, dtype=np.float32)
    horizontal = np.abs(np.diff(depth, axis=1))
    vertical = np.abs(np.diff(depth, axis=0))
    jump[:, :-1] = np.maximum(jump[:, :-1], horizontal)
    jump[:, 1:] = np.maximum(jump[:, 1:], horizontal)
    jump[:-1, :] = np.maximum(jump[:-1, :], vertical)
    jump[1:, :] = np.maximum(jump[1:, :], vertical)
    return jump <= relative_jump * np.maximum(depth, 1e-6)


def upsample(depth, confidence, intrinsics, factor, relative_jump=0.04):
    """Enlarge a depth map so it can be coloured from a sharper photo.

    Returns ``(depth, confidence, intrinsics, valid)`` at ``factor`` times the
    size. Depth is interpolated, which is right on a surface and wrong across
    a depth edge (it would invent points hanging between foreground and
    background), so ``valid`` is false wherever any contributing pixel sits on
    an edge. The geometry is no more accurate than before; what is gained is
    one coloured point per pixel of the larger photo.
    """
    import cv2

    depth = np.asarray(depth, dtype=np.float32)
    if depth.ndim == 3:
        depth = depth[..., 0]
    confidence = np.asarray(confidence, dtype=np.float32)
    height, width = depth.shape
    size = (width * factor, height * factor)
    solid = np.isfinite(depth) & (depth > 0)
    if relative_jump is not None:
        solid &= depth_edge_mask(depth, relative_jump)
    filled = np.where(np.isfinite(depth), depth, 0.0).astype(np.float32)
    depth_up = cv2.resize(filled, size, interpolation=cv2.INTER_LINEAR)
    confidence_up = cv2.resize(confidence, size, interpolation=cv2.INTER_LINEAR)
    # Interpolating the mask too: only pixels whose neighbours were all solid stay 1.
    valid = cv2.resize(solid.astype(np.float32), size, interpolation=cv2.INTER_LINEAR) > 0.999
    scaled = np.array(intrinsics, dtype=np.float32, copy=True)
    scaled[0, 0] *= factor
    scaled[1, 1] *= factor
    # Pixel centres: enlarged pixel u' sits at (u' + 0.5) / factor - 0.5 in the original.
    scaled[0, 2] = factor * scaled[0, 2] + (factor - 1) / 2
    scaled[1, 2] = factor * scaled[1, 2] + (factor - 1) / 2
    return depth_up, confidence_up, scaled, valid


def unproject(
    depth,
    confidence,
    intrinsics,
    pose_c2w,
    rgb,
    *,
    stride=2,
    min_confidence=1.0,
    relative_jump=0.04,
    valid=None,
):
    """Return ``(xyz float32 [N,3], rgb uint8 [N,3], conf float32 [N])`` in world space.

    ``depth`` is ``[H,W]`` or ``[H,W,1]``, ``confidence`` ``[H,W]``, ``rgb`` uint8
    ``[H,W,3]`` aligned with the depth map. Every ``stride``-th pixel is kept.
    """
    depth = np.asarray(depth, dtype=np.float32)
    if depth.ndim == 3:
        depth = depth[..., 0]
    confidence = np.asarray(confidence, dtype=np.float32)
    height, width = depth.shape
    if confidence.shape != (height, width) or rgb.shape != (height, width, 3):
        raise ValueError("depth, confidence and rgb must share one image size")
    if stride < 1:
        raise ValueError("stride must be positive")

    keep = np.isfinite(depth) & (depth > 0) & (confidence >= min_confidence)
    if relative_jump is not None:
        keep &= depth_edge_mask(depth, relative_jump)
    if valid is not None:
        keep &= valid
    rows = np.arange(0, height, stride)
    cols = np.arange(0, width, stride)
    keep = keep[np.ix_(rows, cols)]
    v, u = np.meshgrid(rows, cols, indexing="ij")
    v, u = v[keep], u[keep]
    z = depth[v, u]

    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]
    camera = np.stack(((u - cx) * z / fx, (v - cy) * z / fy, z), axis=-1)
    rotation = np.asarray(pose_c2w[:3, :3], dtype=np.float32)
    translation = np.asarray(pose_c2w[:3, 3], dtype=np.float32)
    world = camera.astype(np.float32) @ rotation.T + translation
    return (
        np.ascontiguousarray(world, dtype=np.float32),
        np.ascontiguousarray(rgb[v, u], dtype=np.uint8),
        np.ascontiguousarray(confidence[v, u], dtype=np.float32),
    )


def pose_delta(pose_a, pose_b):
    """Translation distance and rotation angle (degrees) between two C2W poses."""
    distance = float(np.linalg.norm(pose_b[:3, 3] - pose_a[:3, 3]))
    relative = pose_a[:3, :3].T @ pose_b[:3, :3]
    cosine = np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0)
    return distance, float(np.degrees(np.arccos(cosine)))


def write_ply(path, xyz, rgb):
    """Binary little-endian PLY point cloud."""
    xyz = np.asarray(xyz, dtype="<f4").reshape(-1, 3)
    rgb = np.asarray(rgb, dtype=np.uint8).reshape(-1, 3)
    if len(xyz) != len(rgb):
        raise ValueError("xyz and rgb must have the same length")
    vertices = np.empty(
        len(xyz),
        dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
               ("red", "u1"), ("green", "u1"), ("blue", "u1")],
    )
    vertices["x"], vertices["y"], vertices["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    vertices["red"], vertices["green"], vertices["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(xyz)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    )
    with Path(path).open("wb") as file:
        file.write(header.encode("ascii"))
        file.write(vertices.tobytes())
