import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from geometry import depth_edge_mask, pose_delta, unproject, write_ply  # noqa: E402

H, W = 6, 8
K = np.array([[10.0, 0, 4.0], [0, 10.0, 3.0], [0, 0, 1.0]])


def rotation_y(degrees):
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    pose = np.eye(4)
    pose[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    return pose


def test_unproject_identity_pose_matches_pinhole_model():
    depth = np.full((H, W), 2.0, dtype=np.float32)
    rgb = np.arange(H * W * 3, dtype=np.uint8).reshape(H, W, 3)
    xyz, colours, conf = unproject(
        depth, np.ones((H, W)), K, np.eye(4), rgb, stride=1, relative_jump=None
    )
    assert xyz.shape == (H * W, 3) and xyz.dtype == np.float32
    # Pixel (u=4, v=3) is the principal point: straight ahead on the z axis.
    np.testing.assert_allclose(xyz[3 * W + 4], [0, 0, 2.0], atol=1e-6)
    # Pixel (u=7, v=0): x right is positive, y down is positive.
    np.testing.assert_allclose(xyz[7], [(7 - 4) * 2 / 10, (0 - 3) * 2 / 10, 2.0], atol=1e-6)
    np.testing.assert_array_equal(colours[7], rgb[0, 7])
    assert conf.shape == (H * W,)


def test_unproject_applies_camera_to_world_pose():
    depth = np.full((H, W), 1.0, dtype=np.float32)
    pose = rotation_y(90)  # camera z axis now points along world +x
    pose[:3, 3] = [5, 6, 7]
    xyz, _, _ = unproject(
        depth, np.ones((H, W)), K, pose, np.zeros((H, W, 3), np.uint8),
        stride=1, relative_jump=None,
    )
    np.testing.assert_allclose(xyz[3 * W + 4], [6, 6, 7], atol=1e-5)


def test_unproject_filters_confidence_invalid_depth_and_stride():
    depth = np.full((H, W), 1.0, dtype=np.float32)
    depth[0, 0] = np.nan
    depth[0, 2] = -1.0
    confidence = np.ones((H, W), dtype=np.float32)
    confidence[2, 2] = 0.1
    xyz, _, _ = unproject(
        depth, confidence, K, np.eye(4), np.zeros((H, W, 3), np.uint8),
        stride=2, min_confidence=0.5, relative_jump=None,
    )
    # Stride 2 keeps a 3x4 grid of 12 pixels; three of them are rejected.
    assert len(xyz) == 12 - 3


def test_depth_edge_mask_drops_both_sides_of_a_jump():
    depth = np.ones((4, 6), dtype=np.float32)
    depth[:, 3:] = 5.0
    mask = depth_edge_mask(depth, relative_jump=0.1)
    assert not mask[:, 2].any() and not mask[:, 3].any()
    assert mask[:, :2].all() and mask[:, 4:].all()


def test_pose_delta():
    a = np.eye(4)
    b = rotation_y(30)
    b[:3, 3] = [3, 4, 0]
    distance, angle = pose_delta(a, b)
    assert distance == pytest.approx(5.0)
    assert angle == pytest.approx(30.0, abs=1e-4)


def test_write_ply_round_trip(tmp_path):
    xyz = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.float32)
    rgb = np.array([[10, 20, 30], [40, 50, 60]], dtype=np.uint8)
    path = tmp_path / "cloud.ply"
    write_ply(path, xyz, rgb)
    data = path.read_bytes()
    header, body = data.split(b"end_header\n")
    assert b"element vertex 2" in header
    assert len(body) == 2 * (12 + 3)
    np.testing.assert_array_equal(np.frombuffer(body[:12], "<f4"), xyz[0])
    assert list(body[12:15]) == [10, 20, 30]


def test_upsample_keeps_surfaces_and_drops_edges():
    from geometry import upsample

    depth = np.full((H, W), 2.0, dtype=np.float32)
    depth[:, 5:] = 6.0  # a depth edge between columns 4 and 5
    confidence = np.full((H, W), 3.0, dtype=np.float32)
    big_depth, big_conf, big_k, valid = upsample(depth, confidence, K, 2, relative_jump=0.1)
    assert big_depth.shape == (2 * H, 2 * W) and big_conf.shape == (2 * H, 2 * W)
    # Focal length doubles; the principal point follows pixel centres.
    assert big_k[0, 0] == 20 and big_k[1, 1] == 20
    assert big_k[0, 2] == pytest.approx(2 * 4.0 + 0.5) and big_k[1, 2] == pytest.approx(6.5)
    # Nothing near the edge survives, so no point can hang between 2 m and 6 m.
    assert set(np.unique(big_depth[valid]).round(3)) <= {2.0, 6.0}
    assert valid[:, :6].all() and valid[:, 14:].all() and not valid[:, 8:12].any()

    # The enlarged map unprojects onto the same surface patch as the original.
    flat = np.full((H, W), 2.0, dtype=np.float32)
    rgb = np.zeros((H, W, 3), np.uint8)
    small, _, _ = unproject(flat, confidence, K, np.eye(4), rgb, stride=1, relative_jump=None)
    d2, c2, k2, ok = upsample(flat, confidence, K, 2)
    large, _, _ = unproject(d2, c2, k2, np.eye(4), np.zeros((2 * H, 2 * W, 3), np.uint8),
                            stride=1, relative_jump=None, valid=ok)
    assert len(large) == 4 * len(small)
    np.testing.assert_allclose(large[:, 2], 2.0)
    # Pixel footprints tile: the big map spans the small one's extent plus half a pixel each side.
    assert large[:, 0].min() == pytest.approx(small[:, 0].min() - 0.25 * 2 / 10, abs=1e-5)
    assert large[:, 0].max() == pytest.approx(small[:, 0].max() + 0.25 * 2 / 10, abs=1e-5)
