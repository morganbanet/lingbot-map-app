"""Turn a live sequence of camera frames into poses and map points.

``Mapper`` wraps one LingBot-Map 2.0 stream. ``MockMapper`` has the same
interface but invents a camera orbiting a synthetic room, so the rest of the
system can be developed and tested without a GPU.

Both are synchronous and must be driven from a single thread.
"""

from dataclasses import dataclass, field

import numpy as np

from geometry import pose_delta, unproject, upsample


@dataclass
class Options:
    #: Keep every N-th pixel of a keyframe's depth map.
    stride: int = 2
    #: Points below this model confidence are never sent (the viewer can raise it).
    min_confidence: float = 1.0
    #: Reject pixels whose depth jumps by more than this fraction to a neighbour.
    relative_jump: float = 0.04
    #: Minimum seconds between frames accepted into the initialisation prefix.
    prefix_interval: float = 0.25
    #: Minimum mean thumbnail change (0-255) for a prefix frame: the model needs
    #: parallax to initialise, so a phone held still does not fill the prefix.
    prefix_min_change: float = 1.5
    #: New keyframe once the camera has moved this fraction of the median depth...
    keyframe_translation: float = 0.12
    #: ...or turned by this many degrees since the last keyframe.
    keyframe_rotation: float = 10.0
    #: Store every processed frame as a keyframe (offline reference runs).
    always_keyframe: bool = False
    #: Frames whose thumbnail differs from the last processed frame by less than
    #: this (0-255) are answered as "still" without running the model, so a
    #: phone at rest costs nothing and a backlog of frames drains quickly.
    still_change: float = 1.0
    #: Enlarge each keyframe's depth map this many times and colour it from an
    #: equally enlarged camera frame (the app's "Full" detail level). 1 = off.
    upsample: int = 1

    @classmethod
    def from_dict(cls, data):
        known = {k: data[k] for k in cls.__dataclass_fields__ if k in (data or {})}
        options = cls(**known)
        options.stride = max(1, int(options.stride))
        options.upsample = min(4, max(1, int(options.upsample)))
        return options


@dataclass
class Keyframe:
    index: int
    frame_id: int
    pose: np.ndarray
    xyz: np.ndarray
    rgb: np.ndarray
    confidence: np.ndarray
    #: Size of one sampled pixel per unit of distance from the camera
    #: (stride / focal length), so a viewer can draw points that just touch.
    footprint: float = 0.0


@dataclass
class Result:
    """Outcome of one submitted frame."""

    frame_id: int
    #: "initialising" (collecting the prefix), "skipped" (prefix frame rejected),
    #: "tracking", or "full" (keyframe capacity reached).
    state: str
    pose: np.ndarray | None = None
    intrinsics: np.ndarray | None = None
    is_keyframe: bool = False
    keyframes: list = field(default_factory=list)
    keyframe_count: int = 0
    pending: int = 0
    up: np.ndarray | None = None
    #: Mean depth confidence of the frame (about 1 = the model is guessing).
    quality: float | None = None


def thumbnail(rgb):
    """Tiny grayscale version of a frame, for cheap change detection.

    Each value averages a 16x16 block, which suppresses sensor noise so that a
    phone held still really does produce (almost) identical thumbnails.
    """
    height, width = rgb.shape[0] // 16 * 16, rgb.shape[1] // 16 * 16
    blocks = rgb[:height, :width].reshape(height // 16, 16, width // 16, 16, -1)
    return blocks.mean(axis=(1, 3, 4), dtype=np.float32)


class _Base:
    width = 512
    height = 288
    #: Model input (width, height) used unless a scan asks for another shape.
    default_size = (512, 288)
    prefix = 8
    capacity = 1024

    def __init__(self, options=None):
        self.options = options or Options()
        self._reset()

    def _reset(self):
        self._active = False
        self._pending_frames = []  # (frame_id, rgb, up_camera) awaiting the prefix
        self._last_prefix_time = None
        self._last_prefix_thumb = None
        self._keyframe_count = 0
        self._last_keyframe_pose = None
        self._last_keyframe_depth = 1.0
        self._want_keyframe = False
        self._last_processed_thumb = None

    def _is_still(self, rgb):
        """True if this frame shows the same view as the last one processed."""
        thumb = thumbnail(rgb)
        last = self._last_processed_thumb
        if (
            last is not None
            and self.options.still_change > 0
            and float(np.abs(thumb - last).mean()) < self.options.still_change
        ):
            return True
        self._last_processed_thumb = thumb
        return False

    @property
    def active(self):
        return self._active

    def _accept_prefix_frame(self, rgb, timestamp):
        """Space prefix frames out in time and require visible change."""
        thumb = thumbnail(rgb)
        if self._last_prefix_thumb is not None:
            if timestamp - self._last_prefix_time < self.options.prefix_interval:
                return False
            change = float(np.abs(thumb - self._last_prefix_thumb).mean())
            if change < self.options.prefix_min_change:
                return False
        self._last_prefix_time, self._last_prefix_thumb = timestamp, thumb
        return True

    def _note_keyframe(self, pose, depth):
        self._last_keyframe_pose = pose
        finite = depth[np.isfinite(depth) & (depth > 0)]
        if finite.size:
            self._last_keyframe_depth = float(np.median(finite))
        self._want_keyframe = False

    def _update_keyframe_wish(self, pose):
        """Decide whether the *next* frame should be stored as a keyframe.

        Persistence has to be chosen before a frame is processed, but the
        motion that justifies it is only known afterwards, so the decision
        lags by one frame.
        """
        distance, angle = pose_delta(self._last_keyframe_pose, pose)
        self._want_keyframe = (
            distance > self.options.keyframe_translation * self._last_keyframe_depth
            or angle > self.options.keyframe_rotation
        )

    def _make_keyframe(self, frame_id, pose, intrinsics, depth, confidence, rgb, detail=None):
        """``detail`` is the same view at ``options.upsample`` times the size, if any."""
        factor = self.options.upsample
        valid = None
        relative_jump = self.options.relative_jump
        if detail is not None and factor > 1:
            depth, confidence, intrinsics, valid = upsample(
                depth, confidence, intrinsics, factor, relative_jump
            )
            rgb, relative_jump = detail, None  # edges were handled before enlarging
        xyz, colours, conf = unproject(
            depth,
            confidence,
            intrinsics,
            pose,
            rgb,
            stride=self.options.stride,
            min_confidence=self.options.min_confidence,
            relative_jump=relative_jump,
            valid=valid,
        )
        footprint = self.options.stride / float(intrinsics[0, 0])
        keyframe = Keyframe(
            self._keyframe_count, frame_id, pose, xyz, colours, conf, footprint
        )
        self._keyframe_count += 1
        return keyframe


class Mapper(_Base):
    """Live mapping with the real model (``GCRStream`` from ``model_loader``)."""

    def __init__(self, model, options=None):
        self.model = model
        self.width, self.height = model.width, model.height
        self.default_size = (model.width, model.height)
        self.prefix = model.config.scale_frames
        self.capacity = model.config.max_frames
        self._stream = None
        super().__init__(options)

    def start(self, options=None, size=None):
        """Begin a scan. ``size`` is the model input (width, height) for this scan,
        e.g. tall for a portrait video; the default is the checkpoint's own."""
        self.stop()
        if options is not None:
            self.options = options
        self._reset()
        self.width, self.height = size or self.default_size
        # The model object carries the input size each new stream is built for.
        self.model.width, self.model.height = self.width, self.height
        self._stream = self.model.create_stream()
        self._active = True

    def stop(self):
        if self._stream is not None:
            self._stream.close()
            self._stream = None
            # A finished scan's 4 GB cache would otherwise stay reserved while idle.
            import model_loader

            model_loader.release_cached_memory()
        self._active = False

    def process(self, frame_id, rgb, timestamp, up_camera=None, detail=None):
        """``rgb`` is uint8 ``[height, width, 3]`` already at the model's input size.

        ``detail``, if given, is the same view ``options.upsample`` times larger; it
        only colours the map and never reaches the model.
        """
        if not self._active:
            raise RuntimeError("no active scan")
        stream = self._stream
        if stream.frame_count >= self.capacity:
            return Result(frame_id, "full", keyframe_count=self._keyframe_count)

        if not stream.ready:
            if not self._accept_prefix_frame(rgb, timestamp):
                return Result(frame_id, "skipped", pending=len(self._pending_frames))
            self._pending_frames.append((frame_id, rgb, up_camera, detail))
            prediction = stream.online(rgb, persistent=True)
            if prediction is None:
                return Result(
                    frame_id, "initialising", pending=len(self._pending_frames)
                )
            return self._finish_prefix(prediction)

        if self._is_still(rgb):
            return Result(frame_id, "still", keyframe_count=self._keyframe_count)
        persistent = self._want_keyframe or self.options.always_keyframe
        prediction = stream.online(rgb, persistent=persistent)
        pose = prediction["poses_c2w"][0]
        intrinsics = prediction["intrinsics"][0]
        result = Result(frame_id, "tracking", pose=pose, intrinsics=intrinsics)
        result.quality = float(np.mean(prediction["depth_conf"][0]))
        if persistent:
            depth = prediction["depth"][0][..., 0]
            result.keyframes.append(
                self._make_keyframe(
                    frame_id, pose, intrinsics, depth, prediction["depth_conf"][0], rgb, detail
                )
            )
            result.is_keyframe = True
            self._note_keyframe(pose, depth)
        else:
            self._update_keyframe_wish(pose)
        result.keyframe_count = self._keyframe_count
        return result

    def _finish_prefix(self, prediction):
        frames, self._pending_frames = self._pending_frames, []
        ups = []
        keyframes = []
        for offset, (frame_id, rgb, up_camera, detail) in enumerate(frames):
            pose = prediction["poses_c2w"][offset]
            depth = prediction["depth"][offset][..., 0]
            keyframes.append(
                self._make_keyframe(
                    frame_id,
                    pose,
                    prediction["intrinsics"][offset],
                    depth,
                    prediction["depth_conf"][offset],
                    rgb,
                    detail,
                )
            )
            if up_camera is not None:
                ups.append(pose[:3, :3] @ np.asarray(up_camera, dtype=np.float32))
        self._note_keyframe(pose, depth)
        # Initialisation leaves large one-off temporaries cached on the GPU.
        import model_loader

        model_loader.release_cached_memory()
        up = None
        if ups:
            mean = np.mean(ups, axis=0)
            norm = float(np.linalg.norm(mean))
            if norm > 1e-3:
                up = mean / norm
        return Result(
            frames[-1][0],
            "tracking",
            pose=pose,
            intrinsics=prediction["intrinsics"][-1],
            is_keyframe=True,
            keyframes=keyframes,
            keyframe_count=self._keyframe_count,
            up=up,
        )


class MockMapper(_Base):
    """Synthetic stand-in: a camera circling inside a box-shaped room."""

    capacity = 200

    def __init__(self, options=None, seed=0, delay=0.15):
        self._seed = seed
        self.delay = delay
        super().__init__(options)

    def start(self, options=None, size=None):
        if options is not None:
            self.options = options
        self._reset()
        self._rng = np.random.default_rng(self._seed)
        self._step = 0
        self._active = True

    def stop(self):
        self._active = False

    def _pose(self, step):
        """Camera on a circle of radius 1.2, looking outwards at the walls."""
        angle = step * np.radians(4.0)
        forward = np.array([np.sin(angle), 0.0, np.cos(angle)])
        down = np.array([0.0, 1.0, 0.0])
        right = np.cross(down, forward)
        pose = np.eye(4, dtype=np.float32)
        pose[:3, 0], pose[:3, 1], pose[:3, 2] = right, down, forward
        pose[:3, 3] = 1.2 * forward
        return pose

    def _render(self, pose):
        """Ray-cast the room (a 6 x 3 x 6 box centred on the origin) into depth."""
        fx = fy = 0.9 * self.width
        cx, cy = self.width / 2, self.height / 2
        intrinsics = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
        u, v = np.meshgrid(np.arange(self.width), np.arange(self.height))
        rays = np.stack(((u - cx) / fx, (v - cy) / fy, np.ones_like(u, float)), -1)
        directions = rays @ pose[:3, :3].T
        origin = pose[:3, 3]
        half = np.array([3.0, 1.5, 3.0])
        with np.errstate(divide="ignore", invalid="ignore"):
            hits = np.where(
                directions > 0, (half - origin) / directions, (-half - origin) / directions
            )
        depth = np.nanmin(np.where(np.isfinite(hits), hits, np.inf), axis=-1)
        points = origin + directions * depth[..., None]
        # A checkerboard on the walls gives the viewer something to look at.
        checker = (np.floor(points * 2).sum(-1) % 2).astype(np.float32)
        base = (points / (2 * half) + 0.5) * 200 + 30
        rgb = np.clip(base * (0.6 + 0.4 * checker[..., None]), 0, 255).astype(np.uint8)
        confidence = np.full(depth.shape, 3.0, dtype=np.float32)
        return intrinsics, depth.astype(np.float32), confidence, rgb

    def process(self, frame_id, rgb, timestamp, up_camera=None, detail=None):
        import time

        if not self._active:
            raise RuntimeError("no active scan")
        if self._keyframe_count >= self.capacity:
            return Result(frame_id, "full", keyframe_count=self._keyframe_count)
        time.sleep(self.delay)

        if self._keyframe_count < self.prefix and self._step < self.prefix:
            if not self._accept_prefix_frame(rgb, timestamp):
                return Result(frame_id, "skipped", pending=len(self._pending_frames))
            self._pending_frames.append(frame_id)
            if len(self._pending_frames) < self.prefix:
                return Result(
                    frame_id, "initialising", pending=len(self._pending_frames)
                )
            keyframes = []
            for step, pending_id in enumerate(self._pending_frames):
                pose = self._pose(step)
                intrinsics, depth, confidence, colours = self._render(pose)
                keyframes.append(
                    self._make_keyframe(
                        pending_id, pose, intrinsics, depth, confidence, colours
                    )
                )
            self._pending_frames = []
            self._step = self.prefix
            self._note_keyframe(pose, depth)
            return Result(
                frame_id,
                "tracking",
                pose=pose,
                intrinsics=intrinsics,
                is_keyframe=True,
                keyframes=keyframes,
                keyframe_count=self._keyframe_count,
                up=np.array([0.0, -1.0, 0.0], dtype=np.float32),
            )

        pose = self._pose(self._step)
        self._step += 1
        intrinsics, depth, confidence, colours = self._render(pose)
        result = Result(frame_id, "tracking", pose=pose, intrinsics=intrinsics)
        if self._want_keyframe:
            result.keyframes.append(
                self._make_keyframe(frame_id, pose, intrinsics, depth, confidence, colours)
            )
            result.is_keyframe = True
            self._note_keyframe(pose, depth)
        else:
            self._update_keyframe_wish(pose)
        result.keyframe_count = self._keyframe_count
        return result
