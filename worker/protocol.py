"""Wire format between the desktop app and the worker.

Text messages are JSON objects with a ``type``. Binary messages are::

    uint32 little-endian header length | header JSON (UTF-8) | payload

Client to worker
    text   {"type": "start", "options": {...}}     begin a new scan
    text   {"type": "stop"}                         end the scan
    text   {"type": "start_files", "options", "paths", "video_fps"}
                                                    scan video/image files the worker can read
    binary {"type": "frame", "id", "t", "up"?}      payload: one JPEG image

Worker to client
    text   {"type": "hello", ...}                   capabilities, sent on connect
    text   {"type": "status", "state", "message"?}  loading / idle / scanning / error
    text   {"type": "result", "id", "state", ...}   one per submitted frame
    binary {"type": "preview"}                      payload: a small JPEG of the frame being
                                                    processed (file scans only)
    binary {"type": "points", "keyframe", ...}      payload: xyz f32 | rgb u8 | conf u8
           ("footprint" = pixel stride / focal length: point spacing per unit depth)

The worker answers every frame with exactly one ``result`` (after any ``points``
it produced), which the client treats as permission to send the next frame.
"""

import json
import struct

import numpy as np

#: Model confidence is mapped onto one byte across this range.
CONFIDENCE_RANGE = (1.0, 11.0)


def pack(header, payload=b""):
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<I", len(encoded)) + encoded + payload


def unpack(message):
    if len(message) < 4:
        raise ValueError("binary message too short")
    (length,) = struct.unpack_from("<I", message)
    if length > len(message) - 4:
        raise ValueError("binary message header overruns the message")
    header = json.loads(bytes(message[4 : 4 + length]).decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("binary message header must be an object")
    return header, memoryview(message)[4 + length :]


def quantise_confidence(confidence):
    low, high = CONFIDENCE_RANGE
    scaled = (np.asarray(confidence, dtype=np.float32) - low) / (high - low)
    return np.clip(np.rint(scaled * 255), 0, 255).astype(np.uint8)


def pose_list(pose):
    """4x4 camera-to-world matrix as 16 row-major floats."""
    return [round(float(x), 6) for x in np.asarray(pose).reshape(-1)]


def points_message(keyframe):
    xyz = np.ascontiguousarray(keyframe.xyz, dtype="<f4")
    header = {
        "type": "points",
        "keyframe": keyframe.index,
        "frame_id": keyframe.frame_id,
        "count": int(len(xyz)),
        "pose": pose_list(keyframe.pose),
        "footprint": round(float(keyframe.footprint), 6),
    }
    payload = (
        xyz.tobytes()
        + np.ascontiguousarray(keyframe.rgb, dtype=np.uint8).tobytes()
        + quantise_confidence(keyframe.confidence).tobytes()
    )
    return pack(header, payload)


def result_message(result):
    message = {
        "type": "result",
        "id": result.frame_id,
        "state": result.state,
        "keyframe": result.is_keyframe,
        "keyframes": result.keyframe_count,
        "pending": result.pending,
    }
    if result.pose is not None:
        message["pose"] = pose_list(result.pose)
    if result.intrinsics is not None:
        k = result.intrinsics
        message["intrinsics"] = [float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2])]
    if result.up is not None:
        message["up"] = [round(float(x), 5) for x in result.up]
    if result.quality is not None:
        message["quality"] = round(float(result.quality), 3)
    return message
