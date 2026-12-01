"""End-to-end protocol test against the worker in --mock mode (no GPU)."""

import argparse
import asyncio
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import protocol  # noqa: E402
import server  # noqa: E402


def jpeg(seed):
    """A small landscape frame whose content changes with ``seed``."""
    rng = np.random.default_rng(seed)
    image = rng.integers(0, 255, (36, 64, 3), dtype=np.uint8)
    image = cv2.resize(image, (640, 360), interpolation=cv2.INTER_NEAREST)
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok
    return encoded.tobytes()


def worker_args(**overrides):
    values = dict(mock=True, mock_delay=0.0, backend="portable", checkpoint_dir=None,
                  sliding_window=None, max_frames=None)
    values.update(overrides)
    return argparse.Namespace(**values)


async def session(frames, options=None):
    from websockets.asyncio.client import connect
    from websockets.asyncio.server import serve

    worker = server.Worker(worker_args())
    received = {"hello": None, "statuses": [], "results": [], "points": []}
    async with serve(worker.handle, "127.0.0.1", 0) as listening:
        port = listening.sockets[0].getsockname()[1]
        await worker.load()
        async with connect(f"ws://127.0.0.1:{port}", max_size=None) as client:

            async def next_message():
                message = await asyncio.wait_for(client.recv(), timeout=10)
                if isinstance(message, str):
                    data = json.loads(message)
                    if data["type"] == "hello":
                        received["hello"] = data
                    elif data["type"] == "status":
                        received["statuses"].append(data["state"])
                    elif data["type"] == "result":
                        received["results"].append(data)
                    return data
                header, payload = protocol.unpack(message)
                received["points"].append((header, bytes(payload)))
                return header

            while not received["statuses"]:
                await next_message()
            start = {"type": "start", "options": options or {"prefix_interval": 0.0}}
            await client.send(json.dumps(start))
            while received["statuses"][-1] != "scanning":
                await next_message()
            for index in range(frames):
                header = {"type": "frame", "id": index, "t": index * 100, "up": [0, -1, 0]}
                await client.send(protocol.pack(header, jpeg(index)))
                while len(received["results"]) <= index:
                    await next_message()
            await client.send(json.dumps({"type": "stop"}))
            while received["statuses"][-1] != "idle":
                await next_message()
    return received


def test_mock_session_produces_poses_and_points():
    received = asyncio.run(session(frames=40))
    hello = received["hello"]
    assert hello["mock"] and hello["prefix"] == 8 and hello["width"] == 512

    results = received["results"]
    assert [r["id"] for r in results] == list(range(40))
    # Seven frames are buffered, the eighth completes the prefix.
    assert [r["state"] for r in results[:8]] == ["initialising"] * 7 + ["tracking"]
    assert [r["pending"] for r in results[:7]] == list(range(1, 8))
    assert results[7]["keyframes"] == 8 and "up" in results[7]
    assert all(r["state"] == "tracking" and len(r["pose"]) == 16 for r in results[8:])
    # The orbiting mock camera triggers further keyframes after the prefix.
    assert results[-1]["keyframes"] > 8

    points = received["points"]
    assert [h["keyframe"] for h, _ in points] == list(range(results[-1]["keyframes"]))
    for header, payload in points:
        count = header["count"]
        assert count > 0 and len(payload) == count * (12 + 3 + 1)
        xyz = np.frombuffer(payload[: count * 12], dtype="<f4").reshape(-1, 3)
        # Every point lies on a wall of the mock room (a 6 x 3 x 6 box).
        assert np.isfinite(xyz).all()
        assert np.abs(xyz).max() <= 3.0 + 1e-3


def test_static_camera_never_initialises():
    """Identical frames carry no parallax, so the prefix must not fill up."""

    async def static_session():
        from websockets.asyncio.client import connect
        from websockets.asyncio.server import serve

        worker = server.Worker(worker_args())
        states = []
        async with serve(worker.handle, "127.0.0.1", 0) as listening:
            port = listening.sockets[0].getsockname()[1]
            await worker.load()
            async with connect(f"ws://127.0.0.1:{port}") as client:
                await client.send(json.dumps({"type": "start", "options": {}}))
                same = jpeg(0)
                for index in range(12):
                    header = {"type": "frame", "id": index, "t": index * 1000}
                    await client.send(protocol.pack(header, same))
                    while True:
                        message = await asyncio.wait_for(client.recv(), timeout=10)
                        if isinstance(message, str):
                            data = json.loads(message)
                            if data["type"] == "result":
                                states.append(data["state"])
                                break
        return states

    states = asyncio.run(static_session())
    assert states[0] == "initialising"
    assert set(states[1:]) == {"skipped"}


def test_frames_before_start_are_ignored_and_bad_messages_rejected():
    header, payload = protocol.unpack(protocol.pack({"type": "frame", "id": 3}, b"abc"))
    assert header == {"type": "frame", "id": 3} and bytes(payload) == b"abc"
    for bad in (b"\x01", b"\xff\xff\xff\x7f{}"):
        try:
            protocol.unpack(bad)
        except ValueError:
            continue
        raise AssertionError("malformed message accepted")

    quantised = protocol.quantise_confidence(np.array([0.0, 1.0, 6.0, 11.0, 50.0]))
    assert quantised.tolist() == [0, 0, 128, 255, 255]


def make_sources(folder):
    """Two numbered images and a one-second 20 fps video, all with changing content."""
    rng = np.random.default_rng(5)

    def picture():
        small = rng.integers(0, 255, (36, 64, 3), dtype=np.uint8)
        return cv2.resize(small, (640, 360), interpolation=cv2.INTER_NEAREST)

    for name in ("frame10.png", "frame2.png"):
        cv2.imwrite(str(folder / name), picture())
    video = folder / "walk.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (640, 360))
    assert writer.isOpened()
    for _ in range(20):
        writer.write(picture())
    writer.release()
    return video


def test_sources_order_and_video_sampling(tmp_path):
    import sources

    video = make_sources(tmp_path)
    files = sources.expand([tmp_path])
    # Natural order: frame2 before frame10; the video is included too.
    assert [f.name for f in files] == ["frame2.png", "frame10.png", "walk.avi"]
    frames = list(sources.read_frames([tmp_path / "frame2.png", video], video_fps=5))
    # One image, then every 4th of the video's 20 frames.
    assert len(frames) == 1 + 5
    assert frames[0].rgb.shape == (360, 640, 3) and frames[0].done == 1
    assert frames[-1].done == frames[-1].total == 6
    assert [round(b.timestamp - a.timestamp, 2) for a, b in zip(frames[1:], frames[2:])] == [0.2] * 4
    for bad in ([], [tmp_path / "notes.txt"]):
        try:
            list(sources.read_frames(bad))
        except ValueError:
            continue
        raise AssertionError("empty input accepted")


def test_file_scan_runs_to_completion_and_reports_progress(tmp_path):
    video = make_sources(tmp_path)

    async def scan():
        from websockets.asyncio.client import connect
        from websockets.asyncio.server import serve

        worker = server.Worker(worker_args())
        results, statuses, previews, points = [], [], 0, 0
        async with serve(worker.handle, "127.0.0.1", 0) as listening:
            port = listening.sockets[0].getsockname()[1]
            await worker.load()
            async with connect(f"ws://127.0.0.1:{port}", max_size=None) as client:
                request = {"type": "start_files", "paths": [str(video)], "video_fps": 20,
                           "options": {"stride": 4}}
                await client.send(json.dumps(request))
                while not (statuses[-2:] == ["scanning", "idle"] or statuses[-1:] == ["idle"]
                           and "scanning" in statuses):
                    message = await asyncio.wait_for(client.recv(), timeout=20)
                    if isinstance(message, str):
                        data = json.loads(message)
                        if data["type"] == "status":
                            statuses.append(data["state"])
                            final = data["message"]
                        elif data["type"] == "result":
                            results.append(data)
                    else:
                        header, _ = protocol.unpack(message)
                        previews += header["type"] == "preview"
                        points += header["type"] == "points"
        return results, statuses, previews, points, final

    results, statuses, previews, points, final = asyncio.run(scan())
    assert len(results) == 20 and results[-1]["done"] == 20 and results[-1]["total"] == 20
    assert results[-1]["size"] == [512, 288]
    assert results[7]["state"] == "tracking" and results[7]["keyframes"] == 8
    assert previews >= 1 and points >= 8
    assert "scanning" in statuses and statuses[-1] == "idle"
    assert final == "Finished: 20 frames processed."
