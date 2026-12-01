"""WebSocket service: JPEG frames in, camera poses and map points out.

    python server.py                 # real model on the GPU
    python server.py --mock          # synthetic data, no GPU or model needed

Serves one client (the desktop app) at a time. See ``protocol.py`` for the
message format. Listens on localhost only unless ``--host`` says otherwise.
"""

import argparse
import asyncio
import json
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import protocol  # noqa: E402
from mapper import MockMapper, Options  # noqa: E402

log = logging.getLogger("worker")

MAX_FRAME_BYTES = 8 << 20
LOG_DIR = Path.home() / "phone-mapper" / "logs"
LOGS_KEPT = 10


class ScanLog:
    """One JSON line per frame of a scan, for working out afterwards what went wrong.

    Records when each frame was captured and processed, how long the model
    took, where it put the camera and how confident it was. No images.
    """

    def __init__(self, options):
        self.file = None
        self.last_capture = None
        self.last_size = None
        try:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            for old in sorted(LOG_DIR.glob("scan-*.jsonl"))[: -(LOGS_KEPT - 1)]:
                old.unlink()
            path = LOG_DIR / time.strftime("scan-%Y%m%d-%H%M%S.jsonl")
            self.file = path.open("w", encoding="utf-8")
            self.write({"event": "start", "options": options})
        except OSError:
            log.warning("could not open a scan log", exc_info=True)

    def write(self, entry):
        if self.file is None:
            return
        entry["wall"] = round(time.time(), 3)
        self.file.write(json.dumps(entry, separators=(",", ":")) + "\n")
        self.file.flush()

    def frame(self, header, result, elapsed_ms):
        capture = float(header.get("t", 0)) / 1000.0
        entry = {
            "id": result.frame_id,
            "capture": round(capture, 3),
            "gap": None if self.last_capture is None else round(capture - self.last_capture, 3),
            "state": result.state,
            "keyframe": result.is_keyframe,
            "keyframes": result.keyframe_count,
            "ms": round(elapsed_ms, 1),
        }
        self.last_capture = capture
        size = header.get("received")
        if size and size != self.last_size:
            # Logged when it changes: shows what resolution the phone really sends.
            entry["frame_size"] = list(size)
            self.last_size = size
        if result.pose is not None:
            entry["position"] = [round(float(x), 4) for x in result.pose[:3, 3]]
        if result.quality is not None:
            entry["quality"] = round(float(result.quality), 3)
        self.write(entry)

    def close(self):
        if self.file is not None:
            self.write({"event": "stop"})
            self.file.close()
            self.file = None


def decode_frame(jpeg, width, height, factor=1):
    """JPEG bytes to uint8 RGB, cover-resized and centre-cropped.

    Returns ``(model, detail, received)``: the frame at the model's input size,
    the same crop ``factor`` times larger for colouring when ``factor`` is above
    1 (otherwise ``None``), and the size the frame arrived at.
    """
    import cv2

    image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("frame is not a decodable image")
    return fit_frame(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), width, height, factor)


def fit_frame(image, width, height, factor=1):
    """Cover-resize and centre-crop an RGB image; see :func:`decode_frame`."""
    import cv2

    raw_height, raw_width = image.shape[:2]
    big_width, big_height = width * factor, height * factor
    scale = max(big_width / raw_width, big_height / raw_height)
    resized = (round(raw_width * scale), round(raw_height * scale))
    if resized != (raw_width, raw_height):
        method = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        image = cv2.resize(image, resized, interpolation=method)
    left, top = (resized[0] - big_width) // 2, (resized[1] - big_height) // 2
    large = np.ascontiguousarray(image[top : top + big_height, left : left + big_width])
    received = (raw_width, raw_height)
    if factor == 1:
        return large, None, received
    small = cv2.resize(large, (width, height), interpolation=cv2.INTER_AREA)
    return small, large, received


class Worker:
    def __init__(self, args):
        self.args = args
        self.mapper = None
        self.state = "loading"
        self.message = ""
        self.device = "mock" if args.mock else ""
        # The model's streaming API is single-threaded: every call runs here.
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="model")
        self.client = None
        self.scan_log = None
        self.source = "live"       # what the current scan reads: "live" or "files"
        self.file_task = None      # the running video/image scan, if any
        self.cancel_files = False

    async def run_blocking(self, function, *arguments):
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self.executor, function, *arguments)

    def _load(self):
        if self.args.mock:
            return MockMapper(delay=self.args.mock_delay)
        import model_loader
        import torch
        from mapper import Mapper

        model = model_loader.load(
            self.args.checkpoint_dir,
            backend=self.args.backend,
            sliding_window=self.args.sliding_window,
            max_frames=self.args.max_frames,
        )
        self.device = torch.cuda.get_device_name(model.device)
        return Mapper(model)

    async def load(self):
        try:
            started = time.perf_counter()
            self.mapper = await self.run_blocking(self._load)
            self.state = "idle"
            log.info("ready on %s in %.1fs", self.device, time.perf_counter() - started)
        except Exception as error:  # noqa: BLE001 - reported to the client
            log.exception("model failed to load")
            self.state, self.message = "error", f"{type(error).__name__}: {error}"
        await self.send_status()

    def hello(self):
        mapper = self.mapper
        return {
            "type": "hello",
            "protocol": 1,
            "mock": bool(self.args.mock),
            "backend": "mock" if self.args.mock else self.args.backend,
            "device": self.device,
            "width": getattr(mapper, "width", 512),
            "height": getattr(mapper, "height", 288),
            "prefix": getattr(mapper, "prefix", 8),
            "capacity": getattr(mapper, "capacity", 1024),
            "confidence_range": list(protocol.CONFIDENCE_RANGE),
        }

    async def send_status(self):
        if self.client is None:
            return
        status = {
            "type": "status",
            "state": self.state,
            "message": self.message,
            "source": self.source,
        }
        try:
            await self.client.send(json.dumps(self.hello()))
            await self.client.send(json.dumps(status))
        except Exception:  # noqa: BLE001 - client went away; nothing to tell it
            pass

    async def handle(self, websocket):
        if self.client is not None:
            await websocket.close(code=1013, reason="another client is connected")
            return
        self.client = websocket
        log.info("client connected")
        try:
            await self.send_status()
            async for message in websocket:
                if isinstance(message, str):
                    await self.on_text(json.loads(message))
                else:
                    await self.on_frame(message)
        except Exception as error:  # noqa: BLE001 - one bad client must not kill the worker
            if type(error).__name__ not in {"ConnectionClosedOK", "ConnectionClosedError"}:
                log.exception("client session failed")
        finally:
            await self.stop_files()
            self.client = None
            self.close_scan_log()
            if self.mapper is not None and self.mapper.active:
                await self.run_blocking(self.mapper.stop)
                self.state = "idle"
            log.info("client disconnected")

    async def on_text(self, message):
        kind = message.get("type")
        if kind == "start":
            if self.mapper is None:
                return await self.send_status()
            await self.stop_files()
            options = Options.from_dict(message.get("options"))
            await self.run_blocking(self.mapper.start, options)
            self.close_scan_log()
            self.scan_log = ScanLog(message.get("options") or {})
            self.source = "live"
            self.state, self.message = "scanning", ""
            await self.send_status()
        elif kind == "start_files":
            if self.mapper is None:
                return await self.send_status()
            await self.stop_files()
            paths = [str(p) for p in message.get("paths") or [] if isinstance(p, str)]
            video_fps = min(30.0, max(0.2, float(message.get("video_fps") or 3.0)))
            self.cancel_files = False
            # Runs alongside this loop so that "stop" can still arrive.
            self.file_task = asyncio.create_task(
                self.run_files(paths, video_fps, message.get("options") or {})
            )
        elif kind == "stop":
            await self.stop_files()
            if self.mapper is not None and self.mapper.active:
                await self.run_blocking(self.mapper.stop)
            self.close_scan_log()
            if self.state == "scanning":
                self.state = "idle"
            await self.send_status()
        elif kind == "ping":
            await self.client.send(json.dumps({"type": "pong"}))

    def close_scan_log(self):
        if self.scan_log is not None:
            self.scan_log.close()
            self.scan_log = None

    # -- scanning video and image files -------------------------------------

    async def stop_files(self):
        """Cancel a running file scan and wait for it to wind down."""
        task, self.file_task = self.file_task, None
        if task is not None and not task.done():
            self.cancel_files = True
            try:
                await task
            except Exception:  # noqa: BLE001 - already reported by the task itself
                pass

    def _process_file_frame(self, frame_id, frame):
        """Fit one decoded frame to the model and map it. Runs on the model thread."""
        import cv2

        mapper = self.mapper
        rgb, detail, received = fit_frame(
            frame.rgb, mapper.width, mapper.height, mapper.options.upsample
        )
        started = time.perf_counter()
        result = mapper.process(frame_id, rgb, frame.timestamp, None, detail)
        elapsed = (time.perf_counter() - started) * 1000
        ok, encoded = cv2.imencode(
            ".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80]
        )
        header = {"t": frame.timestamp * 1000, "received": received}
        return result, elapsed, header, encoded.tobytes() if ok else None

    async def run_files(self, paths, video_fps, raw_options):
        """Feed every image and sampled video frame to the mapper, in order."""
        import sources

        processed, finished = 0, ""
        try:
            frames = sources.read_frames(paths, video_fps)
            first = await self.run_blocking(next, frames, None)
            if first is None:
                raise ValueError("Those files contain no readable frames")
            # Model input is 512x288; a portrait source gets the same shape turned upright.
            long_side, short_side = self.mapper.default_size
            portrait = first.rgb.shape[0] > first.rgb.shape[1]
            size = (short_side, long_side) if portrait else (long_side, short_side)
            options = Options.from_dict({"prefix_interval": 0.0, **raw_options})
            await self.run_blocking(self.mapper.start, options, size)
            self.close_scan_log()
            self.scan_log = ScanLog({**raw_options, "files": len(paths), "video_fps": video_fps})
            self.source = "files"
            self.state, self.message = "scanning", ""
            await self.send_status()

            frame, last_preview = first, 0.0
            while frame is not None and not self.cancel_files:
                result, elapsed, header, preview = await self.run_blocking(
                    self._process_file_frame, processed, frame
                )
                processed += 1
                if self.scan_log is not None:
                    self.scan_log.frame(header, result, elapsed)
                if self.client is None:
                    break
                now = time.monotonic()
                if preview and now - last_preview > 0.3:
                    last_preview = now
                    await self.client.send(protocol.pack({"type": "preview"}, preview))
                for keyframe in result.keyframes:
                    await self.client.send(protocol.points_message(keyframe))
                reply = protocol.result_message(result)
                reply.update(ms=round(elapsed, 1), done=frame.done, total=frame.total,
                             size=[self.mapper.width, self.mapper.height])
                await self.client.send(json.dumps(reply))
                if result.state == "full":
                    finished = "The scan is full (1,024 keyframes); the rest was not processed."
                    break
                frame = await self.run_blocking(next, frames, None)
            if not finished:
                finished = (f"Stopped after {processed} frames." if self.cancel_files
                            else f"Finished: {processed} frames processed.")
        except Exception as error:  # noqa: BLE001 - shown to the user, worker stays up
            log.exception("file scan failed")
            finished = str(error) if isinstance(error, ValueError) else (
                f"The file scan failed: {type(error).__name__}: {error}")
        finally:
            if self.mapper.active:
                await self.run_blocking(self.mapper.stop)
            self.close_scan_log()
            self.state, self.message = "idle", finished
            await self.send_status()

    def _process(self, header, jpeg):
        mapper = self.mapper
        rgb, detail, received = decode_frame(
            jpeg, mapper.width, mapper.height, mapper.options.upsample
        )
        header["received"] = received
        started = time.perf_counter()
        result = mapper.process(
            int(header.get("id", 0)),
            rgb,
            float(header.get("t", time.time() * 1000)) / 1000.0,
            header.get("up"),
            detail,
        )
        return result, (time.perf_counter() - started) * 1000

    async def on_frame(self, message):
        header, payload = protocol.unpack(message)
        frame_id = header.get("id", 0)
        if (
            header.get("type") != "frame"
            or self.mapper is None
            or not self.mapper.active
            or len(payload) > MAX_FRAME_BYTES
        ):
            reply = {"type": "result", "id": frame_id, "state": "ignored"}
            return await self.client.send(json.dumps(reply))
        try:
            result, elapsed = await self.run_blocking(self._process, header, bytes(payload))
        except Exception as error:  # noqa: BLE001 - surfaced to the client
            log.exception("frame %s failed", frame_id)
            self.state, self.message = "error", f"{type(error).__name__}: {error}"
            await self.run_blocking(self.mapper.stop)
            await self.send_status()
            reply = {"type": "result", "id": frame_id, "state": "error"}
            return await self.client.send(json.dumps(reply))
        if self.scan_log is not None:
            self.scan_log.frame(header, result, elapsed)
        for keyframe in result.keyframes:
            await self.client.send(protocol.points_message(keyframe))
        reply = protocol.result_message(result)
        reply["ms"] = round(elapsed, 1)
        await self.client.send(json.dumps(reply))


async def serve(args):
    from websockets.asyncio.server import serve as websocket_serve

    worker = Worker(args)
    async with websocket_serve(
        worker.handle, args.host, args.port, max_size=MAX_FRAME_BYTES + 4096
    ):
        log.info("listening on ws://%s:%d", args.host, args.port)
        await worker.load()
        await asyncio.get_running_loop().create_future()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--mock", action="store_true", help="synthetic data, no GPU")
    parser.add_argument("--mock-delay", type=float, default=0.15)
    parser.add_argument("--backend", default="portable", choices=["portable", "flashinfer"])
    parser.add_argument("--checkpoint-dir")
    parser.add_argument(
        "--sliding-window",
        type=int,
        default=32,
        help="keyframes of short-term memory. The checkpoint was trained with 64; 32 "
        "tracked a multi-room walk equally well here, 1.45x faster with 1.7 GB less VRAM",
    )
    parser.add_argument("--max-frames", type=int)
    args = parser.parse_args(argv)
    if args.checkpoint_dir is None and not args.mock:
        import model_loader

        args.checkpoint_dir = model_loader.DEFAULT_CHECKPOINT_DIR
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    try:
        asyncio.run(serve(args))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
