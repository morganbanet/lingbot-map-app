"""Offline check: run the real model over an image folder and report speed.

    python smoke_test.py --images ~/phone-mapper/examples/scenes/courthouse \
        --frames 100 --output ~/phone-mapper/out/courthouse.ply

Writes a PLY point cloud and prints per-frame time, frames per second and peak
GPU memory. With the default ``--keyframe-every 1`` and at least 73 frames the
64-keyframe window fills up, so eviction is exercised too.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import model_loader  # noqa: E402  (sets ROCm environment before torch loads)
from geometry import unproject, write_ply  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", required=True, help="folder of ordered RGB images")
    parser.add_argument("--checkpoint-dir", default=model_loader.DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--backend", default="portable", choices=["portable", "flashinfer"])
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument("--frame-step", type=int, default=1, help="use every N-th image")
    parser.add_argument("--keyframe-every", type=int, default=1)
    parser.add_argument("--sliding-window", type=int)
    parser.add_argument("--stride", type=int, default=2, help="pixel stride for the PLY")
    parser.add_argument("--min-confidence", type=float, default=1.5)
    parser.add_argument("--output", help="PLY path to write")
    args = parser.parse_args(argv)

    import torch
    from PIL import Image
    from lingbot_map2.utils.load_fn import cover_resize, image_paths

    paths = image_paths(args.images, None)[:: args.frame_step][: args.frames]
    print(f"{len(paths)} frames from {args.images}", flush=True)

    start = time.perf_counter()
    model = model_loader.load(
        args.checkpoint_dir,
        backend=args.backend,
        sliding_window=args.sliding_window,
    )
    device = model.device
    print(
        f"model loaded in {time.perf_counter() - start:.1f}s on "
        f"{torch.cuda.get_device_name(device)} | backend={args.backend} "
        f"| input {model.width}x{model.height} | window {model.config.sliding_window}",
        flush=True,
    )
    torch.cuda.reset_peak_memory_stats(device)

    prefix = model.config.scale_frames
    images, clouds, colours, poses, timings = [], [], [], [], []
    with model.create_stream() as stream:
        for index, path in enumerate(paths):
            with Image.open(path) as image:
                rgb = np.asarray(image.convert("RGB"))
            rgb = cover_resize(rgb, (model.width, model.height))
            images.append(rgb)
            keyframe = index < prefix or (index - prefix) % args.keyframe_every == 0
            torch.cuda.synchronize(device)
            tick = time.perf_counter()
            prediction = stream.online(rgb, persistent=keyframe)
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - tick
            if prediction is None:
                continue
            count = len(prediction["poses_c2w"])
            if count == 1:
                timings.append(elapsed)
            else:
                print(f"init prefix of {count} frames: {elapsed:.2f}s", flush=True)
                model_loader.release_cached_memory()
            first = index + 1 - count
            for offset in range(count):
                poses.append(prediction["poses_c2w"][offset])
                if not keyframe:
                    continue
                xyz, rgb_points, _ = unproject(
                    prediction["depth"][offset],
                    prediction["depth_conf"][offset],
                    prediction["intrinsics"][offset],
                    prediction["poses_c2w"][offset],
                    images[first + offset],
                    stride=args.stride,
                    min_confidence=args.min_confidence,
                )
                clouds.append(xyz)
                colours.append(rgb_points)
            if len(timings) and len(timings) % 10 == 0:
                recent = np.mean(timings[-10:])
                print(
                    f"frame {index + 1:4d}  {recent * 1e3:7.1f} ms/frame "
                    f"({1 / recent:.2f} fps)  keyframes {stream._paged.count}  "
                    f"vram {torch.cuda.memory_allocated(device) / 2**30:.2f} used / "
                    f"{torch.cuda.memory_reserved(device) / 2**30:.2f} reserved GiB",
                    flush=True,
                )

    peak = torch.cuda.max_memory_allocated(device) / 2**30
    reserved = torch.cuda.max_memory_reserved(device) / 2**30
    path_length = float(
        np.linalg.norm(np.diff(np.stack(poses)[:, :3, 3], axis=0), axis=1).sum()
    )
    summary = {
        "frames": len(poses),
        "online_frames_timed": len(timings),
        "ms_per_frame_mean": round(float(np.mean(timings)) * 1e3, 1),
        "ms_per_frame_last20": round(float(np.mean(timings[-20:])) * 1e3, 1),
        "fps_last20": round(1 / float(np.mean(timings[-20:])), 2),
        "peak_vram_allocated_gib": round(peak, 2),
        "peak_vram_reserved_gib": round(reserved, 2),
        "points": int(sum(len(c) for c in clouds)),
        "camera_path_length": round(path_length, 3),
    }
    print(json.dumps(summary, indent=2))
    if args.output:
        output = Path(args.output).expanduser()
        output.parent.mkdir(parents=True, exist_ok=True)
        write_ply(output, np.concatenate(clouds), np.concatenate(colours))
        print("wrote", output)


if __name__ == "__main__":
    main()
