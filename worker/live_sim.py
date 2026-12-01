"""Replay an image folder through the live mapping logic and measure tracking.

The folder stands in for a camera producing ``--camera-fps`` frames a second.
Two delivery modes are compared against a reference trajectory:

  queue    every frame is processed, in order (the map may lag behind)
  latest   only the newest frame is processed when the model becomes free;
           frames that arrived meanwhile are dropped

    # 1. reference: every frame a keyframe, the best the model can do
    python live_sim.py --images DIR --reference-out ref.npz
    # 2. a candidate policy, scored against it
    python live_sim.py --images DIR --mode queue --camera-fps 5 --reference ref.npz

The score is the position error after a best-fit similarity alignment (the
model's scale is arbitrary), as a percentage of the reference path length.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import model_loader  # noqa: E402  (sets ROCm environment before torch loads)
from geometry import write_ply  # noqa: E402
from mapper import Mapper, Options  # noqa: E402


def align(source, target):
    """Similarity transform (Umeyama) taking ``source`` points onto ``target``."""
    mu_s, mu_t = source.mean(0), target.mean(0)
    s, t = source - mu_s, target - mu_t
    u, d, vt = np.linalg.svd(t.T @ s / len(source))
    sign = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[2, 2] = -1
    rotation = u @ sign @ vt
    scale = np.trace(np.diag(d) @ sign) / s.var(0).sum()
    return scale * (rotation @ source.T).T + (mu_t - scale * rotation @ mu_s)


def score(ids, positions, reference):
    ref_ids, ref_positions = reference["ids"], reference["positions"]
    lookup = {int(i): p for i, p in zip(ref_ids, ref_positions)}
    common = [k for k, i in enumerate(ids) if int(i) in lookup]
    if len(common) < 4:
        return None
    ours = positions[common]
    theirs = np.stack([lookup[int(ids[k])] for k in common])
    aligned = align(ours, theirs)
    errors = np.linalg.norm(aligned - theirs, axis=1)
    path = float(np.linalg.norm(np.diff(ref_positions, axis=0), axis=1).sum())
    thirds = np.array_split(errors, 3)
    return {
        "frames_compared": len(common),
        "rmse_percent_of_path": round(100 * float(np.sqrt((errors**2).mean())) / path, 2),
        "max_percent_of_path": round(100 * float(errors.max()) / path, 2),
        "by_third_percent": [round(100 * float(np.sqrt((e**2).mean())) / path, 2) for e in thirds],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", required=True)
    parser.add_argument("--frames", type=int, help="use only the first N images")
    parser.add_argument("--mode", choices=["queue", "latest"], default="queue")
    parser.add_argument("--camera-fps", type=float, default=5.0)
    parser.add_argument("--fixed-ms", type=float,
                        help="pretend each frame takes this long instead of the measured time")
    parser.add_argument("--sliding-window", type=int)
    parser.add_argument("--option", action="append", default=[],
                        help="mapper option as key=value, repeatable")
    parser.add_argument("--reference", help="reference .npz to score against")
    parser.add_argument("--reference-out", help="write a reference (every frame a keyframe)")
    parser.add_argument("--out", help="write this run's trajectory as .npz")
    parser.add_argument("--ply", help="write the map as a PLY")
    args = parser.parse_args(argv)

    import torch
    from PIL import Image
    from lingbot_map2.utils.load_fn import cover_resize, image_paths

    paths = image_paths(args.images, None)[: args.frames]
    overrides = {"prefix_interval": 0.0}
    for item in args.option:
        key, value = item.split("=", 1)
        overrides[key] = json.loads(value)
    if args.reference_out:
        overrides.update(always_keyframe=True, still_change=0.0)
        args.mode = "queue"
    options = Options.from_dict(overrides)

    model = model_loader.load(sliding_window=args.sliding_window)
    mapper = Mapper(model)
    mapper.start(options)
    device = model.device
    torch.cuda.reset_peak_memory_stats(device)

    ids, positions, timings, states = [], [], [], {}
    clouds, colours = [], []
    clock, index, dropped = 0.0, 0, 0
    while index < len(paths):
        with Image.open(paths[index]) as image:
            rgb = cover_resize(np.asarray(image.convert("RGB")), (model.width, model.height))
        capture_time = index / args.camera_fps
        clock = max(clock, capture_time)  # cannot process a frame before it exists
        tick = time.perf_counter()
        result = mapper.process(index, rgb, capture_time)
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - tick
        clock += args.fixed_ms / 1000 if args.fixed_ms else elapsed
        states[result.state] = states.get(result.state, 0) + 1
        if result.state == "tracking":
            timings.append(elapsed)
            ids.append(index)
            positions.append(result.pose[:3, 3].copy())
        for keyframe in result.keyframes:
            clouds.append(keyframe.xyz)
            colours.append(keyframe.rgb)
            if len(result.keyframes) > 1:  # initialisation: one pose per prefix frame
                ids.append(keyframe.frame_id)
                positions.append(keyframe.pose[:3, 3].copy())
        if args.mode == "latest":
            newest = min(len(paths) - 1, int(clock * args.camera_fps))
            following = max(index + 1, newest)
            dropped += following - index - 1
            index = following
        else:
            index += 1
        if result.state == "full":
            break

    order = np.argsort(ids, kind="stable")
    ids = np.asarray(ids)[order]
    positions = np.asarray(positions, dtype=np.float64)[order]
    _, unique = np.unique(ids, return_index=True)
    ids, positions = ids[unique], positions[unique]

    summary = {
        "mode": args.mode,
        "camera_fps": args.camera_fps,
        "window": model.config.sliding_window,
        "options": overrides,
        "frames_in_folder": len(paths),
        "frames_dropped": dropped,
        "states": states,
        "keyframes": mapper._keyframe_count,
        "ms_per_frame": round(1000 * float(np.mean(timings)), 1) if timings else None,
        "lag_at_end_s": round(clock - (len(paths) - 1) / args.camera_fps, 1),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated(device) / 2**30, 2),
        "points": int(sum(len(c) for c in clouds)),
    }
    if args.reference:
        summary["tracking"] = score(ids, positions, np.load(args.reference))
    print(json.dumps(summary, indent=2))

    for target in (args.reference_out, args.out):
        if target:
            target = Path(target).expanduser()
            target.parent.mkdir(parents=True, exist_ok=True)
            np.savez(target, ids=ids, positions=positions)
    if args.ply and clouds:
        write_ply(Path(args.ply).expanduser(), np.concatenate(clouds), np.concatenate(colours))
    mapper.stop()


if __name__ == "__main__":
    main()
