#!/usr/bin/env bash
# Compare frame-delivery and keyframe policies on an image sequence.
#   bash run-sims.sh <image folder> <output folder>
# Each run prints a JSON summary; all of them end up in <output folder>/sims.log.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGES="${1:?image folder}"
OUT="${2:?output folder}"
mkdir -p "${OUT}"
LOG="${OUT}/sims.log"
: > "${LOG}"

sim() {
    local label="$1"
    shift
    echo "=== ${label}" >> "${LOG}"
    PHONE_MAPPER_ENTRY=live_sim.py bash "${HERE}/run-worker.sh" --images "${IMAGES}" "$@" 2>&1 \
        | grep -v -E 'UserWarning|scaled_dot_product_attention\(|^\s*$' >> "${LOG}"
}

sim "reference: every frame, every frame a keyframe" --reference-out "${OUT}/ref.npz" --ply "${OUT}/ref.ply"
sim "NEW: every frame in order, motion keyframes"     --mode queue  --reference "${OUT}/ref.npz" --ply "${OUT}/queue.ply"
sim "OLD: newest frame only, camera 2x model speed"   --mode latest --camera-fps 5  --fixed-ms 400 --reference "${OUT}/ref.npz" --option still_change=0
sim "OLD: newest frame only, camera 4x model speed"   --mode latest --camera-fps 10 --fixed-ms 400 --reference "${OUT}/ref.npz" --option still_change=0 --ply "${OUT}/latest4.ply"
sim "every frame, denser keyframes (0.06 / 5 deg)"    --mode queue  --reference "${OUT}/ref.npz" --option keyframe_translation=0.06 --option keyframe_rotation=5
sim "every frame, window 32"                          --mode queue  --reference "${OUT}/ref.npz" --sliding-window 32
echo "=== done" >> "${LOG}"
