"""Load LingBot-Map 2.0 for streaming, on AMD (ROCm) or NVIDIA (CUDA).

Two backends:

``portable``
    PyTorch-only attention via :mod:`portable_cache`. Runs on a Radeon through
    ROCm. No FlashInfer, no ``torch.compile``.

``flashinfer``
    Upstream's stock path: FlashInfer paged attention and compiled blocks.
    NVIDIA only.

Upstream source files are never modified. The portable backend rebinds two
names inside ``lingbot_map2.aggregator.stream``: ``PagedKVCache`` (the
FlashInfer-backed cache) and ``F`` (so the one-off attention over the
initialisation frames also avoids PyTorch's slow fallback on ROCm).
"""

import os
from dataclasses import replace
from pathlib import Path

# librocdxg (ROCm on WSL) is only picked up by ROCm 7.2.x when this is set
# before the runtime initialises. It is ignored on native Linux and on NVIDIA.
os.environ.setdefault("HSA_ENABLE_DXG_DETECTION", "1")

DEFAULT_CHECKPOINT_DIR = Path.home() / "phone-mapper" / "checkpoints" / "base-streaming"


class _Functional:
    """``torch.nn.functional`` with a memory-lean ``scaled_dot_product_attention``."""

    def __init__(self):
        from torch.nn import functional

        self._functional = functional

    def __getattr__(self, name):
        return getattr(self._functional, name)

    @staticmethod
    def scaled_dot_product_attention(query, key, value):
        from portable_cache import attend

        return attend(query, key, value)


def load(
    checkpoint_dir=DEFAULT_CHECKPOINT_DIR,
    *,
    backend="portable",
    device="cuda:0",
    max_frames=None,
    sliding_window=None,
    depth=True,
):
    """Return upstream's ``GCRStream`` ready for ``create_stream()``.

    ``sliding_window`` overrides the checkpoint's 64-keyframe attention window
    (smaller means less VRAM and faster steps, at some cost in consistency).
    """
    if backend not in {"portable", "flashinfer"}:
        raise ValueError("backend must be 'portable' or 'flashinfer'")
    checkpoint_dir = Path(checkpoint_dir).expanduser()

    import lingbot_map2.aggregator.stream as upstream_stream
    from lingbot_map2 import load_model

    if backend == "portable":
        from portable_cache import PortablePagedKVCache

        upstream_stream.PagedKVCache = PortablePagedKVCache
        upstream_stream.F = _Functional()

    model = load_model(
        checkpoint_dir / "model_weights.pt",
        config=checkpoint_dir / "config.json",
        device=device,
        depth=depth,
        compile=backend == "flashinfer",
        max_frames=max_frames,
        backbone_bf16=True,
    )
    if sliding_window is not None:
        if sliding_window < 1:
            raise ValueError("sliding_window must be positive")
        model.config = replace(model.config, sliding_window=int(sliding_window))
    model.metadata["backend"] = backend
    return model


def release_cached_memory():
    """Hand GPU memory PyTorch is caching but not using back to the driver.

    Initialisation needs large temporaries that are never needed again; on a
    12 GB card shared with the Windows desktop, keeping them cached pushes the
    process into slow shared memory.
    """
    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
