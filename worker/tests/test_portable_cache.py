"""PortablePagedKVCache must match upstream's visibility rules exactly.

The reference below restates those rules from upstream's ``PagedKVCache.begin``
(prefix frames forever, newest ``window`` frames after that, every special
token forever, the open frame included) and computes attention by brute force.
"""

import math
import random
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from portable_cache import PortablePagedKVCache  # noqa: E402

LAYERS, HEADS, DIM, PATCHES, SPECIAL = 2, 3, 8, 6, 2
TOKENS = PATCHES + SPECIAL


class Reference:
    """Committed frames kept as plain lists; attention recomputed from scratch."""

    def __init__(self, scale, window):
        self.scale, self.window = scale, window
        self.frames = []  # per frame: per layer (k, v), each [tokens, heads, dim]

    def attend(self, layer, q, current):
        count = len(self.frames)
        frames = self.frames + [current]
        first_window = max(self.scale, count + 1 - self.window)
        keys, values = [], []
        for index, frame in enumerate(frames):
            k, v = frame[layer]
            keys.append(k[:SPECIAL])
            values.append(v[:SPECIAL])
            if index < self.scale or index >= first_window:
                keys.append(k[SPECIAL:])
                values.append(v[SPECIAL:])
        k = torch.cat(keys).double()
        v = torch.cat(values).double()
        logits = torch.einsum("qhd,khd->hqk", q.double(), k) / math.sqrt(DIM)
        return torch.einsum("hqk,khd->qhd", logits.softmax(-1), v)


def random_frame(generator):
    return [
        (
            torch.randn(TOKENS, HEADS, DIM, generator=generator),
            torch.randn(TOKENS, HEADS, DIM, generator=generator),
        )
        for _ in range(LAYERS)
    ]


def step(cache, reference, generator, *, persistent, fail_after=None):
    """One arrival: write and query every layer, then commit or roll back."""
    frame = random_frame(generator)
    cache.begin()
    try:
        for layer in range(LAYERS):
            if fail_after is not None and layer >= fail_after:
                raise RuntimeError("simulated head failure")
            k, v = frame[layer]
            cache.write(layer, k, v)
            q = torch.randn(TOKENS, HEADS, DIM, generator=generator)
            got = cache.run(layer, q)
            want = reference.attend(layer, q, frame)
            assert got.shape == (TOKENS, HEADS, DIM)
            torch.testing.assert_close(got.double(), want, rtol=1e-4, atol=1e-5)
        if persistent:
            cache.commit()
            reference.frames.append(frame)
    except RuntimeError:
        pass
    finally:
        cache.rollback()


def make(scale, window, capacity, **kwargs):
    cache = PortablePagedKVCache(
        layers=LAYERS,
        heads=HEADS,
        dim=DIM,
        patches=PATCHES,
        special=SPECIAL,
        scale=scale,
        window=window,
        capacity=capacity,
        device="cpu",
        dtype=torch.float32,
        **kwargs,
    )
    return cache, Reference(scale, window)


@pytest.mark.parametrize("scale,window,capacity", [(3, 4, 40), (2, 1, 20), (4, 8, 6)])
def test_every_frame_persistent(scale, window, capacity):
    cache, reference = make(scale, window, capacity)
    generator = torch.Generator().manual_seed(0)
    for _ in range(min(capacity, 3 * (scale + window))):
        step(cache, reference, generator, persistent=True)
    assert cache.count == len(reference.frames)


@pytest.mark.parametrize("seed", range(5))
def test_keyframes_non_keyframes_and_failures(seed):
    """Non-keyframes and failed steps must leave committed state untouched."""
    scale, window = 3, 4
    cache, reference = make(scale, window, 60)
    generator = torch.Generator().manual_seed(seed)
    rng = random.Random(seed)
    for arrival in range(50):
        roll = rng.random()
        if arrival < scale or roll < 0.45:
            step(cache, reference, generator, persistent=True)
        elif roll < 0.85:
            step(cache, reference, generator, persistent=False)
        else:
            step(
                cache,
                reference,
                generator,
                persistent=True,
                fail_after=rng.randrange(LAYERS),
            )
    assert cache.count == len(reference.frames) > scale + window


def test_offloaded_storage_matches():
    cache, reference = make(2, 3, 30, offload_kv=True)
    generator = torch.Generator().manual_seed(1)
    for arrival in range(12):
        step(cache, reference, generator, persistent=arrival % 3 != 2)


@pytest.mark.parametrize("head_chunk", [None, 1, 2])
def test_attend_matches_reference(head_chunk):
    """The stand-in for F.scaled_dot_product_attention used on the prefix."""
    from portable_cache import attend

    generator = torch.Generator().manual_seed(2)
    q = torch.randn(1, HEADS, 7, DIM, generator=generator)
    k = torch.randn(1, HEADS, 11, DIM, generator=generator)
    v = torch.randn(1, HEADS, 11, DIM, generator=generator)
    want = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    torch.testing.assert_close(attend(q, k, v, head_chunk), want, rtol=1e-4, atol=1e-5)


def test_guards():
    cache, _ = make(2, 2, 2)
    k = torch.zeros(TOKENS, HEADS, DIM)
    with pytest.raises(RuntimeError):
        cache.write(0, k, k)  # no open transaction
    cache.begin()
    with pytest.raises(RuntimeError):
        cache.begin()  # nested
    with pytest.raises(RuntimeError):
        cache.run(0, k)  # query before write
    with pytest.raises(TypeError):
        cache.write(0, k.half(), k.half())  # no silent conversion
    with pytest.raises(RuntimeError):
        cache.commit()  # incomplete
    cache.rollback()
    for _ in range(2):
        cache.begin()
        for layer in range(LAYERS):
            cache.write(layer, k, k)
        cache.commit()
    with pytest.raises(ValueError):
        cache.begin()  # capacity reached
