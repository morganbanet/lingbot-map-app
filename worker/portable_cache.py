"""Drop-in replacement for LingBot-Map 2.0's FlashInfer-backed ``PagedKVCache``.

Upstream (``lingbot_map2/layers/flashinfer_cache.py``) stores the per-layer keys
and values of every keyframe in pages and asks FlashInfer, an NVIDIA-only
library, to run one non-causal attention over the live pages. The attention
itself is ordinary scaled dot-product attention, so this module keeps the same
transactional interface (``begin / write / run / commit / rollback``) and the
same visibility rules, and computes it with PyTorch.

Visibility rules reproduced from upstream:

* the first ``scale`` keyframes (the initialisation prefix) stay forever;
* after that only the newest ``window`` keyframes keep their patch tokens;
* every keyframe's ``special`` tokens stay forever;
* the frame being processed sees itself, and replaces the oldest window frame
  once the window is full;
* nothing a frame writes is visible to later frames unless ``commit`` is called.

Storage is one flat buffer per layer and bank, laid out ``[heads, tokens, dim]``::

    | special tokens, newest first | patch slot 0 | slot 1 | ... | slot P-1 | spare |
                                   ^ R

Special tokens grow leftwards from ``R`` and patch slots fill rightwards from
``R``, so the tokens a query must attend to are always one contiguous slice and
no gather is needed. Attention is a set operation here (keys already carry their
rotary position), so the storage order does not affect the result.

When the window is full the incoming frame reuses the slot of the frame it
evicts. That slot is copied to the spare slot first and copied back on
``rollback``, which keeps failed or non-keyframe steps side-effect free.
"""

import math

import torch


def attend(query, key, value, head_chunk=4):
    """Scaled dot-product attention over ``[..., heads, tokens, dim]`` tensors.

    Written out rather than calling ``F.scaled_dot_product_attention`` because
    on ROCm 7.2 that takes PyTorch's generic fallback, which measured about 4x
    slower and 10x more memory-hungry than this on a Radeon RX 7700 XT
    (see ``scripts/attention-bench.py``). A few heads at a time keeps the
    attention matrix, the only large temporary, small.
    """
    # Pre-scaling the query avoids an extra pass over the large logit matrix.
    query = query * (1.0 / math.sqrt(query.shape[-1]))
    heads = query.shape[-3]
    outputs = []
    for h in range(0, heads, head_chunk or heads):
        chunk = slice(h, h + (head_chunk or heads))
        weights = torch.matmul(
            query[..., chunk, :, :], key[..., chunk, :, :].transpose(-1, -2)
        ).softmax(dim=-1)
        outputs.append(torch.matmul(weights, value[..., chunk, :, :]))
        del weights
    return torch.cat(outputs, dim=-3)


class PortablePagedKVCache:
    """All-layer append transaction over prefix, window and special tokens."""

    #: Heads attended per step. Scratch memory grows with it (about 108 MB per
    #: head at the default window); speed barely changes beyond two.
    head_chunk = 2

    def __init__(
        self,
        *,
        layers,
        heads,
        dim,
        patches,
        special=5,
        scale=8,
        window=64,
        capacity=1024,
        device="cuda",
        dtype=torch.bfloat16,
        offload_kv=False,
    ):
        if min(layers, heads, dim, patches, special, scale, window) <= 0:
            raise ValueError(
                "paged cache dimensions, prefix and window must be positive"
            )
        if capacity < scale:
            raise ValueError("capacity must accommodate the initialization prefix")
        self.layers, self.heads, self.dim = layers, heads, dim
        self.patches, self.special = patches, special
        self.scale, self.window, self.capacity = scale, window, capacity
        self.device = torch.device(device)
        self.dtype = dtype
        self.offload_kv = bool(offload_kv)

        # Patch slots that can be visible at once, plus one spare for backups.
        self.slots = min(scale + window, capacity)
        self.special_region = (capacity + 1) * special
        total = self.special_region + (self.slots + 1) * patches
        storage = "cpu" if self.offload_kv else self.device
        # [layer][bank] -> [heads, tokens, dim]; bank 0 holds keys, bank 1 values.
        self.pool = [
            torch.empty((2, heads, total, dim), device=storage, dtype=dtype)
            for _ in range(layers)
        ]
        # Flat scratch space for the attention matrix of ``head_chunk`` heads,
        # allocated once at full size and viewed as [heads, queries, visible].
        # The visible length changes with every keyframe, and letting PyTorch
        # allocate a differently sized temporary each time fragments its GPU
        # memory pool. (Softmax must run over the last dimension: on ROCm 7.2
        # it measured ~100x slower over the first.)
        self._scratch = None
        self._scratch_queries = None
        self.count = 0
        self.pending = None

    # -- layout helpers ---------------------------------------------------

    def _slot(self, frame):
        if frame < self.scale:
            return frame
        return self.scale + (frame - self.scale) % self.window

    def _patch_span(self, slot):
        start = self.special_region + slot * self.patches
        return start, start + self.patches

    def _special_span(self, frame):
        end = self.special_region - frame * self.special
        return end - self.special, end

    # -- transaction ------------------------------------------------------

    def begin(self):
        if self.pending is not None:
            raise RuntimeError("nested append")
        if self.count >= self.capacity:
            raise ValueError("keyframe capacity reached")
        self.pending = {
            "slot": self._slot(self.count),
            # A full window means the incoming frame overwrites a live slot.
            "evicts": self.count >= self.slots,
            "written": set(),
        }

    def write(self, layer, k, v):
        """[patches+special, heads, dim], specials first, post-RoPE K."""
        if self.pending is None or layer in self.pending["written"]:
            raise RuntimeError("invalid write")
        if k.dtype != self.dtype or v.dtype != self.dtype:
            raise TypeError("no silent KV conversion")
        pool = self.pool[layer]
        start, end = self._patch_span(self.pending["slot"])
        if self.pending["evicts"]:
            spare_start, spare_end = self._patch_span(self.slots)
            pool[:, :, spare_start:spare_end].copy_(pool[:, :, start:end])
        special_start, special_end = self._special_span(self.count)
        for bank, x in enumerate((k, v)):
            x = x.transpose(0, 1)  # [heads, tokens, dim]
            pool[bank, :, start:end].copy_(x[:, self.special :])
            pool[bank, :, special_start:special_end].copy_(x[:, : self.special])
        self.pending["written"].add(layer)

    def run(self, layer, q):
        """Attend ``q`` [tokens, heads, dim] over every visible token."""
        if self.pending is None or layer not in self.pending["written"]:
            raise RuntimeError("query before write")
        if q.dtype != self.dtype:
            raise TypeError("query dtype mismatch")
        visible_slots = min(self.count + 1, self.slots)
        start = self.special_region - (self.count + 1) * self.special
        end = self.special_region + visible_slots * self.patches
        pool = self.pool[layer][:, :, start:end]
        if self.offload_kv:
            pool = pool.to(q.device, non_blocking=True)
        key, value = pool[0], pool[1]  # [heads, visible, dim]
        visible, queries = end - start, q.shape[0]
        step = self.head_chunk
        if self._scratch is None or self._scratch_queries != queries:
            longest = self.special_region + self.slots * self.patches
            self._scratch = torch.empty(
                (2, step * queries * longest), device=q.device, dtype=self.dtype
            )
            self._scratch_queries = queries
        # Pre-scaling the (small) query avoids a pass over the large logit matrix.
        query = q.transpose(0, 1) * (1.0 / math.sqrt(self.dim))  # [heads, queries, dim]
        output = torch.empty(
            (self.heads, queries, self.dim), device=q.device, dtype=self.dtype
        )
        for h in range(0, self.heads, step):
            n = min(step, self.heads - h)
            # Contiguous [n, queries, visible] views into the flat scratch buffers.
            logits = self._scratch[0, : n * queries * visible].view(n, queries, visible)
            weights = self._scratch[1, : n * queries * visible].view(n, queries, visible)
            torch.matmul(query[h : h + n], key[h : h + n].transpose(1, 2), out=logits)
            torch.softmax(logits, dim=-1, out=weights)
            torch.matmul(weights, value[h : h + n], out=output[h : h + n])
        return output.transpose(0, 1).contiguous()

    def commit(self):
        if self.pending is None or len(self.pending["written"]) != self.layers:
            raise RuntimeError("incomplete append")
        self.count += 1
        self.pending = None

    def rollback(self):
        """Discard the open transaction and restore any slot it overwrote."""
        pending, self.pending = self.pending, None
        if pending is None or not pending["evicts"]:
            # Otherwise only a not-yet-visible slot and special span were touched.
            return
        start, end = self._patch_span(pending["slot"])
        spare_start, spare_end = self._patch_span(self.slots)
        for layer in pending["written"]:
            pool = self.pool[layer]
            pool[:, :, start:end].copy_(pool[:, :, spare_start:spare_end])
