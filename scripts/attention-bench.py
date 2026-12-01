"""Compare ways of running one online attention step at full window size.

Shape: 16 heads, 581 query tokens, (8 + 64) frames * 576 patch tokens + specials.
Run twice: plainly, and with TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1.
"""

import math
import os
import sys
import time

import torch
from torch.nn import functional as F

device = torch.device("cuda:0")
HEADS, QUERIES, DIM = 16, 581, 64
KEYS = int(sys.argv[1]) if len(sys.argv) > 1 else 72 * 576 + 400 * 5
print(
    "aotriton experimental:",
    os.environ.get("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "0"),
    "| keys", KEYS,
)


def manual(q, k, v):
    logits = torch.matmul(q * (1.0 / math.sqrt(q.shape[-1])), k.transpose(-1, -2))
    return torch.matmul(logits.softmax(-1), v)


def chunked(function, chunk):
    def run(q, k, v):
        return torch.cat(
            [function(q[h : h + chunk], k[h : h + chunk], v[h : h + chunk])
             for h in range(0, q.shape[0], chunk)]
        )
    return run


def bench(name, function, dtype, batched=False):
    q = torch.randn(HEADS, QUERIES, DIM, device=device, dtype=dtype)
    k = torch.randn(HEADS, KEYS, DIM, device=device, dtype=dtype)
    v = torch.randn_like(k)
    if batched:
        q, k, v = q[None], k[None], v[None]
    try:
        reference = manual(q.float(), k.float(), v.float())
        out = function(q, k, v)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        start = time.perf_counter()
        for _ in range(10):
            out = function(q, k, v)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) / 10 * 1e3
        peak = (torch.cuda.max_memory_allocated() - base) / 2**30
        error = (out.float() - reference).abs().max().item()
        print(f"{name:34s} {str(dtype)[6:]:9s} {elapsed:7.2f} ms  +{peak:.2f} GiB  max err {error:.4f}")
    except Exception as failure:  # noqa: BLE001
        print(f"{name:34s} {str(dtype)[6:]:9s} FAILED {type(failure).__name__}: {str(failure)[:90]}")
    del q, k, v
    torch.cuda.empty_cache()


for dtype in (torch.bfloat16, torch.float16, torch.float32):
    bench("sdpa 3d", F.scaled_dot_product_attention, dtype)
    bench("sdpa 4d (batch dim)", F.scaled_dot_product_attention, dtype, batched=True)
    bench("manual matmul+softmax", manual, dtype)
    bench("sdpa, 4 heads at a time", chunked(F.scaled_dot_product_attention, 4), dtype)
    bench("manual, 4 heads at a time", chunked(manual, 4), dtype)
    bench("manual, 1 head at a time", chunked(manual, 1), dtype)
