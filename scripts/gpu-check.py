"""Gate 0: is the Radeon visible to PyTorch, and do the operations we need run?"""

import time

import torch
from torch.nn import functional as F

print("torch", torch.__version__, "| hip", torch.version.hip)
print("cuda available:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("GPU not visible to PyTorch")
device = torch.device("cuda:0")
print("device:", torch.cuda.get_device_name(0))
free, total = torch.cuda.mem_get_info(device)
print(f"vram: {free / 2**30:.1f} GiB free of {total / 2**30:.1f} GiB")
print("bf16 supported:", torch.cuda.is_bf16_supported())

for dtype in (torch.float32, torch.float16, torch.bfloat16):
    try:
        a = torch.randn(2048, 2048, device=device, dtype=dtype)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(20):
            b = a @ a
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) / 20 * 1e3
        print(f"matmul {str(dtype):16s} ok  {elapsed:7.2f} ms  finite={bool(torch.isfinite(b.float()).any())}")
    except Exception as error:  # noqa: BLE001 - report every failure mode
        print(f"matmul {str(dtype):16s} FAILED: {error}")

# The shape of one online attention step at full window: 16 heads, 581 queries,
# 72 frames * 576 patch tokens of keys.
for dtype in (torch.bfloat16, torch.float16):
    try:
        q = torch.randn(16, 581, 64, device=device, dtype=dtype)
        k = torch.randn(16, 72 * 576, 64, device=device, dtype=dtype)
        v = torch.randn_like(k)
        torch.cuda.reset_peak_memory_stats()
        F.scaled_dot_product_attention(q, k, v)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(10):
            out = F.scaled_dot_product_attention(q, k, v)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) / 10 * 1e3
        peak = torch.cuda.max_memory_allocated() / 2**30
        print(f"attention {str(dtype):14s} ok  {elapsed:7.2f} ms/layer  peak {peak:.2f} GiB  finite={bool(torch.isfinite(out.float()).all())}")
        del q, k, v, out
    except Exception as error:  # noqa: BLE001
        print(f"attention {str(dtype):14s} FAILED: {error}")

with torch.autocast("cuda", dtype=torch.bfloat16):
    layer = torch.nn.Linear(1024, 1024).to(device)
    y = layer(torch.randn(8, 1024, device=device))
print("autocast bf16 linear ->", y.dtype)
