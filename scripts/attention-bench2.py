"""Which preallocated-buffer formulation of one attention head is fast on ROCm?

Times each primitive separately at a part-filled window (30 frames visible of
72), since the goal is zero size-dependent allocations while the window fills.
"""

import math
import time

import torch

device = torch.device("cuda:0")
dtype = torch.bfloat16
HEADS, QUERIES, DIM = 16, 581, 64
LONGEST = 72 * 576 + 1025 * 5
VISIBLE = 30 * 576 + 30 * 5

q = torch.randn(HEADS, QUERIES, DIM, device=device, dtype=dtype) / math.sqrt(DIM)
k = torch.randn(HEADS, LONGEST, DIM, device=device, dtype=dtype)[:, :VISIBLE]
v = torch.randn(HEADS, LONGEST, DIM, device=device, dtype=dtype)[:, :VISIBLE]
qt = q.transpose(1, 2).contiguous()  # [H, D, Q]
reference = torch.matmul(torch.matmul(q.float(), k.float().transpose(1, 2)).softmax(-1), v.float())


def timed(name, function, repeats=5):
    try:
        out = function()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        start = time.perf_counter()
        for _ in range(repeats):
            out = function()
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) / repeats * 1e3
        extra = (torch.cuda.max_memory_allocated() - base) / 2**20
        note = ""
        if out is not None and out.shape == reference.shape:
            note = f"max err {(out.float() - reference).abs().max().item():.4f}"
        print(f"{name:52s} {elapsed:9.2f} ms  +{extra:7.1f} MiB  {note}", flush=True)
    except Exception as error:  # noqa: BLE001
        print(f"{name:52s} FAILED {type(error).__name__}: {str(error)[:80]}", flush=True)


# --- primitives, one head ---------------------------------------------------
sq = torch.empty(2, LONGEST, QUERIES, device=device, dtype=dtype)  # [token, query]
qs = torch.empty(2, QUERIES, LONGEST, device=device, dtype=dtype)  # [query, token]
out_head = torch.empty(QUERIES, DIM, device=device, dtype=dtype)
print("one head, per primitive:")
timed("mm(k, qT) -> out=[S,Q] slice", lambda: torch.mm(k[0], qt[0], out=sq[0, :VISIBLE]))
timed("mm(k, qT) no out", lambda: torch.mm(k[0], qt[0]))
timed("matmul 3d(k, qT) no out", lambda: torch.matmul(k[:1], qt[:1]))
timed("bmm(k, qT) -> out=[1,S,Q]", lambda: torch.bmm(k[:1], qt[:1], out=sq[:1, :VISIBLE]))
timed("matmul 3d(q, kT) no out", lambda: torch.matmul(q[:1], k[:1].transpose(1, 2)))
timed("softmax dim0 out=", lambda: torch.softmax(sq[0, :VISIBLE], dim=0, out=sq[1, :VISIBLE]))
timed("softmax dim0 no out", lambda: torch.softmax(sq[0, :VISIBLE], dim=0))
qs_small = torch.randn(QUERIES, VISIBLE, device=device, dtype=dtype)
timed("softmax dim-1 no out [Q,S]", lambda: torch.softmax(qs_small, dim=-1))
w = torch.softmax(sq[0, :VISIBLE], dim=0)
timed("mm(wT, v) -> out", lambda: torch.mm(w.transpose(0, 1), v[0], out=out_head))
timed("mm(wT, v) no out", lambda: torch.mm(w.transpose(0, 1), v[0]))
timed("matmul 3d(w[Q,S], v) no out", lambda: torch.matmul(qs_small[None], v[:1]))

# --- whole layer (16 heads) -------------------------------------------------
print("whole layer:")


def plain(chunk):
    def run():
        return torch.cat([
            torch.matmul(torch.matmul(q[h:h + chunk], k[h:h + chunk].transpose(1, 2)).softmax(-1), v[h:h + chunk])
            for h in range(0, HEADS, chunk)
        ])
    return run


timed("matmul+softmax, 4 heads, fresh allocations", plain(4))
timed("matmul+softmax, 1 head, fresh allocations", plain(1))


def baddbmm_out(chunk):
    logits = torch.empty(chunk, QUERIES, LONGEST, device=device, dtype=dtype)

    def run():
        outs = []
        for h in range(0, HEADS, chunk):
            view = logits[:, :, :VISIBLE]
            torch.matmul(q[h:h + chunk], k[h:h + chunk].transpose(1, 2), out=view)
            outs.append(torch.matmul(view.softmax(-1), v[h:h + chunk]))
        return torch.cat(outs)
    return run


timed("matmul out= non-contiguous [c,Q,:S] view, 4 heads", baddbmm_out(4))


def exact_buffers(chunk):
    """Buffers sized exactly for the current length (reallocated when it changes)."""
    logits = torch.empty(chunk, QUERIES, VISIBLE, device=device, dtype=dtype)
    weights = torch.empty_like(logits)

    def run():
        outs = []
        for h in range(0, HEADS, chunk):
            torch.matmul(q[h:h + chunk], k[h:h + chunk].transpose(1, 2), out=logits)
            torch.softmax(logits, dim=-1, out=weights)
            outs.append(torch.matmul(weights, v[h:h + chunk]))
        return torch.cat(outs)
    return run


timed("exact-size buffers with out=, 4 heads", exact_buffers(4))
timed("exact-size buffers with out=, 1 head", exact_buffers(1))
