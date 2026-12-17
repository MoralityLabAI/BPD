"""Optional SM120 Triton kernels; imported only on the GPU path."""
import triton
import triton.language as tl


@triton.jit
def packed_gemv(packed, scales, x, y, M: tl.constexpr, K: tl.constexpr,
                ROWS: tl.constexpr, TILE: tl.constexpr):
    # Each thread group handles a small row tile and adjacent packed bytes.
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    j = tl.arange(0, TILE)
    acc = tl.full((ROWS, TILE), 0.0, tl.float32)
    for t in range(tl.cdiv(K // 2, TILE)):
        k = t * TILE + j
        valid = (rows[:, None] < M) & (k[None, :] < K // 2)
        byte = tl.load(packed + rows[:, None] * (K // 2) + k[None, :], valid, 0).to(tl.int32)
        scale = tl.load(scales + rows[:, None] * (K // 64) + k[None, :] // 32,
                        valid, 0).to(tl.float32)
        x0 = tl.load(x + 2 * k, k < K // 2, 0)
        x1 = tl.load(x + 2 * k + 1, k < K // 2, 0)
        lo = (byte & 15).to(tl.float32) - 8.0
        hi = (byte >> 4).to(tl.float32) - 8.0
        acc += scale * (lo * x0[None, :] + hi * x1[None, :])
    result = tl.sum(acc, axis=1)
    tl.store(y + rows, result, rows < M)


def launch(packed, scales, x, out, rows, tile, warps):
    m, half_k = packed.shape
    packed_gemv[(triton.cdiv(m, rows),)](packed, scales, x, out, m, 2 * half_k,
                                         rows, tile, num_warps=warps)


@triton.jit
def packed_swiglu(packed, scales, x, y, N: tl.constexpr, K: tl.constexpr,
                   ROWS: tl.constexpr, TILE: tl.constexpr):
    # Packed rows [gate; up]. Each output row pair shares loaded activations.
    n = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    j = tl.arange(0, TILE)
    ag = tl.full((ROWS, TILE), 0., tl.float32)
    au = tl.full((ROWS, TILE), 0., tl.float32)
    for t in range(tl.cdiv(K // 2, TILE)):
        k = t * TILE + j
        valid = (n[:, None] < N) & (k[None, :] < K // 2)
        pg = tl.load(packed + n[:, None] * (K // 2) + k[None, :],
                     valid, 0).to(tl.int32)
        pu = tl.load(packed + (N+n[:, None]) * (K // 2) + k[None, :],
                     valid, 0).to(tl.int32)
        sg = tl.load(scales + n[:, None] * (K // 64) + k[None, :] // 32,
                     valid, 0).to(tl.float32)
        su = tl.load(scales + (N+n[:, None]) * (K // 64) + k[None, :] // 32,
                     valid, 0).to(tl.float32)
        x0 = tl.load(x + 2*k, k < K // 2, 0)
        x1 = tl.load(x + 2*k+1, k < K // 2, 0)
        ag += sg * (((pg & 15).to(tl.float32)-8.) * x0[None, :]
                    + ((pg >> 4).to(tl.float32)-8.) * x1[None, :])
        au += su * (((pu & 15).to(tl.float32)-8.) * x0[None, :]
                    + ((pu >> 4).to(tl.float32)-8.) * x1[None, :])
    gate = tl.sum(ag, axis=1)
    up = tl.sum(au, axis=1)
    # Compute SiLU in FP32, and write only the post-activation output.
    tl.store(y+n, (gate / (1. + tl.exp(-gate))) * up, n < N)


def launch_swiglu(packed, scales, x, out, rows, tile, warps):
    m, half_k = packed.shape
    n, k = m // 2, 2 * half_k
    if (m % 2 or k % 64 or scales.shape != (m, k // 64)
            or x.shape != (k,) or out.shape != (n,)
            or not all(t.is_contiguous() for t in (packed, scales, x, out))):
        raise ValueError("invalid paired SwiGLU geometry")
    packed_swiglu[(triton.cdiv(n, rows),)](packed, scales, x, out, n, k,
                                          rows, tile, num_warps=warps)
