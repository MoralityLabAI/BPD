"""Tile-local group-64 Q4 GEMM for NVIDIA. No full dense weight buffer."""
import triton
import triton.language as tl


@triton.jit
def packed_gemm(packed, scales, x, y, M: tl.constexpr, N: tl.constexpr,
                K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                BK: tl.constexpr, PRECISION: tl.constexpr):
    # X[M,K] @ W[N,K].T -> Y[M,N]. Contiguous row-major tensors.
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    r = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0., tl.float32)
    for tile in range(tl.cdiv(K, BK)):
        k = tile * BK + r
        a = tl.load(x + m[:, None] * K + k[None, :],
                    (m[:, None] < M) & (k[None, :] < K), 0).to(tl.float32)
        valid = (k[:, None] < K) & (n[None, :] < N)
        q = tl.load(packed + n[None, :] * (K // 2) + k[:, None] // 2,
                    valid, 0).to(tl.int32)
        s = tl.load(scales + n[None, :] * (K // 64) + k[:, None] // 64,
                    valid, 0).to(tl.float32)
        code = tl.where(k[:, None] % 2 == 0, q & 15, q >> 4)
        w = (code.to(tl.float32) - 8.) * s
        # Explicit precision, no silent TF32 truncation or FP16 cast.
        acc = tl.dot(a, w, acc, input_precision=PRECISION)
    tl.store(y + m[:, None] * N + n[None, :], acc,
             (m[:, None] < M) & (n[None, :] < N))


def launch(packed, scales, x, out, bm, bn, bk, warps, precision):
    if precision not in ("tf32x3", "ieee"):
        raise ValueError("unsupported dot precision")
    m, k = x.shape
    n, half = packed.shape
    if (half * 2 != k or k % 64 or out.shape != (m, n)
            or scales.shape != (n, k // 64)
            or not all(t.is_contiguous() for t in (packed, scales, x, out))):
        raise ValueError("invalid packed prefill geometry/layout")
    if (bm, bn, bk, warps) not in (
        (16, 32, 32, 4), (32, 32, 32, 4), (32, 64, 32, 4),
        (32, 64, 64, 4), (64, 64, 32, 4), (64, 64, 64, 8),
    ):
        raise ValueError("unregistered prefill tile")
    packed_gemm[(triton.cdiv(m, bm), triton.cdiv(n, bn))](
        packed, scales, x, out, m, n, k, bm, bn, bk, precision, num_warps=warps)
