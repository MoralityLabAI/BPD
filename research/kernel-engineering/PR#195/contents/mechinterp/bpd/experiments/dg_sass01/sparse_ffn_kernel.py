"""Stage H: compact active group Q4 FFN; optional SM120 Triton.

Selected groups must be unique, ascending, int32/64 GPU indices. The caller
constructs them with a fixed positive count. No skipped row/column is read.
"""
import triton
import triton.language as tl


@triton.jit
def active_swiglu(packed, scales, x, ids, y, N: tl.constexpr, K: tl.constexpr,
                  A: tl.constexpr, ROWS: tl.constexpr, TILE: tl.constexpr):
    c = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    n = tl.load(ids + c // 64, c < A, 0).to(tl.int32) * 64 + c % 64
    j = tl.arange(0, TILE)
    ag = tl.full((ROWS, TILE), 0., tl.float32)
    au = tl.full((ROWS, TILE), 0., tl.float32)
    for t in range(tl.cdiv(K // 2, TILE)):
        k = t*TILE + j
        valid = (c[:, None] < A) & (k[None, :] < K // 2)
        pg = tl.load(packed + n[:, None]*(K//2) + k[None, :], valid, 0).to(tl.int32)
        pu = tl.load(packed + (N+n[:, None])*(K//2) + k[None, :], valid, 0).to(tl.int32)
        sg = tl.load(scales + n[:, None]*(K//64) + k[None, :]//32, valid, 0).to(tl.float32)
        su = tl.load(scales + (N+n[:, None])*(K//64) + k[None, :]//32, valid, 0).to(tl.float32)
        x0 = tl.load(x + 2*k, k < K//2, 0)
        x1 = tl.load(x + 2*k+1, k < K//2, 0)
        ag += sg * (((pg & 15).to(tl.float32)-8.)*x0[None, :]
                    + ((pg >> 4).to(tl.float32)-8.)*x1[None, :])
        au += su * (((pu & 15).to(tl.float32)-8.)*x0[None, :]
                    + ((pu >> 4).to(tl.float32)-8.)*x1[None, :])
    gate = tl.sum(ag, axis=1)
    up = tl.sum(au, axis=1)
    tl.store(y+c, (gate/(1.+tl.exp(-gate)))*up, c < A)


@triton.jit
def active_down(packed, scales, x, ids, y, M: tl.constexpr, K: tl.constexpr,
                A: tl.constexpr, ROWS: tl.constexpr, TILE: tl.constexpr):
    n = tl.program_id(0)*ROWS + tl.arange(0, ROWS)
    j = tl.arange(0, TILE)
    acc = tl.full((ROWS, TILE), 0., tl.float32)
    for t in range(tl.cdiv(A // 2, TILE)):
        c = t*TILE + j
        group = tl.load(ids + c//32, c < A//2, 0).to(tl.int32)
        k = group*32 + c%32
        valid = (n[:, None] < M) & (c[None, :] < A//2)
        byte = tl.load(packed+n[:, None]*(K//2)+k[None, :], valid, 0).to(tl.int32)
        scale = tl.load(scales+n[:, None]*(K//64)+group[None, :], valid, 0).to(tl.float32)
        x0 = tl.load(x+2*c, c < A//2, 0)
        x1 = tl.load(x+2*c+1, c < A//2, 0)
        acc += scale * (((byte & 15).to(tl.float32)-8.)*x0[None, :]
                        + ((byte >> 4).to(tl.float32)-8.)*x1[None, :])
    tl.store(y+n, tl.sum(acc, axis=1), n < M)


def launch(p, s, dp, ds, x, ids, compact, out, rows, tile, warps):
    n, k = p.shape[0]//2, p.shape[1]*2
    a = ids.numel()*64
    m = dp.shape[0]
    if (p.shape[0] != 2*n or k % 64 or n % 64 or a <= 0 or a > n
            or s.shape != (2*n, k//64) or dp.shape != (m, n//2)
            or ds.shape != (m, n//64) or x.shape != (k,)
            or ids.ndim != 1 or compact.shape != (a,) or out.shape != (m,)
            or rows not in (1, 2, 4, 8) or tile not in (128, 256, 512)
            or warps not in (4, 8)
            or not all(t.is_contiguous() for t in (p,s,dp,ds,x,ids,compact,out))):
        raise ValueError("invalid active FFN geometry")
    # No host index validation/synchronization: ids produced by fixed policy.
    active_swiglu[(triton.cdiv(a, rows),)](p,s,x,ids,compact,n,k,a,rows,tile,num_warps=warps)
    active_down[(triton.cdiv(m, rows),)](dp,ds,compact,ids,out,m,n,a,rows,tile,num_warps=warps)
