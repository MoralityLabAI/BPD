"""Gauge-invariant low-rank spectral analysis and causal surgery for PEFT LoRA adapters.

Designed for streamed, low-RAM analysis of both dense 2D projections (e.g. attention
``(r, d_in)`` / ``(d_out, r)``) and 3D shared-factor MoE expert adapters (e.g.
``w1/w3`` with shared ``lora_A (1, r, d_in)`` and per-expert ``lora_B (E, d_out, r)``;
``w2`` with per-expert ``lora_A (E, r, d_in)`` and shared ``lora_B (1, d_out, r)``).

All similarity, spectrum, effective-rank, principal-angle, and composition operations
act strictly on the gauge-invariant effective update::

    DeltaW = scale * B @ A,    scale = lora_alpha / r  (or lora_alpha / sqrt(r) for rsLoRA)

never on raw ``(A, B)`` factors, eliminating GL(r) factorization gauge ambiguity without
ever materializing full dense matrices across all modules or experts simultaneously.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

LAYER_RE = re.compile(r"\.layers\.(\d+)\.")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def lora_scale_from_config(cfg: dict[str, Any]) -> float:
    r = int(cfg.get("r", 8))
    alpha = float(cfg.get("lora_alpha", r))
    if cfg.get("use_rslora", False):
        return alpha / math.sqrt(float(r))
    return alpha / float(r)


def parse_module_meta(prefix: str) -> dict[str, Any]:
    m = LAYER_RE.search(prefix)
    layer = int(m.group(1)) if m else -1
    if ".attn." in prefix:
        group = "attn"
    elif ".mlp.experts." in prefix:
        group = "moe_experts"
    elif ".mlp." in prefix:
        group = "mlp"
    else:
        group = "other"
    proj = prefix.rsplit(".", 1)[-1]
    return {"prefix": prefix, "layer": layer, "group": group, "proj": proj}


class SafetensorsReader:
    """Zero-dependency streaming reader for ``.safetensors`` files (F32/F16/BF16)."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        with self.path.open("rb") as fh:
            hdr_len = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
        self.metadata = hdr.pop("__metadata__", {})
        self.header: dict[str, dict[str, Any]] = hdr
        self.data_offset = 8 + hdr_len

    def keys(self) -> list[str]:
        return sorted(self.header.keys())

    def module_prefixes(self) -> list[str]:
        a_pref = {k[: -len(".lora_A.weight")] for k in self.header if k.endswith(".lora_A.weight")}
        b_pref = {k[: -len(".lora_B.weight")] for k in self.header if k.endswith(".lora_B.weight")}
        return sorted(a_pref & b_pref)

    def shape(self, key: str) -> tuple[int, ...]:
        return tuple(int(x) for x in self.header[key]["shape"])

    def dtype(self, key: str) -> str:
        return str(self.header[key]["dtype"])

    def read_tensor(self, key: str) -> np.ndarray:
        meta = self.header[key]
        dt = meta["dtype"]
        shape = tuple(int(x) for x in meta["shape"])
        start, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        with self.path.open("rb") as fh:
            fh.seek(self.data_offset + start)
            raw = fh.read(end - start)
        if dt == "F32":
            arr = np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        elif dt == "F16":
            arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
        elif dt == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16)
            u32 = u16.astype(np.uint32) << 16
            arr = u32.view(np.float32).reshape(shape).copy()
        elif dt == "F64":
            arr = np.frombuffer(raw, dtype=np.float64).astype(np.float32).reshape(shape)
        else:
            raise ValueError(f"Unsupported safetensors dtype {dt!r} for {key}")
        return arr


def write_safetensors(
    path: Path,
    tensors: dict[str, np.ndarray],
    *,
    metadata: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Write float32 tensors to ``.safetensors`` deterministically and return size/SHA-256."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    ordered_keys = sorted(tensors.keys())
    chunks: list[bytes] = []
    offset = 0
    total_params = 0
    for k in ordered_keys:
        arr = np.ascontiguousarray(tensors[k], dtype=np.float32)
        raw = arr.tobytes()
        header[k] = {
            "dtype": "F32",
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
        total_params += int(arr.size)
    hdr_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        for c in chunks:
            fh.write(c)
    return {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "tensor_count": len(ordered_keys),
        "total_params": total_params,
    }


@dataclass(frozen=True)
class ModuleLayout:
    """Layout descriptor mapping between 2D stacked ``(B_2d, A_2d)`` and native PEFT shapes."""

    kind: str  # "dense_2d", "moe_shared_a", "moe_shared_b"
    a_shape: tuple[int, ...]
    b_shape: tuple[int, ...]
    num_experts: int
    d_out: int
    d_in: int


def inspect_layout(a: np.ndarray, b: np.ndarray) -> ModuleLayout:
    """Infer exact dense or shared-factor 3D MoE layout from ``(lora_A, lora_B)``."""
    if a.ndim == 2 and b.ndim == 2:
        r, d_in = a.shape
        d_out, r2 = b.shape
        if r != r2:
            raise ValueError(f"2D LoRA rank mismatch: A={a.shape}, B={b.shape}")
        return ModuleLayout("dense_2d", a.shape, b.shape, 1, d_out, d_in)
    if a.ndim == 3 and b.ndim == 3:
        ea, ra, d_in = a.shape
        eb, d_out, rb = b.shape
        if ra != rb:
            raise ValueError(f"3D MoE LoRA rank mismatch: A={a.shape}, B={b.shape}")
        if ea == 1 and eb >= 1:
            return ModuleLayout("moe_shared_a", a.shape, b.shape, eb, d_out, d_in)
        if eb == 1 and ea >= 1:
            return ModuleLayout("moe_shared_b", a.shape, b.shape, ea, d_out, d_in)
    raise ValueError(f"Unsupported LoRA factor shapes: A={a.shape}, B={b.shape}")


def factors_to_stacked_2d(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, ModuleLayout]:
    """Convert native ``(A, B)`` into exact stacked 2D ``(B_2d, A_2d)`` with ``DeltaW_stack = scale * B_2d @ A_2d``.

    - ``dense_2d``: ``B_2d (d_out, r)``, ``A_2d (r, d_in)``
    - ``moe_shared_a`` (e.g. w1/w3): ``B_2d (E * d_out, r)``, ``A_2d (r, d_in)``
    - ``moe_shared_b`` (e.g. w2): ``B_2d (d_out, r)``, ``A_2d (r, E * d_in)``

    Preserves exact Frobenius inner products, singular spectra, and Eckart-Young optimal
    low-rank projections across the entire stacked expert tensor!
    """
    lay = inspect_layout(a, b)
    a64 = a.astype(np.float64, copy=False)
    b64 = b.astype(np.float64, copy=False)
    if lay.kind == "dense_2d":
        return b64, a64, lay
    if lay.kind == "moe_shared_a":
        r = a64.shape[1]
        b_2d = b64.reshape(lay.num_experts * lay.d_out, r)
        a_2d = a64[0]
        return b_2d, a_2d, lay
    if lay.kind == "moe_shared_b":
        r = b64.shape[2]
        b_2d = b64[0]
        # A has shape (E, r, d_in) -> transpose to (r, E, d_in) -> reshape (r, E * d_in)
        a_2d = np.transpose(a64, (1, 0, 2)).reshape(r, lay.num_experts * lay.d_in)
        return b_2d, a_2d, lay
    raise AssertionError(f"Unhandled layout {lay.kind}")


def stacked_2d_to_factors(
    b_2d: np.ndarray,
    a_2d: np.ndarray,
    layout: ModuleLayout,
) -> tuple[np.ndarray, np.ndarray]:
    """Invert ``factors_to_stacked_2d`` back to native PEFT float32 ``(lora_A, lora_B)`` shapes."""
    r = int(b_2d.shape[1])
    if int(a_2d.shape[0]) != r:
        raise ValueError(f"Stacked rank mismatch: B_2d={b_2d.shape}, A_2d={a_2d.shape}")
    if layout.kind == "dense_2d":
        return a_2d.astype(np.float32), b_2d.astype(np.float32)
    if layout.kind == "moe_shared_a":
        a_out = a_2d.reshape(1, r, layout.d_in).astype(np.float32)
        b_out = b_2d.reshape(layout.num_experts, layout.d_out, r).astype(np.float32)
        return a_out, b_out
    if layout.kind == "moe_shared_b":
        b_out = b_2d.reshape(1, layout.d_out, r).astype(np.float32)
        a_out = np.transpose(a_2d.reshape(r, layout.num_experts, layout.d_in), (1, 0, 2)).astype(np.float32)
        return a_out, b_out
    raise AssertionError(f"Unhandled layout {layout.kind}")


def _gram_orth_transform(x: np.ndarray, *, tol: float = 1e-12) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(T, R)`` of shape ``(r, k)`` and ``(k, r)`` so ``X @ T`` is orthonormal and ``X ≈ (X @ T) @ R``.

    Uses a tiny ``r x r`` symmetric eigendecomposition of ``G = X^T X`` (``r <= 16``), avoiding
    costly ``(147456, 16)`` Householder QR while remaining exact for full- and rank-deficient inputs.
    """
    x64 = np.asarray(x, dtype=np.float64)
    g = x64.T @ x64
    g = 0.5 * (g + g.T)
    evals, evecs = np.linalg.eigh(g)
    max_ev = float(np.max(evals)) if evals.size else 0.0
    if max_ev <= 1e-24:
        r = int(x64.shape[1])
        return np.zeros((r, 0), dtype=np.float64), np.zeros((0, r), dtype=np.float64)
    keep = evals > (max_ev * tol)
    ev = evals[keep]
    q = evecs[:, keep]
    sq = np.sqrt(ev)
    t_mat = q / sq[None, :]  # (r, k) -> (X @ T)^T (X @ T) = I_k
    r_mat = sq[:, None] * q.T  # (k, r) -> (X @ T) @ R = X
    return t_mat, r_mat


def gram_svd_factors(
    b_2d: np.ndarray,
    a_2d: np.ndarray,
    scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact singular values ``S`` and compact basis transforms ``(C_U, S, C_V)`` in O(m*r^2).

    ``U = B_2d @ C_U`` and ``V = A_2d.T @ C_V`` are orthonormal left/right singular bases of
    ``M = scale * B_2d @ A_2d`` without ever materializing ``(m, r)`` orthogonal matrices!
    """
    b64 = np.asarray(b_2d, dtype=np.float64)
    a64 = np.asarray(a_2d, dtype=np.float64)
    r = int(b64.shape[1])
    if r == 0 or scale == 0.0:
        return (
            np.zeros((r, 0), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
            np.zeros((r, 0), dtype=np.float64),
        )
    tb, rb = _gram_orth_transform(b64)
    ta, ra = _gram_orth_transform(a64.T)
    if rb.shape[0] == 0 or ra.shape[0] == 0:
        return (
            np.zeros((r, 0), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
            np.zeros((r, 0), dtype=np.float64),
        )
    core = float(scale) * (rb @ ra.T)
    uc, s, vtc = np.linalg.svd(core, full_matrices=False)
    cu = tb @ uc  # (r, k)
    cv = ta @ vtc.T  # (r, k)
    return cu, s, cv


def exact_lowrank_svd(
    b_2d: np.ndarray,
    a_2d: np.ndarray,
    scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Gram-based SVD of ``M = scale * B_2d @ A_2d`` without forming ``(m, n)``.

    Returns ``(U, S, Vt)`` with orthonormal columns in ``U (m, k)``, orthonormal rows in
    ``Vt (k, n)``, and descending non-negative singular values ``S (k,)``.
    """
    b64 = np.asarray(b_2d, dtype=np.float64)
    a64 = np.asarray(a_2d, dtype=np.float64)
    cu, s, cv = gram_svd_factors(b64, a64, scale)
    if s.size == 0:
        return (
            np.zeros((b64.shape[0], 0), dtype=np.float64),
            s,
            np.zeros((0, a64.shape[1]), dtype=np.float64),
        )
    u = b64 @ cu
    vt = (a64.T @ cv).T
    return u, s, vt


def principal_angles_from_cross(cross_mat: np.ndarray) -> dict[str, Any]:
    """Compute exact principal angles (degrees) from ``U_1^T U_2`` cross-inner-product matrix."""
    if cross_mat.size == 0:
        return {"mean_deg": 90.0, "min_deg": 90.0, "max_deg": 90.0, "subspace_overlap": 0.0, "angles_deg": []}
    sv = np.linalg.svd(cross_mat, compute_uv=False)
    sv = np.clip(sv, 0.0, 1.0)
    angles = np.degrees(np.arccos(sv))
    k = min(cross_mat.shape[0], cross_mat.shape[1])
    overlap = float(np.sum(sv * sv) / max(1, k))
    return {
        "mean_deg": round(float(np.mean(angles)), 4),
        "min_deg": round(float(np.min(angles)), 4),
        "max_deg": round(float(np.max(angles)), 4),
        "subspace_overlap": round(overlap, 6),
        "angles_deg": [round(float(x), 3) for x in angles[:8]],
    }


def spectrum_metrics(singular_values: np.ndarray, *, eps: float = 1e-12) -> dict[str, Any]:
    """Compute Frobenius norm, spectral norm, effective rank, stable rank, and energy shares."""
    s = np.asarray(singular_values, dtype=np.float64)
    s = s[s > eps]
    if s.size == 0:
        return {
            "frobenius": 0.0,
            "spectral_norm": 0.0,
            "numerical_rank": 0,
            "effective_rank": 0.0,
            "stable_rank": 0.0,
            "top1_energy": 0.0,
            "top2_energy": 0.0,
            "top4_energy": 0.0,
            "singular_values": [],
        }
    s2 = s * s
    tot_e = float(np.sum(s2))
    frob = math.sqrt(tot_e)
    p = s / float(np.sum(s))
    ent = -float(np.sum(p * np.log(np.maximum(p, 1e-30))))
    eff_rank = math.exp(ent)
    stable_rank = tot_e / max(float(s2[0]), 1e-30)
    return {
        "frobenius": round(frob, 6),
        "spectral_norm": round(float(s[0]), 6),
        "numerical_rank": int(s.size),
        "effective_rank": round(eff_rank, 4),
        "stable_rank": round(stable_rank, 4),
        "top1_energy": round(float(s2[0] / tot_e), 6),
        "top2_energy": round(float(np.sum(s2[:2]) / tot_e), 6),
        "top4_energy": round(float(np.sum(s2[:4]) / tot_e), 6),
        "singular_values": [round(float(x), 6) for x in s[:16]],
    }


def per_expert_frobenius_norms(a: np.ndarray, b: np.ndarray, scale: float) -> np.ndarray | None:
    """Compute exact per-expert Frobenius norms ``||DeltaW_e||_F`` for 3D MoE tensors in O(E*d*r)."""
    lay = inspect_layout(a, b)
    if lay.kind == "dense_2d":
        return None
    a64 = a.astype(np.float64, copy=False)
    b64 = b.astype(np.float64, copy=False)
    s2 = float(scale) ** 2
    if lay.kind == "moe_shared_a":
        ga = a64[0] @ a64[0].T  # (r, r)
        # For each expert e: ||B_e A||_F^2 = tr((B_e^T B_e) (A A^T))
        gb = np.einsum("eik,eil->ekl", b64, b64)  # (E, r, r)
        e_sq = s2 * np.einsum("ekl,lk->e", gb, ga)
        return np.sqrt(np.maximum(e_sq, 0.0))
    if lay.kind == "moe_shared_b":
        gb = b64[0].T @ b64[0]  # (r, r)
        ga = np.einsum("ekj,elj->ekl", a64, a64)  # (E, r, r)
        e_sq = s2 * np.einsum("kl,elk->e", gb, ga)
        return np.sqrt(np.maximum(e_sq, 0.0))
    return None


def expert_concentration_stats(norms: np.ndarray | None) -> dict[str, Any] | None:
    """Summarize concentration across MoE experts (entropy, Gini-like top-k energy share)."""
    if norms is None or norms.size == 0:
        return None
    sq = norms * norms
    tot = float(np.sum(sq))
    if tot <= 1e-24:
        return {
            "num_experts": int(norms.size),
            "normalized_entropy": 0.0,
            "top8_energy_share": 0.0,
            "top16_energy_share": 0.0,
            "max_expert_idx": 0,
            "max_expert_norm": 0.0,
            "min_expert_norm": 0.0,
        }
    p = sq / tot
    ent = -float(np.sum(p * np.log(np.maximum(p, 1e-30))))
    norm_ent = ent / max(math.log(float(norms.size)), 1e-12)
    order = np.argsort(sq)[::-1]
    return {
        "num_experts": int(norms.size),
        "normalized_entropy": round(norm_ent, 6),
        "top8_energy_share": round(float(np.sum(sq[order[:8]]) / tot), 6),
        "top16_energy_share": round(float(np.sum(sq[order[:16]]) / tot), 6),
        "max_expert_idx": int(order[0]),
        "max_expert_norm": round(float(norms[order[0]]), 6),
        "min_expert_norm": round(float(norms[order[-1]]), 6),
    }


def principal_angles_deg(u1: np.ndarray, u2: np.ndarray) -> dict[str, Any]:
    """Compute exact principal angles (in degrees) between column spaces of orthonormal ``u1, u2``."""
    if u1.shape[1] == 0 or u2.shape[1] == 0:
        return {"mean_deg": 90.0, "min_deg": 90.0, "max_deg": 90.0, "subspace_overlap": 0.0, "angles_deg": []}
    sv = np.linalg.svd(u1.T @ u2, compute_uv=False)
    sv = np.clip(sv, 0.0, 1.0)
    angles = np.degrees(np.arccos(sv))
    k = min(u1.shape[1], u2.shape[1])
    overlap = float(np.sum(sv * sv) / max(1, k))
    return {
        "mean_deg": round(float(np.mean(angles)), 4),
        "min_deg": round(float(np.min(angles)), 4),
        "max_deg": round(float(np.max(angles)), 4),
        "subspace_overlap": round(overlap, 6),
        "angles_deg": [round(float(x), 3) for x in angles[:8]],
    }


def lowrank_frobenius_inner(
    b1: np.ndarray,
    a1: np.ndarray,
    s1: float,
    b2: np.ndarray,
    a2: np.ndarray,
    s2: float,
) -> float:
    """Exact ``<s1 B1 A1, s2 B2 A2>_F = s1 s2 tr((B1^T B2)(A2 A1^T))`` without dense products."""
    btb = np.asarray(b1, dtype=np.float64).T @ np.asarray(b2, dtype=np.float64)
    aat = np.asarray(a2, dtype=np.float64) @ np.asarray(a1, dtype=np.float64).T
    return float(s1 * s2 * np.sum(btb * aat.T))


def compare_effective_updates(
    a1: np.ndarray,
    b1: np.ndarray,
    s1: float,
    a2: np.ndarray,
    b2: np.ndarray,
    s2: float,
) -> dict[str, Any]:
    """Full gauge-invariant spectral & subspace comparison of ``DeltaW_1`` and ``DeltaW_2``."""
    b1_2d, a1_2d, _ = factors_to_stacked_2d(a1, b1)
    b2_2d, a2_2d, _ = factors_to_stacked_2d(a2, b2)

    cu1, sv1, cv1 = gram_svd_factors(b1_2d, a1_2d, s1)
    cu2, sv2, cv2 = gram_svd_factors(b2_2d, a2_2d, s2)
    m1 = spectrum_metrics(sv1)
    m2 = spectrum_metrics(sv2)

    # Exact difference Delta = DeltaW_2 - DeltaW_1 in rank <= 2r without dense materialization!
    b_diff = np.concatenate([float(s2) * b2_2d, -float(s1) * b1_2d], axis=1)
    a_diff = np.concatenate([a2_2d, a1_2d], axis=0)
    _, sv_diff, _ = gram_svd_factors(b_diff, a_diff, 1.0)
    md = spectrum_metrics(sv_diff)

    b12 = b1_2d.T @ b2_2d
    a12 = a1_2d @ a2_2d.T
    inner = float(s1 * s2 * np.sum(b12 * a12))
    n1 = m1["frobenius"]
    n2 = m2["frobenius"]
    cos = inner / max(n1 * n2, 1e-12) if (n1 > 1e-12 and n2 > 1e-12) else 0.0
    cos = max(-1.0, min(1.0, cos))

    k1 = int(np.sum(sv1 > 1e-10))
    k2 = int(np.sum(sv2 > 1e-10))
    left_pa = principal_angles_from_cross(cu1[:, :k1].T @ b12 @ cu2[:, :k2])
    right_pa = principal_angles_from_cross(cv1[:, :k1].T @ a12 @ cv2[:, :k2])

    return {
        "w1_frobenius": m1["frobenius"],
        "w2_frobenius": m2["frobenius"],
        "delta_frobenius": md["frobenius"],
        "relative_delta": round(md["frobenius"] / max(n1, 1e-12), 6),
        "weight_cosine": round(cos, 6),
        "w1_effective_rank": m1["effective_rank"],
        "w2_effective_rank": m2["effective_rank"],
        "delta_effective_rank": md["effective_rank"],
        "w1_stable_rank": m1["stable_rank"],
        "w2_stable_rank": m2["stable_rank"],
        "delta_stable_rank": md["stable_rank"],
        "w1_top1_energy": m1["top1_energy"],
        "w2_top1_energy": m2["top1_energy"],
        "delta_top1_energy": md["top1_energy"],
        "delta_singular_values": md["singular_values"][:8],
        "left_principal_angles": left_pa,
        "right_principal_angles": right_pa,
    }


def compare_update_directions_three_way(
    a0: np.ndarray,
    b0: np.ndarray,
    s0: float,
    a1: np.ndarray,
    b1: np.ndarray,
    s1: float,
    a2: np.ndarray,
    b2: np.ndarray,
    s2: float,
) -> dict[str, Any]:
    """Compare capability-preserving step ``D_cap = W1 - W0`` vs recovery step ``D_rec = W2 - W1``.

    Negative cosine indicates direct directional cancellation (capability interference);
    small principal angles with negative inner product pinpoint shared conflicting subspaces.
    """
    b0_2d, a0_2d, _ = factors_to_stacked_2d(a0, b0)
    b1_2d, a1_2d, _ = factors_to_stacked_2d(a1, b1)
    b2_2d, a2_2d, _ = factors_to_stacked_2d(a2, b2)

    bc = np.concatenate([float(s1) * b1_2d, -float(s0) * b0_2d], axis=1)
    ac = np.concatenate([a1_2d, a0_2d], axis=0)
    br = np.concatenate([float(s2) * b2_2d, -float(s1) * b1_2d], axis=1)
    ar = np.concatenate([a2_2d, a1_2d], axis=0)

    cuc, svc, cvc = gram_svd_factors(bc, ac, 1.0)
    cur, svr, cvr = gram_svd_factors(br, ar, 1.0)
    nc = float(np.linalg.norm(svc))
    nr = float(np.linalg.norm(svr))
    b_cr = bc.T @ br
    a_cr = ac @ ar.T
    inner = float(np.sum(b_cr * a_cr))
    cos = max(-1.0, min(1.0, inner / max(nc * nr, 1e-12))) if (nc > 1e-12 and nr > 1e-12) else 0.0

    # Top-8 subspace overlap between D_cap and D_rec
    kc = min(8, int(np.sum(svc > 1e-10)))
    kr = min(8, int(np.sum(svr > 1e-10)))
    left_pa = principal_angles_from_cross(cuc[:, :kc].T @ b_cr @ cur[:, :kr])
    right_pa = principal_angles_from_cross(cvc[:, :kc].T @ a_cr @ cvr[:, :kr])

    # Also measure overlap of D_rec with W1 itself (does recovery overwrite W1's existing weights?)
    inner_rec_w1 = lowrank_frobenius_inner(br, ar, 1.0, b1_2d, a1_2d, s1)
    nw1 = math.sqrt(max(0.0, lowrank_frobenius_inner(b1_2d, a1_2d, s1, b1_2d, a1_2d, s1)))
    cos_rec_w1 = max(-1.0, min(1.0, inner_rec_w1 / max(nr * nw1, 1e-12))) if (nr > 1e-12 and nw1 > 1e-12) else 0.0

    return {
        "d_cap_frobenius": round(nc, 6),
        "d_rec_frobenius": round(nr, 6),
        "step_cosine_cap_vs_rec": round(cos, 6),
        "rec_vs_w1_cosine": round(cos_rec_w1, 6),
        "left_principal_angles_cap_vs_rec": left_pa,
        "right_principal_angles_cap_vs_rec": right_pa,
    }


def build_spectral_atlas(
    adapters: dict[str, tuple[Path, Path]],
    *,
    pairs: list[tuple[str, str]],
    triples: list[tuple[str, str, str]] | None = None,
) -> dict[str, Any]:
    """Streamed spectral atlas over multiple PEFT checkpoints (2D attention + 3D MoE experts).

    ``adapters`` maps label -> ``(adapter_model.safetensors, adapter_config.json)``.
    """
    readers: dict[str, SafetensorsReader] = {}
    scales: dict[str, float] = {}
    configs: dict[str, dict[str, Any]] = {}
    for lbl, (st_path, cfg_path) in adapters.items():
        readers[lbl] = SafetensorsReader(st_path)
        cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        configs[lbl] = {"r": int(cfg.get("r", 8)), "lora_alpha": float(cfg.get("lora_alpha", 32))}
        scales[lbl] = lora_scale_from_config(cfg)

    common_prefixes = sorted(set.intersection(*(set(rd.module_prefixes()) for rd in readers.values())))
    if not common_prefixes:
        raise ValueError("No common LoRA module prefixes found across adapters")

    # 1. Per-adapter standalone spectrum & MoE expert concentration (streamed).
    adapter_stats: dict[str, Any] = {}
    for lbl, rd in readers.items():
        sc = scales[lbl]
        mod_rows: list[dict[str, Any]] = []
        for pref in common_prefixes:
            a = rd.read_tensor(f"{pref}.lora_A.weight")
            b = rd.read_tensor(f"{pref}.lora_B.weight")
            b_2d, a_2d, _ = factors_to_stacked_2d(a, b)
            _, sv, _ = gram_svd_factors(b_2d, a_2d, sc)
            sm = spectrum_metrics(sv)
            exp_norms = per_expert_frobenius_norms(a, b, sc)
            mod_rows.append(
                {
                    **parse_module_meta(pref),
                    "frobenius": sm["frobenius"],
                    "spectral_norm": sm["spectral_norm"],
                    "effective_rank": sm["effective_rank"],
                    "stable_rank": sm["stable_rank"],
                    "top1_energy": sm["top1_energy"],
                    "top2_energy": sm["top2_energy"],
                    "top4_energy": sm["top4_energy"],
                    "expert_concentration": expert_concentration_stats(exp_norms),
                }
            )
        adapter_stats[lbl] = _summarize_single_adapter_rows(lbl, configs[lbl], mod_rows)

    # 2. Pairwise gauge-invariant spectral & principal-angle comparisons.
    pair_reports: dict[str, Any] = {}
    for lbl1, lbl2 in pairs:
        rd1, rd2 = readers[lbl1], readers[lbl2]
        s1, s2 = scales[lbl1], scales[lbl2]
        rows: list[dict[str, Any]] = []
        for pref in common_prefixes:
            a1 = rd1.read_tensor(f"{pref}.lora_A.weight")
            b1 = rd1.read_tensor(f"{pref}.lora_B.weight")
            a2 = rd2.read_tensor(f"{pref}.lora_A.weight")
            b2 = rd2.read_tensor(f"{pref}.lora_B.weight")
            comp = compare_effective_updates(a1, b1, s1, a2, b2, s2)
            rows.append({**parse_module_meta(pref), **comp})
        pair_reports[f"{lbl1}__vs__{lbl2}"] = _summarize_pair_rows(lbl1, lbl2, rows)

    # 3. Three-way capability-preserving vs recovery-specializing alignment.
    triple_reports: dict[str, Any] = {}
    for lbl0, lbl1, lbl2 in triples or []:
        rd0, rd1, rd2 = readers[lbl0], readers[lbl1], readers[lbl2]
        s0, s1, s2 = scales[lbl0], scales[lbl1], scales[lbl2]
        trows: list[dict[str, Any]] = []
        for pref in common_prefixes:
            a0 = rd0.read_tensor(f"{pref}.lora_A.weight")
            b0 = rd0.read_tensor(f"{pref}.lora_B.weight")
            a1 = rd1.read_tensor(f"{pref}.lora_A.weight")
            b1 = rd1.read_tensor(f"{pref}.lora_B.weight")
            a2 = rd2.read_tensor(f"{pref}.lora_A.weight")
            b2 = rd2.read_tensor(f"{pref}.lora_B.weight")
            res = compare_update_directions_three_way(a0, b0, s0, a1, b1, s1, a2, b2, s2)
            trows.append({**parse_module_meta(pref), **res})
        triple_reports[f"{lbl0}__to__{lbl1}__to__{lbl2}"] = _summarize_triple_rows(lbl0, lbl1, lbl2, trows)

    return {
        "schema": "bpd-spectral-lora-atlas-v1",
        "epistemic_scope": "gauge_invariant_effective_weight_updates_no_internal_activation_hooks",
        "matched_modules": len(common_prefixes),
        "adapters": adapter_stats,
        "pairwise": pair_reports,
        "three_way_interference": triple_reports,
    }


def _summarize_single_adapter_rows(lbl: str, cfg: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_group: dict[str, list[dict[str, Any]]] = {}
    by_proj: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_group.setdefault(r["group"], []).append(r)
        by_proj.setdefault(r["proj"], []).append(r)
    moe_ent = [r["expert_concentration"]["normalized_entropy"] for r in rows if r.get("expert_concentration")]
    moe_top16 = [r["expert_concentration"]["top16_energy_share"] for r in rows if r.get("expert_concentration")]
    return {
        "label": lbl,
        "config": cfg,
        "global_frobenius_l2": round(math.sqrt(sum(r["frobenius"] ** 2 for r in rows)), 6),
        "mean_effective_rank": round(sum(r["effective_rank"] for r in rows) / len(rows), 4),
        "mean_stable_rank": round(sum(r["stable_rank"] for r in rows) / len(rows), 4),
        "mean_top1_energy": round(sum(r["top1_energy"] for r in rows) / len(rows), 6),
        "mean_top4_energy": round(sum(r["top4_energy"] for r in rows) / len(rows), 6),
        "moe_mean_expert_entropy": round(sum(moe_ent) / len(moe_ent), 6) if moe_ent else None,
        "moe_mean_top16_energy_share": round(sum(moe_top16) / len(moe_top16), 6) if moe_top16 else None,
        "by_group": {
            g: {
                "modules": len(sub),
                "total_frobenius_l2": round(math.sqrt(sum(x["frobenius"] ** 2 for x in sub)), 6),
                "mean_effective_rank": round(sum(x["effective_rank"] for x in sub) / len(sub), 4),
                "mean_stable_rank": round(sum(x["stable_rank"] for x in sub) / len(sub), 4),
            }
            for g, sub in sorted(by_group.items())
        },
        "by_projection": {
            p: {
                "modules": len(sub),
                "total_frobenius_l2": round(math.sqrt(sum(x["frobenius"] ** 2 for x in sub)), 6),
                "mean_effective_rank": round(sum(x["effective_rank"] for x in sub) / len(sub), 4),
                "mean_top1_energy": round(sum(x["top1_energy"] for x in sub) / len(sub), 6),
            }
            for p, sub in sorted(by_proj.items())
        },
    }


def _summarize_pair_rows(lbl1: str, lbl2: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_layer: dict[int, list[dict[str, Any]]] = {}
    by_group: dict[str, list[dict[str, Any]]] = {}
    by_proj: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_layer.setdefault(r["layer"], []).append(r)
        by_group.setdefault(r["group"], []).append(r)
        by_proj.setdefault(r["proj"], []).append(r)

    max_ly = max(by_layer)
    t1 = max_ly // 3
    t2 = (2 * max_ly) // 3
    bands: dict[str, Any] = {}
    for bname, fn in (
        ("early_layers", lambda ly: ly <= t1),
        ("middle_layers", lambda ly: t1 < ly <= t2),
        ("late_layers", lambda ly: ly > t2),
    ):
        sub = [r for r in rows if fn(r["layer"])]
        if sub:
            bands[bname] = {
                "layers": sorted({r["layer"] for r in sub}),
                "delta_frobenius_l2": round(math.sqrt(sum(r["delta_frobenius"] ** 2 for r in sub)), 6),
                "mean_delta_frobenius": round(sum(r["delta_frobenius"] for r in sub) / len(sub), 6),
                "mean_cosine": round(sum(r["weight_cosine"] for r in sub) / len(sub), 6),
                "mean_left_angle_deg": round(
                    sum(r["left_principal_angles"]["mean_deg"] for r in sub) / len(sub), 3
                ),
                "mean_right_angle_deg": round(
                    sum(r["right_principal_angles"]["mean_deg"] for r in sub) / len(sub), 3
                ),
                "mean_delta_effective_rank": round(sum(r["delta_effective_rank"] for r in sub) / len(sub), 4),
            }

    tot_d = math.sqrt(sum(r["delta_frobenius"] ** 2 for r in rows))
    tot_w1 = math.sqrt(sum(r["w1_frobenius"] ** 2 for r in rows))
    layer_summary = {
        str(ly): {
            "delta_frobenius_l2": round(math.sqrt(sum(r["delta_frobenius"] ** 2 for r in sub)), 6),
            "mean_cosine": round(sum(r["weight_cosine"] for r in sub) / len(sub), 6),
            "mean_left_angle_deg": round(sum(r["left_principal_angles"]["mean_deg"] for r in sub) / len(sub), 3),
            "mean_right_angle_deg": round(sum(r["right_principal_angles"]["mean_deg"] for r in sub) / len(sub), 3),
            "mean_delta_eff_rank": round(sum(r["delta_effective_rank"] for r in sub) / len(sub), 4),
        }
        for ly, sub in sorted(by_layer.items())
    }
    return {
        "base_label": lbl1,
        "cand_label": lbl2,
        "global_delta_frobenius_l2": round(tot_d, 6),
        "global_relative_delta": round(tot_d / max(tot_w1, 1e-12), 6),
        "global_mean_cosine": round(sum(r["weight_cosine"] for r in rows) / len(rows), 6),
        "global_mean_left_angle_deg": round(
            sum(r["left_principal_angles"]["mean_deg"] for r in rows) / len(rows), 3
        ),
        "global_mean_right_angle_deg": round(
            sum(r["right_principal_angles"]["mean_deg"] for r in rows) / len(rows), 3
        ),
        "global_mean_delta_effective_rank": round(sum(r["delta_effective_rank"] for r in rows) / len(rows), 4),
        "depth_thirds": bands,
        "by_group": {
            g: {
                "delta_frobenius_l2": round(math.sqrt(sum(r["delta_frobenius"] ** 2 for r in sub)), 6),
                "mean_cosine": round(sum(r["weight_cosine"] for r in sub) / len(sub), 6),
                "mean_left_angle_deg": round(
                    sum(r["left_principal_angles"]["mean_deg"] for r in sub) / len(sub), 3
                ),
                "mean_right_angle_deg": round(
                    sum(r["right_principal_angles"]["mean_deg"] for r in sub) / len(sub), 3
                ),
            }
            for g, sub in sorted(by_group.items())
        },
        "by_projection": {
            p: {
                "delta_frobenius_l2": round(math.sqrt(sum(r["delta_frobenius"] ** 2 for r in sub)), 6),
                "mean_cosine": round(sum(r["weight_cosine"] for r in sub) / len(sub), 6),
                "mean_left_angle_deg": round(
                    sum(r["left_principal_angles"]["mean_deg"] for r in sub) / len(sub), 3
                ),
                "mean_right_angle_deg": round(
                    sum(r["right_principal_angles"]["mean_deg"] for r in sub) / len(sub), 3
                ),
            }
            for p, sub in sorted(by_proj.items())
        },
        "by_layer": layer_summary,
        "top_10_shifted_modules": [
            {
                "prefix": r["prefix"],
                "layer": r["layer"],
                "group": r["group"],
                "proj": r["proj"],
                "delta_frobenius": r["delta_frobenius"],
                "weight_cosine": r["weight_cosine"],
                "left_angle_deg": r["left_principal_angles"]["mean_deg"],
                "delta_effective_rank": r["delta_effective_rank"],
            }
            for r in sorted(rows, key=lambda x: x["delta_frobenius"], reverse=True)[:10]
        ],
    }


def _summarize_triple_rows(lbl0: str, lbl1: str, lbl2: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_layer: dict[int, list[dict[str, Any]]] = {}
    by_group: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_layer.setdefault(r["layer"], []).append(r)
        by_group.setdefault(r["group"], []).append(r)
    max_ly = max(by_layer)
    t1, t2 = max_ly // 3, (2 * max_ly) // 3
    bands: dict[str, Any] = {}
    for bname, fn in (
        ("early_layers", lambda ly: ly <= t1),
        ("middle_layers", lambda ly: t1 < ly <= t2),
        ("late_layers", lambda ly: ly > t2),
    ):
        sub = [r for r in rows if fn(r["layer"])]
        if sub:
            bands[bname] = {
                "mean_step_cosine": round(sum(r["step_cosine_cap_vs_rec"] for r in sub) / len(sub), 6),
                "frac_negative_step_cosine": round(
                    sum(1 for r in sub if r["step_cosine_cap_vs_rec"] < 0) / len(sub), 4
                ),
                "mean_rec_vs_w1_cosine": round(sum(r["rec_vs_w1_cosine"] for r in sub) / len(sub), 6),
                "mean_left_angle_deg": round(
                    sum(r["left_principal_angles_cap_vs_rec"]["mean_deg"] for r in sub) / len(sub), 3
                ),
            }
    return {
        "anchor_0": lbl0,
        "intermediate_1": lbl1,
        "final_2": lbl2,
        "global_mean_step_cosine": round(sum(r["step_cosine_cap_vs_rec"] for r in rows) / len(rows), 6),
        "global_frac_negative_step_cosine": round(
            sum(1 for r in rows if r["step_cosine_cap_vs_rec"] < 0) / len(rows), 4
        ),
        "global_mean_rec_vs_w1_cosine": round(sum(r["rec_vs_w1_cosine"] for r in rows) / len(rows), 6),
        "depth_thirds": bands,
        "by_group": {
            g: {
                "mean_step_cosine": round(sum(r["step_cosine_cap_vs_rec"] for r in sub) / len(sub), 6),
                "frac_negative_step_cosine": round(
                    sum(1 for r in sub if r["step_cosine_cap_vs_rec"] < 0) / len(sub), 4
                ),
                "mean_rec_vs_w1_cosine": round(sum(r["rec_vs_w1_cosine"] for r in sub) / len(sub), 6),
            }
            for g, sub in sorted(by_group.items())
        },
        "most_conflicting_modules": [
            {
                "prefix": r["prefix"],
                "layer": r["layer"],
                "group": r["group"],
                "proj": r["proj"],
                "step_cosine_cap_vs_rec": r["step_cosine_cap_vs_rec"],
                "rec_vs_w1_cosine": r["rec_vs_w1_cosine"],
                "d_rec_frobenius": r["d_rec_frobenius"],
            }
            for r in sorted(rows, key=lambda x: x["step_cosine_cap_vs_rec"])[:12]
        ],
    }


# ---------------------------------------------------------------------------
# Causal Adapter Surgery, Exact Rank-2r Composition & Eckart-Young Compression
# ---------------------------------------------------------------------------


def refactorize_lowrank(
    b_2d: np.ndarray,
    a_2d: np.ndarray,
    in_scale: float,
    *,
    out_rank: int,
    out_scale: float,
    drop_top_k: int = 0,
    keep_top_k: int | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Exact Eckart-Young refactorization of ``in_scale * B_2d @ A_2d`` into rank ``out_rank``.

    Returns ``(B_out, A_out, fidelity_stats)`` such that ``out_scale * B_out @ A_out`` is
    the exact optimal low-rank representation (zero error whenever kept rank <= ``out_rank``).
    """
    u, s, vt = exact_lowrank_svd(b_2d, a_2d, in_scale)
    tot_sq = float(np.sum(s * s))
    n_sv = int(s.size)

    idx = list(range(n_sv))
    if drop_top_k > 0:
        idx = idx[drop_top_k:]
    if keep_top_k is not None:
        idx = idx[:keep_top_k]
    kept = idx[:out_rank]

    m, n = int(b_2d.shape[0]), int(a_2d.shape[1])
    b_out = np.zeros((m, out_rank), dtype=np.float64)
    a_out = np.zeros((out_rank, n), dtype=np.float64)
    if kept and out_scale > 0.0:
        sk = s[kept] / float(out_scale)
        sq = np.sqrt(np.maximum(sk, 0.0))
        k_eff = len(kept)
        b_out[:, :k_eff] = u[:, kept] * sq[None, :]
        a_out[:k_eff, :] = sq[:, None] * vt[kept, :]
        kept_sq = float(np.sum(s[kept] ** 2))
    else:
        kept_sq = 0.0

    # Relative truncation error against the TARGET (post-drop_top_k) matrix vs pre-drop full matrix
    target_idx = idx
    target_sq = float(np.sum(s[target_idx] ** 2)) if target_idx else 0.0
    trunc_err_sq = max(0.0, target_sq - kept_sq)
    rel_refactor_err = math.sqrt(trunc_err_sq / max(target_sq, 1e-24)) if target_sq > 1e-24 else 0.0
    captured_of_full = kept_sq / max(tot_sq, 1e-24) if tot_sq > 1e-24 else 1.0
    return (
        b_out,
        a_out,
        {
            "target_frobenius_sq": target_sq,
            "trunc_err_frobenius_sq": trunc_err_sq,
            "relative_refactor_error": rel_refactor_err,
            "captured_energy_of_full": captured_of_full,
        },
    )


def _orthogonal_random_lowrank_like(
    b_ref: np.ndarray,
    a_ref: np.ndarray,
    ref_scale: float,
    target_frob: float,
    *,
    rank: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a low-rank perturbation with exact Frobenius norm ``target_frob`` orthogonal to ``(b_ref, a_ref)``."""
    m, n = int(b_ref.shape[0]), int(a_ref.shape[1])
    if target_frob <= 1e-12 or rank <= 0:
        return np.zeros((m, rank), dtype=np.float64), np.zeros((rank, n), dtype=np.float64)
    qb, _ = np.linalg.qr(b_ref.astype(np.float64), mode="reduced")
    qa, _ = np.linalg.qr(a_ref.astype(np.float64).T, mode="reduced")

    rb_raw = rng.standard_normal((m, rank))
    rb_raw = rb_raw - qb @ (qb.T @ rb_raw)
    ub, _ = np.linalg.qr(rb_raw, mode="reduced")

    ra_raw = rng.standard_normal((n, rank))
    ra_raw = ra_raw - qa @ (qa.T @ ra_raw)
    va, _ = np.linalg.qr(ra_raw, mode="reduced")

    # Equal singular values sigma = target_frob / sqrt(rank) -> exact Frobenius norm == target_frob!
    sv = target_frob / math.sqrt(float(rank))
    sq = math.sqrt(sv)
    return ub * sq, (va.T) * sq


def synthesize_intervened_adapter(
    *,
    v4_safetensors: Path,
    v4_config: Path,
    v42_safetensors: Path,
    v42_config: Path,
    out_dir: Path,
    intervention: dict[str, Any],
    out_rank: int = 8,
    out_alpha: float | None = None,
) -> dict[str, Any]:
    """Synthesize a causally intervened PEFT adapter (streamed) with exact fidelity certificate.

    Supported ``intervention["kind"]`` values:
    - ``global_interp``: ``(1 - lam) * W_v4 + lam * W_v42`` (exact in ``out_rank=16`` or compressed ``out_rank=8``)
    - ``layer_band_restore``: restore ``W_v4`` on ``layers`` (list[int]), keep ``W_v42`` elsewhere
    - ``component_restore``: restore ``W_v4`` on ``group`` (``"attn"`` or ``"moe_experts"``), keep ``W_v42`` elsewhere
    - ``delta_singular_removal``: ``W_v4 + drop_top_k(W_v42 - W_v4, k)`` or ``keep_top_k``
    - ``orthogonal_projection_protect``: ``W_v4 + P_perp(W_v4) @ (W_v42 - W_v4)`` (projects recovery update off W_v4's top-k row/col subspace!)
    - ``norm_matched_random_control``: ``W_v42 + delta_rand`` where ``||delta_rand||_F == ||W_v4 - W_v42||_F * scale_frac`` on selected layers/modules
    - ``rank_compress``: exact Eckart-Young rank-``keep_rank`` compression of ``W_v42`` (or ``W_v4`` if ``source="v4"``)
    """
    rd1 = SafetensorsReader(v4_safetensors)
    rd2 = SafetensorsReader(v42_safetensors)
    cfg1 = json.loads(Path(v4_config).read_text(encoding="utf-8"))
    cfg2 = json.loads(Path(v42_config).read_text(encoding="utf-8"))
    s1 = lora_scale_from_config(cfg1)
    s2 = lora_scale_from_config(cfg2)

    out_cfg = dict(cfg2)
    out_cfg["r"] = int(out_rank)
    if out_alpha is not None:
        out_cfg["lora_alpha"] = int(out_alpha) if float(out_alpha).is_integer() else float(out_alpha)
    out_scale = lora_scale_from_config(out_cfg)

    kind = str(intervention["kind"])
    seed = int(intervention.get("seed", 20261215))
    rng = np.random.default_rng(seed)

    common = sorted(set(rd1.module_prefixes()) & set(rd2.module_prefixes()))
    common_set = set(common)
    out_tensors: dict[str, np.ndarray] = {}

    # Detect Inkling-style fused SwiGLU (w1, w3) pairs sharing bit-identical lora_A across all experts!
    # Refactoring (w1, w3) jointly preserves w1.lora_A == w3.lora_A bit-for-bit, which Tinker validates on load.
    work_units: list[tuple[str, str | None]] = []
    skip_prefixes: set[str] = set()
    for pref in common:
        if pref in skip_prefixes:
            continue
        if pref.endswith(".mlp.experts.w1"):
            peer = pref[: -len("w1")] + "w3"
            if peer in common_set:
                work_units.append((pref, peer))
                skip_prefixes.add(peer)
                continue
        work_units.append((pref, None))

    sum_target_sq = 0.0
    sum_err_sq = 0.0
    sum_delta_from_v42_sq = 0.0
    sum_v42_sq = 0.0
    max_mod_rel_err = 0.0
    touched_modules = 0

    for pref, peer in work_units:
        meta = parse_module_meta(pref)
        a1 = rd1.read_tensor(f"{pref}.lora_A.weight")
        b1 = rd1.read_tensor(f"{pref}.lora_B.weight")
        a2 = rd2.read_tensor(f"{pref}.lora_A.weight")
        b2 = rd2.read_tensor(f"{pref}.lora_B.weight")
        b1_2d, a1_2d, lay = factors_to_stacked_2d(a1, b1)
        b2_2d, a2_2d, _ = factors_to_stacked_2d(a2, b2)
        split_rows = int(b1_2d.shape[0])
        if peer is not None:
            b1_p = rd1.read_tensor(f"{peer}.lora_B.weight")
            b2_p = rd2.read_tensor(f"{peer}.lora_B.weight")
            a1_p = rd1.read_tensor(f"{peer}.lora_A.weight")
            a2_p = rd2.read_tensor(f"{peer}.lora_A.weight")
            b1p_2d, _, lay_p = factors_to_stacked_2d(a1_p, b1_p)
            b2p_2d, _, _ = factors_to_stacked_2d(a2_p, b2_p)
            b1_2d = np.concatenate([b1_2d, b1p_2d], axis=0)
            b2_2d = np.concatenate([b2_2d, b2p_2d], axis=0)
        else:
            lay_p = None

        n_unit_mods = 2 if peer is not None else 1
        w2_sq = max(0.0, lowrank_frobenius_inner(b2_2d, a2_2d, s2, b2_2d, a2_2d, s2))
        sum_v42_sq += w2_sq

        if kind == "global_interp":
            lam = float(intervention["lam"])
            b_comb = np.concatenate([(1.0 - lam) * s1 * b1_2d, lam * s2 * b2_2d], axis=1)
            a_comb = np.concatenate([a1_2d, a2_2d], axis=0)
            if out_rank == b_comb.shape[1]:
                fac = 1.0 / math.sqrt(out_scale)
                b_out = b_comb * fac
                a_out = a_comb * fac
                fid = {
                    "target_frobenius_sq": max(0.0, lowrank_frobenius_inner(b_comb, a_comb, 1.0, b_comb, a_comb, 1.0)),
                    "trunc_err_frobenius_sq": 0.0,
                    "relative_refactor_error": 0.0,
                }
            else:
                b_out, a_out, fid = refactorize_lowrank(b_comb, a_comb, 1.0, out_rank=out_rank, out_scale=out_scale)
            touched_modules += n_unit_mods

        elif kind == "layer_band_restore":
            target_layers = {int(x) for x in intervention["layers"]}
            lam_restore = float(intervention.get("lam_restore", 1.0))
            if meta["layer"] in target_layers:
                touched_modules += n_unit_mods
                if abs(lam_restore - 1.0) < 1e-12 and out_rank == b1_2d.shape[1] and abs(out_scale - s1) < 1e-12:
                    b_out, a_out = b1_2d, a1_2d
                    fid = {"target_frobenius_sq": 1.0, "trunc_err_frobenius_sq": 0.0, "relative_refactor_error": 0.0}
                elif abs(lam_restore - 1.0) < 1e-12:
                    b_out, a_out, fid = refactorize_lowrank(b1_2d, a1_2d, s1, out_rank=out_rank, out_scale=out_scale)
                else:
                    b_comb = np.concatenate([lam_restore * s1 * b1_2d, (1.0 - lam_restore) * s2 * b2_2d], axis=1)
                    a_comb = np.concatenate([a1_2d, a2_2d], axis=0)
                    b_out, a_out, fid = refactorize_lowrank(b_comb, a_comb, 1.0, out_rank=out_rank, out_scale=out_scale)
            elif out_rank == b2_2d.shape[1] and abs(out_scale - s2) < 1e-12:
                b_out, a_out = b2_2d, a2_2d
                fid = {"target_frobenius_sq": w2_sq, "trunc_err_frobenius_sq": 0.0, "relative_refactor_error": 0.0}
            else:
                b_out, a_out, fid = refactorize_lowrank(b2_2d, a2_2d, s2, out_rank=out_rank, out_scale=out_scale)

        elif kind == "component_restore":
            target_group = str(intervention["group"])
            if meta["group"] == target_group:
                touched_modules += n_unit_mods
                if out_rank == b1_2d.shape[1] and abs(out_scale - s1) < 1e-12:
                    b_out, a_out = b1_2d, a1_2d
                    fid = {"target_frobenius_sq": 1.0, "trunc_err_frobenius_sq": 0.0, "relative_refactor_error": 0.0}
                else:
                    b_out, a_out, fid = refactorize_lowrank(b1_2d, a1_2d, s1, out_rank=out_rank, out_scale=out_scale)
            elif out_rank == b2_2d.shape[1] and abs(out_scale - s2) < 1e-12:
                b_out, a_out = b2_2d, a2_2d
                fid = {"target_frobenius_sq": w2_sq, "trunc_err_frobenius_sq": 0.0, "relative_refactor_error": 0.0}
            else:
                b_out, a_out, fid = refactorize_lowrank(b2_2d, a2_2d, s2, out_rank=out_rank, out_scale=out_scale)

        elif kind == "delta_singular_removal":
            drop_k = int(intervention.get("drop_top_k", 0))
            keep_k = intervention.get("keep_top_k")
            layers_filter = (
                {int(x) for x in intervention["layers"]} if intervention.get("layers") is not None else None
            )
            if layers_filter is None or meta["layer"] in layers_filter:
                touched_modules += n_unit_mods
                b_delta = np.concatenate([s2 * b2_2d, -s1 * b1_2d], axis=1)
                a_delta = np.concatenate([a2_2d, a1_2d], axis=0)
                u_d, sv_d, vt_d = exact_lowrank_svd(b_delta, a_delta, 1.0)
                idx = list(range(len(sv_d)))
                if drop_k > 0:
                    idx = idx[drop_k:]
                if keep_k is not None:
                    idx = idx[: int(keep_k)]
                if idx:
                    sq = np.sqrt(np.maximum(sv_d[idx], 0.0))
                    b_kept = u_d[:, idx] * sq[None, :]
                    a_kept = sq[:, None] * vt_d[idx, :]
                    b_comb = np.concatenate([s1 * b1_2d, b_kept], axis=1)
                    a_comb = np.concatenate([a1_2d, a_kept], axis=0)
                else:
                    b_comb = s1 * b1_2d
                    a_comb = a1_2d
                b_out, a_out, fid = refactorize_lowrank(b_comb, a_comb, 1.0, out_rank=out_rank, out_scale=out_scale)
            else:
                b_out, a_out, fid = refactorize_lowrank(b2_2d, a2_2d, s2, out_rank=out_rank, out_scale=out_scale)

        elif kind == "orthogonal_projection_protect":
            protect_k = int(intervention.get("protect_top_k", 4))
            layers_filter = (
                {int(x) for x in intervention["layers"]} if intervention.get("layers") is not None else None
            )
            if layers_filter is None or meta["layer"] in layers_filter:
                touched_modules += n_unit_mods
                u1, sv1, vt1 = exact_lowrank_svd(b1_2d, a1_2d, s1)
                kp = min(protect_k, int(np.sum(sv1 > 1e-10)))
                u1p = u1[:, :kp]
                v1p = vt1[:kp, :].T
                b_delta = np.concatenate([s2 * b2_2d, -s1 * b1_2d], axis=1)
                a_delta = np.concatenate([a2_2d, a1_2d], axis=0)
                b_proj = b_delta - u1p @ (u1p.T @ b_delta)
                a_proj = a_delta - (a_delta @ v1p) @ v1p.T
                b_comb = np.concatenate([s1 * b1_2d, b_proj], axis=1)
                a_comb = np.concatenate([a1_2d, a_proj], axis=0)
                b_out, a_out, fid = refactorize_lowrank(b_comb, a_comb, 1.0, out_rank=out_rank, out_scale=out_scale)
            else:
                b_out, a_out, fid = refactorize_lowrank(b2_2d, a2_2d, s2, out_rank=out_rank, out_scale=out_scale)

        elif kind == "norm_matched_random_control":
            layers_filter = (
                {int(x) for x in intervention["layers"]} if intervention.get("layers") is not None else None
            )
            scale_frac = float(intervention.get("scale_frac", 1.0))
            if layers_filter is None or meta["layer"] in layers_filter:
                touched_modules += n_unit_mods
                b_diff = np.concatenate([s2 * b2_2d, -s1 * b1_2d], axis=1)
                a_diff = np.concatenate([a2_2d, a1_2d], axis=0)
                ref_frob = math.sqrt(max(0.0, lowrank_frobenius_inner(b_diff, a_diff, 1.0, b_diff, a_diff, 1.0)))
                rand_r = min(8, out_rank)
                b_rnd, a_rnd = _orthogonal_random_lowrank_like(
                    b2_2d, a2_2d, s2, ref_frob * scale_frac, rank=rand_r, rng=rng
                )
                b_comb = np.concatenate([s2 * b2_2d, b_rnd], axis=1)
                a_comb = np.concatenate([a2_2d, a_rnd], axis=0)
                b_out, a_out, fid = refactorize_lowrank(b_comb, a_comb, 1.0, out_rank=out_rank, out_scale=out_scale)
            else:
                b_out, a_out, fid = refactorize_lowrank(b2_2d, a2_2d, s2, out_rank=out_rank, out_scale=out_scale)

        elif kind == "rank_compress":
            keep_rank = int(intervention["keep_rank"])
            src = str(intervention.get("source", "v42"))
            b_src, a_src, s_src = (b1_2d, a1_2d, s1) if src == "v4" else (b2_2d, a2_2d, s2)
            touched_modules += n_unit_mods
            b_out, a_out, fid = refactorize_lowrank(
                b_src, a_src, s_src, out_rank=out_rank, out_scale=out_scale, keep_top_k=keep_rank
            )

        elif kind == "factor_interp":
            # Rotation-free monomial-preserving factor interpolation: preserves rank-slot coordinates!
            lam = float(intervention["lam"])
            touched_modules += n_unit_mods
            b_out = (1.0 - lam) * b1_2d + lam * b2_2d
            a_out = (1.0 - lam) * a1_2d + lam * a2_2d
            # Exact error against linear effective update (1-lam)*W1 + lam*W2
            b_tgt = np.concatenate([(1.0 - lam) * s1 * b1_2d, lam * s2 * b2_2d], axis=1)
            a_tgt = np.concatenate([a1_2d, a2_2d], axis=0)
            b_err = np.concatenate([out_scale * b_out, -b_tgt], axis=1)
            a_err = np.concatenate([a_out, a_tgt], axis=0)
            tgt_sq = max(0.0, lowrank_frobenius_inner(b_tgt, a_tgt, 1.0, b_tgt, a_tgt, 1.0))
            err_sq = max(0.0, lowrank_frobenius_inner(b_err, a_err, 1.0, b_err, a_err, 1.0))
            fid = {
                "target_frobenius_sq": tgt_sq,
                "trunc_err_frobenius_sq": err_sq,
                "relative_refactor_error": math.sqrt(err_sq / max(tgt_sq, 1e-24)) if tgt_sq > 1e-24 else 0.0,
            }

        elif kind == "slot_drop_top_k":
            # Monomial-preserving rank-slot ablation: restore the top-k highest-delta rank slots to v4_sft!
            drop_k = int(intervention.get("drop_top_k", 1))
            touched_modules += n_unit_mods
            slot_energies = []
            for k_idx in range(b2_2d.shape[1]):
                db_k = s2 * b2_2d[:, k_idx : k_idx + 1]
                da_k = a2_2d[k_idx : k_idx + 1, :]
                b1_k = s1 * b1_2d[:, k_idx : k_idx + 1]
                a1_k = a1_2d[k_idx : k_idx + 1, :]
                bd = np.concatenate([db_k, -b1_k], axis=1)
                ad = np.concatenate([da_k, a1_k], axis=0)
                slot_energies.append((max(0.0, lowrank_frobenius_inner(bd, ad, 1.0, bd, ad, 1.0)), k_idx))
            slot_energies.sort(reverse=True)
            restore_slots = {idx for _, idx in slot_energies[:drop_k]}
            b_out = b2_2d.copy()
            a_out = a2_2d.copy()
            for idx in restore_slots:
                b_out[:, idx] = b1_2d[:, idx]
                a_out[idx, :] = a1_2d[idx, :]
            fid = {"target_frobenius_sq": w2_sq, "trunc_err_frobenius_sq": 0.0, "relative_refactor_error": 0.0}

        elif kind == "slot_orth_protect":
            # Monomial-preserving output-space protection: per rank slot k, project (B2_k - B1_k) orthogonal to B1_k!
            touched_modules += n_unit_mods
            b_out = b1_2d.copy()
            a_out = a2_2d.copy()
            for k_idx in range(b2_2d.shape[1]):
                u_base = b1_2d[:, k_idx]
                n_base = float(np.linalg.norm(u_base))
                db = b2_2d[:, k_idx] - u_base
                if n_base > 1e-12:
                    u_hat = u_base / n_base
                    db = db - float(np.dot(db, u_hat)) * u_hat
                b_out[:, k_idx] = u_base + db
            fid = {"target_frobenius_sq": w2_sq, "trunc_err_frobenius_sq": 0.0, "relative_refactor_error": 0.0}

        elif kind == "slot_random_orth_ctrl":
            # Monomial-preserving norm-matched orthogonal random control in output space (zero rank mixing!).
            layers_filter = (
                {int(x) for x in intervention["layers"]} if intervention.get("layers") is not None else None
            )
            if layers_filter is None or meta["layer"] in layers_filter:
                touched_modules += n_unit_mods
                b_out = b2_2d.copy()
                a_out = a2_2d.copy()
                for k_idx in range(b2_2d.shape[1]):
                    # Match exact per-slot delta norm ||B1_k - B2_k||_2 in a random orthogonal direction!
                    ref_col_norm = float(np.linalg.norm(b1_2d[:, k_idx] - b2_2d[:, k_idx]))
                    if ref_col_norm > 1e-12:
                        rvec = rng.standard_normal(b2_2d.shape[0])
                        b2_col = b2_2d[:, k_idx]
                        n2c = float(np.linalg.norm(b2_col))
                        if n2c > 1e-12:
                            u2c = b2_col / n2c
                            rvec = rvec - float(np.dot(rvec, u2c)) * u2c
                        rvec = rvec * (ref_col_norm / max(float(np.linalg.norm(rvec)), 1e-12))
                        b_out[:, k_idx] = b2_col + rvec
                fid = {"target_frobenius_sq": w2_sq, "trunc_err_frobenius_sq": 0.0, "relative_refactor_error": 0.0}
            else:
                b_out, a_out = b2_2d, a2_2d
                fid = {"target_frobenius_sq": w2_sq, "trunc_err_frobenius_sq": 0.0, "relative_refactor_error": 0.0}

        elif kind == "slot_rank_prune":
            # Monomial-preserving rank pruning: keep top-k highest-energy rank slots of v42_rlvr, zero the rest!
            keep_k = int(intervention["keep_rank"])
            touched_modules += n_unit_mods
            slot_e = [
                (float(np.linalg.norm(b2_2d[:, k_idx]) * np.linalg.norm(a2_2d[k_idx, :])), k_idx)
                for k_idx in range(b2_2d.shape[1])
            ]
            slot_e.sort(reverse=True)
            keep_set = {idx for _, idx in slot_e[:keep_k]}
            b_out = b2_2d.copy()
            a_out = a2_2d.copy()
            for k_idx in range(b2_2d.shape[1]):
                if k_idx not in keep_set:
                    b_out[:, k_idx] = 0.0
            b_err = np.concatenate([out_scale * b_out, -s2 * b2_2d], axis=1)
            a_err = np.concatenate([a_out, a2_2d], axis=0)
            err_sq = max(0.0, lowrank_frobenius_inner(b_err, a_err, 1.0, b_err, a_err, 1.0))
            fid = {
                "target_frobenius_sq": w2_sq,
                "trunc_err_frobenius_sq": err_sq,
                "relative_refactor_error": math.sqrt(err_sq / max(w2_sq, 1e-24)) if w2_sq > 1e-24 else 0.0,
            }
        else:
            raise ValueError(f"Unknown intervention kind: {kind!r}")

        # Track Frobenius displacement from unmodified v42_rlvr.
        b_disp = np.concatenate([out_scale * b_out, -s2 * b2_2d], axis=1)
        a_disp = np.concatenate([a_out, a2_2d], axis=0)
        disp_sq = max(0.0, lowrank_frobenius_inner(b_disp, a_disp, 1.0, b_disp, a_disp, 1.0))
        sum_delta_from_v42_sq += disp_sq
        sum_target_sq += float(fid["target_frobenius_sq"])
        sum_err_sq += float(fid["trunc_err_frobenius_sq"])
        max_mod_rel_err = max(max_mod_rel_err, float(fid["relative_refactor_error"]))

        if peer is not None and lay_p is not None:
            a_nat, b_nat_1 = stacked_2d_to_factors(b_out[:split_rows], a_out, lay)
            _, b_nat_p = stacked_2d_to_factors(b_out[split_rows:], a_out, lay_p)
            out_tensors[f"{pref}.lora_A.weight"] = a_nat
            out_tensors[f"{pref}.lora_B.weight"] = b_nat_1
            out_tensors[f"{peer}.lora_A.weight"] = a_nat.copy()
            out_tensors[f"{peer}.lora_B.weight"] = b_nat_p
        else:
            a_nat, b_nat = stacked_2d_to_factors(b_out, a_out, lay)
            out_tensors[f"{pref}.lora_A.weight"] = a_nat
            out_tensors[f"{pref}.lora_B.weight"] = b_nat

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = out_dir / "adapter_config.json"
    cfg_path.write_text(json.dumps(out_cfg, indent=2, sort_keys=True), encoding="utf-8")
    st_meta = write_safetensors(out_dir / "adapter_model.safetensors", out_tensors)

    global_rel_refactor_err = math.sqrt(sum_err_sq / max(sum_target_sq, 1e-24)) if sum_target_sq > 1e-24 else 0.0
    return {
        "intervention": intervention,
        "out_rank": int(out_rank),
        "out_alpha": out_cfg["lora_alpha"],
        "out_scale": out_scale,
        "matched_modules": len(common),
        "touched_modules": touched_modules,
        "global_relative_refactor_error": round(global_rel_refactor_err, 6),
        "max_module_relative_refactor_error": round(max_mod_rel_err, 6),
        "global_delta_from_v42_frobenius": round(math.sqrt(sum_delta_from_v42_sq), 6),
        "global_relative_delta_from_v42": round(math.sqrt(sum_delta_from_v42_sq / max(sum_v42_sq, 1e-24)), 6),
        "adapter_config_sha256": sha256_file(cfg_path),
        "adapter_model_sha256": st_meta["sha256"],
        "adapter_model_size_bytes": st_meta["size_bytes"],
        "total_trainable_params": st_meta["total_params"],
    }
