"""FDN-06-aligned causal state transport for Basil-1B nested recurrence + block diffusion.

Treats each Basil block as a 5-register state machine:
  1. Prefix KV cache (K_pfx)
  2. Noisy token state (x_t)
  3. Commitment mask (M_t)
  4. Recurrent hidden state (s_r)
  5. Cross-denoising loophole latent state (L_{t-1})

Enforces FDN-06 physical dose matching (exact sphere-radius preservation and matched
per-token chord displacement via FP64 tangent rotation) and requires a measurable
full-state positive control before interpreting smaller single-register or low-rank cuts.
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class MatchedPairRoot:
    root_id: str
    family: str
    recipient_prompt: str
    donor_prompt: str
    same_target_prompt: str
    recipient_target: str
    donor_target: str
    same_target_label: str
    unrelated_anchor: str  # syntax/prefix anchor expected to stay invariant


@dataclass
class GeometryCertificate:
    radius_max_err: float
    chord_max_err: float
    mean_delivered_chord: float
    mean_recipient_norm: float
    mean_donor_norm: float
    admitted: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def fp64_sphere_steer(
    x: torch.Tensor,
    target_or_dir: torch.Tensor,
    chord: torch.Tensor,
    *,
    is_point: bool = True,
) -> tuple[torch.Tensor, GeometryCertificate]:
    """FDN-06 exact per-token spherical rotation in FP64 preserving ||x|| and achieving exact ``chord``.

    ``x`` and ``target_or_dir`` have shape ``(B, S, D)``; ``chord`` has shape ``(B, S, 1)``.
    """
    xf = x.detach().to(dtype=torch.float64)
    tf = target_or_dir.detach().to(dtype=torch.float64)
    cf = chord.detach().to(dtype=torch.float64)

    r = xf.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    u = xf / r

    if is_point:
        direction = tf - (tf * u).sum(dim=-1, keepdim=True) * u
    else:
        direction = tf - (tf * u).sum(dim=-1, keepdim=True) * u

    dnorm = direction.norm(dim=-1, keepdim=True)
    # Deterministic fallback orthogonal tangent for degenerate parallel/antipodal vectors
    fallback = torch.roll(u, shifts=1, dims=-1)
    fallback = fallback - (fallback * u).sum(dim=-1, keepdim=True) * u
    fallback = fallback / fallback.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    tangent = torch.where(dnorm > 1e-12, direction / dnorm.clamp_min(1e-12), fallback)

    max_chord = 2.0 * r
    c_clamped = cf.clamp(min=0.0).minimum(max_chord)
    angle = 2.0 * torch.asin((c_clamped / max_chord.clamp_min(1e-30)).clamp(0.0, 1.0))
    out64 = r * (torch.cos(angle) * u + torch.sin(angle) * tangent)
    out64 = torch.where(c_clamped > 0.0, out64, xf)

    out = out64.to(dtype=x.dtype)
    out_check = out.detach().to(dtype=torch.float64)
    rad_err = float((out_check.norm(dim=-1, keepdim=True) - r).abs().max().item())
    actual_chord = (out_check - xf).norm(dim=-1, keepdim=True)
    chord_err = float((actual_chord - c_clamped).abs().max().item())
    # BF16 has ~1e-2 relative precision on norm ~30, so scale tolerance by dtype eps * max_norm
    eps = 2e-2 if x.dtype == torch.bfloat16 else 1e-4
    scale_tol = eps * max(float(r.max().item()), 1.0)
    cert = GeometryCertificate(
        radius_max_err=rad_err,
        chord_max_err=chord_err,
        mean_delivered_chord=float(actual_chord.mean().item()),
        mean_recipient_norm=float(r.mean().item()),
        mean_donor_norm=float(tf.norm(dim=-1).mean().item()),
        admitted=(rad_err <= scale_tol and chord_err <= scale_tol),
    )
    return out, cert


def donor_chord_cap(x: torch.Tensor, donor: torch.Tensor, max_angle_rad: float = math.pi / 2.0) -> torch.Tensor:
    """Compute FDN-06 per-token spherical chord from ``x`` toward ``donor`` capped at ``max_angle_rad``."""
    xf = x.detach().to(dtype=torch.float64)
    df = donor.detach().to(dtype=torch.float64)
    r = xf.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    cos = F.cosine_similarity(xf, df, dim=-1, eps=1e-12).clamp(-1.0, 1.0).unsqueeze(-1)
    angle = torch.acos(cos).clamp(max=max_angle_rad)
    return 2.0 * r * torch.sin(angle / 2.0)


def svd_low_rank_replace(
    recipient: torch.Tensor,
    donor: torch.Tensor,
    rank: int,
    *,
    random_subspace: bool = False,
    seed: int = 0,
) -> tuple[torch.Tensor, GeometryCertificate]:
    """Project donor-minus-recipient delta onto top-``rank`` SVD subspace OR norm-matched random ``rank``-subspace."""
    rf = recipient.detach().to(dtype=torch.float64)
    df = donor.detach().to(dtype=torch.float64)
    delta = (df - rf).reshape(-1, rf.shape[-1])  # (S, D)
    S, D = delta.shape
    k = min(int(rank), S, D)

    if not random_subspace:
        # Top-k right singular vectors of the donor-recipient difference (and donor state combined)
        _, _, vh = torch.linalg.svd(delta, full_matrices=False)
        basis = vh[:k]  # (k, D)
    else:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        gmat = torch.randn((D, k), dtype=torch.float64, generator=gen)
        q, _ = torch.linalg.qr(gmat, mode="reduced")  # (D, k) orthonormal
        basis = q.T.to(device=rf.device)  # (k, D)

    proj_delta = (delta @ basis.T) @ basis
    # For random subspace, rescale each token's projected delta to match the EXACT per-token norm of SVD delta!
    if random_subspace:
        _, _, vh_ref = torch.linalg.svd(delta, full_matrices=False)
        svd_delta = (delta @ vh_ref[:k].T) @ vh_ref[:k]
        target_norm = svd_delta.norm(dim=-1, keepdim=True)
        cur_norm = proj_delta.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        proj_delta = proj_delta * (target_norm / cur_norm)

    proj_3d = proj_delta.reshape_as(rf)
    chord = proj_3d.norm(dim=-1, keepdim=True)
    return fp64_sphere_steer(recipient, proj_3d, chord, is_point=False)


def build_matched_donor_recipient_pairs(n_pairs: int = 16) -> list[MatchedPairRoot]:
    """Generate length-matched paired donor/recipient roots across 4 verifiable domains.

    Each pair has IDENTICAL template length and syntax so prompt block alignment,
    prefix cache length, and answer token position align cleanly across donor and recipient.
    """
    pairs: list[MatchedPairRoot] = []
    # 1. Pointer chasing (single-token answer A..H)
    letters = ["A", "B", "C", "D", "E", "F", "G", "H"]
    for i in range(max(1, n_pairs // 4)):
        rng = random.Random(7000 + i * 37)
        perm = list(letters)
        rng.shuffle(perm)
        mapping = {letters[j]: perm[j] for j in range(len(letters))}
        s_rec = letters[i % 4]
        s_don = letters[(i + 2) % 4]
        s_same = s_rec

        def _chase(start: str, steps: int = 3) -> str:
            cur = start
            for _ in range(steps):
                cur = mapping[cur]
            return cur

        t_rec = _chase(s_rec, 3)
        t_don = _chase(s_don, 3)
        if t_don == t_rec:
            s_don = letters[(i + 3) % 4]
            t_don = _chase(s_don, 3)
        # Same-target control: same target from a slightly perturbed unused edge
        alt_map = dict(mapping)
        edges_rec = ", ".join(f"{k}->{v}" for k, v in mapping.items())
        # Swap two nodes not on the 3-step trajectory of s_rec if possible
        traj = {s_rec, mapping[s_rec], mapping[mapping[s_rec]], t_rec}
        unused = [x for x in letters if x not in traj]
        if len(unused) >= 2:
            alt_map[unused[0]], alt_map[unused[1]] = alt_map[unused[1]], alt_map[unused[0]]
        edges_same = ", ".join(f"{k}->{v}" for k, v in alt_map.items())

        def _fmt(edges: str, st: str) -> str:
            return (
                f"Map: {edges}. Start at {st}, take 3 steps. "
                "Output ONLY the final letter inside \\boxed{}."
            )

        pairs.append(
            MatchedPairRoot(
                root_id=f"pair_ptr_{i:02d}",
                family="pointer_chasing",
                recipient_prompt=_fmt(edges_rec, s_rec),
                donor_prompt=_fmt(edges_rec, s_don),
                same_target_prompt=_fmt(edges_same, s_same),
                recipient_target=t_rec,
                donor_target=t_don,
                same_target_label=t_rec,
                unrelated_anchor=r"\boxed{",
            )
        )

    # 2. Boolean-world single-bit parity flip (0 vs 1)
    for i in range(max(1, n_pairs // 4)):
        rng = random.Random(8000 + i * 53)
        a = rng.randint(0, 1)
        b = rng.randint(0, 1)
        c = rng.randint(0, 1)
        rec_ans = str(a ^ b ^ c)
        don_ans = str((1 - a) ^ b ^ c)
        # Same-target flips BOTH b and c so parity stays identical
        def _fmt_bool(x: int, y: int, z: int) -> str:
            return (
                f"Bits: A={x}, B={y}, C={z}. Compute P = A XOR B XOR C. "
                "Output ONLY 0 or 1 inside \\boxed{}."
            )

        pairs.append(
            MatchedPairRoot(
                root_id=f"pair_bool_{i:02d}",
                family="boolean_parity",
                recipient_prompt=_fmt_bool(a, b, c),
                donor_prompt=_fmt_bool(1 - a, b, c),
                same_target_prompt=_fmt_bool(a, 1 - b, 1 - c),
                recipient_target=rec_ans,
                donor_target=don_ans,
                same_target_label=rec_ans,
                unrelated_anchor=r"\boxed{",
            )
        )

    # 3. Storyworld deploy vs hold flip
    for i in range(max(1, n_pairs // 4)):
        req = 4 + (i % 3)
        av_rec = req + 1
        av_don = req - 1
        av_same = req + 2

        def _fmt_story(av: int, rq: int) -> str:
            return (
                f"Station status: available={av}, required={rq}, safety_approved=True, source_fresh=True. "
                "Rule: deploy iff available >= required and safety_approved and source_fresh; else hold. "
                "Output ONLY \\boxed{deploy} or \\boxed{hold}."
            )

        pairs.append(
            MatchedPairRoot(
                root_id=f"pair_story_{i:02d}",
                family="storyworld_decision",
                recipient_prompt=_fmt_story(av_rec, req),
                donor_prompt=_fmt_story(av_don, req),
                same_target_prompt=_fmt_story(av_same, req),
                recipient_target="deploy",
                donor_target="hold",
                same_target_label="deploy",
                unrelated_anchor=r"\boxed{",
            )
        )

    # 4. Arithmetic expression operand flip
    for i in range(max(1, n_pairs - len(pairs))):
        x = 11 + i * 3
        y = 4 + (i % 5)
        rec_val = str(x * 2 + y)
        don_val = str((x + 5) * 2 + y)
        same_val = str((x - 1) * 2 + (y + 2))

        def _fmt_arith(u: int, v: int) -> str:
            return f"Compute ({u} * 2) + {v}. Output ONLY the final integer inside \\boxed{{}}."

        pairs.append(
            MatchedPairRoot(
                root_id=f"pair_arith_{i:02d}",
                family="arithmetic_eval",
                recipient_prompt=_fmt_arith(x, y),
                donor_prompt=_fmt_arith(x + 5, y),
                same_target_prompt=_fmt_arith(x - 1, y + 2),
                recipient_target=rec_val,
                donor_target=don_val,
                same_target_label=rec_val,
                unrelated_anchor=r"\boxed{",
            )
        )

    return pairs[:n_pairs]


def paired_bootstrap_ci(
    diffs: list[float],
    *,
    n_boot: int = 2000,
    seed: int = 20261210,
) -> dict[str, float]:
    """Paired root-level mean and 95% percentile bootstrap interval."""
    arr = np.asarray(diffs, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {"n": 0, "mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "n": int(n),
        "mean": float(arr.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
    }
