"""FDN-07 unary TRM environment, visit hooks, strict radius-preserving L-edits, and pre-projector probes."""
from __future__ import annotations

import hashlib
import itertools
import math
import random
from typing import Any

import torch
import torch.nn.functional as F

from mechinterp.loopscope02.scripts.trm_sudoku import PureSudokuTRM

# Unary two-state algebra: 0=I, 1=X, 2=Z (reset 0), 3=O (reset 1)
TABLE = torch.tensor([[0, 1], [1, 0], [0, 0], [1, 1]], dtype=torch.long)
OP_NAMES = ("I", "X", "Z", "O")
WORDS = tuple((i,) for i in range(4)) + tuple(itertools.product(range(4), repeat=2))
WORD_NAMES = tuple("".join(OP_NAMES[o] for o in w) for w in WORDS)
REV = [i for i, w in enumerate(WORDS) if max(w) < 2]
RESET = [i for i in range(len(WORDS)) if i not in REV]
CERT_TOL = 1e-4
TANGENT_TOL = 1e-10


def roster(length: int) -> list[tuple[int, tuple[int, ...]]]:
    return [(s, w) for s in range(2) for w in itertools.product(range(4), repeat=length)]


def roll(m: PureSudokuTRM, rows: list[tuple[int, tuple[int, ...]]], tokens: torch.Tensor):
    s = torch.tensor([a for a, _ in rows], dtype=torch.long)
    h, l = m.init_states(len(rows))
    out = []
    for j in range(len(rows[0][1]) + 1):
        if j == 0:
            x = tokens[s]
        else:
            op = torch.tensor([w[j - 1] for _, w in rows], dtype=torch.long)
            s = TABLE[op, s]
            x = tokens[op + 2]
        h, l = m.act_step(h, l, m.encode_inputs(x[:, None]))
        out.append((h, l, s))
    return out


def step_visit(m: PureSudokuTRM, h: torch.Tensor, l: torch.Tensor, op_id: int, tokens: torch.Tensor):
    x = m.encode_inputs(tokens[op_id + 2].expand(len(h), 1))
    return m.act_step(h, l, x)


def step_visit_with_prenorm(
    m: PureSudokuTRM, h: torch.Tensor, l: torch.Tensor, op_id: int, tokens: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run one act_step and also capture pre-final-RMSNorm residuals for L and H (observational diagnostic)."""
    x_emb = m.encode_inputs(tokens[op_id + 2].expand(len(h), 1))
    blk = m.layers[0]

    def run_block_with_prenorm(state: torch.Tensor, injection: torch.Tensor):
        z = state + injection
        b, s, d = z.shape
        q, k, v = [t.view(b, s, blk.num_heads, blk.head_dim) for t in blk.qkv_proj(z).chunk(3, dim=-1)]
        # Match PureSudokuTRM's apply_rope and rms_norm
        from mechinterp.loopscope02.scripts.trm_sudoku import apply_rope, rms_norm

        q, k = apply_rope(q, k, m.cos, m.sin)
        attn = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        attn = attn.transpose(1, 2).reshape(b, s, d)
        z = rms_norm(z + blk.o_proj(attn), blk.eps)
        gate, up = blk.gate_up_proj(z).chunk(2, dim=-1)
        pre_norm = z + blk.down_proj(F.silu(gate) * up)
        post_norm = rms_norm(pre_norm, blk.eps)
        return post_norm, pre_norm

    z_h, z_l = h, l
    l_pre, h_pre = z_l, z_h
    for _ in range(m.h_cycles):
        for _ in range(m.l_cycles):
            z_l, l_pre = run_block_with_prenorm(z_l, z_h + x_emb)
        z_h, h_pre = run_block_with_prenorm(z_h, z_l)
    return z_h, z_l, h_pre, l_pre


def future(m: PureSudokuTRM, h: torch.Tensor, l: torch.Tensor, tokens: torch.Tensor, words=WORDS) -> torch.Tensor:
    cache: dict[tuple[int, ...], tuple[torch.Tensor, torch.Tensor]] = {(): (h, l)}
    for w in words:
        for k in range(1, len(w) + 1):
            p = w[:k]
            if p not in cache:
                a, b = cache[p[:-1]]
                cache[p] = m.act_step(a, b, m.encode_inputs(tokens[p[-1] + 2].expand(len(h), 1)))
    return torch.stack([m.lm_head(cache[w][0])[:, -1] for w in words], 1)


def labels(s: torch.Tensor, tokens: torch.Tensor, words=WORDS) -> torch.Tensor:
    out = []
    for word in words:
        b = s
        for op in word:
            b = TABLE[op, b]
        out.append(tokens[b])
    return torch.stack(out, 1)


def norm(x: torch.Tensor) -> torch.Tensor:
    return x.norm(dim=-1, keepdim=True)


def head(m: PureSudokuTRM, h: torch.Tensor) -> torch.Tensor:
    return m.lm_head(h)


def maximum(x: torch.Tensor) -> float:
    return float(x.abs().max()) if x.numel() > 0 else 0.0


def apply_l_edit_strict(
    l: torch.Tensor, direction: torch.Tensor, tangent_tol: float = TANGENT_TOL
) -> tuple[torch.Tensor, torch.Tensor]:
    """Radius-preserving 90-degree L-state edit in float64 with strict feasibility checking.

    No fallback direction is substituted for zero, collinear, or non-finite proposals:
    such rows are flagged feasible=False so callers count them as behavioral failures
    without dropping them from the denominator.
    """
    l64 = l.double()
    d64 = direction.double().reshape_as(l64)
    r = norm(l64)
    u = l64 / r.clamp_min(1e-30)
    finite_dir = torch.isfinite(d64).all(dim=-1, keepdim=True)
    safe_d = torch.where(finite_dir, d64, torch.zeros_like(d64))
    t = safe_d - (safe_d * u).sum(dim=-1, keepdim=True) * u
    tn = norm(t)
    tok_feasible = finite_dir & ((tn > tangent_tol) | (r <= tangent_tol))
    row_feasible = tok_feasible.squeeze(-1).all(dim=-1)
    rotated = torch.where(
        (r > tangent_tol) & tok_feasible,
        r * t / tn.clamp_min(1e-30),
        l64,
    )
    out = torch.where(row_feasible[:, None, None], rotated, l64)
    return out, row_feasible


def l_edit_differentiable(l: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
    """Differentiable FDN-07 90-degree L-state edit (used only for the secondary bpd_l90 diagnostic fit)."""
    r = norm(l)
    u = l / r.clamp_min(1e-30)
    t = direction - (direction * u).sum(dim=-1, keepdim=True) * u
    tn = norm(t)
    if bool(((tn < 1e-10) & (r > 1e-10)).any()):
        eye = torch.eye(l.shape[-1], dtype=l.dtype, device=l.device)
        c = eye[None, None, :, :] - (eye[None, None, :, :] * u[:, :, None, :]).sum(-1, keepdim=True) * u[:, :, None, :]
        idx = c.square().sum(-1).argmax(-1)
        fb = c.gather(2, idx[:, :, None, None].expand(-1, -1, 1, l.shape[-1])).squeeze(2)
        t = torch.where(tn < 1e-10, fb, t)
        tn = norm(t)
    return torch.where(r > 1e-10, r * t / tn.clamp_min(1e-30), l)


def verify_l_only_certificate(
    m: PureSudokuTRM,
    h0: torch.Tensor,
    l0: torch.Tensor,
    h_ed: torch.Tensor,
    l_ed: torch.Tensor,
    feasible: torch.Tensor,
    is_clean: bool = False,
) -> dict[str, float]:
    """Compute exact physical displacement & radius certificates after FP32 cast on feasible rows."""
    h0f, l0f = h0.float(), l0.float()
    hef, lef = h_ed.float(), l_ed.float()
    h_diff = maximum(hef - h0f)
    head_diff = maximum(head(m, hef) - head(m, h0f))
    if bool(feasible.any()):
        lf0 = l0f[feasible]
        lfe = lef[feasible]
        l_radius_err = maximum(norm(lfe) - norm(lf0))
        expected_chord = torch.zeros_like(norm(lf0)) if is_clean else math.sqrt(2.0) * norm(lf0)
        l_chord_err = maximum(norm(lfe - lf0) - expected_chord)
        realized_l_chord_mean = float(norm(lfe - lf0).mean())
        realized_l_chord_tok = [float(norm(lfe - lf0)[:, j].mean()) for j in range(lf0.shape[1])]
        expected_l_chord_mean = float(expected_chord.mean())
    else:
        l_radius_err = 0.0
        l_chord_err = 0.0
        realized_l_chord_mean = 0.0
        realized_l_chord_tok = [0.0, 0.0]
        expected_l_chord_mean = 0.0
    return {
        "h_diff": h_diff,
        "head": head_diff,
        "l_radius": l_radius_err,
        "l_chord": l_chord_err,
        "realized_l_chord_mean": realized_l_chord_mean,
        "realized_l_chord_tok0": realized_l_chord_tok[0],
        "realized_l_chord_tok1": realized_l_chord_tok[1],
        "expected_l_chord_mean": expected_l_chord_mean,
    }


def outcome_counts(logits: torch.Tensor, target: torch.Tensor, feasible: torch.Tensor) -> dict[str, Any]:
    """Score all 20 continuation words; infeasible rows count as 0 (failure) across all metrics."""
    hit = (logits.argmax(-1) == target) & feasible[:, None]
    return {
        "ix": int(hit[:, :2].sum()),
        "both": int(hit[:, :2].all(1).sum()),
        "rev": int(hit[:, REV].sum()),
        "rev_all": int(hit[:, REV].all(1).sum()),
        "reset": int(hit[:, RESET].sum()),
        "reset_all": int(hit[:, RESET].all(1).sum()),
        "full": int(hit.all(1).sum()),
        "per_word": hit.sum(0).tolist(),
        "feasible_count": int(feasible.sum()),
        "infeasible_count": int((~feasible).sum()),
    }


def train_frozen_trm(
    seed: int, teacher_steps: int = 128, prefix_len: int = 3, lr: float = 0.004
) -> tuple[PureSudokuTRM, torch.Tensor, str, float]:
    """Train and freeze an FDN-07 style 14,082-param PureSudokuTRM on CPU FP32."""
    torch.manual_seed(seed)
    tokens = torch.tensor(random.Random(seed).sample(range(1, 11), 6), dtype=torch.long)
    m = PureSudokuTRM(
        hidden_size=32, num_heads=4, l_layers=1, h_cycles=1, l_cycles=1, puzzle_emb_len=1, seq_len=1
    ).cpu().float()
    opt = torch.optim.AdamW(m.parameters(), lr=lr)
    rows = roster(prefix_len)
    loss_val = 0.0
    for _ in range(teacher_steps):
        traj = roll(m, rows, tokens)
        loss = sum(F.cross_entropy(head(m, h)[:, -1], tokens[s]) for h, _, s in traj) / len(traj)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        loss_val = float(loss.detach())
    m.eval()
    m.requires_grad_(False)
    digest = hashlib.sha256()
    for k, v in sorted(m.state_dict().items()):
        digest.update(k.encode())
        digest.update(v.contiguous().numpy().tobytes())
    return m, tokens, digest.hexdigest(), loss_val


def head_null_projector(m: PureSudokuTRM):
    _, sv, vh = torch.linalg.svd(m.lm_head.weight.double(), full_matrices=False)
    basis = vh[sv > 1e-8 * sv[0]]

    def null_proj(x: torch.Tensor) -> torch.Tensor:
        xd = x.double()
        return xd - (xd @ basis.T) @ basis

    return null_proj


def loo_linear_probe(x: torch.Tensor, y: torch.Tensor, ridge_rel: float = 1e-2) -> dict[str, float]:
    """Observational leave-one-out ridge classifier accuracy + Euclidean class-separation SNR."""
    xd = x.double().reshape(len(y), -1)
    y_bin = y.long()
    y_pm = 2.0 * y_bin.double() - 1.0
    n, d = xd.shape
    xm = xd - xd.mean(0, keepdim=True)
    xa = torch.cat([xm, torch.ones(n, 1, dtype=torch.float64)], dim=1)
    scale = max(1e-8, float(xm.pow(2).sum(0).mean()))
    reg = torch.full((d + 1,), ridge_rel * scale, dtype=torch.float64)
    reg[-1] = 1e-8
    g = xa.T @ xa + torch.diag(reg)
    h_inv = torch.linalg.inv(g)
    w = h_inv @ (xa.T @ y_pm)
    preds = xa @ w
    h_diag = (xa @ h_inv * xa).sum(dim=1)
    loo_pred = y_pm - (y_pm - preds) / (1.0 - h_diag).clamp_min(1e-6)
    acc = float(((loo_pred > 0).long() == y_bin).float().mean())
    c0 = xd[y_bin == 0]
    c1 = xd[y_bin == 1]
    if len(c0) > 0 and len(c1) > 0:
        sep = float((c1.mean(0) - c0.mean(0)).norm())
        within = float(0.5 * (c0.var(0, unbiased=False).sum().sqrt() + c1.var(0, unbiased=False).sum().sqrt()))
        snr = sep / max(within, 1e-12)
    else:
        sep, snr = 0.0, 0.0
    return {"loo_acc": acc, "class_sep_l2": sep, "snr": snr}
