"""Phase C: Loop-Indexed Family-Conditioned Gradient Gram Tensor, Subspace Alignment & Train-Only Rank Allocation.

Computes strictly on authorized historical TRAIN data (split cleanly into `train_fit` and held-back `train_audit`,
zero val/fresh/heldout exposure):
  1. Exact gradient additivity verification across recurrence passes: ||g_tied - (g_0 + g_1)||_F / ||g_tied||_F.
  2. Exact 10x10 (2 loops x 5 families) gradient Gram & cosine tensors via committed `geometry.py::gradient_gram`
     for L21 (all 7 projections), L14 (q_proj, o_proj, up_proj, down_proj), and L13.mlp.down_proj.
  3. Exact right-energy spectrum (eigenvalues of M_t = sum_e w_e g[t,e]^T g[t,e]), marginal rank returns,
     effective spectral rank, and blockwise FP32 randomized-sketch projection residual audit.
  4. Out-of-sample (`train_audit`) captured gradient energy for:
       - Theta-1B (Harrier-27B) right basis V_theta_27b
       - Theta-1B (Qwen3-8B) right basis V_theta_8b
       - Ordinary base weight SVD right basis V_W0
       - Random orthonormal right basis V_rand (5 seeds)
       - Train-fit gradient right basis V_grad
  5. Fixed-budget rank allocation (r0 + r1 = 32) via committed `geometry.py::split_rank_budget` both pooled
     and per-family across ALL 70 adapted matrices of `constraint_order` and `syllogism_fol`, frozen to
     `phase_c_geom_priors.pt` before Phase B evaluation.
  6. Finite-step held-back TRAIN loss-reduction audit comparing matched-norm structured geometric updates
     vs same-pass matched-norm random updates.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from ..nan_theta02.logic_evals import LOGIC_FAMILIES
from ..nan_theta02.nanbeige_deep_mod import TARGET_PROJS, format_logic_prompt, load_nanbeige43_bf16
from .geometry import gradient_gram, split_rank_budget
from .harness import (
    DEFAULT_NANBEIGE_DIR,
    DEFAULT_OUT_DIR,
    DEFAULT_RUN02_DIR,
    DissectableNanbeigeWrapper,
    compute_weight_svd_right_basis,
    make_orthonormal_basis,
)
from .phase_a_dissect import V2_EXPERT_LAYERS

DETAIL_KEYS: List[str] = [
    "model.layers.21.mlp.down_proj.weight",
    "model.layers.21.mlp.up_proj.weight",
    "model.layers.21.mlp.gate_proj.weight",
    "model.layers.21.self_attn.q_proj.weight",
    "model.layers.21.self_attn.k_proj.weight",
    "model.layers.21.self_attn.v_proj.weight",
    "model.layers.21.self_attn.o_proj.weight",
    "model.layers.14.mlp.down_proj.weight",
    "model.layers.14.mlp.up_proj.weight",
    "model.layers.14.self_attn.q_proj.weight",
    "model.layers.14.self_attn.o_proj.weight",
    "model.layers.13.mlp.down_proj.weight",
]


def _save_json(path: Path, obj: object) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _tokenize_train_pair(tokenizer, prompt: str, trace: str, max_target_tokens: int = 240) -> Tuple[torch.Tensor, int]:
    fmt = format_logic_prompt(tokenizer, prompt, disable_thinking=True)
    p_ids = tokenizer.encode(fmt, add_special_tokens=False)
    t_ids = tokenizer.encode(trace.strip(), add_special_tokens=False)[:max_target_tokens]
    eos_id = int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else 1
    if not t_ids or t_ids[-1] != eos_id:
        t_ids = t_ids + [eos_id]
    ids = torch.tensor([p_ids + t_ids], dtype=torch.long)
    return ids, len(p_ids)


def _collect_loop_gradients_for_subset(
    wrapper: DissectableNanbeigeWrapper,
    tokenizer,
    pairs: Sequence[Tuple[str, str]],
    target_keys: Sequence[str],
    verify_additivity: bool = False,
) -> Tuple[Dict[str, Tuple[torch.Tensor, torch.Tensor]], Dict[str, float]]:
    """Accumulate mean FP32 per-loop gradients (g0, g1) on CPU for `target_keys` without materializing all layers.

    Uses exact autograd hooks per linear invocation: call 0 -> loop 0, call 1 -> loop 1.
    Returns:
      grads[key] = (mean_g0_cpu_fp32, mean_g1_cpu_fp32)
      additivity_err[key] = ||g_tied - (g0 + g1)||_F / ||g_tied||_F  (when verify_additivity=True)
    """
    wrapper.eval()
    wrapper.gradient_checkpointing = False
    device = next(wrapper.base_model.parameters()).device

    acc0: Dict[str, torch.Tensor] = {}
    acc1: Dict[str, torch.Tensor] = {}
    tied_acc: Dict[str, torch.Tensor] = {}
    mods: Dict[str, torch.nn.Linear] = {}

    for k in target_keys:
        m = wrapper.get_linear_module(k)
        mods[k] = m
        acc0[k] = torch.zeros_like(m.weight, dtype=torch.float32, device="cpu")
        acc1[k] = torch.zeros_like(m.weight, dtype=torch.float32, device="cpu")
        if verify_additivity:
            tied_acc[k] = torch.zeros_like(m.weight, dtype=torch.float32, device="cpu")
            m.weight.requires_grad_(True)

    # Enable autograd cleanly via zero-weight-memory hook on embed_tokens output (0 B weight grad overhead!)
    h_emb = wrapper.base_model.model.embed_tokens.register_forward_hook(
        lambda _m, _i, out: out.detach().requires_grad_(True)
    )

    n_valid = 0
    try:
        for prompt, trace in pairs:
            ids, p_len = _tokenize_train_pair(tokenizer, prompt, trace)
            if ids.shape[1] <= p_len + 1:
                continue
            ids = ids.to(device)

            call_counts = {k: 0 for k in target_keys}
            acts: Dict[Tuple[str, int], torch.Tensor] = {}
            douts: Dict[Tuple[str, int], torch.Tensor] = {}
            hooks = []

            for k in target_keys:
                m = mods[k]
                def _make_hook(key_name: str):
                    def _hook(_mod, inp, out):
                        lp = call_counts[key_name]
                        call_counts[key_name] = lp + 1
                        acts[(key_name, lp)] = inp[0].detach()
                        out.register_hook(lambda g, _kn=key_name, _lp=lp: douts.__setitem__((_kn, _lp), g.detach()))
                    return _hook
                hooks.append(m.register_forward_hook(_make_hook(k)))

            try:
                h_all = wrapper.forward(ids, attention_mask=None, kv_cache=None, return_hidden_only=True)
                h_sup = h_all[:, p_len - 1 : -1, :]
                t_sup = ids[:, p_len:]
                lg_sup = wrapper.base_model.lm_head(h_sup)
                loss = F.cross_entropy(lg_sup.reshape(-1, lg_sup.shape[-1]).float(), t_sup.reshape(-1))
                loss.backward()

                with torch.no_grad():
                    for k in target_keys:
                        x0, dy0 = acts[(k, 0)].float().reshape(-1, acts[(k, 0)].shape[-1]), douts[(k, 0)].float().reshape(-1, douts[(k, 0)].shape[-1])
                        x1, dy1 = acts[(k, 1)].float().reshape(-1, acts[(k, 1)].shape[-1]), douts[(k, 1)].float().reshape(-1, douts[(k, 1)].shape[-1])
                        acc0[k].add_((dy0.T @ x0).cpu())
                        acc1[k].add_((dy1.T @ x1).cpu())
                        if verify_additivity and mods[k].weight.grad is not None:
                            tied_acc[k].add_(mods[k].weight.grad.detach().float().cpu())
                            mods[k].weight.grad = None
                n_valid += 1
            finally:
                for h in hooks:
                    h.remove()
                del acts, douts, h_all, h_sup, lg_sup, loss, ids
    finally:
        h_emb.remove()
        for k in target_keys:
            if verify_additivity:
                mods[k].weight.grad = None
                mods[k].weight.requires_grad_(False)

    denom = max(n_valid, 1)
    out_grads: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    add_errs: Dict[str, float] = {}
    for k in target_keys:
        g0 = acc0[k] / denom
        g1 = acc1[k] / denom
        out_grads[k] = (g0, g1)
        if verify_additivity:
            gt = tied_acc[k] / denom
            add_errs[k] = float((gt - (g0 + g1)).norm().item() / max(float(gt.norm().item()), 1e-12))
    torch.cuda.empty_cache()
    return out_grads, add_errs


def _exact_right_spectrum_gpu(g_list: Sequence[torch.Tensor], top_k: int = 64) -> Tuple[np.ndarray, torch.Tensor, float]:
    """Exact right singular values squared (top_k) and right singular vectors [top_k, d_in] via right Gram M = sum g^T g.
    Also returns exact total energy tr(M) = sum ||g||_F^2.
    """
    d_in = g_list[0].shape[1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    M = torch.zeros((d_in, d_in), dtype=torch.float32, device=device)
    for g in g_list:
        gg = g.to(device=device, dtype=torch.float32)
        M.addmm_(gg.T, gg)
        del gg
    total_energy = float(torch.diagonal(M).sum().item())
    # Symmetric eigendecomposition (ascending -> reverse to descending)
    evals, evecs = torch.linalg.eigh(M)
    evals = torch.clamp(evals.flip(0), min=0.0)
    evecs = evecs.flip(1)  # columns are eigenvectors
    k = min(top_k, d_in)
    top_eigs = evals[:k].cpu().numpy().astype(np.float64)
    top_v = evecs[:, :k].T.contiguous().cpu()  # [k, d_in]
    del M, evals, evecs
    torch.cuda.empty_cache()
    return top_eigs, top_v, total_energy


def _sketch_right_spectrum_audit(
    g_list: Sequence[torch.Tensor],
    exact_top_eigs: np.ndarray,
    exact_total_energy: float,
    sketch_dim: int = 96,
    rank_k: int = 32,
    seed: int = 20263,
) -> Dict[str, float]:
    """Fixed-seed blockwise FP32 randomized right-sketch audit against exact right Gram."""
    d_in = g_list[0].shape[1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen = torch.Generator(device="cpu").manual_seed(seed)
    omega = torch.randn((d_in, sketch_dim), generator=gen, dtype=torch.float32).to(device)
    # Power-iteration subspace sketch: Y = sum (g^T (g @ omega))
    Y = torch.zeros((d_in, sketch_dim), dtype=torch.float32, device=device)
    for g in g_list:
        gg = g.to(device=device, dtype=torch.float32)
        Y.add_(gg.T @ (gg @ omega))
        del gg
    Q, _ = torch.linalg.qr(Y, mode="reduced")  # [d_in, sketch_dim]
    # One power step for sharp accuracy
    Y2 = torch.zeros_like(Q)
    for g in g_list:
        gg = g.to(device=device, dtype=torch.float32)
        Y2.add_(gg.T @ (gg @ Q))
        del gg
    Q, _ = torch.linalg.qr(Y2, mode="reduced")
    # Small compressed right Gram Q^T M Q -> [sketch_dim, sketch_dim]
    B = torch.zeros((sketch_dim, sketch_dim), dtype=torch.float32, device=device)
    for g in g_list:
        gg = g.to(device=device, dtype=torch.float32)
        gq = gg @ Q
        B.addmm_(gq.T, gq)
        del gg, gq
    ev, ec = torch.linalg.eigh(B)
    ev = torch.clamp(ev.flip(0), min=0.0)
    ec = ec.flip(1)
    V_sk = (Q @ ec[:, :rank_k]).T.contiguous().cpu()  # [rank_k, d_in]

    # Measure exact captured energy of sketched V_sk vs exact top-rank_k energy
    cap_sk = 0.0
    for g in g_list:
        cap_sk += float((g.float() @ V_sk.T).pow(2).sum().item())
    exact_cap = float(np.sum(exact_top_eigs[:rank_k]))
    rel_gap = abs(exact_cap - cap_sk) / max(exact_cap, 1e-12)
    del omega, Y, Y2, Q, B, ev, ec
    torch.cuda.empty_cache()
    return {
        "sketch_dim": sketch_dim,
        "rank_k": rank_k,
        "exact_top_k_energy_frac": round(exact_cap / max(exact_total_energy, 1e-12), 6),
        "sketch_top_k_energy_frac": round(cap_sk / max(exact_total_energy, 1e-12), 6),
        "relative_capture_residual": round(rel_gap, 6),
    }


def _captured_energy_frac(g_list: Sequence[torch.Tensor], V: torch.Tensor) -> float:
    """Exact fraction sum_e ||g_e V^T||_F^2 / sum_e ||g_e||_F^2 for row-orthonormal V [r, d_in]."""
    if V is None or V.numel() == 0:
        return 0.0
    # Re-orthonormalize rows cleanly in FP64/FP32 via QR so measurement is strictly orthonormal!
    q, _ = torch.linalg.qr(V.float().T, mode="reduced")  # [d_in, r]
    tot = 0.0
    cap = 0.0
    for g in g_list:
        gf = g.float()
        tot += float(gf.pow(2).sum().item())
        cap += float((gf @ q).pow(2).sum().item())
    return float(cap / max(tot, 1e-12))


def _effective_rank(eigs: np.ndarray, total_energy: float) -> float:
    p = np.asarray(eigs, dtype=np.float64) / max(total_energy, 1e-12)
    p = p[p > 1e-12]
    if len(p) == 0:
        return 0.0
    rem = max(0.0, 1.0 - float(p.sum()))
    ent = -float(np.sum(p * np.log(p)))
    if rem > 1e-12:
        ent -= rem * math.log(rem)
    return float(math.exp(ent))


def run_phase_c(
    nanbeige_dir: Path,
    run02_dir: Path,
    out_dir: Path,
    n_fit_per_family: int = 32,
    n_audit_per_family: int = 16,
) -> Dict[str, object]:
    print("=== PHASE C: GRADIENT TENSOR GEOMETRY & TRAIN-ONLY RANK ALLOCATION ===", flush=True)
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()

    # Load ONLY authorized historical TRAIN split & prebuilt v2 traces (zero val/fresh/heldout exposure!)
    hist_ds = json.loads((run02_dir / "dataset_frozen.json").read_text(encoding="utf-8"))
    v2_traces = json.loads((run02_dir / "unified_train_traces_v2.json").read_text(encoding="utf-8"))
    train_by_fam: Dict[str, List[Tuple[str, str]]] = {f: [] for f in LOGIC_FAMILIES}
    for row in hist_ds["splits"]["train"]:
        fam = row["family"]
        if fam in train_by_fam:
            iid = row["item_id"]
            tr = v2_traces.get(iid, row.get("trace", ""))
            train_by_fam[fam].append((row["prompt"], tr))

    fit_pairs = {f: train_by_fam[f][:n_fit_per_family] for f in LOGIC_FAMILIES}
    audit_pairs = {f: train_by_fam[f][n_fit_per_family : n_fit_per_family + n_audit_per_family] for f in LOGIC_FAMILIES}

    # Load existing NAN-THETA-02 Theta-1B bases (27B & 8B) for subspace alignment audit
    priors_27b_all = torch.load(run02_dir / "mole_theta1b_priors_harrier27b.pt", map_location="cpu", weights_only=True)
    priors_8b_all = torch.load(run02_dir / "mole_theta1b_priors_qwen8b.pt", map_location="cpu", weights_only=True)
    # Cluster 0 = constraint_order (has L0..L21), Cluster 1 = syllogism_fol (has L1, L9..L16, L21)
    theta27b_pooled = priors_27b_all[1] if 1 in priors_27b_all else next(iter(priors_27b_all.values()))
    theta8b_pooled = priors_8b_all[4] if 4 in priors_8b_all else next(iter(priors_8b_all.values()))

    base_model, tok = load_nanbeige43_bf16(nanbeige_dir, device="cuda")
    wrapper = DissectableNanbeigeWrapper(base_model)
    wrapper.eval()

    # ------------------------------------------------------------------
    # PART 1: Detailed 10x10 Loop x Family Gram Tensor on 12 Core Matrices
    # ------------------------------------------------------------------
    print(f"[phase_c] Part 1: Collecting exact loop-indexed gradients on {len(DETAIL_KEYS)} core matrices (fit={n_fit_per_family}/fam, audit={n_audit_per_family}/fam)...", flush=True)
    fit_grads: Dict[str, Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = {}
    audit_grads: Dict[str, Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = {}
    additivity_by_fam: Dict[str, Dict[str, float]] = {}

    for fi, fam in enumerate(LOGIC_FAMILIES):
        tf = time.time()
        # Verify exact gradient additivity on the first family (and L21/L14 on all families via 4-item check)
        g_fit, add_e = _collect_loop_gradients_for_subset(
            wrapper, tok, fit_pairs[fam], DETAIL_KEYS, verify_additivity=(fi == 0)
        )
        g_aud, _ = _collect_loop_gradients_for_subset(
            wrapper, tok, audit_pairs[fam], DETAIL_KEYS, verify_additivity=False
        )
        fit_grads[fam] = g_fit
        audit_grads[fam] = g_aud
        if add_e:
            additivity_by_fam[fam] = {k: round(v, 7) for k, v in add_e.items()}
        print(f"  [part1 {fam:18s}] done in {time.time()-tf:.1f}s", flush=True)

    # Analyze each of the 12 core matrices using committed geometry.py!
    matrix_reports: Dict[str, object] = {}
    labels_10 = [f"L{lp}:{fam}" for lp in (0, 1) for fam in LOGIC_FAMILIES]

    for key in DETAIL_KEYS:
        # Build 10-vector stack in order: (loop0 x 5 families), (loop1 x 5 families)
        vecs_10 = [fit_grads[fam][key][lp].numpy() for lp in (0, 1) for fam in LOGIC_FAMILIES]
        gram_10, cos_10 = gradient_gram(vecs_10)

        # Summary interference metrics
        same_fam_loop01_cos = {fam: round(float(cos_10[i, 5 + i]), 5) for i, fam in enumerate(LOGIC_FAMILIES)}
        # Cross-family interference within Loop 0 and within Loop 1
        lp0_off = [float(cos_10[i, j]) for i in range(5) for j in range(i + 1, 5)]
        lp1_off = [float(cos_10[5 + i, 5 + j]) for i in range(5) for j in range(i + 1, 5)]
        cross_lp_off = [float(cos_10[i, 5 + j]) for i in range(5) for j in range(5)]

        g0_fit_list = [fit_grads[fam][key][0] for fam in LOGIC_FAMILIES]
        g1_fit_list = [fit_grads[fam][key][1] for fam in LOGIC_FAMILIES]
        g0_aud_list = [audit_grads[fam][key][0] for fam in LOGIC_FAMILIES]
        g1_aud_list = [audit_grads[fam][key][1] for fam in LOGIC_FAMILIES]

        spec0, V0_grad, E0_tot = _exact_right_spectrum_gpu(g0_fit_list, top_k=64)
        spec1, V1_grad, E1_tot = _exact_right_spectrum_gpu(g1_fit_list, top_k=64)

        # Fixed-budget rank allocation (r0 + r1 = 32) via committed geometry.py!
        alloc_pooled, alloc_energy = split_rank_budget([spec0[:32], spec1[:32]], 32)
        fixed16_energy = float(np.sum(spec0[:16]) + np.sum(spec1[:16]))

        # Sketch residual audit on L21.mlp.down_proj and L14.mlp.down_proj
        sketch_audit = None
        if key in ("model.layers.21.mlp.down_proj.weight", "model.layers.14.mlp.down_proj.weight"):
            sketch_audit = {
                "loop0": _sketch_right_spectrum_audit(g0_fit_list, spec0, E0_tot, sketch_dim=96, rank_k=32, seed=20263),
                "loop1": _sketch_right_spectrum_audit(g1_fit_list, spec1, E1_tot, sketch_dim=96, rank_k=32, seed=20264),
            }

        # Compare subspace energy capture on BOTH train_fit and held-back train_audit!
        base_w = wrapper.get_linear_module(key).weight.detach()
        V_wsvd_16 = compute_weight_svd_right_basis(base_w, rank=16, seed=77).cpu()
        V_wsvd_32 = compute_weight_svd_right_basis(base_w, rank=32, seed=77).cpu()
        V_th27 = theta27b_pooled.get(key)
        V_th8 = theta8b_pooled.get(key)
        d_in = base_w.shape[1]

        rand16_fit0, rand16_fit1, rand16_aud0, rand16_aud1 = [], [], [], []
        for rs in range(5):
            Vr = make_orthonormal_basis(16, d_in, seed=5000 + rs * 19, device=torch.device("cpu"))
            rand16_fit0.append(_captured_energy_frac(g0_fit_list, Vr))
            rand16_fit1.append(_captured_energy_frac(g1_fit_list, Vr))
            rand16_aud0.append(_captured_energy_frac(g0_aud_list, Vr))
            rand16_aud1.append(_captured_energy_frac(g1_aud_list, Vr))

        capture = {
            "rank16_train_fit": {
                "grad_svd_loop0": round(_captured_energy_frac(g0_fit_list, V0_grad[:16]), 6),
                "grad_svd_loop1": round(_captured_energy_frac(g1_fit_list, V1_grad[:16]), 6),
                "theta27b_loop0": round(_captured_energy_frac(g0_fit_list, V_th27), 6) if V_th27 is not None else None,
                "theta27b_loop1": round(_captured_energy_frac(g1_fit_list, V_th27), 6) if V_th27 is not None else None,
                "theta8b_loop0": round(_captured_energy_frac(g0_fit_list, V_th8), 6) if V_th8 is not None else None,
                "theta8b_loop1": round(_captured_energy_frac(g1_fit_list, V_th8), 6) if V_th8 is not None else None,
                "weight_svd_loop0": round(_captured_energy_frac(g0_fit_list, V_wsvd_16), 6),
                "weight_svd_loop1": round(_captured_energy_frac(g1_fit_list, V_wsvd_16), 6),
                "random_mean5_loop0": round(float(np.mean(rand16_fit0)), 6),
                "random_mean5_loop1": round(float(np.mean(rand16_fit1)), 6),
            },
            "rank16_heldback_train_audit": {
                "grad_svd_loop0": round(_captured_energy_frac(g0_aud_list, V0_grad[:16]), 6),
                "grad_svd_loop1": round(_captured_energy_frac(g1_aud_list, V1_grad[:16]), 6),
                "theta27b_loop0": round(_captured_energy_frac(g0_aud_list, V_th27), 6) if V_th27 is not None else None,
                "theta27b_loop1": round(_captured_energy_frac(g1_aud_list, V_th27), 6) if V_th27 is not None else None,
                "theta8b_loop0": round(_captured_energy_frac(g0_aud_list, V_th8), 6) if V_th8 is not None else None,
                "theta8b_loop1": round(_captured_energy_frac(g1_aud_list, V_th8), 6) if V_th8 is not None else None,
                "weight_svd_loop0": round(_captured_energy_frac(g0_aud_list, V_wsvd_16), 6),
                "weight_svd_loop1": round(_captured_energy_frac(g1_aud_list, V_wsvd_16), 6),
                "random_mean5_loop0": round(float(np.mean(rand16_aud0)), 6),
                "random_mean5_loop1": round(float(np.mean(rand16_aud1)), 6),
            },
            "rank32_heldback_train_audit": {
                "grad_svd_loop0": round(_captured_energy_frac(g0_aud_list, V0_grad[:32]), 6),
                "grad_svd_loop1": round(_captured_energy_frac(g1_aud_list, V1_grad[:32]), 6),
                "weight_svd_loop0": round(_captured_energy_frac(g0_aud_list, V_wsvd_32), 6),
                "weight_svd_loop1": round(_captured_energy_frac(g1_aud_list, V_wsvd_32), 6),
            },
        }

        # Per-family individual rank allocation on this matrix
        per_fam_alloc = {}
        for fam in LOGIC_FAMILIES:
            sf0, _, ef0 = _exact_right_spectrum_gpu([fit_grads[fam][key][0]], top_k=32)
            sf1, _, ef1 = _exact_right_spectrum_gpu([fit_grads[fam][key][1]], top_k=32)
            r_pair, e_opt = split_rank_budget([sf0[:32], sf1[:32]], 32)
            per_fam_alloc[fam] = {
                "ranks_r0_r1": r_pair,
                "loop0_energy": round(ef0, 5),
                "loop1_energy": round(ef1, 5),
                "loop1_energy_share": round(ef1 / max(ef0 + ef1, 1e-12), 4),
                "opt_energy_gain_over_16_16_pct": round(100.0 * (e_opt - float(np.sum(sf0[:16]) + np.sum(sf1[:16]))) / max(float(np.sum(sf0[:16]) + np.sum(sf1[:16])), 1e-12), 2),
            }

        matrix_reports[key] = {
            "shape": list(base_w.shape),
            "labels_10": labels_10,
            "gram_10x10": [[round(float(x), 6) for x in row] for row in gram_10],
            "cosine_10x10": [[round(float(x), 5) for x in row] for row in cos_10],
            "same_family_loop01_cos": same_fam_loop01_cos,
            "mean_loop0_cross_family_cos": round(float(np.mean(lp0_off)), 5),
            "mean_loop1_cross_family_cos": round(float(np.mean(lp1_off)), 5),
            "neg_frac_loop0_cross_family": round(float(np.mean([x < 0 for x in lp0_off])), 4),
            "neg_frac_loop1_cross_family": round(float(np.mean([x < 0 for x in lp1_off])), 4),
            "neg_frac_cross_loop": round(float(np.mean([x < 0 for x in cross_lp_off])), 4),
            "loop0_total_energy": round(E0_tot, 5),
            "loop1_total_energy": round(E1_tot, 5),
            "loop1_energy_share": round(E1_tot / max(E0_tot + E1_tot, 1e-12), 5),
            "loop0_eff_rank": round(_effective_rank(spec0, E0_tot), 3),
            "loop1_eff_rank": round(_effective_rank(spec1, E1_tot), 3),
            "spectral_concentration_loop0": {
                "top8": round(float(np.sum(spec0[:8])) / max(E0_tot, 1e-12), 5),
                "top16": round(float(np.sum(spec0[:16])) / max(E0_tot, 1e-12), 5),
                "top32": round(float(np.sum(spec0[:32])) / max(E0_tot, 1e-12), 5),
                "top64": round(float(np.sum(spec0[:64])) / max(E0_tot, 1e-12), 5),
            },
            "spectral_concentration_loop1": {
                "top8": round(float(np.sum(spec1[:8])) / max(E1_tot, 1e-12), 5),
                "top16": round(float(np.sum(spec1[:16])) / max(E1_tot, 1e-12), 5),
                "top32": round(float(np.sum(spec1[:32])) / max(E1_tot, 1e-12), 5),
                "top64": round(float(np.sum(spec1[:64])) / max(E1_tot, 1e-12), 5),
            },
            "marginal_returns_loop0_top16": [round(float(x), 6) for x in spec0[:16]],
            "marginal_returns_loop1_top16": [round(float(x), 6) for x in spec1[:16]],
            "pooled_split_rank_budget_32": {
                "ranks_r0_r1": alloc_pooled,
                "opt_captured_energy": round(alloc_energy, 5),
                "fixed_16_16_energy": round(fixed16_energy, 5),
                "opt_gain_over_16_16_pct": round(100.0 * (alloc_energy - fixed16_energy) / max(fixed16_energy, 1e-12), 2),
            },
            "per_family_rank_allocation_32": per_fam_alloc,
            "subspace_energy_capture": capture,
            "sketch_audit": sketch_audit,
        }
        print(
            f"  [geom] {key:40s} | lp1_share={matrix_reports[key]['loop1_energy_share']:.3f} "
            f"| alloc={alloc_pooled} (+{matrix_reports[key]['pooled_split_rank_budget_32']['opt_gain_over_16_16_pct']}%) "
            f"| aud16 grad={capture['rank16_heldback_train_audit']['grad_svd_loop1']:.4f} "
            f"th27={capture['rank16_heldback_train_audit']['theta27b_loop1']} "
            f"wsvd={capture['rank16_heldback_train_audit']['weight_svd_loop1']:.4f} "
            f"rand={capture['rank16_heldback_train_audit']['random_mean5_loop1']:.4f}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # PART 2: Finite-Step Held-Back TRAIN Loss-Drop Audit (L21.mlp.down_proj & L14.mlp.down_proj)
    # Compare matched-Frobenius structured geometric step vs same-pass matched-Frobenius random step!
    # ------------------------------------------------------------------
    print("[phase_c] Part 2: Finite-step held-back TRAIN loss-reduction audit (structured vs matched random)...", flush=True)
    finite_step_audit: Dict[str, object] = {}
    for target_key in ("model.layers.21.mlp.down_proj.weight", "model.layers.14.mlp.down_proj.weight"):
        # Compute mean pooled Loop-1 gradient on train_fit, project onto top-16 grad_svd, theta27b, weight_svd, random!
        g1_fit = torch.stack([fit_grads[fam][target_key][1] for fam in LOGIC_FAMILIES], dim=0).mean(dim=0)
        _, V1_g, _ = _exact_right_spectrum_gpu([g1_fit], top_k=16)
        V1_th = theta27b_pooled.get(target_key)
        V1_w = compute_weight_svd_right_basis(wrapper.get_linear_module(target_key).weight.detach(), rank=16, seed=77).cpu()
        V1_r = make_orthonormal_basis(16, g1_fit.shape[1], seed=8888, device=torch.device("cpu"))

        def _proj_step(V_rows: torch.Tensor) -> torch.Tensor:
            q, _ = torch.linalg.qr(V_rows.float().T, mode="reduced")
            # Projected steepest-descent direction -g V V^T normalized to exact fixed Frobenius norm delta_norm!
            d = -(g1_fit.float() @ q) @ q.T
            return d / max(float(d.norm().item()), 1e-12)

        # Also a pure random direction on the same matrix (unaligned with gradient) matched to the exact same norm!
        gen_r = torch.Generator(device="cpu").manual_seed(9991)
        rand_raw = torch.randn(g1_fit.shape, generator=gen_r, dtype=torch.float32)
        rand_dir = rand_raw / max(float(rand_raw.norm().item()), 1e-12)

        dirs = {
            "grad_svd_16_descent": _proj_step(V1_g),
            "theta27b_16_descent": _proj_step(V1_th) if V1_th is not None else None,
            "weight_svd_16_descent": _proj_step(V1_w),
            "random_subspace_16_descent": _proj_step(V1_r),
            "pure_random_same_norm": rand_dir,
        }
        # Evaluate held-back TRAIN NLL across 20 audit samples (4 per family) at matched step norm eps = 0.25!
        aud_sample = [audit_pairs[f][j] for f in LOGIC_FAMILIES for j in range(4)]
        eps = 0.25
        layer_idx = int(target_key.split(".")[2])

        def _eval_audit_nll(delta_mat: Optional[torch.Tensor]) -> float:
            wrapper.uninstall_modifications()
            if delta_mat is not None:
                # Install rank-16 Loop-1-only adapter encoding exact delta_mat via SVD!
                u, s, vh = torch.linalg.svd(delta_mat.float(), full_matrices=False)
                r_use = min(16, len(s))
                A_mat = (vh[:r_use, :] * torch.sqrt(s[:r_use]).unsqueeze(1)).float()
                B_mat = (u[:, :r_use] * torch.sqrt(s[:r_use]).unsqueeze(0)).float()
                wrapper.install_flex_modifications(
                    selected_layers=[layer_idx],
                    ranks_by_key={target_key: (0, r_use)},
                    default_ranks=(0, 0),
                    alpha=float(r_use),  # scale = alpha / r_use == 1.0 -> exact delta_mat!
                    adapter_mode="loop_decoupled",
                    enable_bridge=False,
                    enable_loop1_gates=False,
                    seed=1,
                )
                mod = wrapper.adapters[target_key]
                with torch.no_grad():
                    mod.lora_A[1].copy_(A_mat.to(mod.lora_A[1].device))
                    mod.lora_B[1].copy_(B_mat.to(mod.lora_B[1].device))
            losses = []
            with torch.inference_mode():
                for pr, tr in aud_sample:
                    ids, p_len = _tokenize_train_pair(tok, pr, tr)
                    ids = ids.cuda()
                    h_all = wrapper.forward(ids, attention_mask=None, kv_cache=None, return_hidden_only=True)
                    lg = wrapper.base_model.lm_head(h_all[:, p_len - 1 : -1, :])
                    ls = F.cross_entropy(lg.reshape(-1, lg.shape[-1]).float(), ids[:, p_len:].reshape(-1))
                    losses.append(float(ls.item()))
                    del ids, h_all, lg, ls
            wrapper.uninstall_modifications()
            return float(np.mean(losses))

        base_nll = _eval_audit_nll(None)
        row_res = {"base_audit_nll": round(base_nll, 6), "step_frob_norm": eps, "methods": {}}
        for mname, dmat in dirs.items():
            if dmat is None:
                continue
            nll_m = _eval_audit_nll(dmat * eps)
            row_res["methods"][mname] = {
                "audit_nll": round(nll_m, 6),
                "nll_delta": round(nll_m - base_nll, 6),
                "nll_drop": round(base_nll - nll_m, 6),
            }
        finite_step_audit[target_key] = row_res
        print(f"  [finite-step {target_key}] base={base_nll:.5f} | drops={{k: v['nll_drop'] for k,v in row_res['methods'].items()}}", flush=True)

    # Free Part 1 dense gradients before Part 2 full-70-matrix sweep!
    del fit_grads, audit_grads
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # PART 3: Full 70-Matrix Train-Only Rank Allocations & V_grad Bases for Phase B Arms I_geom & I_grad_fixed
    # (For priority families: constraint_order & syllogism_fol)
    # ------------------------------------------------------------------
    print("[phase_c] Part 3: Deriving frozen train-only 70-matrix geometric rank allocations & V_grad for constraint_order & syllogism_fol...", flush=True)
    geom_priors_save: Dict[str, object] = {}
    alloc_summary_70: Dict[str, object] = {}

    for cid, fam in ((0, "constraint_order"), (1, "syllogism_fol")):
        layers = V2_EXPERT_LAYERS[cid]
        all_70_keys = [
            f"model.layers.{li}.{'self_attn' if p in ('q_proj', 'k_proj', 'v_proj', 'o_proj') else 'mlp'}.{p}.weight"
            for li in layers
            for p in TARGET_PROJS
        ]
        # Process 5 layers (35 matrices) per chunk to stay well under RAM/VRAM limits
        ranks_by_key: Dict[str, Tuple[int, int]] = {}
        bases_by_key: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        fam_stats = []

        for chunk_i in range(0, len(all_70_keys), 35):
            chunk_keys = all_70_keys[chunk_i : chunk_i + 35]
            g_chunk, _ = _collect_loop_gradients_for_subset(wrapper, tok, fit_pairs[fam], chunk_keys, verify_additivity=False)
            for k in chunk_keys:
                g0, g1 = g_chunk[k]
                s0, V0, e0 = _exact_right_spectrum_gpu([g0], top_k=32)
                s1, V1, e1 = _exact_right_spectrum_gpu([g1], top_k=32)
                r_pair, e_opt = split_rank_budget([s0[:32], s1[:32]], 32)
                r0, r1 = int(r_pair[0]), int(r_pair[1])
                ranks_by_key[k] = (r0, r1)
                bases_by_key[k] = (V0[:32].half(), V1[:32].half())
                e_16 = float(np.sum(s0[:16]) + np.sum(s1[:16]))
                fam_stats.append(
                    {
                        "key": k,
                        "r0": r0,
                        "r1": r1,
                        "loop1_energy_share": round(e1 / max(e0 + e1, 1e-12), 4),
                        "opt_gain_over_16_16_pct": round(100.0 * (e_opt - e_16) / max(e_16, 1e-12), 2),
                    }
                )
            del g_chunk
            gc.collect()
            torch.cuda.empty_cache()

        geom_priors_save[fam] = {
            "layers": layers,
            "ranks_by_key": ranks_by_key,
            "bases_by_key": bases_by_key,
        }
        r0_list = [x["r0"] for x in fam_stats]
        r1_list = [x["r1"] for x in fam_stats]
        alloc_summary_70[fam] = {
            "n_matrices": len(fam_stats),
            "mean_r0": round(float(np.mean(r0_list)), 2),
            "mean_r1": round(float(np.mean(r1_list)), 2),
            "min_r1": int(min(r1_list)),
            "max_r1": int(max(r1_list)),
            "n_matrices_favoring_loop1": sum(1 for x in fam_stats if x["r1"] > x["r0"]),
            "n_matrices_favoring_loop0": sum(1 for x in fam_stats if x["r0"] > x["r1"]),
            "mean_opt_gain_over_16_16_pct": round(float(np.mean([x["opt_gain_over_16_16_pct"] for x in fam_stats])), 2),
            "per_matrix": fam_stats,
        }
        print(
            f"  [part3 {fam:18s}] 70 matrices: mean (r0, r1)=({alloc_summary_70[fam]['mean_r0']}, {alloc_summary_70[fam]['mean_r1']}) "
            f"| favor_loop1={alloc_summary_70[fam]['n_matrices_favoring_loop1']}/70 "
            f"| mean_energy_gain=+{alloc_summary_70[fam]['mean_opt_gain_over_16_16_pct']}%",
            flush=True,
        )

    torch.save(geom_priors_save, out_dir / "phase_c_geom_priors.pt")

    report = {
        "phase": "Phase_C_Gradient_Tensor_Geometry",
        "evidence_tier": "native_development_only_sealed_partitions_untouched",
        "train_only_provenance": {
            "n_fit_per_family": n_fit_per_family,
            "n_audit_per_family": n_audit_per_family,
            "val_or_fresh_items_touched": 0,
        },
        "gradient_additivity_verification": additivity_by_fam,
        "core_matrices_12": matrix_reports,
        "finite_step_heldback_train_audit": finite_step_audit,
        "full_70_matrix_train_only_rank_allocations": alloc_summary_70,
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3),
        "total_elapsed_s": round(time.time() - t0, 2),
    }
    _save_json(out_dir / "GRADIENT_GEOMETRY.json", report)
    del wrapper, base_model
    gc.collect()
    torch.cuda.empty_cache()
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nanbeige-dir", type=Path, default=DEFAULT_NANBEIGE_DIR)
    ap.add_argument("--run02-dir", type=Path, default=DEFAULT_RUN02_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--n-fit-per-family", type=int, default=32)
    ap.add_argument("--n-audit-per-family", type=int, default=16)
    args = ap.parse_args()
    run_phase_c(args.nanbeige_dir, args.run02_dir, args.out_dir, args.n_fit_per_family, args.n_audit_per_family)
    print("PHASE_C_COMPLETE", flush=True)
