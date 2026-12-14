"""Priority 3: Gradient Geometry & Curvature-Sensitive Scaling in the Positive-Gain Multi-Round SimPO Regime.

Priority families: constraint_order (E0) and syllogism_fol (E1).
Exact matched contract across all arms in a (family, seed) block:
  - Exact same BPD top-10 layers (V2_EXPERT_LAYERS[0] / [1]).
  - Exact same trainable parameters (22,577,152):
      adapters: decoupled (16, 16) OR tied (32) == 21,790,720 params
      bridge_mlp: ENABLED (w_down + w_up == 786,432 params)
      bridge_gamma: DISABLED & FROZEN (0 trainable params)
      loop1_gates: DISABLED (0 trainable params)
  - Train-only V_grad priors:
      decoupled: top-16 right singular vectors of (g0, g1)
      tied:      top-32 right singular vectors of g_tied = g0 + g1
  - Train-only curvature-sensitive layerwise step scaling (1D train_audit line search + finite-diff curvature per layer,
    particularly damping high-curvature boundary layer L21).
  - Shared verified trace pool (v2 compact constraint traces + verified syllogism traces + ONCE-generated Base STaR/SimPO
    positive/negative pools) and IDENTICAL deterministic minibatch stream, token counts, and 3-round schedule:
      constraint_order: 130 / 80 / 60 updates (lr 1.7e-4 / 7.0e-5 / 3.0e-5)
      syllogism_fol:     80 / 55 / 40 updates (lr 1.1e-4 / 5.0e-5 / 2.5e-5)
  - Separate evaluation of BOTH fixed-final (end of R3) AND predeclared val-selected (best R1..R3 on nan_theta02 val)
    checkpoints on fresh disjoint p3_eval worlds (64 worlds x 2 forms + 32 fresh OOD worlds), benchmarked against Base and full_v2.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..nan_theta02.logic_evals import check_answer, extract_answer
from ..nan_theta02.nanbeige_deep_mod import TARGET_PROJS, format_logic_prompt, load_nanbeige43_bf16
from ..nan_theta02.proof_traces import build_computable_proof_trace
from ..nan_theta02.stats_evalmath import exact_mcnemar_two_sided, holm_bonferroni
from ..nan_theta03.fresh_worlds import FreshItem, verify_proof_validity
from ..nan_theta03.geometry import paired_score
from ..nan_theta03.harness import (
    DissectableNanbeigeWrapper,
    adapter_dose_report,
    capture_last_token_states,
    load_router_from_json,
    sha256_file,
    summarize_telemetry_vs_base,
)
from ..nan_theta03.phase_a_dissect import V2_EXPERT_LAYERS
from ..nan_theta03.phase_c_geometry import _collect_loop_gradients_for_subset, _exact_right_spectrum_gpu
from .phase_p2_sequential import LockedP1RouterRuntime
from .worlds04 import load_worlds04

PRIORITY_FAMILIES: Tuple[str, ...] = ("constraint_order", "syllogism_fol")
FAM_TO_CID: Dict[str, int] = {"constraint_order": 0, "syllogism_fol": 1}

ROUND_SCHEDULES: Dict[str, List[Dict[str, Any]]] = {
    "constraint_order": [
        {"round": 1, "steps": 130, "lr": 1.7e-4, "use_simpo": False},
        {"round": 2, "steps": 80, "lr": 7.0e-5, "use_simpo": True},
        {"round": 3, "steps": 60, "lr": 3.0e-5, "use_simpo": True},
    ],
    "syllogism_fol": [
        {"round": 1, "steps": 80, "lr": 1.1e-4, "use_simpo": False},
        {"round": 2, "steps": 55, "lr": 5.0e-5, "use_simpo": True},
        {"round": 3, "steps": 40, "lr": 2.5e-5, "use_simpo": True},
    ],
}


def _save_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _tokenize_pair(tokenizer, prompt: str, target: str, max_target_tokens: int = 240) -> Tuple[torch.Tensor, int, int]:
    fmt = format_logic_prompt(tokenizer, prompt, disable_thinking=True)
    p_ids = tokenizer.encode(fmt, add_special_tokens=False)
    t_ids = tokenizer.encode(target.strip(), add_special_tokens=False)[:max_target_tokens]
    eos_id = int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else 1
    if not t_ids or t_ids[-1] != eos_id:
        t_ids = t_ids + [eos_id]
    ids = torch.tensor([p_ids + t_ids], dtype=torch.long)
    return ids, len(p_ids), len(t_ids)


def _nll_and_avg_logp(
    wrapper: DissectableNanbeigeWrapper,
    ids_cpu: torch.Tensor,
    p_len: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    ids = ids_cpu.to(device)
    h_all = wrapper.forward(ids, attention_mask=None, kv_cache=None, return_hidden_only=True)
    h_sup = h_all[:, p_len - 1 : -1, :]
    t_sup = ids[:, p_len:]
    lg_sup = wrapper.base_model.lm_head(h_sup)
    nll = F.cross_entropy(lg_sup.reshape(-1, lg_sup.shape[-1]).float(), t_sup.reshape(-1))
    avg_logp = -nll
    del ids, h_all, h_sup, lg_sup
    return nll, avg_logp


# ---------------------------------------------------------------------------
# 1. Shared Verified Base-Generated STaR / SimPO Pool (Generated ONCE, train-only!)
# ---------------------------------------------------------------------------

def get_or_build_shared_p3_pool(
    wrapper: DissectableNanbeigeWrapper,
    tokenizer,
    run02_dir: Path,
    out_dir: Path,
    max_new_tokens: int = 320,
    batch_size: int = 8,
) -> Dict[str, Any]:
    pool_path = out_dir / "p3_shared_train_pool.json"
    if pool_path.is_file():
        print("[p3] Loaded cached shared train-only trace & Base STaR/SimPO pool.", flush=True)
        return json.loads(pool_path.read_text(encoding="utf-8"))

    print("[p3] Building shared train-only v2 trace + Base STaR/SimPO pool (ONCE for all arms)...", flush=True)
    hist_ds = json.loads((run02_dir / "dataset_frozen.json").read_text(encoding="utf-8"))
    uni_v2 = json.loads((run02_dir / "unified_train_traces_v2.json").read_text(encoding="utf-8"))
    base_tr_rows = json.loads((run02_dir / "preds_base_train.json").read_text(encoding="utf-8"))
    base_tr_map = {r["id"]: r for r in base_tr_rows}

    wrapper.uninstall_modifications()
    wrapper.eval()
    pool_out: Dict[str, Any] = {"families": {}}

    for fam in PRIORITY_FAMILIES:
        tr_rows = [r for r in hist_ds["splits"]["train"] if r["family"] == fam]
        # 1. Greedy Base rollout on any train item not already in preds_base_train.json (gives exact Base negative pool!)
        need_greedy = [r for r in tr_rows if r["item_id"] not in base_tr_map]
        greedy_map: Dict[str, Tuple[bool, str]] = {}
        for r in tr_rows:
            if r["item_id"] in base_tr_map:
                br = base_tr_map[r["item_id"]]
                greedy_map[r["item_id"]] = (bool(br["correct"]), str(br.get("output", "")))
        if need_greedy:
            outs = wrapper.generate_batched(
                tokenizer, [str(r["prompt"]) for r in need_greedy],
                max_new_tokens=max_new_tokens, batch_size=batch_size, disable_thinking=True, temperature=0.0,
            )
            for r, txt in zip(need_greedy, outs):
                ok = check_answer(fam, extract_answer(fam, txt), str(r["answer"]))
                greedy_map[r["item_id"]] = (bool(ok), txt)

        neg_pairs: Dict[str, str] = {}
        failed_rows = []
        for r in tr_rows:
            ok, txt = greedy_map[r["item_id"]]
            if (not ok) and txt.strip():
                neg_pairs[r["item_id"]] = txt.strip()
                failed_rows.append(r)

        # 2. Harvest ONCE Base-generated self-verified STaR traces on up to 64 greedy-failed train items (2 temp=0.65 seeds)
        star_traces: Dict[str, str] = {}
        hard_rows = failed_rows[:64]
        if hard_rows:
            for tseed in (401, 409):
                rem = [r for r in hard_rows if r["item_id"] not in star_traces]
                if not rem:
                    break
                cands = wrapper.generate_batched(
                    tokenizer, [str(r["prompt"]) for r in rem],
                    max_new_tokens=max_new_tokens, batch_size=batch_size, disable_thinking=True,
                    temperature=0.65, seed=40400 + tseed + (0 if fam == "constraint_order" else 1000),
                )
                for r, txt in zip(rem, cands):
                    if check_answer(fam, extract_answer(fam, txt), str(r["answer"])) and "FINAL:" in txt.upper():
                        star_traces[r["item_id"]] = txt.strip()

        # 3. Assemble unified positive trace per item:
        #    - constraint_order: v2 compact latent direct-ordering trace (`r["trace"]`)!
        #    - syllogism_fol: v2 unified verified trace (Base native CoT or atomic proof trace)!
        entries = []
        for r in tr_rows:
            iid = str(r["item_id"])
            if fam == "constraint_order":
                pos_trace = str(r["trace"]).strip()
            else:
                pos_trace = str(uni_v2.get(iid, r["trace"])).strip()
            entries.append(
                {
                    "item_id": iid,
                    "prompt": str(r["prompt"]),
                    "answer": str(r["answer"]),
                    "pos_trace": pos_trace,
                    "star_trace": star_traces.get(iid),
                    "neg_trace": neg_pairs.get(iid),
                    "base_greedy_correct": bool(greedy_map[iid][0]),
                }
            )
        pool_out["families"][fam] = {
            "n_train": len(entries),
            "n_base_greedy_correct": sum(1 for e in entries if e["base_greedy_correct"]),
            "n_neg_pairs": sum(1 for e in entries if e["neg_trace"] is not None),
            "n_star_harvested": sum(1 for e in entries if e["star_trace"] is not None),
            "entries": entries,
        }
        print(
            f"  [p3 pool {fam:18s}] n={len(entries)} | base_ok={pool_out['families'][fam]['n_base_greedy_correct']} "
            f"| negs={pool_out['families'][fam]['n_neg_pairs']} | star={pool_out['families'][fam]['n_star_harvested']}",
            flush=True,
        )

    _save_json(pool_path, pool_out)
    return pool_out


# ---------------------------------------------------------------------------
# 2. Train-Only V_grad Priors (Decoupled 16/16 + Tied 32 from g_tied) & Curvature Line Search!
# ---------------------------------------------------------------------------

def get_or_build_p3_priors_and_curvature(
    wrapper: DissectableNanbeigeWrapper,
    tokenizer,
    shared_pool: Dict[str, Any],
    out_dir: Path,
    n_fit: int = 48,
    n_audit: int = 16,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    priors_pt = out_dir / "p3_vgrad_priors.pt"
    audit_json = out_dir / "p3_vgrad_and_curvature_audit.json"
    if priors_pt.is_file() and audit_json.is_file():
        print("[p3] Loaded cached train-only V_grad priors (decoupled + tied) and curvature scaling.", flush=True)
        return torch.load(priors_pt, map_location="cpu", weights_only=True), json.loads(audit_json.read_text(encoding="utf-8"))

    print("[p3] Computing train-only V_grad (decoupled 16/16 + tied 32 from g_tied) & layerwise curvature line search...", flush=True)
    wrapper.uninstall_modifications()
    wrapper.eval()
    priors_save: Dict[str, Any] = {}
    audit_save: Dict[str, Any] = {"n_fit": n_fit, "n_audit": n_audit, "families": {}}

    for fam in PRIORITY_FAMILIES:
        cid = FAM_TO_CID[fam]
        layers = list(V2_EXPERT_LAYERS[cid])
        entries = shared_pool["families"][fam]["entries"]
        fit_pairs = [(e["prompt"], e["pos_trace"]) for e in entries[:n_fit]]
        audit_pairs = [(e["prompt"], e["pos_trace"]) for e in entries[n_fit : n_fit + n_audit]]

        all_70_keys = [
            f"model.layers.{li}.{'self_attn' if p in ('q_proj', 'k_proj', 'v_proj', 'o_proj') else 'mlp'}.{p}.weight"
            for li in layers
            for p in TARGET_PROJS
        ]

        bases_decoupled: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        bases_tied: Dict[str, torch.Tensor] = {}
        per_matrix_audit: List[Dict[str, Any]] = []
        g1_down_by_layer: Dict[int, torch.Tensor] = {}

        for chunk_i in range(0, len(all_70_keys), 35):
            chunk_keys = all_70_keys[chunk_i : chunk_i + 35]
            g_chunk, _ = _collect_loop_gradients_for_subset(wrapper, tokenizer, fit_pairs, chunk_keys, verify_additivity=False)
            for k in chunk_keys:
                g0, g1 = g_chunk[k]
                g_tied = g0 + g1  # Exact gradient of tied weights!
                s0, V0, e0 = _exact_right_spectrum_gpu([g0], top_k=16)
                s1, V1, e1 = _exact_right_spectrum_gpu([g1], top_k=16)
                st, Vt, et = _exact_right_spectrum_gpu([g_tied], top_k=32)

                bases_decoupled[k] = (V0[:16].half(), V1[:16].half())
                bases_tied[k] = Vt[:32].half()

                if k.endswith(".mlp.down_proj.weight"):
                    li = int(k.split(".")[2])
                    g1_down_by_layer[li] = g1.clone()

                out_f, in_f = g0.shape
                per_matrix_audit.append(
                    {
                        "key": k,
                        "shape": [int(out_f), int(in_f)],
                        "params_decoupled_16_16": int(32 * (in_f + out_f)),
                        "params_tied_32": int(32 * (in_f + out_f)),
                        "decoupled_l0_top16_cap_frac": round(float(np.sum(s0[:16])) / max(e0, 1e-12), 5),
                        "decoupled_l1_top16_cap_frac": round(float(np.sum(s1[:16])) / max(e1, 1e-12), 5),
                        "tied_top32_cap_frac": round(float(np.sum(st[:32])) / max(et, 1e-12), 5),
                    }
                )
            del g_chunk
            gc.collect()
            torch.cuda.empty_cache()

        # Train-only curvature-sensitive layerwise line search on held-back train_audit (NEVER val or eval!)
        device = next(wrapper.base_model.parameters()).device
        tok_audit = [_tokenize_pair(tokenizer, pr, tr) for pr, tr in audit_pairs]

        def _eval_train_audit_nll(
            target_layer: Optional[int],
            a_mat: Optional[torch.Tensor] = None,
            b_mat: Optional[torch.Tensor] = None,
        ) -> float:
            if target_layer is not None and a_mat is not None and b_mat is not None:
                tkey = f"model.layers.{target_layer}.mlp.down_proj.weight"
                r_use = int(a_mat.shape[0])
                if tkey not in wrapper.adapters:
                    wrapper.uninstall_modifications()
                    wrapper.install_flex_modifications(
                        selected_layers=[target_layer], ranks_by_key={tkey: (0, r_use)}, default_ranks=(0, 0),
                        alpha=float(r_use), adapter_mode="loop_decoupled", enable_bridge=False, enable_loop1_gates=False, seed=1,
                    )
                mod = wrapper.adapters[tkey]
                with torch.no_grad():
                    mod.lora_A[1].copy_(a_mat.to(mod.lora_A[1].device))
                    mod.lora_B[1].copy_(b_mat.to(mod.lora_B[1].device))
            else:
                wrapper.uninstall_modifications()
            losses = []
            with torch.inference_mode():
                for ids_c, pl, _tl in tok_audit:
                    nll, _ = _nll_and_avg_logp(wrapper, ids_c, pl, device)
                    losses.append(float(nll.item()))
            return float(np.mean(losses))

        base_aud_nll = _eval_train_audit_nll(None)
        eps_grid = [0.02, 0.05, 0.10, 0.18, 0.30, 0.45]
        layer_curv: Dict[int, Dict[str, Any]] = {}
        opt_eps_list = []

        for li in layers:
            g1_m = g1_down_by_layer[li]
            tkey = f"model.layers.{li}.mlp.down_proj.weight"
            V16 = bases_decoupled[tkey][1].float()
            q, _ = torch.linalg.qr(V16.T, mode="reduced")  # [in_f, r_use], q^T q = I
            b_raw = -(g1_m.float() @ q)  # [out_f, r_use]; ||b_raw @ q^T||_F == ||b_raw||_F exactly!
            b_unit = b_raw / max(float(b_raw.norm().item()), 1e-12)
            a_unit = q.T.contiguous()

            curve = {}
            best_eps = 0.02
            best_drop = -1e9
            for eps in eps_grid:
                nll_e = _eval_train_audit_nll(li, a_unit, b_unit * eps)
                drop = base_aud_nll - nll_e
                curve[str(eps)] = round(drop, 6)
                if drop > best_drop:
                    best_drop = drop
                    best_eps = eps
            # Finite-difference 2nd derivative (curvature) along steepest-descent direction at h = 0.08
            h_fd = 0.08
            nll_p = _eval_train_audit_nll(li, a_unit, b_unit * h_fd)
            nll_m = _eval_train_audit_nll(li, a_unit, -b_unit * h_fd)
            wrapper.uninstall_modifications()
            kappa = max(0.0, (nll_p + nll_m - 2.0 * base_aud_nll) / (h_fd * h_fd))
            layer_curv[li] = {
                "opt_eps_train_audit": best_eps,
                "best_nll_drop_train_audit": round(best_drop, 6),
                "directional_curvature_kappa": round(kappa, 4),
                "line_search_nll_drops": curve,
            }
            opt_eps_list.append(best_eps)

        # Derive frozen train-only layerwise LR multipliers from inverse sqrt(curvature) & opt_eps!
        # High-curvature boundary layers (like L21) automatically get damped; well-conditioned layers keep ~1.0x!
        kappas = [max(layer_curv[li]["directional_curvature_kappa"], 0.1) for li in layers]
        med_k = float(np.median(kappas))
        med_eps = float(np.median(opt_eps_list))
        layer_lr_scales: Dict[int, float] = {}
        for li in layers:
            k_li = max(layer_curv[li]["directional_curvature_kappa"], 0.1)
            # Geometric blend of curvature-normalized step sqrt(med_k / k_li) and line-search ratio (opt_eps / med_eps)
            raw_scale = math.sqrt(math.sqrt(med_k / k_li) * (layer_curv[li]["opt_eps_train_audit"] / max(med_eps, 1e-4)))
            scale = float(min(1.35, max(0.25, raw_scale)))
            layer_lr_scales[li] = round(scale, 4)
            layer_curv[li]["frozen_lr_scale"] = layer_lr_scales[li]
        print(f"  [p3 curv {fam:18s}] base_aud_nll={base_aud_nll:.5f} | scales={layer_lr_scales}", flush=True)

        priors_save[fam] = {
            "layers": layers,
            "bases_decoupled": bases_decoupled,
            "bases_tied": bases_tied,
            "layer_lr_scales": layer_lr_scales,
        }
        audit_save["families"][fam] = {
            "layers": layers,
            "base_train_audit_nll": round(base_aud_nll, 6),
            "mean_decoupled_l0_cap": round(float(np.mean([x["decoupled_l0_top16_cap_frac"] for x in per_matrix_audit])), 5),
            "mean_decoupled_l1_cap": round(float(np.mean([x["decoupled_l1_top16_cap_frac"] for x in per_matrix_audit])), 5),
            "mean_tied_top32_cap": round(float(np.mean([x["tied_top32_cap_frac"] for x in per_matrix_audit])), 5),
            "layerwise_curvature_train_only": {str(li): v for li, v in layer_curv.items()},
            "layer_lr_scales": {str(li): v for li, v in layer_lr_scales.items()},
            "per_matrix_costs": per_matrix_audit,
        }

    torch.save(priors_save, priors_pt)
    _save_json(audit_json, audit_save)
    return priors_save, audit_save


# ---------------------------------------------------------------------------
# 3. Matched 3-Round Positive-Gain Trainer (Exact Param/Token/Stream Match!)
# ---------------------------------------------------------------------------

def _install_p3_arm(
    wrapper: DissectableNanbeigeWrapper,
    arm_id: str,
    fam: str,
    priors: Dict[str, Any],
    seed: int,
) -> Tuple[List[Dict[str, Any]], int]:
    """Install exact-parameter-matched P3 architecture: bridge_mlp ON, bridge_gamma OFF & frozen, loop1_gates OFF."""
    pf = priors[fam]
    layers = list(pf["layers"])
    is_tied = "TIED" in arm_id
    use_vgrad = "VGRAD" in arm_id
    use_curv = "CURV" in arm_id
    lr_scales: Dict[int, float] = pf["layer_lr_scales"]

    if is_tied:
        init_b = {k: (v.float(), None) for k, v in pf["bases_tied"].items()} if use_vgrad else None
        ranks = (32, 32)
        mode = "tied"
    else:
        init_b = {k: (v0.float(), v1.float()) for k, (v0, v1) in pf["bases_decoupled"].items()} if use_vgrad else None
        ranks = (16, 16)
        mode = "loop_decoupled"

    wrapper.install_flex_modifications(
        selected_layers=layers,
        ranks_by_key=None,
        default_ranks=ranks,
        alpha=32.0,
        adapter_mode=mode,
        enable_bridge=True,
        bridge_dim=128,
        enable_loop1_gates=False,
        init_bases=init_b,
        init_mode="orthonormal",
        seed=seed,
    )
    # CRITICAL PROTOCOL REQUIREMENT: bridge_mlp ON, bridge_gamma OFF & frozen, loop1_gates OFF!
    assert wrapper.bridge is not None
    wrapper.bridge.gamma.requires_grad_(False)
    with torch.no_grad():
        wrapper.bridge.gamma.zero_()
    wrapper.set_component_toggles(
        loop0_adapters=True, loop1_adapters=True, bridge_gamma=False, bridge_mlp=True, loop1_gates=False
    )

    # Build optimizer param groups (per-layer LR scaling when use_curv=True, uniform 1.0 otherwise)
    groups_by_scale: Dict[float, List[nn.Parameter]] = defaultdict(list)
    for k, mod in wrapper.adapters.items():
        li = int(k.split(".")[2])
        sc = float(lr_scales[li]) if use_curv else 1.0
        for p in list(mod.lora_A.parameters()) + list(mod.lora_B.parameters()):
            if p.numel() > 0:
                groups_by_scale[sc].append(p)
    # Bridge MLP parameters (w_down, w_up ONLY — never gamma!)
    for p in (wrapper.bridge.w_down.weight, wrapper.bridge.w_up.weight):
        groups_by_scale[1.0].append(p)

    param_groups = [{"params": ps, "lr_mult": sc, "weight_decay": 0.01} for sc, ps in sorted(groups_by_scale.items())]
    n_trainable = sum(p.numel() for pg in param_groups for p in pg["params"])
    return param_groups, n_trainable


def _eval_p3_checkpoint(
    wrapper: DissectableNanbeigeWrapper,
    tokenizer,
    eval_items: Sequence[FreshItem],
    ood_items: Sequence[FreshItem],
    p1_eval_routed: Sequence[bool],
    orig_eval_routed: Sequence[bool],
    p1_ood_routed: Sequence[bool],
    base_eval_preds: Dict[str, str],
    base_ood_preds: Dict[str, str],
    max_new_tokens: int = 320,
    batch_size: int = 8,
) -> Dict[str, Any]:
    wrapper.eval()
    direct_outs = wrapper.generate_batched(
        tokenizer, [it.prompt for it in eval_items],
        max_new_tokens=max_new_tokens, batch_size=batch_size, disable_thinking=True, temperature=0.0,
    )
    ood_routed_idx = [i for i, fl in enumerate(p1_ood_routed) if fl]
    ood_gen_map: Dict[int, str] = {}
    if ood_routed_idx:
        ood_gens = wrapper.generate_batched(
            tokenizer, [ood_items[i].prompt for i in ood_routed_idx],
            max_new_tokens=max_new_tokens, batch_size=batch_size, disable_thinking=True, temperature=0.0,
        )
        ood_gen_map = dict(zip(ood_routed_idx, ood_gens))
    ood_ok = [
        int(verify_proof_validity(it, ood_gen_map.get(i, base_ood_preds[it.item_id]))["answer_correct"])
        for i, it in enumerate(ood_items)
    ]
    direct_rows, p1_itt_rows, orig_itt_rows = [], [], []
    for i, it in enumerate(eval_items):
        od = direct_outs[i]
        pvd = verify_proof_validity(it, od)
        direct_rows.append(
            {
                "id": it.item_id, "world": it.world_id, "family": it.family, "form": it.form,
                "gold": it.answer, "pred": pvd["pred"], "correct": bool(pvd["answer_correct"]),
                "proof_valid": bool(pvd["proof_valid"]), "output": od,
            }
        )
        for flag, tgt_list in ((p1_eval_routed[i], p1_itt_rows), (orig_eval_routed[i], orig_itt_rows)):
            out_r = od if flag else base_eval_preds[it.item_id]
            pvr = pvd if flag else verify_proof_validity(it, out_r)
            tgt_list.append(
                {
                    "id": it.item_id, "world": it.world_id, "family": it.family, "form": it.form,
                    "gold": it.answer, "pred": pvr["pred"], "correct": bool(pvr["answer_correct"]),
                    "proof_valid": bool(pvr["proof_valid"]), "routed_to_expert": bool(flag), "output": out_r,
                }
            )

    def _agg(rows):
        c = [int(r["correct"]) for r in rows if r["form"] == "canonical"]
        p = [int(r["correct"]) for r in rows if r["form"] == "paraphrase"]
        pv_c = [int(r["proof_valid"]) for r in rows if r["form"] == "canonical"]
        pv_p = [int(r["proof_valid"]) for r in rows if r["form"] == "paraphrase"]
        return {
            "canonical_acc": round(float(np.mean(c)), 5),
            "paraphrase_acc": round(float(np.mean(p)), 5),
            "combined_acc": round(float(np.mean(c + p)), 5),
            "canonical_pv": round(float(np.mean(pv_c)), 5),
            "paraphrase_pv": round(float(np.mean(pv_p)), 5),
        }

    return {
        "direct": _agg(direct_rows),
        "p1_routed_itt": {**_agg(p1_itt_rows), "ood_p1_routed_acc": round(float(np.mean(ood_ok)), 5), "ood_false_act_count": len(ood_routed_idx)},
        "orig_routed_itt": _agg(orig_itt_rows),
        "direct_rows": direct_rows,
        "p1_itt_rows": p1_itt_rows,
        "orig_itt_rows": orig_itt_rows,
    }


def _train_and_eval_p3_run(
    arm_id: str,
    fam: str,
    seed: int,
    wrapper: DissectableNanbeigeWrapper,
    tokenizer,
    priors: Dict[str, Any],
    tok_pool: Sequence[Dict[str, Any]],
    round_streams: Sequence[Sequence[int]],
    val_items: Sequence[FreshItem],
    eval_items: Sequence[FreshItem],
    ood_items: Sequence[FreshItem],
    p1_eval_routed: Sequence[bool],
    orig_eval_routed: Sequence[bool],
    p1_ood_routed: Sequence[bool],
    calib_prompts: Sequence[str],
    base_calib_states: Dict[str, torch.Tensor],
    base_eval_preds: Dict[str, str],
    base_ood_preds: Dict[str, str],
    grad_accum: int = 4,
    max_new_tokens: int = 320,
    eval_batch_size: int = 8,
    save_ckpt_path: Optional[Path] = None,
) -> Dict[str, Any]:
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.cuda.reset_peak_memory_stats()

    wrapper.uninstall_modifications()
    wrapper.gradient_checkpointing = True
    param_groups, n_trainable = _install_p3_arm(wrapper, arm_id, fam, priors, seed)
    all_params = [p for pg in param_groups for p in pg["params"]]
    sft_only = "SFTONLY" in arm_id
    device = next(wrapper.base_model.parameters()).device

    sched_rounds = ROUND_SCHEDULES[fam]
    total_ctx_toks = 0
    total_sup_toks = 0
    total_neg_pairs_used = 0
    total_updates = 0
    round_logs = []

    best_val_acc = -1.0
    best_val_round = 1
    best_val_sd: Optional[Dict[str, torch.Tensor]] = None

    t_train0 = time.time()
    for r_idx, rcfg in enumerate(sched_rounds):
        n_steps = int(rcfg["steps"])
        base_lr = float(rcfg["lr"])
        do_simpo = bool(rcfg["use_simpo"]) and (not sft_only)
        stream = round_streams[r_idx]

        # Fresh AdamW per round (matching LoopMoLE v2's 3-round cosine recipe!)
        opt = torch.optim.AdamW(
            [{"params": pg["params"], "lr": base_lr * pg["lr_mult"], "weight_decay": 0.01} for pg in param_groups],
            betas=(0.9, 0.95),
        )
        warmup = min(10, max(1, n_steps // 8))

        def _lr_factor(step: int) -> float:
            if step < warmup:
                return float(step + 1) / float(warmup)
            prog = float(step - warmup) / max(float(n_steps - warmup), 1.0)
            return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))

        wrapper.train()
        wrapper.gradient_checkpointing = True
        r_losses, r_closses = [], []
        ptr = 0
        t_r0 = time.time()

        for step in range(n_steps):
            fac = _lr_factor(step)
            for pg, meta_pg in zip(opt.param_groups, param_groups):
                pg["lr"] = base_lr * meta_pg["lr_mult"] * fac
            opt.zero_grad(set_to_none=True)
            step_l = 0.0
            step_cl = 0.0

            for _ga in range(grad_accum):
                e = tok_pool[stream[ptr]]
                ptr += 1
                ids_pos, p_len, t_len = e["pos_tok"]
                total_ctx_toks += int(ids_pos.shape[1])
                total_sup_toks += int(t_len)

                neg_tok = e["neg_tok"] if do_simpo else None
                neg_lp_val = None
                if neg_tok is not None:
                    with torch.no_grad():
                        _, nlp_ng = _nll_and_avg_logp(wrapper, neg_tok[0], neg_tok[1], device)
                        neg_lp_val = float(nlp_ng.item())

                nll_pos, pos_lp = _nll_and_avg_logp(wrapper, ids_pos, p_len, device)
                margin_term = torch.zeros((), dtype=torch.float32, device=device)
                simpo_w = 0.0
                if neg_lp_val is not None:
                    total_neg_pairs_used += 1
                    beta, coeff, mrg = 2.0, 0.22, 0.4
                    plp_v = float(pos_lp.detach().item())
                    z_m = min(max(beta * (neg_lp_val - plp_v) + mrg, -20.0), 20.0)
                    step_cl += float(coeff * math.log1p(math.exp(z_m))) / float(grad_accum)
                    sig = 1.0 / (1.0 + math.exp(-z_m))
                    w_grad = coeff * beta * sig
                    margin_term = -w_grad * pos_lp
                    if sig > 0.05:
                        simpo_w = w_grad

                ((nll_pos + margin_term) / float(grad_accum)).backward()
                step_l += float(nll_pos.item()) / float(grad_accum)
                del nll_pos, pos_lp, margin_term

                if simpo_w > 0.0 and neg_tok is not None:
                    _, nlp_g = _nll_and_avg_logp(wrapper, neg_tok[0], neg_tok[1], device)
                    ((simpo_w * nlp_g) / float(grad_accum)).backward()
                    del nlp_g

            torch.nn.utils.clip_grad_norm_(all_params, 1.0)
            opt.step()
            total_updates += 1
            r_losses.append(step_l)
            if step_cl > 0.0:
                r_closses.append(step_cl)
            if (step + 1) % 20 == 0 and torch.cuda.memory_reserved() > 12_500_000_000:
                torch.cuda.empty_cache()

        del opt
        torch.cuda.empty_cache()

        # Evaluate on authorized nan_theta02 val (for val_selected tracking ONLY — no rollback altering trajectory!)
        wrapper.eval()
        wrapper.gradient_checkpointing = False
        val_outs = wrapper.generate_batched(
            tokenizer, [it.prompt for it in val_items],
            max_new_tokens=max_new_tokens, batch_size=eval_batch_size, disable_thinking=True, temperature=0.0,
        )
        val_acc = float(np.mean([verify_proof_validity(it, o)["answer_correct"] for it, o in zip(val_items, val_outs)]))
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_val_round = r_idx + 1
            best_val_sd = wrapper.save_adapter_state_dict()

        round_logs.append(
            {
                "round": r_idx + 1,
                "steps": n_steps,
                "lr": base_lr,
                "simpo_active": do_simpo,
                "loss_start": round(float(np.mean(r_losses[: max(1, len(r_losses) // 5)])), 5),
                "loss_end": round(float(np.mean(r_losses[-max(1, len(r_losses) // 5) :])), 5),
                "mean_simpo_loss": round(float(np.mean(r_closses)), 5) if r_closses else 0.0,
                "val_acc": round(val_acc, 5),
                "elapsed_s": round(time.time() - t_r0, 2),
            }
        )
        print(
            f"    [{arm_id:24s} {fam:16s} s{seed} R{r_idx+1}] loss={round_logs[-1]['loss_end']:.4f} "
            f"simpo={round_logs[-1]['mean_simpo_loss']:.4f} val={val_acc:.4f} ({round_logs[-1]['elapsed_s']}s)",
            flush=True,
        )

    torch.cuda.synchronize()
    train_elapsed = time.time() - t_train0
    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)

    # Save fixed-final state & measure delivered dose + train-only calib telemetry
    final_sd = wrapper.save_adapter_state_dict()
    dose_final = adapter_dose_report(wrapper)
    calib_st = capture_last_token_states(wrapper, tokenizer, calib_prompts, batch_size=8, disable_thinking=True)
    calib_tel = summarize_telemetry_vs_base(calib_st, base_calib_states)
    del calib_st

    if save_ckpt_path is not None:
        torch.save(final_sd, save_ckpt_path)

    # Evaluate FIXED-FINAL checkpoint on fresh P3 eval
    t_ev0 = time.time()
    eval_final = _eval_p3_checkpoint(
        wrapper, tokenizer, eval_items, ood_items, p1_eval_routed, orig_eval_routed, p1_ood_routed,
        base_eval_preds, base_ood_preds, max_new_tokens=max_new_tokens, batch_size=eval_batch_size,
    )

    # Evaluate VAL-SELECTED checkpoint separately (reuse if best_val_round == 3!)
    if best_val_round == len(sched_rounds) or best_val_sd is None:
        eval_val_sel = eval_final
        dose_val_sel = dose_final
    else:
        wrapper.load_adapter_state_dict(best_val_sd)
        dose_val_sel = adapter_dose_report(wrapper)
        eval_val_sel = _eval_p3_checkpoint(
            wrapper, tokenizer, eval_items, ood_items, p1_eval_routed, orig_eval_routed, p1_ood_routed,
            base_eval_preds, base_ood_preds, max_new_tokens=max_new_tokens, batch_size=eval_batch_size,
        )
    eval_elapsed = time.time() - t_ev0

    del all_params, param_groups, final_sd, best_val_sd
    wrapper.uninstall_modifications()
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "arm": arm_id,
        "family": fam,
        "seed": seed,
        "compute": {
            "total_updates": total_updates,
            "grad_accum": grad_accum,
            "trainable_params": n_trainable,
            "total_context_tokens": total_ctx_toks,
            "nonpadding_supervised_tokens": total_sup_toks,
            "simpo_neg_pairs_evaluated": total_neg_pairs_used,
            "train_elapsed_s": round(train_elapsed, 2),
            "eval_elapsed_s": round(eval_elapsed, 2),
            "total_elapsed_s": round(time.time() - t0, 2),
            "peak_vram_gib": round(peak_vram, 3),
        },
        "rounds": round_logs,
        "best_val_round": best_val_round,
        "best_val_acc": round(best_val_acc, 5),
        "delivered_dose_final": dose_final,
        "delivered_dose_val_selected": dose_val_sel,
        "calib_telemetry_vs_base": calib_tel,
        "metrics_fixed_final": {k: eval_final[k] for k in ("direct", "p1_routed_itt", "orig_routed_itt")},
        "metrics_val_selected": {k: eval_val_sel[k] for k in ("direct", "p1_routed_itt", "orig_routed_itt")},
        "fixed_final_direct_rows": eval_final["direct_rows"],
        "fixed_final_p1_itt_rows": eval_final["p1_itt_rows"],
        "val_selected_direct_rows": eval_val_sel["direct_rows"],
        "val_selected_p1_itt_rows": eval_val_sel["p1_itt_rows"],
    }


def run_p3(
    nanbeige_dir: Path,
    run02_dir: Path,
    out_dir: Path,
    worlds_path: Path,
    blocks: Sequence[int] = (1, 2, 3),
    max_new_tokens: int = 320,
    eval_batch_size: int = 8,
    deadline_epoch: Optional[float] = None,
) -> Dict[str, Any]:
    print(f"=== PRIORITY 3: POSITIVE-GAIN MULTI-ROUND COMPACT+SIMPO TOURNAMENT (blocks={list(blocks)}) ===", flush=True)
    t_all = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)

    suites = load_worlds04(worlds_path)
    hist_ds = json.loads((run02_dir / "dataset_frozen.json").read_text(encoding="utf-8"))
    orig_router = load_router_from_json(run02_dir / "router_bpd_theta27b_mole_v2_nanbeige.json")
    p1_router = LockedP1RouterRuntime(out_dir / "p1_locked_router.json", out_dir / "p1_locked_router_transforms.npz")

    base_model, tok = load_nanbeige43_bf16(nanbeige_dir, device="cuda")
    wrapper = DissectableNanbeigeWrapper(base_model)
    wrapper.eval()

    # 1. Build/load shared train-only trace+STaR+SimPO pool AND train-only V_grad priors + curvature scales!
    shared_pool = get_or_build_shared_p3_pool(wrapper, tok, run02_dir, out_dir, max_new_tokens, eval_batch_size)
    priors, priors_audit = get_or_build_p3_priors_and_curvature(wrapper, tok, shared_pool, out_dir)

    # 2. Benchmark unmodified BASE and published full_v2 on fresh P3 eval worlds ONCE!
    ref_path = out_dir / "p3_base_and_v2_reference.json"
    ood_items = list(suites["p3_eval_ood"])
    if ref_path.is_file():
        ref_data = json.loads(ref_path.read_text(encoding="utf-8"))
        print("[p3] Loaded cached Base & published full_v2 reference on fresh P3 worlds.", flush=True)
    else:
        print("[p3] Benchmarking Base and published full_v2 on 64 fresh P3 primary worlds (128 items) + 32 OOD...", flush=True)
        ref_data = {"base_preds": {}, "ood_preds": {}, "base_rows": {}, "v2_rows": {}, "summary": {}}
        wrapper.uninstall_modifications()
        ood_outs = wrapper.generate_batched(tok, [it.prompt for it in ood_items], max_new_tokens=max_new_tokens, batch_size=eval_batch_size, disable_thinking=True, temperature=0.0)
        for it, o in zip(ood_items, ood_outs):
            ref_data["ood_preds"][it.item_id] = o
        ref_data["summary"]["ood_base_acc"] = round(float(np.mean([verify_proof_validity(it, o)["answer_correct"] for it, o in zip(ood_items, ood_outs)])), 5)

        for fam in PRIORITY_FAMILIES:
            cid = FAM_TO_CID[fam]
            f_items = [it for it in suites["p3_eval_canonical"] + suites["p3_eval_paraphrase"] if it.family == fam]
            wrapper.uninstall_modifications()
            b_outs = wrapper.generate_batched(tok, [it.prompt for it in f_items], max_new_tokens=max_new_tokens, batch_size=eval_batch_size, disable_thinking=True, temperature=0.0)
            b_rows = []
            for it, o in zip(f_items, b_outs):
                ref_data["base_preds"][it.item_id] = o
                pv = verify_proof_validity(it, o)
                b_rows.append({"id": it.item_id, "world": it.world_id, "family": it.family, "form": it.form, "gold": it.answer, "pred": pv["pred"], "correct": bool(pv["answer_correct"]), "proof_valid": bool(pv["proof_valid"]), "output": o})
            ref_data["base_rows"][fam] = b_rows

            # Published LoopMoLE v2 direct expert evaluation
            v2_sd = torch.load(run02_dir / f"ckpt_bpd_theta27b_mole_v2_nanbeige_E{cid}.pt", map_location="cpu", weights_only=True)
            wrapper.install_flex_modifications(
                selected_layers=V2_EXPERT_LAYERS[cid], default_ranks=(16, 16), alpha=32.0,
                adapter_mode="loop_decoupled", enable_bridge=True, bridge_dim=128, enable_loop1_gates=True, seed=1,
            )
            wrapper.load_adapter_state_dict(v2_sd)
            v2_outs = wrapper.generate_batched(tok, [it.prompt for it in f_items], max_new_tokens=max_new_tokens, batch_size=eval_batch_size, disable_thinking=True, temperature=0.0)
            wrapper.uninstall_modifications()
            v2_rows = []
            for it, o in zip(f_items, v2_outs):
                pv = verify_proof_validity(it, o)
                v2_rows.append({"id": it.item_id, "world": it.world_id, "family": it.family, "form": it.form, "gold": it.answer, "pred": pv["pred"], "correct": bool(pv["answer_correct"]), "proof_valid": bool(pv["proof_valid"]), "output": o})
            ref_data["v2_rows"][fam] = v2_rows

            for tag, rows in (("base", b_rows), ("v2_direct", v2_rows)):
                c = float(np.mean([r["correct"] for r in rows if r["form"] == "canonical"]))
                p = float(np.mean([r["correct"] for r in rows if r["form"] == "paraphrase"]))
                ref_data["summary"][f"{tag}__{fam}"] = {"canonical": round(c, 5), "paraphrase": round(p, 5), "combined": round(0.5 * (c + p), 5)}
            print(f"  [ref {fam:18s}] Base={ref_data['summary'][f'base__{fam}']} | v2={ref_data['summary'][f'v2_direct__{fam}']}", flush=True)
        _save_json(ref_path, ref_data)

    # 3. Pre-tokenize shared train pools, routing masks, val splits, and deterministic minibatch streams!
    p1_ood_acts, _, _ = p1_router.route_prompts(wrapper, tok, [it.prompt for it in ood_items], batch_size=eval_batch_size)
    fam_assets: Dict[str, Any] = {}
    for fam in PRIORITY_FAMILIES:
        cid = FAM_TO_CID[fam]
        exp_lbl = f"E{cid}"
        entries = shared_pool["families"][fam]["entries"]
        # Build flat sample pool: each item contributes its primary pos_trace, PLUS its Base STaR trace if harvested!
        tok_pool = []
        for e in entries:
            neg_t = _tokenize_pair(tok, e["prompt"], e["neg_trace"], max_target_tokens=160) if e["neg_trace"] else None
            tok_pool.append({"item_id": e["item_id"], "pos_tok": _tokenize_pair(tok, e["prompt"], e["pos_trace"], max_target_tokens=240), "neg_tok": neg_t})
            if e["star_trace"] is not None:
                tok_pool.append({"item_id": e["item_id"] + ":star", "pos_tok": _tokenize_pair(tok, e["prompt"], e["star_trace"], max_target_tokens=240), "neg_tok": neg_t})

        val_items = [
            FreshItem(r["item_id"], r["item_id"], r["family"], "val02", "canonical", r["prompt"], r["answer"], r.get("trace", ""), r["fingerprint"], r.get("meta", {}))
            for r in hist_ds["splits"]["val"] if r["family"] == fam
        ]
        f_eval = [it for it in suites["p3_eval_canonical"] + suites["p3_eval_paraphrase"] if it.family == fam]
        orig_r, _ = orig_router.route(wrapper, tok, [it.prompt for it in f_eval])
        p1_r, _, _ = p1_router.route_prompts(wrapper, tok, [it.prompt for it in f_eval], batch_size=eval_batch_size)
        calib_prompts = [it.prompt for it in suites["calib_train_only"] if it.family == fam]
        wrapper.uninstall_modifications()
        base_c_st = capture_last_token_states(wrapper, tok, calib_prompts, batch_size=8, disable_thinking=True)

        fam_assets[fam] = {
            "tok_pool": tok_pool,
            "val_items": val_items,
            "eval_items": f_eval,
            "p1_routed": [a == exp_lbl for a in p1_r],
            "orig_routed": [r == cid for r in orig_r],
            "p1_ood_routed": [a == exp_lbl for a in p1_ood_acts],
            "calib_prompts": calib_prompts,
            "base_calib_states": base_c_st,
        }

    # Exact deterministic minibatch streams per (fam, seed) shared across ALL arms!
    streams: Dict[Tuple[str, int], List[List[int]]] = {}
    for fam in PRIORITY_FAMILIES:
        n_pool = len(fam_assets[fam]["tok_pool"])
        for sd in (30391, 30491):
            rng = random.Random(sd + (0 if fam == "constraint_order" else 10000))
            r_lists = []
            for rcfg in ROUND_SCHEDULES[fam]:
                need = int(rcfg["steps"]) * 4
                idxs: List[int] = []
                while len(idxs) < need:
                    ep = list(range(n_pool))
                    rng.shuffle(ep)
                    idxs.extend(ep)
                r_lists.append(idxs[:need])
            streams[(fam, sd)] = r_lists

    # Ordered execution schedule (matched pairs ALWAYS execute adjacently!)
    schedule: List[Tuple[int, str, str, int]] = []
    if 1 in blocks:
        # Block 1: Complete matched primary pair (Decoupled vs Tied) across BOTH families FIRST,
        # then curvature-scaled L21 arm across BOTH families!
        for fam in PRIORITY_FAMILIES:
            for arm_id in ("VGRAD_DECOUPLED", "VGRAD_TIED"):
                schedule.append((1, arm_id, fam, 30391))
        for fam in PRIORITY_FAMILIES:
            schedule.append((1, "VGRAD_DECOUPLED_CURV", fam, 30391))
    if 2 in blocks:
        # Block 2: 2x2 Recipe decomposition (SFT-only vs SimPO on 30391) + 2nd-seed primary pair (30491)
        for fam in PRIORITY_FAMILIES:
            for arm_id in ("VGRAD_DECOUPLED_SFTONLY", "VGRAD_TIED_SFTONLY"):
                schedule.append((2, arm_id, fam, 30391))
        for fam in PRIORITY_FAMILIES:
            for arm_id in ("VGRAD_DECOUPLED", "VGRAD_TIED"):
                schedule.append((2, arm_id, fam, 30491))
    if 3 in blocks:
        # Block 3: Random orthonormal basis control (30391) + 2nd-seed curvature replication (30491)
        for fam in PRIORITY_FAMILIES:
            schedule.append((3, "RANDORTH_DECOUPLED", fam, 30391))
        for fam in PRIORITY_FAMILIES:
            schedule.append((3, "VGRAD_DECOUPLED_CURV", fam, 30491))

    completed: Dict[str, Any] = {}
    skipped: List[str] = []

    for blk, arm_id, fam, sd in schedule:
        rk = f"{arm_id}__{fam}__s{sd}"
        rfile = out_dir / f"p3_run_{rk}.json"
        if rfile.is_file():
            cached = json.loads(rfile.read_text(encoding="utf-8"))
            completed[rk] = cached
            mf = cached["metrics_fixed_final"]["direct"]
            mv = cached["metrics_val_selected"]["direct"]
            print(f"[p3] Cached {rk:38s} | final_comb={mf['combined_acc']:.4f} (c={mf['canonical_acc']:.4f}) | valsel_comb={mv['combined_acc']:.4f}", flush=True)
            continue

        if deadline_epoch is not None and time.time() > deadline_epoch:
            skipped.append(rk)
            print(f"[p3] DEADLINE REACHED — skipping {rk} cleanly (preserving all completed matched arms).", flush=True)
            continue

        print(f"\n--- [p3 B{blk}] Training {rk} ---", flush=True)
        fa = fam_assets[fam]
        ckpt_p = out_dir / f"ckpt_p3_{rk}.pt" if blk in (1, 3) else None
        res = _train_and_eval_p3_run(
            arm_id=arm_id, fam=fam, seed=sd, wrapper=wrapper, tokenizer=tok, priors=priors,
            tok_pool=fa["tok_pool"], round_streams=streams[(fam, sd)],
            val_items=fa["val_items"], eval_items=fa["eval_items"], ood_items=ood_items,
            p1_eval_routed=fa["p1_routed"], orig_eval_routed=fa["orig_routed"], p1_ood_routed=fa["p1_ood_routed"],
            calib_prompts=fa["calib_prompts"], base_calib_states=fa["base_calib_states"],
            base_eval_preds=ref_data["base_preds"], base_ood_preds=ref_data["ood_preds"],
            grad_accum=4, max_new_tokens=max_new_tokens, eval_batch_size=eval_batch_size,
            save_ckpt_path=ckpt_p,
        )
        _save_json(rfile, res)
        completed[rk] = res
        mf = res["metrics_fixed_final"]["direct"]
        mv = res["metrics_val_selected"]["direct"]
        c = res["compute"]
        print(
            f"  [DONE {rk:36s}] final_comb={mf['combined_acc']:.4f} (c={mf['canonical_acc']:.4f} p={mf['paraphrase_acc']:.4f}) "
            f"| valsel_comb={mv['combined_acc']:.4f} (R{res['best_val_round']}) | params={c['trainable_params']} "
            f"sup_tok={c['nonpadding_supervised_tokens']} {c['train_elapsed_s']}s",
            flush=True,
        )

    # Compute paired statistical contrasts across all completed 2-family (arm, seed) pairs!
    by_as: Dict[Tuple[str, int], Dict[str, Any]] = defaultdict(dict)
    for rk, r in completed.items():
        by_as[(r["arm"], int(r["seed"]))][r["family"]] = r

    base_all_rows = ref_data["base_rows"]["constraint_order"] + ref_data["base_rows"]["syllogism_fol"]
    v2_all_rows = ref_data["v2_rows"]["constraint_order"] + ref_data["v2_rows"]["syllogism_fol"]

    def _pair_64(ref_rows, cand_rows) -> Dict[str, Any]:
        ps = paired_score(ref_rows, cand_rows)
        ws = ps["world_effects"]
        n_pos = sum(1 for v in ws.values() if v > 1e-12)
        n_neg = sum(1 for v in ws.values() if v < -1e-12)
        vals = np.asarray([ws[w] for w in sorted(ws)], dtype=np.float64)
        rng = np.random.default_rng(20261214)
        bm = vals[rng.integers(0, len(vals), size=(10000, len(vals)))].mean(axis=1)
        lo, hi = np.percentile(bm, [2.5, 97.5])
        return {
            "n_worlds": ps["n_worlds"],
            "ref_acc": round(float(np.mean([r["correct"] for r in ref_rows])), 5),
            "cand_acc": round(float(np.mean([r["correct"] for r in cand_rows])), 5),
            "delta_pp": round(ps["item_delta"] * 100.0, 3),
            "ci95_pp": [round(float(lo) * 100.0, 3), round(float(hi) * 100.0, 3)],
            "recoveries": ps["recoveries"],
            "regressions": ps["regressions"],
            "world_sign_p": exact_mcnemar_two_sided(n_pos, n_neg),
        }

    def _get_rows(arm_k: Tuple[str, int], mode_key: str) -> Optional[List[Dict[str, Any]]]:
        d = by_as.get(arm_k, {})
        if "constraint_order" in d and "syllogism_fol" in d:
            return d["constraint_order"][mode_key] + d["syllogism_fol"][mode_key]
        return None

    contrasts_final: Dict[str, Any] = {}
    contrasts_valsel: Dict[str, Any] = {}
    vs_base_final: Dict[str, Any] = {}

    for (arm, sd) in sorted(by_as.keys()):
        rf = _get_rows((arm, sd), "fixed_final_direct_rows")
        rv = _get_rows((arm, sd), "val_selected_direct_rows")
        if rf is not None:
            vs_base_final[f"{arm}__s{sd}"] = {
                "fixed_final_vs_base": _pair_64(base_all_rows, rf),
                "fixed_final_vs_v2": _pair_64(v2_all_rows, rf),
                "val_selected_vs_base": _pair_64(base_all_rows, rv) if rv else None,
            }

    pair_defs = [
        ("PRIMARY_DECOUPLED_vs_TIED__s30391", ("VGRAD_TIED", 30391), ("VGRAD_DECOUPLED", 30391)),
        ("CURV_vs_DECOUPLED__s30391", ("VGRAD_DECOUPLED", 30391), ("VGRAD_DECOUPLED_CURV", 30391)),
        ("CURV_vs_TIED__s30391", ("VGRAD_TIED", 30391), ("VGRAD_DECOUPLED_CURV", 30391)),
        ("DECOUPLED_SIMPO_vs_SFTONLY__s30391", ("VGRAD_DECOUPLED_SFTONLY", 30391), ("VGRAD_DECOUPLED", 30391)),
        ("TIED_SIMPO_vs_SFTONLY__s30391", ("VGRAD_TIED_SFTONLY", 30391), ("VGRAD_TIED", 30391)),
        ("DECOUPLED_SFTONLY_vs_TIED_SFTONLY__s30391", ("VGRAD_TIED_SFTONLY", 30391), ("VGRAD_DECOUPLED_SFTONLY", 30391)),
        ("VGRAD_vs_RANDORTH_DECOUPLED__s30391", ("RANDORTH_DECOUPLED", 30391), ("VGRAD_DECOUPLED", 30391)),
        ("REP_DECOUPLED_vs_TIED__s30491", ("VGRAD_TIED", 30491), ("VGRAD_DECOUPLED", 30491)),
        ("REP_CURV_vs_DECOUPLED__s30491", ("VGRAD_DECOUPLED", 30491), ("VGRAD_DECOUPLED_CURV", 30491)),
        ("REP_CURV_vs_TIED__s30491", ("VGRAD_TIED", 30491), ("VGRAD_DECOUPLED_CURV", 30491)),
    ]
    for cname, kref, kcand in pair_defs:
        rr = _get_rows(kref, "fixed_final_direct_rows")
        rc = _get_rows(kcand, "fixed_final_direct_rows")
        if rr and rc:
            contrasts_final[cname] = _pair_64(rr, rc)
        rr_v = _get_rows(kref, "val_selected_direct_rows")
        rc_v = _get_rows(kcand, "val_selected_direct_rows")
        if rr_v and rc_v:
            contrasts_valsel[cname] = _pair_64(rr_v, rc_v)

    if contrasts_final:
        hp = holm_bonferroni({k: v["world_sign_p"] for k, v in contrasts_final.items()})
        for k, val in hp.items():
            contrasts_final[k]["holm_p"] = val

    # Evaluate transfer gate for DataGoblin honestly!
    dec_base = vs_base_final.get("VGRAD_DECOUPLED__s30391", {}).get("fixed_final_vs_base", {}).get("delta_pp", -999.0)
    dec_tied = contrasts_final.get("PRIMARY_DECOUPLED_vs_TIED__s30391", {}).get("delta_pp", -999.0)
    curv_base = vs_base_final.get("VGRAD_DECOUPLED_CURV__s30391", {}).get("fixed_final_vs_base", {}).get("delta_pp", -999.0)
    curv_tied = contrasts_final.get("CURV_vs_TIED__s30391", {}).get("delta_pp", -999.0)
    best_cand_clears = (dec_base >= 8.0 and dec_tied >= 8.0) or (curv_base >= 8.0 and curv_tied >= 8.0)

    summary = {
        "phase": "P3_Positive_Gain_Gradient_Geometry_and_Curvature_Scaling",
        "evidence_tier": "native_development_only_sealed_partitions_untouched",
        "n_model_roots": 1,
        "worlds04_sha256": sha256_file(worlds_path),
        "shared_pool_summary": {
            fam: {k: v for k, v in shared_pool["families"][fam].items() if k != "entries"}
            for fam in PRIORITY_FAMILIES
        },
        "vgrad_and_curvature_audit": {
            fam: {k: v for k, v in priors_audit["families"][fam].items() if k != "per_matrix_costs"}
            for fam in PRIORITY_FAMILIES
        },
        "reference_base_and_v2": ref_data["summary"],
        "completed_runs": len(completed),
        "skipped_due_to_deadline": skipped,
        "runs": {
            rk: {
                "arm": r["arm"],
                "family": r["family"],
                "seed": r["seed"],
                "compute": r["compute"],
                "rounds": r["rounds"],
                "best_val_round": r["best_val_round"],
                "best_val_acc": r["best_val_acc"],
                "delivered_dose_final": r["delivered_dose_final"],
                "calib_telemetry_vs_base": r["calib_telemetry_vs_base"],
                "metrics_fixed_final": r["metrics_fixed_final"],
                "metrics_val_selected": r["metrics_val_selected"],
            }
            for rk, r in sorted(completed.items())
        },
        "vs_base_and_v2_64worlds": vs_base_final,
        "matched_contrasts_fixed_final": contrasts_final,
        "matched_contrasts_val_selected": contrasts_valsel,
        "datagoblin_transfer_gate": {
            "single_root_positive_gain_cleared_ge_8pp_both_base_and_tied": bool(best_cand_clears),
            "second_model_root_tested": False,
            "recommendation": (
                "CANDIDATE_FOR_SECOND_MODEL_ROOT_VERIFICATION_BEFORE_DG_PORT"
                if best_cand_clears
                else "DO_NOT_PORT_TO_DATAGOBLIN_YET"
            ),
        },
        "total_elapsed_s": round(time.time() - t_all, 2),
    }
    _save_json(out_dir / "p3_positive_gain_summary.json", summary)
    print("\n=== P3 DATAGOBLIN TRANSFER GATE ===", flush=True)
    print(json.dumps(summary["datagoblin_transfer_gate"], indent=2), flush=True)

    del wrapper, base_model
    gc.collect()
    torch.cuda.empty_cache()
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nanbeige-dir", type=Path, required=True)
    ap.add_argument("--run02-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--worlds-path", type=Path, required=True)
    ap.add_argument("--blocks", type=str, default="1,2,3")
    ap.add_argument("--max-new-tokens", type=int, default=320)
    ap.add_argument("--eval-batch-size", type=int, default=8)
    ap.add_argument("--deadline-epoch", type=float, default=None)
    args = ap.parse_args()
    blks = [int(x.strip()) for x in args.blocks.split(",") if x.strip()]
    run_p3(args.nanbeige_dir, args.run02_dir, args.out_dir, args.worlds_path, blks, args.max_new_tokens, args.eval_batch_size, args.deadline_epoch)
    print("P3_POSITIVE_GAIN_COMPLETE", flush=True)
