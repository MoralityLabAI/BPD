"""Post-hoc Mechanistic Ablation (Phase 2B): Diagnosing Unrouted OOD Leakage via Strict C_OOD Freezing & Dual-Side (Input + Output) OOD Nullspace Projection.

Reuses exact `C_OOD` and `C_target` circuits discovered in Phase 2 (`seed_{0,1,2}/phase2_bpd_comparison.json`)
with zero test leakage, comparing:
  1. `strict_freeze_cood`: strictly 0 adapter params on every node in C_OOD (adapts only V \\ C_OOD + OOD-projected bridge)
  2. `strict_freeze_cood_nobridge`: strictly 0 adapter params on every node in C_OOD, no bridge (pure LoopMask complement!)
  3. `dual_nullspace_cointegrated`: adapts C_target (free on C_target \\ C_OOD; on C_target ∩ C_OOD projects BOTH
     input-side A_Q/A_K/A_V/A_in onto P_ood_in AND MLP A_out onto P_ood_hmlp, freezing A_O/B_O on C_OOD heads) + OOD-projected bridge
  4. `dual_nullspace_shield`: strict_freeze on 80% of C_OOD + dual_nullspace on top-2 conflict C_OOD nodes + OOD-projected bridge
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from recinterp.loopmask_bridge import (  # noqa: E402
    OOD_TASKS,
    TARGET_TASKS,
    LoopedTLConfig,
    LoopedTLTransformer,
    NodeLoRAAdapter,
    SequenceOODRouter,
    _allocate_matched_ranks,
    build_recurrent_circuit_suite,
    compute_ood_input_projectors,
    compute_tl_conflict_atlas,
    concat_task_splits,
    eval_tl_task,
    train_looped_base_model,
)


@torch.no_grad()
def compute_dual_ood_projectors(
    model: LoopedTLTransformer,
    ood_tokens: torch.Tensor,
    *,
    energy_keep: float = 0.985,
    max_samples: int = 512,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], torch.Tensor]:
    """Compute BOTH input-side (`d_model`) AND MLP-hidden (`d_mlp`) OOD nullspace projectors strictly on OOD train split."""
    device = model.embed.W_E.device
    cfg = model.cfg
    model.eval()
    bx = ood_tokens[:max_samples].to(device)
    T = bx.shape[1]

    in_acts: Dict[str, torch.Tensor] = {}
    mlp_h_acts: Dict[str, torch.Tensor] = {}
    inter_acts: List[torch.Tensor] = []

    r = model.embed.W_E[bx] + model.pos_embed.W_pos[:T]
    for v in range(cfg.n_visits):
        for pl in range(cfg.n_phys_layers):
            block = model.phys_blocks[pl]
            a = block.attn
            x_attn = block.ln(r)
            for h in range(cfg.n_heads):
                in_acts[model.unrolled_node_name(v, pl, h)] = x_attn.reshape(-1, cfg.d_model).detach()
            q = torch.einsum("btd,hde->bthe", x_attn, a.W_Q) + a.b_Q
            k = torch.einsum("btd,hde->bthe", x_attn, a.W_K) + a.b_K
            v_t = torch.einsum("btd,hde->bthe", x_attn, a.W_V) + a.b_V
            scores = torch.einsum("bqhe,bkhe->bhqk", q, k) / math.sqrt(cfg.d_head)
            pattern = scores.masked_fill(~a.mask[:T, :T], torch.finfo(scores.dtype).min).softmax(-1)
            per_head = torch.einsum("bqhe,hed->bqhd", torch.einsum("bhqk,bkhe->bqhe", pattern, v_t), a.W_O)
            r = r + per_head.sum(2) + a.b_O

            x_mlp = block.ln(r)
            mname = model.unrolled_node_name(v, pl, None)
            in_acts[mname] = x_mlp.reshape(-1, cfg.d_model).detach()
            h_mlp = F.gelu(x_mlp @ block.mlp.W_in + block.mlp.b_in)
            mlp_h_acts[mname] = h_mlp.reshape(-1, cfg.d_mlp).detach()
            r = r + (h_mlp @ block.mlp.W_out + block.mlp.b_out)
        if v + 1 < cfg.n_visits:
            inter_acts.append(r.reshape(-1, cfg.d_model).detach())

    def _null_proj(X: torch.Tensor, min_free: int) -> torch.Tensor:
        if len(X) > 2048:
            X = X[:2048]
        d = X.shape[1]
        _, S, Vh = torch.linalg.svd(X.float(), full_matrices=False)
        e = torch.cumsum(S ** 2, dim=0) / S.pow(2).sum().clamp_min(1e-12)
        r_keep = int((e < energy_keep).sum().item()) + 1
        r_keep = max(1, min(r_keep, d - min_free))
        Q = Vh[:r_keep]
        return torch.eye(d, device=device, dtype=torch.float32) - Q.T @ Q

    in_projs = {k: _null_proj(v, min_free=6) for k, v in in_acts.items()}
    mlp_h_projs = {k: _null_proj(v, min_free=12) for k, v in mlp_h_acts.items()}
    inter_proj = _null_proj(torch.cat(inter_acts, dim=0), min_free=6) if inter_acts else torch.eye(cfg.d_model, device=device)
    return in_projs, mlp_h_projs, inter_proj


def _patch_dual_nullspace(
    model: LoopedTLTransformer,
    collision_nodes: Sequence[str],
    mlp_h_projs: Dict[str, torch.Tensor],
) -> None:
    """For collision nodes in C_OOD: freeze head dO (B_O=0, requires_grad=False) and project MLP A_out onto P_ood_hmlp."""
    for uname in collision_nodes:
        skey = model.adapter_alias.get(uname)
        if skey is None or skey not in model.node_adapters:
            continue
        ad: NodeLoRAAdapter = model.node_adapters[skey]
        if ad.kind == "head":
            with torch.no_grad():
                ad.B_O.zero_()
            ad.A_O.requires_grad_(False)
            ad.B_O.requires_grad_(False)
        elif ad.kind == "mlp" and uname in mlp_h_projs:
            P_h = mlp_h_projs[uname].to(ad.A_out.device)

            def _make_mlp_deltas(adapter: NodeLoRAAdapter, proj_h: torch.Tensor):
                def _mlp_deltas() -> Tuple[torch.Tensor, torch.Tensor]:
                    d_in = adapter._proj_in(adapter.A_in) @ adapter.B_in
                    d_out = (proj_h @ adapter.A_out) @ adapter.B_out
                    return d_in, d_out
                return _mlp_deltas

            ad.mlp_deltas = _make_mlp_deltas(ad, P_h)  # type: ignore[method-assign]


def run_ablation_arm(
    base_model: LoopedTLTransformer,
    suite: Any,
    *,
    arm: str,
    ood_nodes: Sequence[str],
    tgt_nodes: Sequence[str],
    atlas: Dict[str, Any],
    in_projs: Dict[str, torch.Tensor],
    mlp_h_projs: Dict[str, torch.Tensor],
    inter_proj: torch.Tensor,
    param_budget: int,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    device = base_model.embed.W_E.device
    cfg = base_model.cfg
    model = LoopedTLTransformer(cfg).to(device)
    model.load_state_dict(base_model.state_dict(), strict=True)
    for p in model.parameters():
        p.requires_grad_(False)

    all_nodes = model.all_unrolled_nodes()
    ood_set = set(ood_nodes)
    tgt_set = set(tgt_nodes)

    active_projs: Dict[str, torch.Tensor] = {}
    dual_nodes: List[str] = []
    bridge_rank = 8
    bridge_proj: Optional[torch.Tensor] = inter_proj

    if arm == "strict_freeze_cood_nobridge":
        selected_nodes = [n for n in all_nodes if n not in ood_set]
        bridge_rank = 0
        bridge_proj = None
    elif arm == "strict_freeze_cood":
        selected_nodes = [n for n in all_nodes if n not in ood_set]
    elif arm == "dual_nullspace_shield":
        complement = [n for n in all_nodes if n not in ood_set]
        ood_ranked = sorted(
            ood_set,
            key=lambda n: atlas["node_scores"][n]["phys_conflict_score"] + atlas["node_scores"][n]["grad_act_score"],
            reverse=True,
        )
        dual_nodes = ood_ranked[: min(2, len(ood_ranked))]
        selected_nodes = complement + dual_nodes
        for n in dual_nodes:
            active_projs[n] = in_projs[n]
    elif arm == "dual_nullspace_cointegrated":
        pure_tgt = [n for n in all_nodes if (n in tgt_set and n not in ood_set)]
        dual_nodes = [n for n in all_nodes if (n in tgt_set and n in ood_set)]
        selected_nodes = pure_tgt + dual_nodes
        for n in dual_nodes:
            active_projs[n] = in_projs[n]
    else:
        raise ValueError(arm)

    b_cost = bridge_rank * cfg.d_model * 2 * max(0, cfg.n_visits - 1)
    node_ranks = _allocate_matched_ranks(cfg, selected_nodes, max(1024, param_budget - b_cost))
    model.attach_bpd_adapters(
        node_ranks,
        ood_projectors=active_projs,
        bridge_rank=bridge_rank,
        bridge_ood_projector=bridge_proj,
        seed=seed,
    )
    if dual_nodes:
        _patch_dual_nullspace(model, dual_nodes, mlp_h_projs)

    trainable = [p for p in model.parameters() if p.requires_grad]
    trainable_params = sum(p.numel() for p in trainable)

    tr_x, tr_y, _ = concat_task_splits(suite, TARGET_TASKS, "train")
    va_x, va_y, _ = concat_task_splits(suite, TARGET_TASKS, "val")
    tr_x_g, tr_y_g = tr_x.to(device), tr_y.to(device).squeeze(-1)

    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    gen = torch.Generator(device).manual_seed(seed + 919)
    best_val = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.train()
    for step in range(1, steps + 1):
        idx = torch.randint(len(tr_x_g), (min(batch_size, len(tr_x_g)),), generator=gen, device=device)
        opt.zero_grad()
        loss = F.cross_entropy(model(tr_x_g[idx], use_adapters=True)[:, -2, :], tr_y_g[idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()
        if step % 50 == 0 or step == steps:
            va_res = eval_tl_task(model, va_x, va_y, use_adapters=True)
            if va_res["accuracy"] > best_val:
                best_val = va_res["accuracy"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            model.train()

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()}, strict=True)
    model.eval()

    tgt_ok: List[int] = []
    for t in TARGET_TASKS:
        tx, ty = suite.tasks[t].test
        tgt_ok.extend(eval_tl_task(model, tx, ty, use_adapters=True)["correct"])
    ood_ok: List[int] = []
    ood_by_task: Dict[str, float] = {}
    for t in OOD_TASKS:
        tx, ty = suite.tasks[t].test
        r = eval_tl_task(model, tx, ty, use_adapters=True)
        ood_ok.extend(r["correct"])
        ood_by_task[t] = round(r["accuracy"], 4)

    t_acc = float(np.mean(tgt_ok))
    o_acc = float(np.mean(ood_ok))
    h_val = 2.0 * t_acc * o_acc / max(1e-12, t_acc + o_acc)
    return {
        "arm": arm,
        "seed": seed,
        "trainable_params": trainable_params,
        "n_selected_nodes": len(selected_nodes),
        "n_frozen_ood_nodes": len(ood_set - set(selected_nodes)),
        "n_dual_projected_nodes": len(dual_nodes),
        "target_test_acc_unrouted": round(t_acc, 4),
        "ood_test_acc_unrouted": round(o_acc, 4),
        "ood_by_task": ood_by_task,
        "harmonic_target_x_unrouted_ood": round(h_val, 4),
        "target_correct": tgt_ok,
        "ood_correct_unrouted": ood_ok,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    ab_arms = ("strict_freeze_cood_nobridge", "strict_freeze_cood", "dual_nullspace_shield", "dual_nullspace_cointegrated")
    per_seed: List[Dict[str, Any]] = []
    pooled_t: Dict[str, List[int]] = {a: [] for a in ab_arms}
    pooled_o: Dict[str, List[int]] = {a: [] for a in ab_arms}

    for s in args.seeds:
        p2_path = args.runs_dir / f"seed_{s}" / "phase2_bpd_comparison.json"
        p2 = json.loads(p2_path.read_text(encoding="utf-8"))
        dc = p2["per_seed"][0]["discovered_circuits"]
        ood_nodes = dc["ood_nodes_caloopmask"]
        tgt_nodes = dc["target_nodes_pilot_caloopmask"]

        suite = build_recurrent_circuit_suite(seed=20265500 + s * 100, n_train=8000, n_val=600, n_check=600, n_test=600)
        cfg = LoopedTLConfig(d_model=48, n_heads=4, d_head=12, d_mlp=96, n_phys_layers=2, n_visits=2)
        base_model, _ = train_looped_base_model(
            suite,
            task_weights={"ood_induct_copy": 0.55, "ood_mod_add": 0.45},
            cfg=cfg,
            steps=1600,
            batch_size=256,
            lr=3.5e-3,
            weight_decay=1e-3,
            seed=s + 500,
            device="cpu",
        )
        tgt_tr_x, tgt_tr_y, _ = concat_task_splits(suite, TARGET_TASKS, "train")
        ood_tr_x, _, _ = concat_task_splits(suite, OOD_TASKS, "train")
        atlas = compute_tl_conflict_atlas(base_model, tgt_tr_x, tgt_tr_y, batch_size=256, use_adapters=False)
        in_projs, mlp_h_projs, inter_proj = compute_dual_ood_projectors(base_model, ood_tr_x, energy_keep=0.985)

        s_out: Dict[str, Any] = {}
        for arm in ab_arms:
            res = run_ablation_arm(
                base_model,
                suite,
                arm=arm,
                ood_nodes=ood_nodes,
                tgt_nodes=tgt_nodes,
                atlas=atlas,
                in_projs=in_projs,
                mlp_h_projs=mlp_h_projs,
                inter_proj=inter_proj,
                param_budget=10240,
                steps=800,
                batch_size=256,
                lr=5e-3,
                seed=s + 1000,
            )
            pooled_t[arm].extend(res["target_correct"])
            pooled_o[arm].extend(res["ood_correct_unrouted"])
            s_out[arm] = {k: v for k, v in res.items() if k not in ("target_correct", "ood_correct_unrouted")}
            print(
                f"[Ablation][s={s}][{arm:28s}] params={res['trainable_params']:5d} | "
                f"tgt={res['target_test_acc_unrouted']:.4f} | ood_UNROUTED={res['ood_test_acc_unrouted']:.4f} "
                f"({res['ood_by_task']}) | H={res['harmonic_target_x_unrouted_ood']:.4f}",
                flush=True,
            )
        per_seed.append({"seed": s, "arms": s_out})

    agg = {}
    for arm in ab_arms:
        rows = [r["arms"][arm] for r in per_seed]
        agg[arm] = {
            "n_seeds": len(rows),
            "mean_trainable_params": round(float(np.mean([x["trainable_params"] for x in rows])), 1),
            "target_test_acc_unrouted_mean": round(float(np.mean([x["target_test_acc_unrouted"] for x in rows])), 4),
            "ood_test_acc_unrouted_mean": round(float(np.mean([x["ood_test_acc_unrouted"] for x in rows])), 4),
            "harmonic_target_x_unrouted_ood_mean": round(float(np.mean([x["harmonic_target_x_unrouted_ood"] for x in rows])), 4),
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"aggregate": agg, "per_seed": per_seed}, indent=2), encoding="utf-8")
    (args.out.parent / "phase2b_ablation_item_correctness.json").write_text(
        json.dumps({"target_correct": pooled_t, "ood_correct_unrouted": pooled_o}), encoding="utf-8"
    )
    print("ABLATION SUMMARY:", json.dumps(agg, indent=2), flush=True)


if __name__ == "__main__":
    main()
