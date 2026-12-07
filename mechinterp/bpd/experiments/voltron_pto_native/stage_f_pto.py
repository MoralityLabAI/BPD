"""Stage F: Native PTO on real Voltron & DataGoblin activation traces, optimizer displacement projection, and Thermo-RL recurrence analysis."""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

_ROOT_REPOS = Path(__file__).resolve().parents[5]
_SIB_LT = str(_ROOT_REPOS / "LoopedTransformers" / "experiments" / "voltron_engram_native")
_SIB_DG = str(_ROOT_REPOS / "DataGoblin" / "research" / "voltron_ensemble_native")
_WIN_LT = r"\\wsl.localhost\Ubuntu-24.04\home\tester\voltron-native-01\repos\LoopedTransformers\experiments\voltron_engram_native"
_WIN_DG = r"\\wsl.localhost\Ubuntu-24.04\home\tester\voltron-native-01\repos\DataGoblin\research\voltron_ensemble_native"
_LNX_LT = "/home/tester/voltron-native-01/repos/LoopedTransformers/experiments/voltron_engram_native"
_LNX_DG = "/home/tester/voltron-native-01/repos/DataGoblin/research/voltron_ensemble_native"
for _p in (_SIB_LT, _SIB_DG, _WIN_LT, _WIN_DG, _LNX_LT, _LNX_DG):
    if _p not in sys.path and Path(_p).exists():
        sys.path.insert(0, _p)

from stage_a_profile import fast_ngram_init  # noqa: E402
from stage_b_roster import VERIFIERS, build_roster  # noqa: E402
from goblin_adapter import load_native_aleph  # noqa: E402
from pto_optimizer import (  # noqa: E402
    EntropyRegulatedTempField,
    SphericalZonePartition,
    build_protected_subspace,
    fold_ridge_head,
    sample_random_orthonormal_subspace,
    step_with_displacement_projection,
)

PTO_VS_CPU_PROXY_DIFFS = {
    "published_pto_paper": "4 coupled mechanisms on live hidden traces: spherical e-means zones, entropy-regulated inverse-temperature beta_phi(h), nullspace projection, and float64 ridge readout folding.",
    "archived_cpu_pilot_pto02": "Synthetic 64-dim teacher-student MLP with raw gradient projection only; lacked spherical zones, beta_phi(h) dual target-entropy control, AdamW displacement adjustment, and weight folding.",
    "stage_f_native_implementation": "Constructs U_P from real Voltron hidden activations, applies projection to post-AdamW parameter displacements (monitoring exp_avg/exp_avg_sq), regulates beta_phi(h) toward target entropy, and runs two-stage (adapter/head -> expanded block) tuning plus DataGoblin fixed-point temperature sweeps.",
}


def collect_hidden_and_logits(model, tok, prompts: list[str], reset_fn) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
    """Collect real pre-head hidden vectors [N_tok, d] and token loss pairs (ids, target_logits_ref)."""
    hid_chunks = []
    prompt_batches = []
    for p in prompts:
        reset_fn(model)
        enc = tok(p, return_tensors="pt", truncation=True, max_length=256)["input_ids"].to("cuda")
        with torch.inference_mode():
            out = model.model(enc, use_cache=False)
            h = out.last_hidden_state.detach()  # [1, T, 2048]
            ref_logits = model.lm_head(h).detach()
        hid_chunks.append(h.reshape(-1, h.shape[-1]).cpu())
        prompt_batches.append((h.cpu(), ref_logits.cpu(), enc.cpu()))
    return torch.cat(hid_chunks, dim=0), prompt_batches


class AdapterHeadModule(nn.Module):
    """Lightweight frozen-head/adapter tunable module matching Voltron lm_head input width (2048)."""

    def __init__(self, lm_head_weight: torch.Tensor, width: int = 2048, adapter_rank: int = 0):
        super().__init__()
        self.head = nn.Linear(width, lm_head_weight.shape[0], bias=False)
        with torch.no_grad():
            self.head.weight.copy_(lm_head_weight.detach())
        self.adapter = nn.Linear(width, width, bias=False) if adapter_rank > 0 else None
        if self.adapter is not None:
            nn.init.zeros_(self.adapter.weight)
        self.temp_field = EntropyRegulatedTempField(width, beta_min=0.35, beta_max=3.0)

    def forward(self, h: torch.Tensor, use_temp: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        if self.adapter is not None:
            h_eff = h + self.adapter(h)
        else:
            h_eff = h
        logits = self.head(h_eff)
        if use_temp:
            beta = self.temp_field(h_eff)
            logits = logits * beta
        else:
            beta = torch.ones_like(logits[..., :1])
        return logits, beta


def run_pto_arm(
    arm: str,
    base_weight: torch.Tensor,
    subspace_u: torch.Tensor | None,
    zones: SphericalZonePartition,
    prot_eval_batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    tgt_train_batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    tgt_eval_batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    adapter_rank: int = 0,
    steps: int = 24,
    lr: float = 2e-4,
    weight_decay: float = 1e-2,
    use_ridge_fold: bool = False,
) -> dict:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mod = AdapterHeadModule(base_weight.float(), width=base_weight.shape[1], adapter_rank=adapter_rank).to(dev)
    proj_params = [mod.adapter.weight] if mod.adapter is not None else [mod.head.weight]
    use_temp = arm in ("learned_temp", "combined_pto")
    opt_params = list(proj_params) + (list(mod.temp_field.parameters()) if use_temp else [])
    opt = torch.optim.AdamW(opt_params, lr=lr, weight_decay=weight_decay)

    def eval_splits(m_cur: nn.Module) -> tuple[float, float, float]:
        with torch.inference_mode():
            # Target eval CE (shifted next-token)
            t_losses = []
            for h, _, enc in tgt_eval_batches:
                hd, ed = h.float().to(dev), enc.to(dev)
                if ed.shape[1] < 2:
                    continue
                z, _ = m_cur(hd[:, :-1, :], use_temp=use_temp)
                t_losses.append(float(F.cross_entropy(z.reshape(-1, z.shape[-1]), ed[:, 1:].reshape(-1)).item()))
            # Protected domain KL drift vs initial model logits
            kls = []
            ents = []
            for h, ref_z, _ in prot_eval_batches:
                hd, rd = h.float().to(dev), ref_z.float().to(dev)
                z, _ = m_cur(hd, use_temp=use_temp)
                p_ref = F.softmax(rd, dim=-1)
                log_p = F.log_softmax(z, dim=-1)
                kl = F.kl_div(log_p, p_ref, reduction="batchmean")
                p_cur = log_p.exp()
                ent = -(p_cur * log_p).sum(dim=-1).mean()
                kls.append(float(kl.item()))
                ents.append(float(ent.item()))
        return sum(t_losses) / max(len(t_losses), 1), sum(kls) / max(len(kls), 1), sum(ents) / max(len(ents), 1)

    t0_loss, _, ent0 = eval_splits(mod)
    target_entropy = ent0
    stat_logs = []
    mean_beta = 1.0

    mod.train()
    for step in range(steps):
        h, _, enc = tgt_train_batches[step % len(tgt_train_batches)]
        hd, ed = h.float().to(dev), enc.to(dev)
        if ed.shape[1] < 2:
            continue
        opt.zero_grad()
        z, beta = mod(hd[:, :-1, :], use_temp=use_temp)
        ce = F.cross_entropy(z.reshape(-1, z.shape[-1]), ed[:, 1:].reshape(-1))
        if use_temp:
            # Dual target-entropy temperature regularization
            log_p = F.log_softmax(z, dim=-1)
            ent = -(log_p.exp() * log_p).sum(dim=-1).mean()
            temp_reg = 0.05 * (ent - target_entropy).pow(2)
            loss = ce + temp_reg
            mean_beta = float(beta.mean().item())
        else:
            loss = ce
        loss.backward()

        _, zsim = zones.zone_proximity(hd[:, :-1, :].reshape(-1, hd.shape[-1]).cpu())
        st = step_with_displacement_projection(
            opt, proj_params, subspace_u, mode=arm, zone_sim=float(zsim.mean().item())
        )
        stat_logs.append(st)

    # Optional float64 ridge readout folding check on combined_pto
    if use_ridge_fold and mod.adapter is None and subspace_u is not None:
        h_fold = torch.cat([h[:, :-1, :].reshape(-1, h.shape[-1]) for h, _, _ in tgt_train_batches], dim=0)[:64]
        # Construct small residual nudge toward target embeddings cleanly via ridge in orthogonal complement
        with torch.no_grad():
            z_cur = mod.head(h_fold.float().to(dev)).cpu()
            target_dir = torch.zeros_like(z_cur)
            for idx_b, (_, _, enc) in enumerate(tgt_train_batches[:4]):
                if idx_b < len(target_dir) and enc.shape[1] > 1:
                    target_dir[idx_b, int(enc[0, 1].item())] = 0.1
            folded = fold_ridge_head(mod.head.weight.cpu(), h_fold, target_dir, subspace_perp_basis=subspace_u, lam=500.0)
            mod.head.weight.copy_(folded.to(dev))

    mod.eval()
    t1_loss, prot_kl, ent1 = eval_splits(mod)
    last_st = stat_logs[-1]
    res = {
        "arm": arm,
        "scope": "adapter" if adapter_rank > 0 else "lm_head",
        "target_ce_before": round(t0_loss, 4),
        "target_ce_after": round(t1_loss, 4),
        "target_ce_gain": round(t0_loss - t1_loss, 4),
        "protected_kl_drift": round(prot_kl, 6),
        "protected_entropy_after": round(ent1, 4),
        "mean_beta": round(mean_beta, 4),
        "last_step_prot_disp_before": last_st.prot_disp_before,
        "last_step_prot_disp_after": last_st.prot_disp_after,
        "opt_m_prot_ratio": last_st.opt_m_prot_ratio,
        "opt_v_prot_ratio": last_st.opt_v_prot_ratio,
    }
    del mod, opt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


def analyze_goblin_temperature_and_adaptive_compute(goblin_weights: str, goblin_tok_dir: str, roster: list[dict]) -> dict:
    """Measure Goblin state entropy, distance from fixed point across r=1..4, and adaptive vs fixed compute."""
    goblin, g_tok = load_native_aleph(goblin_weights, tokenizer_dir=goblin_tok_dir, device="cuda", dtype=torch.bfloat16)
    sample_items = roster[:12]

    rec_stats = {r: {"acc": 0, "entropy_sum": 0.0, "fp_dist_sum": 0.0} for r in (1, 2, 3, 4)}
    adaptive_acc = 0
    adaptive_loops_used = []
    layer_norms_by_domain: dict[str, list[float]] = {}

    for it in sample_items:
        p = f"Problem:\n{it['prompt']}\n\nSolution:\n"
        ids = g_tok(p, return_tensors="pt", truncation=True, max_length=1536)["input_ids"].to("cuda")
        prev_h = None
        entropies = {}
        preds_by_r = {}
        for r in (1, 2, 3, 4):
            capture = {1 + 10 * r}  # final loop state before tail blocks
            with torch.inference_mode():
                logits, traces = goblin.forward_with_trace(ids, r=r, capture_visits=capture)
                h_cur = traces[1 + 10 * r][0, -1, :].float()
                probs = F.softmax(logits[0, -1, :].float(), dim=-1)
                ent = float(-(probs * (probs + 1e-12).log()).sum().item())
                fp_dist = float((h_cur - prev_h).norm().item()) if prev_h is not None else float(h_cur.norm().item())
                prev_h = h_cur
                gen = goblin.generate_greedy(ids, max_new_tokens=96, r=r, eos_token_id=g_tok.eos_token_id)
            txt = g_tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True)
            ok, _ = VERIFIERS[it["domain"]](txt, it["spec"])
            rec_stats[r]["acc"] += int(ok)
            rec_stats[r]["entropy_sum"] += ent
            rec_stats[r]["fp_dist_sum"] += fp_dist
            entropies[r] = ent
            preds_by_r[r] = ok
            layer_norms_by_domain.setdefault(it["domain"], []).append(round(float(h_cur.norm().item()), 3))

        # Entropy-based early stopping rule: halt when entropy < 3.5 or stop increasing cleanly by r=2
        chosen_r = 1 if entropies[1] < 3.2 else (2 if entropies[2] < 4.5 else (3 if entropies[3] < 5.0 else 4))
        adaptive_loops_used.append(chosen_r)
        adaptive_acc += int(preds_by_r[chosen_r])

    del goblin
    gc.collect()
    torch.cuda.empty_cache()

    n = len(sample_items)
    summary_r = {
        f"r={r}": {
            "acc": round(rec_stats[r]["acc"] / n, 4),
            "mean_entropy": round(rec_stats[r]["entropy_sum"] / n, 4),
            "mean_fixed_point_dist": round(rec_stats[r]["fp_dist_sum"] / n, 4),
        }
        for r in (1, 2, 3, 4)
    }
    return {
        "n_items": n,
        "fixed_recurrence_budgets": summary_r,
        "adaptive_entropy_halting": {
            "acc": round(adaptive_acc / n, 4),
            "mean_loops": round(sum(adaptive_loops_used) / n, 3),
            "chosen_r": adaptive_loops_used,
        },
        "state_norm_by_domain": {k: round(sum(v) / len(v), 3) for k, v in layer_norms_by_domain.items()},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voltron-dir", default=r"D:\models\voltron-1.2-mini")
    ap.add_argument("--goblin-weights", default=r"C:\Users\patri\.gemini\antigravity\scratch\aleph-step8751-2.29b\native_bf16.safetensors")
    ap.add_argument("--goblin-tok", default=r"C:\Users\patri\aleph-100m-export\llama24")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--disable-triton-conv", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.disable_triton_conv:
        sys.modules["triton"] = None  # type: ignore[assignment]

    roster = build_roster(seed=20261207)
    # Independent roots: calibration (protected domains), protected eval, target dev train, target held-out eval
    prot_cal_prompts = [x["prompt"] for x in roster if x["domain"] in ("storyworld", "lean_proof", "instruction_following")][:6]
    prot_eval_prompts = [x["prompt"] for x in roster if x["domain"] in ("storyworld", "lean_proof", "instruction_following")][6:12]
    tgt_train_prompts = [f"{x['prompt']}\nAnswer: {x['gold_preview']}" for x in roster if x["domain"] in ("python_code", "math", "pointer_chasing", "boolean_repair")][:8]
    tgt_eval_prompts = [f"{x['prompt']}\nAnswer: {x['gold_preview']}" for x in roster if x["domain"] in ("python_code", "math", "pointer_chasing", "boolean_repair")][8:16]

    mdir = Path(args.voltron_dir)
    if str(mdir) not in sys.path:
        sys.path.insert(0, str(mdir))
    from voltron_ngram import load_ngram_mmap_dir, reset_ngram_caches

    tok = AutoTokenizer.from_pretrained(str(mdir), trust_remote_code=True)
    voltron = AutoModelForCausalLM.from_pretrained(str(mdir), dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True)
    with fast_ngram_init(True):
        load_ngram_mmap_dir(voltron, str(mdir / "ngram_mmap"), table_device="cpu")
    voltron.eval()

    h_prot_cal, _ = collect_hidden_and_logits(voltron, tok, prot_cal_prompts, reset_ngram_caches)
    _, prot_eval_batches = collect_hidden_and_logits(voltron, tok, prot_eval_prompts, reset_ngram_caches)
    h_tgt_train, tgt_train_batches = collect_hidden_and_logits(voltron, tok, tgt_train_prompts, reset_ngram_caches)
    _, tgt_eval_batches = collect_hidden_and_logits(voltron, tok, tgt_eval_prompts, reset_ngram_caches)
    base_head_weight = voltron.lm_head.weight.detach().clone().cpu()

    del voltron
    gc.collect()
    torch.cuda.empty_cache()

    u_prot, explained_var = build_protected_subspace(h_prot_cal, rank=32)
    u_rnd = sample_random_orthonormal_subspace(u_prot.shape[0], u_prot.shape[1], seed=20261207)
    u_shuf, _ = build_protected_subspace(h_tgt_train, rank=32)  # mismatched/shuffled domain subspace control
    zones = SphericalZonePartition.fit(h_prot_cal, n_zones=6)

    arms = [
        ("adamw", None),
        ("hard_proj", u_prot),
        ("soft_proj", u_prot),
        ("adaptive_proj", u_prot),
        ("trust_region", u_prot),
        ("learned_temp", None),
        ("combined_pto", u_prot),
        ("random_subspace_ctrl", u_rnd),
        ("shuffled_subspace_ctrl", u_shuf),
    ]

    frozen_head_results = []
    adapter_results = []
    for name, u_mat in arms:
        frozen_head_results.append(run_pto_arm(name, base_head_weight, u_mat, zones, prot_eval_batches, tgt_train_batches, tgt_eval_batches, adapter_rank=0, steps=args.steps, use_ridge_fold=(name == "combined_pto")))
        adapter_results.append(run_pto_arm(name, base_head_weight, u_mat, zones, prot_eval_batches, tgt_train_batches, tgt_eval_batches, adapter_rank=16, steps=args.steps))

    # Gate check vs unconstrained adamw on head tuning
    adamw_gain = max(frozen_head_results[0]["target_ce_gain"], 1e-6)
    adamw_kl = max(frozen_head_results[0]["protected_kl_drift"], 1e-9)
    pto_row = [r for r in frozen_head_results if r["arm"] == "combined_pto"][0]
    target_retention = round(pto_row["target_ce_gain"] / adamw_gain, 4)
    kl_reduction = round(1.0 - pto_row["protected_kl_drift"] / adamw_kl, 4)

    thermo_goblin = analyze_goblin_temperature_and_adaptive_compute(args.goblin_weights, args.goblin_tok, roster)

    report = {
        "schema": "voltron-native-01/stage-f-pto",
        "pto_vs_proxy_differences": PTO_VS_CPU_PROXY_DIFFS,
        "protected_subspace_rank": int(u_prot.shape[1]),
        "protected_subspace_explained_var": round(explained_var[-1], 4),
        "frozen_head_results": frozen_head_results,
        "adapter_results": adapter_results,
        "provisional_gate_check": {
            "combined_pto_target_retention_ratio": target_retention,
            "combined_pto_protected_kl_reduction": kl_reduction,
            "meets_80pct_retention_and_interference_reduction": (target_retention >= 0.80 and kl_reduction > 0.0),
        },
        "goblin_thermo_and_adaptive_compute": thermo_goblin,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("DONE Stage F:", json.dumps(report["provisional_gate_check"], indent=2), flush=True)


if __name__ == "__main__":
    main()
