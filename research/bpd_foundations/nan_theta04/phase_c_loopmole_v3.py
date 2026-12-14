"""NAN-THETA-04 Phase C: Full 5-Family LoopMoLE v3 Assembly & 456-Item 4-Way End-to-End Evaluation.

Assembles LoopMoLE v3 from NAN-THETA-03/04 verified findings:
  - Train-only V_grad initialization across all 70 adapted matrices per expert (zero Theta-1B needed).
  - Pruned Bridge-MLP-Only architecture (22,577,152 params/expert; inert bridge.gamma & loop1_gates dropped).
  - Winning Phase B L21 curvature LR multiplier (auto-selected from phase_b04_summary.json or CLI override).
  - Strictly train-only 30% programmatic paraphrase augmentation + matched Round-1 SFT + Round-2 Zero-Spill SimPO.
  - HiddenStateRouter (Loop-0 L14+L21 fusion) + autonomous AutoSeq two-stage expert selection.

Evaluates 4 systems head-to-head on ALL 456 brand-new NAN-THETA-04 items:
  1. Base                       : Untouched Nanbeige4.3-3B
  2. LoopMoLE v2                : Published v2 experts + EmbedPromptRouter (1-shot)
  3. LoopMoLE v2 + HiddenAutoSeq: Published v2 experts + HiddenStateRouter + AutoSeq
  4. LoopMoLE v3                : New V_grad Pruned Bridge-MLP experts + HiddenStateRouter + AutoSeq
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ..nan_theta02.logic_evals import LOGIC_FAMILIES, LogicItem
from ..nan_theta02.nanbeige_deep_mod import load_nanbeige43_bf16
from ..nan_theta03.fresh_worlds import FreshItem
from ..nan_theta03.geometry import paired_score
from ..nan_theta03.harness import (
    DEFAULT_NANBEIGE_DIR,
    DEFAULT_RUN02_DIR,
    DissectableNanbeigeWrapper,
    adapter_dose_report,
    load_router_from_json,
)
from ..nan_theta03.phase_a_dissect import V2_CLUSTER_FAMILY, V2_EXPERT_LAYERS
from .phase_b_simpo_tournament import (
    _tokenize_pair,
    install_pruned_bridge_mlp_expert,
    train_two_round_sft_simpo,
)
from .semantic_router import (
    HiddenStateRouter,
    evaluate_autoseq_or_single,
    plan_autoseq_routes,
)
from .vgrad_and_negs import get_clean_v2_train_traces
from .worlds04 import freeze_nan04_benchmark, paraphrase_train_prompt

FAM_TO_CLUSTER: Dict[str, int] = {v: k for k, v in V2_CLUSTER_FAMILY.items()}

V3_FAMILY_SCHEDULES: Dict[str, Dict[str, float]] = {
    "constraint_order": {"r1_steps": 120, "r1_lr": 1.6e-4, "r2_steps": 60, "r2_lr": 6.5e-5},
    "syllogism_fol": {"r1_steps": 85, "r1_lr": 1.1e-4, "r2_steps": 50, "r2_lr": 4.5e-5},
    "knights_knaves": {"r1_steps": 110, "r1_lr": 1.3e-4, "r2_steps": 60, "r2_lr": 6.0e-5},
    "bool_circuit": {"r1_steps": 90, "r1_lr": 1.1e-4, "r2_steps": 55, "r2_lr": 5.0e-5},
    "prop_deduction": {"r1_steps": 75, "r1_lr": 5.5e-5, "r2_steps": 55, "r2_lr": 2.8e-5},
}


def _save_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _select_winner_l21_mult(out_dir: Path, override_mult: Optional[float]) -> Tuple[float, str]:
    if override_mult is not None:
        return float(override_mult), f"cli_override({override_mult})"
    pb_path = out_dir / "phase_b04_summary.json"
    if not pb_path.is_file():
        return 1.0, "default_V_dec(no_phase_b_summary)"
    pb = json.loads(pb_path.read_text(encoding="utf-8"))
    st = pb.get("arm_summary", {})
    v_dec = float((st.get("V_dec") or {}).get("mean_combined_acc") or 0.0)
    v_curv = float((st.get("V_curv") or {}).get("mean_combined_acc") or 0.0)
    if v_curv > v_dec + 1e-4:
        return 0.25, f"phase_b_winner_V_curv({v_curv:.4f}>{v_dec:.4f})"
    return 1.0, f"phase_b_winner_V_dec({v_dec:.4f}>={v_curv:.4f})"


def _summarize_suite_rows(rows: List[Dict[str, object]]) -> Dict[str, object]:
    by_fam = {}
    for fam in sorted(set(r["family"] for r in rows)):
        sub = [r for r in rows if r["family"] == fam]
        by_fam[fam] = {
            "n": len(sub),
            "acc": round(float(np.mean([r["correct"] for r in sub])), 5),
            "proof_valid": round(float(np.mean([r["proof_valid"] for r in sub])), 5),
            "route_acc": round(float(np.mean([r["route_correct"] for r in sub])), 5),
        }
    return {
        "n": len(rows),
        "acc": round(float(np.mean([r["correct"] for r in rows])), 5),
        "proof_valid": round(float(np.mean([r["proof_valid"] for r in rows])), 5),
        "route_acc": round(float(np.mean([r["route_correct"] for r in rows])), 5),
        "unscorable": int(sum(1 for r in rows if not r["scorable"])),
        "per_family": by_fam,
    }


def run_phase_c(
    nanbeige_dir: Path,
    run02_dir: Path,
    out_dir: Path,
    nan02_manifest: Path,
    nan03_manifest: Path,
    worlds04_path: Path,
    l21_lr_mult_override: Optional[float] = None,
    para_aug_prob: float = 0.30,
    seed: int = 40691,
    max_new_tokens: int = 320,
    eval_batch_size: int = 8,
) -> Dict[str, object]:
    print("=== NAN-THETA-04 PHASE C: FULL 5-FAMILY LOOPMOLE V3 ASSEMBLY & 456-ITEM HEAD-TO-HEAD ===", flush=True)
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()

    l21_mult, mult_reason = _select_winner_l21_mult(out_dir, l21_lr_mult_override)
    print(f"[phase_c] Selected LoopMoLE v3 L21 LR multiplier = {l21_mult} ({mult_reason})", flush=True)

    suites04, sha04 = freeze_nan04_benchmark(nan02_manifest, nan03_manifest, worlds04_path)
    d02 = json.loads(nan02_manifest.read_text(encoding="utf-8"))
    train_items_all = [LogicItem(**r) for r in d02["splits"]["train"]]
    traces_all, prop_rescued = get_clean_v2_train_traces(train_items_all, run02_dir)

    vgrad_priors = torch.load(out_dir / "phase_b_vgrad_all5.pt", map_location="cpu", weights_only=False)
    neg_map: Dict[str, str] = json.loads((out_dir / "base_train_greedy_negs_all5.json").read_text(encoding="utf-8"))["neg_map"]

    embed_router_v2 = load_router_from_json(run02_dir / "router_bpd_theta27b_mole_v2_nanbeige.json")
    expert_sds_v2 = {
        cid: torch.load(run02_dir / f"ckpt_bpd_theta27b_mole_v2_nanbeige_E{cid}.pt", map_location="cpu", weights_only=True)
        for cid in range(5)
    }
    r_ckpt = torch.load(out_dir / "hidden_router_v3.pt", map_location="cpu", weights_only=False)
    h_router = HiddenStateRouter.from_state_dict(r_ckpt["routers"][r_ckpt["primary_name"]])

    base_model, tok = load_nanbeige43_bf16(nanbeige_dir, device="cuda")
    wrapper = DissectableNanbeigeWrapper(base_model)
    wrapper.eval()

    # 1. Train all 5 LoopMoLE v3 specialists (V_grad + Pruned Bridge-MLP-Only + 30% train-only paraphrase aug + SimPO!)
    expert_sds_v3: Dict[int, Dict[str, torch.Tensor]] = {}
    expert_train_logs: Dict[str, object] = {}

    for cid in range(5):
        fam = V2_CLUSTER_FAMILY[cid]
        ckpt_p = out_dir / f"ckpt_loopmole_v3_E{cid}.pt"
        log_p = out_dir / f"log_loopmole_v3_E{cid}.json"
        if ckpt_p.is_file() and log_p.is_file():
            expert_sds_v3[cid] = torch.load(ckpt_p, map_location="cpu", weights_only=True)
            expert_train_logs[f"E{cid}_{fam}"] = json.loads(log_p.read_text(encoding="utf-8"))
            print(f"[phase_c] Loaded cached LoopMoLE v3 E{cid} ({fam})", flush=True)
            continue

        t_e = time.time()
        e_seed = seed + cid * 97
        torch.manual_seed(e_seed)
        np.random.seed(e_seed)
        random.seed(e_seed)
        torch.cuda.reset_peak_memory_stats()

        fam_tr = [it for it in train_items_all if it.family == fam]
        # Build combined canonical (weight 1 - p) + train-only paraphrase (weight p) pool!
        tok_pos: List[Tuple[torch.Tensor, int, int]] = []
        tok_neg: Dict[int, Tuple[torch.Tensor, int, int]] = {}
        weights_r1: List[float] = []
        weights_r2: List[float] = []

        for i, it in enumerate(fam_tr):
            base_w = 2.2 if (fam == "prop_deduction" and it.id in prop_rescued) else 1.0
            has_neg = it.id in neg_map
            # Canonical copy
            c_idx = len(tok_pos)
            tok_pos.append(_tokenize_pair(tok, it.prompt, traces_all[it.id], max_target_tokens=260))
            if has_neg:
                tok_neg[c_idx] = _tokenize_pair(tok, it.prompt, neg_map[it.id], max_target_tokens=160)
            weights_r1.append(base_w * (1.0 - para_aug_prob))
            weights_r2.append(base_w * (1.0 - para_aug_prob) * (1.6 if has_neg else 1.0))

            # Strictly train-only programmatic paraphrase copy (same gold trace & negative!)
            p_prompt = paraphrase_train_prompt(fam, it.prompt, seed=e_seed + 10000 + i)
            p_idx = len(tok_pos)
            tok_pos.append(_tokenize_pair(tok, p_prompt, traces_all[it.id], max_target_tokens=260))
            if has_neg:
                tok_neg[p_idx] = _tokenize_pair(tok, p_prompt, neg_map[it.id], max_target_tokens=160)
            weights_r1.append(base_w * para_aug_prob)
            weights_r2.append(base_w * para_aug_prob * (1.6 if has_neg else 1.0))

        sched = V3_FAMILY_SCHEDULES[fam]
        r1_steps, r1_lr = int(sched["r1_steps"]), float(sched["r1_lr"])
        r2_steps, r2_lr = int(sched["r2_steps"]), float(sched["r2_lr"])
        rng = np.random.default_rng(e_seed)
        p1 = np.array(weights_r1, dtype=np.float64); p1 /= p1.sum()
        p2 = np.array(weights_r2, dtype=np.float64); p2 /= p2.sum()
        stream_r1 = rng.choice(len(tok_pos), size=r1_steps * 4, replace=True, p=p1).tolist()
        stream_r2 = rng.choice(len(tok_pos), size=r2_steps * 4, replace=True, p=p2).tolist()

        vg = vgrad_priors[fam]
        bases = {k: (v0.float(), v1.float()) for k, (v0, v1) in vg["bases_by_key"].items()}
        params, param_groups = install_pruned_bridge_mlp_expert(
            wrapper=wrapper,
            selected_layers=V2_EXPERT_LAYERS[cid],
            adapter_mode="loop_decoupled",
            default_ranks=(16, 16),
            init_bases=bases,
            init_mode="orthonormal",
            seed=e_seed,
            l21_lr_mult=l21_mult,
        )
        n_trainable = sum(p.numel() for p in params)
        assert n_trainable == 22_577_152

        print(f"[phase_c] Training LoopMoLE v3 E{cid} ({fam}, r1={r1_steps}@{r1_lr}, r2={r2_steps}@{r2_lr}, l21_mult={l21_mult}, para={para_aug_prob})...", flush=True)
        tr_stats = train_two_round_sft_simpo(
            wrapper=wrapper,
            params=params,
            param_groups=param_groups,
            tokenized_pos=tok_pos,
            tokenized_neg=tok_neg,
            stream_r1=stream_r1,
            stream_r2=stream_r2,
            r1_steps=r1_steps,
            r1_lr=r1_lr,
            r2_steps=r2_steps,
            r2_lr=r2_lr,
            grad_accum=4,
        )
        peak_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
        dose = adapter_dose_report(wrapper)
        sd = wrapper.save_adapter_state_dict()
        torch.save(sd, ckpt_p)
        expert_sds_v3[cid] = sd

        e_log = {
            "cluster_id": cid,
            "family": fam,
            "layers": V2_EXPERT_LAYERS[cid],
            "trainable_params": n_trainable,
            "l21_lr_mult": l21_mult,
            "para_aug_prob": para_aug_prob,
            "train_stats": tr_stats,
            "peak_vram_gb": peak_gb,
            "dose": dose,
            "elapsed_s": round(time.time() - t_e, 2),
        }
        _save_json(log_p, e_log)
        expert_train_logs[f"E{cid}_{fam}"] = e_log
        print(f"  [phase_c] E{cid} ({fam}) done in {e_log['elapsed_s']:.1f}s | r1_end={tr_stats['r1_loss_end']:.4f}, r2_end={tr_stats['r2_loss_end']:.4f} | peak={peak_gb:.2f}GiB", flush=True)

        wrapper.uninstall_modifications()
        gc.collect()
        torch.cuda.empty_cache()

    # 2. Full 4-Way End-to-End Evaluation across ALL 6 suites (456 brand-new NAN-THETA-04 items!)
    phase_a_live_path = out_dir / "phase_a_live_eval.json"
    phase_a_live = json.loads(phase_a_live_path.read_text(encoding="utf-8")) if phase_a_live_path.is_file() else {}

    suite_order = (
        "dev04_canonical",
        "dev04_paraphrase",
        "dev04_novel_template",
        "dev04_mixed_regime",
        "dev04_ood_arith",
        "dev04_ood_general",
    )

    def _make_single_plans(cids, scores=None):
        return [
            {"mode": "single_shot", "cid": c, "score": (round(float(scores[i]), 5) if scores is not None else None), "cos": None}
            for i, c in enumerate(cids)
        ]

    eval_4way: Dict[str, Dict[str, object]] = {}
    all_rows_by_sys: Dict[str, List[Dict[str, object]]] = defaultdict(list)

    for sname in suite_order:
        sitems = suites04[sname]
        cache_s = out_dir / f"phase_c_4way_{sname}.json"
        if cache_s.is_file():
            sdata = json.loads(cache_s.read_text(encoding="utf-8"))
            eval_4way[sname] = sdata
            for sys_k in ("base", "v2_embed", "v2_hidden_autoseq", "v3_hidden_autoseq"):
                all_rows_by_sys[sys_k].extend(sdata[f"rows_{sys_k}"])
            print(f"[phase_c] Loaded cached 4-way eval for {sname}", flush=True)
            continue

        print(f"\n[phase_c] 4-way eval on {sname} (n={len(sitems)})...", flush=True)
        hid_plans = plan_autoseq_routes(h_router, wrapper, tok, [it.prompt for it in sitems], batch_size=eval_batch_size)

        # Reuse Phase A live rows where bit-identical (zero wasted compute!)
        pa = phase_a_live.get(sname)
        if pa and "rows_base" in pa and "rows_v2_embed" in pa:
            rows_base = pa["rows_base"]
            rows_v2 = pa["rows_v2_embed"]
            rows_v2_hid = pa["rows_v2_autoseq"] if sname == "dev04_mixed_regime" else pa["rows_v2_hidden"]
            print(f"  [phase_c] Reused bit-identical Phase A Base / v2_embed / v2_hidden_autoseq rows for {sname}", flush=True)
        else:
            base_plans = _make_single_plans([None] * len(sitems))
            v2_cids, v2_sims = embed_router_v2.route(wrapper, tok, [it.prompt for it in sitems])
            v2_plans = _make_single_plans(v2_cids, v2_sims)

            rows_base = evaluate_autoseq_or_single(
                wrapper, tok, sitems, base_plans, expert_sds_v2, V2_EXPERT_LAYERS,
                pruned_bridge_mlp_only=False, enable_loop1_gates=True, max_new_tokens=max_new_tokens, batch_size=eval_batch_size, allow_autoseq=False,
            )
            rows_v2 = evaluate_autoseq_or_single(
                wrapper, tok, sitems, v2_plans, expert_sds_v2, V2_EXPERT_LAYERS,
                pruned_bridge_mlp_only=False, enable_loop1_gates=True, max_new_tokens=max_new_tokens, batch_size=eval_batch_size, allow_autoseq=False,
            )
            rows_v2_hid = evaluate_autoseq_or_single(
                wrapper, tok, sitems, hid_plans, expert_sds_v2, V2_EXPERT_LAYERS,
                pruned_bridge_mlp_only=False, enable_loop1_gates=True, max_new_tokens=max_new_tokens, batch_size=eval_batch_size, allow_autoseq=True,
            )

        # Always run brand-new LoopMoLE v3 (V_grad Pruned Bridge-MLP-Only + HiddenStateRouter + AutoSeq)!
        rows_v3 = evaluate_autoseq_or_single(
            wrapper, tok, sitems, hid_plans, expert_sds_v3, V2_EXPERT_LAYERS,
            pruned_bridge_mlp_only=True, enable_loop1_gates=False, max_new_tokens=max_new_tokens, batch_size=eval_batch_size, allow_autoseq=True,
        )
        rows_v3_1shot = None
        if sname == "dev04_mixed_regime":
            rows_v3_1shot = evaluate_autoseq_or_single(
                wrapper, tok, sitems, hid_plans, expert_sds_v3, V2_EXPERT_LAYERS,
                pruned_bridge_mlp_only=True, enable_loop1_gates=False, max_new_tokens=max_new_tokens, batch_size=eval_batch_size, allow_autoseq=False,
            )

        sdata = {
            "suite": sname,
            "n": len(sitems),
            "summary": {
                "base": _summarize_suite_rows(rows_base),
                "v2_embed": _summarize_suite_rows(rows_v2),
                "v2_hidden_autoseq": _summarize_suite_rows(rows_v2_hid),
                "v3_hidden_autoseq": _summarize_suite_rows(rows_v3),
                **({"v3_hidden_1shot": _summarize_suite_rows(rows_v3_1shot)} if rows_v3_1shot is not None else {}),
            },
            "paired": {
                "v3_vs_base": {k: v for k, v in paired_score(rows_base, rows_v3).items() if k != "world_effects"},
                "v3_vs_v2_embed": {k: v for k, v in paired_score(rows_v2, rows_v3).items() if k != "world_effects"},
                "v3_vs_v2_hidden_autoseq": {k: v for k, v in paired_score(rows_v2_hid, rows_v3).items() if k != "world_effects"},
                "v2_hidden_vs_v2_embed": {k: v for k, v in paired_score(rows_v2, rows_v2_hid).items() if k != "world_effects"},
            },
            "rows_base": rows_base,
            "rows_v2_embed": rows_v2,
            "rows_v2_hidden_autoseq": rows_v2_hid,
            "rows_v3_hidden_autoseq": rows_v3,
        }
        _save_json(cache_s, sdata)
        eval_4way[sname] = sdata
        for sys_k, rlist in (("base", rows_base), ("v2_embed", rows_v2), ("v2_hidden_autoseq", rows_v2_hid), ("v3_hidden_autoseq", rows_v3)):
            all_rows_by_sys[sys_k].extend(rlist)

        sm = sdata["summary"]
        print(
            f"  [{sname:20s}] Base={sm['base']['acc']*100:5.2f}% | v2={sm['v2_embed']['acc']*100:5.2f}% | "
            f"v2+HidSeq={sm['v2_hidden_autoseq']['acc']*100:5.2f}% | v3={sm['v3_hidden_autoseq']['acc']*100:5.2f}%",
            flush=True,
        )

    # Compute pooled logic (392 items: canon+para+novel+mixed) & pooled OOD (64 items: arith+general) & all 456!
    logic_suites = {"dev04_canonical", "dev04_paraphrase", "dev04_novel_template", "dev04_mixed_regime"}
    ood_suites = {"dev04_ood_arith", "dev04_ood_general"}

    def _agg(sys_k: str, allowed_suites: set) -> Dict[str, object]:
        sub = [r for r in all_rows_by_sys[sys_k] if r["suite"] in allowed_suites]
        return {
            "n": len(sub),
            "acc": round(float(np.mean([r["correct"] for r in sub])), 5),
            "proof_valid": round(float(np.mean([r["proof_valid"] for r in sub])), 5),
            "route_acc": round(float(np.mean([r["route_correct"] for r in sub])), 5),
        }

    pooled_summary = {}
    for sys_k in ("base", "v2_embed", "v2_hidden_autoseq", "v3_hidden_autoseq"):
        pooled_summary[sys_k] = {
            "all_logic_392": _agg(sys_k, logic_suites),
            "all_ood_64": _agg(sys_k, ood_suites),
            "all_456": _agg(sys_k, logic_suites | ood_suites),
        }

    out_summary = {
        "phase": "NAN-THETA-04_Phase_C_LoopMoLE_v3_Head_to_Head",
        "worlds04_sha256": sha04,
        "l21_lr_mult": l21_mult,
        "l21_lr_mult_reason": mult_reason,
        "para_aug_prob": para_aug_prob,
        "expert_trainable_params": 22_577_152,
        "elapsed_s": round(time.time() - t0, 2),
        "expert_training_logs": expert_train_logs,
        "per_suite_summary": {
            sname: {"summary": eval_4way[sname]["summary"], "paired": eval_4way[sname]["paired"]}
            for sname in suite_order
        },
        "pooled_summary": pooled_summary,
    }
    _save_json(out_dir / "phase_c_loopmole_v3_summary.json", out_summary)

    print("\n=== PHASE C 4-WAY HEAD-TO-HEAD SUMMARY (456 BRAND-NEW ITEMS) ===", flush=True)
    for sys_k in ("base", "v2_embed", "v2_hidden_autoseq", "v3_hidden_autoseq"):
        ps = pooled_summary[sys_k]
        print(
            f"  {sys_k:18s} | Logic-392={ps['all_logic_392']['acc']*100:5.2f}% (pv={ps['all_logic_392']['proof_valid']*100:5.1f}%) "
            f"| OOD-64={ps['all_ood_64']['acc']*100:5.2f}% | All-456={ps['all_456']['acc']*100:5.2f}%",
            flush=True,
        )

    del wrapper, base_model
    gc.collect()
    torch.cuda.empty_cache()
    return out_summary


def main() -> None:
    p = argparse.ArgumentParser(description="NAN-THETA-04 Phase C: Full 5-Family LoopMoLE v3 Assembly & 4-Way Eval")
    p.add_argument("--nanbeige-dir", type=Path, default=DEFAULT_NANBEIGE_DIR)
    p.add_argument("--run02-dir", type=Path, default=DEFAULT_RUN02_DIR)
    p.add_argument("--out-dir", type=Path, default=Path("./runs/nan_theta04_v1"))
    p.add_argument("--nan02-manifest", type=Path, default=Path(__file__).resolve().parent.parent / "nan_theta02" / "receipts" / "dataset_frozen.json")
    p.add_argument("--nan03-manifest", type=Path, default=Path(__file__).resolve().parent.parent / "nan_theta03" / "receipts" / "fresh_worlds_frozen.json")
    p.add_argument("--worlds04-path", type=Path, default=Path("./runs/nan_theta04_v1/worlds04_frozen.json"))
    p.add_argument("--l21-lr-mult", type=float, default=None)
    p.add_argument("--para-aug-prob", type=float, default=0.30)
    p.add_argument("--eval-batch-size", type=int, default=8)
    args = p.parse_args()
    run_phase_c(
        nanbeige_dir=args.nanbeige_dir,
        run02_dir=args.run02_dir,
        out_dir=args.out_dir,
        nan02_manifest=args.nan02_manifest,
        nan03_manifest=args.nan03_manifest,
        worlds04_path=args.worlds04_path,
        l21_lr_mult_override=args.l21_lr_mult,
        para_aug_prob=args.para_aug_prob,
        eval_batch_size=args.eval_batch_size,
    )


if __name__ == "__main__":
    main()
