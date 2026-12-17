"""Phase D: Router Generalization, Failure Decomposition & Multi-Regime Sequential Expert Selection.

Evaluates the frozen EmbedPromptRouter + published LoopMoLE v2 experts across:
  1. dev_fresh_canonical  (160 items)
  2. dev_fresh_paraphrase (160 semantic-preserving paraphrases of the exact same 160 worlds)
  3. novel_template       (32 unseen surface-template worlds across all 5 families)
  4. mixed_regime         (32 two-stage mixed worlds: 16 bool_then_constraint + 16 prop_then_syllogism)
  5. ood_arith            (32 fresh OOD arithmetic worlds)

Cleanly separates:
  - Routing accuracy, OOD abstention rate, and wrong-expert rate
  - Routing failure cost (oracle_expert_acc - routed_acc) vs within-expert failure rate (1 - oracle_expert_acc)
  - Single-shot vs Sequential Two-Stage Expert Handoff on mixed_regime prompts (candidate NAN-THETA-04 extension).
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ..nan_theta02.logic_evals import LOGIC_FAMILIES, RETENTION_FAMILY, extract_answer
from ..nan_theta02.nanbeige_deep_mod import load_nanbeige43_bf16
from .fresh_worlds import FreshItem, load_fresh_benchmark, verify_proof_validity
from .geometry import paired_score
from .harness import (
    DEFAULT_NANBEIGE_DIR,
    DEFAULT_OUT_DIR,
    DEFAULT_RUN02_DIR,
    DissectableNanbeigeWrapper,
    load_router_from_json,
)
from .phase_a_dissect import V2_CLUSTER_FAMILY, V2_EXPERT_LAYERS

FAM_TO_V2_CLUSTER: Dict[str, int] = {v: k for k, v in V2_CLUSTER_FAMILY.items()}


def _save_json(path: Path, obj: object) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _run_bucketed_eval(
    wrapper: DissectableNanbeigeWrapper,
    tokenizer,
    items: Sequence[FreshItem],
    assigned_cids: Sequence[Optional[int]],
    router_sims: Sequence[float],
    expert_sds: Dict[int, Dict[str, torch.Tensor]],
    max_new_tokens: int = 320,
    batch_size: int = 16,
) -> List[Dict[str, object]]:
    buckets: Dict[Optional[int], List[int]] = defaultdict(list)
    for idx, cid in enumerate(assigned_cids):
        buckets[cid].append(idx)

    preds: Dict[int, str] = {}
    for cid, idxs in sorted(buckets.items(), key=lambda kv: (-1 if kv[0] is None else kv[0])):
        wrapper.uninstall_modifications()
        if cid is not None and cid in expert_sds:
            wrapper.install_flex_modifications(
                selected_layers=V2_EXPERT_LAYERS[cid],
                default_ranks=(16, 16),
                alpha=32.0,
                adapter_mode="loop_decoupled",
                enable_bridge=True,
                bridge_dim=128,
                enable_loop1_gates=True,
                seed=1,
            )
            wrapper.load_adapter_state_dict(expert_sds[cid])
        outs = wrapper.generate_batched(
            tokenizer,
            [items[i].prompt for i in idxs],
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            use_chat_template=True,
            disable_thinking=True,
            temperature=0.0,
        )
        for orig_i, txt in zip(idxs, outs):
            preds[orig_i] = txt
    wrapper.uninstall_modifications()

    rows: List[Dict[str, object]] = []
    for i, it in enumerate(items):
        out = preds[i]
        pv = verify_proof_validity(it, out)
        cid = assigned_cids[i]
        true_cid = FAM_TO_V2_CLUSTER.get(it.family)
        rows.append(
            {
                "id": it.item_id,
                "world": it.world_id,
                "family": it.family,
                "suite": it.suite,
                "form": it.form,
                "gold": it.answer,
                "pred": pv["pred"],
                "correct": bool(pv["answer_correct"]),
                "proof_valid": bool(pv["proof_valid"]),
                "scorable": bool(pv["scorable"]),
                "assigned_expert": "OOD_BASE" if cid is None else f"E{cid}",
                "true_expert": "OOD_BASE" if true_cid is None else f"E{true_cid}",
                "route_correct": bool(cid == true_cid),
                "router_sim": round(float(router_sims[i]), 5),
                "output": out,
            }
        )
    return rows


def _summarize_suite_decomp(
    base_rows: List[Dict[str, object]],
    routed_rows: List[Dict[str, object]],
    oracle_rows: Optional[List[Dict[str, object]]],
) -> Dict[str, object]:
    n = len(routed_rows)
    base_acc = float(np.mean([r["correct"] for r in base_rows]))
    routed_acc = float(np.mean([r["correct"] for r in routed_rows]))
    routed_pv = float(np.mean([r["proof_valid"] for r in routed_rows]))
    route_acc = float(np.mean([r["route_correct"] for r in routed_rows]))
    abstain_rate = float(np.mean([r["assigned_expert"] == "OOD_BASE" for r in routed_rows]))
    wrong_exp_rate = float(np.mean([(not r["route_correct"]) and (r["assigned_expert"] != "OOD_BASE") for r in routed_rows]))
    unscorable = sum(1 for r in routed_rows if not r["scorable"])

    corr_routed = [r for r in routed_rows if r["route_correct"]]
    mis_routed = [r for r in routed_rows if not r["route_correct"]]

    by_fam = {}
    for fam in sorted(set(r["family"] for r in routed_rows)):
        bf = [r for r in base_rows if r["family"] == fam]
        rf = [r for r in routed_rows if r["family"] == fam]
        of = [r for r in oracle_rows if r["family"] == fam] if oracle_rows else []
        by_fam[fam] = {
            "n": len(rf),
            "base_acc": round(float(np.mean([r["correct"] for r in bf])), 5),
            "routed_acc": round(float(np.mean([r["correct"] for r in rf])), 5),
            "oracle_acc": round(float(np.mean([r["correct"] for r in of])), 5) if of else None,
            "route_acc": round(float(np.mean([r["route_correct"] for r in rf])), 5),
            "abstain_rate": round(float(np.mean([r["assigned_expert"] == "OOD_BASE" for r in rf])), 5),
            "mean_router_sim": round(float(np.mean([r["router_sim"] for r in rf])), 5),
            "route_dist": dict(sorted({k: sum(1 for r in rf if r["assigned_expert"] == k) for k in set(r["assigned_expert"] for r in rf)}.items())),
        }

    out = {
        "n": n,
        "base_acc": round(base_acc, 5),
        "routed_acc": round(routed_acc, 5),
        "routed_proof_valid": round(routed_pv, 5),
        "route_acc": round(route_acc, 5),
        "ood_abstention_rate": round(abstain_rate, 5),
        "wrong_expert_rate": round(wrong_exp_rate, 5),
        "unscorable_count": unscorable,
        "acc_when_correctly_routed": round(float(np.mean([r["correct"] for r in corr_routed])), 5) if corr_routed else None,
        "acc_when_misrouted": round(float(np.mean([r["correct"] for r in mis_routed])), 5) if mis_routed else None,
        "paired_routed_vs_base": {k: v for k, v in paired_score(base_rows, routed_rows).items() if k != "world_effects"},
        "per_family": by_fam,
    }
    if oracle_rows is not None:
        oracle_acc = float(np.mean([r["correct"] for r in oracle_rows]))
        out["oracle_expert_acc"] = round(oracle_acc, 5)
        out["routing_failure_gap_pp"] = round((oracle_acc - routed_acc) * 100.0, 3)
        out["within_expert_failure_rate"] = round(1.0 - oracle_acc, 5)
        out["paired_oracle_vs_routed"] = {k: v for k, v in paired_score(routed_rows, oracle_rows).items() if k != "world_effects"}
    return out


def _run_mixed_sequential_handoff(
    wrapper: DissectableNanbeigeWrapper,
    tokenizer,
    mixed_items: Sequence[FreshItem],
    expert_sds: Dict[int, Dict[str, torch.Tensor]],
    max_new_tokens: int = 320,
    batch_size: int = 16,
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    """Evaluate two-stage sequential expert handoff on mixed_regime prompts:
    Stage 1 -> run Stage-1 specialist (E3 bool_circuit or E4 prop_deduction) on Stage-1 sub-problem;
    Stage 2 -> substitute predicted Stage-1 output into canonical Stage-2 prompt and run Stage-2 specialist (E0 or E1)!
    """
    # 1. Stage 1: bucket by stage1_family
    s1_buckets: Dict[int, List[int]] = defaultdict(list)
    for i, it in enumerate(mixed_items):
        s1_fam = str(it.meta["stage1_family"])
        s1_buckets[FAM_TO_V2_CLUSTER[s1_fam]].append(i)

    s1_raw_outs: Dict[int, str] = {}
    for cid, idxs in sorted(s1_buckets.items()):
        wrapper.uninstall_modifications()
        wrapper.install_flex_modifications(
            selected_layers=V2_EXPERT_LAYERS[cid], default_ranks=(16, 16), alpha=32.0,
            adapter_mode="loop_decoupled", enable_bridge=True, bridge_dim=128, enable_loop1_gates=True, seed=1,
        )
        wrapper.load_adapter_state_dict(expert_sds[cid])
        outs = wrapper.generate_batched(
            tokenizer, [str(mixed_items[i].meta["stage1_prompt"]) for i in idxs],
            max_new_tokens=max_new_tokens, batch_size=batch_size, disable_thinking=True, temperature=0.0,
        )
        for orig_i, txt in zip(idxs, outs):
            s1_raw_outs[orig_i] = txt
    wrapper.uninstall_modifications()

    # 2. Construct Stage-2 canonical prompts conditioned on Stage-1 predicted output!
    s2_prompts: List[str] = []
    s1_correct_flags: List[bool] = []
    s1_preds: List[Optional[str]] = []

    for i, it in enumerate(mixed_items):
        m = it.meta
        s1_out = s1_raw_outs[i]
        if it.form == "mixed_bool_ord":
            pred_bits = extract_answer("bool_circuit", s1_out)
            pred_r0 = int(pred_bits[0]) if (pred_bits and len(pred_bits) >= 1 and pred_bits[0] in ("0", "1")) else None
            s1_ok = (pred_r0 == int(m["gold_r0"]))
            s1_preds.append(str(pred_r0))
            s1_correct_flags.append(s1_ok)
            cond_clue = str(m["cond_if_1"]) if (pred_r0 == 1) else str(m["cond_if_0"])
            pool = list(m["pool"])
            all_clues = list(m["base_clues"]) + [cond_clue]
            s2_p = (
                f"Arrange the five items ({', '.join(pool)}) in positions 1 to 5 from left to right. "
                "There is a unique valid ordering satisfying all clues.\n\n"
                "Clues:\n" + "\n".join(f"- {c}" for c in all_clues) + "\n\n"
                f"Give the 5-letter left-to-right order using each item's first letter ({', '.join(f'{w[0]}={w}' for w in pool)}).\n"
                "Think step by step briefly, then end with a single line: FINAL: <5-letter code>"
            )
            s2_prompts.append(s2_p)
        else:  # mixed_prop_syl
            pred_x = extract_answer("prop_deduction", s1_out)
            s1_ok = (pred_x == str(m["gold_x"]))
            s1_preds.append(pred_x)
            s1_correct_flags.append(s1_ok)
            cond_prem = str(m["cond_if_true"]) if (pred_x == "TRUE") else str(m["cond_if_false"])
            all_prems = [cond_prem] + list(m["base_syl_lines"])
            s2_p = (
                "Under standard first-order categorical logic (universal statements do not assume non-empty categories unless "
                "'Some' is stated), determine whether the Conclusion is logically VALID (entailed by all models of the premises), "
                "a CONTRADICTION (impossible in all models of the premises), or INVALID (neither entailed nor contradicted).\n\n"
                "Premises:\n" + "\n".join(f"- {p}" for p in all_prems) + "\n\n"
                f"Conclusion: {m['conclusion']}\n\n"
                "Think step by step briefly, then end with a single line: FINAL: VALID, FINAL: INVALID, or FINAL: CONTRADICTION"
            )
            s2_prompts.append(s2_p)

    # 3. Stage 2: bucket by stage2_family and run Stage-2 specialist!
    s2_buckets: Dict[int, List[int]] = defaultdict(list)
    for i, it in enumerate(mixed_items):
        s2_fam = str(it.meta["stage2_family"])
        s2_buckets[FAM_TO_V2_CLUSTER[s2_fam]].append(i)

    s2_raw_outs: Dict[int, str] = {}
    for cid, idxs in sorted(s2_buckets.items()):
        wrapper.uninstall_modifications()
        wrapper.install_flex_modifications(
            selected_layers=V2_EXPERT_LAYERS[cid], default_ranks=(16, 16), alpha=32.0,
            adapter_mode="loop_decoupled", enable_bridge=True, bridge_dim=128, enable_loop1_gates=True, seed=1,
        )
        wrapper.load_adapter_state_dict(expert_sds[cid])
        outs = wrapper.generate_batched(
            tokenizer, [s2_prompts[i] for i in idxs],
            max_new_tokens=max_new_tokens, batch_size=batch_size, disable_thinking=True, temperature=0.0,
        )
        for orig_i, txt in zip(idxs, outs):
            s2_raw_outs[orig_i] = txt
    wrapper.uninstall_modifications()

    rows = []
    for i, it in enumerate(mixed_items):
        out2 = s2_raw_outs[i]
        pv = verify_proof_validity(it, out2)
        rows.append(
            {
                "id": it.item_id,
                "world": it.world_id,
                "family": it.family,
                "form": it.form,
                "gold": it.answer,
                "pred": pv["pred"],
                "correct": bool(pv["answer_correct"]),
                "proof_valid": bool(pv["proof_valid"]),
                "stage1_pred": s1_preds[i],
                "stage1_correct": bool(s1_correct_flags[i]),
                "stage1_output": s1_raw_outs[i],
                "stage2_output": out2,
            }
        )
    by_form = {}
    for fm in ("mixed_bool_ord", "mixed_prop_syl"):
        sub = [r for r in rows if r["form"] == fm]
        by_form[fm] = {
            "n": len(sub),
            "stage1_acc": round(float(np.mean([r["stage1_correct"] for r in sub])), 5),
            "final_acc": round(float(np.mean([r["correct"] for r in sub])), 5),
            "final_acc_given_stage1_ok": round(float(np.mean([r["correct"] for r in sub if r["stage1_correct"]])), 5) if any(r["stage1_correct"] for r in sub) else None,
        }
    summary = {
        "n": len(rows),
        "stage1_acc": round(float(np.mean([r["stage1_correct"] for r in rows])), 5),
        "final_acc": round(float(np.mean([r["correct"] for r in rows])), 5),
        "by_form": by_form,
    }
    return rows, summary


def run_phase_d(
    nanbeige_dir: Path,
    run02_dir: Path,
    out_dir: Path,
    fresh_path: Path,
    max_new_tokens: int = 320,
    batch_size: int = 16,
) -> Dict[str, object]:
    print("=== PHASE D: ROUTER GENERALIZATION & MULTI-REGIME SEQUENTIAL SELECTION ===", flush=True)
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()

    suites = load_fresh_benchmark(fresh_path)
    expert_sds = {
        cid: torch.load(run02_dir / f"ckpt_bpd_theta27b_mole_v2_nanbeige_E{cid}.pt", map_location="cpu", weights_only=True)
        for cid in range(5)
    }
    router = load_router_from_json(run02_dir / "router_bpd_theta27b_mole_v2_nanbeige.json")

    base_model, tok = load_nanbeige43_bf16(nanbeige_dir, device="cuda")
    wrapper = DissectableNanbeigeWrapper(base_model)
    wrapper.eval()

    # Reuse Phase A canonical & OOD base/routed rows if available, otherwise run directly!
    def _eval_suite_all_modes(sname: str, items: Sequence[FreshItem], include_oracle: bool = True):
        cache_p = out_dir / f"phase_d_suite_{sname}.json"
        if cache_p.is_file():
            data = json.loads(cache_p.read_text(encoding="utf-8"))
            print(f"[phase_d] Loaded cached {sname}: routed={data['summary']['routed_acc']:.4f}, route_acc={data['summary']['route_acc']:.4f}", flush=True)
            return data

        routes, sims = router.route(wrapper, tok, [it.prompt for it in items])
        base_rows = _run_bucketed_eval(wrapper, tok, items, [None] * len(items), sims, expert_sds, max_new_tokens, batch_size)
        routed_rows = _run_bucketed_eval(wrapper, tok, items, routes, sims, expert_sds, max_new_tokens, batch_size)
        oracle_rows = None
        if include_oracle:
            oracle_cids = [FAM_TO_V2_CLUSTER.get(it.family) for it in items]
            oracle_rows = _run_bucketed_eval(wrapper, tok, items, oracle_cids, sims, expert_sds, max_new_tokens, batch_size)
        summary = _summarize_suite_decomp(base_rows, routed_rows, oracle_rows)
        payload = {"summary": summary, "base_rows": base_rows, "routed_rows": routed_rows, "oracle_rows": oracle_rows}
        _save_json(cache_p, payload)
        print(
            f"[phase_d] {sname:22s} | base={summary['base_acc']:.4f} routed={summary['routed_acc']:.4f} "
            f"oracle={summary.get('oracle_expert_acc')} | route_acc={summary['route_acc']:.4f} "
            f"abstain={summary['ood_abstention_rate']:.4f} | routing_gap={summary.get('routing_failure_gap_pp')}pp",
            flush=True,
        )
        gc.collect()
        torch.cuda.empty_cache()
        return payload

    res_canon = _eval_suite_all_modes("dev_fresh_canonical", suites["dev_fresh_canonical"], include_oracle=True)
    res_para = _eval_suite_all_modes("dev_fresh_paraphrase", suites["dev_fresh_paraphrase"], include_oracle=True)
    res_novel = _eval_suite_all_modes("novel_template", suites["novel_template"], include_oracle=True)
    res_ood = _eval_suite_all_modes("ood_arith", suites["ood_arith"], include_oracle=False)

    # Mixed multi-regime suite (5 modes: base, routed_single_shot, stage1_expert_only, stage2_expert_only, sequential_handoff!)
    mixed_cache = out_dir / "phase_d_suite_mixed_regime.json"
    if mixed_cache.is_file():
        res_mixed = json.loads(mixed_cache.read_text(encoding="utf-8"))
        print(f"[phase_d] Loaded cached mixed_regime: seq={res_mixed['summary']['sequential_two_stage_acc']:.4f}", flush=True)
    else:
        mitems = suites["mixed_regime"]
        m_routes, m_sims = router.route(wrapper, tok, [it.prompt for it in mitems])
        m_base = _run_bucketed_eval(wrapper, tok, mitems, [None] * len(mitems), m_sims, expert_sds, max_new_tokens, batch_size)
        m_routed = _run_bucketed_eval(wrapper, tok, mitems, m_routes, m_sims, expert_sds, max_new_tokens, batch_size)
        s1_cids = [FAM_TO_V2_CLUSTER[str(it.meta["stage1_family"])] for it in mitems]
        s2_cids = [FAM_TO_V2_CLUSTER[str(it.meta["stage2_family"])] for it in mitems]
        m_s1 = _run_bucketed_eval(wrapper, tok, mitems, s1_cids, m_sims, expert_sds, max_new_tokens, batch_size)
        m_s2 = _run_bucketed_eval(wrapper, tok, mitems, s2_cids, m_sims, expert_sds, max_new_tokens, batch_size)
        m_seq_rows, m_seq_sum = _run_mixed_sequential_handoff(wrapper, tok, mitems, expert_sds, max_new_tokens, batch_size)

        by_form = {}
        for fm in ("mixed_bool_ord", "mixed_prop_syl"):
            idx_f = [i for i, it in enumerate(mitems) if it.form == fm]
            by_form[fm] = {
                "n": len(idx_f),
                "base_acc": round(float(np.mean([m_base[i]["correct"] for i in idx_f])), 5),
                "routed_single_shot_acc": round(float(np.mean([m_routed[i]["correct"] for i in idx_f])), 5),
                "stage1_expert_only_acc": round(float(np.mean([m_s1[i]["correct"] for i in idx_f])), 5),
                "stage2_expert_only_acc": round(float(np.mean([m_s2[i]["correct"] for i in idx_f])), 5),
                "sequential_two_stage_acc": m_seq_sum["by_form"][fm]["final_acc"],
                "sequential_stage1_acc": m_seq_sum["by_form"][fm]["stage1_acc"],
                "routed_expert_dist": dict(sorted({k: sum(1 for i in idx_f if m_routed[i]["assigned_expert"] == k) for k in set(m_routed[i]["assigned_expert"] for i in idx_f)}.items())),
            }

        m_summary = {
            "n": len(mitems),
            "base_acc": round(float(np.mean([r["correct"] for r in m_base])), 5),
            "routed_single_shot_acc": round(float(np.mean([r["correct"] for r in m_routed])), 5),
            "stage1_expert_only_acc": round(float(np.mean([r["correct"] for r in m_s1])), 5),
            "stage2_expert_only_acc": round(float(np.mean([r["correct"] for r in m_s2])), 5),
            "sequential_two_stage_acc": m_seq_sum["final_acc"],
            "sequential_stage1_acc": m_seq_sum["stage1_acc"],
            "sequential_gain_over_routed_single_shot_pp": round((m_seq_sum["final_acc"] - float(np.mean([r["correct"] for r in m_routed]))) * 100.0, 3),
            "sequential_gain_over_best_single_expert_pp": round((m_seq_sum["final_acc"] - max(float(np.mean([r["correct"] for r in m_s1])), float(np.mean([r["correct"] for r in m_s2])))) * 100.0, 3),
            "paired_seq_vs_routed_single": {k: v for k, v in paired_score(m_routed, m_seq_rows).items() if k != "world_effects"},
            "paired_seq_vs_base": {k: v for k, v in paired_score(m_base, m_seq_rows).items() if k != "world_effects"},
            "by_form": by_form,
        }
        res_mixed = {"summary": m_summary, "base_rows": m_base, "routed_rows": m_routed, "s1_rows": m_s1, "s2_rows": m_s2, "seq_rows": m_seq_rows}
        _save_json(mixed_cache, res_mixed)
        print(
            f"[phase_d] mixed_regime (32) | base={m_summary['base_acc']:.4f} routed_1shot={m_summary['routed_single_shot_acc']:.4f} "
            f"s1_only={m_summary['stage1_expert_only_acc']:.4f} s2_only={m_summary['stage2_expert_only_acc']:.4f} "
            f"SEQ_2STAGE={m_summary['sequential_two_stage_acc']:.4f} (gain={m_summary['sequential_gain_over_routed_single_shot_pp']:+.2f}pp)",
            flush=True,
        )

    report = {
        "phase": "Phase_D_Router_Generalization_and_Multi_Regime",
        "evidence_tier": "native_development_only_sealed_partitions_untouched",
        "router_tau_ood": router.tau_ood,
        "suites": {
            "dev_fresh_canonical": res_canon["summary"],
            "dev_fresh_paraphrase": res_para["summary"],
            "novel_template": res_novel["summary"],
            "ood_arith": res_ood["summary"],
            "mixed_regime": res_mixed["summary"],
        },
        "nan_theta04_candidate_extension": {
            "proposal": "Sequential Multi-Stage Expert Selection / Token-Level Dynamic LoopMoLE Routing",
            "requires_sequential_selection": bool(res_mixed["summary"]["sequential_gain_over_routed_single_shot_pp"] > 3.0),
            "measured_seq_minus_single_shot_pp": res_mixed["summary"]["sequential_gain_over_routed_single_shot_pp"],
            "measured_seq_minus_best_single_expert_pp": res_mixed["summary"]["sequential_gain_over_best_single_expert_pp"],
        },
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3),
        "total_elapsed_s": round(time.time() - t0, 2),
    }
    _save_json(out_dir / "ROUTER_GENERALIZATION.json", report)
    del wrapper, base_model
    gc.collect()
    torch.cuda.empty_cache()
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nanbeige-dir", type=Path, default=DEFAULT_NANBEIGE_DIR)
    ap.add_argument("--run02-dir", type=Path, default=DEFAULT_RUN02_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--fresh-path", type=Path, default=DEFAULT_OUT_DIR / "fresh_worlds_frozen.json")
    ap.add_argument("--max-new-tokens", type=int, default=320)
    ap.add_argument("--eval-batch-size", type=int, default=16)
    args = ap.parse_args()
    run_phase_d(args.nanbeige_dir, args.run02_dir, args.out_dir, args.fresh_path, args.max_new_tokens, args.eval_batch_size)
    print("PHASE_D_COMPLETE", flush=True)
