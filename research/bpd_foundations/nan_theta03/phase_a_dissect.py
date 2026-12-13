"""Phase A: Reproduce and Causally Dissect Published Nanbeige4.3-3B LoopMoLE v2 on Fresh Development Worlds.

Evaluates 11 controlled conditions on 160 fresh canonical development worlds (32 x 5 families)
plus 32 fresh OOD arithmetic worlds (plus a 32-item exposed historical regression check):
  1. base_unmodified               : Untouched Base Nanbeige4.3-3B
  2. full_v2_routed                : Published LoopMoLE v2 (frozen EmbedPromptRouter)
  3. no_loop0_adapters             : Loop-0 adapters disabled (Loop-1 + bridge + gates intact)
  4. no_loop1_adapters             : Loop-1 adapters disabled (Loop-0 + bridge + gates intact)
  5. no_bridge_all                 : Inter-loop dark-fiber bridge disabled (gamma + MLP off)
  6. no_bridge_gamma_only          : Inter-loop bridge gamma disabled (MLP intact)
  7. no_bridge_mlp_only            : Inter-loop bridge MLP disabled (gamma intact)
  8. no_loop1_gates                : Loop-1 residual gates disabled
  9. mismatched_expert_derangement : Deterministic expert derangement ((cid + 1) % 5)
 10. calibrated_random_sham_both   : Physically calibrated random orthonormal adapters (Loop 0 + 1, matched RMS disp on train-only calib)
 11. calibrated_random_sham_loop1  : Physically calibrated random orthonormal adapters (Loop 1 only, matched RMS disp on train-only calib)

Records correctness, proof validity, recoveries, regressions, future-logit KL/L2/top1-flip,
Loop-0/Loop-1 RMS residual displacement & state radius, decode tokens, and latency.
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

from ..nan_theta02.logic_evals import LOGIC_FAMILIES, RETENTION_FAMILY
from ..nan_theta02.nanbeige_deep_mod import load_nanbeige43_bf16
from .fresh_worlds import FreshItem, load_fresh_benchmark, verify_proof_validity
from .geometry import paired_score
from .harness import (
    DEFAULT_NANBEIGE_DIR,
    DEFAULT_OUT_DIR,
    DEFAULT_RUN02_DIR,
    DissectableNanbeigeWrapper,
    adapter_dose_report,
    build_calibrated_random_sham_sd,
    capture_last_token_states,
    load_router_from_json,
    sha256_file,
    summarize_telemetry_vs_base,
)

V2_EXPERT_LAYERS: Dict[int, List[int]] = {
    0: [0, 1, 9, 10, 11, 12, 13, 14, 15, 21],
    1: [1, 9, 10, 11, 12, 13, 14, 15, 16, 21],
    2: [1, 9, 10, 11, 12, 13, 14, 15, 16, 21],
    3: [1, 9, 10, 11, 12, 13, 14, 15, 16, 21],
    4: [1, 9, 10, 11, 12, 13, 14, 15, 16, 21],
}

V2_CLUSTER_FAMILY: Dict[int, str] = {
    0: "constraint_order",
    1: "syllogism_fol",
    2: "knights_knaves",
    3: "bool_circuit",
    4: "prop_deduction",
}


def _save_json(path: Path, obj: object) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _eval_condition(
    cond_name: str,
    wrapper: DissectableNanbeigeWrapper,
    tokenizer,
    items: Sequence[FreshItem],
    routes: Sequence[Optional[int]],
    max_sims: Sequence[float],
    expert_sds: Dict[int, Dict[str, torch.Tensor]],
    toggles: Dict[str, bool],
    base_states: Optional[Dict[str, torch.Tensor]],
    force_base: bool = False,
    derange: bool = False,
    max_new_tokens: int = 320,
    batch_size: int = 16,
) -> Tuple[List[Dict[str, object]], Dict[str, object], Dict[str, torch.Tensor]]:
    t0 = time.time()
    n = len(items)
    eff_routes: List[Optional[int]] = []
    for r in routes:
        if force_base or r is None:
            eff_routes.append(None)
        elif derange:
            eff_routes.append((int(r) + 1) % 5)
        else:
            eff_routes.append(int(r))

    buckets: Dict[Optional[int], List[int]] = defaultdict(list)
    for idx, cid in enumerate(eff_routes):
        buckets[cid].append(idx)

    preds_by_idx: Dict[int, str] = {}
    h0_all = torch.empty((n, wrapper.hidden_size), dtype=torch.float32)
    h1_all = torch.empty((n, wrapper.hidden_size), dtype=torch.float32)
    # Only store logits for logic items (or all items) to compute exact KL/L2/top1 flip!
    vocab_sz = int(wrapper.base_model.lm_head.out_features)
    logits_all = torch.empty((n, vocab_sz), dtype=torch.float32)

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
            wrapper.set_component_toggles(
                loop0_adapters=toggles.get("loop0_adapters", True),
                loop1_adapters=toggles.get("loop1_adapters", True),
                bridge_gamma=toggles.get("bridge_gamma", True),
                bridge_mlp=toggles.get("bridge_mlp", True),
                loop1_gates=toggles.get("loop1_gates", True),
            )
        prompts_b = [items[i].prompt for i in idxs]
        # 1. Capture exact Loop-0/Loop-1 states and next-token logits
        st_b = capture_last_token_states(wrapper, tokenizer, prompts_b, batch_size=8, disable_thinking=True)
        for loc_i, orig_i in enumerate(idxs):
            h0_all[orig_i] = st_b["h0"][loc_i]
            h1_all[orig_i] = st_b["h1"][loc_i]
            logits_all[orig_i] = st_b["logits"][loc_i]
        del st_b

        # 2. Deterministic greedy rollout
        outs = wrapper.generate_batched(
            tokenizer,
            prompts_b,
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            use_chat_template=True,
            disable_thinking=True,
            temperature=0.0,
        )
        for orig_i, txt in zip(idxs, outs):
            preds_by_idx[orig_i] = txt
    wrapper.uninstall_modifications()
    elapsed = time.time() - t0

    cur_states = {"h0": h0_all, "h1": h1_all, "logits": logits_all}
    rows: List[Dict[str, object]] = []
    by_fam_acc: Dict[str, List[int]] = defaultdict(list)
    by_fam_pv: Dict[str, List[int]] = defaultdict(list)
    route_audit: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    decode_toks_all: List[int] = []

    for i, it in enumerate(items):
        out = preds_by_idx[i]
        pv = verify_proof_validity(it, out)
        n_tok = len(tokenizer.encode(out, add_special_tokens=False)) if out else 0
        decode_toks_all.append(n_tok)
        r_tag = "OOD_BASE" if eff_routes[i] is None else f"E{eff_routes[i]}"
        route_audit[it.family][r_tag] += 1
        by_fam_acc[it.family].append(int(pv["answer_correct"]))
        by_fam_pv[it.family].append(int(pv["proof_valid"]))
        rows.append(
            {
                "id": it.item_id,
                "world": it.world_id,
                "family": it.family,
                "suite": it.suite,
                "gold": it.answer,
                "pred": pv["pred"],
                "correct": bool(pv["answer_correct"]),
                "proof_valid": bool(pv["proof_valid"]),
                "scorable": bool(pv["scorable"]),
                "routed_expert": r_tag,
                "router_sim": round(float(max_sims[i]), 5),
                "decode_tokens": int(n_tok),
                "output": out,
            }
        )

    # Telemetry computed on logic items (first 160) vs Base
    logic_idx = [i for i, it in enumerate(items) if it.family in LOGIC_FAMILIES]
    if base_states is not None:
        tel_logic = summarize_telemetry_vs_base(
            {k: v[logic_idx] for k, v in cur_states.items()},
            {k: v[logic_idx] for k, v in base_states.items()},
        )
    else:
        tel_logic = summarize_telemetry_vs_base(
            {k: v[logic_idx] for k, v in cur_states.items()},
            {k: v[logic_idx] for k, v in cur_states.items()},
        )

    logic_acc = float(np.mean([r["correct"] for r in rows if r["family"] in LOGIC_FAMILIES]))
    logic_pv = float(np.mean([r["proof_valid"] for r in rows if r["family"] in LOGIC_FAMILIES]))
    ood_rows = [r for r in rows if r["family"] == RETENTION_FAMILY]
    ood_acc = float(np.mean([r["correct"] for r in ood_rows])) if ood_rows else None

    summary = {
        "condition": cond_name,
        "toggles": dict(toggles),
        "force_base": bool(force_base),
        "derange": bool(derange),
        "n_logic": len(logic_idx),
        "n_ood": len(ood_rows),
        "logic_acc": round(logic_acc, 5),
        "logic_proof_valid": round(logic_pv, 5),
        "ood_arith_acc": round(ood_acc, 5) if ood_acc is not None else None,
        "per_family_acc": {f: round(float(np.mean(v)), 5) for f, v in sorted(by_fam_acc.items())},
        "per_family_proof_valid": {f: round(float(np.mean(v)), 5) for f, v in sorted(by_fam_pv.items())},
        "route_audit": {k: dict(v) for k, v in route_audit.items()},
        "telemetry_logic_vs_base": tel_logic,
        "elapsed_s": round(elapsed, 2),
        "sec_per_item": round(elapsed / max(n, 1), 3),
        "mean_decode_tokens": round(float(np.mean(decode_toks_all)), 2),
        "total_decode_tokens": int(sum(decode_toks_all)),
    }
    return rows, summary, cur_states


def run_phase_a(
    nanbeige_dir: Path,
    run02_dir: Path,
    out_dir: Path,
    fresh_path: Path,
    max_new_tokens: int = 320,
    batch_size: int = 16,
) -> Dict[str, object]:
    print("=== PHASE A: LOOPMOLE V2 REPRODUCTION & CAUSAL DISSECTION ===", flush=True)
    t_phase = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()

    suites = load_fresh_benchmark(fresh_path)
    eval_items: List[FreshItem] = list(suites["dev_fresh_canonical"]) + list(suites["ood_arith"])
    calib_items: List[FreshItem] = list(suites["calib_train_only"])

    # Load published v2 checkpoints & verify SHA-256
    expert_sds: Dict[int, Dict[str, torch.Tensor]] = {}
    ckpt_hashes: Dict[str, str] = {}
    for cid in range(5):
        p = run02_dir / f"ckpt_bpd_theta27b_mole_v2_nanbeige_E{cid}.pt"
        ckpt_hashes[f"E{cid}"] = sha256_file(p)
        expert_sds[cid] = torch.load(p, map_location="cpu", weights_only=True)

    router_path = run02_dir / "router_bpd_theta27b_mole_v2_nanbeige.json"
    ckpt_hashes["router"] = sha256_file(router_path)
    router = load_router_from_json(router_path)

    base_model, tok = load_nanbeige43_bf16(nanbeige_dir, device="cuda")
    wrapper = DissectableNanbeigeWrapper(base_model)
    wrapper.eval()

    # Fixed frozen router decisions on eval_items (identical across all non-deranged conditions!)
    routes, max_sims = router.route(wrapper, tok, [it.prompt for it in eval_items])

    # 1. Calibrate physically matched random shams STRICTLY on calib_train_only (40 train prompts, NEVER scored readout!)
    calib_path = out_dir / "phase_a_sham_calibration.json"
    sham_both_pt = out_dir / "phase_a_sham_both_sds.pt"
    sham_lp1_pt = out_dir / "phase_a_sham_loop1_sds.pt"
    if calib_path.is_file() and sham_both_pt.is_file() and sham_lp1_pt.is_file():
        calib_receipt = json.loads(calib_path.read_text(encoding="utf-8"))
        sham_both_sds = torch.load(sham_both_pt, map_location="cpu", weights_only=True)
        sham_lp1_sds = torch.load(sham_lp1_pt, map_location="cpu", weights_only=True)
        print("[phase_a] Loaded cached train-only calibrated random shams.", flush=True)
    else:
        print("[phase_a] Calibrating physically matched random shams on 40 train-only prompts...", flush=True)
        calib_by_fam: Dict[str, List[str]] = defaultdict(list)
        for it in calib_items:
            calib_by_fam[it.family].append(it.prompt)

        sham_both_sds: Dict[int, Dict[str, torch.Tensor]] = {}
        sham_lp1_sds: Dict[int, Dict[str, torch.Tensor]] = {}
        calib_receipt: Dict[str, object] = {"both": {}, "loop1": {}}

        for cid in range(5):
            fam = V2_CLUSTER_FAMILY[cid]
            c_prompts = calib_by_fam[fam]
            wrapper.uninstall_modifications()
            base_c_states = capture_last_token_states(wrapper, tok, c_prompts, batch_size=8, disable_thinking=True)
            sd_b, info_b = build_calibrated_random_sham_sd(
                wrapper, tok, expert_sds[cid], V2_EXPERT_LAYERS[cid], c_prompts, base_c_states,
                pass_mode="both", seed=9100 + cid * 37,
            )
            sd_1, info_1 = build_calibrated_random_sham_sd(
                wrapper, tok, expert_sds[cid], V2_EXPERT_LAYERS[cid], c_prompts, base_c_states,
                pass_mode="loop1", seed=9200 + cid * 37,
            )
            sham_both_sds[cid] = sd_b
            sham_lp1_sds[cid] = sd_1
            calib_receipt["both"][f"E{cid}_{fam}"] = info_b
            calib_receipt["loop1"][f"E{cid}_{fam}"] = info_1
            print(f"  [calib E{cid} {fam}] both mismatch={info_b['rel_disp_mismatch_pct']}% | loop1 mismatch={info_1['rel_disp_mismatch_pct']}%", flush=True)
        _save_json(calib_path, calib_receipt)
        torch.save(sham_both_sds, sham_both_pt)
        torch.save(sham_lp1_sds, sham_lp1_pt)

    # 2. Define the 11 causal dissection conditions
    conditions = [
        ("base_unmodified", expert_sds, {}, True, False),
        ("full_v2_routed", expert_sds, {"loop0_adapters": True, "loop1_adapters": True, "bridge_gamma": True, "bridge_mlp": True, "loop1_gates": True}, False, False),
        ("no_loop0_adapters", expert_sds, {"loop0_adapters": False, "loop1_adapters": True, "bridge_gamma": True, "bridge_mlp": True, "loop1_gates": True}, False, False),
        ("no_loop1_adapters", expert_sds, {"loop0_adapters": True, "loop1_adapters": False, "bridge_gamma": True, "bridge_mlp": True, "loop1_gates": True}, False, False),
        ("no_bridge_all", expert_sds, {"loop0_adapters": True, "loop1_adapters": True, "bridge_gamma": False, "bridge_mlp": False, "loop1_gates": True}, False, False),
        ("no_bridge_gamma_only", expert_sds, {"loop0_adapters": True, "loop1_adapters": True, "bridge_gamma": False, "bridge_mlp": True, "loop1_gates": True}, False, False),
        ("no_bridge_mlp_only", expert_sds, {"loop0_adapters": True, "loop1_adapters": True, "bridge_gamma": True, "bridge_mlp": False, "loop1_gates": True}, False, False),
        ("no_loop1_gates", expert_sds, {"loop0_adapters": True, "loop1_adapters": True, "bridge_gamma": True, "bridge_mlp": True, "loop1_gates": False}, False, False),
        ("mismatched_expert_derangement", expert_sds, {"loop0_adapters": True, "loop1_adapters": True, "bridge_gamma": True, "bridge_mlp": True, "loop1_gates": True}, False, True),
        ("calibrated_random_sham_both", sham_both_sds, {"loop0_adapters": True, "loop1_adapters": True, "bridge_gamma": False, "bridge_mlp": False, "loop1_gates": False}, False, False),
        ("calibrated_random_sham_loop1", sham_lp1_sds, {"loop0_adapters": False, "loop1_adapters": True, "bridge_gamma": False, "bridge_mlp": False, "loop1_gates": False}, False, False),
    ]

    # Always capture base_states first (fast ~4s) so resumed conditions still compute exact telemetry!
    wrapper.uninstall_modifications()
    base_states_cache = capture_last_token_states(wrapper, tok, [it.prompt for it in eval_items], batch_size=8, disable_thinking=True)

    all_summaries: Dict[str, Dict[str, object]] = {}
    all_rows: Dict[str, List[Dict[str, object]]] = {}

    for cname, sds, toggles, force_base, derange in conditions:
        cond_file = out_dir / f"phase_a_cond_{cname}.json"
        if cond_file.is_file():
            cached = json.loads(cond_file.read_text(encoding="utf-8"))
            all_summaries[cname] = cached["summary"]
            all_rows[cname] = cached["rows"]
            print(f"[phase_a] Loaded cached {cname}: logic_acc={cached['summary']['logic_acc']:.4f}, pv={cached['summary']['logic_proof_valid']:.4f}", flush=True)
            continue

        rows, summary, _states = _eval_condition(
            cname, wrapper, tok, eval_items, routes, max_sims, sds, toggles,
            base_states=base_states_cache, force_base=force_base, derange=derange,
            max_new_tokens=max_new_tokens, batch_size=batch_size,
        )
        _save_json(cond_file, {"summary": summary, "rows": rows})
        all_summaries[cname] = summary
        all_rows[cname] = rows
        print(
            f"[phase_a] {cname:30s} | logic_acc={summary['logic_acc']:.4f} | pv={summary['logic_proof_valid']:.4f} "
            f"| ood={summary['ood_arith_acc']} | lp1_disp={summary['telemetry_logic_vs_base']['loop1_rms_disp_mean']:.4f} "
            f"| kl={summary['telemetry_logic_vs_base']['future_logit_kl_mean']:.4f} | {summary['elapsed_s']}s",
            flush=True,
        )
        gc.collect()
        torch.cuda.empty_cache()

    # 3. Exposed historical regression diagnostic (32 items from historical heldout_320, explicitly labeled exposed!)
    exp_diag_path = out_dir / "phase_a_exposed_regression_check.json"
    if exp_diag_path.is_file():
        exposed_diag = json.loads(exp_diag_path.read_text(encoding="utf-8"))
    else:
        hist_ds = json.loads((run02_dir / "dataset_frozen.json").read_text(encoding="utf-8"))
        hist_preds = {r["id"]: r for r in json.loads((run02_dir / "preds_bpd_theta27b_mole_v2_nanbeige_heldout.json").read_text(encoding="utf-8"))}
        ho_rows = hist_ds["splits"]["heldout_dev"]
        sample_ho = []
        by_f = defaultdict(list)
        for r in ho_rows:
            if r["family"] in LOGIC_FAMILIES:
                by_f[r["family"]].append(r)
        for f in LOGIC_FAMILIES:
            for r in by_f[f][:6]:
                sample_ho.append(
                    FreshItem(r["item_id"], r["item_id"], r["family"], "exposed_hist320", "exposed", r["prompt"], r["answer"], r.get("trace", ""), r["fingerprint"], r.get("meta", {}))
                )
        r_ho, s_ho = router.route(wrapper, tok, [it.prompt for it in sample_ho])
        rows_ho, sum_ho, _ = _eval_condition(
            "exposed_regression_30", wrapper, tok, sample_ho, r_ho, s_ho, expert_sds,
            {"loop0_adapters": True, "loop1_adapters": True, "bridge_gamma": True, "bridge_mlp": True, "loop1_gates": True},
            base_states=None, force_base=False, derange=False, max_new_tokens=max_new_tokens, batch_size=batch_size,
        )
        exact_corr_matches = sum(1 for r in rows_ho if bool(r["correct"]) == bool(hist_preds[r["id"]]["correct"]))
        exact_txt_matches = sum(1 for r in rows_ho if r["output"].strip() == hist_preds[r["id"]]["output"].strip())
        exposed_diag = {
            "label": "EXPOSED_HISTORICAL_REGRESSION_DIAGNOSTIC_ONLY",
            "n_items": len(rows_ho),
            "replayed_acc": sum_ho["logic_acc"],
            "historical_acc_on_same_items": round(float(np.mean([bool(hist_preds[r["id"]]["correct"]) for r in rows_ho])), 5),
            "exact_correctness_matches": exact_corr_matches,
            "exact_text_matches": exact_txt_matches,
        }
        _save_json(exp_diag_path, exposed_diag)
        print(f"[phase_a] Exposed regression diagnostic (30 items): corr_match={exact_corr_matches}/30, txt_match={exact_txt_matches}/30", flush=True)

    # 4. Exact paired_score (using geometry.py!) for every condition vs Base AND vs full_v2_routed
    base_logic = [r for r in all_rows["base_unmodified"] if r["family"] in LOGIC_FAMILIES]
    full_logic = [r for r in all_rows["full_v2_routed"] if r["family"] in LOGIC_FAMILIES]

    paired_vs_base: Dict[str, object] = {}
    paired_vs_full: Dict[str, object] = {}
    for cname, rows in all_rows.items():
        c_logic = [r for r in rows if r["family"] in LOGIC_FAMILIES]
        pb = paired_score(base_logic, c_logic)
        pf = paired_score(full_logic, c_logic)
        paired_vs_base[cname] = {k: v for k, v in pb.items() if k != "world_effects"}
        paired_vs_base[cname]["delta_pp"] = round(pb["item_delta"] * 100.0, 3)
        paired_vs_full[cname] = {k: v for k, v in pf.items() if k != "world_effects"}
        paired_vs_full[cname]["delta_pp"] = round(pf["item_delta"] * 100.0, 3)

    # Causal Loop-1 vs Loop-0 attribution summary
    gain_full = all_summaries["full_v2_routed"]["logic_acc"] - all_summaries["base_unmodified"]["logic_acc"]
    gain_lp1_only = all_summaries["no_loop0_adapters"]["logic_acc"] - all_summaries["base_unmodified"]["logic_acc"]
    gain_lp0_only = all_summaries["no_loop1_adapters"]["logic_acc"] - all_summaries["base_unmodified"]["logic_acc"]
    drop_remove_lp1 = all_summaries["full_v2_routed"]["logic_acc"] - all_summaries["no_loop1_adapters"]["logic_acc"]
    drop_remove_lp0 = all_summaries["full_v2_routed"]["logic_acc"] - all_summaries["no_loop0_adapters"]["logic_acc"]
    drop_remove_bridge = all_summaries["full_v2_routed"]["logic_acc"] - all_summaries["no_bridge_all"]["logic_acc"]
    drop_remove_gates = all_summaries["full_v2_routed"]["logic_acc"] - all_summaries["no_loop1_gates"]["logic_acc"]

    loop_attribution = {
        "full_gain_over_base_pp": round(gain_full * 100.0, 3),
        "loop1_alone_retained_gain_pp": round(gain_lp1_only * 100.0, 3),
        "loop0_alone_retained_gain_pp": round(gain_lp0_only * 100.0, 3),
        "drop_when_removing_loop1_pp": round(drop_remove_lp1 * 100.0, 3),
        "drop_when_removing_loop0_pp": round(drop_remove_lp0 * 100.0, 3),
        "drop_when_removing_bridge_pp": round(drop_remove_bridge * 100.0, 3),
        "drop_when_removing_loop1_gates_pp": round(drop_remove_gates * 100.0, 3),
        "loop1_share_of_total_gain_pct": round(100.0 * drop_remove_lp1 / max(gain_full, 1e-6), 2),
        "loop1_alone_retention_pct": round(100.0 * gain_lp1_only / max(gain_full, 1e-6), 2),
        "loop1_carries_majority": bool(drop_remove_lp1 > drop_remove_lp0 and gain_lp1_only > gain_lp0_only),
    }

    phase_a_summary = {
        "phase": "Phase_A_LoopMoLE_v2_Causal_Dissection",
        "evidence_tier": "native_development_only_sealed_partitions_untouched",
        "fresh_worlds_sha256": sha256_file(fresh_path),
        "published_checkpoint_sha256": ckpt_hashes,
        "sham_calibration_train_only": calib_receipt,
        "exposed_regression_diagnostic": exposed_diag,
        "loop_causal_attribution": loop_attribution,
        "conditions": all_summaries,
        "paired_vs_base_logic160": paired_vs_base,
        "paired_vs_full_v2_logic160": paired_vs_full,
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3),
        "total_elapsed_s": round(time.time() - t_phase, 2),
    }
    _save_json(out_dir / "phase_a_summary.json", phase_a_summary)
    print("\n=== PHASE A LOOP CAUSAL ATTRIBUTION ===", flush=True)
    print(json.dumps(loop_attribution, indent=2), flush=True)

    del wrapper, base_model
    gc.collect()
    torch.cuda.empty_cache()
    return phase_a_summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nanbeige-dir", type=Path, default=DEFAULT_NANBEIGE_DIR)
    ap.add_argument("--run02-dir", type=Path, default=DEFAULT_RUN02_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--fresh-path", type=Path, default=DEFAULT_OUT_DIR / "fresh_worlds_frozen.json")
    ap.add_argument("--max-new-tokens", type=int, default=320)
    ap.add_argument("--eval-batch-size", type=int, default=16)
    args = ap.parse_args()
    run_phase_a(args.nanbeige_dir, args.run02_dir, args.out_dir, args.fresh_path, args.max_new_tokens, args.eval_batch_size)
    print("PHASE_A_COMPLETE", flush=True)
