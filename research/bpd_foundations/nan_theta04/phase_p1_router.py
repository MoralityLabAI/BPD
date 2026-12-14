"""Priority 1: Paraphrase-Robust Internal Semantic Router & Independent OOD Risk Audit.

Compares:
  1. orig_v2_frozen                    : Original NAN-THETA-02 EmbedPromptRouter (tau=0.96645, unmodified)
  2. orig_embed_recalibrated           : Original EmbedPromptRouter features, (score, margin) recalibrated on tune
  3. embed_para_centroid               : Mean input embeddings fit on canonical+paraphrase train, tuned on tune
  4. lexical_tfidf_len                 : Inexpensive lexical TF-IDF + length baseline (exposes lexical shortcuts)
  5. hidden_L10_raw_centroid           : Frozen Base Loop-0 L10 hidden-state pooling, centroids fit on train_aug
  6. hidden_L14_raw_centroid           : Frozen Base Loop-0 L14 hidden-state pooling, centroids fit on train_aug
  7. hidden_L10_centered_centroid      : Frozen Base Loop-0 L10 train-mean-centered hidden pooling
  8. hidden_L14_centered_centroid      : Frozen Base Loop-0 L14 train-mean-centered hidden pooling (default primary)
  9. concat_embed_L14_centered_centroid: Concatenated train-centered [embed; hidden_L14]

Strict split isolation (asserted via router_native.assert_disjoint):
  - FIT:    p1_router_train_aug (960 authorized NAN-THETA-02 train worlds x 3 forms = 2,880 prompts)
  - TUNE:   p1_router_tune (100 logic worlds x 2 + 20 tune novel + 60 tune OOD worlds x 2)
  - LOCK:   Select & freeze ONE primary neural policy on TUNE before touching READOUT or OOD_AUDIT!
  - READOUT (independent): 160 canonical + 160 paraphrase + 40 unseen-domain novel worlds
  - OOD AUDIT (independent): 130 canonical OOD worlds x 2 forms across 4 strata (arithmetic, code, word/text, logic-lookalike)
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ..nan_theta02.logic_evals import LOGIC_FAMILIES
from ..nan_theta02.nanbeige_deep_mod import load_nanbeige43_bf16
from ..nan_theta02.stats_evalmath import exact_mcnemar_two_sided
from ..nan_theta03.fresh_worlds import FreshItem, verify_proof_validity
from ..nan_theta03.geometry import paired_score
from ..nan_theta03.harness import DissectableNanbeigeWrapper, sha256_file
from ..nan_theta03.phase_a_dissect import V2_EXPERT_LAYERS
from .router_native import (
    EXPERT_TO_CID,
    FAMILY_TO_EXPERT,
    CenteredFeatureTransform,
    LexicalFeatureExtractor,
    assert_disjoint,
    build_router_rows,
    build_score_margin_grid,
    choose_policy,
    concat_normalized_features,
    evaluate_policy_from_ranked,
    extract_embed_features,
    extract_hidden_features,
    fit_centroids,
    independent_risk_audit,
    rank_experts,
    rank_with_original_embed_router,
)
from .worlds04 import load_worlds04


def _save_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _world_bootstrap_ci(world_effects: Dict[str, float], n_boot: int = 10000, seed: int = 20261214) -> List[float]:
    vals = np.asarray([world_effects[k] for k in sorted(world_effects)], dtype=np.float64)
    if len(vals) <= 1:
        v = round(float(vals.mean()) * 100.0, 3) if len(vals) else 0.0
        return [v, v]
    rng = np.random.default_rng(seed)
    means = vals[rng.integers(0, len(vals), size=(n_boot, len(vals)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo) * 100.0, 3), round(float(hi) * 100.0, 3)]


def _score_stratum_ood(
    ood_items: Sequence[FreshItem],
    actions_by_id: Dict[str, str],
) -> Dict[str, Any]:
    """Compute exact per-stratum, unrelated-pooled, and all-pooled world-level OOD false activations + Clopper-Pearson 95% UCB."""
    by_world: Dict[str, List[FreshItem]] = defaultdict(list)
    for it in ood_items:
        by_world[it.world_id].append(it)

    strata_counts: Dict[str, List[int]] = defaultdict(lambda: [0, 0])  # [n_worlds, n_false_act]
    unrel_n = unrel_fa = all_n = all_fa = 0
    false_act_world_ids: List[str] = []

    for wid, its in sorted(by_world.items()):
        stratum = str(its[0].meta.get("stratum", "unknown"))
        triggered = any(actions_by_id[it.item_id] != "BASE" for it in its)
        strata_counts[stratum][0] += 1
        all_n += 1
        if triggered:
            strata_counts[stratum][1] += 1
            all_fa += 1
            false_act_world_ids.append(wid)
        if stratum != "ood_logic_lookalike":
            unrel_n += 1
            if triggered:
                unrel_fa += 1

    per_stratum = {}
    for st, (nw, nfa) in sorted(strata_counts.items()):
        per_stratum[st] = {
            "ood_worlds": nw,
            "false_activation_worlds": nfa,
            "false_activation_rate": round(nfa / max(nw, 1), 5),
            "one_sided_95pct_ucb": round(independent_risk_audit(nw, nfa, alpha=0.05), 5),
        }

    return {
        "pooled_all_strata": {
            "ood_worlds": all_n,
            "false_activation_worlds": all_fa,
            "false_activation_rate": round(all_fa / max(all_n, 1), 5),
            "one_sided_95pct_ucb": round(independent_risk_audit(all_n, all_fa, alpha=0.05), 5),
            "below_5pct_ucb": bool(independent_risk_audit(all_n, all_fa, alpha=0.05) < 0.05),
        },
        "pooled_unrelated_non_lookalike": {
            "ood_worlds": unrel_n,
            "false_activation_worlds": unrel_fa,
            "false_activation_rate": round(unrel_fa / max(unrel_n, 1), 5),
            "one_sided_95pct_ucb": round(independent_risk_audit(unrel_n, unrel_fa, alpha=0.05), 5),
            "below_5pct_ucb": bool(independent_risk_audit(unrel_n, unrel_fa, alpha=0.05) < 0.05),
        },
        "per_stratum": per_stratum,
        "false_activation_world_ids": false_act_world_ids,
    }


def _evaluate_logic_routing_metrics(
    items: Sequence[FreshItem],
    actions_by_id: Dict[str, str],
) -> Dict[str, Any]:
    n = len(items)
    corr = wrong = abst = 0
    by_fam: Dict[str, Dict[str, int]] = defaultdict(lambda: {"n": 0, "correct": 0, "wrong": 0, "abstain": 0})
    for it in items:
        true_e = FAMILY_TO_EXPERT[it.family]
        act = actions_by_id[it.item_id]
        by_fam[it.family]["n"] += 1
        if act == true_e:
            corr += 1
            by_fam[it.family]["correct"] += 1
        elif act == "BASE":
            abst += 1
            by_fam[it.family]["abstain"] += 1
        else:
            wrong += 1
            by_fam[it.family]["wrong"] += 1
    return {
        "n_items": n,
        "route_correct_rate": round(corr / max(n, 1), 5),
        "abstention_rate": round(abst / max(n, 1), 5),
        "wrong_expert_rate": round(wrong / max(n, 1), 5),
        "per_family": {
            f: {
                "n": d["n"],
                "route_correct": round(d["correct"] / max(d["n"], 1), 5),
                "abstain": round(d["abstain"] / max(d["n"], 1), 5),
                "wrong_expert": round(d["wrong"] / max(d["n"], 1), 5),
            }
            for f, d in sorted(by_fam.items())
        },
    }


def _generate_needed_predictions(
    wrapper: DissectableNanbeigeWrapper,
    tokenizer,
    expert_sds: Dict[int, Dict[str, torch.Tensor]],
    items_by_id: Dict[str, FreshItem],
    needed_pairs: Sequence[Tuple[str, str]],  # (item_id, expert_label e.g. "BASE" | "E0".."E4")
    cache_path: Path,
    max_new_tokens: int = 320,
    batch_size: int = 8,
) -> Dict[str, str]:
    """Generate and cache exact deterministic predictions for every unique (item_id, expert_label) pair needed."""
    cache: Dict[str, str] = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.is_file() else {}
    missing_by_exp: Dict[str, List[str]] = defaultdict(list)
    for item_id, exp in sorted(set(needed_pairs)):
        k = f"{item_id}||{exp}"
        if k not in cache:
            missing_by_exp[exp].append(item_id)

    total_missing = sum(len(v) for v in missing_by_exp.values())
    if total_missing == 0:
        return cache

    print(f"[p1] Generating {total_missing} unique (item, expert) completions across {len(missing_by_exp)} buckets...", flush=True)
    for exp, item_ids in sorted(missing_by_exp.items()):
        cid = EXPERT_TO_CID[exp]
        wrapper.uninstall_modifications()
        if cid is not None:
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
        prompts = [items_by_id[iid].prompt for iid in item_ids]
        outs = wrapper.generate_batched(
            tokenizer, prompts, max_new_tokens=max_new_tokens, batch_size=batch_size,
            use_chat_template=True, disable_thinking=True, temperature=0.0,
        )
        for iid, txt in zip(item_ids, outs):
            cache[f"{iid}||{exp}"] = txt
        _save_json(cache_path, cache)
        print(f"  [p1 gen] expert={exp:4s} generated {len(item_ids)} items", flush=True)
    wrapper.uninstall_modifications()
    gc.collect()
    torch.cuda.empty_cache()
    return cache


def run_p1(
    nanbeige_dir: Path,
    run02_dir: Path,
    out_dir: Path,
    worlds_path: Path,
    max_new_tokens: int = 320,
    batch_size: int = 8,
) -> Dict[str, object]:
    print("=== PRIORITY 1: ROBUST INTERNAL SEMANTIC ROUTER & INDEPENDENT OOD RISK AUDIT ===", flush=True)
    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()

    suites = load_worlds04(worlds_path)
    train_items = list(suites["p1_router_train_aug"])
    tune_logic_items = list(suites["p1_router_tune_canonical"]) + list(suites["p1_router_tune_paraphrase"]) + list(suites["p1_router_tune_novel"])
    tune_ood_items = list(suites["p1_router_tune_ood"])
    tune_all_items = tune_logic_items + tune_ood_items

    readout_canon = list(suites["p0_factorial_canonical"])
    readout_para = list(suites["p0_factorial_paraphrase"])
    readout_novel = list(suites["p1_readout_novel"])
    readout_ood_audit = list(suites["p1_ood_audit"])

    all_splits = {
        "train": train_items,
        "tune": tune_all_items,
        "readout_canon": readout_canon,
        "readout_para": readout_para,
        "readout_novel": readout_novel,
        "ood_audit": readout_ood_audit,
    }

    router_orig_json = json.loads((run02_dir / "router_bpd_theta27b_mole_v2_nanbeige.json").read_text(encoding="utf-8"))
    expert_sds = {
        cid: torch.load(run02_dir / f"ckpt_bpd_theta27b_mole_v2_nanbeige_E{cid}.pt", map_location="cpu", weights_only=True)
        for cid in range(5)
    }

    base_model, tok = load_nanbeige43_bf16(nanbeige_dir, device="cuda")
    wrapper = DissectableNanbeigeWrapper(base_model)
    wrapper.eval()
    wrapper.uninstall_modifications()

    # 1. Extract frozen Base features ONCE (embed, hidden L10, hidden L14) and cache!
    feat_npz = out_dir / "p1_features_cache.npz"
    cost_path = out_dir / "p1_feature_extract_cost.json"
    if feat_npz.is_file() and cost_path.is_file():
        z = np.load(feat_npz)
        feats_embed = {k: z[f"{k}__embed"] for k in all_splits}
        feats_l10 = {k: z[f"{k}__l10"] for k in all_splits}
        feats_l14 = {k: z[f"{k}__l14"] for k in all_splits}
        extract_costs = json.loads(cost_path.read_text(encoding="utf-8"))
        print("[p1] Loaded cached frozen-Base embed/L10/L14 features.", flush=True)
    else:
        print("[p1] Extracting frozen-Base embed + truncated Loop-0 L10/L14 hidden features (no adapters)...", flush=True)
        feats_embed, feats_l10, feats_l14 = {}, {}, {}
        extract_costs = {}
        save_dict = {}
        for sname, its in all_splits.items():
            prompts = [it.prompt for it in its]
            fe, ce = extract_embed_features(wrapper, tok, prompts)
            fh, ch = extract_hidden_features(wrapper, tok, prompts, layers=(10, 14), batch_size=batch_size, use_chat_template=True, disable_thinking=True)
            feats_embed[sname] = fe
            feats_l10[sname] = fh[10]
            feats_l14[sname] = fh[14]
            extract_costs[sname] = {"embed": ce, "hidden_L10_L14": ch}
            save_dict[f"{sname}__embed"] = fe.astype(np.float16)
            save_dict[f"{sname}__l10"] = fh[10].astype(np.float16)
            save_dict[f"{sname}__l14"] = fh[14].astype(np.float16)
            print(f"  [feat {sname:14s}] n={len(its):4d} | embed={ce['ms_per_prompt']}ms/p | L10+L14={ch['ms_per_prompt']}ms/p", flush=True)
        np.savez_compressed(feat_npz, **save_dict)
        _save_json(cost_path, extract_costs)

    # 2. Pure-CPU Lexical baseline fit STRICTLY on train_items
    t_lex = time.time()
    lex_ext = LexicalFeatureExtractor.fit([it.prompt for it in train_items], max_vocab=1024)
    feats_lex = {sname: lex_ext.transform([it.prompt for it in its]) for sname, its in all_splits.items()}
    extract_costs["lexical_fit_and_transform_s"] = round(time.time() - t_lex, 3)

    # 3. Train-only centering transforms (fixes transformer hidden-state anisotropy cleanly!)
    ctr_embed = CenteredFeatureTransform.fit(feats_embed["train"])
    ctr_l10 = CenteredFeatureTransform.fit(feats_l10["train"])
    ctr_l14 = CenteredFeatureTransform.fit(feats_l14["train"])

    feature_banks: Dict[str, Dict[str, np.ndarray]] = {
        "embed_para_centroid": {k: feats_embed[k].astype(np.float64) for k in all_splits},
        "lexical_tfidf_len": {k: feats_lex[k].astype(np.float64) for k in all_splits},
        "hidden_L10_raw_centroid": {k: feats_l10[k].astype(np.float64) for k in all_splits},
        "hidden_L14_raw_centroid": {k: feats_l14[k].astype(np.float64) for k in all_splits},
        "hidden_L10_centered_centroid": {k: ctr_l10.transform(feats_l10[k]) for k in all_splits},
        "hidden_L14_centered_centroid": {k: ctr_l14.transform(feats_l14[k]) for k in all_splits},
        "concat_embed_L14_centered_centroid": {
            k: concat_normalized_features(ctr_embed.transform(feats_embed[k]), ctr_l14.transform(feats_l14[k])).astype(np.float64)
            for k in all_splits
        },
    }

    # 3b. Optional AMD XDNA2 NPU Qwen3-Embedding-8B external comparator (0 MiB GPU VRAM!)
    qwen_npu_npz = out_dir / "p1_qwen3_8b_npu_features.npz"
    qwen_npu_train_items = None
    if qwen_npu_npz.is_file():
        zq = np.load(qwen_npu_npz)
        q_tr_idx = zq["train_sub_indices"].astype(int).tolist()
        qwen_npu_train_items = [train_items[i] for i in q_tr_idx]
        q_raw_tr = zq["train_sub__qwen3_npu512"].astype(np.float64)
        ctr_qwen = CenteredFeatureTransform.fit(q_raw_tr)
        feature_banks["qwen3_8b_npu_raw_centroid"] = {
            "train": q_raw_tr,
            **{k: zq[f"{k}__qwen3_npu512"].astype(np.float64) for k in ("tune", "readout_canon", "readout_para", "readout_novel", "ood_audit")},
        }
        feature_banks["qwen3_8b_npu_centered_centroid"] = {
            "train": ctr_qwen.transform(q_raw_tr),
            **{k: ctr_qwen.transform(zq[f"{k}__qwen3_npu512"].astype(np.float64)) for k in ("tune", "readout_canon", "readout_para", "readout_novel", "ood_audit")},
        }
        print(f"[p1] Loaded AMD XDNA2 NPU Qwen3-Embedding-8B comparator features (n_train_sub={len(qwen_npu_train_items)}, 0 MiB GPU VRAM).", flush=True)

    # Verify strict world disjointness across train / tune / readout / ood_audit using router_native.assert_disjoint!
    dummy_train = build_router_rows(train_items, np.ones((len(train_items), 2)))
    dummy_tune = build_router_rows(tune_all_items, np.ones((len(tune_all_items), 2)))
    dummy_ro = build_router_rows(readout_canon + readout_para + readout_novel, np.ones((len(readout_canon) + len(readout_para) + len(readout_novel), 2)))
    dummy_ood = build_router_rows(readout_ood_audit, np.ones((len(readout_ood_audit), 2)))
    assert_disjoint(dummy_train, dummy_tune, dummy_ro, dummy_ood)
    print("[p1] Verified ZERO world/ID leakage across train / tune / readout / ood_audit.", flush=True)

    # 4. Fit on TRAIN, tune on TUNE, and LOCK policies BEFORE touching readout or ood_audit!
    locked_policies: Dict[str, Dict[str, Any]] = {}
    centroids_store: Dict[str, Dict[str, List[float]]] = {}
    calibration_grid_log: Dict[str, Any] = {}
    total_candidates_evaluated = 0

    # 4a. Original frozen router (NO tuning)
    orig_tune_ranked = rank_with_original_embed_router(router_orig_json, feats_embed["tune"], [it.item_id for it in tune_all_items])
    orig_frozen_pol = {"score": float(router_orig_json["tau_ood"]), "margin": 0.0}
    orig_frozen_tune_m = evaluate_policy_from_ranked(dummy_tune, orig_tune_ranked, orig_frozen_pol)
    locked_policies["orig_v2_frozen"] = {
        "feature_family": "orig_embed_v2",
        "policy": orig_frozen_pol,
        "tune_metrics": orig_frozen_tune_m,
        "strict_zero_ood_tune": bool(orig_frozen_tune_m["false_activation_worlds"] == 0),
        "n_grid_candidates": 1,
    }

    # 4b. Original features threshold-only recalibration on TUNE
    orig_grid = build_score_margin_grid(orig_tune_ranked)
    orig_sel = choose_policy({}, dummy_tune, orig_grid, max_ood=0.0, max_wrong=0.02, ranked_override=orig_tune_ranked)
    strict_zero_orig = orig_sel["selected"] is not None
    if orig_sel["selected"] is None:
        orig_sel = choose_policy({}, dummy_tune, orig_grid, max_ood=0.05, max_wrong=0.02, ranked_override=orig_tune_ranked)
    total_candidates_evaluated += len(orig_grid)
    locked_policies["orig_embed_recalibrated"] = {
        "feature_family": "orig_embed_v2",
        "policy": orig_sel["selected"]["policy"],
        "tune_metrics": orig_sel["selected"]["metrics"],
        "strict_zero_ood_tune": strict_zero_orig,
        "n_grid_candidates": len(orig_grid),
    }
    calibration_grid_log["orig_embed_recalibrated"] = {
        "n_candidates": len(orig_grid),
        "strict_zero_ood_feasible": strict_zero_orig,
        "selected": orig_sel["selected"],
    }

    # 4c. All train-augmented centroid router candidates (internal + optional external NPU Qwen3-8B comparator)
    for rname, fbank in feature_banks.items():
        tr_src = qwen_npu_train_items if rname.startswith("qwen3_8b_npu_") and qwen_npu_train_items is not None else train_items
        tr_rows = build_router_rows(tr_src, fbank["train"])
        tu_rows = build_router_rows(tune_all_items, fbank["tune"])
        cents = fit_centroids(tr_rows)
        centroids_store[rname] = cents
        tu_ranked = {r["id"]: rank_experts(cents, r["feature"]) for r in tu_rows}
        grid = build_score_margin_grid(tu_ranked)
        sel = choose_policy(cents, tu_rows, grid, max_ood=0.0, max_wrong=0.02, ranked_override=tu_ranked)
        strict_zero = sel["selected"] is not None
        if sel["selected"] is None:
            sel = choose_policy(cents, tu_rows, grid, max_ood=0.05, max_wrong=0.02, ranked_override=tu_ranked)
        total_candidates_evaluated += len(grid)
        locked_policies[rname] = {
            "feature_family": rname,
            "policy": sel["selected"]["policy"],
            "tune_metrics": sel["selected"]["metrics"],
            "strict_zero_ood_tune": strict_zero,
            "n_grid_candidates": len(grid),
        }
        calibration_grid_log[rname] = {
            "n_candidates": len(grid),
            "strict_zero_ood_feasible": strict_zero,
            "selected": sel["selected"],
        }
        m = sel["selected"]["metrics"]
        p = sel["selected"]["policy"]
        print(
            f"  [tune LOCK {rname:35s}] score={p['score']:.5f} mrg={p['margin']:.3f} | "
            f"tune_route={m['correct_route']:.4f} wrong={m['wrong_expert']:.4f} abst={m['abstention']:.4f} "
            f"ood_fa={m['false_activation_worlds']}/{m['ood_worlds']}",
            flush=True,
        )

    # LOCK ONE SINGLE PRIMARY CANDIDATE strictly on TUNE metrics (preferring default hidden_L14 on exact tie)!
    neural_candidates = [
        "hidden_L14_centered_centroid",
        "hidden_L14_raw_centroid",
        "concat_embed_L14_centered_centroid",
        "hidden_L10_centered_centroid",
        "hidden_L10_raw_centroid",
    ]
    def _tune_rank_key(name: str):
        lp = locked_policies[name]
        m = lp["tune_metrics"]
        is_default_l14 = 0 if name == "hidden_L14_centered_centroid" else 1
        return (
            0 if lp["strict_zero_ood_tune"] else 1,
            -round(m["correct_route"], 6),
            round(m["wrong_expert"], 6),
            is_default_l14,
            name,
        )
    primary_router_name = sorted(neural_candidates, key=_tune_rank_key)[0]
    print(f"\n>>> LOCKED PRIMARY ROUTER (selected strictly on disjoint TUNE split): {primary_router_name} <<<\n", flush=True)

    # Save locked primary router artifact for Priority 2 (zero metadata inference!)
    locked_artifact = {
        "primary_router_name": primary_router_name,
        "policy": locked_policies[primary_router_name]["policy"],
        "tune_metrics": locked_policies[primary_router_name]["tune_metrics"],
        "centroids": centroids_store[primary_router_name],
        "uses_centering": "centered" in primary_router_name,
        "uses_concat_embed_l14": primary_router_name == "concat_embed_L14_centered_centroid",
        "hidden_layer": 10 if "L10" in primary_router_name else 14,
    }
    _save_json(out_dir / "p1_locked_router.json", locked_artifact)
    np.savez_compressed(
        out_dir / "p1_locked_router_transforms.npz",
        mean_embed=ctr_embed.mean_vec,
        mean_l10=ctr_l10.mean_vec,
        mean_l14=ctr_l14.mean_vec,
    )

    # 5. NOW apply ALL locked policies to independent READOUT & OOD_AUDIT (ZERO RETUNING!)
    all_eval_items = readout_canon + readout_para + readout_novel + readout_ood_audit
    items_by_id = {it.item_id: it for it in all_eval_items}

    def _predict_actions_for_router(rname: str, split_name: str, its: Sequence[FreshItem]) -> Tuple[Dict[str, str], Dict[str, Dict[str, Any]]]:
        pol = locked_policies[rname]["policy"]
        if rname in ("orig_v2_frozen", "orig_embed_recalibrated"):
            ranked = rank_with_original_embed_router(router_orig_json, feats_embed[split_name], [it.item_id for it in its])
        else:
            cents = centroids_store[rname]
            fmat = feature_banks[rname][split_name]
            ranked = {it.item_id: rank_experts(cents, fmat[i]) for i, it in enumerate(its)}
        acts = {
            iid: (r["label"] if (r["score"] >= pol["score"] and r["margin"] >= pol["margin"]) else "BASE")
            for iid, r in ranked.items()
        }
        return acts, ranked

    router_actions: Dict[str, Dict[str, str]] = {}
    needed_gen_pairs: List[Tuple[str, str]] = []
    # Always include BASE and ORACLE for all readout items, plus BASE for all OOD audit canonical items!
    for it in readout_canon + readout_para + readout_novel:
        needed_gen_pairs.append((it.item_id, "BASE"))
        needed_gen_pairs.append((it.item_id, FAMILY_TO_EXPERT[it.family]))
    for it in readout_ood_audit:
        if it.form == "canonical":
            needed_gen_pairs.append((it.item_id, "BASE"))

    for rname in locked_policies:
        acts_all: Dict[str, str] = {}
        for sname, its in (
            ("readout_canon", readout_canon),
            ("readout_para", readout_para),
            ("readout_novel", readout_novel),
            ("ood_audit", readout_ood_audit),
        ):
            a_s, _ = _predict_actions_for_router(rname, sname, its)
            acts_all.update(a_s)
        router_actions[rname] = acts_all
        for it in readout_canon + readout_para + readout_novel:
            needed_gen_pairs.append((it.item_id, acts_all[it.item_id]))
        for it in readout_ood_audit:
            if it.form == "canonical" and acts_all[it.item_id] != "BASE":
                needed_gen_pairs.append((it.item_id, acts_all[it.item_id]))

    # Seed completion cache from P0 canonical outputs if already generated at identical batch_size=8!
    gen_cache_path = out_dir / "p1_completions_cache.json"
    if not gen_cache_path.is_file():
        seed_cache: Dict[str, str] = {}
        p0_base_f = out_dir / "p0_cond_base_unmodified.json"
        p0_full_f = out_dir / "p0_cond_full_v2_routed.json"
        if p0_base_f.is_file():
            for row in json.loads(p0_base_f.read_text(encoding="utf-8"))["rows"]:
                if row["id"] in items_by_id:
                    seed_cache[f"{row['id']}||BASE"] = row["output"]
        if p0_full_f.is_file():
            for row in json.loads(p0_full_f.read_text(encoding="utf-8"))["rows"]:
                if row["id"] in items_by_id and row["routed_expert"] != "OOD_BASE":
                    seed_cache[f"{row['id']}||{row['routed_expert']}"] = row["output"]
        if seed_cache:
            _save_json(gen_cache_path, seed_cache)
            print(f"[p1] Seeded {len(seed_cache)} exact canonical completions from P0.", flush=True)

    comp_cache = _generate_needed_predictions(
        wrapper, tok, expert_sds, items_by_id, needed_gen_pairs, gen_cache_path,
        max_new_tokens=max_new_tokens, batch_size=batch_size,
    )

    # 6. Score EVERY locked router + Base + Oracle on all readout suites & OOD audit!
    def _build_scored_rows(its: Sequence[FreshItem], exp_fn) -> List[Dict[str, Any]]:
        rows = []
        for it in its:
            exp = exp_fn(it)
            txt = comp_cache[f"{it.item_id}||{exp}"]
            pv = verify_proof_validity(it, txt)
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
                    "assigned_expert": exp,
                }
            )
        return rows

    base_rows_by_suite = {
        "canonical": _build_scored_rows(readout_canon, lambda it: "BASE"),
        "paraphrase": _build_scored_rows(readout_para, lambda it: "BASE"),
        "novel": _build_scored_rows(readout_novel, lambda it: "BASE"),
        "ood_audit_canon": _build_scored_rows([it for it in readout_ood_audit if it.form == "canonical"], lambda it: "BASE"),
    }
    oracle_rows_by_suite = {
        "canonical": _build_scored_rows(readout_canon, lambda it: FAMILY_TO_EXPERT[it.family]),
        "paraphrase": _build_scored_rows(readout_para, lambda it: FAMILY_TO_EXPERT[it.family]),
        "novel": _build_scored_rows(readout_novel, lambda it: FAMILY_TO_EXPERT[it.family]),
    }

    router_reports: Dict[str, Any] = {}
    router_rows_store: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for rname in locked_policies:
        acts = router_actions[rname]
        rc = _build_scored_rows(readout_canon, lambda it, a=acts: a[it.item_id])
        rp = _build_scored_rows(readout_para, lambda it, a=acts: a[it.item_id])
        rn = _build_scored_rows(readout_novel, lambda it, a=acts: a[it.item_id])
        ro_ood = _build_scored_rows([it for it in readout_ood_audit if it.form == "canonical"], lambda it, a=acts: a[it.item_id])
        router_rows_store[rname] = {"canonical": rc, "paraphrase": rp, "novel": rn, "ood_audit_canon": ro_ood}

        pn_items = readout_para + readout_novel
        pn_rows = rp + rn
        ood_risk = _score_stratum_ood(readout_ood_audit, acts)
        router_reports[rname] = {
            "is_locked_primary": bool(rname == primary_router_name),
            "locked_policy": locked_policies[rname]["policy"],
            "tune_metrics": locked_policies[rname]["tune_metrics"],
            "readout_canonical": {
                "task_acc": round(float(np.mean([r["correct"] for r in rc])), 5),
                "proof_valid": round(float(np.mean([r["proof_valid"] for r in rc])), 5),
                "routing": _evaluate_logic_routing_metrics(readout_canon, acts),
            },
            "readout_paraphrase": {
                "task_acc": round(float(np.mean([r["correct"] for r in rp])), 5),
                "proof_valid": round(float(np.mean([r["proof_valid"] for r in rp])), 5),
                "routing": _evaluate_logic_routing_metrics(readout_para, acts),
            },
            "readout_novel": {
                "task_acc": round(float(np.mean([r["correct"] for r in rn])), 5),
                "proof_valid": round(float(np.mean([r["proof_valid"] for r in rn])), 5),
                "routing": _evaluate_logic_routing_metrics(readout_novel, acts),
            },
            "readout_paraphrase_plus_novel": {
                "n_worlds": len({it.world_id for it in pn_items}),
                "task_acc": round(float(np.mean([r["correct"] for r in pn_rows])), 5),
                "proof_valid": round(float(np.mean([r["proof_valid"] for r in pn_rows])), 5),
                "routing": _evaluate_logic_routing_metrics(pn_items, acts),
            },
            "independent_ood_audit": ood_risk,
            "ood_canonical_task_acc": round(float(np.mean([r["correct"] for r in ro_ood])), 5),
            "ood_canonical_base_acc": round(float(np.mean([r["correct"] for r in base_rows_by_suite["ood_audit_canon"]])), 5),
            "ood_retention_delta_pp": round(
                (float(np.mean([r["correct"] for r in ro_ood])) - float(np.mean([r["correct"] for r in base_rows_by_suite["ood_audit_canon"]]))) * 100.0, 3
            ),
        }

    # 7. Exact paired contrasts for LOCKED PRIMARY vs tuned original & vs frozen original & vs lexical & vs Base!
    def _paired_pn(ref_rows, cand_rows) -> Dict[str, Any]:
        ps = paired_score(ref_rows, cand_rows)
        ws = ps["world_effects"]
        n_pos = sum(1 for v in ws.values() if v > 1e-12)
        n_neg = sum(1 for v in ws.values() if v < -1e-12)
        return {
            "n_cases": ps["n_cases"],
            "n_worlds": ps["n_worlds"],
            "ref_acc": round(float(np.mean([r["correct"] for r in ref_rows])), 5),
            "cand_acc": round(float(np.mean([r["correct"] for r in cand_rows])), 5),
            "delta_pp": round(ps["item_delta"] * 100.0, 3),
            "world_bootstrap_95ci_pp": _world_bootstrap_ci(ws),
            "recoveries": ps["recoveries"],
            "regressions": ps["regressions"],
            "world_sign_p_two_sided": exact_mcnemar_two_sided(n_pos, n_neg),
        }

    prim_pn = router_rows_store[primary_router_name]["paraphrase"] + router_rows_store[primary_router_name]["novel"]
    tuned_orig_pn = router_rows_store["orig_embed_recalibrated"]["paraphrase"] + router_rows_store["orig_embed_recalibrated"]["novel"]
    frozen_orig_pn = router_rows_store["orig_v2_frozen"]["paraphrase"] + router_rows_store["orig_v2_frozen"]["novel"]
    lex_pn = router_rows_store["lexical_tfidf_len"]["paraphrase"] + router_rows_store["lexical_tfidf_len"]["novel"]
    base_pn = base_rows_by_suite["paraphrase"] + base_rows_by_suite["novel"]
    oracle_pn = oracle_rows_by_suite["paraphrase"] + oracle_rows_by_suite["novel"]

    paired_primary = {
        "primary_vs_tuned_original_para_plus_novel": _paired_pn(tuned_orig_pn, prim_pn),
        "primary_vs_frozen_original_para_plus_novel": _paired_pn(frozen_orig_pn, prim_pn),
        "primary_vs_lexical_para_plus_novel": _paired_pn(lex_pn, prim_pn),
        "primary_vs_base_para_plus_novel": _paired_pn(base_pn, prim_pn),
        "oracle_minus_primary_para_plus_novel": _paired_pn(prim_pn, oracle_pn),
        "primary_vs_tuned_original_paraphrase_160": _paired_pn(router_rows_store["orig_embed_recalibrated"]["paraphrase"], router_rows_store[primary_router_name]["paraphrase"]),
        "primary_vs_tuned_original_novel_40": _paired_pn(router_rows_store["orig_embed_recalibrated"]["novel"], router_rows_store[primary_router_name]["novel"]),
        "primary_vs_frozen_original_paraphrase_160": _paired_pn(router_rows_store["orig_v2_frozen"]["paraphrase"], router_rows_store[primary_router_name]["paraphrase"]),
        "primary_vs_frozen_original_novel_40": _paired_pn(router_rows_store["orig_v2_frozen"]["novel"], router_rows_store[primary_router_name]["novel"]),
    }

    prim_rep = router_reports[primary_router_name]
    tuned_rep = router_reports["orig_embed_recalibrated"]
    abst_reduction_vs_tuned_pp = round(
        (tuned_rep["readout_paraphrase_plus_novel"]["routing"]["abstention_rate"] - prim_rep["readout_paraphrase_plus_novel"]["routing"]["abstention_rate"]) * 100.0, 3
    )
    abst_reduction_vs_frozen_pp = round(
        (router_reports["orig_v2_frozen"]["readout_paraphrase_plus_novel"]["routing"]["abstention_rate"] - prim_rep["readout_paraphrase_plus_novel"]["routing"]["abstention_rate"]) * 100.0, 3
    )
    acc_gain_vs_tuned_pp = paired_primary["primary_vs_tuned_original_para_plus_novel"]["delta_pp"]
    acc_gain_vs_frozen_pp = paired_primary["primary_vs_frozen_original_para_plus_novel"]["delta_pp"]
    wrong_exp_rate = prim_rep["readout_paraphrase_plus_novel"]["routing"]["wrong_expert_rate"]
    ood_ucb_all = prim_rep["independent_ood_audit"]["pooled_all_strata"]["one_sided_95pct_ucb"]
    ood_ucb_unrel = prim_rep["independent_ood_audit"]["pooled_unrelated_non_lookalike"]["one_sided_95pct_ucb"]

    target_scorecard = {
        "locked_primary_router": primary_router_name,
        "abstention_reduction_vs_tuned_orig_pp": abst_reduction_vs_tuned_pp,
        "abstention_reduction_vs_frozen_orig_pp": abst_reduction_vs_frozen_pp,
        "target_abstention_ge_20pp_vs_tuned": bool(abst_reduction_vs_tuned_pp >= 20.0),
        "target_abstention_ge_20pp_vs_frozen": bool(abst_reduction_vs_frozen_pp >= 20.0),
        "task_acc_gain_vs_tuned_orig_pp": acc_gain_vs_tuned_pp,
        "task_acc_gain_vs_frozen_orig_pp": acc_gain_vs_frozen_pp,
        "target_acc_gain_ge_8pp_vs_tuned": bool(acc_gain_vs_tuned_pp >= 8.0),
        "target_acc_gain_ge_8pp_vs_frozen": bool(acc_gain_vs_frozen_pp >= 8.0),
        "observed_wrong_expert_rate_para_plus_novel": wrong_exp_rate,
        "target_wrong_expert_lt_2pct": bool(wrong_exp_rate < 0.02),
        "independent_ood_95pct_ucb_all_130": ood_ucb_all,
        "independent_ood_95pct_ucb_unrelated_100": ood_ucb_unrel,
        "target_ood_ucb_lt_5pct_all": bool(ood_ucb_all < 0.05),
        "target_ood_ucb_lt_5pct_unrelated": bool(ood_ucb_unrel < 0.05),
        "ood_retention_loss_pp": prim_rep["ood_retention_delta_pp"],
        "deployment_recommendation": (
            "DEPLOY_PRIMARY_ROUTER"
            if (ood_ucb_all < 0.05 and wrong_exp_rate < 0.02 and prim_rep["ood_retention_delta_pp"] >= 0.0)
            else "HOLD_BASE_FALLBACK"
        ),
    }

    report = {
        "phase": "P1_Internal_Semantic_Router_and_Independent_OOD_Audit",
        "evidence_tier": "native_development_only_sealed_partitions_untouched",
        "worlds04_sha256": sha256_file(worlds_path),
        "selection_exposure": {
            "n_router_families_compared": len(locked_policies),
            "total_grid_candidates_evaluated_on_tune": total_candidates_evaluated,
            "retuning_after_audit": False,
            "locked_primary_router": primary_router_name,
        },
        "feature_extraction_overhead": extract_costs,
        "base_and_oracle_ceilings": {
            "canonical_160": {
                "base_acc": round(float(np.mean([r["correct"] for r in base_rows_by_suite["canonical"]])), 5),
                "oracle_acc": round(float(np.mean([r["correct"] for r in oracle_rows_by_suite["canonical"]])), 5),
            },
            "paraphrase_160": {
                "base_acc": round(float(np.mean([r["correct"] for r in base_rows_by_suite["paraphrase"]])), 5),
                "oracle_acc": round(float(np.mean([r["correct"] for r in oracle_rows_by_suite["paraphrase"]])), 5),
            },
            "novel_40": {
                "base_acc": round(float(np.mean([r["correct"] for r in base_rows_by_suite["novel"]])), 5),
                "oracle_acc": round(float(np.mean([r["correct"] for r in oracle_rows_by_suite["novel"]])), 5),
            },
            "paraphrase_plus_novel_200": {
                "base_acc": round(float(np.mean([r["correct"] for r in base_pn])), 5),
                "oracle_acc": round(float(np.mean([r["correct"] for r in oracle_pn])), 5),
            },
            "ood_audit_canonical_130": {
                "base_acc": round(float(np.mean([r["correct"] for r in base_rows_by_suite["ood_audit_canon"]])), 5),
            },
        },
        "target_scorecard": target_scorecard,
        "paired_primary_contrasts": paired_primary,
        "routers": router_reports,
        "calibration_grid_summary": calibration_grid_log,
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3),
        "total_elapsed_s": round(time.time() - t_start, 2),
    }
    _save_json(out_dir / "ROUTER_RISK.json", report)
    _save_json(out_dir / "p1_router_rows.json", {
        "base": base_rows_by_suite,
        "oracle": oracle_rows_by_suite,
        "routers": router_rows_store,
    })

    print("\n=== P1 TARGET SCORECARD ===", flush=True)
    print(json.dumps(target_scorecard, indent=2), flush=True)

    del wrapper, base_model
    gc.collect()
    torch.cuda.empty_cache()
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nanbeige-dir", type=Path, required=True)
    ap.add_argument("--run02-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--worlds-path", type=Path, required=True)
    ap.add_argument("--max-new-tokens", type=int, default=320)
    ap.add_argument("--eval-batch-size", type=int, default=8)
    args = ap.parse_args()
    run_p1(args.nanbeige_dir, args.run02_dir, args.out_dir, args.worlds_path, args.max_new_tokens, args.eval_batch_size)
    print("P1_ROUTER_COMPLETE", flush=True)
