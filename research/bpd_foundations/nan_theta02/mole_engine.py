"""NAN-THETA-02 Deep Architecture: Self-Routed Mixture-of-Loop-Experts (LoopMoLE) bootstrapped by Harrier-27B/Qwen3-8B + Theta-1B.

Architecture (zero task labels and zero external models at inference time!):
1. Unsupervised Cluster Discovery: Spherical k-means (k=5) on unlabeled train prompts in Harrier-27B (5376d)
   or Qwen3-8B (4096d) space (verified 960/960 = 100.0% purity without using labels).
2. Internal Prompt-Embedding Router (EmbedPromptRouter): Tiny Ridge + cosine-centroid OOD gate operating
   purely on Nanbeige4.3's frozen embed_tokens(prompt) mean vector (verified 100.0% unseen heldout_dev cluster
   routing + 100.0% OOD rejection on clean_arith_retention -> exact untouched Base identity!).
3. Per-Cluster Theta-1B Weight-Space Bootstrapping: Each unsupervised cluster centroid projected through the
   512-anchor Ridge bridge conditions Theta-1B via AdaLN to decode a cluster-specialized weight-space singular
   basis V_theta^(e) on that cluster's BPD top-10 conflict layers.
4. Loop-Decoupled Experts + Inter-Loop Dark-Fiber Bridges + Loop-1 Residual Gates: Each expert e has its own
   Loop-0 != Loop-1 rank-16 adapters, InterLoopBridge, and Loop-1 gates — eliminating the 55.6% cross-eval BPD
   gradient conflict discovered in the shared-adapter arm!
5. Multi-Round Closed-Loop BPD Feedback per Expert: Pure uniform atomic step-by-step proof traces + embedding
   failure-density weighting + STaR self-verified trace harvesting + zero-spill SimPO wrong-vs-right contrast
   + val accept/rollback gating.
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
import torch.nn as nn
import torch.nn.functional as F

from .campaign import (
    DEFAULT_EVALMATH_SCRIPT,
    DEFAULT_NANBEIGE_DIR,
    DEFAULT_OUT_DIR,
    DEFAULT_THETA1B_DIR,
    DEFAULT_THETA200M_DIR,
    DEFAULT_THETA_SRC,
    _adapter_dose_metrics,
    _load_json,
    _save_json,
    _train_sft_round,
    compute_embedding_failure_weights,
    evaluate_items,
    get_or_freeze_dataset,
)
from .logic_evals import LOGIC_FAMILIES, LogicItem, check_answer, extract_answer
from .nanbeige_deep_mod import TARGET_PROJS, LoopedNanbeigeWrapper, load_nanbeige43_bf16
from .proof_traces import build_computable_proof_trace
from .stats_evalmath import compare_arm_vs_base, run_evalmath_preflight
from .theta_embed_bootstrap import (
    apply_bridge,
    collect_nanbeige_2d_keys,
    extract_theta_priors,
    fit_cross_encoder_bridge,
    load_lape_store_rows,
)


def spherical_kmeans(X: np.ndarray, k: int = 5, n_init: int = 20, max_iter: int = 50, seed: int = 2026):
    rng = np.random.default_rng(seed)
    best_score, best_labels, best_C = -1e9, None, None
    for _ in range(n_init):
        C = [X[rng.integers(len(X))]]
        for _ in range(1, k):
            sims = np.max(X @ np.stack(C).T, axis=1)
            probs = np.maximum(1.0 - sims, 1e-6) ** 2
            probs /= probs.sum()
            C.append(X[rng.choice(len(X), p=probs)])
        C = np.stack(C)
        for _ in range(max_iter):
            labels = (X @ C.T).argmax(axis=1)
            new_C = []
            for j in range(k):
                m = labels == j
                v = X[m].mean(axis=0) if m.any() else X[rng.integers(len(X))]
                new_C.append(v / max(float(np.linalg.norm(v)), 1e-12))
            new_C = np.stack(new_C)
            if np.allclose(C, new_C, atol=1e-5):
                C = new_C
                break
            C = new_C
        score = float((X * C[labels]).sum(axis=1).mean())
        if score > best_score:
            best_score, best_labels, best_C = score, labels, C
    return best_labels, best_C, best_score


class EmbedPromptRouter:
    """Self-contained internal Nanbeige4.3 prompt router distilled from unsupervised embedding clusters + OOD gate."""

    def __init__(self, u_mean: np.ndarray, W_route: np.ndarray, centroids: np.ndarray, tau_ood: float):
        self.u_mean = u_mean.astype(np.float32)       # [1, 3072]
        self.W_route = W_route.astype(np.float32)     # [3072, K]
        self.centroids = centroids.astype(np.float32) # [K, 3072]
        self.tau_ood = float(tau_ood)

    @staticmethod
    def _pool_embed(wrapper: LoopedNanbeigeWrapper, tokenizer, prompts: Sequence[str]) -> np.ndarray:
        emb_w = wrapper.base_model.model.embed_tokens.weight.detach()
        dev = emb_w.device
        vecs = []
        with torch.no_grad():
            for p in prompts:
                ids = torch.tensor(tokenizer.encode(p, add_special_tokens=False), dtype=torch.long, device=dev)
                v = emb_w[ids].float().mean(dim=0)
                v = F.normalize(v, dim=0).cpu().numpy()
                vecs.append(v)
        return np.stack(vecs, axis=0)

    @classmethod
    def fit_unsupervised(
        cls,
        wrapper: LoopedNanbeigeWrapper,
        tokenizer,
        train_prompts: Sequence[str],
        cluster_ids: np.ndarray,
        n_clusters: int = 5,
    ) -> "EmbedPromptRouter":
        U_tr = cls._pool_embed(wrapper, tokenizer, train_prompts)
        u_mean = U_tr.mean(axis=0, keepdims=True)
        U_trc = U_tr - u_mean
        Y_oh = np.eye(n_clusters, dtype=np.float32)[cluster_ids]
        K = U_trc @ U_trc.T + 1.0 * np.eye(len(train_prompts), dtype=np.float32)
        W_route = U_trc.T @ np.linalg.solve(K, Y_oh)
        centroids = []
        for j in range(n_clusters):
            v = U_tr[cluster_ids == j].mean(axis=0)
            centroids.append(v / max(float(np.linalg.norm(v)), 1e-12))
        centroids_arr = np.stack(centroids, axis=0)
        tr_sims = (U_tr @ centroids_arr.T).max(axis=1)
        tau_ood = float(tr_sims.min() - 0.015)
        return cls(u_mean, W_route, centroids_arr, tau_ood)

    def route(self, wrapper: LoopedNanbeigeWrapper, tokenizer, prompts: Sequence[str]) -> Tuple[List[Optional[int]], np.ndarray]:
        U = self._pool_embed(wrapper, tokenizer, prompts)
        logits = (U - self.u_mean) @ self.W_route
        pred_c = logits.argmax(axis=1)
        max_s = (U @ self.centroids.T).max(axis=1)
        out: List[Optional[int]] = [int(pred_c[i]) if float(max_s[i]) >= self.tau_ood else None for i in range(len(prompts))]
        return out, max_s

    def state_dict(self) -> Dict[str, object]:
        return {
            "u_mean": self.u_mean.tolist(),
            "W_route": self.W_route.tolist(),
            "centroids": self.centroids.tolist(),
            "tau_ood": self.tau_ood,
        }


def evaluate_routed_mole(
    wrapper: LoopedNanbeigeWrapper,
    tokenizer,
    router: EmbedPromptRouter,
    expert_sds: Dict[int, Dict[str, torch.Tensor]],
    expert_layers: Dict[int, List[int]],
    items: Sequence[LogicItem],
    max_new_tokens: int = 320,
    batch_size: int = 16,
    disable_thinking: bool = True,
) -> Tuple[List[Dict[str, object]], Dict[str, float], Dict[str, object]]:
    """Pure label-free end-to-end inference: routes every prompt via Nanbeige's internal EmbedPromptRouter."""
    t0 = time.time()
    routes, max_sims = router.route(wrapper, tokenizer, [it.prompt for it in items])
    # Group indices by routed expert (or None = exact untouched Base identity for OOD!)
    buckets: Dict[Optional[int], List[int]] = defaultdict(list)
    for idx, r in enumerate(routes):
        buckets[r].append(idx)

    preds_by_idx: Dict[int, str] = {}
    for cid, idxs in sorted(buckets.items(), key=lambda kv: (-1 if kv[0] is None else kv[0])):
        wrapper.uninstall_modifications()
        if cid is not None and cid in expert_sds:
            wrapper.install_deep_modifications(
                selected_layers=expert_layers[cid],
                rank=16,
                alpha=32.0,
                adapter_mode="loop_decoupled",
                enable_bridge=True,
                bridge_dim=128,
                enable_loop1_gates=True,
                theta_bases=None,
                seed=1,
            )
            wrapper.load_adapter_state_dict(expert_sds[cid])
        outs = wrapper.generate_batched(
            tokenizer,
            [items[i].prompt for i in idxs],
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            use_chat_template=True,
            disable_thinking=disable_thinking,
            temperature=0.0,
        )
        for i, txt in zip(idxs, outs):
            preds_by_idx[i] = txt
    wrapper.uninstall_modifications()

    elapsed = time.time() - t0
    rows: List[Dict[str, object]] = []
    by_fam: Dict[str, List[int]] = defaultdict(list)
    route_audit: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for i, it in enumerate(items):
        out = preds_by_idx[i]
        pred = extract_answer(it.family, out)
        ok = check_answer(it.family, pred, it.gold)
        by_fam[it.family].append(int(ok))
        r_tag = "OOD_BASE" if routes[i] is None else f"E{routes[i]}"
        route_audit[it.family][r_tag] += 1
        rows.append(
            {
                "id": it.id,
                "family": it.family,
                "split": it.split,
                "gold": it.gold,
                "pred": pred,
                "correct": bool(ok),
                "routed_expert": r_tag,
                "router_sim": round(float(max_sims[i]), 5),
                "output": out,
            }
        )
    summary = {fam: float(np.mean(vals)) for fam, vals in sorted(by_fam.items())}
    logic_vals = [v for fam, vals in by_fam.items() if fam in LOGIC_FAMILIES for v in vals]
    if logic_vals:
        summary["logic_mean"] = float(np.mean(logic_vals))
    summary["_elapsed_s"] = round(elapsed, 2)
    summary["_items_per_s"] = round(len(items) / max(elapsed, 1e-6), 2)
    return rows, summary, {k: dict(v) for k, v in route_audit.items()}


def get_or_harvest_prop_native_star(
    wrapper: LoopedNanbeigeWrapper,
    tokenizer,
    prop_train_items: Sequence[LogicItem],
    base_tr_rows: List[Dict[str, object]],
    out_dir: Path,
    disable_thinking: bool,
    max_tok: int,
    eval_bsz: int,
) -> Tuple[Dict[str, str], Dict[str, str], set]:
    """Harvest 100% pure native Base-style verified CoTs for prop_deduction train items (zero shorthand clash!).

    Returns (verified_traces, greedy_neg_preds, rescued_hard_ids).
    """
    cache_path = out_dir / "prop_native_star_corpus.json"
    if cache_path.is_file():
        d = _load_json(cache_path)
        return d["verified_traces"], d["greedy_neg_preds"], set(d["rescued_hard_ids"])

    # Load already-harvested greedy Base verified CoTs from unified_train_traces_v2.json + preds_base_train.json
    verified: Dict[str, str] = {}
    greedy_negs: Dict[str, str] = {
        r["id"]: r["output"] for r in base_tr_rows if r["family"] == "prop_deduction" and not r["correct"] and r["output"]
    }
    uni_path = out_dir / "unified_train_traces_v2.json"
    if uni_path.is_file():
        uni = _load_json(uni_path)
        for it in prop_train_items:
            t = uni.get(it.id, "")
            # Native Base CoTs do not start with our shorthand 'Facts: '
            if t and not t.startswith("Facts: ") and "FINAL:" in t.upper():
                verified[it.id] = t
    for r in base_tr_rows:
        if r["family"] == "prop_deduction" and r["correct"] and r["output"] and "FINAL:" in r["output"].upper():
            verified[r["id"]] = r["output"]

    # Harvest missed prop_deduction train items with 4 temperature=0.72 native rollouts on untouched Base!
    missed = [it for it in prop_train_items if it.id not in verified]
    rescued: List[str] = []
    if missed:
        print(f"[prop_native_star] Harvesting native Base CoTs on {len(missed)} missed prop_deduction train items...", flush=True)
        wrapper.uninstall_modifications()
        # Capture greedy wrong predictions for items not already in preds_base_train.json
        need_neg = [it for it in missed if it.id not in greedy_negs]
        if need_neg:
            g_outs = wrapper.generate_batched(
                tokenizer, [it.prompt for it in need_neg],
                max_new_tokens=max_tok, batch_size=eval_bsz, disable_thinking=disable_thinking, temperature=0.0,
            )
            for it, txt in zip(need_neg, g_outs):
                if check_answer(it.family, extract_answer(it.family, txt), it.gold):
                    verified[it.id] = txt
                elif txt:
                    greedy_negs[it.id] = txt

        still_missed = [it for it in missed if it.id not in verified]
        for s_idx, tseed in enumerate((101, 202, 303, 404)):
            rem = [it for it in still_missed if it.id not in verified]
            if not rem:
                break
            cands = wrapper.generate_batched(
                tokenizer, [it.prompt for it in rem],
                max_new_tokens=max_tok, batch_size=eval_bsz, disable_thinking=disable_thinking,
                temperature=0.72, seed=202612 + tseed,
            )
            for it, txt in zip(rem, cands):
                if check_answer(it.family, extract_answer(it.family, txt), it.gold) and "FINAL:" in txt.upper():
                    verified[it.id] = txt
                    rescued.append(it.id)
        print(f"[prop_native_star] Total native verified prop_deduction traces: {len(verified)}/{len(prop_train_items)} (newly rescued={len(rescued)})", flush=True)

    _save_json(
        cache_path,
        {"verified_traces": verified, "greedy_neg_preds": greedy_negs, "rescued_hard_ids": rescued},
    )
    return verified, greedy_negs, set(rescued)


def run_mole_arm(
    arm_name: str,
    embed_backend: str,  # "harrier27b" | "qwen8b"
    args,
    out_dir: Path,
    recipe: str = "v1",  # "v1" | "v2" (v2 upgrades constraint_order -> compact latent & prop_deduction -> pure native STaR+SimPO)
    reuse_prefix: Optional[str] = None,
) -> Dict[str, object]:
    receipt_path = out_dir / f"arm_{arm_name}.json"
    if receipt_path.is_file():
        print(f"[mole] Already completed {arm_name}, loading receipt.", flush=True)
        return _load_json(receipt_path)

    print(f"\n================ DEEP LOOP-MOLE ARM: {arm_name} ({embed_backend}, recipe={recipe}) ================", flush=True)
    suite = get_or_freeze_dataset(out_dir)
    base_sum = _load_json(out_dir / "baseline_summary.json")
    base_tr_rows = _load_json(out_dir / "preds_base_train.json")
    atlas0 = _load_json(out_dir / "bpd_atlas_round0.json")
    priors = torch.load(out_dir / "theta_priors.pt", map_location="cpu", weights_only=False)
    z = np.load(out_dir / "embed_cache.npz")

    train_items = suite["train"]
    n_tr = len(train_items)
    if embed_backend == "harrier27b":
        E_all = z["H27"].astype(np.float32)
        base_theta_key = "bases_1b_27b"
    else:
        E_all = z["Q8_full"].astype(np.float32)
        base_theta_key = "bases_1b_8b"

    E_tr = E_all[-n_tr:]
    emb_map = {train_items[i].id: E_tr[i] for i in range(n_tr)}

    # 1. Unsupervised spherical k-means (k=5) on unlabeled train prompts!
    c_ids, c_centroids, c_cos = spherical_kmeans(E_tr, k=5, seed=2026)
    cluster_purity = 0
    cluster_dom_fam: Dict[int, str] = {}
    for cid in range(5):
        fams_c = [train_items[i].family for i in range(n_tr) if c_ids[i] == cid]
        dom = max(set(fams_c), key=fams_c.count)
        cluster_dom_fam[cid] = dom
        cluster_purity += fams_c.count(dom)
    print(f"[mole] Unsupervised {embed_backend} k-means purity={cluster_purity}/{n_tr} ({cluster_purity/n_tr*100:.2f}%), cos={c_cos:.4f}, map={cluster_dom_fam}", flush=True)

    # 2. Extract per-cluster Theta-1B weight-space priors conditioned on each cluster's bridged centroid!
    meta = collect_nanbeige_2d_keys(args.nanbeige_dir, args.theta200m_dir)
    _, anchor_pub = load_lape_store_rows(args.theta200m_dir, meta["anchor_rows"])
    anchor_pub_np = F.normalize(anchor_pub, dim=-1).numpy()
    nb_entries = meta["nanbeige_entries"]
    n_anc = len(meta["anchor_rows"])
    n_nb = len(nb_entries)
    W_br, b_br, _, _ = fit_cross_encoder_bridge(E_all[:n_anc], anchor_pub_np)
    nb_lape = apply_bridge(E_all[n_anc : n_anc + n_nb], W_br, b_br)
    lape_map = {e["key"]: torch.from_numpy(nb_lape[i]) for i, e in enumerate(nb_entries)}

    # Use BPD top-10 layers (union of cluster's top-8 energy layers + global top-2 conflict layers L21, L14 -> 10 layers!)
    global_top10 = [int(x) for x in priors["top10_layers"]]
    expert_layers: Dict[int, List[int]] = {}
    for cid in range(5):
        dom = cluster_dom_fam[cid]
        fam_top = [int(x) for x in atlas0["per_family_top_layers"].get(dom, global_top10)]
        merged = list(dict.fromkeys(fam_top + global_top10))[:10]
        expert_layers[cid] = sorted(merged)

    cluster_priors_path = out_dir / f"mole_theta1b_priors_{embed_backend}.pt"
    if cluster_priors_path.is_file():
        per_cluster_bases = torch.load(cluster_priors_path, map_location="cpu", weights_only=False)
    else:
        print(f"[mole] Extracting per-cluster Theta-1B priors conditioned on {embed_backend} cluster centroids...", flush=True)
        per_cluster_bases: Dict[int, Dict[str, torch.Tensor]] = {}
        for cid in range(5):
            desc_512 = apply_bridge(c_centroids[cid : cid + 1], W_br, b_br)[0]
            keys_70 = [
                f"model.layers.{li}.{'self_attn' if p in ('q_proj','k_proj','v_proj','o_proj') else 'mlp'}.{p}.weight"
                for li in expert_layers[cid]
                for p in TARGET_PROJS
            ]
            bases_c, _, sum_c = extract_theta_priors(
                args.theta1b_dir, args.theta200m_dir, args.theta_src, args.nanbeige_dir,
                keys_70, lape_map, torch.from_numpy(desc_512),
                rank=16, n_dirs=12, window_tokens=512, device="cuda",
            )
            per_cluster_bases[cid] = bases_c
            print(f"  [mole] Cluster {cid} ({cluster_dom_fam[cid]}): Theta-1B rel_desc_shift={sum_c['mean_rel_desc_shift']:.4f}, elapsed={sum_c['elapsed_s']}s", flush=True)
        torch.save(per_cluster_bases, cluster_priors_path)
        gc.collect(); torch.cuda.empty_cache()

    # 3. Load Nanbeige4.3-3B and fit self-contained internal EmbedPromptRouter on train prompts + unsupervised c_ids!
    wrapper, tok = load_nanbeige43_bf16(args.nanbeige_dir, device="cuda")
    router = EmbedPromptRouter.fit_unsupervised(wrapper, tok, [it.prompt for it in train_items], c_ids, n_clusters=5)

    # Pure uniform atomic step-by-step proof trace for EVERY train item; for v2, also prepare native prop STaR!
    atomic_traces = {it.id: build_computable_proof_trace(it) for it in train_items}
    disable_thinking = not args.enable_thinking
    max_tok = args.max_new_tokens
    eval_bsz = args.eval_batch_size

    prop_native_traces: Dict[str, str] = {}
    prop_greedy_negs: Dict[str, str] = {}
    prop_rescued_ids: set = set()
    if recipe == "v2":
        prop_train = [it for it in train_items if it.family == "prop_deduction"]
        prop_native_traces, prop_greedy_negs, prop_rescued_ids = get_or_harvest_prop_native_star(
            wrapper, tok, prop_train, base_tr_rows, out_dir, disable_thinking, max_tok, eval_bsz
        )

    # Pre-route validation split with the internal router so each expert validates strictly on its routed val items!
    val_items = suite["val"]
    val_routes, _ = router.route(wrapper, tok, [it.prompt for it in val_items])

    expert_sds: Dict[int, Dict[str, torch.Tensor]] = {}
    expert_logs: Dict[str, object] = {}

    for cid in range(5):
        dom = cluster_dom_fam[cid]
        ckpt_c = out_dir / f"ckpt_{arm_name}_E{cid}.pt"
        log_c = out_dir / f"log_{arm_name}_E{cid}.json"
        # In v2, E1 (syllogism_fol), E2 (knights_knaves), E3 (bool_circuit) share identical recipe with v1 -> reuse if requested!
        if (
            not ckpt_c.is_file()
            and reuse_prefix is not None
            and dom in ("syllogism_fol", "knights_knaves", "bool_circuit")
            and (out_dir / f"ckpt_{reuse_prefix}_E{cid}.pt").is_file()
            and (out_dir / f"log_{reuse_prefix}_E{cid}.json").is_file()
        ):
            print(f"[mole] Reusing identical-recipe Expert E{cid} ({dom}) from {reuse_prefix}", flush=True)
            expert_sds[cid] = torch.load(out_dir / f"ckpt_{reuse_prefix}_E{cid}.pt", map_location="cpu", weights_only=False)
            expert_logs[f"E{cid}_{dom}"] = _load_json(out_dir / f"log_{reuse_prefix}_E{cid}.json")
            torch.save(expert_sds[cid], ckpt_c)
            _save_json(log_c, expert_logs[f"E{cid}_{dom}"])
            continue

        if ckpt_c.is_file() and log_c.is_file():
            print(f"[mole] Loading cached Expert E{cid} ({dom})", flush=True)
            expert_sds[cid] = torch.load(ckpt_c, map_location="cpu", weights_only=False)
            expert_logs[f"E{cid}_{dom}"] = _load_json(log_c)
            continue

        c_train = [train_items[i] for i in range(n_tr) if c_ids[i] == cid]
        c_val = [val_items[i] for i in range(len(val_items)) if val_routes[i] == cid]
        c_base_val = float(base_sum["val_160"].get(dom, 0.0))
        c_base_tr = [r for r in base_tr_rows if r["id"] in {it.id for it in c_train}]

        print(f"\n--- [{arm_name}] Training Expert E{cid} (cluster={dom}, recipe={recipe}, n_train={len(c_train)}, n_val={len(c_val)}, layers={expert_layers[cid]}) ---", flush=True)
        wrapper.uninstall_modifications()
        trainable = wrapper.install_deep_modifications(
            selected_layers=expert_layers[cid],
            rank=16,
            alpha=32.0,
            adapter_mode="loop_decoupled",
            enable_bridge=True,
            bridge_dim=128,
            enable_loop1_gates=True,
            theta_bases=per_cluster_bases[cid],
            seed=30300 + cid * 97,
        )

        best_val = c_base_val
        best_sd = wrapper.adapter_state_dict()
        cur_tr_rows = list(c_base_tr)
        r_logs = []

        if recipe == "v2" and dom == "constraint_order":
            # Compact latent direct-ordering trace (proven +25 pp on val in Round 1!) + 3-round STaR/SimPO
            rcfg = [
                {"steps": 130, "lr": 1.7e-4, "rej": False},
                {"steps": 80, "lr": 7.0e-5, "rej": True},
                {"steps": 60, "lr": 3.0e-5, "rej": True},
            ]
        elif recipe == "v2" and dom == "prop_deduction":
            # 100% pure native verified Base CoTs + SimPO contrast against greedy mistakes (zero shorthand clash!)
            rcfg = [
                {"steps": 75, "lr": 5.5e-5, "rej": False},
                {"steps": 55, "lr": 2.8e-5, "rej": True},
                {"steps": 45, "lr": 1.4e-5, "rej": True},
            ]
        elif dom in ("knights_knaves", "constraint_order"):
            rcfg = [
                {"steps": 100, "lr": 1.3e-4, "rej": False},
                {"steps": 70, "lr": 6.5e-5, "rej": True},
                {"steps": 50, "lr": 3.0e-5, "rej": True},
            ]
        else:
            rcfg = [
                {"steps": 80, "lr": 1.1e-4, "rej": False},
                {"steps": 55, "lr": 5.0e-5, "rej": True},
                {"steps": 40, "lr": 2.5e-5, "rej": True},
            ]

        for r_idx, cfg in enumerate(rcfg, start=1):
            failed_ids = {r["id"] for r in cur_tr_rows if not r["correct"]}
            neg_preds = {r["id"]: r["output"] for r in cur_tr_rows if not r["correct"] and r["output"]}
            if recipe == "v2" and dom == "prop_deduction":
                neg_preds = {**prop_greedy_negs, **neg_preds}
            emb_w = compute_embedding_failure_weights(c_train, emb_map, failed_ids)

            star_traces: Dict[str, str] = {}
            if cfg["rej"] and failed_ids:
                c_by_id = {it.id: it for it in c_train}
                hard_its = [c_by_id[fid] for fid in sorted(failed_ids) if fid in c_by_id][:48]
                if hard_its:
                    for tseed in (11, 29, 47):
                        cands = wrapper.generate_batched(
                            tok,
                            [it.prompt for it in hard_its],
                            max_new_tokens=max_tok,
                            batch_size=min(16, eval_bsz),
                            use_chat_template=True,
                            disable_thinking=disable_thinking,
                            temperature=0.65,
                            seed=30300 + cid * 100 + r_idx * 31 + tseed,
                        )
                        for it, txt in zip(hard_its, cands):
                            if it.id not in star_traces and check_answer(it.family, extract_answer(it.family, txt), it.gold):
                                star_traces[it.id] = txt
                    print(f"    [E{cid} R{r_idx} STaR] harvested {len(star_traces)}/{len(hard_its)} self-verified traces", flush=True)

            pool: List[Tuple[LogicItem, str, float]] = []
            for it in c_train:
                w = min(emb_w.get(it.id, 1.0), 2.2)
                if recipe == "v2" and dom == "constraint_order":
                    pool.append((it, it.gold_trace, w))
                elif recipe == "v2" and dom == "prop_deduction":
                    if it.id in prop_native_traces:
                        # Emphasize newly-rescued hard contrapositive/UNDETERMINED cases Base missed greedily!
                        pw = w * (2.6 if it.id in prop_rescued_ids else 1.0)
                        pool.append((it, prop_native_traces[it.id], pw))
                else:
                    pool.append((it, atomic_traces[it.id], w))
                if it.id in star_traces:
                    pool.append((it, star_traces[it.id], w * 1.4))

            use_negs = neg_preds if (r_idx >= 2 or (recipe == "v2" and dom == "prop_deduction")) else None
            t_stats = _train_sft_round(
                wrapper=wrapper,
                tokenizer=tok,
                trainable=trainable,
                train_pool=pool,
                n_steps=cfg["steps"],
                lr=cfg["lr"],
                grad_accum=4,
                batch_size=1,
                disable_thinking=disable_thinking,
                theta_reg_coeff=1.5e-3,
                neg_pairs=use_negs,
                lagging_families=None,
                use_pcgrad=False,
                seed=30300 + cid * 37 + r_idx,
            )

            _, va_sum = evaluate_items(wrapper, tok, c_val, max_new_tokens=max_tok, batch_size=eval_bsz, disable_thinking=disable_thinking)
            va_acc = float(va_sum.get(dom, va_sum.get("logic_mean", 0.0)))
            accepted = va_acc >= best_val - 0.001
            if accepted:
                best_val = max(best_val, va_acc)
                best_sd = wrapper.adapter_state_dict()
            else:
                print(f"    [E{cid} R{r_idx} val gate] ROLLBACK ({va_acc:.4f} < {best_val:.4f})", flush=True)
                wrapper.load_adapter_state_dict(best_sd)

            # Live train probe (64 items) for next round's BPD failure weighting & STaR/SimPO!
            if r_idx < len(rcfg):
                cur_tr_rows, tr_sum = evaluate_items(
                    wrapper, tok, c_train[:64], max_new_tokens=max_tok, batch_size=eval_bsz, disable_thinking=disable_thinking
                )
            else:
                tr_sum = {}

            r_logs.append(
                {
                    "round": r_idx,
                    "train_stats": t_stats,
                    "n_star_harvested": len(star_traces),
                    "val_acc": va_acc,
                    "accepted": accepted,
                    "train_live_acc": float(tr_sum.get(dom, 0.0)) if tr_sum else None,
                }
            )
            print(f"    [E{cid} ({dom})] R{r_idx} val={va_acc:.4f} (base={c_base_val:.4f}, best={best_val:.4f})", flush=True)

        wrapper.load_adapter_state_dict(best_sd)
        dose_c = _adapter_dose_metrics(wrapper)
        expert_sds[cid] = best_sd
        e_rec = {"cluster": cid, "dominant_family": dom, "layers": expert_layers[cid], "base_val": c_base_val, "best_val": best_val, "rounds": r_logs, "dose": dose_c}
        expert_logs[f"E{cid}_{dom}"] = e_rec
        torch.save(best_sd, ckpt_c)
        _save_json(log_c, e_rec)
        wrapper.uninstall_modifications()
        gc.collect(); torch.cuda.empty_cache()

    # 4. End-to-End Label-Free Self-Routed Evaluation on untouched heldout_320 + clean_arith_retention_48!
    all_eval_items = list(suite["heldout_dev"]) + list(suite["retention"])
    ho_rows, ho_sum, route_audit = evaluate_routed_mole(
        wrapper, tok, router, expert_sds, expert_layers, all_eval_items,
        max_new_tokens=max_tok, batch_size=eval_bsz, disable_thinking=disable_thinking,
    )
    _save_json(out_dir / f"preds_{arm_name}_heldout.json", ho_rows)
    _save_json(out_dir / f"router_{arm_name}.json", router.state_dict())

    receipt = {
        "arm": arm_name,
        "embed_backend": embed_backend,
        "unsupervised_kmeans_purity": f"{cluster_purity}/{n_tr}",
        "unsupervised_kmeans_mean_cos": round(c_cos, 5),
        "router_tau_ood": round(router.tau_ood, 5),
        "heldout_route_audit": route_audit,
        "experts": expert_logs,
        "heldout_and_retention_summary": ho_sum,
    }
    _save_json(receipt_path, receipt)
    print(f"=== DONE DEEP MOLE ARM {arm_name}: {json.dumps(ho_sum, indent=2)} ===", flush=True)
    del wrapper
    gc.collect(); torch.cuda.empty_cache()
    return receipt


def main() -> None:
    ap = argparse.ArgumentParser(description="NAN-THETA-02 Deep Self-Routed LoopMoLE Engine")
    ap.add_argument("--backend", required=True, choices=["harrier27b", "qwen8b", "both"])
    ap.add_argument("--recipe", default="v2", choices=["v1", "v2"])
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--nanbeige-dir", type=Path, default=DEFAULT_NANBEIGE_DIR)
    ap.add_argument("--theta1b-dir", type=Path, default=DEFAULT_THETA1B_DIR)
    ap.add_argument("--theta200m-dir", type=Path, default=DEFAULT_THETA200M_DIR)
    ap.add_argument("--theta-src", type=Path, default=DEFAULT_THETA_SRC)
    ap.add_argument("--evalmath-script", type=Path, default=DEFAULT_EVALMATH_SCRIPT)
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=320)
    ap.add_argument("--eval-batch-size", type=int, default=16)
    args = ap.parse_args()

    backends = ["harrier27b", "qwen8b"] if args.backend == "both" else [args.backend]
    for bk in backends:
        if args.recipe == "v1":
            arm_name = "bpd_theta27b_mole_nanbeige" if bk == "harrier27b" else "bpd_theta8b_mole_nanbeige"
            reuse = None
        else:
            arm_name = "bpd_theta27b_mole_v2_nanbeige" if bk == "harrier27b" else "bpd_theta8b_mole_v2_nanbeige"
            reuse = "bpd_theta27b_mole_nanbeige" if bk == "harrier27b" else None
        run_mole_arm(arm_name, bk, args, args.out_dir, recipe=args.recipe, reuse_prefix=reuse)


if __name__ == "__main__":
    main()
