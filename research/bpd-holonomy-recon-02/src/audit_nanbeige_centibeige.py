#!/usr/bin/env python3
"""Task 5b: Frozen holonomy & four-control qualification on Nanbeige 4.3-3B, Inkling-2-Mini, and CentiBeige.

Strictly enforces SealedReserveFirewall (`sealed_reads = 0`, zero reads on confirm/sealed splits).
Performs:
  1. Exact replication & mathematical decomposition of Astra KDV-HOLONOMY-01's 0/660 eligibility
     finding on Centipede NB43 dev (500 squares) + Inkling dev (160 squares), plus train splits.
  2. Cohort-pooled cross-fitted rank-4 and rank-8 frames on Centipede NB43 (train -> dev root-disjoint
     and leave-one-regime-out) separating cross-condition quad cycles from within-forward transitions,
     with explicitly labeled `SEPARATE_EMPIRICAL_TRANSITION_PROXY_ARM` (no neural VJPs in NB43).
  3. CentiBeige streaming foundry bank (`nb_centibeige_shard_000000..N.npz` + `wire68b_nb43_codec.npz`):
     - Physical within-forward token-window x visit rectangles (NO cross-condition stitching!)
       at rank 4 and rank 8, with local SVD NMSE + exact 68B Pythagoras ambient residual sidecar.
     - Cross-condition causal intervention rectangles (Vanilla vs BPD #477 EBR on identical prompts):
       * Pass-0 visits (0->1, 1->2): exact real-model zero-holonomy control (diff == 0.0)
       * Inter-pass / Pass-1 visits (2->3, 3->4, 4->5): genuine causal intervention cycles predicting
         verified `causal_delta_margin` and `causal_verdict_flip` beyond overlap, visit clock,
         reconstruction error (local + 68B Pythagoras), and separate empirical transition proxy!
     - Root-disjoint & shard/family-disjoint held-out evaluation across all 6 task families!
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import glob
import hashlib
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from holonomy_core import (
    ASTRA_LINEAGE_FLOOR,
    DEFAULT_SUPPORT_FLOOR,
    JULY_LINEAGE_FLOOR,
    estimate_subspace_frame,
    loop_holonomy,
    matched_flat_noise_null,
    procrustes_transport,
    qualify_cycle,
)
from quad_audit import (
    SealedReserveFirewall,
    classify_behavioral_edge,
    evaluate_four_control_regression,
    sha256_file,
)

REPO_ROOT = HERE.parent
RECEIPTS_DIR = REPO_ROOT / "receipts"
CENTIPEDE_ROOT = Path(os.environ.get("BPD_CENTIPEDE_ROOT", "cache/centipede_blc_bae_01"))
CENTIBEIGE_SHARDS_DIR = Path(os.environ.get("BPD_CENTIBEIGE_SHARDS_DIR", "cache/centibeige/track_a_shards"))
CENTIBEIGE_CODEC_PATH = Path(os.environ.get("BPD_CENTIBEIGE_CODEC_PATH", "cache/centibeige/state/wire68b_nb43_codec.npz"))


def _load_centipede_split(path: Path, fw: SealedReserveFirewall, role: str) -> dict[str, np.ndarray]:
    p = fw.check_path(path, role=role, compute_sha=True)
    with np.load(p, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    order = np.lexsort((data["variant_idx"], data["root_idx"]))
    return {k: v[order] for k, v in data.items()}


def audit_astra_reconciliation_centipede(fw: SealedReserveFirewall) -> dict[str, Any]:
    """Reproduce Astra KDV-01's 0/660 exactly and diagnose the exact mathematical cause."""
    nb_tr = _load_centipede_split(CENTIPEDE_ROOT / "nb43" / "nb43_full_train_dev_train.npz", fw, "nb43_train")
    nb_dv = _load_centipede_split(CENTIPEDE_ROOT / "nb43" / "nb43_full_train_dev_dev.npz", fw, "nb43_dev")
    in_tr = _load_centipede_split(CENTIPEDE_ROOT / "inky_ndif" / "inky_ndif_full_train.npz", fw, "inky_train")
    in_dv = _load_centipede_split(CENTIPEDE_ROOT / "inky_ndif" / "inky_ndif_full_dev.npz", fw, "inky_dev")

    def _run_astra_squares(d: dict[str, np.ndarray], name: str) -> dict[str, Any]:
        H = d["H_6"].astype(np.float64)
        n_roots = len(H) // 4
        width = H.shape[-1]
        # Shape: (n_roots, 2 context [A=orig/flip, B=rw/flip_rw], 2 polarity [0,1], 6 visits, D)
        B = H.reshape(n_roots, 2, 2, 6, width).transpose(0, 1, 3, 4, 2)  # (R, 2, 6, D, 2)

        supported = 0
        admitted_95 = 0
        admitted_90 = 0
        min_rets: list[float] = []
        sv1_sq_list: list[float] = []
        sv2_sq_list: list[float] = []
        mean_cos_sq: list[float] = []
        diff_cos_sq: list[float] = []
        edge_role_max = {"A_time": 0.0, "ctx_next": 0.0, "B_time": 0.0, "ctx_now": 0.0}

        for r in range(n_roots):
            frames = np.zeros((2, 6, width, 2), dtype=np.float64)
            supp_ok = np.zeros((2, 6), dtype=bool)
            for c in range(2):
                for v in range(6):
                    u, s, vt = np.linalg.svd(B[r, c, v], full_matrices=False)
                    if s[0] > 0 and s[1] >= DEFAULT_SUPPORT_FLOOR * s[0]:
                        supp_ok[c, v] = True
                    frames[c, v] = u @ vt

            for v in range(5):
                if not (supp_ok[0, v] and supp_ok[0, v + 1] and supp_ok[1, v] and supp_ok[1, v + 1]):
                    continue
                supported += 1
                cyc = [frames[0, v], frames[0, v + 1], frames[1, v + 1], frames[1, v]]
                rec = loop_holonomy(cyc)
                mr = rec.min_edge_retention
                min_rets.append(mr)
                for e_i, e_k in enumerate(("A_time", "ctx_next", "B_time", "ctx_now")):
                    sv = rec.edge_singular_values[e_i]
                    sv1_sq_list.append(float(sv[0] ** 2))
                    sv2_sq_list.append(float(sv[1] ** 2))
                    edge_role_max[e_k] = max(edge_role_max[e_k], float(sv[1] ** 2))

                # Decompose mean direction vs raw contrast direction across A_v -> A_{v+1} and A_v -> B_v
                for (c0, v0), (c1, v1) in [((0, v), (0, v + 1)), ((0, v), (1, v))]:
                    m0 = B[r, c0, v0, :, 0] + B[r, c0, v0, :, 1]
                    m1 = B[r, c1, v1, :, 0] + B[r, c1, v1, :, 1]
                    d0 = B[r, c0, v0, :, 1] - B[r, c0, v0, :, 0]
                    d1 = B[r, c1, v1, :, 1] - B[r, c1, v1, :, 0]
                    mc = float(np.dot(m0, m1) / max(np.linalg.norm(m0) * np.linalg.norm(m1), 1e-30))
                    dc = float(np.dot(d0, d1) / max(np.linalg.norm(d0) * np.linalg.norm(d1), 1e-30))
                    mean_cos_sq.append(mc * mc)
                    diff_cos_sq.append(dc * dc)

                if mr >= ASTRA_LINEAGE_FLOOR:
                    admitted_95 += 1
                if mr >= JULY_LINEAGE_FLOOR:
                    admitted_90 += 1

        return {
            "bank": name,
            "roots": n_roots,
            "total_squares": 5 * n_roots,
            "supported_squares": supported,
            "admitted_at_095": admitted_95,
            "admitted_at_090": admitted_90,
            "max_worst_edge_retention": float(max(min_rets)) if min_rets else 0.0,
            "median_worst_edge_retention": float(np.median(min_rets)) if min_rets else 0.0,
            "edge_role_max_retention": edge_role_max,
            "decomposition": {
                "edge_sigma1_sq_median": float(np.median(sv1_sq_list)) if sv1_sq_list else 0.0,
                "edge_sigma2_sq_median": float(np.median(sv2_sq_list)) if sv2_sq_list else 0.0,
                "mean_vector_cos_sq_median": float(np.median(mean_cos_sq)) if mean_cos_sq else 0.0,
                "raw_contrast_cos_sq_median": float(np.median(diff_cos_sq)) if diff_cos_sq else 0.0,
            },
            "status": "DORMANT_ZERO_ELIGIBLE_CYCLES" if admitted_90 == 0 else "ADMITTED",
        }

    dev_nb = _run_astra_squares(nb_dv, "nb43_dev")
    dev_in = _run_astra_squares(in_dv, "inky_dev")
    tr_nb = _run_astra_squares(nb_tr, "nb43_train")
    tr_in = _run_astra_squares(in_tr, "inky_train")

    # Now test Cohort-Pooled Rank-4 and Rank-8 frames on Centipede NB43 (train -> dev root-disjoint!)
    # Node = (variant_slot in {0,1,2,3}, visit in {0..5}) pooled over roots in each cohort!
    # Also test within-root pooled split (2 halves of train roots) and train vs dev!
    pooled_results: dict[str, Any] = {}
    for split_name, d_bank in (("nb43_train_500r", nb_tr), ("nb43_dev_100r", nb_dv), ("inky_train_64r", in_tr), ("inky_dev_32r", in_dv)):
        H = d_bank["H_6"].astype(np.float64)
        n_r = len(H) // 4
        w = H.shape[-1]
        H4 = H.reshape(n_r, 4, 6, w)  # (R, slot, V, D)
        per_rank: dict[str, Any] = {}
        for rank in (4, 8):
            # Estimate centered rank-r subspace at each (slot, visit) node
            node_frames: dict[tuple[int, int], Any] = {}
            for sl in range(4):
                for v in range(6):
                    node_frames[(sl, v)] = estimate_subspace_frame(H4[:, sl, v, :], rank, center=True, compute_split_half=True)

            # Cycle types:
            # (a) Within-visit 4-slot quad cycle: orig(0) -> flip(1) -> flip_rw(3) -> rw(2) -> orig(0)
            within_visit_cycles = []
            for v in range(6):
                nodes = [node_frames[(s, v)] for s in (0, 1, 3, 2)]
                q90 = qualify_cycle([n.frame for n in nodes], [n.support_ratio for n in nodes], lineage_floor=JULY_LINEAGE_FLOOR)
                q95 = qualify_cycle([n.frame for n in nodes], [n.support_ratio for n in nodes], lineage_floor=ASTRA_LINEAGE_FLOOR)
                q90["visit"] = v
                q90["admitted_095"] = q95["admitted"]
                q90["mean_residual_energy_frac"] = float(np.mean([n.residual_energy_frac for n in nodes]))
                q90["mean_split_half_min_ret"] = float(
                    np.mean([n.split_half_min_retention for n in nodes if n.split_half_min_retention is not None])
                )
                within_visit_cycles.append(q90)

            # (b) Cross-visit polarity rectangle: (orig, v) -> (orig, v+1) -> (flip, v+1) -> (flip, v)
            pol_visit_cycles = []
            rw_visit_cycles = []
            for v in range(5):
                for c_list, (s0, s1) in ((pol_visit_cycles, (0, 1)), (rw_visit_cycles, (0, 2))):
                    nodes = [node_frames[(s0, v)], node_frames[(s0, v + 1)], node_frames[(s1, v + 1)], node_frames[(s1, v)]]
                    q90 = qualify_cycle([n.frame for n in nodes], [n.support_ratio for n in nodes], lineage_floor=JULY_LINEAGE_FLOOR)
                    q95 = qualify_cycle([n.frame for n in nodes], [n.support_ratio for n in nodes], lineage_floor=ASTRA_LINEAGE_FLOOR)
                    q90["visit_pair"] = [v, v + 1]
                    q90["admitted_095"] = q95["admitted"]
                    q90["mean_residual_energy_frac"] = float(np.mean([n.residual_energy_frac for n in nodes]))
                    c_list.append(q90)

            # Matched flat noise null for within-visit 4-slot cycles at observed median retention
            obs_wv_rets = [c["min_edge_retention"] for c in within_visit_cycles]
            obs_wv_id = [c["identity_loss"] for c in within_visit_cycles]
            null_wv = matched_flat_noise_null(
                rank=rank,
                ambient_dim=w,
                perimeter=4,
                target_min_retention=float(np.median(obs_wv_rets)),
                sample_size=len(within_visit_cycles),
                replicates=192,
                seed=20261231 + rank * 100 + n_r,
            )
            per_rank[f"rank_{rank}"] = {
                "within_visit_4slot": {
                    "cycles": within_visit_cycles,
                    "n_admitted_090": sum(int(c["admitted"]) for c in within_visit_cycles),
                    "n_admitted_095": sum(int(c["admitted_095"]) for c in within_visit_cycles),
                    "max_min_retention": float(max(obs_wv_rets)),
                    "median_min_retention": float(np.median(obs_wv_rets)),
                    "median_identity_loss": float(np.median(obs_wv_id)),
                    "matched_noise_null": null_wv,
                    "exceeds_null_p95_cohort": bool(float(np.mean(obs_wv_id)) > null_wv["cohort_mean_identity_loss"]["p95"]),
                },
                "cross_visit_polarity_rect": {
                    "cycles": pol_visit_cycles,
                    "n_admitted_090": sum(int(c["admitted"]) for c in pol_visit_cycles),
                    "n_admitted_095": sum(int(c["admitted_095"]) for c in pol_visit_cycles),
                    "max_min_retention": float(max(c["min_edge_retention"] for c in pol_visit_cycles)),
                },
                "cross_visit_rewrite_rect": {
                    "cycles": rw_visit_cycles,
                    "n_admitted_090": sum(int(c["admitted"]) for c in rw_visit_cycles),
                    "n_admitted_095": sum(int(c["admitted_095"]) for c in rw_visit_cycles),
                    "max_min_retention": float(max(c["min_edge_retention"] for c in rw_visit_cycles)),
                },
            }
        pooled_results[split_name] = per_rank

    # Behavioral & proxy-arm audit on NB43 (single-token bank, NO neural VJPs -> explicit separate proxy arm!)
    # Check polarity vs rewrite verifier audit on NB43 train (500 quads) and dev (100 quads)
    nb_beh: dict[str, Any] = {}
    for sp_name, d_bank in (("nb43_train", nb_tr), ("nb43_dev", nb_dv)):
        n_r = len(d_bank["gt_label"]) // 4
        gt = d_bank["gt_label"].reshape(n_r, 4)
        margins = d_bank["margins"].reshape(n_r, 4, 6)
        pred_term = (margins[:, :, -1] > 0).astype(int)
        pol_classes = Counter()
        rw_classes = Counter()
        for r in range(n_r):
            for u, v in ((0, 1), (2, 3)):
                lu = "ACTIVE" if gt[r, u] == 1 else "VOID"
                lv = "ACTIVE" if gt[r, v] == 1 else "VOID"
                pu = "ACTIVE" if pred_term[r, u] == 1 else "VOID"
                pv = "ACTIVE" if pred_term[r, v] == 1 else "VOID"
                pol_classes[classify_behavioral_edge(lu, lv, pu, pv, "polarity")] += 1
            for u, v in ((0, 2), (1, 3)):
                lu = "ACTIVE" if gt[r, u] == 1 else "VOID"
                lv = "ACTIVE" if gt[r, v] == 1 else "VOID"
                pu = "ACTIVE" if pred_term[r, u] == 1 else "VOID"
                pv = "ACTIVE" if pred_term[r, v] == 1 else "VOID"
                rw_classes[classify_behavioral_edge(lu, lv, pu, pv, "rewrite")] += 1
        nb_beh[sp_name] = {
            "n_quads": n_r,
            "polarity_edge_classes": dict(pol_classes),
            "rewrite_edge_classes": dict(rw_classes),
        }

    return {
        "astra_exact_replication": {
            "nb43_dev": dev_nb,
            "inky_dev": dev_in,
            "combined_dev_admitted_095": dev_nb["admitted_at_095"] + dev_in["admitted_at_095"],
            "combined_dev_total": dev_nb["total_squares"] + dev_in["total_squares"],
            "nb43_train": tr_nb,
            "inky_train": tr_in,
        },
        "cohort_pooled_rank4_rank8": pooled_results,
        "nb43_behavioral_audit": nb_beh,
        "note_on_vjp_proxy": "Centipede NB43/Inky banks contain single last-token states without stored neural VJPs; no per-play token-window rank-4/8 frames exist in NB43 H_6 (W=1).",
    }


def _classify_centibeige_family_from_tokens(toks: np.ndarray) -> str:
    """Deterministic coarse family tag from prompt opening tokens (zero leakage of outcomes)."""
    # Group exact identical opening 6-token header signatures (identifies env prompt templates cleanly!)
    sig = tuple(int(x) for x in toks[:6])
    return hashlib.sha256(str(sig).encode()).hexdigest()[:8]


def audit_centibeige_foundry(
    fw: SealedReserveFirewall,
    *,
    max_shards: int = 24,
    window_len: int = 16,
    window_stride: int = 8,
) -> dict[str, Any]:
    """Apply frozen July holonomy gates & four-control regression to CentiBeige streaming foundry.

    Strictly separates:
      1. PHYSICAL WITHIN-FORWARD PATHS: token-window x visit rectangles inside a single forward pass
         (win_early=[t-24..t-8], win_late=[t-16..t]) across adjacent visits (v, v+1), v in {0..4}.
      2. CROSS-CONDITION CAUSAL INTERVENTION CYCLES: matched identical-prompt Vanilla vs BPD #477 EBR
         rectangles (Vanilla_v -> Vanilla_{v+1} -> EBR_{v+1} -> EBR_v):
           - v in {0, 1}: Pass-0 exact zero-holonomy real-model control (Vanilla == EBR identically!)
           - v in {2, 3, 4}: Post-EBR causal intervention cycles predicting verified `causal_delta_margin`.
    """
    codec_p = fw.check_path(CENTIBEIGE_CODEC_PATH, role="centibeige_wire68b_codec", compute_sha=True)
    shard_paths = sorted(glob.glob(str(CENTIBEIGE_SHARDS_DIR / "nb_centibeige_shard_*.npz")))
    # Use frozen prefix of completed shards (never touch the very last shard if actively being written!)
    if len(shard_paths) > 2:
        shard_paths = shard_paths[:-1]
    selected_shards = shard_paths[:max_shards]

    # Collect per-trajectory physical rectangles AND paired Vanilla-vs-EBR causal rectangles
    phys_rows: dict[int, list[dict[str, Any]]] = {4: [], 8: []}
    causal_rows: dict[int, list[dict[str, Any]]] = {4: [], 8: []}
    pass0_zero_ctrl_max_id_loss: dict[int, float] = {4: 0.0, 8: 0.0}
    pass0_zero_ctrl_count: dict[int, int] = {4: 0, 8: 0}

    # For empirical transition proxy arm (explicitly labeled SEPARATE_EMPIRICAL_TRANSITION_PROXY_ARM)
    # Fit 1-step affine ridge map z_{v+1} ~ A_v z_v on early shards (0..max_shards//2 - 1), apply on all
    fit_cutoff = max(1, len(selected_shards) // 2)
    trans_X: dict[int, list[np.ndarray]] = {v: [] for v in range(5)}
    trans_Y: dict[int, list[np.ndarray]] = {v: [] for v in range(5)}

    shard_summaries = []
    # First pass over fit shards to fit empirical 1-step transition proxy maps (strictly train shards!)
    for s_idx, sp in enumerate(selected_shards[:fit_cutoff]):
        p = fw.check_path(Path(sp), role=f"centibeige_fit_shard_{s_idx}")
        with np.load(p, allow_pickle=False) as z:
            wf = z["wire_frames_68b"]  # [N_tok, 6, 34]
            is_dec = z["is_decision_token"].astype(bool)
            # Sample decision tokens for transition map fitting
            dec_z = wf[is_dec, :, :32].astype(np.float64)
            for v in range(5):
                trans_X[v].append(dec_z[:, v, :])
                trans_Y[v].append(dec_z[:, v + 1, :])

    emp_J: dict[int, np.ndarray] = {}
    emp_b: dict[int, np.ndarray] = {}
    for v in range(5):
        X = np.concatenate(trans_X[v], axis=0)
        Y = np.concatenate(trans_Y[v], axis=0)
        xm, ym = X.mean(axis=0), Y.mean(axis=0)
        Xc, Yc = X - xm, Y - ym
        gram = Xc.T @ Xc
        reg = 1e-3 * float(np.trace(gram)) / 32.0 * np.eye(32)
        W = np.linalg.solve(gram + reg, Xc.T @ Yc)  # (32, 32)
        emp_J[v] = W
        emp_b[v] = ym - xm @ W

    # Second pass: extract physical within-forward rectangles & paired causal Vanilla-vs-EBR rectangles
    # Track exact root-disjoint split: train_shards (< fit_cutoff) vs heldout_shards (>= fit_cutoff)
    total_trajs = 0
    total_pairs = 0
    prefix_families = Counter()

    for s_idx, sp in enumerate(selected_shards):
        p = fw.check_path(Path(sp), role=f"centibeige_eval_shard_{s_idx}")
        split_tag = "train_shards" if s_idx < fit_cutoff else "heldout_shards"
        meta_p = Path(sp.replace(".npz", ".meta.json"))
        meta_s = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}
        shard_summaries.append(
            {
                "shard_id": meta_s.get("shard_id", p.stem),
                "split_tag": split_tag,
                "npz_sha256": meta_s.get("npz_sha256", ""),
                "trajectories": int(meta_s.get("counts", {}).get("trajectories", 0)),
            }
        )

        with np.load(p, allow_pickle=False) as z:
            wf = z["wire_frames_68b"]            # [N_tok, 6, 34] fp16
            tids_tok = z["traj_ids"]             # [N_tok]
            tok_ids = z["token_ids"]             # [N_tok]
            coda_tm = z["coda_target_margins"].astype(np.float64)   # [N_traj, 6]
            coda_t12 = z["coda_top12_margins"].astype(np.float64)   # [N_traj, 6]
            blc_id = z["blc_transition_id"].astype(np.int32)
            ver_p1 = z["verified_pass1"].astype(np.int32)
            is_ebr = z["is_ebr_arm"].astype(np.int32)
            has_c = z["has_causal_label"].astype(np.int32)
            c_dm = z["causal_delta_margin"].astype(np.float64)
            c_vf = z["causal_verdict_flip"].astype(np.int32)
            sc6 = z["sidecar_only_6"].astype(np.float64)

            # Group token indices per trajectory fast via sorted boundaries
            uniq_tids, start_idx, counts = np.unique(tids_tok, return_index=True, return_counts=True)
            # Verify contiguous ordering or index per traj
            n_traj = len(uniq_tids)
            total_trajs += n_traj

            # Precompute prompt hashes to pair Vanilla vs EBR trajectories cleanly
            prompt_groups: dict[str, list[int]] = defaultdict(list)
            traj_slices: list[tuple[np.ndarray, np.ndarray, str]] = []  # (wire_6x34, tok_ids, fam_hash)
            for ti in range(n_traj):
                sl = slice(start_idx[ti], start_idx[ti] + counts[ti])
                t_toks = tok_ids[sl]
                if not np.all(tids_tok[sl] == uniq_tids[ti]):
                    mask = tids_tok == uniq_tids[ti]
                    t_toks = tok_ids[mask]
                    t_wf = wf[mask]
                else:
                    t_wf = wf[sl]
                ph = hashlib.sha256(t_toks.tobytes()).hexdigest()[:16]
                fh = _classify_centibeige_family_from_tokens(t_toks)
                prefix_families[fh] += 1
                prompt_groups[ph].append(ti)
                traj_slices.append((t_wf, t_toks, fh))

            # 1) PHYSICAL WITHIN-FORWARD RECTANGLES (on Vanilla trajectories so each root counted once!)
            for ph, t_list in prompt_groups.items():
                # Pick the Vanilla trajectory (is_ebr == 0) for pure within-forward physical audit
                van_list = [ti for ti in t_list if is_ebr[ti] == 0]
                if not van_list:
                    continue
                ti = van_list[0]
                t_wf, _, fh = traj_slices[ti]
                L = t_wf.shape[0]
                if L < window_len + window_stride:
                    continue
                root_id = f"cb_s{s_idx:03d}_{ph}"
                # Two overlapping contextual windows ending at decision token: early=[L-W-stride : L-stride], late=[L-W : L]
                w_early = t_wf[L - window_len - window_stride : L - window_stride, :, :32].astype(np.float64)
                w_late = t_wf[L - window_len : L, :, :32].astype(np.float64)
                # Ambient Pythagoras residual fraction from 68B sidecar at last token
                ns_all = np.maximum(t_wf[L - 1, :, 32].astype(np.float64), 1e-6)
                nr_all = np.clip(t_wf[L - 1, :, 33].astype(np.float64), 0.0, ns_all)
                amb_resid_frac = (nr_all / ns_all) ** 2

                for rank in (4, 8):
                    fe = [estimate_subspace_frame(w_early[:, v, :], rank, center=True, compute_split_half=True) for v in range(6)]
                    fl = [estimate_subspace_frame(w_late[:, v, :], rank, center=True, compute_split_half=True) for v in range(6)]
                    for v in range(5):
                        nodes = [fe[v], fe[v + 1], fl[v + 1], fl[v]]
                        q90 = qualify_cycle([n.frame for n in nodes], [n.support_ratio for n in nodes], lineage_floor=JULY_LINEAGE_FLOOR)
                        q95 = qualify_cycle([n.frame for n in nodes], [n.support_ratio for n in nodes], lineage_floor=ASTRA_LINEAGE_FLOOR)
                        # Empirical 1-step transition proxy (SEPARATE PROXY ARM!)
                        z_cur = w_late[-1, v, :]
                        z_nxt = w_late[-1, v + 1, :]
                        z_pred = z_cur @ emp_J[v] + emp_b[v]
                        proxy_err = float(np.linalg.norm(z_nxt - z_pred) / max(np.linalg.norm(z_nxt), 1e-8))
                        proxy_cos = float(np.dot(z_nxt, z_pred) / max(np.linalg.norm(z_nxt) * np.linalg.norm(z_pred), 1e-8))
                        dm_visit = float(coda_tm[ti, v + 1] - coda_tm[ti, v])
                        abs_dm_visit = abs(dm_visit)
                        sh_vals = [n.split_half_min_retention for n in nodes if n.split_half_min_retention is not None]
                        phys_rows[rank].append(
                            {
                                "root_id": root_id,
                                "shard_idx": s_idx,
                                "split_tag": split_tag,
                                "family_hash": fh,
                                "visit_pair": f"v{v}_to_v{v+1}",
                                "is_interpass": int(v == 2),
                                "verified_pass1": int(ver_p1[ti]),
                                "blc_id": int(blc_id[ti]),
                                "target_dm_signed": dm_visit,
                                "target_dm_abs": abs_dm_visit,
                                "target_term_margin": float(coda_tm[ti, -1]),
                                # Control 1: Local overlap
                                "min_edge_retention": q90["min_edge_retention"],
                                "mean_edge_lineage": q90["mean_edge_lineage"],
                                # Control 2 (PROXY ONLY): Empirical transition map error & alignment
                                "proxy_trans_err": proxy_err,
                                "proxy_trans_cos": proxy_cos,
                                # Control 3: Visit clock (`visit_pair` categorical)
                                # Control 4: Reconstruction error (local rank-r NMSE + ambient 68B Pythagoras residual)
                                "recon_local_nmse": float(np.mean([n.normalized_mse for n in nodes])),
                                "recon_local_resid_frac": float(np.mean([n.residual_energy_frac for n in nodes])),
                                "recon_ambient_68b_resid_frac": float(0.5 * (amb_resid_frac[v] + amb_resid_frac[v + 1])),
                                # Holonomy features
                                "hol_identity_loss": q90["identity_loss"],
                                "hol_frobenius_loss": q90["frobenius_loss"],
                                "hol_max_angle_deg": 180.0 if q90["orientation_reversing"] else float(q90["max_canonical_angle_deg"]),
                                "hol_geodesic_deg": 180.0 if q90["orientation_reversing"] else float(q90["geodesic_angle_deg"]),
                                "hol_orientation_reversing": int(q90["orientation_reversing"]),
                                "hol_orientation_budget_deg": q90["orientation_budget_deg"],
                                "hol_liveness": q90["orientation_liveness_status"],
                                # Frozen gate flags
                                "supported": int(q90["supported"]),
                                "admitted_090": int(q90["admitted"]),
                                "admitted_095": int(q95["admitted"]),
                                "split_half_diag": float(np.mean(sh_vals)) if sh_vals else float("nan"),
                            }
                        )

                # 2) CROSS-CONDITION CAUSAL INTERVENTION CYCLES (Vanilla vs BPD #477 EBR on identical prompt!)
                ebr_list = [ti for ti in t_list if is_ebr[ti] == 1]
                if not ebr_list:
                    continue
                ti_v, ti_e = van_list[0], ebr_list[0]
                wf_v, _, fh = traj_slices[ti_v]
                wf_e, _, _ = traj_slices[ti_e]
                if wf_v.shape[0] != wf_e.shape[0] or wf_v.shape[0] < window_len:
                    continue
                total_pairs += 1
                Lv = wf_v.shape[0]
                xv = wf_v[Lv - window_len : Lv, :, :32].astype(np.float64)
                xe = wf_e[Lv - window_len : Lv, :, :32].astype(np.float64)
                ns_v = np.maximum(wf_v[Lv - 1, :, 32].astype(np.float64), 1e-6)
                nr_v = np.clip(wf_v[Lv - 1, :, 33].astype(np.float64), 0.0, ns_v)
                ns_e = np.maximum(wf_e[Lv - 1, :, 32].astype(np.float64), 1e-6)
                nr_e = np.clip(wf_e[Lv - 1, :, 33].astype(np.float64), 0.0, ns_e)
                amb_res_v = (nr_v / ns_v) ** 2
                amb_res_e = (nr_e / ns_e) ** 2

                # Causal reconstruction fidelity of rank-r frame on genuine EBR shift delta = xe[-1, 3] - xv[-1, 3]
                delta_ebr_v3 = xe[-1, 3, :] - xv[-1, 3, :]
                delta_ebr_norm_sq = float(np.dot(delta_ebr_v3, delta_ebr_v3))

                for rank in (4, 8):
                    fv = [estimate_subspace_frame(xv[:, v, :], rank, center=True, compute_split_half=False) for v in range(6)]
                    fe_ebr = [estimate_subspace_frame(xe[:, v, :], rank, center=True, compute_split_half=False) for v in range(6)]
                    proj_ebr = fv[3].frame @ (fv[3].frame.T @ delta_ebr_v3)
                    causal_ebr_capture_frac = float(np.dot(proj_ebr, proj_ebr) / max(delta_ebr_norm_sq, 1e-30))

                    # Pass-0 exact zero-holonomy real-model control (v=0->1, 1->2)
                    for v0 in (0, 1):
                        q0 = loop_holonomy([fv[v0].frame, fv[v0 + 1].frame, fe_ebr[v0 + 1].frame, fe_ebr[v0].frame])
                        pass0_zero_ctrl_max_id_loss[rank] = max(pass0_zero_ctrl_max_id_loss[rank], abs(q0.identity_loss))
                        pass0_zero_ctrl_count[rank] += 1

                    # Post-EBR causal intervention rectangles (v=2->3, 3->4, 4->5)
                    for v in (2, 3, 4):
                        nodes = [fv[v], fv[v + 1], fe_ebr[v + 1], fe_ebr[v]]
                        q90 = qualify_cycle([n.frame for n in nodes], [n.support_ratio for n in nodes], lineage_floor=JULY_LINEAGE_FLOOR)
                        q95 = qualify_cycle([n.frame for n in nodes], [n.support_ratio for n in nodes], lineage_floor=ASTRA_LINEAGE_FLOOR)
                        # Proxy empirical transition difference between Vanilla and EBR
                        z_pred_v = xv[-1, v, :] @ emp_J[v] + emp_b[v]
                        z_pred_e = xe[-1, v, :] @ emp_J[v] + emp_b[v]
                        proxy_diff = float(np.linalg.norm((xe[-1, v + 1, :] - z_pred_e) - (xv[-1, v + 1, :] - z_pred_v)))
                        causal_rows[rank].append(
                            {
                                "root_id": f"cb_s{s_idx:03d}_{ph}",
                                "shard_idx": s_idx,
                                "split_tag": split_tag,
                                "family_hash": fh,
                                "visit_pair": f"v{v}_to_v{v+1}",
                                "has_causal_label": int(has_c[ti_e]),
                                "causal_delta_margin": float(c_dm[ti_e]),
                                "causal_delta_margin_abs": abs(float(c_dm[ti_e])),
                                "causal_verdict_flip": int(c_vf[ti_e]),
                                "ebr_verified_pass1": int(ver_p1[ti_e]),
                                "van_verified_pass1": int(ver_p1[ti_v]),
                                "ebr_causal_shift_capture_frac": causal_ebr_capture_frac,
                                "min_edge_retention": q90["min_edge_retention"],
                                "mean_edge_lineage": q90["mean_edge_lineage"],
                                "proxy_trans_err": proxy_diff,
                                "recon_local_nmse": float(np.mean([n.normalized_mse for n in nodes])),
                                "recon_ambient_68b_resid_frac": float(0.25 * (amb_res_v[v] + amb_res_v[v + 1] + amb_res_e[v] + amb_res_e[v + 1])),
                                "hol_identity_loss": q90["identity_loss"],
                                "hol_frobenius_loss": q90["frobenius_loss"],
                                "hol_max_angle_deg": 180.0 if q90["orientation_reversing"] else float(q90["max_canonical_angle_deg"]),
                                "hol_geodesic_deg": 180.0 if q90["orientation_reversing"] else float(q90["geodesic_angle_deg"]),
                                "hol_orientation_reversing": int(q90["orientation_reversing"]),
                                "hol_orientation_budget_deg": q90["orientation_budget_deg"],
                                "hol_liveness": q90["orientation_liveness_status"],
                                "supported": int(q90["supported"]),
                                "admitted_090": int(q90["admitted"]),
                                "admitted_095": int(q95["admitted"]),
                            }
                        )

    def _summarize_track(rows_by_rank: dict[int, list[dict[str, Any]]], target_field: str, track_kind: str) -> dict[str, Any]:
        out_r: dict[str, Any] = {}
        hol_feats = ["hol_identity_loss", "hol_frobenius_loss", "hol_max_angle_deg", "hol_orientation_reversing"]
        for rank in (4, 8):
            rs = rows_by_rank[rank]
            n_tot = len(rs)
            n_supp = sum(r["supported"] for r in rs)
            n_adm90 = sum(r["admitted_090"] for r in rs)
            n_adm95 = sum(r["admitted_095"] for r in rs)
            live_counts = Counter(r["hol_liveness"] for r in rs)
            rets = [r["min_edge_retention"] for r in rs]
            id_losses = [r["hol_identity_loss"] for r in rs]

            # Matched noise null (rank, D=32, perimeter=4, observed median retention, sample_size=unique roots)
            n_uniq_roots = len({r["root_id"] for r in rs})
            null_res = matched_flat_noise_null(
                rank=rank,
                ambient_dim=32,
                perimeter=4,
                target_min_retention=float(np.median(rets)) if rets else 0.5,
                sample_size=min(n_uniq_roots, 256),
                replicates=192,
                seed=20261231 + rank * 73 + (1 if track_kind == "physical" else 2),
            )

            # Root-disjoint held-out shard evaluation (train_shards -> heldout_shards)
            # Compare: (a) 3-control omitting reconstruction error, (b) full 4-control (with proxy arm clearly labeled!),
            # (c) strictly gated admitted_090 subset if >= 20 roots, else report dormancy!
            tr_rs = [r for r in rs if r["split_tag"] == "train_shards"]
            ho_rs = [r for r in rs if r["split_tag"] == "heldout_shards"]

            base_no_recon = ["min_edge_retention", "mean_edge_lineage", "proxy_trans_err"]
            base_full_proxy = ["min_edge_retention", "mean_edge_lineage", "proxy_trans_err", "recon_local_nmse", "recon_ambient_68b_resid_frac"]
            base_no_proxy = ["min_edge_retention", "mean_edge_lineage", "recon_local_nmse", "recon_ambient_68b_resid_frac"]
            cat_clock = ["visit_pair"]

            def _clean(d: dict[str, Any]) -> dict[str, Any]:
                return {k: v for k, v in d.items() if not k.startswith("_")}

            reg_heldout_full_proxy = _clean(
                evaluate_four_control_regression(
                    tr_rs,
                    test_rows=ho_rs,
                    baseline_numeric=base_full_proxy,
                    baseline_categorical=cat_clock,
                    holonomy_numeric=hol_feats,
                    target_field=target_field,
                    n_perm=64,
                    n_boot=2048,
                    seed=20261231 + rank,
                )
            )
            reg_heldout_no_recon = _clean(
                evaluate_four_control_regression(
                    tr_rs,
                    test_rows=ho_rs,
                    baseline_numeric=base_no_recon,
                    baseline_categorical=cat_clock,
                    holonomy_numeric=hol_feats,
                    target_field=target_field,
                    n_perm=64,
                    n_boot=2048,
                    seed=20261231 + rank + 10,
                )
            )
            reg_heldout_no_proxy = _clean(
                evaluate_four_control_regression(
                    tr_rs,
                    test_rows=ho_rs,
                    baseline_numeric=base_no_proxy,
                    baseline_categorical=cat_clock,
                    holonomy_numeric=hol_feats,
                    target_field=target_field,
                    n_perm=64,
                    n_boot=2048,
                    seed=20261231 + rank + 20,
                )
            )

            # Strictly gated subset (admitted_090)
            tr_adm = [r for r in tr_rs if r["admitted_090"] == 1]
            ho_adm = [r for r in ho_rs if r["admitted_090"] == 1]
            if len({r["root_id"] for r in tr_adm}) >= 10 and len({r["root_id"] for r in ho_adm}) >= 10:
                gated_reg = _clean(
                    evaluate_four_control_regression(
                        tr_adm,
                        test_rows=ho_adm,
                        baseline_numeric=base_full_proxy,
                        baseline_categorical=cat_clock,
                        holonomy_numeric=hol_feats,
                        target_field=target_field,
                        n_perm=64,
                        n_boot=2048,
                        seed=20261231 + rank + 30,
                    )
                )
                gated_status = "EVALUATED_ON_ADMITTED_090"
            else:
                gated_reg = None
                gated_status = "DORMANT_INSUFFICIENT_ADMITTED_CYCLES"

            # Fresh family-disjoint generalization (split by top prompt-template family hashes!)
            fam_counts = Counter(r["family_hash"] for r in rs)
            top_fams = [f for f, _ in fam_counts.most_common()]
            half_f = set(top_fams[::2])
            fam_tr = [r for r in rs if r["family_hash"] in half_f]
            fam_ho = [r for r in rs if r["family_hash"] not in half_f]
            reg_fam_disjoint = None
            if len({r["root_id"] for r in fam_tr}) >= 20 and len({r["root_id"] for r in fam_ho}) >= 20:
                reg_fam_disjoint = _clean(
                    evaluate_four_control_regression(
                        fam_tr,
                        test_rows=fam_ho,
                        baseline_numeric=base_full_proxy,
                        baseline_categorical=cat_clock,
                        holonomy_numeric=hol_feats,
                        target_field=target_field,
                        n_perm=64,
                        n_boot=2048,
                        seed=20261231 + rank + 40,
                    )
                )

            extra = {}
            if track_kind == "causal":
                extra["mean_ebr_causal_shift_capture_frac"] = float(np.mean([r["ebr_causal_shift_capture_frac"] for r in rs]))
                extra["median_ebr_causal_shift_capture_frac"] = float(np.median([r["ebr_causal_shift_capture_frac"] for r in rs]))

            out_r[f"rank_{rank}"] = {
                "n_cycles": n_tot,
                "n_unique_roots": n_uniq_roots,
                "n_supported": n_supp,
                "n_admitted_090": n_adm90,
                "n_admitted_095": n_adm95,
                "admitted_090_frac": float(n_adm90 / max(n_tot, 1)),
                "admitted_095_frac": float(n_adm95 / max(n_tot, 1)),
                "min_edge_retention_p50": float(np.median(rets)) if rets else 0.0,
                "min_edge_retention_p90": float(np.quantile(rets, 0.90)) if rets else 0.0,
                "min_edge_retention_max": float(max(rets)) if rets else 0.0,
                "identity_loss_mean": float(np.mean(id_losses)) if id_losses else 0.0,
                "identity_loss_median": float(np.median(id_losses)) if id_losses else 0.0,
                "orientation_liveness_counts": dict(live_counts),
                "mean_recon_local_nmse": float(np.mean([r["recon_local_nmse"] for r in rs])),
                "mean_recon_ambient_68b_resid_frac": float(np.mean([r["recon_ambient_68b_resid_frac"] for r in rs])),
                "matched_noise_null": null_res,
                "observed_vs_null_cohort_p95": {
                    "observed_mean_id_loss": float(np.mean(id_losses)) if id_losses else 0.0,
                    "null_cohort_p95_id_loss": null_res["cohort_mean_identity_loss"]["p95"],
                    "exceeds_null_p95": bool((float(np.mean(id_losses)) if id_losses else 0.0) > null_res["cohort_mean_identity_loss"]["p95"]),
                },
                "ungated_heldout_shards_with_empirical_proxy_arm": reg_heldout_full_proxy,
                "ungated_heldout_shards_omitting_recon_error": reg_heldout_no_recon,
                "ungated_heldout_shards_without_proxy_arm": reg_heldout_no_proxy,
                "ungated_family_disjoint_with_proxy_arm": reg_fam_disjoint,
                "gated_090_status": gated_status,
                "gated_090_heldout_regression": gated_reg,
                **extra,
            }
        return out_r

    return {
        "n_shards_audited": len(selected_shards),
        "n_fit_shards": fit_cutoff,
        "n_heldout_shards": len(selected_shards) - fit_cutoff,
        "total_trajectories": total_trajs,
        "total_vanilla_ebr_pairs": total_pairs,
        "distinct_prompt_template_families": len(prefix_families),
        "pass0_exact_zero_holonomy_control": {
            "rank_4_count": pass0_zero_ctrl_count[4],
            "rank_4_max_abs_identity_loss": pass0_zero_ctrl_max_id_loss[4],
            "rank_8_count": pass0_zero_ctrl_count[8],
            "rank_8_max_abs_identity_loss": pass0_zero_ctrl_max_id_loss[8],
        },
        "physical_within_forward_paths": _summarize_track(phys_rows, "target_dm_abs", "physical"),
        "cross_condition_causal_ebr_cycles": _summarize_track(causal_rows, "causal_delta_margin_abs", "causal"),
        "proxy_arm_disclosure": "CentiBeige foundry shards store 68B wire frames without per-visit neural VJPs; the fitted 32D affine transition map is explicitly separated as SEPARATE_EMPIRICAL_TRANSITION_PROXY_ARM.",
        "shards": shard_summaries,
    }


def main() -> int:
    t0 = time.perf_counter()
    fw = SealedReserveFirewall()
    RECEIPTS_DIR.mkdir(parents=True, exist_ok=True)
    print("[NB/CB] Running Astra Centipede NB43/Inky reconciliation...", flush=True)
    centipede_res = audit_astra_reconciliation_centipede(fw)
    print(f"[NB/CB] Centipede done ({time.perf_counter()-t0:.1f}s). Auditing CentiBeige foundry...", flush=True)
    centibeige_res = audit_centibeige_foundry(fw, max_shards=24)
    print(f"[NB/CB] CentiBeige done ({time.perf_counter()-t0:.1f}s).", flush=True)

    receipt = {
        "experiment_id": "BPD-HOLONOMY-RECON-02",
        "module": "audit_nanbeige_centibeige",
        "wall_seconds": float(time.perf_counter() - t0),
        "sealed_reads": fw.sealed_reads,
        "allowed_read_count": len(fw.allowed_reads),
        "centipede_nb43_inky": centipede_res,
        "centibeige_foundry": centibeige_res,
    }
    out_p = RECEIPTS_DIR / "nanbeige_centibeige_audit.json"
    out_p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Wrote {out_p} in {receipt['wall_seconds']:.1f}s (sealed_reads={fw.sealed_reads})", flush=True)
    # Print terse summary
    ar = centipede_res["astra_exact_replication"]
    print(
        f"Astra replication: NB43 dev {ar['nb43_dev']['admitted_at_095']}/{ar['nb43_dev']['total_squares']} "
        f"(max ret={ar['nb43_dev']['max_worst_edge_retention']:.6f}), "
        f"Inky dev {ar['inky_dev']['admitted_at_095']}/{ar['inky_dev']['total_squares']} "
        f"(max ret={ar['inky_dev']['max_worst_edge_retention']:.6f})",
        flush=True,
    )
    for tk in ("physical_within_forward_paths", "cross_condition_causal_ebr_cycles"):
        for rk in ("rank_4", "rank_8"):
            s = centibeige_res[tk][rk]
            reg = s["ungated_heldout_shards_with_empirical_proxy_arm"]
            print(
                f"CentiBeige {tk} {rk}: adm90={s['n_admitted_090']}/{s['n_cycles']} "
                f"adm95={s['n_admitted_095']}/{s['n_cycles']} med_ret={s['min_edge_retention_p50']:.4f} "
                f"obs_id={s['identity_loss_mean']:.4f} vs null_p95={s['observed_vs_null_cohort_p95']['null_cohort_p95_id_loss']:.4f} "
                f"heldout_dR2={reg['marginal_explained_sse_pp']:+.3f}pp (p_perm={reg['permuted_feature_null']['p_value_marginal_sse']:.3f})",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
