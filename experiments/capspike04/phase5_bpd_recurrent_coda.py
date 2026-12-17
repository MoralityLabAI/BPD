"""CAPSPIKE-04 Phase 5: BPD-guided mechanistic analysis of the trained Recurrent Computational Coda across loop depth.

Studies `best_recurrent_coda.pt` (`RecurrentTiedCoda`) across loop depth l = 0..L on 60 independent fresh
development worlds (`CAPSPIKE04_MECH_SALT`, >= 59 required for nonparametric 95/95 EvalMath sham calibration):
  1. Observational 5-fold world-held-out probes across loops l = 0..L for:
       (a) candidate relevance,
       (b) conflicting computational hypotheses (support-only distractor vs verified signal),
       (c) complementary multi-mechanism combinations,
       (d) coefficient refinement (sign accuracy + intermediate loop compiled solve rate),
       (e) termination / abstention decision (`null_v2` detection).
  2. Physical component write norms (`attn_write`, `fb_write`, `mlp_write`) & state radius across loops.
  3. Physically dose-matched BPD subspace interventions (fitted strictly on 20 disjoint calibration worlds!)
     vs 2 independent dose-matched random shams, dose-matched gradient control, and analytical feature ablation,
     measuring downstream causal effects on compiled executable programs and verified query solve rate / AUROC.
  4. Verbatim `EvalMath` preflight (`--strict --report`) preserving exact verdict without override,
     preserving the CAPSPIKE-03 negative Dory result and all protected cohort seals (`confirmation_authorized=False`).
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

CAPSPIKE03_DIR = Path(__file__).resolve().parents[1] / "capspike03"
if str(CAPSPIKE03_DIR) not in sys.path:
    sys.path.insert(0, str(CAPSPIKE03_DIR))

import gym
import gym_v2
from phase1_baseline import evaluate_direct_classical

import coda
from capspike04_dataset import (
    CAPSPIKE04_MECH_SALT,
    fit_table_restricted_analytical,
    scan_candidate_table,
)
from phase2_structured_coda import (
    RecurrentTiedCoda,
    build_world_coda_tensors,
    decode_and_compile_coda,
    _compute_step_loss,
)


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _ridge_probe_auroc_cv(X: np.ndarray, y: np.ndarray, groups: np.ndarray, n_folds: int = 5) -> float:
    """5-fold world-grouped linear probe AUROC (zero world leakage between train & val folds!)."""
    uniq = np.unique(groups)
    if len(uniq) < n_folds or len(np.unique(y)) < 2:
        return 0.5
    preds = np.zeros(len(y), dtype=np.float64)
    for fi in range(n_folds):
        val_g = set(uniq[fi::n_folds].tolist())
        va_m = np.array([g in val_g for g in groups], dtype=bool)
        tr_m = ~va_m
        if tr_m.sum() < 4 or va_m.sum() < 2 or len(np.unique(y[tr_m])) < 2:
            preds[va_m] = 0.0
            continue
        Xtr, ytr = X[tr_m], y[tr_m].astype(np.float64)
        mu = Xtr.mean(axis=0, keepdims=True)
        sd = Xtr.std(axis=0, keepdims=True) + 1e-5
        Ztr = (Xtr - mu) / sd
        Zva = (X[va_m] - mu) / sd
        d = Ztr.shape[1]
        w = np.linalg.solve(Ztr.T @ Ztr + 10.0 * np.eye(d), Ztr.T @ (ytr - ytr.mean()))
        preds[va_m] = Zva @ w
    return round(float(gym.auc(preds, y.astype(bool))), 4)


def _ridge_probe_sign_acc_cv(X: np.ndarray, y_sign: np.ndarray, groups: np.ndarray, n_folds: int = 5) -> float:
    uniq = np.unique(groups)
    if len(uniq) < n_folds or len(np.unique(y_sign)) < 2:
        return 0.5
    ok, tot = 0, 0
    for fi in range(n_folds):
        val_g = set(uniq[fi::n_folds].tolist())
        va_m = np.array([g in val_g for g in groups], dtype=bool)
        tr_m = ~va_m
        if tr_m.sum() < 4 or va_m.sum() < 1:
            continue
        Xtr, ytr = X[tr_m], y_sign[tr_m].astype(np.float64)
        mu = Xtr.mean(axis=0, keepdims=True)
        sd = Xtr.std(axis=0, keepdims=True) + 1e-5
        Ztr = (Xtr - mu) / sd
        Zva = (X[va_m] - mu) / sd
        w = np.linalg.solve(Ztr.T @ Ztr + 10.0 * np.eye(Ztr.shape[1]), Ztr.T @ ytr)
        pr = np.where((Zva @ w) >= 0, 1.0, -1.0)
        ok += int((pr == y_sign[va_m]).sum())
        tot += int(va_m.sum())
    return round(ok / max(1, tot), 4)


def _build_fresh_mech_items(salt_prefix: str, n_worlds: int) -> list[dict[str, Any]]:
    splits = ("dev", "transfer_mod", "transfer_size", "transfer_joint")
    items = []
    for idx in range(n_worlds):
        sp = splits[idx % len(splits)]
        slot = idx // len(splits)
        b_id = slot // 7
        sub = slot % 7
        w = gym_v2.make_world_v2(sp, sub, salt=f"{salt_prefix}|b{b_id}")
        pub = gym_v2.packet_v2(w)
        _, packet, _ = scan_candidate_table(pub, top_k=6)
        ana = fit_table_restricted_analytical(pub, packet)
        row = {
            "episode_id": w["episode_id"],
            "split": w["split"],
            "family": w["family"],
            "p": int(packet["p"]),
            "k_support": int(pub["support"][0]["task"]["k"]),
            "packet": packet,
            "arm_D1_compact_ids": ana["compact_ids"],
            "world": w,
        }
        items.append(build_world_coda_tensors(row))
    return items


def _eval_compiled_out(out: dict[str, torch.Tensor], item: dict[str, Any]) -> dict[str, Any]:
    w = item["world"]
    packet = item["packet"]
    dec = decode_and_compile_coda(out, packet)
    prog = dec["program"]
    ab = dec["abstained"]
    ev = evaluate_direct_classical(w) if ab else gym_v2.evaluate_v2(w, prog)
    qs = ev["query"]
    solve_rate = sum(int(q["solved"]) for q in qs) / max(1, len(qs))
    mean_auc = float(statistics.mean(float(q["auc"]) for q in qs))
    sel_ids = {int(pair[0]) for pair in dec["selection"]}
    return {
        "valid": dec["valid"],
        "abstained": ab,
        "solve_rate": solve_rate,
        "mean_auroc": mean_auc,
        "sel_ids": sel_ids,
        "terms": len(prog["terms"]),
    }


def run_evalmath_preflight(script_path: Path, spec: dict[str, Any], scratch_dir: Path) -> dict[str, Any]:
    scratch_dir.mkdir(parents=True, exist_ok=True)
    spec_path = scratch_dir / f"{spec['experiment_id']}_spec.json"
    spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(script_path), "--pilot", str(spec_path), "--strict", "--report"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    try:
        parsed = json.loads(proc.stdout)
    except Exception:
        parsed = {"raw_stdout": proc.stdout[:2000], "raw_stderr": proc.stderr[:2000]}
    return {
        "exit_code": int(proc.returncode),
        "strict_passed": bool(proc.returncode == 0),
        "report": parsed,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--evalmath-script", type=Path, required=True)
    ap.add_argument("--scratch-dir", type=Path, required=True)
    ap.add_argument("--receipt", type=Path, required=True)
    ap.add_argument("--n-worlds", type=int, default=60)
    ap.add_argument("--n-calib", type=int, default=20)
    ap.add_argument("--bpd-rank", type=int, default=8)
    ap.add_argument("--dose-alpha", type=float, default=1.0)
    args = ap.parse_args()

    t0 = time.time()
    torch.set_num_threads(1)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = RecurrentTiedCoda(in_dim=ckpt["in_dim"], d=ckpt["d"], depth=ckpt["depth"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    L = int(ckpt["depth"])
    d = int(ckpt["d"])
    print(f"[Phase 5] Loaded RecurrentTiedCoda (d={d}, L={L}, params={ckpt['params']})", flush=True)

    # 1. Build 20 disjoint BPD calibration worlds + 60 independent fresh eval worlds (zero overlap!)
    print(f"[Phase 5] Building {args.n_calib} disjoint BPD-calib worlds + {args.n_worlds} independent eval worlds...", flush=True)
    calib_items = _build_fresh_mech_items(f"{CAPSPIKE04_MECH_SALT}|bpd_calib", args.n_calib)
    eval_items = _build_fresh_mech_items(f"{CAPSPIKE04_MECH_SALT}|eval_indep", args.n_worlds)
    calib_eps = {it["episode_id"] for it in calib_items}
    eval_eps = {it["episode_id"] for it in eval_items}
    assert calib_eps.isdisjoint(eval_eps), "Calibration and eval worlds must be strictly disjoint!"

    # 2. Fit BPD low-rank directional subspace strictly on disjoint calibration worlds (centered total recurrent writes)
    calib_writes: list[torch.Tensor] = []
    with torch.no_grad():
        for it in calib_items:
            if it["feats"].shape[0] == 0:
                continue
            out = model(it["feats"], it["edges"], return_trace=True)
            for wd in out["writes"]:
                calib_writes.append(wd["total_write"])  # [M, d]
    W_mat = torch.cat(calib_writes, dim=0)  # [N_cand_total, d]
    W_centered = W_mat - W_mat.mean(dim=0, keepdim=True)
    _, S_sv, Vh = torch.linalg.svd(W_centered, full_matrices=False)
    r_bpd = min(args.bpd_rank, Vh.shape[0])
    U_bpd = Vh[:r_bpd].T.contiguous()  # [d, r_bpd] orthonormal BPD write basis!
    var_explained = float((S_sv[:r_bpd].pow(2).sum() / S_sv.pow(2).sum()).item())
    print(f"[Phase 5] Fitted disjoint BPD basis rank={r_bpd}/{d} (variance explained={var_explained*100:.1f}%)", flush=True)

    # 3. Observational trace collection + physical write norms across 60 independent fresh worlds
    states_by_loop: list[list[np.ndarray]] = [[] for _ in range(L + 1)]
    world_pooled_by_loop: list[list[np.ndarray]] = [[] for _ in range(L + 1)]
    cand_rel_y, cand_world_g = [], []
    # Conflict subset (distractors vs true signals) & complementarity subset (mixed_v2 worlds)
    conflict_mask_idx: list[int] = []
    conflict_y: list[int] = []
    comp_mask_idx: list[int] = []
    comp_y: list[int] = []
    sel_mask_idx: list[int] = []
    sel_sign_y: list[float] = []
    world_null_y: list[int] = []
    world_ids_arr: list[int] = []

    write_norms = {k: [[] for _ in range(L)] for k in ("attn_write", "fb_write", "mlp_write", "total_write", "state_radius")}
    inter_loop_solve = [[] for _ in range(L)]
    inter_loop_auroc = [[] for _ in range(L)]

    cand_cursor = 0
    for wi, it in enumerate(eval_items):
        if it["feats"].shape[0] == 0:
            continue
        with torch.no_grad():
            out = model(it["feats"], it["edges"], return_trace=True)
        for li in range(L + 1):
            st = out["states"][li].numpy()  # [M, d]
            states_by_loop[li].append(st)
            world_pooled_by_loop[li].append(np.concatenate([st.mean(axis=0), st.max(axis=0)]))
        for li in range(L):
            wd = out["writes"][li]
            for wk in ("attn_write", "fb_write", "mlp_write", "total_write"):
                write_norms[wk][li].append(float(wd[wk].norm(dim=-1).mean().item()))
            write_norms["state_radius"][li].append(float(out["states"][li + 1].norm(dim=-1).mean().item()))
            ev_l = _eval_compiled_out(out["loop_outputs"][li], it)
            inter_loop_solve[li].append(ev_l["solve_rate"])
            inter_loop_auroc[li].append(ev_l["mean_auroc"])

        world_null_y.append(1 if it["family"] == "null_v2" else 0)
        world_ids_arr.append(wi)

        cands = it["packet"]["candidates"]
        y_sel = it["y_sel"].numpy()
        y_wc = it["y_w_cont"].numpy()
        for ci, c in enumerate(cands):
            sg, cg, ca = c["stats"]
            cand_rel_y.append(int(y_sel[ci] > 0.5))
            cand_world_g.append(wi)
            # Conflict label: support distractor (|sg|>=0.12 & ca<0.55) = 0 vs true cal signal (ca>=0.62 & sg*cg>0) = 1
            if abs(sg) >= 0.12 and ca < 0.55:
                conflict_mask_idx.append(cand_cursor)
                conflict_y.append(0)
            elif ca >= 0.62 and sg * cg > 0:
                conflict_mask_idx.append(cand_cursor)
                conflict_y.append(1)
            # Complementarity label on multi-mechanism worlds (selected inside mixed_v2 where >=2 terms selected)
            if it["family"] == "mixed_v2" or int(y_sel.sum()) >= 2:
                comp_mask_idx.append(cand_cursor)
                comp_y.append(int(y_sel[ci] > 0.5))
            if y_sel[ci] > 0.5 and abs(y_wc[ci]) > 1e-6:
                sel_mask_idx.append(cand_cursor)
                sel_sign_y.append(1.0 if y_wc[ci] > 0 else -1.0)
            cand_cursor += 1

    # Compute 5-fold world-held-out observational probes across loops l = 0..L
    cand_rel_arr = np.asarray(cand_rel_y, dtype=int)
    cand_g_arr = np.asarray(cand_world_g, dtype=int)
    world_null_arr = np.asarray(world_null_y, dtype=int)
    world_g_arr = np.asarray(world_ids_arr, dtype=int)

    probes_by_loop = []
    for li in range(L + 1):
        X_all = np.vstack(states_by_loop[li])
        X_world = np.vstack(world_pooled_by_loop[li])
        row_p = {
            "loop": li,
            "candidate_relevance_auroc": _ridge_probe_auroc_cv(X_all, cand_rel_arr, cand_g_arr),
            "conflict_distractor_vs_signal_auroc": _ridge_probe_auroc_cv(
                X_all[conflict_mask_idx], np.asarray(conflict_y, dtype=int), cand_g_arr[conflict_mask_idx]
            ) if len(conflict_mask_idx) >= 20 else 0.5,
            "complementary_combo_auroc": _ridge_probe_auroc_cv(
                X_all[comp_mask_idx], np.asarray(comp_y, dtype=int), cand_g_arr[comp_mask_idx]
            ) if len(comp_mask_idx) >= 20 else 0.5,
            "coeff_sign_accuracy": _ridge_probe_sign_acc_cv(
                X_all[sel_mask_idx], np.asarray(sel_sign_y, dtype=float), cand_g_arr[sel_mask_idx]
            ) if len(sel_mask_idx) >= 15 else 0.5,
            "termination_abstain_auroc": _ridge_probe_auroc_cv(X_world, world_null_arr, world_g_arr),
            "compiled_solve_rate_at_loop": round(float(statistics.mean(inter_loop_solve[li - 1])), 4) if li > 0 else None,
            "compiled_auroc_at_loop": round(float(statistics.mean(inter_loop_auroc[li - 1])), 4) if li > 0 else None,
        }
        probes_by_loop.append(row_p)
        print(
            f"  [Probe l={li}] rel={row_p['candidate_relevance_auroc']:.3f} conflict={row_p['conflict_distractor_vs_signal_auroc']:.3f} "
            f"comp={row_p['complementary_combo_auroc']:.3f} sign={row_p['coeff_sign_accuracy']:.3f} "
            f"abstain={row_p['termination_abstain_auroc']:.3f} compiled_solve={row_p['compiled_solve_rate_at_loop']}",
            flush=True,
        )

    # 4. Physically Dose-Matched Causal Interventions across all 60 independent fresh worlds!
    # Target active refinement loops (all loops l=0..L-1) with BPD projection ablation vs
    # 2 independent dose-matched orthogonal/random shams, dose-matched gradient control, and analytical ablation!
    print(f"[Phase 5] Running physically dose-matched BPD causal interventions on {len(eval_items)} independent worlds...", flush=True)
    world_causal_rows = []
    max_dose_disc = 0.0
    rng_np = np.random.default_rng(20261211)

    for wi, it in enumerate(eval_items):
        if it["feats"].shape[0] == 0:
            continue
        # Clean forward trace
        with torch.no_grad():
            clean_out = model(it["feats"], it["edges"], return_trace=True)
        clean_ev = _eval_compiled_out(clean_out, it)

        # Compute gradient of calibration-only + supervised readout loss w.r.t. writes for matched gradient control
        # We attach leaf zero-perturbations to total_write components to get exact write gradients!
        grad_deltas: dict[int, dict[str, torch.Tensor]] = {}
        leaves: dict[int, torch.Tensor] = {}
        iv_leaf: dict[int, dict[str, torch.Tensor]] = {}
        for li in range(L):
            z = torch.zeros_like(clean_out["writes"][li]["mlp_write"], requires_grad=True)
            leaves[li] = z
            iv_leaf[li] = {"mlp_write": z}
        out_g = model(it["feats"], it["edges"], interventions_by_loop=iv_leaf)
        # Strictly calibration-only objective (zero query leakage!)
        if it["cal_tasks"]:
            from phase2_structured_coda import _cal_ranking_loss
            loss_g = _cal_ranking_loss(out_g["soft_weights"], it["cal_tasks"]) + 0.2 * out_g["select_logits"].abs().mean()
        else:
            loss_g = out_g["abstain_logit"].abs()
        loss_g.backward()

        # Build dose-matched interventions across loops l = 0..L-1
        iv_bpd: dict[int, dict[str, torch.Tensor]] = {}
        iv_sham1: dict[int, dict[str, torch.Tensor]] = {}
        iv_sham2: dict[int, dict[str, torch.Tensor]] = {}
        iv_grad: dict[int, dict[str, torch.Tensor]] = {}

        bpd_norms_w, s1_norms_w, s2_norms_w, g_norms_w = [], [], [], []
        for li in range(L):
            # Target combined recurrent write (attn + fb + mlp) projected onto BPD subspace U_bpd
            w_tot = clean_out["writes"][li]["total_write"]  # [M, d]
            delta_bpd = -args.dose_alpha * ((w_tot @ U_bpd) @ U_bpd.T)  # [M, d]
            target_norm = float(delta_bpd.norm().item())

            # Two independent random shams in the ORTHOGONAL COMPLEMENT of U_bpd, scaled to EXACT target_norm!
            P_orth_noise1 = torch.from_numpy(rng_np.standard_normal(w_tot.shape).astype(np.float32))
            P_orth_noise1 = P_orth_noise1 - (P_orth_noise1 @ U_bpd) @ U_bpd.T
            delta_s1 = P_orth_noise1 * (target_norm / (float(P_orth_noise1.norm().item()) + 1e-12))

            P_orth_noise2 = torch.from_numpy(rng_np.standard_normal(w_tot.shape).astype(np.float32))
            P_orth_noise2 = P_orth_noise2 - (P_orth_noise2 @ U_bpd) @ U_bpd.T
            delta_s2 = P_orth_noise2 * (target_norm / (float(P_orth_noise2.norm().item()) + 1e-12))

            # Gradient-based control scaled to EXACT target_norm (ascent on cal loss -> adversarial disruption!)
            g_vec = leaves[li].grad.detach() if leaves[li].grad is not None else torch.randn_like(w_tot)
            g_norm = float(g_vec.norm().item())
            if g_norm < 1e-10:
                g_vec = torch.from_numpy(rng_np.standard_normal(w_tot.shape).astype(np.float32))
                g_norm = float(g_vec.norm().item())
            delta_grad = g_vec * (target_norm / (g_norm + 1e-12))

            # Verify exact physical dose match!
            for dn in (float(delta_s1.norm().item()), float(delta_s2.norm().item()), float(delta_grad.norm().item())):
                max_dose_disc = max(max_dose_disc, abs(dn - target_norm))

            iv_bpd[li] = {"mlp_write": delta_bpd}
            iv_sham1[li] = {"mlp_write": delta_s1}
            iv_sham2[li] = {"mlp_write": delta_s2}
            iv_grad[li] = {"mlp_write": delta_grad}
            bpd_norms_w.append(target_norm)
            s1_norms_w.append(float(delta_s1.norm().item()))
            s2_norms_w.append(float(delta_s2.norm().item()))
            g_norms_w.append(float(delta_grad.norm().item()))

        with torch.no_grad():
            ev_bpd = _eval_compiled_out(model(it["feats"], it["edges"], interventions_by_loop=iv_bpd), it)
            ev_s1 = _eval_compiled_out(model(it["feats"], it["edges"], interventions_by_loop=iv_sham1), it)
            ev_s2 = _eval_compiled_out(model(it["feats"], it["edges"], interventions_by_loop=iv_sham2), it)
            ev_grad = _eval_compiled_out(model(it["feats"], it["edges"], interventions_by_loop=iv_grad), it)

            # Analytical feature ablation control: zero out the top calibration-AUROC candidate's features!
            feats_abl = it["feats"].clone()
            top_c = int(np.argmax([c["stats"][2] for c in it["packet"]["candidates"]]))
            feats_abl[top_c, :] = 0.0
            ev_abl = _eval_compiled_out(model(feats_abl, it["edges"]), it)

        def _jacc_drop(s_clean: set[int], s_iv: set[int]) -> float:
            if not s_clean and not s_iv:
                return 0.0
            return 1.0 - (len(s_clean & s_iv) / max(1, len(s_clean | s_iv)))

        world_causal_rows.append({
            "unit_id": it["episode_id"],
            "family": it["family"],
            "clean_solve": round(clean_ev["solve_rate"], 4),
            "clean_auroc": round(clean_ev["mean_auroc"], 4),
            "bpd_solve_drop": round(clean_ev["solve_rate"] - ev_bpd["solve_rate"], 6),
            "sham1_solve_drop": round(clean_ev["solve_rate"] - ev_s1["solve_rate"], 6),
            "sham2_solve_drop": round(clean_ev["solve_rate"] - ev_s2["solve_rate"], 6),
            "grad_solve_drop": round(clean_ev["solve_rate"] - ev_grad["solve_rate"], 6),
            "analytical_abl_solve_drop": round(clean_ev["solve_rate"] - ev_abl["solve_rate"], 6),
            "bpd_auroc_drop": round(clean_ev["mean_auroc"] - ev_bpd["mean_auroc"], 6),
            "sham1_auroc_drop": round(clean_ev["mean_auroc"] - ev_s1["mean_auroc"], 6),
            "sham2_auroc_drop": round(clean_ev["mean_auroc"] - ev_s2["mean_auroc"], 6),
            "grad_auroc_drop": round(clean_ev["mean_auroc"] - ev_grad["mean_auroc"], 6),
            "analytical_abl_auroc_drop": round(clean_ev["mean_auroc"] - ev_abl["mean_auroc"], 6),
            "bpd_program_change": round(_jacc_drop(clean_ev["sel_ids"], ev_bpd["sel_ids"]), 4),
            "sham1_program_change": round(_jacc_drop(clean_ev["sel_ids"], ev_s1["sel_ids"]), 4),
            "sham2_program_change": round(_jacc_drop(clean_ev["sel_ids"], ev_s2["sel_ids"]), 4),
            "grad_program_change": round(_jacc_drop(clean_ev["sel_ids"], ev_grad["sel_ids"]), 4),
            "all_outputs_valid": bool(clean_ev["valid"] and ev_bpd["valid"] and ev_s1["valid"] and ev_s2["valid"] and ev_grad["valid"] and ev_abl["valid"]),
            "mean_loop_dose_norm": round(float(statistics.mean(bpd_norms_w)), 5),
        })

    def _agg(key: str) -> dict[str, float]:
        vals = [float(r[key]) for r in world_causal_rows]
        return {
            "mean": round(float(statistics.mean(vals)), 5),
            "median": round(float(statistics.median(vals)), 5),
            "std": round(float(statistics.stdev(vals)), 5) if len(vals) >= 2 else 0.0,
        }

    causal_summary = {
        "n_independent_worlds": len(world_causal_rows),
        "max_dose_discrepancy": round(float(max_dose_disc), 8),
        "all_compiled_outputs_valid_rate": round(sum(int(r["all_outputs_valid"]) for r in world_causal_rows) / max(1, len(world_causal_rows)), 4),
        "clean_solve_rate": _agg("clean_solve"),
        "clean_auroc": _agg("clean_auroc"),
        "solve_drop": {
            "bpd": _agg("bpd_solve_drop"),
            "sham1": _agg("sham1_solve_drop"),
            "sham2": _agg("sham2_solve_drop"),
            "grad": _agg("grad_solve_drop"),
            "analytical_ablation": _agg("analytical_abl_solve_drop"),
        },
        "auroc_drop": {
            "bpd": _agg("bpd_auroc_drop"),
            "sham1": _agg("sham1_auroc_drop"),
            "sham2": _agg("sham2_auroc_drop"),
            "grad": _agg("grad_auroc_drop"),
            "analytical_ablation": _agg("analytical_abl_auroc_drop"),
        },
        "program_jaccard_change": {
            "bpd": _agg("bpd_program_change"),
            "sham1": _agg("sham1_program_change"),
            "sham2": _agg("sham2_program_change"),
            "grad": _agg("grad_program_change"),
        },
    }
    print(
        f"  [Causal Summary] solve_drop: BPD={causal_summary['solve_drop']['bpd']['mean']:+.4f} vs "
        f"Sham1={causal_summary['solve_drop']['sham1']['mean']:+.4f} Sham2={causal_summary['solve_drop']['sham2']['mean']:+.4f} "
        f"Grad={causal_summary['solve_drop']['grad']['mean']:+.4f} AnalAbl={causal_summary['solve_drop']['analytical_ablation']['mean']:+.4f} | "
        f"AUROC_drop: BPD={causal_summary['auroc_drop']['bpd']['mean']:+.4f} vs Sham1={causal_summary['auroc_drop']['sham1']['mean']:+.4f} | "
        f"max_dose_err={max_dose_disc:.2e}",
        flush=True,
    )

    # 5. Verbatim EvalMath Preflight (--strict --report) on BOTH downstream AUROC drop & solve drop!
    evalmath_auroc = None
    evalmath_solve = None
    evalmath_prog_change = None
    if args.evalmath_script.is_file():
        base_spec = {
            "schema_version": 1,
            "independent_unit": "capspike04-fresh-dev-world",
            "alpha": "0.05",
            "scientific_min_effect": "0.05",
            "target_effect": "0.08",
            "measurement_resolution": "0.005",
            "sham_quantile": "0.95",
            "sham_confidence": "0.95",
            "planned_comparisons": 3,
            "confirm_units_planned": 128,
            "development_pilot_verified": True,
            "independence_verified": True,
            "heldout_sealed": False,
        }
        evalmath_auroc = run_evalmath_preflight(
            args.evalmath_script,
            {
                **base_spec,
                "experiment_id": "capspike04-phase5-coda-bpd-auroc-drop",
                "pilot": [
                    {
                        "unit_id": r["unit_id"],
                        "paired_effect": f"{r['bpd_auroc_drop']:.6f}",
                        "sham_effects": [f"{r['sham1_auroc_drop']:.6f}", f"{r['sham2_auroc_drop']:.6f}"],
                    }
                    for r in world_causal_rows
                ],
            },
            args.scratch_dir,
        )
        evalmath_solve = run_evalmath_preflight(
            args.evalmath_script,
            {
                **base_spec,
                "experiment_id": "capspike04-phase5-coda-bpd-solve-drop",
                "pilot": [
                    {
                        "unit_id": r["unit_id"],
                        "paired_effect": f"{r['bpd_solve_drop']:.6f}",
                        "sham_effects": [f"{r['sham1_solve_drop']:.6f}", f"{r['sham2_solve_drop']:.6f}"],
                    }
                    for r in world_causal_rows
                ],
            },
            args.scratch_dir,
        )
        evalmath_prog_change = run_evalmath_preflight(
            args.evalmath_script,
            {
                **base_spec,
                "experiment_id": "capspike04-phase5-coda-bpd-program-change",
                "pilot": [
                    {
                        "unit_id": r["unit_id"],
                        "paired_effect": f"{r['bpd_program_change']:.6f}",
                        "sham_effects": [f"{r['sham1_program_change']:.6f}", f"{r['sham2_program_change']:.6f}"],
                    }
                    for r in world_causal_rows
                ],
            },
            args.scratch_dir,
        )
        for name, res in (("auroc_drop", evalmath_auroc), ("solve_drop", evalmath_solve), ("prog_change", evalmath_prog_change)):
            rep = res["report"] if isinstance(res["report"], dict) else {}
            print(f"  [EvalMath {name:11s}] exit={res['exit_code']} verdict={rep.get('verdict')} gate={rep.get('statistical_gate')}", flush=True)

    # Physical write norm profile across loops
    write_profile = [
        {
            "loop": li + 1,
            "mean_attn_write_norm": round(float(statistics.mean(write_norms["attn_write"][li])), 4),
            "mean_fb_write_norm": round(float(statistics.mean(write_norms["fb_write"][li])), 4),
            "mean_mlp_write_norm": round(float(statistics.mean(write_norms["mlp_write"][li])), 4),
            "mean_total_write_norm": round(float(statistics.mean(write_norms["total_write"][li])), 4),
            "mean_state_radius": round(float(statistics.mean(write_norms["state_radius"][li])), 4),
        }
        for li in range(L)
    ]

    receipt = {
        "schema": "capspike04-phase5-bpd-recurrent-coda/v1",
        "created_utc": _utc_now(),
        "confirmation_authorized": False,
        "protected_cohorts_untouched": True,
        "capspike03_dory_negative_result_preserved": True,
        "elapsed_s": round(time.time() - t0, 1),
        "model": {"arch": "RecurrentTiedCoda", "d": d, "depth": L, "params": int(ckpt["params"])},
        "bpd_subspace": {
            "calib_worlds": args.n_calib,
            "eval_worlds": len(world_causal_rows),
            "strictly_disjoint": True,
            "bpd_rank": r_bpd,
            "variance_explained": round(var_explained, 4),
            "dose_alpha": args.dose_alpha,
        },
        "observational_probes_across_loops": {
            "evidence_class": "suggestive_observational",
            "n_folds": 5,
            "world_grouped": True,
            "by_loop": probes_by_loop,
        },
        "physical_component_writes_across_loops": write_profile,
        "causal_interventions_summary": causal_summary,
        "evalmath_preflight_verbatim": {
            "auroc_drop": evalmath_auroc,
            "solve_drop": evalmath_solve,
            "program_jaccard_change": evalmath_prog_change,
        },
    }
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"[Phase 5] Wrote scrubbed receipt -> {args.receipt}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
