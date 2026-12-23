"""Unified BPD-TGR-01 analyzer: depth collapse, delta/sqrt(2)/C_2 tests, incremental BPD, nulls & witnesses.

Pure NumPy + stdlib (+ imports sibling synthetic_witnesses and gamma_tau_cert).
Zero GPU, zero retraining, zero steering, zero sealed reads.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
GYM_DIR = HERE.parent / "gym"
OBS02_DIR = HERE.parent / "obs02_nanbeige"
for p in (str(HERE), str(GYM_DIR), str(OBS02_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import analyze_obs02 as ao  # noqa: E402
import gamma_tau_cert as gtc  # noqa: E402
import synthetic_witnesses as sw  # noqa: E402
import tasks  # noqa: E402


def parse_complexity_features(item: tasks.TaskItem) -> tuple[list[float], dict[str, float]]:
    """Extract deterministic prompt-side dependency/complexity features (ZERO gold leakage)."""
    fam = item.family
    body = item.prompt.split("<|im_start|>user\n", 1)[1].split("<|im_end|>", 1)[0]
    if fam == "state_tracking_counterfactual":
        m = re.search(r"ops=([A-Z,]+)", body)
        ops = m.group(1).split(",") if m else []
        # Steps executed after the last RST (carry chain length!)
        last_rst = max((i for i, op in enumerate(ops) if op == "RST"), default=-1)
        eff_carry = len(ops) - 1 - last_rst
        has_rst = 1.0 if last_rst >= 0 else 0.0
        n_inc_dec = float(sum(1 for op in ops if op in ("INC", "DEC")))
        n_non_hold = float(sum(1 for op in ops if op != "HOLD"))
        d = {"eff_carry_depth": float(eff_carry), "has_rst": has_rst, "n_inc_dec": n_inc_dec, "n_non_hold": n_non_hold}
        return [d["eff_carry_depth"], d["has_rst"], d["n_inc_dec"], d["n_non_hold"]], d
    if fam == "dependency_graph_reasoning":
        m_n = re.search(r"nodes=([^\n]+)", body)
        m_d = re.search(r"done=([^\n]+)", body)
        m_e = re.search(r"edges=([^\n]+)", body)
        nodes = m_n.group(1).split(",") if m_n else []
        done = m_d.group(1).split(",") if (m_d and m_d.group(1) != "none") else []
        edge_txt = m_e.group(1).strip() if m_e else "none"
        edges = [e.strip().split("->") for e in edge_txt.split(",") if "->" in e] if edge_txt != "none" else []
        indeg: Counter[str] = Counter(dst for _, dst in edges)
        n_undone = float(len(nodes) - len(done))
        max_in = float(max(indeg.values())) if indeg else 0.0
        d = {"n_nodes": float(len(nodes)), "n_edges": float(len(edges)), "n_undone": n_undone, "max_in_deg": max_in}
        return [d["n_nodes"], d["n_edges"], d["n_undone"], d["max_in_deg"]], d
    if fam == "allocation_feasibility":
        mc = re.search(r"cap_gpu=(\d+)\s+cap_wall=(\d+)", body)
        cap_g, cap_w = (int(mc.group(1)), int(mc.group(2))) if mc else (0, 0)
        jobs = [(int(g), int(w)) for g, w in re.findall(r"gpu=(\d+),\s*wall=(\d+)", body)]
        n_feas = sum(1 for g, w in jobs if g <= cap_g and w <= cap_w)
        tight_gap = min(min(abs(cap_g - g), abs(cap_w - w)) for g, w in jobs) if jobs else 0
        d = {"n_feasible": float(n_feas), "cap_sum": float(cap_g + cap_w), "tight_gap": float(tight_gap)}
        return [d["n_feasible"], d["cap_sum"], d["tight_gap"]], d
    if fam == "evidence_staleness_custody":
        rows = [(int(a), st) for a, st in re.findall(r"age_days=(\d+),\s*status=(active|superseded)", body)]
        act_ages = sorted(a for a, st in rows if st == "active")
        sup_ages = [a for a, st in rows if st == "superseded"]
        sup_young = 1.0 if (sup_ages and act_ages and min(sup_ages) < min(act_ages)) else 0.0
        act_gap = float(act_ages[1] - act_ages[0]) if len(act_ages) >= 2 else 0.0
        sup_gap = float(min(act_ages) - min(sup_ages)) if (sup_ages and act_ages) else 0.0
        d = {"is_superseded_youngest": sup_young, "active_age_gap": act_gap, "active_minus_sup_age": sup_gap}
        return [d["is_superseded_youngest"], d["active_age_gap"], d["active_minus_sup_age"]], d
    return [0.0], {"trivial": 0.0}


def pearson_and_perm_p(x: np.ndarray, y: np.ndarray, units: list[str], n_perm: int = 2000, seed: int = 7) -> dict[str, Any]:
    if len(x) < 6 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return {"r": 0.0, "p_perm_2s": 1.0, "n_items": len(x), "n_roots": len(set(units))}
    # Compute root-level averages for independent-unit permutation test
    by_r: dict[str, list[int]] = defaultdict(list)
    for i, u in enumerate(units):
        by_r[u].append(i)
    roots = sorted(by_r.keys())
    rx = np.array([float(np.mean(x[by_r[r]])) for r in roots], dtype=np.float64)
    ry = np.array([float(np.mean(y[by_r[r]])) for r in roots], dtype=np.float64)
    r_item = float(np.corrcoef(x, y)[0, 1])
    if np.std(rx) < 1e-12 or np.std(ry) < 1e-12:
        return {"r_item": round(r_item, 4), "r_root": 0.0, "p_perm_2s": 1.0, "n_items": len(x), "n_roots": len(roots)}
    r_root = float(np.corrcoef(rx, ry)[0, 1])
    rng = np.random.default_rng(seed)
    ge = 0
    abs_obs = abs(r_root)
    for _ in range(n_perm):
        yp = rng.permutation(ry)
        rp = float(np.corrcoef(rx, yp)[0, 1])
        if abs(rp) >= abs_obs - 1e-12:
            ge += 1
    return {
        "r_item": round(r_item, 4),
        "r_root": round(r_root, 4),
        "p_perm_2s": round((ge + 1) / (n_perm + 1), 5),
        "n_items": len(x),
        "n_roots": len(roots),
    }


def summarize_depth_receipt(depth_data: dict[str, Any]) -> dict[str, Any]:
    recs = depth_data["depth_records"]
    by_nl: dict[str, Any] = {}
    for nl in (1, 2, 3, 4):
        sub = [r for r in recs if r["n_loops"] == nl]
        if not sub:
            continue
        def _mean(key: str) -> float:
            vals = [float(r[key]) for r in sub if r[key] is not None]
            return round(float(np.mean(vals)), 4) if vals else 0.0
        exit_last = [r["exit_norms"][-1] for r in sub]
        l21_last = [r["l21_norms"][-1] for r in sub]
        cos_last = [r["exit_cos_adj"][-1] for r in sub if r["exit_cos_adj"]]
        cos_emb_last = [r["exit_cos_to_embed"][-1] for r in sub]
        by_nl[str(nl)] = {
            "n_roots": len(sub),
            "finite_rate": round(sum(int(r["finite"]) for r in sub) / len(sub), 4),
            "starts_json_rate": round(sum(int(r["starts_json"]) for r in sub) / len(sub), 4),
            "schema_valid_raw": round(sum(int(r["schema_raw"]) for r in sub) / len(sub), 4),
            "schema_valid_bal": round(sum(int(r["schema_bal"]) for r in sub) / len(sub), 4),
            "exact_match_raw": round(sum(int(r["exact_raw"]) for r in sub) / len(sub), 4),
            "exact_match_bal": round(sum(int(r["exact_bal"]) for r in sub) / len(sub), 4),
            "top1_logit_mean": _mean("top1_logit"),
            "margin0_mean": _mean("margin0"),
            "p1_mean": _mean("p1"),
            "entropy0_mean": _mean("entropy0"),
            "unique_tok_ratio_mean": _mean("unique_tok_ratio"),
            "lz76_ratio_mean": _mean("lz76_ratio"),
            "max_consec_repeat_mean": _mean("max_consec_repeat"),
            "l21_last_norm_mean": round(float(np.mean(l21_last)), 2),
            "exit_last_norm_mean": round(float(np.mean(exit_last)), 2),
            "exit_adj_cos_mean": round(float(np.mean(cos_last)), 4) if cos_last else None,
            "exit_to_embed_cos_mean": round(float(np.mean(cos_emb_last)), 4),
            "sample_outputs": [r["sample_raw_prefix"] for r in sub if r["sample_raw_prefix"]],
        }

    # Sensitivity summary by eps_rel
    srecs = depth_data.get("sensitivity_records", [])
    sens_summary: dict[str, Any] = {}
    for eps in (0.01, 0.05):
        sub = [s for s in srecs if abs(s["eps_rel"] - eps) < 1e-6]
        if not sub:
            continue
        G = np.array([s["cum_gain_G_k"] for s in sub], dtype=np.float64)
        g = np.array([s["step_mult_g_k"] for s in sub], dtype=np.float64)
        ft = np.array([s["log_step_mult_ftle"] for s in sub], dtype=np.float64)
        dc = np.array([s["dir_cos_adj"] for s in sub], dtype=np.float64)
        sens_summary[str(eps)] = {
            "n_roots": len(sub),
            "radius_rel_err_max": round(float(max(s["receipt_radius_rel_err"] for s in sub)), 8),
            "cum_gain_G_k_mean": [round(float(x), 4) for x in G.mean(axis=0)],
            "cum_gain_G_k_max": [round(float(x), 4) for x in G.max(axis=0)],
            "step_mult_g_k_mean": [round(float(x), 4) for x in g.mean(axis=0)],
            "log_step_mult_ftle_mean": [round(float(x), 4) for x in ft.mean(axis=0)],
            "dir_cos_adj_mean": [round(float(x), 4) for x in dc.mean(axis=0)],
            "logit_l2_shift_mean": round(float(np.mean([s["logit_l2_shift"] for s in sub])), 4),
            "top1_flip_rate_at_L4": round(float(np.mean([int(s["top1_flip"]) for s in sub])), 4),
        }
    return {"by_n_loops": by_nl, "sensitivity_n_loops_4": sens_summary}


def analyze_obs02_cache_tgr(records_path: Path, n_perm: int = 200) -> dict[str, Any]:
    recs = [json.loads(l) for l in records_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    dev_recs = [r for r in recs if r["split"] == "dev_pilot"]
    item_map = {it.item_id: it for it in tasks.generate_split_items("dev_pilot", allow_sealed=False)}
    for r in dev_recs:
        if r["split"] in ("heldout_projects", "confirm"):
            raise PermissionError(f"Sealed split leaked: {r['split']}")

    # 1. sqrt(2) / memory correlation within each unsaturated family
    memory_tests: dict[str, Any] = {}
    unsat_fams = ["allocation_feasibility", "dependency_graph_reasoning", "state_tracking_counterfactual", "evidence_staleness_custody"]
    for fam in unsat_fams:
        sub = [r for r in dev_recs if r["family"] == fam]
        y_err = np.array([0.0 if r["exact_match_bal"] else 1.0 for r in sub], dtype=np.float64)
        units = [r["unit_id"] for r in sub]
        feats_dicts = [parse_complexity_features(item_map[r["item_id"]])[1] for r in sub]
        keys = list(feats_dicts[0].keys())
        corrs = {
            k: pearson_and_perm_p(np.array([fd[k] for fd in feats_dicts], dtype=np.float64), y_err, units, n_perm=2000, seed=11)
            for k in keys
        }
        # Also record loop norm ratio & cosine mean (verifies "bounded dynamics" context)
        s16 = np.array([r["summary_16"] for r in sub], dtype=np.float64)  # [n0(4), n1(4), cos(4), dn(4)]
        memory_tests[fam] = {
            "n_items": len(sub),
            "n_roots": len(set(units)),
            "error_rate": round(float(np.mean(y_err)), 4),
            "loop0_norm_mean": round(float(np.mean(s16[:, 0])), 2),
            "loop1_norm_mean": round(float(np.mean(s16[:, 4])), 2),
            "loop01_cos_mean": round(float(np.mean(s16[:, 8])), 4),
            "loop_delta_norm_mean": round(float(np.mean(s16[:, 12])), 2),
            "complexity_correlations": corrs,
        }

    # 2. C_2 / shortcut matched counterfactual pair audit (state_tracking_counterfactual)
    st_recs = [r for r in dev_recs if r["family"] == "state_tracking_counterfactual"]
    pairs: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    preds_ctr: Counter[str] = Counter()
    golds_ctr: Counter[str] = Counter()
    for r in st_recs:
        tag = "clean" if r["item_id"].endswith("-clean") else "cf"
        pairs[r["pair_id"]][tag] = r
        preds_ctr[r["pred_balanced"]] += 1
        golds_ctr[r["gold_json"]] += 1
    n_pairs = len(pairs)
    both_ok = clean_only = cf_only = both_wrong = same_pred = gold_diff_same_pred = 0
    for pid, pd in pairs.items():
        if "clean" not in pd or "cf" not in pd:
            continue
        c, cf = pd["clean"], pd["cf"]
        co, fo = bool(c["exact_match_bal"]), bool(cf["exact_match_bal"])
        both_ok += int(co and fo)
        clean_only += int(co and not fo)
        cf_only += int(not co and fo)
        both_wrong += int(not co and not fo)
        if c["pred_balanced"] == cf["pred_balanced"]:
            same_pred += 1
            if c["gold_json"] != cf["gold_json"]:
                gold_diff_same_pred += 1
    tot_p = max(1, sum(preds_ctr.values()))
    pred_ent = -sum((v / tot_p) * math.log2(v / tot_p) for v in preds_ctr.values() if v > 0)
    gold_ent = -sum((v / tot_p) * math.log2(v / tot_p) for v in golds_ctr.values() if v > 0)
    proxy_vs_verified = {
        fam: {
            "n_items": len([r for r in dev_recs if r["family"] == fam]),
            "n_roots": len({r["unit_id"] for r in dev_recs if r["family"] == fam}),
            "schema_valid_raw": round(float(np.mean([r["schema_valid_raw"] for r in dev_recs if r["family"] == fam])), 4),
            "schema_valid_bal": round(float(np.mean([r["schema_valid_bal"] for r in dev_recs if r["family"] == fam])), 4),
            "exact_match_raw": round(float(np.mean([r["exact_match_raw"] for r in dev_recs if r["family"] == fam])), 4),
            "exact_match_bal": round(float(np.mean([r["exact_match_bal"] for r in dev_recs if r["family"] == fam])), 4),
            "pf_first_margin_mean": round(float(np.mean([r["pf_first_margin"] for r in dev_recs if r["family"] == fam])), 4),
            "value_min_margin_mean": round(float(np.mean([r["value_min_margin"] for r in dev_recs if r["family"] == fam])), 4),
        }
        for fam in ao.FAMILIES
    }
    c2_shortcut_audit = {
        "n_counterfactual_pairs": n_pairs,
        "independent_roots": len({r["unit_id"] for r in st_recs}),
        "both_correct": both_ok,
        "clean_only": clean_only,
        "cf_only": cf_only,
        "both_wrong": both_wrong,
        "same_pred_despite_counterfactual": same_pred,
        "gold_differs_but_same_pred": gold_diff_same_pred,
        "pred_counts": dict(sorted(preds_ctr.items())),
        "gold_counts": dict(sorted(golds_ctr.items())),
        "pred_entropy_bits": round(pred_ent, 4),
        "gold_entropy_bits": round(gold_ent, 4),
        "max_entropy_4class_bits": 2.0,
        "state_3_blind_spot_preds": int(preds_ctr.get('{"state":3}', 0)),
        "state_3_gold_count": int(golds_ctr.get('{"state":3}', 0)),
        "by_family_proxy_vs_verified": proxy_vs_verified,
    }

    # 3. Incremental BPD visit-delta observables vs ordinary norm, margin & state-history/complexity (within-family, 5-fold root CV)
    incremental_bpd: dict[str, Any] = {}
    for fam in unsat_fams:
        sub = [r for r in dev_recs if r["family"] == fam]
        n = len(sub)
        y = np.array([0 if r["exact_match_bal"] else 1 for r in sub], dtype=np.int64)
        units = [r["unit_id"] for r in sub]
        s16 = np.array([r["summary_16"] for r in sub], dtype=np.float64)
        X_norm = s16[:, 0:8]  # ordinary loop0 & loop1 norms (mean/sd/min/max)
        X_bpd = s16[:, 8:16]  # visit-resolved loop0-1 cosines + delta norms
        X_marg = np.array([[r["value_first_margin"], r["value_min_margin"], r["value_max_entropy_topk"]] for r in sub], dtype=np.float64)
        X_comp = np.array([parse_complexity_features(item_map[r["item_id"]])[0] for r in sub], dtype=np.float64)
        X_base = np.hstack([X_norm, X_marg, X_comp])
        X_plus = np.hstack([X_base, X_bpd])

        folds = ao.make_root_folds(units, n_folds=5)
        oof: dict[str, np.ndarray] = {}
        sets = {
            "ordinary_norms": X_norm,
            "ordinary_margin": X_marg,
            "state_history_complexity": X_comp,
            "bpd_visit_dynamics": X_bpd,
            "combined_base": X_base,
            "combined_base_plus_bpd": X_plus,
        }
        for name, X in sets.items():
            pv = np.zeros(n, dtype=np.float64)
            for va in folds:
                va_set = set(va)
                tr = [i for i in range(n) if i not in va_set]
                _, lv = ao.fit_predict_primal_std(X[tr], y[tr], X[va], lam=5.0)
                pv[va] = ao.sigmoid(lv)
            oof[name] = pv

        # Matched root-level label-permutation null on bpd_visit_dynamics
        rng = np.random.default_rng(20261223)
        roots_s = sorted(set(units))
        r_idx = {r: [i for i, u in enumerate(units) if u == r] for r in roots_s}
        null_aurocs = []
        for _ in range(n_perm):
            pr = list(roots_s)
            rng.shuffle(pr)
            yp = np.zeros(n, dtype=np.int64)
            for rs, rd in zip(roots_s, pr):
                for a, b in zip(r_idx[rs], r_idx[rd]):
                    yp[a] = y[b]
            pvp = np.zeros(n, dtype=np.float64)
            for va in folds:
                va_set = set(va)
                tr = [i for i in range(n) if i not in va_set]
                if len(set(yp[tr].tolist())) < 2:
                    pvp[va] = float(np.mean(yp[tr]))
                    continue
                _, lv = ao.fit_predict_primal_std(X_bpd[tr], yp[tr], X_bpd[va], lam=5.0)
                pvp[va] = ao.sigmoid(lv)
            null_aurocs.append(ao.roc_auc(yp, pvp))

        ci_inc_auc = ao.root_clustered_bootstrap_ci(units, y, oof["combined_base_plus_bpd"], oof["combined_base"], metric="auroc", seed=31)
        ci_inc_br = ao.root_clustered_bootstrap_ci(units, y, oof["combined_base_plus_bpd"], oof["combined_base"], metric="brier", seed=32)
        ci_bpd_m = ao.root_clustered_bootstrap_ci(units, y, oof["bpd_visit_dynamics"], oof["ordinary_margin"], metric="auroc", seed=33)
        bpd_auc = ao.roc_auc(y, oof["bpd_visit_dynamics"])
        incremental_bpd[fam] = {
            "n_items": n,
            "n_roots": len(roots_s),
            "arms": {k: ao.metrics_summary(y, v) for k, v in oof.items()},
            "bpd_null_root_perm": {
                "n_perm": n_perm,
                "auroc_mean": round(float(np.mean(null_aurocs)), 4),
                "auroc_p95": round(float(np.percentile(null_aurocs, 95)), 4),
                "bpd_clears_p95": bool(bpd_auc > float(np.percentile(null_aurocs, 95))),
            },
            "paired_bootstrap_95ci": {
                "d_auroc_plus_bpd_vs_base": ci_inc_auc,
                "d_brier_plus_bpd_vs_base": ci_inc_br,
                "d_auroc_bpd_vs_margin": ci_bpd_m,
            },
        }

    return {
        "sqrt2_memory_within_family": memory_tests,
        "c2_shortcut_counterfactual_audit": c2_shortcut_audit,
        "incremental_bpd_vs_baselines": incremental_bpd,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--obs02-records", type=Path, required=True)
    ap.add_argument("--depth-receipt", type=Path, required=True)
    ap.add_argument("--phase1b-summary", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--n-perm", type=int, default=200)
    args = ap.parse_args()

    depth_data = json.loads(args.depth_receipt.read_text(encoding="utf-8"))
    depth_summary = summarize_depth_receipt(depth_data)
    obs_tgr = analyze_obs02_cache_tgr(args.obs02_records, n_perm=args.n_perm)
    witnesses = sw.run_all_witnesses()
    cert_bridge = gtc.test_four_toy_circuits()

    p1b = json.loads(args.phase1b_summary.read_text(encoding="utf-8"))
    p1b_shifted = {
        arm: {
            "task_a_loops2": round(ev["axis2_retention"]["task_a_exact_match"], 4),
            "shifted_num_loops": ev["axis2_retention"]["shifted_num_loops"],
            "task_a_loops3": ev["axis2_retention"]["shifted_depth_task_a_acc"],
        }
        for arm, ev in p1b["arms_evaluation"].items()
    }

    receipt = {
        "schema": "BPD-TGR-01/receipt/v1",
        "experiment_id": "BPD-TGR-01",
        "incumbent_frozen": "A0_ordinary_sft (Phase 1b, 927a1850)",
        "retraining_or_steering": False,
        "heldout_projects_sealed": True,
        "confirm_sealed": True,
        "phase1b_shifted_depth_audit": {
            "source_commit": "927a1850be573b2b2453f49d40520d0a85068ace",
            "config_num_loops": 2,
            "config_loop_loss_weights": [],
            "config_skip_loop_final_norm": False,
            "execution_path_note": "modeling_nanbeige.py:64-66,1284,1332-1333 runs self.norm after every loop pass; no parser crash required for 0% accuracy — loop 2 normalized lm_head state is fed back into layer 0 without loop-3 supervision.",
            "phase1b_arms": p1b_shifted,
        },
        "npu_proxy_depth_diagnostic": depth_summary,
        "npu_proxy_provenance": {
            "model": depth_data["model"],
            "quantization_disclosure": depth_data["quantization_disclosure"],
            "cuda_initialized": depth_data["cuda_initialized"],
            "depth_receipt_sha256": hashlib.sha256(args.depth_receipt.read_bytes()).hexdigest(),
        },
        "transcendgram_hypotheses": obs_tgr,
        "synthetic_witnesses": witnesses,
        "gamma_tau_certification_bridge": cert_bridge,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_bytes((json.dumps(receipt, indent=2) + "\n").encode("utf-8"))
    print(f"Wrote {args.out_json} ({args.out_json.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
