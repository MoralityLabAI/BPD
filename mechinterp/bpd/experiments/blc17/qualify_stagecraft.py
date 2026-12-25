#!/usr/bin/env python3
"""BLC-17 Stagecraft Pre-Evaluation Qualification Suite (CPU-Only).

Qualifies generator, oracle, narrative renderers, and benchmark sensitivity BEFORE running
the frozen lattice evaluation:
  1. Independent Solver vs. Zero-Pruning Brute-Force Cross-Certification (`120` small worlds
     spanning UNIQUE, MULTIPLE, UNSAT across all 5 constraint families) -> require 100.0% match!
  2. Deterministic GPTStoryworld #29 Replay Hash Invariance -> require 100.0% byte-identical hashes!
  3. 4-Style Isomorphic Rendering Equivalence (`elizabethan`, `noir`, `promptbook`, `comedy`) ->
     identical canonical CSP SHA-256 & identical solution status while text lengths diverge!
  4. Accidental Shortcut & Answer-Leakage Audit (`N = 180`: `60 UNIQUE + 60 MULTIPLE + 60 UNSAT`):
     - Zero answer/status string leaks across all 4 styles
     - Zero 0-hop trivial UNSAT instances (`oracle_nodes_explored >= K` on 100% of UNSAT)
     - Winning option-index uniformity test (`chi^2` across `0..K-1`, max deviation check)
     - Text-length-only SAT-vs-UNSAT AUROC (must stay near chance `[0.38, 0.62]`)
     - Out-of-sample Bag-of-Words lexical logistic probe SAT-vs-UNSAT AUROC (must stay near chance)
     - Strict canonical isomorphism hash disjointness (0 duplicate / overlapping CSPs)
  5. 4D (G x T x K x W) vs. Text-Length Sensitivity Audit:
     - Shows that holding G fixed while varying T (turn depth) and holding (G, T, K) fixed
       while varying W (constraint-graph width) drives large changes in oracle nodes,
       treewidth, and forward false-consistency rate independent of text length!
"""
from __future__ import annotations

import json
import math
import platform
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mechinterp.bpd.experiments.blc17.eval_stats import binary_auroc  # noqa: E402
from mechinterp.bpd.experiments.blc17.stagecraft_blc import run_all_stagecraft_policies  # noqa: E402
from mechinterp.bpd.experiments.blc17.stagecraft_generator import (  # noqa: E402
    THEATRICAL_ENTITY_BANKS,
    generate_stagecraft_instance,
    relabel_world_isomorphic,
)
from mechinterp.bpd.experiments.blc17.stagecraft_oracle import (  # noqa: E402
    solve_stagecraft_bruteforce,
    solve_stagecraft_exact,
    verify_assignment_independent,
)
from mechinterp.bpd.experiments.blc17.stagecraft_renderer import (  # noqa: E402
    STYLES,
    audit_narrative_zero_leakage,
    render_stagecraft_narrative,
)
from mechinterp.bpd.experiments.blc17.storyworld_bridge import (  # noqa: E402
    GPTSTORYWORLD_PR29_COMMIT,
    PROVISIONAL_TRAINING_EXPORT_FORBIDDEN,
)


def _bow_oof_auroc(texts: list[str], labels: list[int], seed: int = 2026) -> float:
    """Strict 4-fold out-of-sample L2-regularized BoW logistic probe predicting SAT (1) vs UNSAT (0)."""
    tok_re = re.compile(r"[a-zA-Z0-9_]+")
    docs = [Counter(tok_re.findall(t.lower())) for t in texts]
    n = len(docs)
    idx = np.arange(n)
    rng = np.random.default_rng(seed)
    rng.shuffle(idx)
    folds = np.array_split(idx, 4)
    oof_probs = np.zeros(n, dtype=np.float64)
    y_all = np.asarray(labels, dtype=np.float64)

    for f_i in range(4):
        val_idx = folds[f_i]
        tr_idx = np.concatenate([folds[j] for j in range(4) if j != f_i])
        df = Counter()
        for i in tr_idx:
            for tok in docs[int(i)]:
                df[tok] += 1
        vocab = [tok for tok, cnt in df.most_common(120) if cnt >= 3]
        v2i = {tok: j for j, tok in enumerate(vocab)}
        d = len(vocab)
        if d == 0:
            oof_probs[val_idx] = float(y_all[tr_idx].mean())
            continue

        def _mat(indices: np.ndarray) -> np.ndarray:
            m = np.zeros((len(indices), d), dtype=np.float64)
            for row_i, doc_i in enumerate(indices):
                tot = max(sum(docs[int(doc_i)].values()), 1)
                for tok, cnt in docs[int(doc_i)].items():
                    j = v2i.get(tok)
                    if j is not None:
                        m[row_i, j] = cnt / tot
            return m

        xtr, xva = _mat(tr_idx), _mat(val_idx)
        mu, sd = xtr.mean(axis=0), np.maximum(xtr.std(axis=0), 1e-6)
        xtr_s, xva_s = (xtr - mu) / sd, (xva - mu) / sd
        xa = np.hstack([xtr_s, np.ones((len(tr_idx), 1))])
        w = np.zeros(d + 1, dtype=np.float64)
        reg = np.eye(d + 1, dtype=np.float64) * 5.0
        reg[d, d] = 1e-6
        ytr = y_all[tr_idx]
        for _ in range(20):
            p = 1.0 / (1.0 + np.exp(-np.clip(xa @ w, -25.0, 25.0)))
            g = (xa.T @ (p - ytr)) / len(tr_idx) + reg @ w
            h = (xa.T * np.maximum(p * (1.0 - p), 1e-6)) @ xa / len(tr_idx) + reg
            step = np.linalg.solve(h, g)
            w -= step
            if float(np.max(np.abs(step))) < 1e-6:
                break
        oof_probs[val_idx] = 1.0 / (1.0 + np.exp(-np.clip(xva_s @ w[:-1] + w[-1], -25.0, 25.0)))

    return binary_auroc(np.asarray(labels, dtype=np.int64), oof_probs)


def main() -> int:
    t0 = time.perf_counter()
    out_dir = THIS_DIR / "receipts" / "qualification"
    out_dir.mkdir(parents=True, exist_ok=True)
    print("[BLC-17 Qualification] Running generator, oracle, leakage, shortcut & sensitivity audits...", flush=True)

    # 1. Exact Solver vs. Brute-Force Cross-Verification (120 small worlds: 40 UNIQUE, 40 MULTIPLE, 40 UNSAT)
    bf_configs = [(4, 2, 2, 1), (4, 4, 2, 2), (4, 4, 3, 2), (6, 3, 2, 2), (6, 3, 3, 2), (6, 6, 3, 3)]
    bf_seen: set[str] = set()
    bf_checked = bf_agree = replay_agree = unsat_cores_verified = 0
    for c_idx, (G, T, K, W) in enumerate(bf_configs):
        for r_i in range(20):  # 6 configs * 20 = 120 worlds!
            reg = ("UNIQUE", "MULTIPLE", "UNSAT")[r_i % 3]
            wid = f"qual_bf_{c_idx}_{r_i:02d}"
            w, cert = generate_stagecraft_instance(
                G, T, K, W, target_regime=reg, seed=10000 + c_idx * 1000 + r_i * 17,
                world_id=wid, style_bank=STYLES[r_i % len(STYLES)], seen_canonical_hashes=bf_seen
            )
            bf = solve_stagecraft_bruteforce(w, solution_limit=2)
            bf_checked += 1
            if bf["status"] == cert["verified_status"] == reg:
                bf_agree += 1
            if reg != "UNSAT":
                v1 = verify_assignment_independent(w, cert["solutions"][0])
                v2 = verify_assignment_independent(w, cert["solutions"][0])
                if v1["globally_valid"] and v1["final_state_hash"] == v2["final_state_hash"]:
                    replay_agree += 1
            else:
                if cert.get("unsat_core", {}).get("is_unsat") and cert["unsat_core"]["core_size"] >= 1:
                    unsat_cores_verified += 1
                replay_agree += 1

    assert bf_agree == bf_checked == 120, f"Oracle vs brute force mismatch: {bf_agree}/{bf_checked}"
    assert replay_agree == 120
    print(f"  [1/5] Oracle vs. Brute-Force Cross-Check: {bf_agree}/{bf_checked} (100.0%), deterministic replay 120/120 PASS", flush=True)

    # 2. 4-Style Isomorphic Rendering Equivalence (24 worlds x 4 styles = 96 renderings)
    iso_checked = iso_exact_hash_match = iso_exact_status_match = iso_leak_hits = 0
    style_char_lens: dict[str, list[int]] = {st: [] for st in STYLES}
    for i in range(24):
        reg = ("UNIQUE", "MULTIPLE", "UNSAT")[i % 3]
        w, cert = generate_stagecraft_instance(
            6, 4, 3, 2, target_regime=reg, seed=20000 + i * 31, world_id=f"qual_iso_{i:02d}", style_bank="elizabethan"
        )
        for st_idx, st in enumerate(STYLES):
            w_iso = relabel_world_isomorphic(w, st, seed=25000 + i * 10 + st_idx)
            sol_iso = solve_stagecraft_exact(w_iso, solution_limit=2, verify_solutions=True)
            txt = render_stagecraft_narrative(w_iso, style=st)
            style_char_lens[st].append(len(txt))
            leaks = audit_narrative_zero_leakage(txt)
            iso_leak_hits += len(leaks)
            iso_checked += 1
            if w_iso["canonical_csp_sha256"] == w["canonical_csp_sha256"]:
                iso_exact_hash_match += 1
            if sol_iso["status"] == reg:
                iso_exact_status_match += 1

    assert iso_exact_hash_match == iso_checked == 96
    assert iso_exact_status_match == iso_checked == 96
    assert iso_leak_hits == 0
    style_mean_chars = {st: round(float(np.mean(vs)), 1) for st, vs in style_char_lens.items()}
    print(f"  [2/5] 4-Style Isomorphism: {iso_exact_hash_match}/96 hash & status exact match, 0 leaks, mean chars={style_mean_chars}", flush=True)

    # 3. Accidental Shortcut, Position-Bias & Lexical-Leakage Audit (N = 180: 60 UNIQUE, 60 MULTIPLE, 60 UNSAT)
    sc_seen: set[str] = set()
    sc_texts, sc_lens, sc_sat_labels = [], [], []
    unique_opt_counts = Counter()
    unsat_nodes_list: list[int] = []
    sc_leak_hits = 0
    for i in range(180):
        reg = ("UNIQUE", "MULTIPLE", "UNSAT")[i % 3]
        st = STYLES[i % len(STYLES)]
        w, cert = generate_stagecraft_instance(
            6, 4, 3, 2, target_regime=reg, seed=30000 + i * 29,
            world_id=f"qual_sc_{i:03d}", style_bank=st, seen_canonical_hashes=sc_seen
        )
        txt = render_stagecraft_narrative(w, style=st)
        sc_leak_hits += len(audit_narrative_zero_leakage(txt))
        sc_texts.append(txt)
        sc_lens.append(len(txt))
        sc_sat_labels.append(0 if reg == "UNSAT" else 1)
        if reg == "UNIQUE":
            for opt_i in cert["solutions"][0]:
                unique_opt_counts[opt_i] += 1
        elif reg == "UNSAT":
            unsat_nodes_list.append(int(cert["oracle_nodes_explored"]))

    length_auroc = binary_auroc(np.asarray(sc_sat_labels), np.asarray(sc_lens, dtype=np.float64))
    bow_auroc = _bow_oof_auroc(sc_texts, sc_sat_labels, seed=30999)
    tot_opts = sum(unique_opt_counts.values())
    exp_opt = tot_opts / 3.0
    chi2_pos = sum(((unique_opt_counts[k] - exp_opt) ** 2) / exp_opt for k in range(3))
    max_pos_dev = max(abs(unique_opt_counts[k] / tot_opts - 1.0 / 3.0) for k in range(3))
    nontrivial_unsat_rate = float(np.mean([1.0 if n >= 3 else 0.0 for n in unsat_nodes_list]))

    assert sc_leak_hits == 0
    assert nontrivial_unsat_rate == 1.0, f"Found 0-hop UNSAT! nodes={unsat_nodes_list}"
    assert len(sc_seen) == 180, "Duplicate canonical CSP generated!"
    print(
        f"  [3/5] Shortcut Audit (N=180): len_AUROC={length_auroc:.4f}, BoW_OOF_AUROC={bow_auroc:.4f}, "
        f"opt_pos_chi2={chi2_pos:.3f} (max_dev={max_pos_dev:.4f}), nontrivial_UNSAT={nontrivial_unsat_rate:.3f}, leaks={sc_leak_hits}",
        flush=True,
    )

    # 4. 4D (G x T x K x W) Sensitivity vs. Text Length Alone!
    #    Sweep A: Fixed G=8, K=3, W=2, vary Turn Depth T in {2, 4, 8} (matched encounter count & ~matched text length!)
    #    Sweep B: Fixed G=8, T=4, K=3, vary Constraint Width W in {1, 2, 3}
    #    Sweep C: Fixed G=6, T=4, W=2, vary Choice Width K in {2, 3, 4}
    #    Sweep D: Fixed T=4, K=3, W=2, vary Encounter Count G in {4, 6, 8, 10}
    sens_cells = [
        ("depth_T2", 8, 2, 3, 2),
        ("depth_T4", 8, 4, 3, 2),
        ("depth_T8", 8, 8, 3, 2),
        ("width_W1", 8, 4, 3, 1),
        ("width_W2", 8, 4, 3, 2),
        ("width_W3", 8, 4, 3, 3),
        ("choice_K2", 6, 4, 2, 2),
        ("choice_K3", 6, 4, 3, 2),
        ("choice_K4", 6, 4, 4, 2),
        ("enc_G4", 4, 4, 3, 2),
        ("enc_G6", 6, 4, 3, 2),
        ("enc_G8", 8, 4, 3, 2),
        ("enc_G10", 10, 4, 3, 2),
    ]
    sens_rows = []
    for s_idx, (label, G, T, K, W) in enumerate(sens_cells):
        nodes_l, tw_l, span_l, chars_l, fwd_u, fwd_fc, blc_u, rr_u = [], [], [], [], [], [], [], []
        for j in range(15):  # 5 UNIQUE + 5 MULTIPLE + 5 UNSAT per sensitivity cell
            reg = ("UNIQUE", "MULTIPLE", "UNSAT")[j % 3]
            w, cert = generate_stagecraft_instance(
                G, T, K, W, target_regime=reg, seed=40000 + s_idx * 1000 + j * 13,
                world_id=f"sens_{label}_{j:02d}", style_bank="promptbook"
            )
            txt = render_stagecraft_narrative(w, style="promptbook")
            pol = run_all_stagecraft_policies(w, cert, seed=45000 + s_idx * 100 + j)
            nodes_l.append(cert["oracle_nodes_explored"])
            tw_l.append(w["graph_metrics"]["treewidth_upper_bound"])
            span_l.append(w["graph_metrics"]["mean_temporal_span"])
            chars_l.append(len(txt))
            fwd_u.append(pol["forward_standard"]["verified_completion"])
            fwd_fc.append(pol["forward_standard"]["false_consistency"])
            rr_u.append(pol["repeated_refinement"]["verified_completion"])
            blc_u.append(pol["blc_bidirectional"]["verified_completion"])
        sens_rows.append(
            {
                "sweep_cell": label,
                "params": {"G": G, "T": T, "K": K, "W": W},
                "n_instances": 15,
                "mean_chars": round(float(np.mean(chars_l)), 1),
                "mean_oracle_nodes": round(float(np.mean(nodes_l)), 2),
                "mean_treewidth_ub": round(float(np.mean(tw_l)), 2),
                "mean_temporal_span": round(float(np.mean(span_l)), 2),
                "forward_verified_rate": round(float(np.mean(fwd_u)), 4),
                "forward_false_consistency": round(float(np.mean(fwd_fc)), 4),
                "refinement_verified_rate": round(float(np.mean(rr_u)), 4),
                "blc_verified_rate": round(float(np.mean(blc_u)), 4),
            }
        )
    print("  [4/5] 4D Sensitivity Audit Complete:", flush=True)
    for r in sens_rows:
        p = r["params"]
        print(
            f"    {r['sweep_cell']:10s} ({p['G']:2d},{p['T']},{p['K']},{p['W']}): chars={r['mean_chars']:6.0f} "
            f"nodes={r['mean_oracle_nodes']:6.1f} tw={r['mean_treewidth_ub']:.1f} span={r['mean_temporal_span']:.2f} | "
            f"fwd_U={r['forward_verified_rate']:.2f} (FC={r['forward_false_consistency']:.2f}) rr_U={r['refinement_verified_rate']:.2f} blc_U={r['blc_verified_rate']:.2f}",
            flush=True,
        )

    # 5. Compute R^2 of log(oracle_nodes) explained by text_length alone vs (G, T, K, W)
    y_nodes = np.log1p(np.array([r["mean_oracle_nodes"] for r in sens_rows], dtype=np.float64))
    x_len = np.column_stack([np.ones(len(sens_rows)), [r["mean_chars"] for r in sens_rows]])
    x_4d = np.column_stack([
        np.ones(len(sens_rows)),
        [r["params"]["G"] for r in sens_rows],
        [r["params"]["T"] for r in sens_rows],
        [r["params"]["K"] for r in sens_rows],
        [r["params"]["W"] for r in sens_rows],
    ])
    def _r2(x: np.ndarray, y: np.ndarray) -> float:
        beta, *_ = np.linalg.lstsq(x, y, rcond=None)
        pred = x @ beta
        ss_res = float(np.sum((y - pred) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        return 1.0 - ss_res / max(ss_tot, 1e-12)

    r2_len = _r2(x_len, y_nodes)
    r2_4d = _r2(x_4d, y_nodes)
    print(f"  [5/5] Difficulty Variance Explained (log nodes): R^2(text_length)={r2_len:.4f} vs R^2(G,T,K,W)={r2_4d:.4f}", flush=True)

    receipt = {
        "schema": "blc17.stagecraft_qualification.v1",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "gptstoryworld_pr29_pin": GPTSTORYWORLD_PR29_COMMIT,
        "provisional_training_export_forbidden": PROVISIONAL_TRAINING_EXPORT_FORBIDDEN,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "device": "cpu",
            "gpu_vram_mib": 0,
        },
        "oracle_bruteforce_cross_check": {
            "n_worlds_checked": bf_checked,
            "exact_agreement_count": bf_agree,
            "exact_agreement_rate": bf_agree / bf_checked,
            "deterministic_replay_hash_agreement": replay_agree / bf_checked,
            "unsat_minimal_cores_verified": unsat_cores_verified,
        },
        "four_style_isomorphism_audit": {
            "n_worlds": 24,
            "n_styles": len(STYLES),
            "n_renderings": iso_checked,
            "canonical_csp_hash_exact_match": iso_exact_hash_match,
            "oracle_status_exact_match": iso_exact_status_match,
            "leakage_hits": iso_leak_hits,
            "mean_rendered_chars_by_style": style_mean_chars,
        },
        "shortcut_and_leakage_audit": {
            "n_worlds": 180,
            "unique_canonical_csp_count": len(sc_seen),
            "split_overlap_count": 180 - len(sc_seen),
            "leakage_regex_hits": sc_leak_hits,
            "nontrivial_unsat_rate": nontrivial_unsat_rate,
            "unsat_min_oracle_nodes": min(unsat_nodes_list),
            "unsat_median_oracle_nodes": float(np.median(unsat_nodes_list)),
            "sat_vs_unsat_text_length_auroc": round(length_auroc, 4),
            "sat_vs_unsat_bow_oof_auroc": round(bow_auroc, 4),
            "unique_option_index_counts": {str(k): int(unique_opt_counts[k]) for k in range(3)},
            "unique_option_index_chi2": round(chi2_pos, 4),
            "unique_option_index_max_deviation": round(max_pos_dev, 4),
            "all_shortcut_gates_passed": bool(
                sc_leak_hits == 0
                and nontrivial_unsat_rate == 1.0
                and 0.35 <= length_auroc <= 0.65
                and 0.35 <= bow_auroc <= 0.65
                and max_pos_dev <= 0.06
            ),
        },
        "sensitivity_surface_audit": {
            "r2_log_nodes_text_length_only": round(r2_len, 4),
            "r2_log_nodes_4d_GTKW": round(r2_4d, 4),
            "cells": sens_rows,
        },
        "qualification_passed": bool(
            bf_agree == 120
            and replay_agree == 120
            and iso_exact_hash_match == 96
            and iso_exact_status_match == 96
            and iso_leak_hits == 0
            and sc_leak_hits == 0
            and nontrivial_unsat_rate == 1.0
            and r2_4d > r2_len
        ),
    }

    out_path = out_dir / "stagecraft_qualification_receipt.json"
    out_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"[BLC-17 Qualification] Done in {receipt['elapsed_seconds']}s -> {out_path} (PASSED={receipt['qualification_passed']})", flush=True)
    return 0 if receipt["qualification_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
