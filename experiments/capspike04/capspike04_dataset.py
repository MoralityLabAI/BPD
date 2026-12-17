"""CAPSPIKE-04 shared fresh-salt dataset builder, candidate-table codec, and compact analytical controls.

Strict rules enforced:
- Uses fresh evaluator-owned CAPSPIKE-04 development salts (all CAPSPIKE-03 worlds treated as exposed).
- Never accesses sealed confirmation splits (`confirmation_authorized = False`).
- Builds `coda.candidate_packet` strictly from support + calibration statistics (`<=64` candidates).
- Provides both full-catalog analytical ceiling (`v2_greedy_compositional`) and equal-information
  candidate-table-restricted analytical baselines (`table_ridge`, `compact_analytical_smart`)
  using ONLY support + calibration evidence (zero query peeking).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any

import numpy as np

CAPSPIKE03_DIR = Path(__file__).resolve().parents[1] / "capspike03"
if str(CAPSPIKE03_DIR) not in sys.path:
    sys.path.insert(0, str(CAPSPIKE03_DIR))

import gym
import gym_v2
from phase1_baseline import evaluate_direct_classical, parse_strict_program, summarize_arm
import coda

# Brand-new evaluator-owned CAPSPIKE-04 development salts (disjoint from all CAPSPIKE-03 salts)
CAPSPIKE04_TRAIN_SALT = "capspike04-dev-train-20261211-fresh"
CAPSPIKE04_EVAL_SALT = "capspike04-dev-eval-20261211-fresh"
CAPSPIKE04_MECH_SALT = "capspike04-dev-mech-20261211-fresh"
CAPSPIKE04_STREAM_SALT = "capspike04-dev-stream-20261211-fresh"

FAMILIES_ORDER = ("invariants", "lin_mod", "prod_mod", "quad_lin_mod", "cond_lin_mod")
OP_LIST = ("freq", "lin_mod", "prod_mod", "quad_lin_mod", "cond_lin_mod", "col_stat", "pair_hist_inv")


def scan_candidate_table(public: dict[str, Any], top_k: int = 6) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Run bounded support+calibration candidate scan and return (raw_table, coda_packet, meta)."""
    t0 = time.perf_counter_ns()
    tools = gym_v2.BoundedDiscoveryToolsV2(public, max_calls=8)
    families: dict[str, list[dict[str, Any]]] = {}
    for fam in FAMILIES_ORDER:
        res = tools.call("scan_family", {"family": fam, "top_k": top_k})
        families[fam] = res.get("top", [])
    raw_table = {
        "p": tools.p,
        "rows": tools.rows,
        "k_support": int(public["support"][0]["task"]["k"]),
        "families": families,
    }
    packet = coda.candidate_packet(raw_table, gym_v2.parse_program_v2)
    scan_ns = time.perf_counter_ns() - t0
    meta = {
        "scan_ns": int(scan_ns),
        "candidates_evaluated": int(tools.candidates_evaluated),
        "candidate_count": len(packet["candidates"]),
        "table_sha256": packet["table_sha256"],
    }
    return raw_table, packet, meta


def _eval_packet_features_on_tasks(
    packet: dict[str, Any],
    tasks: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    """Compute [N_cols, M_cands] feature matrix + binary labels across a list of labeled tasks."""
    p = int(packet["p"])
    cands = packet["candidates"]
    m = len(cands)
    Xs, ys, per_task = [], [], []
    for ex in tasks:
        C = np.asarray(ex["task"]["C"], dtype=np.int64)
        b = np.asarray(ex["task"]["b"], dtype=np.int64)
        n = C.shape[1]
        y_bool = gym.labels(ex["mask"])
        y = y_bool.astype(np.float64)
        F = np.zeros((n, m), dtype=np.float64)
        for ci, row in enumerate(cands):
            f = row["feature"]
            key = (f["op"], tuple(f["rows"]), tuple(f["coeffs"]), int(f["value"]))
            F[:, ci] = gym_v2.eval_feature_v2(C, b, p, key)
        Xs.append(F)
        ys.append(y)
        per_task.append((F, y_bool))
    return np.vstack(Xs), np.concatenate(ys), per_task


def _mean_cal_auroc(per_task: list[tuple[np.ndarray, np.ndarray]], weights: np.ndarray) -> float:
    aucs = []
    for F, y_bool in per_task:
        s = F @ weights
        aucs.append(gym.auc(s, y_bool))
    return float(statistics.mean(aucs)) if aucs else 0.5


def fit_table_restricted_analytical(
    public: dict[str, Any],
    packet: dict[str, Any],
    *,
    width_grid: tuple[int, ...] = (0, 1, 2, 3, 4, 6, 8, 12),
    qmax: int = 8,
    min_cal_auc: float = 0.58,
) -> dict[str, Any]:
    """Strongest analytical baseline restricted strictly to `packet['candidates']` (support+cal ONLY).

    Returns:
      - `table_ridge_full`: full-precision ridge fit over `packet` (Arm A)
      - `compact_json`: width-pruned integer-quantized program `[-qmax, qmax]` chosen by cal AUROC
        with sparsity tie-breaking (Arm B)
      - `compact_ids`: `[[id, q], ...]` exact coda encoding of `compact_json` (Arm D1)
      - `cal_auc_full`, `cal_auc_compact`, `fit_ns`
    """
    t0 = time.perf_counter_ns()
    p = int(packet["p"])
    cands = packet["candidates"]
    m = len(cands)
    if m == 0:
        empty = {"terms": []}
        return {
            "table_ridge_full": empty,
            "compact_json": empty,
            "compact_ids": [],
            "cal_auc_full": 0.5,
            "cal_auc_compact": 0.5,
            "fit_ns": int(time.perf_counter_ns() - t0),
        }

    X_sup, y_sup, _ = _eval_packet_features_on_tasks(packet, public["support"])
    X_cal, y_cal, cal_tasks = _eval_packet_features_on_tasks(packet, public["calibration"])

    # Standardize using support statistics only
    mu = X_sup.mean(axis=0, keepdims=True)
    sd = X_sup.std(axis=0, keepdims=True) + 1e-4
    Z_sup = (X_sup - mu) / sd
    yc = y_sup - y_sup.mean()

    # Keep candidates that pass basic support+calibration sign consistency
    good_idx = []
    for ci, row in enumerate(cands):
        sg, cg, ca = row["stats"]
        if ca >= 0.53 and (sg * cg >= 0 or ca >= 0.62):
            good_idx.append(ci)
    if not good_idx:
        good_idx = list(range(m))

    # Fit ridge regression over support features (and tune lambda on calibration AUROC)
    best_full_w = np.zeros(m, dtype=np.float64)
    best_full_auc = 0.5
    for lam in (1.0, 5.0, 20.0, 60.0):
        Zs = Z_sup[:, good_idx]
        A = Zs.T @ Zs + lam * np.eye(len(good_idx))
        b = Zs.T @ yc
        w_sub = np.linalg.solve(A, b)
        w_full = np.zeros(m, dtype=np.float64)
        w_full[good_idx] = w_sub / sd[0, good_idx]
        auc = _mean_cal_auroc(cal_tasks, w_full)
        if auc > best_full_auc + 1e-6:
            best_full_auc = auc
            best_full_w = w_full

    # Also evaluate single-best candidate directly (beats noisy ridge on 1-term sparse worlds!)
    for ci in range(m):
        sg, cg, ca = cands[ci]["stats"]
        w1 = np.zeros(m, dtype=np.float64)
        w1[ci] = 1.0 if cg >= 0 else -1.0
        auc1 = _mean_cal_auroc(cal_tasks, w1)
        if auc1 > best_full_auc + 1e-6:
            best_full_auc = auc1
            best_full_w = w1

    # Helper to construct a validated program from dense weights with AST cap <= 36
    def _weights_to_program(w_vec: np.ndarray, max_terms: int = 12) -> dict[str, Any]:
        order = sorted(range(m), key=lambda i: (-abs(float(w_vec[i])), i))
        terms = []
        ast_nodes = 0
        max_abs = max((abs(float(w_vec[i])) for i in order[:max_terms]), default=0.0)
        scale = (8.0 / max_abs) if max_abs > 1e-9 else 1.0
        for i in order:
            if len(terms) >= max_terms:
                break
            val = float(w_vec[i]) * scale
            if abs(val) < 1e-4:
                continue
            val = max(-16.0, min(16.0, round(val, 4)))
            if val == 0.0:
                continue
            f = cands[i]["feature"]
            cand_term = dict(f, weight=val)
            nodes = gym_v2._term_node_cost(f["op"], f["rows"])
            if ast_nodes + nodes > gym_v2.MAX_AST_NODES:
                continue
            terms.append(cand_term)
            ast_nodes += nodes
        prog = {"terms": terms}
        gym_v2.parse_program_v2(prog, p)
        return prog

    # Full table-restricted analytical program (Arm A): width chosen from {0,1,2,4,8,12} by cal AUROC
    best_A_prog = {"terms": []}
    best_A_auc = 0.5
    best_A_score = -1.0
    for width in width_grid:
        if width == 0:
            auc = 0.5
            prog = {"terms": []}
            sc = 0.5
        else:
            prog = _weights_to_program(best_full_w, max_terms=width)
            w_tmp = np.zeros(m, dtype=np.float64)
            id_map = {coda.canonical(c["feature"]): c["id"] for c in cands}
            for t in prog["terms"]:
                w_tmp[id_map[coda.canonical(coda.feature(t))]] = float(t["weight"])
            auc = _mean_cal_auroc(cal_tasks, w_tmp)
            # Small complexity tie-break favors cleaner models when cal AUROC ties
            sc = auc - 0.004 * len(prog["terms"])
        if sc > best_A_score + 1e-9:
            best_A_score = sc
            best_A_auc = auc
            best_A_prog = prog

    if best_A_auc < min_cal_auc:
        best_A_prog = {"terms": []}
        best_A_auc = 0.5

    # Compact analytical program (Arm B & Arm D1): greedy forward selection + integer quantization [-qmax, qmax]
    # explicitly optimizing sparse calibration AUROC over widths {0, 1, 2, 3, 4} (always inside AST cap & short tokens!)
    best_B_ids: list[list[int]] = []
    best_B_prog: dict[str, Any] = {"terms": []}
    best_B_auc = 0.5
    best_B_obj = 0.5

    # Candidate 1: direct coda.compact_analytical on best_A_prog across widths {1, 2, 3, 4, 6}
    for w_cap in (1, 2, 3, 4, 6):
        if not best_A_prog["terms"]:
            continue
        try:
            qprog = coda.compact_analytical(best_A_prog, p, gym_v2.parse_program_v2, width=w_cap, qmax=qmax)
            qids = coda.encode_ids(packet, qprog, gym_v2.parse_program_v2)
        except ValueError:
            continue
        w_tmp = np.zeros(m, dtype=np.float64)
        for cid, qw in qids:
            w_tmp[cid] = float(qw)
        auc = _mean_cal_auroc(cal_tasks, w_tmp)
        obj = auc - 0.012 * len(qids)
        if obj > best_B_obj + 1e-9:
            best_B_obj = obj
            best_B_auc = auc
            best_B_prog = qprog
            best_B_ids = qids

    # Candidate 2: greedy forward selection up to 4 integer-weighted candidates directly on support+cal
    # (captures complementary mechanisms cleanly without ridge bloat!)
    sel_ids: list[int] = []
    sel_ws: list[int] = []
    cur_score_vec = np.zeros(m, dtype=np.float64)
    cur_ast = 0
    for step in range(4):
        best_step_obj = -1e9
        best_step_choice = None
        for ci in range(m):
            if ci in sel_ids:
                continue
            nodes = gym_v2._term_node_cost(cands[ci]["feature"]["op"], cands[ci]["feature"]["rows"])
            if cur_ast + nodes > gym_v2.MAX_AST_NODES:
                continue
            sg, cg, _ = cands[ci]["stats"]
            sgn_opts = [1, -1] if abs(cg) < 0.05 else ([1] if cg >= 0 else [-1])
            for sgn in sgn_opts:
                for mag in (1, 2, 4, 8):
                    qv = sgn * mag
                    if abs(qv) > qmax:
                        continue
                    w_try = cur_score_vec.copy()
                    w_try[ci] = float(qv)
                    auc = _mean_cal_auroc(cal_tasks, w_try)
                    # Regularize towards sparse small integer weights
                    obj = auc - 0.012 * (len(sel_ids) + 1) - 0.0005 * abs(qv)
                    if obj > best_step_obj + 1e-9:
                        best_step_obj = obj
                        best_step_choice = (ci, qv, auc, nodes)
        if best_step_choice is None:
            break
        ci, qv, auc, nodes = best_step_choice
        if auc <= best_B_auc + 0.012 and len(sel_ids) >= 1:
            break
        sel_ids.append(ci)
        sel_ws.append(qv)
        cur_score_vec[ci] = float(qv)
        cur_ast += nodes
        pair_list = [[i, q] for i, q in zip(sel_ids, sel_ws, strict=True)]
        try:
            qprog = coda.compile_ids(packet, pair_list, packet["table_sha256"], gym_v2.parse_program_v2)
        except ValueError:
            break
        obj = auc - 0.012 * len(pair_list)
        if obj > best_B_obj + 1e-9:
            best_B_obj = obj
            best_B_auc = auc
            best_B_prog = qprog
            best_B_ids = pair_list

    if best_B_auc < min_cal_auc:
        best_B_ids = []
        best_B_prog = {"terms": []}
        best_B_auc = 0.5

    return {
        "table_ridge_full": best_A_prog,
        "compact_json": best_B_prog,
        "compact_ids": best_B_ids,
        "cal_auc_full": round(best_A_auc, 4),
        "cal_auc_compact": round(best_B_auc, 4),
        "fit_ns": int(time.perf_counter_ns() - t0),
    }


def build_coda_id_prompt(packet: dict[str, Any], k_support: int) -> str:
    """Compact candidate-ID prompt for Arm D1/D2 language models & Inkling."""
    p = int(packet["p"])
    lines = [
        "Select a minimal subset of candidate features from the table below to synthesize a scoring program.",
        f"World: p={p}, rows=12, support_k={k_support}, candidates={len(packet['candidates'])}.",
        "Rules:",
        "- Return ONLY a JSON array of [id, weight] integer pairs, e.g. [[3,4],[11,-2]] or [] to abstain.",
        "- Up to 12 unique candidate IDs, signed nonzero integer weights in [-8,8], total AST nodes <=36.",
        "- Reject support-only distractors where cal_gap <= 0 or cal_auc < 0.56.",
        "- Prefer sparse 1-4 term combinations with high cal_auc; return [] if no signal.",
        "Candidates (id | op | rows | coeffs | val | sup_gap | cal_gap | cal_auc):",
    ]
    for c in packet["candidates"]:
        f = c["feature"]
        sg, cg, ca = c["stats"]
        lines.append(
            f"  {c['id']:2d} | {f['op']} | r={f['rows']} | c={f['coeffs']} | v={f['value']} "
            f"| sg={sg:+.3f} cg={cg:+.3f} auc={ca:.3f}"
        )
    lines.append("Return ONLY the JSON array of [id, weight] pairs:")
    return "\n".join(lines)


def build_coda_json_prompt(packet: dict[str, Any], k_support: int) -> str:
    """Equal-information full-JSON prompt constructed from the EXACT SAME `candidate_packet`."""
    p = int(packet["p"])
    lines = [
        "Synthesize a minimal, verified `capspike03-dsl-v2` JSON scoring program from the support+calibration candidate table below.",
        f"World: p={p}, rows=12, support_k={k_support}, candidates={len(packet['candidates'])}.",
        "Rules:",
        "- Return ONLY JSON: {\"terms\": [{\"op\":...,\"rows\":[...],\"coeffs\":[...],\"value\":int,\"weight\":float}, ...]}",
        "- 0..12 terms, <=36 AST nodes, finite weights in [-16,16], no duplicate terms.",
        "- Reject support-only distractors where cal_gap <= 0 or cal_auc < 0.56.",
        "- Prefer sparse 1-4 term combinations with high cal_auc; return {\"terms\":[]} to abstain.",
        "Candidates (op | rows | coeffs | val | sup_gap | cal_gap | cal_auc):",
    ]
    for c in packet["candidates"]:
        f = c["feature"]
        sg, cg, ca = c["stats"]
        lines.append(
            f"  op={f['op']} rows={f['rows']} coeffs={f['coeffs']} val={f['value']} "
            f"sup_gap={sg:+.3f} cal_gap={cg:+.3f} cal_auc={ca:.3f}"
        )
    lines.append("Return ONLY the JSON object:")
    return "\n".join(lines)


def parse_strict_id_selection(
    raw_text: str,
    packet: dict[str, Any],
    *,
    completed: bool = True,
    max_chars: int = 8192,
) -> dict[str, Any]:
    """Strict parser for `[[id, q], ...]` selections compiling through `coda.compile_ids`."""
    if not completed:
        return {
            "valid": False,
            "category": "truncated",
            "error": "output_truncated",
            "selection": [],
            "program": {"terms": []},
            "intentional_abstain": False,
        }
    text = (raw_text or "").strip()
    if not text or len(text) > max_chars:
        return {
            "valid": False,
            "category": "empty_or_oversize",
            "error": "empty_or_oversize",
            "selection": [],
            "program": {"terms": []},
            "intentional_abstain": False,
        }
    # Strip markdown fences if present, or slice outermost [...]
    cat = "valid_raw_ids"
    cand_str = text
    if text.startswith("```"):
        lines = [ln for ln in text.splitlines() if not ln.strip().startswith("```")]
        cand_str = "\n".join(lines).strip()
        cat = "valid_fenced_ids"
    try:
        sel = json.loads(cand_str)
    except Exception:
        s0, s1 = text.find("["), text.rfind("]")
        if s0 >= 0 and s1 > s0:
            try:
                sel = json.loads(text[s0 : s1 + 1])
                cat = "valid_bracket_slice"
            except Exception as exc:
                return {
                    "valid": False,
                    "category": "json_parse_error",
                    "error": str(exc)[:120],
                    "selection": [],
                    "program": {"terms": []},
                    "intentional_abstain": False,
                }
        else:
            return {
                "valid": False,
                "category": "json_parse_error",
                "error": "no_json_array",
                "selection": [],
                "program": {"terms": []},
                "intentional_abstain": False,
            }
    try:
        prog = coda.compile_ids(packet, sel, packet["table_sha256"], gym_v2.parse_program_v2)
    except Exception as exc:
        return {
            "valid": False,
            "category": "coda_compile_error",
            "error": str(exc)[:120],
            "selection": [],
            "program": {"terms": []},
            "intentional_abstain": False,
        }
    return {
        "valid": True,
        "category": cat,
        "error": None,
        "selection": sel,
        "program": prog,
        "intentional_abstain": (len(sel) == 0),
    }


def compute_candidate_correlations(
    packet: dict[str, Any],
    public: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `[M, M]` empirical candidate feature correlations strictly on support and calibration."""
    m = len(packet["candidates"])
    if m == 0:
        return np.zeros((0, 0), dtype=np.float32), np.zeros((0, 0), dtype=np.float32)

    def _corr(X: np.ndarray) -> np.ndarray:
        Xc = X - X.mean(axis=0, keepdims=True)
        sd = Xc.std(axis=0, keepdims=True)
        sd = np.where(sd < 1e-6, 1.0, sd)
        Z = Xc / sd
        C = (Z.T @ Z) / max(1, X.shape[0])
        np.fill_diagonal(C, 1.0)
        return np.clip(C, -1.0, 1.0).astype(np.float32)

    X_sup, _, _ = _eval_packet_features_on_tasks(packet, public["support"])
    X_cal, _, _ = _eval_packet_features_on_tasks(packet, public["calibration"])
    return _corr(X_sup), _corr(X_cal)


def extract_candidate_features_matrix(
    packet: dict[str, Any],
    k_support: int,
    sup_corr: np.ndarray | None = None,
    cal_corr: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic numerical feature matrix `[M, 24]` + pairwise edge tensor `[M, M, 4]` for Phase 2/3/5 codas.

    Built strictly from `packet` and support+calibration statistics (zero query peeking).
    """
    p = int(packet["p"])
    cands = packet["candidates"]
    m = len(cands)
    feats = np.zeros((m, 24), dtype=np.float32)
    edges = np.zeros((m, m, 4), dtype=np.float32)
    if m == 0:
        return feats, edges

    aucs = np.array([c["stats"][2] for c in cands], dtype=np.float32)
    cgs = np.array([abs(c["stats"][1]) for c in cands], dtype=np.float32)
    sgs = np.array([abs(c["stats"][0]) for c in cands], dtype=np.float32)
    max_auc = float(aucs.max()) if m else 0.5
    mean_auc = float(aucs.mean()) if m else 0.5
    auc_ranks = np.argsort(np.argsort(-aucs)).astype(np.float32) / max(1.0, float(m - 1))
    # Count of strong calibrated candidates in this world (helps global abstention vs multi-term decisions)
    n_strong = float(np.sum((aucs >= 0.60) & (cgs >= 0.05))) / max(1.0, float(m))
    top2_auc = float(np.sort(aucs)[-2]) if m >= 2 else max_auc

    row_sets = []
    for i, c in enumerate(cands):
        f = c["feature"]
        sg, cg, ca = [float(x) for x in c["stats"]]
        op = f["op"]
        rows = f.get("rows", [])
        coeffs = f.get("coeffs", [])
        row_sets.append(set(rows))

        # 0..5: raw & derived statistics
        feats[i, 0] = sg
        feats[i, 1] = cg
        feats[i, 2] = (ca - 0.5) * 2.0  # centered in [-1, 1]
        feats[i, 3] = abs(sg)
        feats[i, 4] = abs(cg)
        feats[i, 5] = 1.0 if (sg * cg > 0) else (-1.0 if (sg * cg < 0) else 0.0)
        # 6..12: relative world calibration context
        feats[i, 6] = ca - max_auc
        feats[i, 7] = ca - mean_auc
        feats[i, 8] = float(auc_ranks[i])
        feats[i, 9] = 1.0 if (ca >= 0.58 and sg * cg >= 0) else 0.0
        feats[i, 10] = (max_auc - 0.5) * 2.0
        feats[i, 11] = (top2_auc - 0.5) * 2.0
        feats[i, 12] = n_strong
        # 13..19: op one-hot (7 ops)
        if op in OP_LIST:
            feats[i, 13 + OP_LIST.index(op)] = 1.0
        # 20..23: structural & world metadata
        feats[i, 20] = len(rows) / 3.0
        feats[i, 21] = len(coeffs) / 4.0
        feats[i, 22] = (p - 5.0) / 2.0
        feats[i, 23] = (k_support / 12.0)

    for i in range(m):
        for j in range(m):
            if i == j:
                edges[i, j, 0] = 1.0
                edges[i, j, 1] = 1.0
            else:
                u = len(row_sets[i] | row_sets[j])
                inter = len(row_sets[i] & row_sets[j])
                edges[i, j, 0] = (inter / u) if u > 0 else 0.0
                edges[i, j, 1] = 1.0 if cands[i]["feature"]["op"] == cands[j]["feature"]["op"] else 0.0
            if sup_corr is not None:
                edges[i, j, 2] = float(sup_corr[i, j])
            if cal_corr is not None:
                edges[i, j, 3] = float(cal_corr[i, j])

    return feats, edges


def build_fresh_worlds_bundle(
    cache_path: Path,
    *,
    n_train_batches: int = 2,
    eval_per_split: int = 7,
    top_k: int = 6,
) -> dict[str, Any]:
    """Generate or load cached fresh CAPSPIKE-04 train (112) & eval (28) worlds + packets + analytical targets."""
    if cache_path.is_file():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    train_worlds = []
    for b in range(n_train_batches):
        salt = CAPSPIKE04_TRAIN_SALT if b == 0 else f"{CAPSPIKE04_TRAIN_SALT}|b{b}"
        train_worlds.extend(gym_v2.make_world_v2("train", i, salt=salt) for i in range(56))

    eval_splits = ("dev", "transfer_mod", "transfer_size", "transfer_joint")
    eval_worlds = [
        gym_v2.make_world_v2(sp, i, salt=CAPSPIKE04_EVAL_SALT)
        for sp in eval_splits
        for i in range(eval_per_split)
    ]

    def _process(w: dict[str, Any]) -> dict[str, Any]:
        pub = gym_v2.packet_v2(w)
        k_sup = int(pub["support"][0]["task"]["k"])
        raw_tbl, packet, scan_meta = scan_candidate_table(pub, top_k=top_k)
        ana = fit_table_restricted_analytical(pub, packet)
        # Also compute full-catalog ceiling (separate from table-restricted baseline per README!)
        full_cat_prog, full_cat_meta = gym_v2.discover_v2(pub, mode="greedy_compositional")
        # Check exact representability of full-catalog program in this candidate table (no silent dropping!)
        full_cat_representable = False
        full_cat_compact_ids = None
        try:
            q_full = coda.compact_analytical(full_cat_prog, int(packet["p"]), gym_v2.parse_program_v2, width=12, qmax=8)
            full_cat_compact_ids = coda.encode_ids(packet, q_full, gym_v2.parse_program_v2)
            full_cat_representable = True
        except ValueError:
            full_cat_representable = False

        return {
            "episode_id": w["episode_id"],
            "root": w["root"],
            "split": w["split"],
            "family": w["family"],
            "p": int(packet["p"]),
            "k_support": k_sup,
            "packet": packet,
            "scan_meta": scan_meta,
            "prompt_json": build_coda_json_prompt(packet, k_sup),
            "prompt_ids": build_coda_id_prompt(packet, k_sup),
            "arm_A_table_ridge_json": ana["table_ridge_full"],
            "arm_B_compact_json": ana["compact_json"],
            "arm_D1_compact_ids": ana["compact_ids"],
            "cal_auc_A": ana["cal_auc_full"],
            "cal_auc_B": ana["cal_auc_compact"],
            "ana_fit_ns": ana["fit_ns"],
            "full_catalog_prog": full_cat_prog,
            "full_catalog_disc_ns": int(full_cat_meta.get("discovery_ns", 0)),
            "full_catalog_representable": full_cat_representable,
            "full_catalog_compact_ids": full_cat_compact_ids,
            "world": w,
        }

    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
        tr_rows = list(pool.map(_process, train_worlds))
        ev_rows = list(pool.map(_process, eval_worlds))

    bundle = {
        "schema": "capspike04-fresh-bundle/v1",
        "train_salt_sha256": hashlib.sha256(CAPSPIKE04_TRAIN_SALT.encode()).hexdigest(),
        "eval_salt_sha256": hashlib.sha256(CAPSPIKE04_EVAL_SALT.encode()).hexdigest(),
        "confirmation_authorized": False,
        "top_k_per_family": top_k,
        "train": tr_rows,
        "eval": ev_rows,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(bundle), encoding="utf-8")
    return bundle


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--train-batches", type=int, default=2)
    ap.add_argument("--eval-per-split", type=int, default=7)
    args = ap.parse_args()
    t0 = time.perf_counter()
    b = build_fresh_worlds_bundle(args.out, n_train_batches=args.train_batches, eval_per_split=args.eval_per_split)
    rep_ev = sum(1 for r in b["eval"] if r["full_catalog_representable"])
    rep_tr = sum(1 for r in b["train"] if r["full_catalog_representable"])
    print(
        f"[capspike04_dataset] Built in {time.perf_counter()-t0:.1f}s | "
        f"train={len(b['train'])} (full_cat_repr={rep_tr}/{len(b['train'])}) | "
        f"eval={len(b['eval'])} (full_cat_repr={rep_ev}/{len(b['eval'])})",
        flush=True,
    )
