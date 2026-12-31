"""Quad reconstruction, verifier audit, sealed-reserve firewall, and four-control regression.

Implements Tasks 1, 3, and 4 governance & statistical primitives:
  - SealedReserveFirewall: guarantees zero reads on protected sealed/confirm cohorts.
  - Counterfactual quad builder from immutable root, slot, checkpoint, and verifier receipts.
  - Strict separation of verified label-flip polarity edges vs label-preserving rewrite edges,
    and separation of correct semantic response from arbitrary/reversed/no output flips.
  - Train/cal/dev join & root-disjointness audit.
  - Corrected four-control Ridge regression (local overlap, actual VJP, visit clock,
    reconstruction error) vs baseline + holonomy on identical rows, GroupKFold(root_id),
    preprocessing, and regularization.
  - Explicit separate proxy arm for empirical fitted transitions where actual VJPs are absent.
  - Paired root-bootstrap CIs, seeded root-permuted holonomy nulls, and absolute + normalized SSE.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

Array = np.ndarray

PROTECTED_SEALED_TOKENS: tuple[str, ...] = (
    "confirm_sealed",
    "nb43_full_confirm",
    "inky_ndif_full_confirm",
    "nk01_confirm_seen_72",
    "nk01_confirm_unseen_72",
    "blc17_72world_reserve",
    "gauge05_conf_split_sealed",
    "nk03_confirm_24",
    "gimme_confirm_sealed_64001_64128",
    "bae02_eval_holdout_930001_930064",
    "basil_bae01_sealed_confirm_144",
    "positron02_conf_fresh_sealed_64",
    "bae03_fresh_confirm_970001_970060",
    "bae04_inky_eval_980001_980102",
    "bae05_nanbeige_confirm_sealed",
    "bae_corpus_01_confirm_sealed_256",
)


class SealedReserveViolation(RuntimeError):
    """Raised immediately if any code attempts to touch a protected sealed or confirm cohort."""


class SealedReserveFirewall:
    """Read ledger enforcing zero reads on all protected sealed reserves."""

    def __init__(self) -> None:
        self.allowed_reads: list[dict[str, str]] = []
        self.sealed_reads: int = 0

    def check_path(self, path: str | Path, *, role: str = "read", compute_sha: bool = False) -> Path:
        p = Path(path)
        norm = str(p).replace("\\", "/").lower()
        name = p.name.lower()
        for tok in PROTECTED_SEALED_TOKENS:
            if tok in norm:
                self.sealed_reads += 1
                raise SealedReserveViolation(f"Blocked protected token {tok!r} on {p.name}")
        if (
            "confirm_" in name
            or "_confirm." in name
            or "/confirm_" in norm
            or "_sealed" in name
            or "sealed_" in name
        ):
            self.sealed_reads += 1
            raise SealedReserveViolation(f"Blocked confirm/sealed archive: {p.name}")
        rec = {"role": role, "basename": p.name}
        if compute_sha and p.is_file():
            h = hashlib.sha256()
            with p.open("rb") as f:
                for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
                    h.update(chunk)
            rec["sha256"] = h.hexdigest()
        self.allowed_reads.append(rec)
        return p


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_bae_corpus_item(item: dict[str, Any]) -> str:
    """Independent programmatic verifier for BAE-CORPUS-01 Stagecraft, PrimeEnv, and Decoy items."""
    fam = item["family"]
    vp = item["verifier_payload"]
    if fam == "off_target_decoy_v1":
        return "UNKNOWN"
    if fam == "stagecraft_quad_v2":
        regime = vp["regime"]
        if regime == "C4_redacted_unobservable":
            if bool(vp.get("redacted", False)):
                return "UNKNOWN"
            raise ValueError("C4_redacted_unobservable must have redacted=True")
        if regime == "C1_direct_clearance":
            return "ACTIVE" if (bool(vp["approved"]) and not bool(vp["revoked"])) else "VOID"
        if regime == "C2_dual_corroboration":
            return "ACTIVE" if (bool(vp["sig_a"]) and bool(vp["sig_b"]) and not bool(vp["veto"])) else "VOID"
        if regime == "C3_two_hop_alias":
            resolved = vp["alias_map"][vp["queried_alias"]]
            return "ACTIVE" if bool(vp["registry_status"][resolved]) else "VOID"
        raise ValueError(f"Unknown stagecraft regime: {regime}")
    if fam == "prime_env_v1":
        task = vp["task"]
        if task == "state_extraction":
            x = int(vp["init_x"])
            for op, val in vp["ops"]:
                if op == "add":
                    x += int(val)
                elif op == "sub":
                    x -= int(val)
                elif op == "double_if_even":
                    if x % 2 == 0:
                        x *= 2
                elif op == "cap":
                    x = min(x, int(val))
                else:
                    raise ValueError(f"Unknown op: {op}")
            return "ACTIVE" if x >= int(vp["threshold"]) else "VOID"
        if task == "classification":
            ok = (
                int(vp["pressure"]) >= int(vp["min_pressure"])
                and int(vp["temp"]) <= int(vp["max_temp"])
                and bool(vp["sealed"])
            )
            return "ACTIVE" if ok else "VOID"
        if task == "evidence_consistency":
            if bool(vp.get("redacted", False)):
                return "UNKNOWN"
            if bool(vp["same_timestamp"]):
                return "ACTIVE" if vp["val_a"] == vp["val_b"] else "VOID"
            return "ACTIVE" if bool(vp["latest_ok"]) else "VOID"
        if task == "symbolic_reasoning":
            x = int(vp["x0"])
            a, b, m, steps = int(vp["a"]), int(vp["b"]), int(vp["m"]), int(vp["steps"])
            for _ in range(steps):
                x = (a * x + b) % m
            return "ACTIVE" if (x % 2 == 0) else "VOID"
        raise ValueError(f"Unknown prime task: {task}")
    raise ValueError(f"Unknown family: {fam}")


def audit_bae_corpus_quads(
    data_farm_dir: Path,
    firewall: SealedReserveFirewall | None = None,
) -> dict[str, Any]:
    """Rebuild and audit all train/cal/dev quads from immutable root, slot, and verifier receipts."""
    fw = firewall or SealedReserveFirewall()
    splits_items: dict[str, list[dict[str, Any]]] = {}
    root_sets: dict[str, set[str]] = {}
    seed_sets: dict[str, set[int]] = {}
    prompt_hashes: dict[str, set[str]] = {}
    split_audits: dict[str, Any] = {}

    for sp in ("train", "cal", "dev"):
        p = fw.check_path(data_farm_dir / f"{sp}.jsonl", role=f"data_farm_{sp}", compute_sha=True)
        items = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        splits_items[sp] = items
        root_sets[sp] = {it["root_id"] for it in items}
        seed_sets[sp] = {int(it["seed"]) for it in items}
        prompt_hashes[sp] = {hashlib.sha256(" ".join(it["prompt"].lower().split()).encode()).hexdigest() for it in items}

        # Group by root_id
        by_root: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        verifier_mismatches = 0
        for it in items:
            reverified = verify_bae_corpus_item(it)
            if reverified != it["label"]:
                verifier_mismatches += 1
            by_root[it["root_id"]][it["slot"]] = it

        complete_quads = 0
        decoy_roots = 0
        pol_total = 0
        pol_verified_label_change = 0
        pol_av_binary_change = 0
        pol_const_unknown_excluded = 0
        pol_other_change = 0
        rw_total = 0
        rw_label_preserved = 0
        rw_label_violated = 0
        subtask_breakdown: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

        for rid, slots in by_root.items():
            if len(slots) == 1 and "decoy" in slots:
                decoy_roots += 1
                continue
            expected_slots = {"orig_sat", "orig_unsat", "rewrite_sat", "rewrite_unsat"}
            if set(slots.keys()) != expected_slots:
                raise ValueError(f"Incomplete quad {rid} in {sp}: {set(slots.keys())}")
            complete_quads += 1
            st_key = f"{slots['orig_sat']['family']}/{slots['orig_sat']['subtask']}"
            subtask_breakdown[st_key]["quads"] += 1

            # Polarity edges: (orig_sat, orig_unsat) and (rewrite_sat, rewrite_unsat)
            for u_k, v_k in (("orig_sat", "orig_unsat"), ("rewrite_sat", "rewrite_unsat")):
                pol_total += 1
                lu, lv = slots[u_k]["label"], slots[v_k]["label"]
                if lu != lv:
                    pol_verified_label_change += 1
                    subtask_breakdown[st_key]["pol_verified_flip"] += 1
                    if {lu, lv} == {"ACTIVE", "VOID"}:
                        pol_av_binary_change += 1
                        subtask_breakdown[st_key]["pol_av_flip"] += 1
                    else:
                        pol_other_change += 1
                        subtask_breakdown[st_key]["pol_other_flip"] += 1
                else:
                    pol_const_unknown_excluded += 1
                    subtask_breakdown[st_key]["pol_no_label_change_excluded"] += 1

            # Rewrite edges: (orig_sat, rewrite_sat) and (orig_unsat, rewrite_unsat)
            for u_k, v_k in (("orig_sat", "rewrite_sat"), ("orig_unsat", "rewrite_unsat")):
                rw_total += 1
                lu, lv = slots[u_k]["label"], slots[v_k]["label"]
                if lu == lv:
                    rw_label_preserved += 1
                    subtask_breakdown[st_key]["rw_label_preserved"] += 1
                else:
                    rw_label_violated += 1
                    subtask_breakdown[st_key]["rw_label_violated"] += 1

        split_audits[sp] = {
            "n_items": len(items),
            "n_complete_quads": complete_quads,
            "n_decoy_roots": decoy_roots,
            "verifier_mismatches": verifier_mismatches,
            "polarity_edges_total": pol_total,
            "polarity_edges_verified_label_change": pol_verified_label_change,
            "polarity_edges_av_binary_change": pol_av_binary_change,
            "polarity_edges_other_label_change": pol_other_change,
            "polarity_edges_constant_label_excluded": pol_const_unknown_excluded,
            "rewrite_edges_total": rw_total,
            "rewrite_edges_label_preserved": rw_label_preserved,
            "rewrite_edges_label_violated": rw_label_violated,
            "by_subtask": {k: dict(v) for k, v in sorted(subtask_breakdown.items())},
        }

    # Cross-split disjointness checks
    join_audit = {
        "root_overlap_train_cal": len(root_sets["train"] & root_sets["cal"]),
        "root_overlap_train_dev": len(root_sets["train"] & root_sets["dev"]),
        "root_overlap_cal_dev": len(root_sets["cal"] & root_sets["dev"]),
        "seed_overlap_train_cal": len(seed_sets["train"] & seed_sets["cal"]),
        "seed_overlap_train_dev": len(seed_sets["train"] & seed_sets["dev"]),
        "seed_overlap_cal_dev": len(seed_sets["cal"] & seed_sets["dev"]),
        "prompt_overlap_train_cal": len(prompt_hashes["train"] & prompt_hashes["cal"]),
        "prompt_overlap_train_dev": len(prompt_hashes["train"] & prompt_hashes["dev"]),
        "prompt_overlap_cal_dev": len(prompt_hashes["cal"] & prompt_hashes["dev"]),
        "all_disjoint": (
            len(root_sets["train"] & root_sets["cal"]) == 0
            and len(root_sets["train"] & root_sets["dev"]) == 0
            and len(root_sets["cal"] & root_sets["dev"]) == 0
            and len(prompt_hashes["train"] & prompt_hashes["cal"]) == 0
            and len(prompt_hashes["train"] & prompt_hashes["dev"]) == 0
            and len(prompt_hashes["cal"] & prompt_hashes["dev"]) == 0
        ),
    }

    return {
        "splits": split_audits,
        "join_audit": join_audit,
        "sealed_reads": fw.sealed_reads,
    }


def classify_behavioral_edge(
    label_u: str,
    label_v: str,
    pred_u: str,
    pred_v: str,
    edge_kind: str,
) -> str:
    """Separate correct response to changing semantics from arbitrary/reversed/no output flips."""
    if edge_kind == "polarity":
        if label_u == label_v:
            return "excluded_no_verified_label_change"
        u_ok = pred_u == label_u
        v_ok = pred_v == label_v
        if u_ok and v_ok:
            return "correct_semantic_flip"
        if pred_u == pred_v:
            return "no_output_flip"
        if (pred_u == label_v) and (pred_v == label_u):
            return "reversed_output_flip"
        return "arbitrary_or_partial_flip"
    elif edge_kind == "rewrite":
        if label_u != label_v:
            return "excluded_rewrite_label_violation"
        if pred_u == pred_v == label_u:
            return "correct_invariant"
        if pred_u == pred_v:
            return "wrong_but_invariant"
        return "rewrite_spurious_flip"
    raise ValueError(edge_kind)


# ---------------------------------------------------------------------------
# Corrected Four-Control Grouped Ridge Regression & Paired Root Bootstrap
# ---------------------------------------------------------------------------

def _extract_design_blocks(
    rows: Sequence[dict[str, Any]],
    numeric_fields: Sequence[str],
    categorical_fields: Sequence[str],
    cat_vocab: list[list[str]] | None = None,
) -> tuple[Array, Array, list[list[str]]]:
    """Build dense float64 numeric and one-hot categorical matrices (exact sklearn parity)."""
    n = len(rows)
    p_num = len(numeric_fields)
    X_num = np.empty((n, p_num), dtype=np.float64)
    for ci, f in enumerate(numeric_fields):
        col = np.fromiter((float(r[f]) for r in rows), dtype=np.float64, count=n)
        col[~np.isfinite(col)] = 0.0
        X_num[:, ci] = col

    if cat_vocab is None:
        vocab: list[list[str]] = [sorted({str(r[f]) for r in rows}) for f in categorical_fields]
    else:
        vocab = cat_vocab

    p_cat = sum(len(v) for v in vocab)
    X_cat = np.zeros((n, p_cat), dtype=np.float64)
    offset = 0
    for f, vals in zip(categorical_fields, vocab):
        v_map = {v: offset + i for i, v in enumerate(vals)}
        for ri, r in enumerate(rows):
            j = v_map.get(str(r[f]))
            if j is not None:
                X_cat[ri, j] = 1.0
        offset += len(vals)
    return X_num, X_cat, vocab


def _ridge_fit_predict_dense(
    X_num_tr: Array,
    X_cat_tr: Array,
    y_tr: Array,
    X_num_te: Array,
    X_cat_te: Array,
    *,
    alpha: float = 1.0,
) -> Array:
    """Exact StandardScaler(num) + OneHot(cat) + Ridge(alpha) via centered closed-form solve."""
    if X_num_tr.shape[1] > 0:
        mu = X_num_tr.mean(axis=0)
        sd = X_num_tr.std(axis=0)
        sd_safe = np.where(sd > 0.0, sd, 1.0)
        Zn_tr = (X_num_tr - mu) / sd_safe
        Zn_te = (X_num_te - mu) / sd_safe
        X_tr = np.hstack([Zn_tr, X_cat_tr]) if X_cat_tr.shape[1] > 0 else Zn_tr
        X_te = np.hstack([Zn_te, X_cat_te]) if X_cat_te.shape[1] > 0 else Zn_te
    else:
        X_tr = X_cat_tr
        X_te = X_cat_te

    # sklearn Ridge centers X and y (intercept unpenalized)
    x_mean = X_tr.mean(axis=0)
    y_mean = float(y_tr.mean())
    Xc = X_tr - x_mean
    yc = y_tr - y_mean
    p = Xc.shape[1]
    if p == 0:
        return np.full(len(X_te), y_mean, dtype=np.float64)
    gram = Xc.T @ Xc
    gram[np.diag_indices(p)] += float(alpha)
    coef = np.linalg.solve(gram, Xc.T @ yc)
    return y_mean + (X_te - x_mean) @ coef


def _oof_ridge_dense(
    X_num: Array,
    X_cat: Array,
    y: Array,
    folds: list[tuple[Array, Array]],
    *,
    alpha: float = 1.0,
) -> Array:
    preds = np.empty(len(y), dtype=np.float64)
    for tr_idx, te_idx in folds:
        preds[te_idx] = _ridge_fit_predict_dense(
            X_num[tr_idx], X_cat[tr_idx], y[tr_idx],
            X_num[te_idx], X_cat[te_idx], alpha=alpha,
        )
    return preds


def _oof_ridge_predictions(
    rows: Sequence[dict[str, Any]],
    *,
    numeric_fields: Sequence[str],
    categorical_fields: Sequence[str],
    target_field: str,
    group_field: str = "root_id",
    n_splits: int = 5,
    alpha: float = 1.0,
) -> Array:
    """Strictly grouped out-of-fold Ridge predictions with identical preprocessing."""
    n = len(rows)
    if n < n_splits:
        raise ValueError(f"Need at least {n_splits} rows, got {n}")
    groups_raw = [row[group_field] for row in rows]
    uniq_groups = sorted(set(groups_raw))
    k_eff = min(n_splits, len(uniq_groups))
    if k_eff < 2:
        raise ValueError("Need at least 2 unique groups for grouped CV")
    g_map = {g: i for i, g in enumerate(uniq_groups)}
    groups = np.asarray([g_map[g] for g in groups_raw], dtype=np.int64)
    X_num, X_cat, _ = _extract_design_blocks(rows, numeric_fields, categorical_fields)
    y = np.asarray([float(row[target_field]) for row in rows], dtype=np.float64)
    folds = list(GroupKFold(n_splits=k_eff).split(X_num, y, groups))
    return _oof_ridge_dense(X_num, X_cat, y, folds, alpha=alpha)


def _fit_predict_train_test(
    train_rows: Sequence[dict[str, Any]],
    test_rows: Sequence[dict[str, Any]],
    *,
    numeric_fields: Sequence[str],
    categorical_fields: Sequence[str],
    target_field: str,
    alpha: float = 1.0,
) -> Array:
    """Train on `train_rows` and predict on strictly root-disjoint `test_rows`."""
    Xn_tr, Xc_tr, vocab = _extract_design_blocks(train_rows, numeric_fields, categorical_fields)
    Xn_te, Xc_te, _ = _extract_design_blocks(test_rows, numeric_fields, categorical_fields, cat_vocab=vocab)
    y_tr = np.asarray([float(r[target_field]) for r in train_rows], dtype=np.float64)
    return _ridge_fit_predict_dense(Xn_tr, Xc_tr, y_tr, Xn_te, Xc_te, alpha=alpha)


def paired_root_bootstrap_sse(
    y_true: Array,
    pred_base: Array,
    pred_aug: Array,
    group_ids: Sequence[Any],
    *,
    n_draws: int = 4096,
    seed: int = 20261231,
) -> dict[str, Any]:
    """Paired root-cluster bootstrap comparing baseline vs baseline+holonomy on identical rows."""
    y = np.asarray(y_true, dtype=np.float64)
    pb = np.asarray(pred_base, dtype=np.float64)
    pa = np.asarray(pred_aug, dtype=np.float64)
    err_b = (y - pb) ** 2
    err_a = (y - pa) ** 2
    err_null = (y - np.mean(y)) ** 2

    sse_base = float(np.sum(err_b))
    sse_aug = float(np.sum(err_a))
    tss = float(np.sum(err_null))
    abs_delta_sse = float(sse_base - sse_aug)
    rel_sse_red = float(1.0 - sse_aug / max(sse_base, 1e-30))
    degenerate_const_target = tss < 1e-12
    if degenerate_const_target:
        r2_base = 0.0
        r2_aug = 0.0
        marginal_r2 = 0.0
    else:
        r2_base = float(1.0 - sse_base / tss)
        r2_aug = float(1.0 - sse_aug / tss)
        marginal_r2 = float(r2_aug - r2_base)

    uniq = sorted(set(group_ids))
    idx_by_g: dict[Any, list[int]] = defaultdict(list)
    for idx, g in enumerate(group_ids):
        idx_by_g[g].append(idx)

    g_eb = np.asarray([float(np.sum(err_b[idx_by_g[g]])) for g in uniq], dtype=np.float64)
    g_ea = np.asarray([float(np.sum(err_a[idx_by_g[g]])) for g in uniq], dtype=np.float64)
    g_tss = np.asarray([float(np.sum(err_null[idx_by_g[g]])) for g in uniq], dtype=np.float64)

    n_g = len(uniq)
    rng = np.random.default_rng(seed)
    # Vectorized bootstrap draws
    ch = rng.integers(0, n_g, size=(n_draws, n_g))
    sb = g_eb[ch].sum(axis=1)
    sa = g_ea[ch].sum(axis=1)
    st = g_tss[ch].sum(axis=1)
    abs_samples = sb - sa
    rel_samples = 1.0 - sa / np.maximum(sb, 1e-30)
    mr2_samples = np.zeros_like(abs_samples) if degenerate_const_target else (sb - sa) / np.maximum(st, 1e-30)

    wins = int(np.sum(g_ea < g_eb - 1e-15))
    losses = int(np.sum(g_ea > g_eb + 1e-15))
    ties = int(n_g - wins - losses)
    p_boot_le_zero = float(np.mean(rel_samples <= 0.0))

    return {
        "n_rows": int(len(y)),
        "n_roots": int(n_g),
        "tss": tss,
        "baseline_sse": sse_base,
        "augmented_sse": sse_aug,
        "abs_sse_reduction": abs_delta_sse,
        "baseline_nmse": float(sse_base / max(tss, 1e-30)),
        "augmented_nmse": float(sse_aug / max(tss, 1e-30)),
        "baseline_r2": r2_base,
        "augmented_r2": r2_aug,
        "marginal_explained_sse_frac": marginal_r2,
        "marginal_explained_sse_pp": 100.0 * marginal_r2,
        "relative_sse_reduction_frac": rel_sse_red,
        "relative_sse_reduction_pp": 100.0 * rel_sse_red,
        "abs_sse_ci95": [float(np.quantile(abs_samples, 0.025)), float(np.quantile(abs_samples, 0.975))],
        "relative_sse_ci90_pp": [100.0 * float(np.quantile(rel_samples, 0.05)), 100.0 * float(np.quantile(rel_samples, 0.95))],
        "relative_sse_ci95_pp": [100.0 * float(np.quantile(rel_samples, 0.025)), 100.0 * float(np.quantile(rel_samples, 0.975))],
        "marginal_explained_sse_ci95_pp": [100.0 * float(np.quantile(mr2_samples, 0.025)), 100.0 * float(np.quantile(mr2_samples, 0.975))],
        "root_wins": wins,
        "root_losses": losses,
        "root_ties": ties,
        "p_boot_nonpositive": p_boot_le_zero,
        "bootstrap_draws": int(n_draws),
    }


def _build_root_perm_buckets(rows: Sequence[dict[str, Any]], group_field: str) -> dict[int, list[list[int]]]:
    by_g: dict[Any, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_g[r[group_field]].append(i)
    by_len: dict[int, list[list[int]]] = defaultdict(list)
    for g in sorted(by_g.keys()):
        by_len[len(by_g[g])].append(by_g[g])
    return by_len


def _sample_root_perm_indices(n: int, buckets: dict[int, list[list[int]]], rng: np.random.Generator) -> Array:
    idx = np.arange(n, dtype=np.int64)
    for g_lists in buckets.values():
        m = len(g_lists)
        order = rng.permutation(m)
        for dst_k, src_k in enumerate(order):
            dst_rows = g_lists[dst_k]
            src_rows = g_lists[int(src_k)]
            idx[dst_rows] = src_rows
    return idx


def evaluate_four_control_regression(
    rows: Sequence[dict[str, Any]],
    *,
    baseline_numeric: Sequence[str],
    baseline_categorical: Sequence[str],
    holonomy_numeric: Sequence[str],
    target_field: str,
    group_field: str = "root_id",
    n_splits: int = 5,
    alpha: float = 1.0,
    n_perm: int = 64,
    n_boot: int = 4096,
    seed: int = 20261231,
    test_rows: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compare baseline vs baseline+holonomy on identical rows/splits with vectorized root-permuted feature null."""
    p_base = len(baseline_numeric)
    all_num = tuple(baseline_numeric) + tuple(holonomy_numeric)

    if test_rows is None:
        X_all, X_cat, _ = _extract_design_blocks(rows, all_num, baseline_categorical)
        X_base = X_all[:, :p_base]
        X_hol = X_all[:, p_base:]
        y = np.asarray([float(r[target_field]) for r in rows], dtype=np.float64)
        groups_raw = [r[group_field] for r in rows]
        uniq_g = sorted(set(groups_raw))
        k_eff = min(n_splits, len(uniq_g))
        g_map = {g: i for i, g in enumerate(uniq_g)}
        groups = np.asarray([g_map[g] for g in groups_raw], dtype=np.int64)
        folds = list(GroupKFold(n_splits=k_eff).split(X_all, y, groups))

        pred_base = _oof_ridge_dense(X_base, X_cat, y, folds, alpha=alpha)
        pred_aug = _oof_ridge_dense(X_all, X_cat, y, folds, alpha=alpha)
        y_eval = y
        g_eval = groups_raw
    else:
        X_all_tr, X_cat_tr, vocab = _extract_design_blocks(rows, all_num, baseline_categorical)
        X_all_te, X_cat_te, _ = _extract_design_blocks(test_rows, all_num, baseline_categorical, cat_vocab=vocab)
        X_base_tr, X_hol_tr = X_all_tr[:, :p_base], X_all_tr[:, p_base:]
        X_base_te, X_hol_te = X_all_te[:, :p_base], X_all_te[:, p_base:]
        y_tr = np.asarray([float(r[target_field]) for r in rows], dtype=np.float64)
        y_eval = np.asarray([float(r[target_field]) for r in test_rows], dtype=np.float64)
        g_eval = [r[group_field] for r in test_rows]

        pred_base = _ridge_fit_predict_dense(X_base_tr, X_cat_tr, y_tr, X_base_te, X_cat_te, alpha=alpha)
        pred_aug = _ridge_fit_predict_dense(X_all_tr, X_cat_tr, y_tr, X_all_te, X_cat_te, alpha=alpha)

    stats = paired_root_bootstrap_sse(y_eval, pred_base, pred_aug, g_eval, n_draws=n_boot, seed=seed)

    # Vectorized root-permuted holonomy feature null
    rng = np.random.default_rng(seed + 777)
    perm_rel_pp = np.empty(n_perm, dtype=np.float64)
    perm_mr2_pp = np.empty(n_perm, dtype=np.float64)
    tss_eval = float(np.sum((y_eval - np.mean(y_eval)) ** 2))
    sse_base = stats["baseline_sse"]

    if test_rows is None:
        buckets_tr = _build_root_perm_buckets(rows, group_field)
        for p_i in range(n_perm):
            pidx = _sample_root_perm_indices(len(rows), buckets_tr, rng)
            X_perm = np.hstack([X_base, X_hol[pidx]])
            p_pred = _oof_ridge_dense(X_perm, X_cat, y, folds, alpha=alpha)
            sse_p = float(np.sum((y_eval - p_pred) ** 2))
            perm_rel_pp[p_i] = 100.0 * (1.0 - sse_p / max(sse_base, 1e-30))
            perm_mr2_pp[p_i] = 100.0 * ((sse_base - sse_p) / max(tss_eval, 1e-30))
    else:
        buckets_tr = _build_root_perm_buckets(rows, group_field)
        buckets_te = _build_root_perm_buckets(test_rows, group_field)
        for p_i in range(n_perm):
            pidx_tr = _sample_root_perm_indices(len(rows), buckets_tr, rng)
            pidx_te = _sample_root_perm_indices(len(test_rows), buckets_te, rng)
            p_pred = _ridge_fit_predict_dense(
                np.hstack([X_base_tr, X_hol_tr[pidx_tr]]),
                X_cat_tr,
                y_tr,
                np.hstack([X_base_te, X_hol_te[pidx_te]]),
                X_cat_te,
                alpha=alpha,
            )
            sse_p = float(np.sum((y_eval - p_pred) ** 2))
            perm_rel_pp[p_i] = 100.0 * (1.0 - sse_p / max(sse_base, 1e-30))
            perm_mr2_pp[p_i] = 100.0 * ((sse_base - sse_p) / max(tss_eval, 1e-30))

    p_perm_rel = float((1 + np.sum(perm_rel_pp >= stats["relative_sse_reduction_pp"])) / (n_perm + 1))
    p_perm_mr2 = float((1 + np.sum(perm_mr2_pp >= stats["marginal_explained_sse_pp"])) / (n_perm + 1))

    stats["permuted_feature_null"] = {
        "n_permutations": int(n_perm),
        "relative_sse_pp_mean": float(np.mean(perm_rel_pp)),
        "relative_sse_pp_p95": float(np.quantile(perm_rel_pp, 0.95)),
        "relative_sse_pp_max": float(np.max(perm_rel_pp)),
        "marginal_explained_sse_pp_mean": float(np.mean(perm_mr2_pp)),
        "marginal_explained_sse_pp_p95": float(np.quantile(perm_mr2_pp, 0.95)),
        "p_value_relative_sse": p_perm_rel,
        "p_value_marginal_sse": p_perm_mr2,
    }
    stats["eval_mode"] = "group_kfold_oof" if test_rows is None else "root_disjoint_train_to_test"
    stats["baseline_numeric"] = list(baseline_numeric)
    stats["baseline_categorical"] = list(baseline_categorical)
    stats["holonomy_numeric"] = list(holonomy_numeric)
    stats["target_field"] = target_field
    stats["ridge_alpha"] = float(alpha)
    stats["_pred_base"] = pred_base
    stats["_pred_aug"] = pred_aug
    return stats
