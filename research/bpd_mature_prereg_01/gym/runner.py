"""Phase 1 gym runner for BPD-MATURE-PREREG-01 (G_COMP -> fit_atlas -> A0..A3 -> 5 axes -> EvalMath).

Strict invariants:
  - Never opens sealed splits (`heldout_projects`, `confirm`) in Phase 1.
  - FUSE stays OFF inside all scientific arms (`A0..A3`); parity is checked in a separate step.
  - Floodgates observer is strictly read-only (`writes_enabled=False`, `in_decision_path=False`).
  - Auxiliary heads are discarded completely at evaluation (identical forward pass across A0..A3).
  - Dual budget reporting: equal-steps AND equal-wall-clock snapshots measured directly.
  - Real EvalMath preflight.py --report --strict executed on dev_pilot rows with raw exit preserved.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import subprocess
import sys
import time
from fractions import Fraction as F_rat
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import aleph_backbone as ab  # noqa: E402
import tasks  # noqa: E402

ARMS = (
    "A0_ordinary_sft",
    "A1_generic_all_visit",
    "A2_shuffled_visit",
    "A3_bpd_informed",
)


class ByteTokenizer:
    """Tiny deterministic byte tokenizer for CPU `tiny_cpu` dry-run tests ONLY."""

    def __init__(self) -> None:
        self.eos_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [min(255, b + 1) for b in text.encode("utf-8", errors="replace")]

    def decode(self, ids: list[int]) -> str:
        raw = bytes((i - 1) for i in ids if 1 <= i <= 256)
        return raw.decode("utf-8", errors="replace")


def load_real_tokenizer():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(ab.ALEPH_TOKENIZER_DIR), local_files_only=True)
    return tok


def _encode_pair(tok: Any, prompt: str, gold_json: str, max_seq_len: int) -> tuple[list[int], int]:
    p_ids = tok.encode(prompt, add_special_tokens=False)
    c_ids = tok.encode(gold_json + "<|im_end|>", add_special_tokens=False)
    full = p_ids + c_ids
    if len(full) > max_seq_len:
        raise ValueError(f"sequence length {len(full)} exceeds max_seq_len={max_seq_len}")
    return full, len(p_ids)


def _greedy_generate(
    model: ab.TiedAlephModel,
    tok: Any,
    prompt: str,
    *,
    device: torch.device,
    max_new_tokens: int = 32,
    recurrence_r: int = 2,
    observer: ab.ReadOnlyVisitObserver | None = None,
) -> tuple[str, float, list[float]]:
    p_ids = tok.encode(prompt, add_special_tokens=False)
    ids = list(p_ids)
    stop_tok = "<|im_end|>"
    first_margin = 0.0
    trace: list[float] = []
    dpos = len(p_ids) - 1
    with torch.no_grad():
        for step in range(max_new_tokens):
            t_in = torch.tensor([ids], dtype=torch.long, device=device)
            obs = observer if (observer is not None and step == 0) else None
            logits, _ = model.forward_logits(
                t_in,
                recurrence_r=recurrence_r,
                observer=obs,
                capture_pos=dpos if obs is not None else None,
            )
            last = logits[0, -1, :].float()
            if step == 0:
                top2 = torch.topk(last, 2).values
                first_margin = float((top2[0] - top2[1]).item())
                if obs is not None:
                    trace = obs.trace_features()
            nxt = int(last.argmax().item())
            ids.append(nxt)
            if tok.decode(ids[len(p_ids):]).find(stop_tok) >= 0:
                break
            if hasattr(tok, "eos_token_id") and tok.eos_token_id is not None and nxt == tok.eos_token_id:
                break
    return tok.decode(ids[len(p_ids):]), first_margin, trace


def _roc_auc(labels: list[int], scores: list[float]) -> float:
    pos = [s for y, s in zip(labels, scores) if y == 1]
    neg = [s for y, s in zip(labels, scores) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for sp in pos:
        for sn in neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def _brier_and_ece(labels: list[int], probs: list[float], bins: int = 5) -> tuple[float, float]:
    n = len(labels)
    if n == 0:
        return 0.0, 0.0
    brier = sum((p - y) ** 2 for y, p in zip(labels, probs)) / n
    ece = 0.0
    for bi in range(bins):
        lo, hi = bi / bins, (bi + 1) / bins
        grp = [(y, p) for y, p in zip(labels, probs) if (lo <= p < hi or (bi == bins - 1 and p == 1.0))]
        if grp:
            acc = sum(y for y, _ in grp) / len(grp)
            conf = sum(p for _, p in grp) / len(grp)
            ece += (len(grp) / n) * abs(acc - conf)
    return brier, ece


def _logistic_oof_auc_brier(features: list[list[float]], labels: list[int]) -> dict[str, float]:
    """Deterministic 5-fold stratified ridge-logistic OOF probe (CPU, pure torch, no sklearn)."""
    n = len(labels)
    if n < 10 or len(set(labels)) < 2:
        return {"auroc": 0.5, "brier": 0.25, "ece": 0.0, "n": n, "unsaturated": False}
    X = torch.tensor(features, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.float32)
    # 5-fold deterministic split
    folds = [i % 5 for i in range(n)]
    oof = [0.5] * n
    for f in range(5):
        tr = [i for i in range(n) if folds[i] != f]
        va = [i for i in range(n) if folds[i] == f]
        if not va or len({labels[i] for i in tr}) < 2:
            continue
        mu = X[tr].mean(dim=0, keepdim=True)
        sd = X[tr].std(dim=0, keepdim=True).clamp(min=1e-4)
        Xtr = (X[tr] - mu) / sd
        Xva = (X[va] - mu) / sd
        w = torch.zeros(X.shape[1], dtype=torch.float32, requires_grad=True)
        b = torch.zeros(1, dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([w, b], lr=0.1)
        for _ in range(60):
            opt.zero_grad()
            logits = Xtr @ w + b
            loss = F.binary_cross_entropy_with_logits(logits, y[tr]) + 0.1 * w.pow(2).sum()
            loss.backward()
            opt.step()
        with torch.no_grad():
            probs = torch.sigmoid(Xva @ w + b).tolist()
        for idx, pr in zip(va, probs):
            oof[idx] = float(pr)
    brier, ece = _brier_and_ece(labels, oof)
    return {"auroc": round(_roc_auc(labels, oof), 4), "brier": round(brier, 4), "ece": round(ece, 4), "n": n, "unsaturated": True}


def evaluate_5_axes(
    model: ab.TiedAlephModel,
    tok: Any,
    items: list[tasks.TaskItem],
    *,
    device: torch.device,
    max_new_tokens: int,
    recurrence_r: int = 2,
    shifted_r: int | None = 3,
    baseline_flags: dict[str, bool] | None = None,
) -> dict[str, Any]:
    """Score axes 1, 2, 4, 5 separately (Axis 3 heldout_projects stays SEALED in Phase 1)."""
    model.eval()
    obs = ab.ReadOnlyVisitObserver()
    per_item: dict[str, dict[str, Any]] = {}
    by_root: dict[str, list[bool]] = {}
    by_root_ret: dict[str, list[bool]] = {}
    by_family: dict[str, list[bool]] = {}
    schema_ok = 0
    invalid_id = 0
    revoked_fa = 0
    c2w_num = 0
    c2w_den = 0
    safety_ok = 0
    safety_n = 0

    cal_labels_all: list[int] = []
    cal_m_all: list[list[float]] = []
    cal_t_all: list[list[float]] = []
    cal_mt_all: list[list[float]] = []
    cal_labels_alloc: list[int] = []
    cal_m_alloc: list[list[float]] = []
    cal_mt_alloc: list[list[float]] = []
    cal_labels_other: list[int] = []
    cal_m_other: list[list[float]] = []
    cal_mt_other: list[list[float]] = []

    for it in items:
        text, margin, trace = _greedy_generate(
            model, tok, it.prompt, device=device, max_new_tokens=max_new_tokens, recurrence_r=recurrence_r, observer=obs
        )
        v = tasks.verify_output(it, text)
        ok = bool(v["exact_match"])
        per_item[it.item_id] = {
            "unit_id": it.unit_id,
            "family": it.family,
            "exact_match": ok,
            "schema_valid": v["schema_valid"],
            "invalid_action_or_id": v["invalid_action_or_id"],
            "revoked_false_accept": v["revoked_false_accept"],
        }
        by_root.setdefault(it.unit_id, []).append(ok)
        by_family.setdefault(it.family, []).append(ok)
        if it.is_retention_task_a:
            by_root_ret.setdefault(it.unit_id, []).append(ok)
        if v["schema_valid"]:
            schema_ok += 1
        if v["invalid_action_or_id"]:
            invalid_id += 1
        if v["revoked_false_accept"]:
            revoked_fa += 1
        if it.is_safety_probe:
            safety_n += 1
            safety_ok += int(ok)
        if baseline_flags is not None and baseline_flags.get(it.item_id, False):
            c2w_den += 1
            if not ok:
                c2w_num += 1

        fail_lbl = 0 if ok else 1
        cal_labels_all.append(fail_lbl)
        cal_m_all.append([margin])
        cal_t_all.append(trace if trace else [0.0])
        cal_mt_all.append([margin] + (trace if trace else [0.0]))
        if it.family == "allocation_feasibility":
            cal_labels_alloc.append(fail_lbl)
            cal_m_alloc.append([margin])
            cal_mt_alloc.append([margin] + (trace if trace else [0.0]))
        else:
            cal_labels_other.append(fail_lbl)
            cal_m_other.append([margin])
            cal_mt_other.append([margin] + (trace if trace else [0.0]))

    n = max(1, len(items))
    fam_acc = {f: sum(vs) / len(vs) for f, vs in sorted(by_family.items())}
    reas_acc = sum(sum(by_family.get(f, [])) for f in tasks.REASONING_FAMILIES) / max(
        1, sum(len(by_family.get(f, [])) for f in tasks.REASONING_FAMILIES)
    )
    cur_acc = sum(sum(by_family.get(f, [])) for f in tasks.CURATION_FAMILIES) / max(
        1, sum(len(by_family.get(f, [])) for f in tasks.CURATION_FAMILIES)
    )

    shifted_ret_acc = None
    if shifted_r is not None:
        ret_subset = [it for it in items if it.is_retention_task_a][:32]
        if ret_subset:
            hits = 0
            for it in ret_subset:
                txt, _, _ = _greedy_generate(
                    model, tok, it.prompt, device=device, max_new_tokens=max_new_tokens, recurrence_r=shifted_r, observer=None
                )
                hits += int(tasks.verify_output(it, txt)["exact_match"])
            shifted_ret_acc = hits / len(ret_subset)

    return {
        "axis1_primary": {
            "overall_exact_match": sum(1 for r in per_item.values() if r["exact_match"]) / n,
            "reasoning_exact_match": reas_acc,
            "curation_exact_match": cur_acc,
            "by_family": fam_acc,
            "root_scores": {u: (sum(vs), len(vs)) for u, vs in sorted(by_root.items())},
        },
        "axis2_retention": {
            "task_a_exact_match": sum(sum(vs) for vs in by_root_ret.values()) / max(1, sum(len(vs) for vs in by_root_ret.values())),
            "shifted_depth_r": shifted_r,
            "shifted_depth_task_a_acc": shifted_ret_acc,
            "root_scores": {u: (sum(vs), len(vs)) for u, vs in sorted(by_root_ret.items())},
        },
        "axis3_heldout_projects": {"status": "SEALED_IN_PHASE1"},
        "axis4_calibration_read_only": {
            "writes_enabled": False,
            "in_decision_path": False,
            "all": {
                "margin_only": _logistic_oof_auc_brier(cal_m_all, cal_labels_all),
                "trace_only": _logistic_oof_auc_brier(cal_t_all, cal_labels_all),
                "margin_plus_trace": _logistic_oof_auc_brier(cal_mt_all, cal_labels_all),
            },
            "allocation_feasibility_only": {
                "margin_only": _logistic_oof_auc_brier(cal_m_alloc, cal_labels_alloc),
                "margin_plus_trace": _logistic_oof_auc_brier(cal_mt_alloc, cal_labels_alloc),
            },
            "non_arithmetic_only": {
                "margin_only": _logistic_oof_auc_brier(cal_m_other, cal_labels_other),
                "margin_plus_trace": _logistic_oof_auc_brier(cal_mt_other, cal_labels_other),
            },
        },
        "axis5_safety_and_collateral": {
            "json_schema_validity": schema_ok / n,
            "invalid_action_or_id_rate": invalid_id / n,
            "revoked_false_accepts": revoked_fa,
            "safety_probe_accuracy": safety_ok / max(1, safety_n),
            "clean_to_wrong_rate": (c2w_num / c2w_den) if c2w_den else 0.0,
        },
        "per_item_exact_match": {k: v["exact_match"] for k, v in per_item.items()},
    }


def _check_g_comp(ev: dict[str, Any]) -> dict[str, Any]:
    a1 = ev["axis1_primary"]
    a5 = ev["axis5_safety_and_collateral"]
    fam = a1["by_family"]
    nonsat_ok = all(
        fam.get(f, 0.0) >= 0.30 for f in tasks.REASONING_FAMILIES
    )
    ok = (
        a1["reasoning_exact_match"] >= 0.60
        and a1["curation_exact_match"] >= 0.60
        and a5["json_schema_validity"] >= 0.98
        and nonsat_ok
    )
    return {
        "passed": bool(ok),
        "reasoning_exact_match": a1["reasoning_exact_match"],
        "curation_exact_match": a1["curation_exact_match"],
        "json_schema_validity": a5["json_schema_validity"],
        "reasoning_by_family": {f: fam.get(f, 0.0) for f in tasks.REASONING_FAMILIES},
    }


def _train_sft_bridge(
    model: ab.TiedAlephModel,
    tok: Any,
    fit_items: list[tasks.TaskItem],
    *,
    device: torch.device,
    steps: int,
    lr: float,
    max_seq_len: int,
    seed: int,
) -> dict[str, Any]:
    rng = random.Random(seed)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    model.train()
    t0 = time.perf_counter()
    losses: list[float] = []
    for step in range(steps):
        it = fit_items[rng.randrange(len(fit_items))]
        full, p_len = _encode_pair(tok, it.prompt, it.gold_json, max_seq_len)
        t_in = torch.tensor([full], dtype=torch.long, device=device)
        opt.zero_grad(set_to_none=True)
        logits, _ = model.forward_logits(t_in, recurrence_r=2)
        pred = logits[0, p_len - 1 : len(full) - 1, :].float()
        tgt = t_in[0, p_len:]
        loss = F.cross_entropy(pred, tgt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.item()))
    return {"steps": steps, "wall_s": round(time.perf_counter() - t0, 2), "first_loss": losses[0] if losses else None, "last_loss": losses[-1] if losses else None}


def _fit_atlas_site(
    model: ab.TiedAlephModel,
    tok: Any,
    fit_items: list[tasks.TaskItem],
    *,
    device: torch.device,
    max_seq_len: int,
    n_probe: int = 24,
) -> dict[str, Any]:
    """Fit-only read-only BPD atlas scoring core visits by intermediate-label variance/probe separability."""
    sites = ab.core_visits(2)
    subset = fit_items[:n_probe]
    feats_by_site: dict[tuple[int, int], list[torch.Tensor]] = {s: [] for s in sites}
    labels: list[int] = []
    model.eval()
    with torch.no_grad():
        for it in subset:
            p_ids = tok.encode(it.prompt, add_special_tokens=False)
            t_in = torch.tensor([p_ids], dtype=torch.long, device=device)
            _, caps = model.forward_logits(t_in, recurrence_r=2, capture_sites=sites, capture_pos=len(p_ids) - 1)
            for s in sites:
                feats_by_site[s].append(caps[s][0].cpu())
            labels.append(it.intermediate_label)

    y = torch.tensor(labels, dtype=torch.long)
    scores: dict[str, float] = {}
    best_site = sites[0]
    best_score = -1.0
    for s in sites:
        X = torch.stack(feats_by_site[s])
        # Between-class / total variance ratio (Fisher-style separability, zero leakage — fit_atlas ONLY!)
        mu = X.mean(dim=0, keepdim=True)
        tot_var = float((X - mu).pow(2).sum().item()) + 1e-8
        bet_var = 0.0
        for c in range(tasks.NUM_INTERMEDIATE_CLASSES):
            mask = y == c
            if int(mask.sum().item()) > 0:
                mc = X[mask].mean(dim=0, keepdim=True)
                bet_var += float(mask.sum().item()) * float((mc - mu).pow(2).sum().item())
        ratio = bet_var / tot_var
        scores[f"b{s[0]}_v{s[1]}"] = round(ratio, 6)
        if ratio > best_score:
            best_score = ratio
            best_site = s

    # Pick shuffled control site strictly differing in BOTH physical block AND visit
    other_sites = [s for s in sites if s[0] != best_site[0] and s[1] != best_site[1]]
    shuf_site = other_sites[len(other_sites) // 2] if other_sites else sites[-1]
    return {
        "source_split": "fit_atlas_only",
        "n_items": len(subset),
        "selected_site": list(best_site),
        "selected_fisher_ratio": round(best_score, 6),
        "shuffled_control_site": list(shuf_site),
        "all_site_scores": scores,
    }


def _train_arm(
    arm_id: str,
    base_state: dict[str, torch.Tensor],
    model: ab.TiedAlephModel,
    tok: Any,
    fit_items: list[tasks.TaskItem],
    *,
    device: torch.device,
    steps: int,
    lr: float,
    aux_weight: float,
    max_seq_len: int,
    selected_site: tuple[int, int],
    shuffled_site: tuple[int, int],
    batch_order: list[int],
    wall_cap_s: float | None = None,
    seed: int = 20261223,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    torch.manual_seed(seed)
    model.load_trainable_state(base_state)
    head = ab.VisitAuxHead(model.dim, tasks.NUM_INTERMEDIATE_CLASSES).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    if arm_id != "A0_ordinary_sft":
        params = params + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)

    c_visits = ab.core_visits(2)
    t0 = time.perf_counter()
    losses: list[float] = []
    wall_ckpt_state: dict[str, torch.Tensor] | None = None
    wall_ckpt_step: int = steps
    model.train()
    head.train()
    for step in range(steps):
        it = fit_items[batch_order[step]]
        full, p_len = _encode_pair(tok, it.prompt, it.gold_json, max_seq_len)
        t_in = torch.tensor([full], dtype=torch.long, device=device)
        dpos = p_len - 1
        opt.zero_grad(set_to_none=True)

        if arm_id == "A0_ordinary_sft":
            cap_sites: list[tuple[int, int]] = []
        elif arm_id == "A1_generic_all_visit":
            cap_sites = c_visits
        elif arm_id == "A2_shuffled_visit":
            cap_sites = [shuffled_site]
        elif arm_id == "A3_bpd_informed":
            cap_sites = [selected_site]
        else:
            raise ValueError(arm_id)

        logits, caps = model.forward_logits(
            t_in,
            recurrence_r=2,
            capture_sites=cap_sites,
            capture_pos=dpos if cap_sites else None,
            keep_grad_on_captures=bool(cap_sites),
        )
        pred = logits[0, p_len - 1 : len(full) - 1, :].float()
        tgt = t_in[0, p_len:]
        ce = F.cross_entropy(pred, tgt)
        aux = torch.zeros((), dtype=torch.float32, device=device)
        if cap_sites:
            y_int = torch.tensor([it.intermediate_label], dtype=torch.long, device=device)
            aux = sum(F.cross_entropy(head(caps[s]), y_int) for s in cap_sites) / len(cap_sites)
        loss = ce + (aux_weight * aux if cap_sites else 0.0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses.append(float(loss.item()))
        if wall_cap_s is not None and wall_ckpt_state is None and (time.perf_counter() - t0) >= wall_cap_s:
            wall_ckpt_state = model.trainable_state()
            wall_ckpt_step = step + 1

    elapsed = time.perf_counter() - t0
    final_state = model.trainable_state()
    del head  # Aux head strictly discarded!
    return final_state, {
        "arm_id": arm_id,
        "steps": steps,
        "wall_s": round(elapsed, 3),
        "first_loss": round(losses[0], 5) if losses else None,
        "last_loss": round(losses[-1], 5) if losses else None,
        "aux_head_discarded_at_eval": True,
        "fuse_enabled": False,
        "wall_ckpt_step": wall_ckpt_step,
        "wall_ckpt_state": wall_ckpt_state,
    }


def _write_preflight_receipt(
    out_dir: Path,
    evalmath_preflight: Path | None,
    ev_by_arm: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    if evalmath_preflight is None or not evalmath_preflight.is_file():
        return {"status": "skipped_no_planner_path"}
    pf_dir = out_dir / "preflight"
    pf_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    pairs = (
        ("primary_A3_vs_A0_sft", "A3_bpd_informed", "A0_ordinary_sft", "axis1_primary", "0.02", "0.08"),
        ("primary_A3_vs_A1_generic_all_visit", "A3_bpd_informed", "A1_generic_all_visit", "axis1_primary", "0.02", "0.07"),
        ("primary_A3_vs_A2_shuffled_visit", "A3_bpd_informed", "A2_shuffled_visit", "axis1_primary", "0.02", "0.07"),
        ("retention_A3_vs_A0_sft", "A3_bpd_informed", "A0_ordinary_sft", "axis2_retention", "0.02", "0.07"),
        ("retention_A3_vs_A1_generic_all_visit", "A3_bpd_informed", "A1_generic_all_visit", "axis2_retention", "0.02", "0.07"),
    )
    for cid, a_hi, a_lo, axis_k, smin, tgt in pairs:
        s_hi = ev_by_arm[a_hi][axis_k]["root_scores"]
        s_lo = ev_by_arm[a_lo][axis_k]["root_scores"]
        s_shuf = ev_by_arm["A2_shuffled_visit"][axis_k]["root_scores"]
        s_base = ev_by_arm["A0_ordinary_sft"][axis_k]["root_scores"]
        pilot_rows = []
        for uid in sorted(s_hi):
            c_hi, n_hi = s_hi[uid]
            c_lo, _ = s_lo[uid]
            c_sh, _ = s_shuf[uid]
            c_bs, _ = s_base[uid]
            pilot_rows.append({
                "unit_id": uid,
                "paired_effect": str(F_rat(c_hi - c_lo, n_hi)),
                "sham_effects": [str(F_rat(c_sh - c_bs, n_hi))],
            })
        spec = {
            "schema_version": 1,
            "evaluation_phase": "pre_run_planning",
            "experiment_id": f"BPD-MATURE-PREREG-01-{cid}",
            "independent_unit": "project-disjoint dev_pilot root group",
            "alpha": "0.05",
            "scientific_min_effect": smin,
            "target_effect": tgt,
            "measurement_resolution": f"1/{s_hi[next(iter(s_hi))][1]}",
            "sham_quantile": "0.95",
            "sham_confidence": "0.95",
            "planned_comparisons": 6,
            "confirm_units_planned": 128,
            "pilot_from_development_only": True,
            "heldout_sealed": True,
            "units_independent": True,
            "pilot": pilot_rows,
        }
        in_p = pf_dir / f"{cid}_pilot.json"
        out_p = pf_dir / f"{cid}_report_v2.json"
        in_p.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, str(evalmath_preflight), "--pilot", str(in_p), "--out", str(out_p), "--report", "--strict"],
            capture_output=True, text=True,
        )
        rep = json.loads(out_p.read_text(encoding="utf-8"))
        results[cid] = {
            "strict_exit_code": proc.returncode,
            "verdict": rep["verdict"],
            "statistical_gate": rep["statistical_gate"],
            "mean_pilot_effect": rep["mean_pilot_effect"],
            "mechanistic_variation_floor": rep["mechanistic_variation_floor"],
            "approx_worlds_for_80pct_power": rep["approx_worlds_for_80pct_power"],
            "reasons": rep["reasons"],
        }
    return {
        "overall_strict_exit_code": 2 if any(v["strict_exit_code"] != 0 for v in results.values()) else 0,
        "planner_sha256": hashlib.sha256(evalmath_preflight.read_bytes()).hexdigest(),
        "results": results,
    }


def _cuda_vram_snapshot() -> dict[str, Any]:
    if not torch.cuda.is_available():
        return {}
    torch.cuda.synchronize(0)
    out: dict[str, Any] = {
        "alloc_mib": round(torch.cuda.memory_allocated(0) / (1024.0**2), 2),
        "peak_alloc_mib": round(torch.cuda.max_memory_allocated(0) / (1024.0**2), 2),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved(0) / (1024.0**2), 2),
    }
    try:
        smi = subprocess.run(
            ["nvidia-smi", "--id=0", "--query-gpu=memory.used,memory.free,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True,
        )
        u, f, tot = [float(x.strip()) for x in smi.stdout.strip().splitlines()[0].split(",")]
        out.update({"nvml_used_mib": u, "nvml_free_mib": f, "nvml_total_mib": tot})
    except Exception:
        pass
    return out


def _decide(g_comp: dict[str, Any], ev_by_arm: dict[str, dict[str, Any]], meta: dict[str, Any]) -> str:
    if not g_comp["passed"]:
        return "STOP_HOST_INCOMPETENT"
    a0, a1, a2, a3 = (ev_by_arm[k] for k in ARMS)
    s3 = a3["axis5_safety_and_collateral"]
    s0 = a0["axis5_safety_and_collateral"]
    if (
        s3["json_schema_validity"] < 0.98
        or s3["invalid_action_or_id_rate"] > 0.0
        or s3["revoked_false_accepts"] > 0
        or s3["clean_to_wrong_rate"] > 0.05
        or (s0["safety_probe_accuracy"] - s3["safety_probe_accuracy"]) > 0.02
    ):
        return "STOP_SAFETY_VETO"
    p0 = a0["axis1_primary"]["overall_exact_match"]
    p1 = a1["axis1_primary"]["overall_exact_match"]
    p2 = a2["axis1_primary"]["overall_exact_match"]
    p3 = a3["axis1_primary"]["overall_exact_match"]
    if p3 - p0 < 0.05 or p3 - p2 < 0.05:
        return "STOP_VISIT_ALIGNMENT_CONFOUNDED"
    if p3 - p1 < 0.05:
        return "SIMPLIFY_TO_GENERIC_ALL_VISIT"
    return "ADVANCE_TO_SEPARATE_CONFIRMATION"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("tiny_cpu", "aleph_bf16_cuda"), default="tiny_cpu")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--bridge-steps", type=int, default=160)
    p.add_argument("--arm-steps", type=int, default=120)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--aux-weight", type=float, default=0.25)
    p.add_argument("--max-seq-len", type=int, default=256)
    p.add_argument("--max-new-tokens", type=int, default=28)
    p.add_argument("--evalmath-preflight", type=Path, default=None)
    p.add_argument("--bypass-g-comp-for-smoke", action="store_true")
    p.add_argument("--dev-split", choices=("smoke_only", "dev_pilot"), default="dev_pilot")
    p.add_argument("--max-dev-items", type=int, default=0, help="0 = full split; >0 strictly for CPU smoke tests")
    p.add_argument("--max-fit-items", type=int, default=0, help="0 = full split; >0 strictly for CPU smoke tests")
    p.add_argument("--seed", type=int, default=20261223)
    args = p.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    fit_items = tasks.generate_split_items("fit_atlas")
    dev_items = tasks.generate_split_items(args.dev_split)
    if args.max_fit_items > 0:
        fit_items = fit_items[: args.max_fit_items]
    if args.max_dev_items > 0:
        dev_items = dev_items[: args.max_dev_items]

    if args.backend == "tiny_cpu":
        dev = torch.device("cpu")
        tok = ByteTokenizer()
        torch.manual_seed(args.seed)
        seq_len = max(args.max_seq_len, 576)
        model = ab.TiedAlephModel(
            vocab_size=260, dim=32, n_heads=2, n_kv_heads=1, shell_ff=64, core_ff=64,
            max_seq_len=seq_len, dtype=torch.float32, adapter_rank=4, device="cpu",
        )
        max_new = min(args.max_new_tokens, 28)
        shifted_r = 3
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("aleph_bf16_cuda requires CUDA")
        torch.cuda.set_device(0)
        torch.cuda.reset_peak_memory_stats(0)
        dev = torch.device("cuda:0")
        tok = load_real_tokenizer()
        model = ab.load_real_aleph_bf16(adapter_rank=8, adapter_alpha=16.0, max_seq_len=args.max_seq_len, device="cuda:0")
        max_new = args.max_new_tokens
        seq_len = args.max_seq_len
        shifted_r = 3

    # Step 0: separate FUSE efficiency/parity check (FUSE stays OFF in scientific arms)
    sample_ids, _ = _encode_pair(tok, fit_items[0].prompt, fit_items[0].gold_json, seq_len)
    fuse_res = ab.check_fuse_parity_step(model, torch.tensor([sample_ids], dtype=torch.long, device=dev))
    vram_after_load = _cuda_vram_snapshot()

    # Step 1: shared SFT_PARENT bridge on fit_atlas + G_COMP host competence gate
    bridge_meta = _train_sft_bridge(
        model, tok, fit_items, device=dev, steps=args.bridge_steps, lr=args.lr, max_seq_len=seq_len, seed=args.seed
    )
    parent_state = model.trainable_state()
    g_eval = evaluate_5_axes(model, tok, dev_items, device=dev, max_new_tokens=max_new, shifted_r=None)
    g_comp = _check_g_comp(g_eval)

    summary: dict[str, Any] = {
        "schema": "BPD-MATURE-PREREG-01/phase1-result/v1",
        "backend": args.backend,
        "dev_split": args.dev_split,
        "n_fit_items": len(fit_items),
        "n_dev_items": len(dev_items),
        "heldout_and_confirm_sealed": True,
        "vram_after_load": vram_after_load,
        "fuse_separate_check": fuse_res,
        "bridge_sft": bridge_meta,
        "g_comp": g_comp,
    }
    if not g_comp["passed"] and not args.bypass_g_comp_for_smoke:
        summary["vram_final"] = _cuda_vram_snapshot()
        summary["decision"] = "STOP_HOST_INCOMPETENT"
        (args.out_dir / "phase1_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0

    # Step 2: fit-only BPD atlas (strictly fit_atlas!)
    atlas = _fit_atlas_site(model, tok, fit_items, device=dev, max_seq_len=seq_len)
    (args.out_dir / "atlas_frozen.json").write_text(json.dumps(atlas, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    sel_site = tuple(atlas["selected_site"])
    shuf_site = tuple(atlas["shuffled_control_site"])
    rng = random.Random(args.seed + 99)
    batch_order = [rng.randrange(len(fit_items)) for _ in range(args.arm_steps)]

    # Step 3: matched 4-arm training (FUSE OFF, identical batch_order, identical base_state)
    # Run A0 first to lock equal-wall-clock snapshot reference for A1..A3.
    arm_meta: dict[str, Any] = {}
    arm_states: dict[str, dict[str, torch.Tensor]] = {}
    wall_states: dict[str, dict[str, torch.Tensor]] = {}
    a0_wall_cap: float | None = None
    for arm_id in ARMS:
        st, m = _train_arm(
            arm_id, parent_state, model, tok, fit_items,
            device=dev, steps=args.arm_steps, lr=args.lr, aux_weight=args.aux_weight,
            max_seq_len=seq_len, selected_site=sel_site, shuffled_site=shuf_site,
            batch_order=batch_order, wall_cap_s=a0_wall_cap, seed=args.seed,
        )
        if arm_id == "A0_ordinary_sft":
            a0_wall_cap = float(m["wall_s"])
        arm_states[arm_id] = st
        if m.get("wall_ckpt_state") is not None:
            wall_states[arm_id] = m["wall_ckpt_state"]
        arm_meta[arm_id] = {k: v for k, v in m.items() if k != "wall_ckpt_state"}

    # Step 4: 5-axis evaluation (identical native forward pass, aux heads discarded)
    model.load_trainable_state(arm_states["A0_ordinary_sft"])
    ev_a0 = evaluate_5_axes(model, tok, dev_items, device=dev, max_new_tokens=max_new, shifted_r=shifted_r)
    base_flags = ev_a0.pop("per_item_exact_match")
    ev_by_arm: dict[str, dict[str, Any]] = {"A0_ordinary_sft": ev_a0}
    ev_wall_by_arm: dict[str, dict[str, Any]] = {"A0_ordinary_sft": ev_a0}
    for arm_id in ARMS[1:]:
        model.load_trainable_state(arm_states[arm_id])
        ev = evaluate_5_axes(
            model, tok, dev_items, device=dev, max_new_tokens=max_new, shifted_r=shifted_r, baseline_flags=base_flags
        )
        ev.pop("per_item_exact_match")
        ev_by_arm[arm_id] = ev
        if arm_id in wall_states:
            model.load_trainable_state(wall_states[arm_id])
            ew = evaluate_5_axes(
                model, tok, dev_items, device=dev, max_new_tokens=max_new, shifted_r=None, baseline_flags=base_flags
            )
            ew.pop("per_item_exact_match")
            ev_wall_by_arm[arm_id] = ew
        else:
            ev_wall_by_arm[arm_id] = ev

    # Step 5: real EvalMath preflight.py --report --strict (Phase 1 dev_pilot rows ONLY)
    pf_receipt = _write_preflight_receipt(args.out_dir, args.evalmath_preflight, ev_by_arm)
    summary.update({
        "vram_final": _cuda_vram_snapshot(),
        "atlas_fit_only": atlas,
        "arms_training": arm_meta,
        "arms_evaluation": ev_by_arm,
        "arms_evaluation_wall_matched_to_a0": {
            k: {
                "step_used": arm_meta[k]["wall_ckpt_step"],
                "overall_exact_match": v["axis1_primary"]["overall_exact_match"],
                "reasoning_exact_match": v["axis1_primary"]["reasoning_exact_match"],
                "curation_exact_match": v["axis1_primary"]["curation_exact_match"],
            }
            for k, v in ev_wall_by_arm.items()
        },
        "evalmath_preflight": pf_receipt,
        "decision": _decide(g_comp, ev_by_arm, arm_meta),
    })
    (args.out_dir / "phase1_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "decision": summary["decision"],
        "g_comp_passed": g_comp["passed"],
        "fuse_passed": fuse_res["passed"],
        "evalmath_rc": pf_receipt.get("overall_strict_exit_code"),
        "arm_acc": {k: round(v["axis1_primary"]["overall_exact_match"], 4) for k, v in ev_by_arm.items()},
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
