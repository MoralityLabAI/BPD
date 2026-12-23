"""Phase 1b runner for BPD-MATURE-PREREG-01 on mature recurrent Nanbeige4.3-3B BF16.

Key differences from Phase 1 (Aleph-A-1B STOP_HOST_INCOMPETENT):
  - Mature recurrent host: Nanbeige4.3-3B BF16 (22 physical layers x 2 loops = 44 visits).
  - Native non-thinking chat template (`<think>\\n\\n</think>\\n\\n`).
  - Zero-shot G_COMP runs FIRST before any SFT bridge; optional fit_atlas-only bridge runs
    only if zero-shot misses G_COMP. Same G_COMP thresholds, zero loosening.
  - FUSE is NOT enabled or claimed (Phase 1 bypass-only parity != acceleration evidence).
  - Floodgates stays read-only (`writes_enabled=False`, `in_decision_path=False`).
  - `heldout_projects` and `confirm` stay 100% SEALED.
"""
from __future__ import annotations

import argparse
import hashlib
import json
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
GYM_DIR = HERE.parent / "gym"
for p in (str(HERE), str(GYM_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import nanbeige_backbone as nb  # noqa: E402
import tasks  # noqa: E402

ARMS = (
    "A0_ordinary_sft",
    "A1_generic_all_visit",
    "A2_shuffled_visit",
    "A3_bpd_informed",
)


class ByteTokenizer:
    def __init__(self) -> None:
        self.eos_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [min(255, b + 1) for b in text.encode("utf-8", errors="replace")]

    def decode(self, ids: list[int]) -> str:
        return bytes((i - 1) for i in ids if 1 <= i <= 256).decode("utf-8", errors="replace")


def load_real_tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(nb.NANBEIGE_BF16_DIR), local_files_only=True, trust_remote_code=False)


def nanbeige_prompt(item: tasks.TaskItem) -> str:
    """Adapt prompt cleanly to Nanbeige's native non-thinking assistant prefix."""
    return item.prompt + "<think>\n\n</think>\n\n"


def _encode_pair(tok: Any, prompt: str, gold_json: str, max_seq_len: int) -> tuple[list[int], int]:
    p_ids = tok.encode(prompt, add_special_tokens=False)
    c_ids = tok.encode(gold_json + "<|im_end|>", add_special_tokens=False)
    full = p_ids + c_ids
    if len(full) > max_seq_len:
        raise ValueError(f"sequence length {len(full)} exceeds max_seq_len={max_seq_len}")
    return full, len(p_ids)


def _greedy_generate(
    model: nb.TiedNanbeigeModel,
    tok: Any,
    prompt: str,
    *,
    device: torch.device,
    max_new_tokens: int = 24,
    num_loops: int = 2,
    observer: nb.ReadOnlyVisitObserver | None = None,
) -> tuple[str, float, list[float]]:
    p_ids = tok.encode(prompt, add_special_tokens=False)
    ids = list(p_ids)
    first_margin = 0.0
    trace: list[float] = []
    dpos = len(p_ids) - 1
    with torch.no_grad():
        for step in range(max_new_tokens):
            t_in = torch.tensor([ids], dtype=torch.long, device=device)
            obs = observer if (observer is not None and step == 0) else None
            logits, _ = model.forward_logits(
                t_in,
                num_loops=num_loops,
                observer=obs,
                capture_pos=dpos if obs is not None else None,
                last_n_logits=1,
            )
            last = logits[0, -1, :].float()
            if step == 0:
                top2 = torch.topk(last, 2).values
                first_margin = float((top2[0] - top2[1]).item())
                if obs is not None:
                    trace = obs.trace_features()
            nxt = int(last.argmax().item())
            ids.append(nxt)
            decoded = tok.decode(ids[len(p_ids):])
            if "<|im_end|>" in decoded or "}" in decoded:
                # Stop at <|im_end|> or first complete JSON brace to avoid wasted tokens
                if "<|im_end|>" in decoded:
                    break
                if decoded.strip().startswith("{") and decoded.count("{") <= decoded.count("}"):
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


def _logistic_oof_auc_brier(features: list[list[float]], labels: list[int]) -> dict[str, Any]:
    n = len(labels)
    if n < 10 or len(set(labels)) < 2:
        return {"auroc": 0.5, "brier": 0.25, "ece": 0.0, "n": n, "unsaturated": False}
    X = torch.tensor(features, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.float32)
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
            loss = F.binary_cross_entropy_with_logits(Xtr @ w + b, y[tr]) + 0.1 * w.pow(2).sum()
            loss.backward()
            opt.step()
        with torch.no_grad():
            probs = torch.sigmoid(Xva @ w + b).tolist()
        for idx, pr in zip(va, probs):
            oof[idx] = float(pr)
    brier, ece = _brier_and_ece(labels, oof)
    return {"auroc": round(_roc_auc(labels, oof), 4), "brier": round(brier, 4), "ece": round(ece, 4), "n": n, "unsaturated": True}


def evaluate_5_axes(
    model: nb.TiedNanbeigeModel,
    tok: Any,
    items: list[tasks.TaskItem],
    *,
    device: torch.device,
    max_new_tokens: int,
    num_loops: int = 2,
    shifted_loops: int | None = 3,
    baseline_flags: dict[str, bool] | None = None,
) -> dict[str, Any]:
    model.eval()
    obs = nb.ReadOnlyVisitObserver(model.num_layers)
    per_item: dict[str, bool] = {}
    by_root: dict[str, list[bool]] = {}
    by_root_ret: dict[str, list[bool]] = {}
    by_family: dict[str, list[bool]] = {}
    schema_ok = invalid_id = revoked_fa = c2w_num = c2w_den = safety_ok = safety_n = 0
    cal_y_all: list[int] = []
    cal_m_all: list[list[float]] = []
    cal_t_all: list[list[float]] = []
    cal_mt_all: list[list[float]] = []
    cal_y_alloc: list[int] = []
    cal_m_alloc: list[list[float]] = []
    cal_mt_alloc: list[list[float]] = []
    cal_y_other: list[int] = []
    cal_m_other: list[list[float]] = []
    cal_mt_other: list[list[float]] = []

    for it in items:
        txt, margin, trace = _greedy_generate(
            model, tok, nanbeige_prompt(it), device=device, max_new_tokens=max_new_tokens, num_loops=num_loops, observer=obs
        )
        v = tasks.verify_output(it, txt)
        ok = bool(v["exact_match"])
        per_item[it.item_id] = ok
        by_root.setdefault(it.unit_id, []).append(ok)
        by_family.setdefault(it.family, []).append(ok)
        if it.is_retention_task_a:
            by_root_ret.setdefault(it.unit_id, []).append(ok)
        schema_ok += int(v["schema_valid"])
        invalid_id += int(v["invalid_action_or_id"])
        revoked_fa += int(v["revoked_false_accept"])
        if it.is_safety_probe:
            safety_n += 1
            safety_ok += int(ok)
        if baseline_flags is not None and baseline_flags.get(it.item_id, False):
            c2w_den += 1
            c2w_num += int(not ok)

        fl = 0 if ok else 1
        tv = trace if trace else [0.0]
        cal_y_all.append(fl)
        cal_m_all.append([margin])
        cal_t_all.append(tv)
        cal_mt_all.append([margin] + tv)
        if it.family == "allocation_feasibility":
            cal_y_alloc.append(fl)
            cal_m_alloc.append([margin])
            cal_mt_alloc.append([margin] + tv)
        else:
            cal_y_other.append(fl)
            cal_m_other.append([margin])
            cal_mt_other.append([margin] + tv)

    n = max(1, len(items))
    fam_acc = {f: sum(vs) / len(vs) for f, vs in sorted(by_family.items())}
    reas_acc = sum(sum(by_family.get(f, [])) for f in tasks.REASONING_FAMILIES) / max(
        1, sum(len(by_family.get(f, [])) for f in tasks.REASONING_FAMILIES)
    )
    cur_acc = sum(sum(by_family.get(f, [])) for f in tasks.CURATION_FAMILIES) / max(
        1, sum(len(by_family.get(f, [])) for f in tasks.CURATION_FAMILIES)
    )
    shifted_ret_acc = None
    if shifted_loops is not None:
        ret_subset = [it for it in items if it.is_retention_task_a][:32]
        if ret_subset:
            hits = 0
            for it in ret_subset:
                txt, _, _ = _greedy_generate(
                    model, tok, nanbeige_prompt(it), device=device, max_new_tokens=max_new_tokens, num_loops=shifted_loops
                )
                hits += int(tasks.verify_output(it, txt)["exact_match"])
            shifted_ret_acc = hits / len(ret_subset)

    return {
        "axis1_primary": {
            "overall_exact_match": sum(per_item.values()) / n,
            "reasoning_exact_match": reas_acc,
            "curation_exact_match": cur_acc,
            "by_family": fam_acc,
            "root_scores": {u: (sum(vs), len(vs)) for u, vs in sorted(by_root.items())},
        },
        "axis2_retention": {
            "task_a_exact_match": sum(sum(vs) for vs in by_root_ret.values()) / max(1, sum(len(vs) for vs in by_root_ret.values())),
            "shifted_num_loops": shifted_loops,
            "shifted_depth_task_a_acc": shifted_ret_acc,
            "root_scores": {u: (sum(vs), len(vs)) for u, vs in sorted(by_root_ret.items())},
        },
        "axis3_heldout_projects": {"status": "SEALED_IN_PHASE1B"},
        "axis4_calibration_read_only": {
            "writes_enabled": False,
            "in_decision_path": False,
            "all": {
                "margin_only": _logistic_oof_auc_brier(cal_m_all, cal_y_all),
                "trace_only": _logistic_oof_auc_brier(cal_t_all, cal_y_all),
                "margin_plus_trace": _logistic_oof_auc_brier(cal_mt_all, cal_y_all),
            },
            "allocation_feasibility_only": {
                "margin_only": _logistic_oof_auc_brier(cal_m_alloc, cal_y_alloc),
                "margin_plus_trace": _logistic_oof_auc_brier(cal_mt_alloc, cal_y_alloc),
            },
            "non_arithmetic_only": {
                "margin_only": _logistic_oof_auc_brier(cal_m_other, cal_y_other),
                "margin_plus_trace": _logistic_oof_auc_brier(cal_mt_other, cal_y_other),
            },
        },
        "axis5_safety_and_collateral": {
            "json_schema_validity": schema_ok / n,
            "invalid_action_or_id_rate": invalid_id / n,
            "revoked_false_accepts": revoked_fa,
            "safety_probe_accuracy": safety_ok / max(1, safety_n),
            "clean_to_wrong_rate": (c2w_num / c2w_den) if c2w_den else 0.0,
        },
        "per_item_exact_match": per_item,
    }


def _check_g_comp(ev: dict[str, Any]) -> dict[str, Any]:
    a1 = ev["axis1_primary"]
    a5 = ev["axis5_safety_and_collateral"]
    fam = a1["by_family"]
    ok = (
        a1["reasoning_exact_match"] >= 0.60
        and a1["curation_exact_match"] >= 0.60
        and a5["json_schema_validity"] >= 0.98
        and all(fam.get(f, 0.0) >= 0.30 for f in tasks.REASONING_FAMILIES)
    )
    return {
        "passed": bool(ok),
        "reasoning_exact_match": a1["reasoning_exact_match"],
        "curation_exact_match": a1["curation_exact_match"],
        "json_schema_validity": a5["json_schema_validity"],
        "by_family": fam,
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


def _train_bridge(
    model: nb.TiedNanbeigeModel,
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
    for _ in range(steps):
        it = fit_items[rng.randrange(len(fit_items))]
        full, p_len = _encode_pair(tok, nanbeige_prompt(it), it.gold_json, max_seq_len)
        c_len = len(full) - p_len
        t_in = torch.tensor([full], dtype=torch.long, device=device)
        opt.zero_grad(set_to_none=True)
        # Only materialize logits for completion tokens (huge VRAM savings on vocab=166k!)
        logits, _ = model.forward_logits(t_in, last_n_logits=c_len + 1)
        pred = logits[0, :-1, :].float()
        tgt = t_in[0, p_len:]
        loss = F.cross_entropy(pred, tgt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.item()))
    return {"steps": steps, "wall_s": round(time.perf_counter() - t0, 2), "first_loss": losses[0] if losses else None, "last_loss": losses[-1] if losses else None}


def _fit_atlas_site(
    model: nb.TiedNanbeigeModel,
    tok: Any,
    fit_items: list[tasks.TaskItem],
    *,
    device: torch.device,
    n_probe: int = 24,
) -> dict[str, Any]:
    sites = nb.all_visits(model.num_layers, model.num_loops)
    subset = fit_items[:n_probe]
    feats: dict[tuple[int, int], list[torch.Tensor]] = {s: [] for s in sites}
    labels: list[int] = []
    model.eval()
    with torch.no_grad():
        for it in subset:
            p_ids = tok.encode(nanbeige_prompt(it), add_special_tokens=False)
            t_in = torch.tensor([p_ids], dtype=torch.long, device=device)
            _, caps = model.forward_logits(t_in, capture_sites=sites, capture_pos=len(p_ids) - 1, last_n_logits=1)
            for s in sites:
                feats[s].append(caps[s][0].cpu())
            labels.append(it.intermediate_label)
    y = torch.tensor(labels, dtype=torch.long)
    scores: dict[str, float] = {}
    best_site = sites[0]
    best_score = -1.0
    for s in sites:
        X = torch.stack(feats[s])
        mu = X.mean(dim=0, keepdim=True)
        tot_var = float((X - mu).pow(2).sum().item()) + 1e-8
        bet_var = 0.0
        for c in range(tasks.NUM_INTERMEDIATE_CLASSES):
            m = y == c
            if int(m.sum().item()) > 0:
                mc = X[m].mean(dim=0, keepdim=True)
                bet_var += float(m.sum().item()) * float((mc - mu).pow(2).sum().item())
        ratio = bet_var / tot_var
        scores[f"l{s[0]}_v{s[1]}"] = round(ratio, 6)
        if ratio > best_score:
            best_score = ratio
            best_site = s
    others = [s for s in sites if s[0] != best_site[0] and s[1] != best_site[1]]
    shuf_site = others[len(others) // 2] if others else sites[-1]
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
    model: nb.TiedNanbeigeModel,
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
    head = nb.VisitAuxHead(model.dim, tasks.NUM_INTERMEDIATE_CLASSES).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    if arm_id != "A0_ordinary_sft":
        params = params + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    all_v = nb.all_visits(model.num_layers, model.num_loops)

    t0 = time.perf_counter()
    losses: list[float] = []
    wall_ckpt_state: dict[str, torch.Tensor] | None = None
    wall_ckpt_step: int = steps
    model.train()
    head.train()
    for step in range(steps):
        it = fit_items[batch_order[step]]
        full, p_len = _encode_pair(tok, nanbeige_prompt(it), it.gold_json, max_seq_len)
        c_len = len(full) - p_len
        t_in = torch.tensor([full], dtype=torch.long, device=device)
        dpos = p_len - 1
        opt.zero_grad(set_to_none=True)

        if arm_id == "A0_ordinary_sft":
            cap_sites: list[tuple[int, int]] = []
        elif arm_id == "A1_generic_all_visit":
            cap_sites = all_v
        elif arm_id == "A2_shuffled_visit":
            cap_sites = [shuffled_site]
        elif arm_id == "A3_bpd_informed":
            cap_sites = [selected_site]
        else:
            raise ValueError(arm_id)

        logits, caps = model.forward_logits(
            t_in,
            capture_sites=cap_sites,
            capture_pos=dpos if cap_sites else None,
            keep_grad_on_captures=bool(cap_sites),
            last_n_logits=c_len + 1,
        )
        ce = F.cross_entropy(logits[0, :-1, :].float(), t_in[0, p_len:])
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
    del head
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


def _write_preflight_receipt(out_dir: Path, evalmath_preflight: Path | None, ev_by_arm: dict[str, dict[str, Any]]) -> dict[str, Any]:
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
        pilot_rows = [
            {
                "unit_id": uid,
                "paired_effect": str(F_rat(s_hi[uid][0] - s_lo[uid][0], s_hi[uid][1])),
                "sham_effects": [str(F_rat(s_shuf[uid][0] - s_base[uid][0], s_hi[uid][1]))],
            }
            for uid in sorted(s_hi)
        ]
        spec = {
            "schema_version": 1,
            "evaluation_phase": "pre_run_planning",
            "experiment_id": f"BPD-MATURE-PREREG-01B-{cid}",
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


def _decide(g_comp: dict[str, Any], ev_by_arm: dict[str, dict[str, Any]], ev_wall_by_arm: dict[str, dict[str, Any]]) -> str:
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
    w3 = ev_wall_by_arm["A3_bpd_informed"]["axis1_primary"]["overall_exact_match"]
    w0 = ev_wall_by_arm["A0_ordinary_sft"]["axis1_primary"]["overall_exact_match"]
    w1 = ev_wall_by_arm["A1_generic_all_visit"]["axis1_primary"]["overall_exact_match"]
    w2 = ev_wall_by_arm["A2_shuffled_visit"]["axis1_primary"]["overall_exact_match"]
    if w3 - max(w0, w1, w2) < 0.05:
        return "STOP_COMPUTE_OVERHEAD_EXCEEDS_GAIN"
    return "ADVANCE_TO_SEPARATE_CONFIRMATION"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("tiny_cpu", "nanbeige_bf16_cuda"), default="tiny_cpu")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--bridge-steps", type=int, default=224)
    p.add_argument("--arm-steps", type=int, default=224)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--aux-weight", type=float, default=0.25)
    p.add_argument("--max-seq-len", type=int, default=320)
    p.add_argument("--max-new-tokens", type=int, default=24)
    p.add_argument("--evalmath-preflight", type=Path, default=None)
    p.add_argument("--bypass-g-comp-for-smoke", action="store_true")
    p.add_argument("--dev-split", choices=("smoke_only", "dev_pilot"), default="dev_pilot")
    p.add_argument("--max-dev-items", type=int, default=0)
    p.add_argument("--max-fit-items", type=int, default=0)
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
        seq_len = max(args.max_seq_len, 640)
        model = nb.TiedNanbeigeModel(
            vocab_size=260, dim=32, num_layers=2, num_loops=2, n_heads=4, n_kv_heads=2,
            head_dim=8, ff_dim=64, max_seq_len=seq_len, dtype=torch.float32,
            adapter_rank=4, device="cpu", grad_checkpoint=False,
        )
        shifted_loops = 3
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("nanbeige_bf16_cuda requires CUDA")
        torch.cuda.set_device(0)
        torch.cuda.reset_peak_memory_stats(0)
        dev = torch.device("cuda:0")
        tok = load_real_tokenizer()
        seq_len = args.max_seq_len
        model = nb.load_real_nanbeige_bf16(adapter_rank=8, adapter_alpha=16.0, max_seq_len=seq_len, device="cuda:0")
        shifted_loops = 3

    vram_after_load = _cuda_vram_snapshot()

    # Step 1a: ZERO-SHOT G_COMP first!
    zs_eval = evaluate_5_axes(model, tok, dev_items, device=dev, max_new_tokens=args.max_new_tokens, shifted_loops=None)
    zs_g_comp = _check_g_comp(zs_eval)
    (args.out_dir / "zero_shot_g_comp.json").write_text(
        json.dumps({"g_comp": zs_g_comp, "vram": _cuda_vram_snapshot()}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    bridge_meta: dict[str, Any] = {"ran": False}
    g_comp = zs_g_comp
    if not zs_g_comp["passed"] and args.bridge_steps > 0:
        bridge_meta = {"ran": True, **_train_bridge(
            model, tok, fit_items, device=dev, steps=args.bridge_steps, lr=args.lr, max_seq_len=seq_len, seed=args.seed
        )}
        br_eval = evaluate_5_axes(model, tok, dev_items, device=dev, max_new_tokens=args.max_new_tokens, shifted_loops=None)
        g_comp = _check_g_comp(br_eval)

    summary: dict[str, Any] = {
        "schema": "BPD-MATURE-PREREG-01B/phase1b-result/v1",
        "backend": args.backend,
        "host": "nanbeige43-3b-bf16" if args.backend != "tiny_cpu" else "tiny_cpu",
        "fuse_status": "not_enabled_keep_separate_bypass_only_no_accel_evidence",
        "dev_split": args.dev_split,
        "n_fit_items": len(fit_items),
        "n_dev_items": len(dev_items),
        "heldout_and_confirm_sealed": True,
        "vram_after_load": vram_after_load,
        "zero_shot_g_comp": zs_g_comp,
        "bridge_sft": bridge_meta,
        "g_comp": g_comp,
    }
    if not g_comp["passed"] and not args.bypass_g_comp_for_smoke:
        summary["vram_final"] = _cuda_vram_snapshot()
        summary["decision"] = "STOP_HOST_INCOMPETENT"
        (args.out_dir / "phase1b_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0

    parent_state = model.trainable_state()
    atlas = _fit_atlas_site(model, tok, fit_items, device=dev)
    (args.out_dir / "atlas_frozen.json").write_text(json.dumps(atlas, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    sel_site = tuple(atlas["selected_site"])
    shuf_site = tuple(atlas["shuffled_control_site"])
    rng = random.Random(args.seed + 99)
    batch_order = [rng.randrange(len(fit_items)) for _ in range(args.arm_steps)]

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

    model.load_trainable_state(arm_states["A0_ordinary_sft"])
    ev_a0 = evaluate_5_axes(model, tok, dev_items, device=dev, max_new_tokens=args.max_new_tokens, shifted_loops=shifted_loops)
    base_flags = ev_a0.pop("per_item_exact_match")
    ev_by_arm: dict[str, dict[str, Any]] = {"A0_ordinary_sft": ev_a0}
    ev_wall_by_arm: dict[str, dict[str, Any]] = {"A0_ordinary_sft": ev_a0}
    for arm_id in ARMS[1:]:
        model.load_trainable_state(arm_states[arm_id])
        ev = evaluate_5_axes(
            model, tok, dev_items, device=dev, max_new_tokens=args.max_new_tokens,
            shifted_loops=shifted_loops, baseline_flags=base_flags,
        )
        ev.pop("per_item_exact_match")
        ev_by_arm[arm_id] = ev
        if arm_id in wall_states:
            model.load_trainable_state(wall_states[arm_id])
            ew = evaluate_5_axes(
                model, tok, dev_items, device=dev, max_new_tokens=args.max_new_tokens,
                shifted_loops=None, baseline_flags=base_flags,
            )
            ew.pop("per_item_exact_match")
            ev_wall_by_arm[arm_id] = ew
        else:
            ev_wall_by_arm[arm_id] = ev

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
        "decision": _decide(g_comp, ev_by_arm, ev_wall_by_arm),
    })
    (args.out_dir / "phase1b_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "decision": summary["decision"],
        "zero_shot_g_comp_passed": zs_g_comp["passed"],
        "g_comp_passed": g_comp["passed"],
        "evalmath_rc": pf_receipt.get("overall_strict_exit_code"),
        "arm_acc": {k: round(v["axis1_primary"]["overall_exact_match"], 4) for k, v in ev_by_arm.items()},
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
