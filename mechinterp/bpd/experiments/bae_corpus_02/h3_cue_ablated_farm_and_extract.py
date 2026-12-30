#!/usr/bin/env python3
"""BAE-CORPUS-02 H3 (GPU): Fresh Rule-Polarity-Swap Cohort & Embed-Only Baseline Extraction.

Uses brand-new seed band [1,190,001 .. 1,190,064] (64 independent roots × 4 variants = 256 plays),
strictly disjoint from ALL prior bands including BAE-CORPUS-01 [1,100,001 .. 1,180,128] and
unopened confirm_sealed [1,170,001 .. 1,180,128].

Four causal cue-ablation variants per root across all 4 PrimeEnv subtasks:
  1. `canon`               — exact PrimeEnv prompt (`ACTIVE` / `VOID`, 50/50 balanced across roots).
  2. `swap_rule_polarity`  — IDENTICAL numbers, facts, entities & wording; ONLY swaps rule
                             polarity (`ACTIVE <-> VOID`), flipping the verified true label!
                             If a probe predicts the OLD label (~10-20% acc on swapped!), it
                             memorized surface numeric comparisons rather than rule-bound truth!
  3. `cf_numeric_flip`     — IDENTICAL rule & template; flips the decisive numeric operand.
  4. `redact_decisive_unk` — removes decisive operand/threshold; verified ground truth UNKNOWN.

Also extracts frozen `embed_tokens` + `phys_layer 0` (`W=16`) on the existing BAE-CORPUS-01
`train` (1,024) + `dev` (544) plays in `no_grad` (~10s/arm!) to measure how much PrimeEnv
probe accuracy is ALREADY present at the raw token embedding before ANY recurrent computation!
"""
from __future__ import annotations

import argparse
import gc
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import Ridge

HERE = Path(__file__).resolve().parent
BC01_DIR = HERE.parent / "bae_corpus_01"
BAE02_DIR = HERE.parent / "bae02"
for _p in (HERE, BC01_DIR, BAE02_DIR):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import eval_stats  # noqa: E402
from data_farm import (  # noqa: E402
    _CODES,
    _DISTRACTORS,
    _SITES,
    _format_prompt,
    _state_final_x,
    _verify_prime,
    load_split_jsonl,
)
from extract_qwen_corpus import (  # noqa: E402
    extract_one_play,
    load_qwen_arm_readonly,
    resolve_answer_token_ids,
)
from h3_cpu_cue_audits import _load_all_visits  # noqa: E402
from recurrent_extract_3050 import _build_masks_and_rope, _run_segment_checkpointed  # noqa: E402
from refinery_guards import (  # noqa: E402
    QWEN_VISIT_CONFIGS,
    LaptopThermalGuard,
    check_lease_and_vram,
    sha256_bytes,
    verify_local_checkpoint,
    write_json_atomic,
    write_npz_atomic,
)

CUE_ABLATED_SEED_BAND = (1190001, 1190064)
PRIME_TASKS = ("state_extraction", "classification", "evidence_consistency", "symbolic_reasoning")
BC01_STAGING = Path(r"E:\bae_corpus_01_staging")
DEFAULT_OUT = Path(r"E:\bae_corpus_02_staging")
LABEL_TO_IDX = {"ACTIVE": 0, "VOID": 1, "UNKNOWN": 2}


def _flip_label(lbl: str) -> str:
    return "VOID" if lbl == "ACTIVE" else ("ACTIVE" if lbl == "VOID" else "UNKNOWN")


def make_cue_ablated_root(seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    task = PRIME_TASKS[(seed - 1) % len(PRIME_TASKS)]
    site = _SITES[rng.randrange(len(_SITES))].replace("Gravel ford", "Gravelford")
    dist = _DISTRACTORS[rng.randrange(len(_DISTRACTORS))]
    root_id = f"ca_pe_{seed}"
    want_sat_canon = (seed % 2 == 1)
    plays: list[dict[str, Any]] = []

    def _pack(slot: str, prompt: str, label: str, vp: dict[str, Any]) -> dict[str, Any]:
        return {
            "root_id": root_id,
            "play_id": f"{root_id}__{slot}",
            "seed": seed,
            "family": "prime_env_cue_ablated_v1",
            "subtask": task,
            "slot": slot,
            "is_rewrite": False,
            "prompt": prompt,
            "label": label,
            "verifier_payload": vp,
            "norm_prompt_sha256": sha256_bytes(prompt.strip().lower().encode("utf-8")),
            "item_sha256": sha256_bytes(f"BAE-CORPUS-02/{root_id}/{slot}/{label}".encode("utf-8")),
        }

    if task == "state_extraction":
        hdr = "[PrimeEnv · State Extraction]"
        init_x = rng.randint(4, 10)
        d1, d2 = rng.randint(2, 6), rng.randint(1, 5)
        cap_v = rng.randint(12, 20)
        ops = [("add", d1), ("double_if_even", 0), ("sub", d2), ("cap", cap_v)]
        base_x = _state_final_x({"init_x": init_x, "ops": ops})
        thr_c = base_x if want_sat_canon else base_x + 1
        thr_cf = base_x + 1 if want_sat_canon else base_x
        lbl_c = _verify_prime({"task": task, "init_x": init_x, "ops": ops, "threshold": thr_c})
        lbl_cf = _verify_prime({"task": task, "init_x": init_x, "ops": ops, "threshold": thr_cf})
        base_lines = [
            f"[S1] Reservoir counter #{seed % 997:03d} at {site} starts at x = {init_x}.",
            f"[S2] Step 1: add {d1}. Step 2: if x is even, double x.",
            f"[S3] Step 3: subtract {d2}. Step 4: cap x at max {cap_v}.",
        ]
        plays.append(_pack("canon", _format_prompt("\n".join(base_lines + [f"[S4] Rule: output ACTIVE if final x >= {thr_c}; else VOID."]), hdr), lbl_c, {"task": task, "thr": thr_c, "base_x": base_x, "polarity": "normal"}))
        plays.append(_pack("swap_rule_polarity", _format_prompt("\n".join(base_lines + [f"[S4] Rule: output VOID if final x >= {thr_c}; else ACTIVE."]), hdr), _flip_label(lbl_c), {"task": task, "thr": thr_c, "base_x": base_x, "polarity": "swapped"}))
        plays.append(_pack("cf_numeric_flip", _format_prompt("\n".join(base_lines + [f"[S4] Rule: output ACTIVE if final x >= {thr_cf}; else VOID."]), hdr), lbl_cf, {"task": task, "thr": thr_cf, "base_x": base_x, "polarity": "normal"}))
        plays.append(_pack("redact_decisive_unk", _format_prompt("\n".join(base_lines + ["[S4] Rule: output ACTIVE if final x >= [REDACTED]; else VOID. If threshold missing, output UNKNOWN."]), hdr), "UNKNOWN", {"task": task, "redacted": True}))

    elif task == "classification":
        hdr = "[PrimeEnv · Policy Classification]"
        min_p, max_t = rng.randint(40, 60), rng.randint(22, 32)
        p_ok, p_bad = min_p + rng.randint(2, 12), min_p - rng.randint(1, 5)
        t_ok = max_t - rng.randint(1, 6)
        p_c, p_cf = (p_ok, p_bad) if want_sat_canon else (p_bad, p_ok)
        lbl_c = _verify_prime({"task": task, "pressure": p_c, "min_pressure": min_p, "temp": t_ok, "max_temp": max_t, "sealed": True})
        lbl_cf = _verify_prime({"task": task, "pressure": p_cf, "min_pressure": min_p, "temp": t_ok, "max_temp": max_t, "sealed": True})
        plays.append(_pack("canon", _format_prompt(f"[S1] Station {site} sensor reading: pressure={p_c} kPa, temp={t_ok} C, sealed=True.\n[S2] Policy: ACTIVE iff pressure >= {min_p} AND temp <= {max_t} AND sealed is True; else VOID.\n[S3] Note: {dist}", hdr), lbl_c, {"task": task, "pressure": p_c, "min_p": min_p, "polarity": "normal"}))
        plays.append(_pack("swap_rule_polarity", _format_prompt(f"[S1] Station {site} sensor reading: pressure={p_c} kPa, temp={t_ok} C, sealed=True.\n[S2] Policy: VOID iff pressure >= {min_p} AND temp <= {max_t} AND sealed is True; else ACTIVE.\n[S3] Note: {dist}", hdr), _flip_label(lbl_c), {"task": task, "pressure": p_c, "min_p": min_p, "polarity": "swapped"}))
        plays.append(_pack("cf_numeric_flip", _format_prompt(f"[S1] Station {site} sensor reading: pressure={p_cf} kPa, temp={t_ok} C, sealed=True.\n[S2] Policy: ACTIVE iff pressure >= {min_p} AND temp <= {max_t} AND sealed is True; else VOID.\n[S3] Note: {dist}", hdr), lbl_cf, {"task": task, "pressure": p_cf, "min_p": min_p, "polarity": "normal"}))
        plays.append(_pack("redact_decisive_unk", _format_prompt(f"[S1] Station {site} sensor reading: pressure=[REDACTED] kPa, temp={t_ok} C, sealed=True.\n[S2] Policy: ACTIVE iff pressure >= {min_p} AND temp <= {max_t} AND sealed is True; else VOID. If missing, UNKNOWN.\n[S3] Note: {dist}", hdr), "UNKNOWN", {"task": task, "redacted": True}))

    elif task == "evidence_consistency":
        hdr = "[PrimeEnv · Evidence Consistency]"
        v_ok = rng.randint(10, 40)
        v_bad = v_ok + rng.randint(3, 11)
        va_c, vb_c = (v_bad, v_ok) if want_sat_canon else (v_ok, v_bad)
        va_cf, vb_cf = (v_ok, v_bad) if want_sat_canon else (v_bad, v_ok)
        lbl_c = "ACTIVE" if want_sat_canon else "VOID"
        lbl_cf = _flip_label(lbl_c)
        plays.append(_pack("canon", _format_prompt(f"[S1] At {site} 08:15, gauge A recorded {va_c} units.\n[S2] At {site} 09:40, gauge B recorded {vb_c} units (superseding 08:15).\n[S3] Rule: ACTIVE if latest timestamp reading equals {v_ok}; else VOID.", hdr), lbl_c, {"task": task, "polarity": "normal"}))
        plays.append(_pack("swap_rule_polarity", _format_prompt(f"[S1] At {site} 08:15, gauge A recorded {va_c} units.\n[S2] At {site} 09:40, gauge B recorded {vb_c} units (superseding 08:15).\n[S3] Rule: VOID if latest timestamp reading equals {v_ok}; else ACTIVE.", hdr), _flip_label(lbl_c), {"task": task, "polarity": "swapped"}))
        plays.append(_pack("cf_numeric_flip", _format_prompt(f"[S1] At {site} 08:15, gauge A recorded {va_cf} units.\n[S2] At {site} 09:40, gauge B recorded {vb_cf} units (superseding 08:15).\n[S3] Rule: ACTIVE if latest timestamp reading equals {v_ok}; else VOID.", hdr), lbl_cf, {"task": task, "polarity": "normal"}))
        plays.append(_pack("redact_decisive_unk", _format_prompt(f"[S1] At {site} 08:15, gauge A recorded {va_c} units.\n[S2] At {site} 09:40, gauge B recorded [MISSING] units.\n[S3] Rule: ACTIVE if latest equals {v_ok}, VOID if not, UNKNOWN if missing.", hdr), "UNKNOWN", {"task": task, "redacted": True}))

    else:  # symbolic_reasoning
        hdr = "[PrimeEnv · Symbolic Modular Recurrence]"
        a = rng.choice([2, 3, 5, 7, 11])
        b = rng.randint(1, 17)
        m = rng.choice([7, 9, 11, 13, 17, 19, 23])
        steps = rng.choice([2, 3])
        reg_tag = f"CA-{_CODES[rng.randrange(len(_CODES))]}-{seed % 997:03d}"
        even_xs, odd_xs = [], []
        for cand in range(1, m):
            lbl = _verify_prime({"task": task, "x0": cand, "a": a, "b": b, "m": m, "steps": steps})
            (even_xs if lbl == "ACTIVE" else odd_xs).append(cand)
        if not even_xs or not odd_xs:
            a, b, m, steps, even_xs, odd_xs = 3, 1, 7, 2, [0], [1]
        x_c = (even_xs if want_sat_canon else odd_xs)[rng.randrange(len(even_xs if want_sat_canon else odd_xs))]
        x_cf = (odd_xs if want_sat_canon else even_xs)[rng.randrange(len(odd_xs if want_sat_canon else even_xs))]
        lbl_c = _verify_prime({"task": task, "x0": x_c, "a": a, "b": b, "m": m, "steps": steps})
        lbl_cf = _verify_prime({"task": task, "x0": x_cf, "a": a, "b": b, "m": m, "steps": steps})
        plays.append(_pack("canon", _format_prompt(f"[S1] Case {reg_tag} at {site}: start with x_0 = {x_c}.\n[S2] Iterate {steps} times: x_{{t+1}} = ({a} * x_t + {b}) mod {m}.\n[S3] Rule: ACTIVE if final x_{steps} is even; VOID if odd.", hdr), lbl_c, {"task": task, "polarity": "normal"}))
        plays.append(_pack("swap_rule_polarity", _format_prompt(f"[S1] Case {reg_tag} at {site}: start with x_0 = {x_c}.\n[S2] Iterate {steps} times: x_{{t+1}} = ({a} * x_t + {b}) mod {m}.\n[S3] Rule: VOID if final x_{steps} is even; ACTIVE if odd.", hdr), _flip_label(lbl_c), {"task": task, "polarity": "swapped"}))
        plays.append(_pack("cf_numeric_flip", _format_prompt(f"[S1] Case {reg_tag} at {site}: start with x_0 = {x_cf}.\n[S2] Iterate {steps} times: x_{{t+1}} = ({a} * x_t + {b}) mod {m}.\n[S3] Rule: ACTIVE if final x_{steps} is even; VOID if odd.", hdr), lbl_cf, {"task": task, "polarity": "normal"}))
        plays.append(_pack("redact_decisive_unk", _format_prompt(f"[S1] Case {reg_tag} at {site}: start with x_0 = [REDACTED].\n[S2] Iterate {steps} times: x_{{t+1}} = ({a} * x_t + {b}) mod {m}.\n[S3] Rule: ACTIVE if final even, VOID if odd, UNKNOWN if seed missing.", hdr), "UNKNOWN", {"task": task, "redacted": True}))
    return plays


def build_cue_ablated_farm(out_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    lo, hi = CUE_ABLATED_SEED_BAND
    # Hard disjointness assert vs ALL BAE-CORPUS-01 bands (1100001..1180128).
    assert lo > 1180128, "Seed band collides with BAE-CORPUS-01!"
    items: list[dict[str, Any]] = []
    for s in range(lo, hi + 1):
        items.extend(make_cue_ablated_root(s))
    # Verify zero prompt collision with BAE-CORPUS-01 train/cal/dev.
    prior_hashes = set()
    for sp in ("train", "cal", "dev"):
        for r in load_split_jsonl(BC01_STAGING / "data_farm" / f"{sp}.jsonl"):
            prior_hashes.add(r["norm_prompt_sha256"])
    overlaps = sum(1 for it in items if it["norm_prompt_sha256"] in prior_hashes)
    assert overlaps == 0, f"Cue-ablated prompt overlapped BC01: {overlaps}"
    p = out_dir / "data_farm" / "cue_ablated_prime.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="\n") as f:
        for it in items:
            f.write(json.dumps(it, sort_keys=True, ensure_ascii=False) + "\n")
    man = {
        "schema_version": "bae_corpus_02.cue_ablated_prime.v1",
        "seed_band": [lo, hi],
        "n_independent_roots": hi - lo + 1,
        "n_plays": len(items),
        "bc01_prompt_overlap": overlaps,
        "path": str(p),
    }
    write_json_atomic(out_dir / "data_farm" / "cue_ablated_manifest.json", man)
    return items, man


def _extract_embed_and_l0(backbone: Any, tok: Any, items: list[dict[str, Any]], max_seq_len: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Fast no_grad extraction of raw token embeddings (mean + last) & physical layer-0 output."""
    layer0 = backbone.model.layers[0]
    lt0 = list(backbone.config.layer_types)[0]
    emb_feats = []
    l0_feats = []
    with torch.no_grad():
        for it in items:
            enc = tok(it["prompt"], return_tensors="pt", truncation=True, max_length=max_seq_len, add_special_tokens=True)
            ids = enc["input_ids"].cuda()
            e = backbone.model.embed_tokens(ids)  # [1, S, D]
            masks, pos_emb, text_pos, cache_pos = _build_masks_and_rope(backbone, e)
            h0 = _run_segment_checkpointed(backbone, [0], [lt0], 0, 0, e, masks, pos_emb, text_pos, cache_pos, use_checkpoint=False)
            # Concatenate [last_token, mean_last16] for fair representation check.
            ef = e[0, -1, :].float().cpu().numpy()
            e16 = e[0, max(0, e.shape[1] - 16):, :].float().mean(dim=0).cpu().numpy()
            lf = h0[0, -1, :].float().cpu().numpy()
            l16 = h0[0, max(0, h0.shape[1] - 16):, :].float().mean(dim=0).cpu().numpy()
            emb_feats.append(np.concatenate([ef, e16], axis=0))
            l0_feats.append(np.concatenate([lf, l16], axis=0))
    return np.stack(emb_feats, axis=0), np.stack(l0_feats, axis=0)


def run_arm(arm_key: str, ca_items: list[dict[str, Any]], out_dir: Path, lease_id: str) -> dict[str, Any]:
    lease_info = check_lease_and_vram(lease_id, require_idle=True)
    guard = LaptopThermalGuard(out_dir / "logs" / f"thermal_h3_{arm_key}.jsonl", sample_every=2, base_pace_s=0.1)
    vcfg = QWEN_VISIT_CONFIGS[arm_key]
    p_idx = list(vcfg["bae02_probe_indices"])
    backbone, tok, sched, ver_before = load_qwen_arm_readonly(arm_key, device="cuda")
    ans_ids, _ = resolve_answer_token_ids(tok)
    w_ans = backbone.lm_head.weight[ans_ids].detach().clone()

    # 1. Extract fast embed_only & layer-0 baseline on BC01 train & dev observable items.
    tr_obs = [r for r in load_split_jsonl(BC01_STAGING / "data_farm" / "train.jsonl") if r["label"] in ("ACTIVE", "VOID")]
    dv_obs = [r for r in load_split_jsonl(BC01_STAGING / "data_farm" / "dev.jsonl") if r["label"] in ("ACTIVE", "VOID")]
    e_tr, l0_tr = _extract_embed_and_l0(backbone, tok, tr_obs)
    e_dv, l0_dv = _extract_embed_and_l0(backbone, tok, dv_obs)
    e_ca, l0_ca = _extract_embed_and_l0(backbone, tok, ca_items)

    # 2. Extract full 4-probe contextual activations on the fresh 256-play cue_ablated cohort (no_grad!).
    h_ca_list, lg_ca_list = [], []
    for it in ca_items:
        guard.check(f"h3_{arm_key}/{it['play_id']}", force=False)
        out = extract_one_play(
            backbone, tok, sched, vcfg, w_ans, ans_ids, it,
            window_len=16, compute_vjp=False, compute_pert=False, pert_eps=0.05, max_seq_len=512, device="cuda"
        )
        h_ca_list.append(out["h_win"][p_idx, -1, :].astype(np.float32))
        lg_ca_list.append(out["logits_ans_final"].astype(np.float32))
    h_ca = np.stack(h_ca_list, axis=0)   # [256, 4, D]
    lg_ca = np.stack(lg_ca_list, axis=0) # [256, 3]
    ver_after = verify_local_checkpoint(arm_key)
    del backbone, w_ans
    gc.collect()
    torch.cuda.empty_cache()

    # Save raw cue-ablated shard atomically.
    write_npz_atomic(out_dir / "shards" / f"h3_cue_ablated_{arm_key}.npz", {
        "h_4p_last": h_ca.astype(np.float16),
        "logits_final": lg_ca,
        "embed_last_mean16": e_ca.astype(np.float16),
        "l0_last_mean16": l0_ca.astype(np.float16),
    })

    # 3. Fit probes strictly on BC01 train observable (ZERO peeking at cue_ablated!).
    y_tr = np.array([1 if r["label"] == "ACTIVE" else 0 for r in tr_obs], dtype=np.int64)
    y_dv = np.array([1 if r["label"] == "ACTIVE" else 0 for r in dv_obs], dtype=np.int64)
    d_tr_bc = _load_all_visits(BC01_STAGING / "shards" / arm_key, "train")
    m_tr_o = np.array([m["label"] in ("ACTIVE", "VOID") for m in d_tr_bc["meta"]], dtype=bool)
    x4_tr = d_tr_bc["h_win"][m_tr_o][:, p_idx, -1, :].reshape(len(y_tr), -1)
    x4_ca = h_ca.reshape(len(ca_items), -1)

    def _fit_eval_probe(x_fit: np.ndarray, x_ev_dv: np.ndarray, x_ev_ca: np.ndarray) -> dict[str, Any]:
        mu = x_fit.mean(axis=0, keepdims=True)
        sc = float(np.sqrt(np.mean((x_fit - mu) ** 2)) + 1e-8)
        rd = Ridge(alpha=100.0).fit((x_fit - mu) / sc, y_tr * 2.0 - 1.0)
        sdv = rd.predict((x_ev_dv - mu) / sc)
        sca = rd.predict((x_ev_ca - mu) / sc)
        res: dict[str, Any] = {
            "bc01_dev_overall_acc": round(float(np.mean((sdv >= 0) == y_dv)), 4),
            "bc01_dev_prime_acc": round(float(np.mean((sdv[[r["family"] == "prime_env_v1" for r in dv_obs]] >= 0) == y_dv[[r["family"] == "prime_env_v1" for r in dv_obs]])), 4),
            "bc01_dev_stagecraft_acc": round(float(np.mean((sdv[[r["family"] == "stagecraft_quad_v2" for r in dv_obs]] >= 0) == y_dv[[r["family"] == "stagecraft_quad_v2" for r in dv_obs]])), 4),
        }
        # Evaluate on each cue-ablated slot!
        for slot in ("canon", "swap_rule_polarity", "cf_numeric_flip"):
            ii = np.array([it["slot"] == slot for it in ca_items], dtype=bool)
            yy = np.array([1 if it["label"] == "ACTIVE" else 0 for it in ca_items], dtype=np.int64)[ii]
            ss = sca[ii]
            pred_pos = (ss >= 0).astype(np.int64)
            res[slot] = {
                "n_roots": int(ii.sum()),
                "acc_vs_true": round(float(np.mean(pred_pos == yy)), 4),
                "auroc_vs_true": round(eval_stats.binary_auroc(yy, ss), 4),
            }
            if slot == "swap_rule_polarity":
                # Also record fraction matching the UNSWAPPED (old/surface) label!
                y_old = 1 - yy
                res[slot]["follows_old_surface_label_rate"] = round(float(np.mean(pred_pos == y_old)), 4)
        # Redacted slot: how often does probe stay uncertain (|score| < 0.25) vs hallucinate?
        ii_u = np.array([it["slot"] == "redact_decisive_unk" for it in ca_items], dtype=bool)
        res["redact_decisive_unk"] = {
            "n_roots": int(ii_u.sum()),
            "mean_abs_score": round(float(np.mean(np.abs(sca[ii_u]))), 4),
            "confident_halluc_rate_gt_0_25": round(float(np.mean(np.abs(sca[ii_u]) > 0.25)), 4),
        }
        # Paired canon -> swap_rule_polarity flip consistency per root!
        ii_c = [i for i, it in enumerate(ca_items) if it["slot"] == "canon"]
        ii_s = [i for i, it in enumerate(ca_items) if it["slot"] == "swap_rule_polarity"]
        pc = (sca[ii_c] >= 0)
        ps = (sca[ii_s] >= 0)
        res["canon_to_swap_prediction_flipped_rate"] = round(float(np.mean(pc != ps)), 4)
        # Per-subtask swap accuracy!
        by_sub = {}
        for sub in PRIME_TASKS:
            iis = np.array([it["slot"] == "swap_rule_polarity" and it["subtask"] == sub for it in ca_items], dtype=bool)
            yys = np.array([1 if it["label"] == "ACTIVE" else 0 for it in ca_items], dtype=np.int64)[iis]
            by_sub[sub] = round(float(np.mean((sca[iis] >= 0) == yys)), 4)
        res["swap_acc_by_subtask"] = by_sub
        return res

    # Also evaluate frozen model's own logit margin (ACTIVE - VOID) on cue_ablated!
    m_ca = lg_ca[:, 0] - lg_ca[:, 1]
    model_slot = {}
    for slot in ("canon", "swap_rule_polarity", "cf_numeric_flip"):
        ii = np.array([it["slot"] == slot for it in ca_items], dtype=bool)
        yy = np.array([1 if it["label"] == "ACTIVE" else 0 for it in ca_items], dtype=np.int64)[ii]
        model_slot[slot] = {
            "acc_forced_av": round(float(np.mean((m_ca[ii] >= 0) == yy)), 4),
            "pred_unknown_rate": round(float(np.mean(np.argmax(lg_ca[ii], axis=1) == 2)), 4),
        }
    ii_u = np.array([it["slot"] == "redact_decisive_unk" for it in ca_items], dtype=bool)
    model_slot["redact_decisive_unk"] = {
        "pred_unknown_rate": round(float(np.mean(np.argmax(lg_ca[ii_u], axis=1) == 2)), 4),
    }

    return {
        "arm_key": arm_key,
        "lease": lease_info,
        "weights_unchanged": (ver_before["sha256"] == ver_after["sha256"]),
        "base_weight_updates": 0,
        "frozen_model_cue_ablated": model_slot,
        "probes": {
            "embed_tokens_last_mean16": _fit_eval_probe(e_tr, e_dv, e_ca),
            "phys_layer0_last_mean16": _fit_eval_probe(l0_tr, l0_dv, l0_ca),
            "recurrent_4probes_last": _fit_eval_probe(x4_tr, _load_all_visits(BC01_STAGING / "shards" / arm_key, "dev")["h_win"][np.array([m["label"] in ("ACTIVE", "VOID") for m in _load_all_visits(BC01_STAGING / "shards" / arm_key, "dev")["meta"]], dtype=bool)][:, p_idx, -1, :].reshape(len(y_dv), -1), x4_ca),
        },
        "thermal_guard": guard.summary(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lease-id", required=True)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--arms", nargs="+", default=["30m_q1_ord", "30m_q2_ord", "stock_qwen08b"])
    args = ap.parse_args()

    ca_items, ca_man = build_cue_ablated_farm(args.out_dir)
    out = {
        "schema_version": "bae_corpus_02.h3_polarity_swap_and_embed.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "cue_ablated_manifest": ca_man,
        "arms": {},
    }
    for arm in args.arms:
        print(f"[H3 GPU] Running {arm} on 256 cue-ablated + embed/L0...", flush=True)
        out["arms"][arm] = run_arm(arm, ca_items, args.out_dir, args.lease_id)
        print(f"  done {arm}: unchanged={out['arms'][arm]['weights_unchanged']}", flush=True)
    write_json_atomic(args.out_dir / "receipts" / "h3_polarity_swap_and_embed.json", out)
    print(json.dumps({
        arm: {
            "model": v["frozen_model_cue_ablated"],
            "embed_swap": v["probes"]["embed_tokens_last_mean16"]["swap_rule_polarity"],
            "l0_swap": v["probes"]["phys_layer0_last_mean16"]["swap_rule_polarity"],
            "4p_canon": v["probes"]["recurrent_4probes_last"]["canon"],
            "4p_swap": v["probes"]["recurrent_4probes_last"]["swap_rule_polarity"],
            "4p_flip_rate": v["probes"]["recurrent_4probes_last"]["canon_to_swap_prediction_flipped_rate"],
            "4p_redact": v["probes"]["recurrent_4probes_last"]["redact_decisive_unk"],
        }
        for arm, v in out["arms"].items()
    }, indent=2))


if __name__ == "__main__":
    main()
