#!/usr/bin/env python3
"""Phase 0 Physics & Competence Probe on `dev` ONLY (`sealed_reads == 0`).

Probes BOTH trained recurrent architectures before locking `PREREGISTRATION.json`:
  1. Trained Qwen3.5-0.8B `100M_Q2_ord` (`P4 ((A4)^2 B4 M4)^2 C8`, 44 visits, 5 repeatable 4-layer stages)
  2. Trained Aleph-A-1B (`s1_500m_rem_2k` + `scale06_ordinary_5m` adapter, `ALEPH_SCHEDULE_R2`, 24 visits, 5 repeatable 2-layer stages)

Measures on `dev` (`40` roots / `80` plays across `F1..F5`):
  - Full-depth competence overall and per family
  - Exact cross-occurrence residual physics (`cos`, `alpha_opt`, `err_u1`, `err_opt`) per stage AND per layer
  - Live in-model accuracy & exact agreement when unconditionally applying `SKIP` vs `REUSE(1.0)` vs `REUSE(alpha*)`
    to each individual repeated stage AND multi-stage combinations!
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from caterpillar_cache_01.aleph_caterpillar_runner import (
    ALEPH_REPEATABLE_NAMES,
    EXPECTED_ALEPH_PARENT_SHA,
    EXPECTED_SCALE06_ADAPTER_SHA,
    AlephCaterpillarRunner,
)
from caterpillar_cache_01.cohorts import FAMILIES, generate_cf5_cohorts, generate_kv_json_suite
from caterpillar_cache_01.qwen_caterpillar_runner import (
    EXPECTED_QWEN_SHAS,
    REPEATABLE_NAMES,
    QwenQ2CaterpillarRunner,
)

QWEN_CKPT = Path(r"D:\deli_overlay_02_ckpts\100M_Q2_ord")
QWEN_TOK = Path.home() / ".gemini/antigravity/scratch/bpd_holonomy_recon_02_cache/stock_qwen08b"
ALEPH_PARENT = Path(r"D:\aleph-500m-npu-work\checkpoints\exports\phase10_silico_overnight_20261223\s1_500m_rem_2k\final_step11344\s1_500m_rem_2k_final_step11344_weights.safetensors")
ALEPH_ADAPTER = Path.home() / ".gemini/antigravity/scratch/aleph_sft_scale_06/runs/ordinary_5m/scale06_ordinary_5m_final.safetensors"
ALEPH_TOK = Path(r"D:\aleph-11b-eval\aleph_a_1b_s104_llama24_hf")


def _left_pad(id_lists: list[list[int]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    bsz = len(id_lists)
    mlen = max(len(x) for x in id_lists)
    ids = torch.full((bsz, mlen), pad_id, dtype=torch.long)
    mask = torch.zeros((bsz, mlen), dtype=torch.long)
    for i, seq in enumerate(id_lists):
        n = len(seq)
        ids[i, mlen - n :] = torch.tensor(seq, dtype=torch.long)
        mask[i, mlen - n :] = 1
    return ids, mask


def _resolve_active_void_ids(tok: Any, *, use_space_prefix: bool = True) -> tuple[int, int]:
    for prefix in ((" ", "") if use_space_prefix else ("", " ")):
        a = tok.encode(prefix + "ACTIVE", add_special_tokens=False)
        v = tok.encode(prefix + "VOID", add_special_tokens=False)
        if len(a) == 1 and len(v) == 1 and a[0] != v[0]:
            return int(a[0]), int(v[0])
    # Fallback: first token of ACTIVE vs VOID
    a = tok.encode(" ACTIVE", add_special_tokens=False)
    v = tok.encode(" VOID", add_special_tokens=False)
    return int(a[0]), int(v[0])


def _eval_cf5_plan(
    runner: Any,
    id_lists: list[list[int]],
    gt_labels: list[int],
    families: list[str],
    pad_id: int,
    cand_pair: tuple[int, int],
    *,
    stage_actions: dict[str, tuple[str, float]] | None = None,
    ref_preds: list[int] | None = None,
    ref_margins: np.ndarray | None = None,
    batch_size: int = 8,
    capture_physics: bool = False,
) -> dict[str, Any]:
    N = len(id_lists)
    margins = np.zeros(N, dtype=np.float32)
    preds = [0] * N
    phys_agg: dict[str, dict[str, list[float]]] = {}
    visits_exec = 0

    for s0 in range(0, N, batch_size):
        idxs = list(range(s0, min(N, s0 + batch_size)))
        b_ids, b_mask = _left_pad([id_lists[i] for i in idxs], pad_id)
        b_cands = torch.tensor([list(cand_pair)] * len(idxs), dtype=torch.long)
        out = runner.forward_stage_plan(
            b_ids, b_mask, stage_actions=stage_actions, candidate_token_ids=b_cands, capture_stage_physics=capture_physics
        )
        visits_exec = out["visits_executed"]
        lg = out["logits"].cpu().numpy()  # [B, 2] -> (ACTIVE, VOID)
        for bi, gi in enumerate(idxs):
            m = float(lg[bi, 0] - lg[bi, 1])
            margins[gi] = m
            preds[gi] = 1 if m >= 0.0 else 0
        if capture_physics:
            for sname, srec in out["stage_physics"].items():
                if "cos_seq" not in srec:
                    continue
                d = phys_agg.setdefault(sname, {})
                for k in ("cos_seq", "alpha_opt_seq", "rel_err_u1_seq", "rel_err_opt_seq", "cos_last", "alpha_opt_last", "rel_err_u1_last", "rel_err_opt_last", "in_drift_last", "in_cos_last", "prev_rel_norm_last"):
                    d.setdefault(k, []).extend(float(x) for x in srec[k])

    gt_acc = float(np.mean([int(p == g) for p, g in zip(preds, gt_labels)]))
    by_fam = {
        fam: round(float(np.mean([int(p == g) for p, g, f in zip(preds, gt_labels, families) if f == fam])), 4)
        for fam in FAMILIES
    }
    res: dict[str, Any] = {
        "visits_executed": visits_exec,
        "gt_acc": round(gt_acc, 4),
        "mean_abs_margin": round(float(np.mean(np.abs(margins))), 4),
        "by_family": by_fam,
    }
    if ref_preds is not None and ref_margins is not None:
        res["exact_agreement"] = round(float(np.mean([int(p == r) for p, r in zip(preds, ref_preds)])), 4)
        res["margin_mae_vs_full"] = round(float(np.mean(np.abs(margins - ref_margins))), 4)
    if capture_physics:
        res["stage_physics_summary"] = {
            sname: {k: round(float(np.mean(v)), 4) for k, v in d.items()}
            for sname, d in phys_agg.items()
        }
    return res, preds, margins


def probe_qwen(dev_roots: list[dict[str, Any]], json_dev_roots: list[dict[str, Any]]) -> dict[str, Any]:
    print("=== [Phase 0A] Probing Trained Qwen 100M_Q2_ord (44v) on dev ===", flush=True)
    tok = AutoTokenizer.from_pretrained(str(QWEN_TOK), local_files_only=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    id_act, id_void = _resolve_active_void_ids(tok, use_space_prefix=True)
    print(f"  Qwen ACTIVE={id_act} ({tok.decode([id_act])!r}), VOID={id_void} ({tok.decode([id_void])!r})", flush=True)

    runner = QwenQ2CaterpillarRunner(QWEN_CKPT, device="cuda", expected_sha256=EXPECTED_QWEN_SHAS["100M_Q2_ord"])

    # Flatten dev plays (format matching Qwen chat template or raw prompt? Test BOTH raw & chat!)
    id_lists_raw, id_lists_chat, gt_labels, families = [], [], [], []
    for r in dev_roots:
        for pk in ("orig", "cf"):
            pl = r["plays"][pk]
            id_lists_raw.append(tok.encode(pl["prompt"], add_special_tokens=False))
            chat = f"<|im_start|>user\n{pl['prompt']}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            id_lists_chat.append(tok.encode(chat, add_special_tokens=False))
            gt_labels.append(int(pl["gt_label"]))
            families.append(r["family"])

    parity = runner.verify_zero_drift_parity(torch.tensor([id_lists_raw[0]], dtype=torch.long))
    print(f"  Hook zero-drift parity max_abs = {parity:.2e}", flush=True)
    assert parity == 0.0

    # Compare raw vs chat prompt competence on dev
    full_raw, preds_raw, margins_raw = _eval_cf5_plan(
        runner, id_lists_raw, gt_labels, families, pad_id, (id_act, id_void), capture_physics=True
    )
    full_chat, preds_chat, margins_chat = _eval_cf5_plan(
        runner, id_lists_chat, gt_labels, families, pad_id, (id_act, id_void), capture_physics=False
    )
    print(f"  100M_Q2_ord CF5 dev FULL: raw_acc={full_raw['gt_acc']:.4f} {full_raw['by_family']} | chat_acc={full_chat['gt_acc']:.4f} {full_chat['by_family']}", flush=True)

    # Pick whichever prompt format gives higher clean competence!
    use_chat = full_chat["gt_acc"] > full_raw["gt_acc"]
    id_lists = id_lists_chat if use_chat else id_lists_raw
    if use_chat:
        full_res, ref_preds, ref_margins = _eval_cf5_plan(
            runner, id_lists, gt_labels, families, pad_id, (id_act, id_void), capture_physics=True
        )
    else:
        full_res, ref_preds, ref_margins = full_raw, preds_raw, margins_raw

    print("  Stage residual-reuse physics (seq-wide & last-token):", flush=True)
    alphas: dict[str, float] = {}
    for sn, sp in full_res["stage_physics_summary"].items():
        alphas[sn] = float(sp["alpha_opt_seq"])
        print(f"    {sn:8s}: cos_seq={sp['cos_seq']:+.3f} alpha_opt={sp['alpha_opt_seq']:+.3f} err_u1={sp['rel_err_u1_seq']:.3f} err_opt={sp['rel_err_opt_seq']:.3f} | last cos={sp['cos_last']:+.3f} err_opt={sp['rel_err_opt_last']:.3f}", flush=True)

    # Per-layer physics on first 16 plays
    b_ids_16, b_mask_16 = _left_pad(id_lists[:16], pad_id)
    layer_phys = runner.forward_layer_physics(b_ids_16, b_mask_16)

    # Test single-stage SKIP vs REUSE(1.0) vs REUSE(alpha_opt) on dev!
    single_stage_ablation: dict[str, Any] = {}
    print("  Single-stage live ablation on dev (SKIP vs REUSE-1 vs REUSE-alpha):", flush=True)
    for sn in REPEATABLE_NAMES:
        r_skip, _, _ = _eval_cf5_plan(runner, id_lists, gt_labels, families, pad_id, (id_act, id_void), stage_actions={sn: ("SKIP", 0.0)}, ref_preds=ref_preds, ref_margins=ref_margins)
        r_u1, _, _ = _eval_cf5_plan(runner, id_lists, gt_labels, families, pad_id, (id_act, id_void), stage_actions={sn: ("REUSE", 1.0)}, ref_preds=ref_preds, ref_margins=ref_margins)
        r_opt, _, _ = _eval_cf5_plan(runner, id_lists, gt_labels, families, pad_id, (id_act, id_void), stage_actions={sn: ("REUSE", alphas[sn])}, ref_preds=ref_preds, ref_margins=ref_margins)
        single_stage_ablation[sn] = {"alpha_opt": alphas[sn], "SKIP": r_skip, "REUSE_1": r_u1, "REUSE_alpha": r_opt}
        print(
            f"    {sn:8s} (a={alphas[sn]:+.2f}) | SKIP: acc={r_skip['gt_acc']:.3f} agr={r_skip['exact_agreement']:.3f} mae={r_skip['margin_mae_vs_full']:.2f}"
            f" | REUSE-1: acc={r_u1['gt_acc']:.3f} agr={r_u1['exact_agreement']:.3f} mae={r_u1['margin_mae_vs_full']:.2f}"
            f" | REUSE-a: acc={r_opt['gt_acc']:.3f} agr={r_opt['exact_agreement']:.3f} mae={r_opt['margin_mae_vs_full']:.2f}",
            flush=True,
        )

    # Test multi-stage static ladders (saving 8v, 12v, 16v, 20v): SKIP vs REUSE-1 vs REUSE-alpha!
    multi_plans = {
        "save_8v_A4_12":  ["A4_occ1", "A4_occ2"],
        "save_8v_A4_23":  ["A4_occ2", "A4_occ3"],
        "save_12v_allA4": ["A4_occ1", "A4_occ2", "A4_occ3"],
        "save_12v_A4B4":  ["A4_occ2", "A4_occ3", "B4_occ1"],
        "save_16v_noM4":  ["A4_occ1", "A4_occ2", "A4_occ3", "B4_occ1"],
        "save_20v_all5":  ["A4_occ1", "A4_occ2", "A4_occ3", "B4_occ1", "M4_occ1"],
    }
    multi_ablation: dict[str, Any] = {}
    print("  Multi-stage static ablation on dev (SKIP vs REUSE-1 vs REUSE-alpha):", flush=True)
    for pname, slist in multi_plans.items():
        r_skip, _, _ = _eval_cf5_plan(runner, id_lists, gt_labels, families, pad_id, (id_act, id_void), stage_actions={s: ("SKIP", 0.0) for s in slist}, ref_preds=ref_preds, ref_margins=ref_margins)
        r_u1, _, _ = _eval_cf5_plan(runner, id_lists, gt_labels, families, pad_id, (id_act, id_void), stage_actions={s: ("REUSE", 1.0) for s in slist}, ref_preds=ref_preds, ref_margins=ref_margins)
        r_opt, _, _ = _eval_cf5_plan(runner, id_lists, gt_labels, families, pad_id, (id_act, id_void), stage_actions={s: ("REUSE", alphas[s]) for s in slist}, ref_preds=ref_preds, ref_margins=ref_margins)
        multi_ablation[pname] = {"stages": slist, "SKIP": r_skip, "REUSE_1": r_u1, "REUSE_alpha": r_opt}
        print(
            f"    {pname:16s} ({4*len(slist):2d}v) | SKIP: acc={r_skip['gt_acc']:.3f} agr={r_skip['exact_agreement']:.3f} mae={r_skip['margin_mae_vs_full']:.2f}"
            f" | REUSE-1: acc={r_u1['gt_acc']:.3f} agr={r_u1['exact_agreement']:.3f} mae={r_u1['margin_mae_vs_full']:.2f}"
            f" | REUSE-a: acc={r_opt['gt_acc']:.3f} agr={r_opt['exact_agreement']:.3f} mae={r_opt['margin_mae_vs_full']:.2f}",
            flush=True,
        )

    # Quick multi-token KV JSON greedy decode sanity check on first 8 plays of json_dev (FULL vs REUSE-a vs SKIP)!
    json_check: dict[str, Any] = {}
    j_plays = [r["plays"][pk] for r in json_dev_roots[:4] for pk in ("orig", "cf")]
    for tag, act in [
        ("FULL_44v", {}),
        ("SKIP_12v_allA4", {s: ("SKIP", 0.0) for s in ("A4_occ1", "A4_occ2", "A4_occ3")}),
        ("REUSEa_12v_allA4", {s: ("REUSE", alphas[s]) for s in ("A4_occ1", "A4_occ2", "A4_occ3")}),
        ("SKIP_16v_noM4", {s: ("SKIP", 0.0) for s in ("A4_occ1", "A4_occ2", "A4_occ3", "B4_occ1")}),
        ("REUSEa_16v_noM4", {s: ("REUSE", alphas[s]) for s in ("A4_occ1", "A4_occ2", "A4_occ3", "B4_occ1")}),
    ]:
        t0 = time.perf_counter()
        val_ok = 0
        for pl in j_plays:
            pids = tok.encode(pl["chat_prompt"], add_special_tokens=False)
            gen_ids, _ = runner.greedy_generate_single_with_plan(pids, stage_actions=act, max_new_tokens=36)
            txt = tok.decode(gen_ids, skip_special_tokens=True)
            if pl["gold_value"] in txt:
                val_ok += 1
        dt = time.perf_counter() - t0
        json_check[tag] = {"value_acc": round(val_ok / len(j_plays), 4), "elapsed_s": round(dt, 2)}
        print(f"  KV-JSON greedy decode (8 plays) {tag:18s}: val_acc={val_ok}/{len(j_plays)} ({dt:.2f}s)", flush=True)

    runner.close()
    del runner
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "ckpt": "100M_Q2_ord",
        "weights_sha256": EXPECTED_QWEN_SHAS["100M_Q2_ord"],
        "hook_zero_drift_parity": parity,
        "prompt_format_chosen": "chat" if use_chat else "raw",
        "full_raw": full_raw,
        "full_chat": full_chat,
        "full_active": full_res,
        "layer_physics_sample16": layer_phys,
        "single_stage_ablation": single_stage_ablation,
        "multi_stage_ablation": multi_ablation,
        "kv_json_dev8_smoke": json_check,
    }


def probe_aleph(dev_roots: list[dict[str, Any]]) -> dict[str, Any]:
    print("\n=== [Phase 0B] Probing Trained Aleph-A-1B (`s1_500m_rem_2k + scale06_ordinary_5m`, 24v) on dev ===", flush=True)
    tok = AutoTokenizer.from_pretrained(str(ALEPH_TOK), local_files_only=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    id_act, id_void = _resolve_active_void_ids(tok, use_space_prefix=True)
    print(f"  Aleph ACTIVE={id_act} ({tok.decode([id_act])!r}), VOID={id_void} ({tok.decode([id_void])!r})", flush=True)

    runner = AlephCaterpillarRunner(
        ALEPH_PARENT,
        adapter_path=ALEPH_ADAPTER,
        device="cuda",
        expected_parent_sha=EXPECTED_ALEPH_PARENT_SHA,
        expected_adapter_sha=EXPECTED_SCALE06_ADAPTER_SHA,
    )

    id_lists_raw, id_lists_chat, gt_labels, families = [], [], [], []
    for r in dev_roots:
        for pk in ("orig", "cf"):
            pl = r["plays"][pk]
            id_lists_raw.append(tok.encode(pl["prompt"], add_special_tokens=False))
            chat = f"<|im_start|>user\n{pl['prompt']}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
            id_lists_chat.append(tok.encode(chat, add_special_tokens=False))
            gt_labels.append(int(pl["gt_label"]))
            families.append(r["family"])

    full_raw, preds_raw, margins_raw = _eval_cf5_plan(
        runner, id_lists_raw, gt_labels, families, pad_id, (id_act, id_void), capture_physics=True
    )
    full_chat, preds_chat, margins_chat = _eval_cf5_plan(
        runner, id_lists_chat, gt_labels, families, pad_id, (id_act, id_void), capture_physics=False
    )
    print(f"  Aleph CF5 dev FULL: raw_acc={full_raw['gt_acc']:.4f} {full_raw['by_family']} | chat_acc={full_chat['gt_acc']:.4f} {full_chat['by_family']}", flush=True)

    use_chat = full_chat["gt_acc"] > full_raw["gt_acc"]
    id_lists = id_lists_chat if use_chat else id_lists_raw
    if use_chat:
        full_res, ref_preds, ref_margins = _eval_cf5_plan(
            runner, id_lists, gt_labels, families, pad_id, (id_act, id_void), capture_physics=True
        )
    else:
        full_res, ref_preds, ref_margins = full_raw, preds_raw, margins_raw

    alphas: dict[str, float] = {}
    print("  Aleph Pass-2 stage residual-reuse physics:", flush=True)
    for sn, sp in full_res["stage_physics_summary"].items():
        alphas[sn] = float(sp["alpha_opt_seq"])
        print(f"    {sn:8s}: cos_seq={sp['cos_seq']:+.3f} alpha_opt={sp['alpha_opt_seq']:+.3f} err_u1={sp['rel_err_u1_seq']:.3f} err_opt={sp['rel_err_opt_seq']:.3f}", flush=True)

    single_stage_ablation: dict[str, Any] = {}
    for sn in ALEPH_REPEATABLE_NAMES:
        r_skip, _, _ = _eval_cf5_plan(runner, id_lists, gt_labels, families, pad_id, (id_act, id_void), stage_actions={sn: ("SKIP", 0.0)}, ref_preds=ref_preds, ref_margins=ref_margins)
        r_u1, _, _ = _eval_cf5_plan(runner, id_lists, gt_labels, families, pad_id, (id_act, id_void), stage_actions={sn: ("REUSE", 1.0)}, ref_preds=ref_preds, ref_margins=ref_margins)
        r_opt, _, _ = _eval_cf5_plan(runner, id_lists, gt_labels, families, pad_id, (id_act, id_void), stage_actions={sn: ("REUSE", alphas[sn])}, ref_preds=ref_preds, ref_margins=ref_margins)
        single_stage_ablation[sn] = {"alpha_opt": alphas[sn], "SKIP": r_skip, "REUSE_1": r_u1, "REUSE_alpha": r_opt}
        print(
            f"    {sn:8s} (a={alphas[sn]:+.2f}) | SKIP: acc={r_skip['gt_acc']:.3f} agr={r_skip['exact_agreement']:.3f} mae={r_skip['margin_mae_vs_full']:.2f}"
            f" | REUSE-1: acc={r_u1['gt_acc']:.3f} agr={r_u1['exact_agreement']:.3f} mae={r_u1['margin_mae_vs_full']:.2f}"
            f" | REUSE-a: acc={r_opt['gt_acc']:.3f} agr={r_opt['exact_agreement']:.3f} mae={r_opt['margin_mae_vs_full']:.2f}",
            flush=True,
        )

    multi_plans = {
        "save_4v_C01":    ["C0_occ1", "C1_occ1"],
        "save_6v_C012":   ["C0_occ1", "C1_occ1", "C2_occ1"],
        "save_8v_C0123":  ["C0_occ1", "C1_occ1", "C2_occ1", "C3_occ1"],
        "save_10v_allP2": ["C0_occ1", "C1_occ1", "C2_occ1", "C3_occ1", "C4_occ1"],
    }
    multi_ablation: dict[str, Any] = {}
    for pname, slist in multi_plans.items():
        r_skip, _, _ = _eval_cf5_plan(runner, id_lists, gt_labels, families, pad_id, (id_act, id_void), stage_actions={s: ("SKIP", 0.0) for s in slist}, ref_preds=ref_preds, ref_margins=ref_margins)
        r_u1, _, _ = _eval_cf5_plan(runner, id_lists, gt_labels, families, pad_id, (id_act, id_void), stage_actions={s: ("REUSE", 1.0) for s in slist}, ref_preds=ref_preds, ref_margins=ref_margins)
        r_opt, _, _ = _eval_cf5_plan(runner, id_lists, gt_labels, families, pad_id, (id_act, id_void), stage_actions={s: ("REUSE", alphas[s]) for s in slist}, ref_preds=ref_preds, ref_margins=ref_margins)
        multi_ablation[pname] = {"stages": slist, "SKIP": r_skip, "REUSE_1": r_u1, "REUSE_alpha": r_opt}
        print(
            f"    {pname:16s} ({2*len(slist):2d}v) | SKIP: acc={r_skip['gt_acc']:.3f} agr={r_skip['exact_agreement']:.3f} mae={r_skip['margin_mae_vs_full']:.2f}"
            f" | REUSE-1: acc={r_u1['gt_acc']:.3f} agr={r_u1['exact_agreement']:.3f} mae={r_u1['margin_mae_vs_full']:.2f}"
            f" | REUSE-a: acc={r_opt['gt_acc']:.3f} agr={r_opt['exact_agreement']:.3f} mae={r_opt['margin_mae_vs_full']:.2f}",
            flush=True,
        )

    runner.close()
    del runner
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "ckpt": "aleph_s1_500m_rem_2k_plus_scale06_ordinary_5m",
        "parent_sha256": EXPECTED_ALEPH_PARENT_SHA,
        "adapter_sha256": EXPECTED_SCALE06_ADAPTER_SHA,
        "prompt_format_chosen": "chat" if use_chat else "raw",
        "full_raw": full_raw,
        "full_chat": full_chat,
        "full_active": full_res,
        "single_stage_ablation": single_stage_ablation,
        "multi_stage_ablation": multi_ablation,
    }


def main() -> None:
    t0 = time.perf_counter()
    cf5 = generate_cf5_cohorts()
    kvj = generate_kv_json_suite()
    dev_roots = cf5["splits"]["dev"]
    json_dev = kvj["splits"]["json_dev"]

    out = {
        "schema": "caterpillar_cache_01.phase0_physics_probe.v1",
        "split_probed": "dev_only",
        "sealed_reads": 0,
        "qwen_100m_q2": probe_qwen(dev_roots, json_dev),
        "aleph_r2_scale06": probe_aleph(dev_roots),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    rec_dir = SCRIPT_DIR / "receipts"
    rec_dir.mkdir(parents=True, exist_ok=True)
    (rec_dir / "phase0_physics_probe.json").write_text(
        json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"\n=== Phase 0 Physics Probe DONE in {out['elapsed_s']:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
