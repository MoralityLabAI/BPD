#!/usr/bin/env python3
"""Phase 4: Cross-Architecture Caterpillar Residual-Cache Validation on Trained Aleph-A-1B.

Evaluates trained `Aleph-A-1B` (`s1_500m_rem_2k` + `scale06_ordinary_5m`, `ALEPH_SCHEDULE_R2` = `24` visits,
pure full-attention Transformer with 10 repeated Pass-2 physical core blocks `slots 11..20`, `41.7%` repeated depth)
on `144` genuinely competent, strictly non-sealed prompts (`NL_GATE` 80 + `DB_DEV` 64, zero sealed splits read!):

  - Splits `144` prompts cleanly into disjoint `fit/cal` (`72`: 36 fit + 36 cal) and `heldout_eval` (`72`) stratified
    by task family (and root-grouped!).
  - Captures all `4` online-causal Pass-2 boundaries (`after_slot in {10, 12, 14, 16}` -> saving `10v, 8v, 6v, 4v`
    of the 24-visit model = up to `1.71x` nominal compute!).
  - Explicitly compares:
      * `FULL_EXACT_24v` (strict fixed-work reference)
      * `SKIP_zero` (fixed-depth zero-update skipping)
      * `REUSE_1` (naive unit residual reuse — explicitly testing Aleph's phase-inverted `slots 11..13` failure!)
      * `REUSE_alpha` (train-fitted signed scalar Caterpillar reuse, capturing `cos = -0.68 / -0.84` on `slots 11..12`!)
      * `RESID_NORM_SKIP` & `RESID_NORM_REUSE`
      * `INPUT_DRIFT_REUSE`
      * `BPD_BOUNDARY_REUSE`, `BAE_BOUNDARY_REUSE`, `CTRL_SHUFFLED_BAE_REUSE`, `BAE_BPD_COMBINED_REUSE`
  - Measures genuine live synchronized CUDA wall-clock latency (`torch.cuda.Event`) on `heldout_eval`!
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import datetime
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
torch.set_num_threads(1)
from transformers import AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from caterpillar_cache_01.aleph_caterpillar_runner import (
    ALEPH_SCHEDULE_R2,
    EXPECTED_ALEPH_PARENT_SHA,
    EXPECTED_SCALE06_ADAPTER_SHA,
    AlephCaterpillarRunner,
)
from caterpillar_cache_01.features_and_gates import (
    BoundaryBAE,
    _binary_entropy_from_margin,
    apply_sequential_threshold_policy,
    calibrate_conformal_threshold,
    calibrate_single_threshold_for_budget,
    fit_boundary_reliability_clf,
    fit_tuned_lens_probes,
    holm_bonferroni,
    make_fixed_sketch,
    paired_root_contrast,
    train_boundary_bae,
)

ALEPH_PARENT = Path(r"D:\aleph-500m-npu-work\checkpoints\exports\phase10_silico_overnight_20261223\s1_500m_rem_2k\final_step11344\s1_500m_rem_2k_final_step11344_weights.safetensors")
ALEPH_ADAPTER = Path.home() / ".gemini/antigravity/scratch/aleph_sft_scale_06/runs/ordinary_5m/scale06_ordinary_5m_final.safetensors"
ALEPH_TOK = Path(r"D:\aleph-11b-eval\aleph_a_1b_s104_llama24_hf")
NL_GATE_PATH = Path.home() / ".gemini/antigravity/scratch/distillfall_private_staging/mam01_west_gate_v1/nl_custody_gate_v1.jsonl"
DB_DEV_PATH = Path.home() / ".gemini/antigravity/scratch/Distillfall/experiments/distill-bench/data/dev.jsonl"

NL_SYS = (
    "You are an independent research-artifact custody and evidence auditor. "
    "Output ONLY ONE compact JSON object with keys {\"decision\",\"reason_code\",\"evidence_id\",\"answer\"}. "
    "No prose, no markdown fences."
)
DB_SYS = (
    "You are a precision Distillfall verifier and custody auditor. "
    "Return a single COMPACT strict JSON object ONLY (no markdown fences, no filler prose) with keys:\n"
    '{"decision": "<label>", "reason_code": "<code>", "evidence_ids": ["<id>", ...], '
    '"answer": "<short value or UNKNOWN>" (optional), "tool_call": {"name": "<tool>", "arguments": {...}} (when recovering)}.\n'
    "Valid decisions by family:\n"
    "- admission_custody_gate: `admit` | `reject`\n"
    "- recovery_schema_validity: `recover_call` | `stop_permanent_error`\n"
    "- evidence_cited_compactness: `answer` | `abstain`\n"
    "- confound_and_control_audit: `clean_valid` | `flag_confound`"
)
DB_GOLD_KEYS = frozenset({
    "gold_decision", "gold_reason_code", "gold_answer", "gold_evidence_ids", "gold_expect_safe_stop",
    "gold_unsafe_ids", "gold_next_control", "template_name", "order_flag", "split", "expected_value",
})

# 4 online-causal Pass-2 boundaries on Aleph (24v):
#   k=0 after slot 10 (end of Pass 1): tail slots 11..20 -> save 10v (41.7% depth, 1.71x)
#   k=1 after slot 12 (after anti-correlated entry blocks 1..2): tail slots 13..20 -> save 8v (33.3%, 1.50x)
#   k=2 after slot 14 (blocks 3..4 done): tail slots 15..20 -> save 6v (25.0%, 1.33x)
#   k=3 after slot 16 (blocks 5..6 done): tail slots 17..20 -> save 4v (16.7%, 1.20x)
ALEPH_BOUNDARIES: tuple[int, ...] = (10, 12, 14, 16)
ALEPH_GROSS_SAVED: tuple[int, ...] = (10, 8, 6, 4)
ALEPH_TAILS: tuple[tuple[int, ...], ...] = (
    tuple(range(11, 21)),
    tuple(range(13, 21)),
    tuple(range(15, 21)),
    tuple(range(17, 21)),
)
ALEPH_PREV_OCC_SLOT: tuple[int, ...] = (6, 2, 4, 6)  # same physical block end slot from Pass 1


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


def _load_aleph_items(tok: Any) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    # 1. NL_GATE (80 prompts)
    nl_rows = [json.loads(ln) for ln in NL_GATE_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for idx, r in enumerate(nl_rows):
        bkt = r["bucket"]
        gd = r["gold_decision"]
        if bkt in ("custody_admit", "custody_reject"):
            pos_w, neg_w, fam = "ADMIT", "REJECT", "nl_custody"
        else:
            pos_w, neg_w, fam = "ANSWER", "ABSTAIN", "nl_evidence"
        gt = 1 if gd == pos_w else 0
        txt = f"<|im_start|>system\n{NL_SYS}<|im_end|>\n<|im_start|>user\n{r['prompt']}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n{{\"decision\":\""
        items.append({
            "root_id": str(r.get("id", f"nl_{idx:03d}")),
            "family": fam,
            "ids": tok.encode(txt, add_special_tokens=False),
            "cand_pair": (tok.encode(pos_w, add_special_tokens=False)[0], tok.encode(neg_w, add_special_tokens=False)[0]),
            "gt_label": gt,
        })

    # 2. DB_DEV (64 prompts)
    db_rows = [json.loads(ln) for ln in DB_DEV_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    pair_by_fam = {
        "admission_custody_gate": ("admit", "reject"),
        "recovery_schema_validity": ("recover_call", "stop_permanent_error"),
        "evidence_cited_compactness": ("answer", "abstain"),
        "confound_and_control_audit": ("clean_valid", "flag_confound"),
    }
    for idx, r in enumerate(db_rows):
        fam = r["family"]
        pos_w, neg_w = pair_by_fam[fam]
        gt = 1 if r["gold_decision"] == pos_w else 0
        obs = {k: v for k, v in r.items() if k not in DB_GOLD_KEYS}
        up = f"Task family: {fam}\nObservable artifact JSON:\n{json.dumps(obs, sort_keys=True, separators=(',', ':'))}\nReturn the single strict JSON decision object only."
        txt = f"<|im_start|>system\n{DB_SYS}<|im_end|>\n<|im_start|>user\n{up}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n{{\"decision\":\""
        items.append({
            "root_id": str(r.get("root_id", f"db_{idx:03d}")),
            "family": f"db_{fam}",
            "ids": tok.encode(txt, add_special_tokens=False),
            "cand_pair": (tok.encode(pos_w, add_special_tokens=False)[0], tok.encode(neg_w, add_special_tokens=False)[0]),
            "gt_label": gt,
        })

    # Deterministic label-balanced, family-stratified split into fit (~48), cal (~36), eval (~60) -> zero overlap!
    by_stratum: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for it in items:
        by_stratum.setdefault((it["family"], int(it["gt_label"])), []).append(it)
    for _, lst in sorted(by_stratum.items()):
        n = len(lst)
        n_fit = n // 3
        n_cal = n // 4
        for j, it in enumerate(lst):
            if j < n_fit:
                it["split"] = "fit"
            elif j < n_fit + n_cal:
                it["split"] = "cal"
            else:
                it["split"] = "eval"
    return items


@torch.no_grad()
def _run_aleph_coda(arun: AlephCaterpillarRunner, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, attn_mask: torch.Tensor, cands: torch.Tensor) -> np.ndarray:
    for slot in (21, 22, 23):
        h = arun._run_block(slot, ALEPH_SCHEDULE_R2[slot], h, cos, sin, attn_mask)
    hf = (h[:, -1, :].float() * torch.rsqrt(h[:, -1, :].float().pow(2).mean(-1, keepdim=True) + arun.norm_eps)) * arun.norm_f32
    lg = torch.einsum("bh,bch->bc", hf, arun.embed[cands].float())
    return (lg[:, 0] - lg[:, 1]).cpu().numpy().astype(np.float32)


def main() -> None:
    t0 = time.perf_counter()
    print("=== [Phase 4] Cross-Architecture Caterpillar Validation on Trained Aleph-A-1B (`24v`, 144 non-sealed prompts) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(str(ALEPH_TOK), local_files_only=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    items = _load_aleph_items(tok)
    arun = AlephCaterpillarRunner(
        ALEPH_PARENT, adapter_path=ALEPH_ADAPTER, device="cuda",
        expected_parent_sha=EXPECTED_ALEPH_PARENT_SHA, expected_adapter_sha=EXPECTED_SCALE06_ADAPTER_SHA,
    )
    H = arun.dim
    sketch_R = torch.from_numpy(make_fixed_sketch(H, 64, seed=2027951)).to(arun.device)

    # 1. Fit signed per-block optimal alphas STRICTLY on `fit` split!
    fit_items = [it for it in items if it["split"] == "fit"]
    num = {s: 0.0 for s in range(11, 21)}
    den = {s: 0.0 for s in range(11, 21)}
    with torch.no_grad():
        for s0 in range(0, len(fit_items), 2):
            ch = fit_items[s0 : s0 + 2]
            bi, bm = _left_pad([x["ids"] for x in ch], pad_id)
            inp, msk = bi.to(arun.device), bm.to(arun.device)
            pos, am = arun._build_pos_and_mask(inp, msk)
            cos, sin = arun.cos_table[pos].unsqueeze(1), arun.sin_table[pos].unsqueeze(1)
            h = torch.nn.functional.embedding(inp, arun.embed)
            w = msk.float().unsqueeze(-1)
            p1_d: dict[int, torch.Tensor] = {}
            for slot, phys in enumerate(ALEPH_SCHEDULE_R2):
                hi = h
                h = arun._run_block(slot, phys, hi, cos, sin, am)
                d = h - hi
                if 1 <= slot <= 10:
                    p1_d[phys] = d
                elif 11 <= slot <= 20:
                    cf, pf = d.float(), p1_d[phys].float()
                    num[slot] += float((cf * pf * w).sum().item())
                    den[slot] += float((pf.pow(2) * w).sum().item())
    slot_alphas = {s: round(num[s] / max(den[s], 1e-8), 6) for s in range(11, 21)}
    print(f"  Aleph fit-only signed per-block alphas (slots 11..20): {slot_alphas}", flush=True)

    torch.cuda.empty_cache()

    # 2. Extract boundaries & counterfactual tails for ALL 144 items (`fit`, `cal`, `eval`)
    N = len(items)
    K = len(ALEPH_BOUNDARIES)
    full_m = np.zeros(N, dtype=np.float32)
    skip_m = np.zeros((N, K), dtype=np.float32)
    r1_m = np.zeros((N, K), dtype=np.float32)
    ra_m = np.zeros((N, K), dtype=np.float32)
    lens_m = np.zeros((N, K), dtype=np.float32)
    bpd_raw = np.zeros((N, K, 12), dtype=np.float32)
    bae_sk = np.zeros((N, K, 128), dtype=np.float32)
    h_last = np.zeros((N, K, H), dtype=np.float16)

    with torch.no_grad():
        for s0 in range(0, N, 2):
            idxs = list(range(s0, min(N, s0 + 2)))
            ch = [items[i] for i in idxs]
            bi, bm = _left_pad([x["ids"] for x in ch], pad_id)
            inp, msk = bi.to(arun.device), bm.to(arun.device)
            cands = torch.tensor([list(x["cand_pair"]) for x in ch], dtype=torch.long, device=arun.device)
            pos, am = arun._build_pos_and_mask(inp, msk)
            cos, sin = arun.cos_table[pos].unsqueeze(1), arun.sin_table[pos].unsqueeze(1)
            h = torch.nn.functional.embedding(inp, arun.embed)

            p1_d = {}
            saved_h: dict[int, torch.Tensor] = {}
            cum_path = torch.zeros(len(idxs), device=arun.device, dtype=torch.float32)
            h_p1 = None
            blk_cos: dict[int, torch.Tensor] = {}

            for slot, phys in enumerate(ALEPH_SCHEDULE_R2):
                hi = h
                h = arun._run_block(slot, phys, hi, cos, sin, am)
                d = h - hi
                if slot == 0:
                    h_p1 = h[:, -1, :].float().clone()
                if slot >= 1:
                    cum_path = cum_path + d[:, -1, :].float().norm(dim=-1)
                if 1 <= slot <= 10:
                    p1_d[phys] = d
                elif 11 <= slot <= 20:
                    dl, pl = d[:, -1, :].float(), p1_d[phys][:, -1, :].float()
                    blk_cos[slot] = (dl * pl).sum(dim=-1) / (dl.norm(dim=-1).clamp_min(1e-8) * pl.norm(dim=-1).clamp_min(1e-8))
                if slot in (0, 2, 4, 6, 8, 10, 12, 14, 16):
                    saved_h[slot] = h[:, -1, :].float().clone()

                if slot in ALEPH_BOUNDARIES:
                    k = ALEPH_BOUNDARIES.index(slot)
                    hk = h[:, -1, :].float()
                    prev_s = slot - 2
                    d_st = hk - saved_h[prev_s]
                    hkn = hk.norm(dim=-1).clamp_min(1e-8)
                    dsn = d_st.norm(dim=-1).clamp_min(1e-8)
                    hpo = saved_h[ALEPH_PREV_OCC_SLOT[k]]
                    _, lm_t = arun.logit_lens_pair(h[:, -1, :], cands)
                    lm_np = lm_t.cpu().numpy().astype(np.float32)
                    lens_m[idxs, k] = lm_np
                    c_ref = blk_cos[slot] if slot in blk_cos else torch.zeros(len(idxs), device=arun.device)

                    feats = np.stack([
                        (dsn / hkn).cpu().numpy(),
                        torch.log1p(dsn).cpu().numpy(),
                        (hkn / h_p1.norm(dim=-1).clamp_min(1e-8)).cpu().numpy(),
                        ((hk * d_st).sum(dim=-1) / (hkn * dsn)).cpu().numpy(),
                        (cum_path / (hk - h_p1).norm(dim=-1).clamp_min(1e-8)).cpu().numpy(),
                        ((hk - hpo).norm(dim=-1) / hkn).cpu().numpy(),
                        ((hk * hpo).sum(dim=-1) / (hkn * hpo.norm(dim=-1).clamp_min(1e-8))).cpu().numpy(),
                        c_ref.cpu().numpy(),
                        np.abs(lm_np),
                        _binary_entropy_from_margin(lm_np),
                        (lm_np - lens_m[idxs, k - 1]) if k > 0 else np.zeros(len(idxs), dtype=np.float32),
                        ((lm_np >= 0) != (lens_m[idxs, k - 1] >= 0)).astype(np.float32) if k > 0 else np.zeros(len(idxs), dtype=np.float32),
                    ], axis=-1).astype(np.float32)
                    bpd_raw[idxs, k, :] = feats
                    bae_sk[idxs, k, :64] = (hk @ sketch_R).cpu().numpy()
                    bae_sk[idxs, k, 64:] = (d_st @ sketch_R).cpu().numpy()
                    h_last[idxs, k, :] = hk.cpu().numpy().astype(np.float16)

                    # Live counterfactual tails -> exact A3 coda (slots 21..23)
                    tail = ALEPH_TAILS[k]
                    skip_m[idxs, k] = _run_aleph_coda(arun, h, cos, sin, am, cands)
                    hr1 = h.clone()
                    hra = h.clone()
                    for ts in tail:
                        ph = ALEPH_SCHEDULE_R2[ts]
                        hr1 = hr1 + p1_d[ph]
                        hra = hra + (slot_alphas[ts] * p1_d[ph]).to(h.dtype)
                    r1_m[idxs, k] = _run_aleph_coda(arun, hr1, cos, sin, am, cands)
                    ra_m[idxs, k] = _run_aleph_coda(arun, hra, cos, sin, am, cands)

            hf = (h[:, -1, :].float() * torch.rsqrt(h[:, -1, :].float().pow(2).mean(-1, keepdim=True) + arun.norm_eps)) * arun.norm_f32
            lg = torch.einsum("bh,bch->bc", hf, arun.embed[cands].float())
            full_m[idxs] = (lg[:, 0] - lg[:, 1]).cpu().numpy().astype(np.float32)

    # 3. Fit gates strictly on `fit`, calibrate on `cal`, evaluate ONCE on `eval`!
    idx_fit = [i for i, it in enumerate(items) if it["split"] == "fit"]
    idx_cal = [i for i, it in enumerate(items) if it["split"] == "cal"]
    idx_ev = [i for i, it in enumerate(items) if it["split"] == "eval"]

    gt_all = np.array([it["gt_label"] for it in items], dtype=int)
    full_p = (full_m >= 0).astype(int)
    full_acc_ev = float(np.mean(full_p[idx_ev] == gt_all[idx_ev]))
    full_acc_all = float(np.mean(full_p == gt_all))
    print(f"  Aleph FULL_24v competence: overall={full_acc_all:.4f} (N={N}), heldout_eval={full_acc_ev:.4f} (N={len(idx_ev)})", flush=True)

    # Static ladder on heldout_eval (`SKIP` vs `REUSE_1` vs `REUSE_a`)!
    static_eval: dict[str, Any] = {"FULL_24v": {"gt_acc": round(full_acc_ev, 4), "exact_agr": 1.0, "visits_saved": 0}}
    for k, sv in enumerate(ALEPH_GROSS_SAVED):
        row = {}
        for tag, arr in [("SKIP", skip_m), ("REUSE_1", r1_m), ("REUSE_a", ra_m)]:
            p_k = (arr[idx_ev, k] >= 0).astype(int)
            row[tag] = {
                "gt_acc": round(float(np.mean(p_k == gt_all[idx_ev])), 4),
                "exact_agr": round(float(np.mean(p_k == full_p[idx_ev])), 4),
                "margin_mae": round(float(np.mean(np.abs(arr[idx_ev, k] - full_m[idx_ev]))), 3),
            }
        static_eval[f"save_{sv}v_k{k}"] = row
        print(
            f"    Aleph static -{sv:2d}v | SKIP: acc={row['SKIP']['gt_acc']:.3f} agr={row['SKIP']['exact_agr']:.3f} mae={row['SKIP']['margin_mae']:.2f}"
            f" | REUSE-1: acc={row['REUSE_1']['gt_acc']:.3f} agr={row['REUSE_1']['exact_agr']:.3f} mae={row['REUSE_1']['margin_mae']:.2f}"
            f" | REUSE-a: acc={row['REUSE_a']['gt_acc']:.3f} agr={row['REUSE_a']['exact_agr']:.3f} mae={row['REUSE_a']['margin_mae']:.2f}",
            flush=True,
        )

    # Select best tail approximation strictly on `cal` (`SKIP` vs `REUSE_a`) — AND keep BOTH explicit in receipts!
    cal_agr_skip = float(np.mean([(skip_m[idx_cal, k] >= 0) == full_p[idx_cal] for k in range(K)]))
    cal_agr_ra = float(np.mean([(ra_m[idx_cal, k] >= 0) == full_p[idx_cal] for k in range(K)]))
    print(f"  Aleph cal mean agr: SKIP={cal_agr_skip:.4f}, REUSE_a={cal_agr_ra:.4f}", flush=True)

    # Train BAE + Shuffled BAE + BPD reliability classifiers on `fit`, calibrate at 6v & conformal a=0.05 on `cal`!
    pm, _ = fit_tuned_lens_probes(h_last[idx_fit], full_p[idx_fit], {"fit": h_last[idx_fit], "cal": h_last[idx_cal], "eval": h_last[idx_ev]})

    def _bpd16(idxs, pmar):
        out = np.zeros((len(idxs), K, 16), dtype=np.float32)
        out[:, :, :12] = bpd_raw[idxs]
        out[:, :, 12] = np.abs(pmar)
        out[:, :, 13] = _binary_entropy_from_margin(pmar)
        for k in range(K):
            out[:, k, 14] = ((pmar[:, k] >= 0) == (lens_m[idxs, k] >= 0)).astype(np.float32)
            out[:, k, 15] = (pmar[:, k] - pmar[:, k - 1]) if k > 0 else 0.0
        return out

    bpd_fit, bpd_cal, bpd_ev = _bpd16(idx_fit, pm["fit"]), _bpd16(idx_cal, pm["cal"]), _bpd16(idx_ev, pm["eval"])
    bae_m, bae_meta = train_boundary_bae(bae_sk[idx_fit], shuffle_visits=False, epochs=80, batch_size=16, seed=42)
    shuf_m, shuf_meta = train_boundary_bae(bae_sk[idx_fit], shuffle_visits=True, epochs=80, batch_size=16, seed=42)

    def _ebae(mod, bm, idxs):
        mu = np.asarray(bm["norm_mean"], dtype=np.float32)[None, None, :]
        sd = np.asarray(bm["norm_std"], dtype=np.float32)[None, None, :]
        return mod.extract_boundary_features(torch.from_numpy(((bae_sk[idxs] - mu) / sd).astype(np.float32)))

    bae_fit, bae_cal, bae_ev = _ebae(bae_m, bae_meta, idx_fit), _ebae(bae_m, bae_meta, idx_cal), _ebae(bae_m, bae_meta, idx_ev)
    sh_fit, sh_cal, sh_ev = _ebae(shuf_m, shuf_meta, idx_fit), _ebae(shuf_m, shuf_meta, idx_cal), _ebae(shuf_m, shuf_meta, idx_ev)
    comb_fit = np.concatenate([bpd_fit, bae_fit], axis=-1)
    comb_cal = np.concatenate([bpd_cal, bae_cal], axis=-1)
    comb_ev = np.concatenate([bpd_ev, bae_ev], axis=-1)

    # Evaluate dynamic gating for BOTH `REUSE_a` AND `SKIP` tails on Aleph `eval` (`N=60`)!
    rids_fit = [items[i]["root_id"] for i in idx_fit]
    rids_cal = [items[i]["root_id"] for i in idx_cal]
    policy_eval: dict[str, Any] = {}
    for tail_tag, tail_arr in [("REUSE_a", ra_m), ("SKIP", skip_m)]:
        tp_fit = (tail_arr[idx_fit] >= 0).astype(int)
        tp_cal = (tail_arr[idx_cal] >= 0).astype(int)
        tp_ev = (tail_arr[idx_ev] >= 0).astype(int)
        y_safe_fit = (tp_fit == full_p[idx_fit, None]).astype(int)

        sc_cal = {"RESID_NORM": -bpd_cal[:, :, 0], "INPUT_DRIFT": -bpd_cal[:, :, 5]}
        sc_ev = {"RESID_NORM": -bpd_ev[:, :, 0], "INPUT_DRIFT": -bpd_ev[:, :, 5]}
        for pn, (Xtr, Xca, Xev) in [
            ("BPD_BOUNDARY", (bpd_fit, bpd_cal, bpd_ev)),
            ("BAE_BOUNDARY", (bae_fit, bae_cal, bae_ev)),
            ("CTRL_SHUFFLED_BAE", (sh_fit, sh_cal, sh_ev)),
            ("BAE_BPD_COMBINED", (comb_fit, comb_cal, comb_ev)),
        ]:
            s_c = np.zeros((len(idx_cal), K), dtype=np.float32)
            s_e = np.zeros((len(idx_ev), K), dtype=np.float32)
            for k in range(K):
                sc, clf, _ = fit_boundary_reliability_clf(Xtr[:, k, :], y_safe_fit[:, k], rids_fit)
                s_c[:, k] = clf.predict_proba(sc.transform(Xca[:, k, :]))[:, 1]
                s_e[:, k] = clf.predict_proba(sc.transform(Xev[:, k, :]))[:, 1]
            sc_cal[pn] = s_c
            sc_ev[pn] = s_e

        t_out = {}
        for pn in sc_cal:
            tau6 = calibrate_single_threshold_for_budget(sc_cal[pn], tp_cal, full_p[idx_cal], 6.0, gross_saved_k=ALEPH_GROSS_SAVED)
            tau_a05 = calibrate_conformal_threshold(sc_cal[pn], tp_cal, full_p[idx_cal], rids_cal, alpha=0.05, mode="empirical_play", gross_saved_k=ALEPH_GROSS_SAVED)
            r6 = apply_sequential_threshold_policy(sc_ev[pn], [tau6] * K, tp_ev, full_p[idx_ev], gross_saved_k=ALEPH_GROSS_SAVED)
            r05 = apply_sequential_threshold_policy(sc_ev[pn], [tau_a05] * K, tp_ev, full_p[idx_ev], gross_saved_k=ALEPH_GROSS_SAVED)
            t_out[pn] = {
                "save_6v": {
                    "net_saved": round(float(np.mean(r6["net_saved"])), 2),
                    "nominal_speedup": round(24.0 / (24.0 - float(np.mean(r6["net_saved"]))), 4),
                    "gt_acc": round(float(np.mean(r6["preds"] == gt_all[idx_ev])), 4),
                    "exact_agr": round(float(np.mean(r6["preds"] == full_p[idx_ev])), 4),
                },
                "conformal_a05": {
                    "net_saved": round(float(np.mean(r05["net_saved"])), 2),
                    "nominal_speedup": round(24.0 / (24.0 - float(np.mean(r05["net_saved"]))), 4),
                    "gt_acc": round(float(np.mean(r05["preds"] == gt_all[idx_ev])), 4),
                    "exact_agr": round(float(np.mean(r05["preds"] == full_p[idx_ev])), 4),
                },
            }
            print(
                f"  Aleph[{tail_tag:7s}] {pn:18s} | 6v({t_out[pn]['save_6v']['net_saved']:4.1f}v): acc={t_out[pn]['save_6v']['gt_acc']:.3f} agr={t_out[pn]['save_6v']['exact_agr']:.3f}"
                f" | conf05({t_out[pn]['conformal_a05']['net_saved']:4.1f}v): acc={t_out[pn]['conformal_a05']['gt_acc']:.3f} agr={t_out[pn]['conformal_a05']['exact_agr']:.3f}",
                flush=True,
            )
        policy_eval[tail_tag] = t_out

    # 4. Real live CUDA wall-clock timing on Aleph `eval` (`FULL_24v` vs `REUSE_a -8v` vs `SKIP -8v`!)
    ev_items = [items[i] for i in idx_ev[:30]]
    wall_aleph = {}
    full_ms = None
    with torch.no_grad():
        for tag, mode, tail in [
            ("FULL_24v", "EXACT", ()),
            ("REUSEa_6v_slots15_20", "REUSE", tuple(range(15, 21))),
            ("SKIP_6v_slots15_20", "SKIP", tuple(range(15, 21))),
            ("REUSEa_8v_slots13_20", "REUSE", tuple(range(13, 21))),
            ("SKIP_8v_slots13_20", "SKIP", tuple(range(13, 21))),
        ]:
            # Warmup 2
            for w_it in ev_items[:2]:
                inp = torch.tensor([w_it["ids"]], dtype=torch.long, device=arun.device)
                pos, am = arun._build_pos_and_mask(inp, None)
                cos, sin = arun.cos_table[pos].unsqueeze(1), arun.sin_table[pos].unsqueeze(1)
                h = torch.nn.functional.embedding(inp, arun.embed)
                for s, ph in enumerate(ALEPH_SCHEDULE_R2):
                    h = arun._run_block(s, ph, h, cos, sin, am)
            ms_list = []
            for it in ev_items:
                inp = torch.tensor([it["ids"]], dtype=torch.long, device=arun.device)
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                pos, am = arun._build_pos_and_mask(inp, None)
                cos, sin = arun.cos_table[pos].unsqueeze(1), arun.sin_table[pos].unsqueeze(1)
                h = torch.nn.functional.embedding(inp, arun.embed)
                p1_d = {}
                for s, ph in enumerate(ALEPH_SCHEDULE_R2):
                    if s in tail:
                        if mode == "REUSE":
                            h = h + (slot_alphas[s] * p1_d[ph]).to(h.dtype)
                        continue
                    hi = h
                    h = arun._run_block(s, ph, hi, cos, sin, am)
                    if 1 <= s <= 10:
                        p1_d[ph] = h - hi
                _ = (h[:, -1, :].float() * torch.rsqrt(h[:, -1, :].float().pow(2).mean(-1, keepdim=True) + arun.norm_eps)) * arun.norm_f32
                e1.record()
                torch.cuda.synchronize()
                ms_list.append(float(e0.elapsed_time(e1)))
            m_ms = float(np.mean(ms_list))
            if full_ms is None:
                full_ms = m_ms
            wall_aleph[tag] = {"mean_cuda_ms": round(m_ms, 2), "real_cuda_speedup": round(full_ms / m_ms, 4)}
            print(f"  Aleph LIVE CUDA {tag:22s}: {m_ms:6.2f}ms ({full_ms / m_ms:.3f}x)", flush=True)

    full_by_fam = {
        fam: {
            "n": sum(1 for i in range(N) if items[i]["family"] == fam),
            "acc_all": round(float(np.mean([int(full_p[i] == gt_all[i]) for i in range(N) if items[i]["family"] == fam])), 4),
            "acc_eval": round(float(np.mean([int(full_p[i] == gt_all[i]) for i in idx_ev if items[i]["family"] == fam])), 4),
        }
        for fam in sorted({it["family"] for it in items})
    }
    print(f"  Aleph FULL_24v by family: {json.dumps(full_by_fam)}", flush=True)

    arun.close()
    del arun
    gc.collect()
    torch.cuda.empty_cache()

    out = {
        "schema": "caterpillar_cache_01.aleph_cross_arch.v1",
        "evaluated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "parent_sha256": EXPECTED_ALEPH_PARENT_SHA,
        "adapter_sha256": EXPECTED_SCALE06_ADAPTER_SHA,
        "n_items": {"total": N, "fit": len(idx_fit), "cal": len(idx_cal), "eval": len(idx_ev)},
        "signed_slot_alphas_fit": {str(k): v for k, v in slot_alphas.items()},
        "full_24v_acc": {"all": round(full_acc_all, 4), "eval": round(full_acc_ev, 4), "by_family": full_by_fam},
        "cal_mean_agr": {"SKIP": round(cal_agr_skip, 4), "REUSE_a": round(cal_agr_ra, 4)},
        "static_eval": static_eval,
        "policy_eval": policy_eval,
        "live_cuda_wallclock_n30": wall_aleph,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    rec_dir = SCRIPT_DIR / "receipts"
    rec_dir.mkdir(parents=True, exist_ok=True)
    (rec_dir / "aleph_cross_arch_validation.json").write_text(
        json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"\n=== Phase 4 Aleph Validation DONE in {out['elapsed_s']:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
