#!/usr/bin/env python3
"""Track 3: Aleph-A-1B (`scale06_ordinary_5m`, 24v) Competent Multi-Token JSON Validation + Separate BPD/BAE Audit.

Tests Aleph on its GENUINELY COMPETENT multi-token JSON suites (using natural `<|im_start|>assistant\n`
format + 24-slot KV cache + all 168 `24x7` `scale06_ordinary_5m` LoRA pairs, boundaries `(12, 14, 16, 18)`):
  1. `DistillBench-Fresh-02` (brand-new domain-disjoint procedural roots, ZERO overlap with train/dev/confirmation):
     `db_fit (32)` + `db_cal (24)` -> freeze strictly BEFORE sealed `db_confirm (64 fresh roots >= 59)`!
  2. `MRMB_DEV` (`96` non-sealed roots across 6 MCP retrieval/custody families):
     `mrmb_fit (24)` + `mrmb_cal (18)` -> held-out `mrmb_eval (42 roots)`!

Executes ACTUAL 24-slot KV-cached multi-token greedy JSON decoding (disk-resumable per split & arm!) with
synchronized `torch.cuda.Event` wall-clock latency & tok/s across:
  - `FULL_24v` (`1.000x` strict fixed-work)
  - `FIXED_SKIP_DECODE_4v`, `FIXED_SKIP_DECODE_2v` (reduced-work skip)
  - `FIXED_REUSE_DECODE_6v`, `FIXED_REUSE_DECODE_4v`, `FIXED_REUSE_DECODE_2v` (signed per-block Caterpillar reuse)
  - `RESID_NORM_TOKEN_MATCHED` (scalar residual-norm matched on `cal` to `FUSED_TOKEN_LINEAR_a02` budget)
  - `FUSED_TOKEN_LINEAR_a02`, `FUSED_TOKEN_LINEAR_a05`, `FUSED_TOKEN_MLP_a02` (zero-sync GPU static gate per token!)
  - `FUSED_PROMPT_LINEAR_a05` (exact prefill + 1-shot prefill static gate -> locked decode reuse!)

Also exports the STRICTLY SEPARATE BPD vs Temporal-BAE vs `CTRL_SHUFFLED_BAE` audit on Aleph's `106`
competent eval roots (`64` DB + `42` MRMB) to `receipts/bpd_vs_bae_separate_aleph.json`!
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

from caterpillar_cache_02.aleph_fused_runner import (
    ALEPH_BOUNDARIES,
    ALEPH_GROSS_SAVED,
    EXPECTED_ALEPH_PARENT_SHA,
    EXPECTED_SCALE06_ADAPTER_SHA,
    AlephFusedCaterpillarRunner,
)
from caterpillar_cache_02.bpd_bae_separate import (
    BoundaryBAE,
    apply_sequential_threshold_policy,
    calibrate_conformal_threshold,
    calibrate_threshold_for_budget,
    fit_reliability_clf,
    holm_bonferroni,
    make_fixed_sketch,
    paired_root_contrast,
    train_boundary_bae,
)
from caterpillar_cache_02.cohorts import (
    generate_distillbench_fresh_02,
    load_aleph_mrmb_dev_splits,
    verify_distillbench_output,
    verify_mrmb_output,
)
from caterpillar_cache_02.fused_static_gate import FusedStaticLinearGate, FusedStaticMLPGate

ALEPH_PARENT = Path(r"D:\aleph-500m-npu-work\checkpoints\exports\phase10_silico_overnight_20261223\s1_500m_rem_2k\final_step11344\s1_500m_rem_2k_final_step11344_weights.safetensors")
ALEPH_ADAPTER = Path.home() / ".gemini/antigravity/scratch/aleph_sft_scale_06/runs/ordinary_5m/scale06_ordinary_5m_final.safetensors"
ALEPH_TOK = Path(r"D:\aleph-11b-eval\aleph_a_1b_s104_llama24_hf")
MRMB_DEV_PATH = Path.home() / ".gemini/antigravity/scratch/MCPApps-recursive-ws/experiments/mcp-retrieval-mesh-bench/data/dev.jsonl"
CACHE_DIR = Path.home() / ".gemini/antigravity/scratch/caterpillar_cache_02_banks"
RECEIPTS_DIR = SCRIPT_DIR / "receipts"


def _strat_take(rows: list[dict[str, Any]], per_fam: int) -> list[dict[str, Any]]:
    by_f: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_f.setdefault(str(r["family"]), []).append(r)
    out = []
    for f in sorted(by_f):
        out.extend(by_f[f][:per_fam])
    return out


def _prep_rows(rows: list[dict[str, Any]], tok: Any) -> list[dict[str, Any]]:
    out = []
    for r in rows:
        rc = dict(r)
        rc["ids"] = tok.encode(r["chat_prompt"], add_special_tokens=False)
        rc["max_new"] = 44 if r["suite"] == "distillbench_fresh_02" else 76
        out.append(rc)
    return out


def _verify_row(txt: str, r: dict[str, Any]) -> dict[str, bool]:
    if r["suite"] == "distillbench_fresh_02":
        return verify_distillbench_output(txt, r)
    return verify_mrmb_output(txt, r)


def _extract_aleph_supervision_cached(
    arun: AlephFusedCaterpillarRunner,
    rows: list[dict[str, Any]],
    tok: Any,
    slot_alphas: dict[int, float],
    sketch_R: torch.Tensor,
    tag: str,
) -> dict[str, Any]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    npz_p = CACHE_DIR / f"aleph_sup_{tag}.npz"
    meta_p = CACHE_DIR / f"aleph_sup_{tag}_meta.json"
    if npz_p.is_file() and meta_p.is_file():
        z = np.load(npz_p)
        m = json.loads(meta_p.read_text(encoding="utf-8"))
        print(f"  [Track 3 Extract] {tag}: CACHED on disk (N={len(rows)}, dec_toks={z['h_dec'].shape[0]}, FULL={m['full_strict_acc']*100:.1f}%)", flush=True)
        return {
            "h_dec": z["h_dec"], "rn_dec": z["rn_dec"], "safe_dec": z["safe_dec"], "rid_dec": m["rid_dec"],
            "h_pre": z["h_pre"], "rn_pre": z["rn_pre"], "bpd_pre": z["bpd_pre"], "bae_pre": z["bae_pre"],
            "safe_prompt": z["safe_prompt"], "rid_pre": m["rid_pre"], "full_strict_acc": m["full_strict_acc"],
        }

    t0 = time.perf_counter()
    h_dec, rn_dec, safe_dec, rid_dec = [], [], [], []
    h_pre, rn_pre, bpd_pre, bae_pre, rid_pre = [], [], [], [], []
    full_strict = []
    for idx, r in enumerate(rows):
        sup = arun.extract_multitoken_step_supervision(
            r["ids"], slot_alphas=slot_alphas, max_new_tokens=r["max_new"], sketch_R=sketch_R,
        )
        txt = tok.decode(sup["gen_ids"], skip_special_tokens=True)
        v = _verify_row(txt, r)
        full_strict.append(int(v["strict_pass"]))
        h_pre.append(sup["h_steps"][0])
        rn_pre.append(sup["rn_steps"][0])
        bpd_pre.append(sup["prefill_bpd_8d"])
        bae_pre.append(sup["prefill_bae_sk"])
        rid_pre.append(str(r["root_id"]))
        if sup["h_steps"].shape[0] > 1:
            h_dec.append(sup["h_steps"][1:])
            rn_dec.append(sup["rn_steps"][1:])
            safe_dec.append(sup["safe_reuse"][1:])
            rid_dec.extend([str(r["root_id"])] * (sup["h_steps"].shape[0] - 1))
        if (idx + 1) % 16 == 0:
            torch.cuda.empty_cache()

    # Exact whole-sequence prompt safety for `FIXED_REUSE_DECODE` at k=0..3!
    K = len(ALEPH_BOUNDARIES)
    safe_prompt = np.zeros((len(rows), K), dtype=np.int32)
    for k in range(K):
        for i, r in enumerate(rows):
            res = arun.greedy_decode_live_fused(
                r["ids"], mode="FIXED_REUSE_DECODE", slot_alphas=slot_alphas, fixed_k=k, max_new_tokens=r["max_new"],
            )
            txt = tok.decode(res["gen_ids"], skip_special_tokens=True)
            v = _verify_row(txt, r)
            safe_prompt[i, k] = int(v["strict_pass"]) if full_strict[i] == 1 else int(v["json_valid"])
        torch.cuda.empty_cache()

    out = {
        "h_dec": np.concatenate(h_dec, axis=0),
        "rn_dec": np.concatenate(rn_dec, axis=0)[..., None],
        "safe_dec": np.concatenate(safe_dec, axis=0),
        "rid_dec": rid_dec,
        "h_pre": np.stack(h_pre, axis=0),
        "rn_pre": np.stack(rn_pre, axis=0)[..., None],
        "bpd_pre": np.stack(bpd_pre, axis=0),
        "bae_pre": np.stack(bae_pre, axis=0),
        "safe_prompt": safe_prompt,
        "rid_pre": rid_pre,
        "full_strict_acc": float(np.mean(full_strict)),
    }
    np.savez_compressed(
        npz_p,
        h_dec=out["h_dec"], rn_dec=out["rn_dec"], safe_dec=out["safe_dec"],
        h_pre=out["h_pre"], rn_pre=out["rn_pre"], bpd_pre=out["bpd_pre"], bae_pre=out["bae_pre"],
        safe_prompt=out["safe_prompt"],
    )
    meta_p.write_text(json.dumps({
        "rid_dec": rid_dec, "rid_pre": rid_pre, "full_strict_acc": out["full_strict_acc"],
    }), encoding="utf-8", newline="\n")
    print(
        f"  [Track 3 Extract] {tag}: N={len(rows)}, dec_toks={out['h_dec'].shape[0]}, "
        f"FULL_strict={out['full_strict_acc']*100:.1f}%, tok_safe={out['safe_dec'].mean(axis=0).round(3).tolist()}, "
        f"prm_safe={safe_prompt.mean(axis=0).round(3).tolist()} ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )
    return out


def _eval_aleph_live_suite(
    arun: AlephFusedCaterpillarRunner,
    rows: list[dict[str, Any]],
    tok: Any,
    slot_alphas: dict[int, float],
    arms: list[tuple[str, str, Any, int, float | None, float | None]],
    suite_tag: str,
) -> tuple[dict[str, Any], dict[str, list[dict[str, bool]]]]:
    K = len(ALEPH_BOUNDARIES)
    full_ms = None
    full_texts: list[str] = []
    out_arms: dict[str, Any] = {}
    root_strict: dict[str, list[float]] = {}
    per_arm_ver: dict[str, list[dict[str, bool]]] = {}

    for tag, mode, g_mod, fk, rn_tau, p_tau in arms:
        cache_p = CACHE_DIR / f"aleph_arm_{suite_tag}_{tag}.json"
        if cache_p.is_file():
            ca = json.loads(cache_p.read_text(encoding="utf-8"))
            texts, ms_list, tot_steps, tot_vis, k_counts = ca["texts"], ca["ms_list"], ca["tot_steps"], ca["tot_vis"], ca["k_counts"]
        else:
            if g_mod is not None and p_tau is not None:
                g_mod.set_prob_thresholds([p_tau] * K)
            for w in rows[:1]:
                _ = arun.greedy_decode_live_fused(
                    w["ids"], mode=mode, slot_alphas=slot_alphas, gate=g_mod, fixed_k=fk,
                    resid_norm_tau=rn_tau, max_new_tokens=w["max_new"],
                )
            torch.cuda.synchronize()
            ms_list, texts = [], []
            tot_steps = tot_vis = 0
            k_counts = [0, 0, 0, 0, 0]
            for i, r in enumerate(rows):
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                res = arun.greedy_decode_live_fused(
                    r["ids"], mode=mode, slot_alphas=slot_alphas, gate=g_mod, fixed_k=fk,
                    resid_norm_tau=rn_tau, max_new_tokens=r["max_new"],
                )
                e1.record()
                torch.cuda.synchronize()
                ms_list.append(float(e0.elapsed_time(e1)))
                tot_steps += int(res["steps"])
                tot_vis += int(res["visits_executed"])
                for ck in res["chosen_ks"]:
                    k_counts[ck] += 1
                texts.append(tok.decode(res["gen_ids"], skip_special_tokens=True))
                if (i + 1) % 24 == 0:
                    torch.cuda.empty_cache()
            cache_p.write_text(json.dumps({
                "texts": texts, "ms_list": ms_list, "tot_steps": tot_steps, "tot_vis": tot_vis, "k_counts": k_counts,
            }), encoding="utf-8", newline="\n")

        if tag == "FULL_24v":
            full_texts = texts
            full_ms = float(np.mean(ms_list))

        ok_dec, ok_strict, ok_json, str_agr = [], [], [], []
        v_list = []
        for i, (r, txt) in enumerate(zip(rows, texts)):
            v = _verify_row(txt, r)
            v_list.append(v)
            ok_json.append(int(v["json_valid"]))
            ok_dec.append(int(v.get("decision_exact", v.get("action_exact", False))))
            ok_strict.append(int(v["strict_pass"]))
            str_agr.append(1 if tag == "FULL_24v" else int(txt.strip() == full_texts[i].strip()))
        per_arm_ver[tag] = v_list

        m_ms = float(np.mean(ms_list))
        m_vis = tot_vis / max(1, tot_steps)
        tps = tot_steps / (sum(ms_list) / 1000.0)
        root_strict[tag] = [float(x) for x in ok_strict]
        rec = {
            "n_roots": len(rows),
            "decision_or_action_acc": round(float(np.mean(ok_dec)), 4),
            "strict_pass": round(float(np.mean(ok_strict)), 4),
            "json_valid": round(float(np.mean(ok_json)), 4),
            "exact_str_agreement_vs_full": round(float(np.mean(str_agr)), 4),
            "mean_gen_steps": round(tot_steps / len(rows), 2),
            "mean_visits_per_step": round(m_vis, 2),
            "nominal_compute_speedup": round(24.0 / m_vis, 4),
            "mean_cuda_ms": round(m_ms, 2),
            "decode_tok_per_s": round(tps, 2),
            "real_cuda_wallclock_speedup": round(full_ms / m_ms, 4),
            "latency_reduction_pct": round((1.0 - m_ms / full_ms) * 100.0, 2),
            "boundary_exit_hist_k0_k1_k2_k3_full": k_counts,
        }
        out_arms[tag] = rec
        print(
            f"  ALEPH[{suite_tag:11s}] {tag:24s} | dec/act={rec['decision_or_action_acc']*100:5.1f}% strict={rec['strict_pass']*100:5.1f}% "
            f"strAgr={rec['exact_str_agreement_vs_full']*100:5.1f}% | v/st={m_vis:4.1f} ({rec['nominal_compute_speedup']:.3f}x nom) | "
            f"{m_ms:6.1f}ms ({rec['real_cuda_wallclock_speedup']:.3f}x REAL, {tps:4.1f} tok/s)",
            flush=True,
        )

    pairs = [
        ("FUSED_TOKEN_LIN_a02__minus__FIXED_SKIP_4v", root_strict["FUSED_TOKEN_LINEAR_a02"], root_strict["FIXED_SKIP_DECODE_4v"]),
        ("FUSED_TOKEN_LIN_a02__minus__FIXED_SKIP_2v", root_strict["FUSED_TOKEN_LINEAR_a02"], root_strict["FIXED_SKIP_DECODE_2v"]),
        ("FUSED_TOKEN_LIN_a02__minus__FIXED_REUSE_4v", root_strict["FUSED_TOKEN_LINEAR_a02"], root_strict["FIXED_REUSE_DECODE_4v"]),
        ("FUSED_TOKEN_LIN_a02__minus__RESID_NORM_MATCHED", root_strict["FUSED_TOKEN_LINEAR_a02"], root_strict["RESID_NORM_TOKEN_MATCHED"]),
        ("FUSED_TOKEN_LIN_a05__minus__FIXED_SKIP_4v", root_strict["FUSED_TOKEN_LINEAR_a05"], root_strict["FIXED_SKIP_DECODE_4v"]),
        ("FUSED_TOKEN_MLP_a02__minus__FUSED_TOKEN_LIN_a02", root_strict["FUSED_TOKEN_MLP_a02"], root_strict["FUSED_TOKEN_LINEAR_a02"]),
        ("FUSED_PROMPT_LIN_a05__minus__FIXED_REUSE_4v", root_strict["FUSED_PROMPT_LINEAR_a05"], root_strict["FIXED_REUSE_DECODE_4v"]),
    ]
    c_map = {nm: paired_root_contrast(a, b) for nm, a, b in pairs}
    hp = holm_bonferroni([c_map[nm]["wilcoxon_p"] for nm, _, _ in pairs])
    for (nm, _, _), p_adj in zip(pairs, hp):
        c_map[nm]["holm_p"] = p_adj

    return {"n_roots": len(rows), "arms": out_arms, "paired_root_contrasts_strict_pass": c_map}, per_arm_ver


def main() -> None:
    t0 = time.perf_counter()
    print("=== [Track 3] Aleph-A-1B (`scale06_ordinary_5m`, 24v) Competent Multi-Token JSON Validation ===", flush=True)
    tok = AutoTokenizer.from_pretrained(str(ALEPH_TOK), local_files_only=True)
    arun = AlephFusedCaterpillarRunner(
        ALEPH_PARENT, adapter_path=ALEPH_ADAPTER, device="cuda",
        expected_parent_sha=EXPECTED_ALEPH_PARENT_SHA, expected_adapter_sha=EXPECTED_SCALE06_ADAPTER_SHA,
    )
    sketch_R = torch.from_numpy(make_fixed_sketch(arun.dim, 64, seed=2028091)).to(arun.device)

    db_splits = generate_distillbench_fresh_02()["splits"]
    mrmb_splits = load_aleph_mrmb_dev_splits(MRMB_DEV_PATH)

    fit_rows = _prep_rows(_strat_take(db_splits["db_fit"], 8) + _strat_take(mrmb_splits["mrmb_fit"], 4), tok)    # 32 + 24 = 56 fit roots
    cal_rows = _prep_rows(_strat_take(db_splits["db_cal"], 6) + _strat_take(mrmb_splits["mrmb_cal"], 3), tok)    # 24 + 18 = 42 cal roots
    db_cf_rows = _prep_rows(_strat_take(db_splits["db_confirm"], 16), tok)                                        # 64 fresh sealed DB roots (>= 59!)
    mrmb_ev_rows = _prep_rows(mrmb_splits["mrmb_eval"], tok)                                                      # 42 held-out MRMB roots!

    kv_parity = arun.verify_kv_cache_parity(fit_rows[0]["ids"], n_steps=6)
    print(f"  [Aleph] 24-slot KV-cache parity max|diff| = {kv_parity:.4e}", flush=True)

    # 1. Fit signed per-block alphas strictly on `fit_rows`!
    alpha_p = CACHE_DIR / "aleph_signed_alphas_fit56.json"
    if alpha_p.is_file():
        slot_alphas = {int(k): float(v) for k, v in json.loads(alpha_p.read_text(encoding="utf-8")).items()}
    else:
        slot_alphas = arun.fit_signed_alphas([r["ids"] for r in fit_rows])
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        alpha_p.write_text(json.dumps({str(k): v for k, v in slot_alphas.items()}, indent=2) + "\n", encoding="utf-8")
    print(f"  [Aleph] Fit-only signed Pass-2 alphas: {slot_alphas}", flush=True)

    # 2. Extract supervision strictly on `fit_rows` and `cal_rows` (`sealed_reads = 0`, disk-cached!)
    d_fit = _extract_aleph_supervision_cached(arun, fit_rows, tok, slot_alphas, sketch_R, "fit_db32_mrmb24")
    d_cal = _extract_aleph_supervision_cached(arun, cal_rows, tok, slot_alphas, sketch_R, "cal_db24_mrmb18")

    # 3. Fit & freeze cheap GPU static gates + separately fit BPD/BAE/Shuffled-BAE!
    K = len(ALEPH_BOUNDARIES)
    tok_lin, tok_lin_meta = FusedStaticLinearGate.fit_from_arrays(d_fit["h_dec"], d_fit["safe_dec"], d_fit["rid_dec"], scalars_train_nks=d_fit["rn_dec"])
    tok_mlp, tok_mlp_meta = FusedStaticMLPGate.fit_from_arrays(d_fit["h_dec"], d_fit["safe_dec"], scalars_train_nks=d_fit["rn_dec"], hidden_dim=64, epochs=100, seed=42)
    prm_lin, prm_lin_meta = FusedStaticLinearGate.fit_from_arrays(d_fit["h_pre"], d_fit["safe_prompt"], d_fit["rid_pre"], scalars_train_nks=d_fit["rn_pre"])

    sc_ca_tlin = tok_lin.predict_probs_np(d_cal["h_dec"], d_cal["rn_dec"])
    sc_ca_tmlp = tok_mlp.predict_probs_np(d_cal["h_dec"], d_cal["rn_dec"])
    sc_ca_trn = -d_cal["rn_dec"][:, :, 0]
    sc_ca_plin = prm_lin.predict_probs_np(d_cal["h_pre"], d_cal["rn_pre"])

    tau_lin_a02 = calibrate_conformal_threshold(sc_ca_tlin, d_cal["safe_dec"], d_cal["rid_dec"], ALEPH_GROSS_SAVED, alpha=0.02, mode="empirical_play")
    tau_lin_a05 = calibrate_conformal_threshold(sc_ca_tlin, d_cal["safe_dec"], d_cal["rid_dec"], ALEPH_GROSS_SAVED, alpha=0.05, mode="empirical_play")
    tau_mlp_a02 = calibrate_conformal_threshold(sc_ca_tmlp, d_cal["safe_dec"], d_cal["rid_dec"], ALEPH_GROSS_SAVED, alpha=0.02, mode="empirical_play")

    cal_ones = np.ones(d_cal["safe_dec"].shape[0], dtype=int)
    cal_a02_sav = float(np.mean(apply_sequential_threshold_policy(sc_ca_tlin, [tau_lin_a02] * K, d_cal["safe_dec"], cal_ones, ALEPH_GROSS_SAVED)["saved"]))
    tau_rn_matched = calibrate_threshold_for_budget(sc_ca_trn, ALEPH_GROSS_SAVED, max(1.0, cal_a02_sav))

    taus = {
        "FUSED_TOKEN_LINEAR_a02": tau_lin_a02,
        "FUSED_TOKEN_LINEAR_a05": tau_lin_a05,
        "FUSED_TOKEN_MLP_a02": tau_mlp_a02,
        "RESID_NORM_TOKEN_MATCHED": tau_rn_matched,
        "FUSED_PROMPT_LINEAR_a05": calibrate_conformal_threshold(sc_ca_plin, d_cal["safe_prompt"], d_cal["rid_pre"], ALEPH_GROSS_SAVED, alpha=0.05, mode="empirical_play"),
    }

    # Separate BPD / BAE / CTRL_SHUFFLED_BAE fit strictly on `fit` prefill states (isolated from systems gate!)
    bae_m, bae_meta = train_boundary_bae(d_fit["bae_pre"], shuffle_visits=False, epochs=80, batch_size=16, seed=42)
    shuf_m, shuf_meta = train_boundary_bae(d_fit["bae_pre"], shuffle_visits=True, epochs=80, batch_size=16, seed=42)
    assert bae_meta["trainable_params"] == shuf_meta["trainable_params"]
    assert bae_meta["tokens_exposed"] == shuf_meta["tokens_exposed"]

    def _ebae(mod, bm, sk):
        mu = np.asarray(bm["norm_mean"], dtype=np.float32)[None, None, :]
        sd = np.asarray(bm["norm_std"], dtype=np.float32)[None, None, :]
        return mod.extract_boundary_features(torch.from_numpy(((sk - mu) / sd).astype(np.float32)))

    sep_feats_fit = {"BPD_BOUNDARY": d_fit["bpd_pre"], "BAE_TEMPORAL": _ebae(bae_m, bae_meta, d_fit["bae_pre"]), "CTRL_SHUFFLED_BAE": _ebae(shuf_m, shuf_meta, d_fit["bae_pre"])}
    sep_feats_cal = {"BPD_BOUNDARY": d_cal["bpd_pre"], "BAE_TEMPORAL": _ebae(bae_m, bae_meta, d_cal["bae_pre"]), "CTRL_SHUFFLED_BAE": _ebae(shuf_m, shuf_meta, d_cal["bae_pre"])}
    sep_clfs: dict[str, list[tuple[Any, Any]]] = {}
    sep_taus: dict[str, dict[str, float]] = {}
    for pn in sep_feats_fit:
        clist = []
        sc_c = np.zeros((len(cal_rows), K), dtype=np.float32)
        for k in range(K):
            sc_k, clf_k, _ = fit_reliability_clf(sep_feats_fit[pn][:, k, :], d_fit["safe_prompt"][:, k], d_fit["rid_pre"])
            sc_c[:, k] = clf_k.predict_proba(sc_k.transform(sep_feats_cal[pn][:, k, :]))[:, 1]
            clist.append((sc_k, clf_k))
        sep_clfs[pn] = clist
        sep_taus[pn] = {
            "budget_2v_tau": calibrate_threshold_for_budget(sc_c, ALEPH_GROSS_SAVED, 2.0),
            "budget_4v_tau": calibrate_threshold_for_budget(sc_c, ALEPH_GROSS_SAVED, 4.0),
            "conformal_a05_tau": calibrate_conformal_threshold(sc_c, d_cal["safe_prompt"], d_cal["rid_pre"], ALEPH_GROSS_SAVED, alpha=0.05, mode="empirical_play"),
        }
    sep_taus["FUSED_PROMPT_LINEAR"] = {
        "budget_2v_tau": calibrate_threshold_for_budget(sc_ca_plin, ALEPH_GROSS_SAVED, 2.0),
        "budget_4v_tau": calibrate_threshold_for_budget(sc_ca_plin, ALEPH_GROSS_SAVED, 4.0),
        "conformal_a05_tau": taus["FUSED_PROMPT_LINEAR_a05"],
    }

    frozen_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    RECEIPTS_DIR.mkdir(parents=True, exist_ok=True)
    (RECEIPTS_DIR / "track3_aleph_gates_frozen.json").write_text(
        json.dumps({
            "schema": "caterpillar_cache_02.track3_aleph_frozen.v2",
            "frozen_utc": frozen_utc,
            "sealed_reads": 0,
            "parent_sha256": EXPECTED_ALEPH_PARENT_SHA,
            "adapter_sha256": EXPECTED_SCALE06_ADAPTER_SHA,
            "boundaries": list(ALEPH_BOUNDARIES),
            "gross_saved": list(ALEPH_GROSS_SAVED),
            "cal_lin_a02_mean_saved_v": round(cal_a02_sav, 2),
            "signed_slot_alphas": {str(k): v for k, v in slot_alphas.items()},
            "gates_meta": {"tok_lin": tok_lin_meta, "tok_mlp": tok_mlp_meta, "prm_lin": prm_lin_meta},
            "taus": taus,
        }, indent=2, sort_keys=True) + "\n",
        encoding="utf-8", newline="\n",
    )
    print(f"  [Track 3 Freeze] Frozen at {frozen_utc} (sealed_reads=0): cal_a02_saved={cal_a02_sav:.2f}v, taus={ {k: round(v, 4) for k, v in taus.items()} }", flush=True)

    # 4. ACTUAL LIVE MULTI-TOKEN GREEDY DECODING ON SEALED `DistillBench-Fresh-02 (64)` & HELD-OUT `MRMB_DEV (42)`!
    tok_lin_g = tok_lin.to("cuda").eval()
    tok_mlp_g = tok_mlp.to("cuda").eval()
    prm_lin_g = prm_lin.to("cuda").eval()

    arms = [
        ("FULL_24v", "FULL", None, 0, None, None),
        ("FIXED_SKIP_DECODE_4v", "FIXED_SKIP_DECODE", None, 2, None, None),
        ("FIXED_SKIP_DECODE_2v", "FIXED_SKIP_DECODE", None, 3, None, None),
        ("FIXED_REUSE_DECODE_6v", "FIXED_REUSE_DECODE", None, 1, None, None),
        ("FIXED_REUSE_DECODE_4v", "FIXED_REUSE_DECODE", None, 2, None, None),
        ("FIXED_REUSE_DECODE_2v", "FIXED_REUSE_DECODE", None, 3, None, None),
        ("RESID_NORM_TOKEN_MATCHED", "RESID_NORM_TOKEN", None, 0, float(taus["RESID_NORM_TOKEN_MATCHED"]), None),
        ("FUSED_TOKEN_LINEAR_a02", "FUSED_TOKEN_GATE", tok_lin_g, 0, None, float(taus["FUSED_TOKEN_LINEAR_a02"])),
        ("FUSED_TOKEN_LINEAR_a05", "FUSED_TOKEN_GATE", tok_lin_g, 0, None, float(taus["FUSED_TOKEN_LINEAR_a05"])),
        ("FUSED_TOKEN_MLP_a02", "FUSED_TOKEN_GATE", tok_mlp_g, 0, None, float(taus["FUSED_TOKEN_MLP_a02"])),
        ("FUSED_PROMPT_LINEAR_a05", "FUSED_PROMPT_GATE", prm_lin_g, 0, None, float(taus["FUSED_PROMPT_LINEAR_a05"])),
    ]

    db_res, db_ver = _eval_aleph_live_suite(arun, db_cf_rows, tok, slot_alphas, arms, "DB_Fresh64")
    mrmb_res, mrmb_ver = _eval_aleph_live_suite(arun, mrmb_ev_rows, tok, slot_alphas, arms, "MRMB_Eval42")

    # 5. Strictly separate BPD vs Temporal-BAE vs CTRL_SHUFFLED_BAE audit on Aleph eval roots (`64 + 42 = 106` roots!)
    # Uses FAST 1-pass prefill extraction (<5s!) + reuses exact `FIXED_REUSE_DECODE_{6v,4v,2v}` outcomes already computed!
    print("\n=== [Track 3 -> 4 Separate Audit] Extracting Aleph prefill BPD/BAE on eval roots (N=106) ===", flush=True)
    eval_all = db_cf_rows + mrmb_ev_rows
    ev_h, ev_rn, ev_bpd, ev_bae = [], [], [], []
    for r in eval_all:
        po = arun.extract_prefill_observables(r["ids"], sketch_R=sketch_R)
        ev_h.append(po["h_pre"])
        ev_rn.append(po["rn_pre"])
        ev_bpd.append(po["bpd_pre"])
        ev_bae.append(po["bae_pre"])
    ev_h_np = np.stack(ev_h, axis=0)
    ev_rn_np = np.stack(ev_rn, axis=0)[..., None]
    ev_bpd_np = np.stack(ev_bpd, axis=0)
    ev_bae_np = np.stack(ev_bae, axis=0)

    # Assemble exact `safe_prompt` [106, 4] from already-run arms for k=1,2,3 (and run k=0 only where k=1 passed, else 0!)
    full_v_all = db_ver["FULL_24v"] + mrmb_ver["FULL_24v"]
    arm_v_by_k = {
        1: db_ver["FIXED_REUSE_DECODE_6v"] + mrmb_ver["FIXED_REUSE_DECODE_6v"],
        2: db_ver["FIXED_REUSE_DECODE_4v"] + mrmb_ver["FIXED_REUSE_DECODE_4v"],
        3: db_ver["FIXED_REUSE_DECODE_2v"] + mrmb_ver["FIXED_REUSE_DECODE_2v"],
    }
    safe_prompt_ev = np.zeros((len(eval_all), K), dtype=np.int32)
    for i, r in enumerate(eval_all):
        f_ok = int(full_v_all[i]["strict_pass"])
        for k in (1, 2, 3):
            vk = arm_v_by_k[k][i]
            safe_prompt_ev[i, k] = int(vk["strict_pass"]) if f_ok == 1 else int(vk["json_valid"])
        if safe_prompt_ev[i, 1] == 1:
            res0 = arun.greedy_decode_live_fused(r["ids"], mode="FIXED_REUSE_DECODE", slot_alphas=slot_alphas, fixed_k=0, max_new_tokens=r["max_new"])
            v0 = _verify_row(tok.decode(res0["gen_ids"], skip_special_tokens=True), r)
            safe_prompt_ev[i, 0] = int(v0["strict_pass"]) if f_ok == 1 else int(v0["json_valid"])

    sep_feats_ev = {
        "BPD_BOUNDARY": ev_bpd_np,
        "BAE_TEMPORAL": _ebae(bae_m, bae_meta, ev_bae_np),
        "CTRL_SHUFFLED_BAE": _ebae(shuf_m, shuf_meta, ev_bae_np),
    }
    sc_ev_map: dict[str, np.ndarray] = {
        "FUSED_PROMPT_LINEAR": prm_lin.cpu().predict_probs_np(ev_h_np, ev_rn_np),
    }
    for pn, Xev in sep_feats_ev.items():
        s = np.zeros((len(eval_all), K), dtype=np.float32)
        for k, (sc_k, clf_k) in enumerate(sep_clfs[pn]):
            s[:, k] = clf_k.predict_proba(sc_k.transform(Xev[:, k, :]))[:, 1]
        sc_ev_map[pn] = s

    full_ones = np.ones(len(eval_all), dtype=int)
    sep_out: dict[str, Any] = {
        "schema": "caterpillar_cache_02.bpd_vs_bae_separate_aleph.v2",
        "evaluated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_eval_roots": len(eval_all),
        "eval_prompt_safe_by_k": [round(float(x), 4) for x in safe_prompt_ev.mean(axis=0)],
        "bae_exposure_audit": {
            "BAE_TEMPORAL": {k: v for k, v in bae_meta.items() if k not in ("norm_mean", "norm_std")},
            "CTRL_SHUFFLED_BAE": {k: v for k, v in shuf_meta.items() if k not in ("norm_mean", "norm_std")},
        },
        "policies": {},
        "paired_root_contrasts": {},
    }
    r_ok_map: dict[str, dict[str, list[float]]] = {}
    for reg, tkey in [("budget_2v", "budget_2v_tau"), ("budget_4v", "budget_4v_tau"), ("conformal_a05", "conformal_a05_tau")]:
        r_ok_map[reg] = {}
        for pn, sc in sc_ev_map.items():
            res = apply_sequential_threshold_policy(sc, [float(sep_taus[pn][tkey])] * K, safe_prompt_ev, full_ones, ALEPH_GROSS_SAVED)
            msav = float(np.mean(res["saved"]))
            acc = float(np.mean(res["out_ok"]))
            r_ok_map[reg][pn] = [float(x) for x in res["out_ok"]]
            sep_out["policies"].setdefault(pn, {})[reg] = {
                "mean_saved_visits": round(msav, 2),
                "nominal_speedup": round(24.0 / (24.0 - msav), 4),
                "safe_exact_rate": round(acc, 4),
            }
        pairs = [
            ("BAE_TEMPORAL__minus__CTRL_SHUFFLED_BAE", r_ok_map[reg]["BAE_TEMPORAL"], r_ok_map[reg]["CTRL_SHUFFLED_BAE"]),
            ("FUSED_PROMPT_LINEAR__minus__BPD_BOUNDARY", r_ok_map[reg]["FUSED_PROMPT_LINEAR"], r_ok_map[reg]["BPD_BOUNDARY"]),
            ("FUSED_PROMPT_LINEAR__minus__BAE_TEMPORAL", r_ok_map[reg]["FUSED_PROMPT_LINEAR"], r_ok_map[reg]["BAE_TEMPORAL"]),
            ("BPD_BOUNDARY__minus__BAE_TEMPORAL", r_ok_map[reg]["BPD_BOUNDARY"], r_ok_map[reg]["BAE_TEMPORAL"]),
        ]
        cm = {nm: paired_root_contrast(a, b) for nm, a, b in pairs}
        hp = holm_bonferroni([cm[nm]["wilcoxon_p"] for nm, _, _ in pairs])
        for (nm, _, _), pa in zip(pairs, hp):
            cm[nm]["holm_p"] = pa
        sep_out["paired_root_contrasts"][reg] = cm

    arun.close()
    del arun
    gc.collect()
    torch.cuda.empty_cache()

    main_out = {
        "schema": "caterpillar_cache_02.track3_aleph_competent_multitoken.v2",
        "evaluated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "frozen_utc": frozen_utc,
        "parent_sha256": EXPECTED_ALEPH_PARENT_SHA,
        "adapter_sha256": EXPECTED_SCALE06_ADAPTER_SHA,
        "kv_cache_parity": kv_parity,
        "signed_slot_alphas_fit": {str(k): v for k, v in slot_alphas.items()},
        "distillbench_fresh_confirm_64": db_res,
        "mrmb_dev_eval_42": mrmb_res,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (RECEIPTS_DIR / "track3_aleph_competent_multitoken.json").write_text(
        json.dumps(main_out, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n",
    )
    (RECEIPTS_DIR / "bpd_vs_bae_separate_aleph.json").write_text(
        json.dumps(sep_out, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n",
    )
    print(f"\n=== Track 3 Aleph Competent Multi-Token Validation DONE in {main_out['elapsed_s']:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
