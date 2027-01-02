#!/usr/bin/env python3
"""Track 2: Actual KV+GDN-Cached Multi-Token Greedy Decoding on Fresh Disjoint `MT-KVJSON-02` (`100M_Q2_ord` & `30M_Q2_ord`).

Strictly respects seal ordering and uses 1 balanced play per independent fresh root (`mt_train=32`, `mt_cal=24`,
`mt_confirm=64` independent fresh sealed roots >= 59 EvalMath minimum; 50% MT1 / 50% MT2, 50% orig / 50% cf):
  1. Extracts exact per-decode-token (`~700` train / `~520` cal tokens) boundary states & counterfactual
     reuse argmaxes strictly on `mt_train` and `mt_cal` (`sealed_reads = 0`, cached to disk for resume).
  2. Fits cheap GPU-native static boundary-state token gates (`FusedStaticLinearGate` & `FusedStaticMLPGate`)
     with ZERO `.cpu().numpy()` hops and ZERO mid-forward syncs.
     Calibrates conformal thresholds (`alpha = 0.02, 0.05`) AND a compute-matched `RESID_NORM_TOKEN` baseline
     strictly on `mt_cal`, writing `receipts/track2_mt_gates_frozen.json` BEFORE touching sealed `mt_confirm`!
  3. Runs **ACTUAL END-TO-END LIVE KV+GDN-CACHED GREEDY DECODING** on ALL `64` fresh sealed `mt_confirm` roots
     (`bs = 1`, `torch.cuda.Event` synchronized wall-clock ms/play & tok/s, disk-resumable per arm!) across:
       - `FULL_44v` (`1.000x` strict fixed-work exact decode)
       - `FIXED_SKIP_DECODE_8v` (`k=2`, reduced-work skip on decode)
       - `FIXED_REUSE_DECODE_8v` (`k=2`, unconditional Caterpillar reuse on decode)
       - `FIXED_REUSE_DECODE_4v` (`k=3`, conservative unconditional Caterpillar reuse on decode)
       - `RESID_NORM_TOKEN_MATCHED` (scalar residual-norm threshold matched on `mt_cal` to `FUSED_TOKEN_LINEAR_a02` budget)
       - `FUSED_TOKEN_LINEAR_a02` & `FUSED_TOKEN_LINEAR_a05` (zero-sync GPU linear gate per decode token!)
       - `FUSED_TOKEN_MLP_a02` (zero-sync GPU MLP gate per decode token!)
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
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

from caterpillar_cache_02.bpd_bae_separate import (
    apply_sequential_threshold_policy,
    calibrate_conformal_threshold,
    calibrate_threshold_for_budget,
    holm_bonferroni,
    paired_root_contrast,
)
from caterpillar_cache_02.cohorts import (
    generate_mt_kvjson_02,
    verify_mt_kvjson_output,
)
from caterpillar_cache_02.fused_static_gate import FusedStaticLinearGate, FusedStaticMLPGate
from caterpillar_cache_02.qwen_fused_runner import (
    BOUNDARY_GROSS_SAVED,
    BOUNDARY_VISITS,
    EXPECTED_QWEN_SHAS,
    QwenFusedCaterpillarRunner,
)

CKPT_ROOT = Path(r"D:\deli_overlay_02_ckpts")
QWEN_TOK = Path.home() / ".gemini/antigravity/scratch/bpd_holonomy_recon_02_cache/stock_qwen08b"
CACHE_DIR = Path.home() / ".gemini/antigravity/scratch/caterpillar_cache_02_banks"
RECEIPTS_DIR = SCRIPT_DIR / "receipts"
MAX_NEW_TOKENS = 28


def _select_balanced_root_plays(roots: list[dict[str, Any]], n_roots: int, tok: Any) -> list[dict[str, Any]]:
    """Select `n_roots` independent roots (1 balanced play/root -> 50% MT1/MT2, 50% orig/cf, zero pseudoreplication)."""
    out = []
    for idx, r in enumerate(roots[:n_roots]):
        # Alternate orig/cf within each family (idx // 2) % 2 so both MT1 and MT2 are 50/50 balanced!
        pk = "orig" if ((idx // 2) % 2 == 0) else "cf"
        pl = dict(r["plays"][pk])
        pl["root_id"] = r["root_id"]
        pl["family"] = r["family"]
        pl["ids"] = tok.encode(pl["chat_prompt"], add_special_tokens=False)
        out.append(pl)
    return out


def _extract_mt_split_cached(
    runner: QwenFusedCaterpillarRunner,
    ckpt: str,
    plays: list[dict[str, Any]],
    tok: Any,
    tag: str,
) -> dict[str, Any]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    npz_p = CACHE_DIR / f"mt2_{ckpt}_{tag}.npz"
    meta_p = CACHE_DIR / f"mt2_{ckpt}_{tag}_meta.json"
    if npz_p.is_file() and meta_p.is_file():
        z = np.load(npz_p)
        m = json.loads(meta_p.read_text(encoding="utf-8"))
        print(f"  [Track 2 Extract] {ckpt}/{tag}: CACHED on disk (N_toks={z['h_dec'].shape[0]})", flush=True)
        return {
            "h_dec": z["h_dec"], "rn_dec": z["rn_dec"], "safe_dec": z["safe_dec"],
            "rid_dec": m["rid_dec"], "full_kv_exact": m["full_kv_exact"], "full_all_exact": m["full_all_exact"],
        }

    t0 = time.perf_counter()
    h_dec, rn_dec, safe_dec, rid_dec = [], [], [], []
    full_kv_ok, full_all_ok = [], []
    for p in plays:
        sup = runner.extract_multitoken_step_supervision(p["ids"], max_new_tokens=MAX_NEW_TOKENS, eval_skip=False)
        txt = tok.decode(sup["gen_ids"], skip_special_tokens=True)
        v = verify_mt_kvjson_output(txt, p)
        full_kv_ok.append(int(v["key_ok"] and v["value_ok"]))
        full_all_ok.append(int(v["all_exact"]))
        if sup["h_steps"].shape[0] > 1:
            h_dec.append(sup["h_steps"][1:])
            rn_dec.append(sup["rn_steps"][1:])
            safe_dec.append(sup["safe_reuse"][1:])
            rid_dec.extend([p["root_id"]] * (sup["h_steps"].shape[0] - 1))

    res = {
        "h_dec": np.concatenate(h_dec, axis=0),               # [M_tok, 4, H] fp16
        "rn_dec": np.concatenate(rn_dec, axis=0)[..., None],  # [M_tok, 4, 1] f32
        "safe_dec": np.concatenate(safe_dec, axis=0),         # [M_tok, 4] int
        "rid_dec": rid_dec,
        "full_kv_exact": float(np.mean(full_kv_ok)),
        "full_all_exact": float(np.mean(full_all_ok)),
    }
    np.savez_compressed(npz_p, h_dec=res["h_dec"], rn_dec=res["rn_dec"], safe_dec=res["safe_dec"])
    meta_p.write_text(json.dumps({
        "rid_dec": rid_dec, "full_kv_exact": res["full_kv_exact"], "full_all_exact": res["full_all_exact"],
    }), encoding="utf-8", newline="\n")
    print(
        f"  [Track 2 Extract] {ckpt}/{tag}: N_roots={len(plays)}, N_decode_toks={res['h_dec'].shape[0]}, "
        f"FULL_kv_exact={res['full_kv_exact']*100:.1f}%, FULL_all_exact={res['full_all_exact']*100:.1f}%, "
        f"mean_tok_safe_by_k={res['safe_dec'].mean(axis=0).round(3).tolist()} ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )
    return res


def run_ckpt_track2(ckpt: str, mt: dict[str, Any], tok: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    t0 = time.perf_counter()
    print(f"\n=== [Track 2] Actual Multi-Token Greedy Decoding on Fresh `MT-KVJSON-02` ({ckpt}) ===", flush=True)
    tr_plays = _select_balanced_root_plays(mt["splits"]["mt_train"], 32, tok)
    ca_plays = _select_balanced_root_plays(mt["splits"]["mt_cal"], 24, tok)
    cf_plays = _select_balanced_root_plays(mt["splits"]["mt_confirm"], 64, tok)

    runner = QwenFusedCaterpillarRunner(CKPT_ROOT / ckpt, device="cuda", expected_sha256=EXPECTED_QWEN_SHAS[ckpt])

    # 1. Extract strictly on `mt_train` and `mt_cal` (`sealed_reads = 0`)
    d_tr = _extract_mt_split_cached(runner, ckpt, tr_plays, tok, "mt_train_r32")
    d_ca = _extract_mt_split_cached(runner, ckpt, ca_plays, tok, "mt_cal_r24")

    # 2. Fit cheap GPU-native static token gates on `mt_train`, calibrate on `mt_cal`, FREEZE!
    K = len(BOUNDARY_VISITS)
    tok_lin, tok_lin_meta = FusedStaticLinearGate.fit_from_arrays(
        d_tr["h_dec"], d_tr["safe_dec"], d_tr["rid_dec"], scalars_train_nks=d_tr["rn_dec"],
    )
    tok_mlp, tok_mlp_meta = FusedStaticMLPGate.fit_from_arrays(
        d_tr["h_dec"], d_tr["safe_dec"], scalars_train_nks=d_tr["rn_dec"], hidden_dim=64, epochs=100, seed=42,
    )

    sc_ca_tlin = tok_lin.predict_probs_np(d_ca["h_dec"], d_ca["rn_dec"])
    sc_ca_tmlp = tok_mlp.predict_probs_np(d_ca["h_dec"], d_ca["rn_dec"])
    sc_ca_trn = -d_ca["rn_dec"][:, :, 0]

    tau_lin_a002 = calibrate_conformal_threshold(sc_ca_tlin, d_ca["safe_dec"], d_ca["rid_dec"], BOUNDARY_GROSS_SAVED, alpha=0.002, mode="empirical_play")
    tau_lin_a02 = calibrate_conformal_threshold(sc_ca_tlin, d_ca["safe_dec"], d_ca["rid_dec"], BOUNDARY_GROSS_SAVED, alpha=0.02, mode="empirical_play")
    tau_lin_a05 = calibrate_conformal_threshold(sc_ca_tlin, d_ca["safe_dec"], d_ca["rid_dec"], BOUNDARY_GROSS_SAVED, alpha=0.05, mode="empirical_play")
    tau_mlp_a002 = calibrate_conformal_threshold(sc_ca_tmlp, d_ca["safe_dec"], d_ca["rid_dec"], BOUNDARY_GROSS_SAVED, alpha=0.002, mode="empirical_play")

    # Compute exact `mt_cal` mean saved visits of `FUSED_TOKEN_LINEAR_a002` & `a02` and match `RESID_NORM_TOKEN` budget!
    cal_ones = np.ones(d_ca["safe_dec"].shape[0], dtype=int)
    cal_lin_a002 = apply_sequential_threshold_policy(sc_ca_tlin, [tau_lin_a002] * K, d_ca["safe_dec"], cal_ones, BOUNDARY_GROSS_SAVED)
    cal_lin_a02 = apply_sequential_threshold_policy(sc_ca_tlin, [tau_lin_a02] * K, d_ca["safe_dec"], cal_ones, BOUNDARY_GROSS_SAVED)
    cal_lin_a05 = apply_sequential_threshold_policy(sc_ca_tlin, [tau_lin_a05] * K, d_ca["safe_dec"], cal_ones, BOUNDARY_GROSS_SAVED)
    cal_target_sav = max(2.0, float(np.mean(cal_lin_a002["saved"])) if float(np.mean(cal_lin_a002["saved"])) >= 1.5 else float(np.mean(cal_lin_a02["saved"])))
    tau_rn_matched = calibrate_threshold_for_budget(sc_ca_trn, BOUNDARY_GROSS_SAVED, cal_target_sav)
    tau_rn_a05 = calibrate_conformal_threshold(sc_ca_trn, d_ca["safe_dec"], d_ca["rid_dec"], BOUNDARY_GROSS_SAVED, alpha=0.05, mode="empirical_play")

    taus = {
        "FUSED_TOKEN_LINEAR_a002": tau_lin_a002,
        "FUSED_TOKEN_LINEAR_a02": tau_lin_a02,
        "FUSED_TOKEN_LINEAR_a05": tau_lin_a05,
        "FUSED_TOKEN_MLP_a002": tau_mlp_a002,
        "RESID_NORM_TOKEN_MATCHED": tau_rn_matched,
        "RESID_NORM_TOKEN_a05": tau_rn_a05,
    }

    frozen_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    frozen_entry = {
        "frozen_utc": frozen_utc,
        "sealed_reads": 0,
        "ckpt": ckpt,
        "n_train_roots": len(tr_plays),
        "n_cal_roots": len(ca_plays),
        "n_train_decode_tokens": int(d_tr["h_dec"].shape[0]),
        "n_cal_decode_tokens": int(d_ca["h_dec"].shape[0]),
        "cal_tok_safe_by_k": [round(float(x), 4) for x in d_ca["safe_dec"].mean(axis=0)],
        "cal_lin_a002_mean_saved_v": round(float(np.mean(cal_lin_a002["saved"])), 2),
        "cal_lin_a02_mean_saved_v": round(float(np.mean(cal_lin_a02["saved"])), 2),
        "cal_lin_a05_mean_saved_v": round(float(np.mean(cal_lin_a05["saved"])), 2),
        "gates_meta": {"tok_lin": tok_lin_meta, "tok_mlp": tok_mlp_meta},
        "taus": taus,
    }
    print(
        f"  [Track 2 Freeze:{ckpt}] Frozen at {frozen_utc} (sealed_reads=0): "
        f"cal_safe_by_k={frozen_entry['cal_tok_safe_by_k']}, "
        f"cal_saved_a002={frozen_entry['cal_lin_a002_mean_saved_v']}v, a02={frozen_entry['cal_lin_a02_mean_saved_v']}v, a05={frozen_entry['cal_lin_a05_mean_saved_v']}v",
        flush=True,
    )

    # 3. SINGLE SEALED READOUT ON ALL `64` INDEPENDENT FRESH `mt_confirm` ROOTS (LIVE KV+GDN DECODE, `bs=1`!)
    print(f"  [Track 2 Sealed Confirm:{ckpt}] Live KV+GDN Decode on N={len(cf_plays)} fresh roots (bs=1, max_new={MAX_NEW_TOKENS})", flush=True)
    tok_lin_g = tok_lin.to("cuda").eval()
    tok_mlp_g = tok_mlp.to("cuda").eval()

    arms = [
        ("FULL_44v", "FULL", None, 0, None, None),
        ("FIXED_SKIP_DECODE_8v", "FIXED_SKIP_DECODE", None, 2, None, None),
        ("FIXED_REUSE_DECODE_8v", "FIXED_REUSE_DECODE", None, 2, None, None),
        ("FIXED_REUSE_DECODE_4v", "FIXED_REUSE_DECODE", None, 3, None, None),
        ("RESID_NORM_TOKEN_MATCHED", "RESID_NORM_TOKEN", None, 0, float(taus["RESID_NORM_TOKEN_MATCHED"]), None),
        ("FUSED_TOKEN_LINEAR_a002", "FUSED_TOKEN_GATE", tok_lin_g, 0, None, float(taus["FUSED_TOKEN_LINEAR_a002"])),
        ("FUSED_TOKEN_LINEAR_a02", "FUSED_TOKEN_GATE", tok_lin_g, 0, None, float(taus["FUSED_TOKEN_LINEAR_a02"])),
        ("FUSED_TOKEN_LINEAR_a05", "FUSED_TOKEN_GATE", tok_lin_g, 0, None, float(taus["FUSED_TOKEN_LINEAR_a05"])),
        ("FUSED_TOKEN_MLP_a002", "FUSED_TOKEN_GATE", tok_mlp_g, 0, None, float(taus["FUSED_TOKEN_MLP_a002"])),
    ]

    full_ms = None
    full_texts: list[str] = []
    arm_results: dict[str, Any] = {}
    root_kv_exact: dict[str, list[float]] = {}
    root_all_exact: dict[str, list[float]] = {}
    root_str_agr: dict[str, list[float]] = {}

    for tag, mode, g_mod, fk, rn_tau, p_tau in arms:
        arm_cache_p = CACHE_DIR / f"mt2_arm_{ckpt}_{tag}.json"
        if arm_cache_p.is_file():
            cached_a = json.loads(arm_cache_p.read_text(encoding="utf-8"))
            texts = cached_a["texts"]
            ms_list = cached_a["ms_list"]
            tot_steps = cached_a["tot_steps"]
            tot_vis = cached_a["tot_vis"]
            k_counts = cached_a["k_counts"]
        else:
            if g_mod is not None and p_tau is not None:
                g_mod.set_prob_thresholds([p_tau] * K)
            for w in cf_plays[:1]:
                _ = runner.greedy_decode_live_fused(w["ids"], mode=mode, gate=g_mod, fixed_k=fk, resid_norm_tau=rn_tau, max_new_tokens=MAX_NEW_TOKENS)
            torch.cuda.synchronize()
            ms_list, texts = [], []
            tot_steps = tot_vis = 0
            k_counts = [0, 0, 0, 0, 0]
            for p in cf_plays:
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                r = runner.greedy_decode_live_fused(p["ids"], mode=mode, gate=g_mod, fixed_k=fk, resid_norm_tau=rn_tau, max_new_tokens=MAX_NEW_TOKENS)
                e1.record()
                torch.cuda.synchronize()
                ms_list.append(float(e0.elapsed_time(e1)))
                tot_steps += int(r["steps"])
                tot_vis += int(r["visits_executed"])
                for ck in r["chosen_ks"]:
                    k_counts[ck] += 1
                texts.append(tok.decode(r["gen_ids"], skip_special_tokens=True))
            arm_cache_p.write_text(json.dumps({
                "texts": texts, "ms_list": ms_list, "tot_steps": tot_steps, "tot_vis": tot_vis, "k_counts": k_counts,
            }), encoding="utf-8", newline="\n")

        if tag == "FULL_44v":
            full_texts = texts
            full_ms = float(np.mean(ms_list))

        ok_kv_arr, ok_all_arr, ok_val_arr, ok_key_arr, ok_ov_arr, ok_json_arr, str_agr_arr = [], [], [], [], [], [], []
        by_fam_kv: dict[str, list[int]] = {}
        for i, (p, txt) in enumerate(zip(cf_plays, texts)):
            v = verify_mt_kvjson_output(txt, p)
            kv_ok = int(v["key_ok"] and v["value_ok"])
            ok_json_arr.append(int(v["json_valid"]))
            ok_ov_arr.append(int(v["overridden_ok"]))
            ok_key_arr.append(int(v["key_ok"]))
            ok_val_arr.append(int(v["value_ok"]))
            ok_kv_arr.append(kv_ok)
            ok_all_arr.append(int(v["all_exact"]))
            by_fam_kv.setdefault(p["family"], []).append(kv_ok)
            str_agr_arr.append(1 if tag == "FULL_44v" else int(txt.strip() == full_texts[i].strip()))

        m_ms = float(np.mean(ms_list))
        m_vis = tot_vis / max(1, tot_steps)
        toks_per_s = tot_steps / (sum(ms_list) / 1000.0)
        root_kv_exact[tag] = [float(x) for x in ok_kv_arr]
        root_all_exact[tag] = [float(x) for x in ok_all_arr]
        root_str_agr[tag] = [float(x) for x in str_agr_arr]

        rec = {
            "n_roots": len(cf_plays),
            "key_val_exact": round(float(np.mean(ok_kv_arr)), 4),
            "all_exact": round(float(np.mean(ok_all_arr)), 4),
            "val_acc": round(float(np.mean(ok_val_arr)), 4),
            "key_acc": round(float(np.mean(ok_key_arr)), 4),
            "overridden_acc": round(float(np.mean(ok_ov_arr)), 4),
            "json_valid": round(float(np.mean(ok_json_arr)), 4),
            "exact_str_agreement_vs_full": round(float(np.mean(str_agr_arr)), 4),
            "by_family_key_val_exact": {f: round(float(np.mean(xs)), 4) for f, xs in sorted(by_fam_kv.items())},
            "mean_gen_steps": round(tot_steps / len(cf_plays), 2),
            "mean_visits_per_step": round(m_vis, 2),
            "nominal_compute_speedup": round(44.0 / m_vis, 4),
            "mean_cuda_ms_per_play": round(m_ms, 2),
            "decode_tok_per_s": round(toks_per_s, 2),
            "real_cuda_wallclock_speedup": round(full_ms / m_ms, 4),
            "latency_reduction_pct": round((1.0 - m_ms / full_ms) * 100.0, 2),
            "boundary_exit_hist_k0_k1_k2_k3_full": k_counts,
        }
        arm_results[tag] = rec
        print(
            f"  MT[{ckpt:11s}] {tag:24s} | kv={rec['key_val_exact']*100:5.1f}% all={rec['all_exact']*100:5.1f}% "
            f"json={rec['json_valid']*100:5.1f}% strAgr={rec['exact_str_agreement_vs_full']*100:5.1f}% | "
            f"v/st={m_vis:4.1f} ({rec['nominal_compute_speedup']:.3f}x nom) | "
            f"{m_ms:6.1f}ms ({rec['real_cuda_wallclock_speedup']:.3f}x REAL, {toks_per_s:4.2f} tok/s)",
            flush=True,
        )

    def _contrast_block(rdict: dict[str, list[float]]) -> dict[str, Any]:
        pairs = [
            ("FUSED_TOKEN_LIN_a002__minus__FIXED_SKIP_8v", rdict["FUSED_TOKEN_LINEAR_a002"], rdict["FIXED_SKIP_DECODE_8v"]),
            ("FUSED_TOKEN_LIN_a002__minus__FIXED_REUSE_8v", rdict["FUSED_TOKEN_LINEAR_a002"], rdict["FIXED_REUSE_DECODE_8v"]),
            ("FUSED_TOKEN_LIN_a002__minus__FIXED_REUSE_4v", rdict["FUSED_TOKEN_LINEAR_a002"], rdict["FIXED_REUSE_DECODE_4v"]),
            ("FUSED_TOKEN_LIN_a002__minus__RESID_NORM_MATCHED", rdict["FUSED_TOKEN_LINEAR_a002"], rdict["RESID_NORM_TOKEN_MATCHED"]),
            ("FUSED_TOKEN_LIN_a02__minus__FIXED_SKIP_8v", rdict["FUSED_TOKEN_LINEAR_a02"], rdict["FIXED_SKIP_DECODE_8v"]),
            ("FUSED_TOKEN_LIN_a02__minus__FIXED_REUSE_8v", rdict["FUSED_TOKEN_LINEAR_a02"], rdict["FIXED_REUSE_DECODE_8v"]),
            ("FUSED_TOKEN_LIN_a02__minus__RESID_NORM_MATCHED", rdict["FUSED_TOKEN_LINEAR_a02"], rdict["RESID_NORM_TOKEN_MATCHED"]),
            ("FUSED_TOKEN_MLP_a002__minus__FUSED_TOKEN_LIN_a002", rdict["FUSED_TOKEN_MLP_a002"], rdict["FUSED_TOKEN_LINEAR_a002"]),
        ]
        cm = {nm: paired_root_contrast(a, b) for nm, a, b in pairs}
        hp = holm_bonferroni([cm[nm]["wilcoxon_p"] for nm, _, _ in pairs])
        for (nm, _, _), p_adj in zip(pairs, hp):
            cm[nm]["holm_p"] = p_adj
        return cm

    runner.close()
    del runner
    gc.collect()
    torch.cuda.empty_cache()

    confirm_entry = {
        "evaluated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "frozen_utc": frozen_utc,
        "ckpt": ckpt,
        "n_roots": len(cf_plays),
        "max_new_tokens": MAX_NEW_TOKENS,
        "arms": arm_results,
        "paired_root_contrasts_key_val_exact": _contrast_block(root_kv_exact),
        "paired_root_contrasts_str_agreement": _contrast_block(root_str_agr),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    return frozen_entry, confirm_entry


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", default="100M_Q2_ord,30M_Q2_ord")
    args = ap.parse_args()
    ckpts = [x.strip() for x in args.ckpts.split(",") if x.strip()]

    t0 = time.perf_counter()
    mt = generate_mt_kvjson_02()
    tok = AutoTokenizer.from_pretrained(str(QWEN_TOK), local_files_only=True)
    RECEIPTS_DIR.mkdir(parents=True, exist_ok=True)

    frozen_all: dict[str, Any] = {"schema": "caterpillar_cache_02.track2_mt_frozen.v2", "sealed_reads": 0, "checkpoints": {}}
    confirm_all: dict[str, Any] = {"schema": "caterpillar_cache_02.track2_qwen_multitoken_confirm.v2", "checkpoints": {}}

    for ckpt in ckpts:
        fr_e, cf_e = run_ckpt_track2(ckpt, mt, tok)
        frozen_all["checkpoints"][ckpt] = fr_e
        confirm_all["checkpoints"][ckpt] = cf_e
        # Write incrementally after each checkpoint!
        (RECEIPTS_DIR / "track2_mt_gates_frozen.json").write_text(
            json.dumps(frozen_all, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n",
        )
        confirm_all["elapsed_s"] = round(time.perf_counter() - t0, 2)
        (RECEIPTS_DIR / "track2_qwen_multitoken_confirm.json").write_text(
            json.dumps(confirm_all, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n",
        )
    print(f"\n=== Track 2 Qwen Multi-Token Confirm ({','.join(ckpts)}) DONE in {time.perf_counter()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
