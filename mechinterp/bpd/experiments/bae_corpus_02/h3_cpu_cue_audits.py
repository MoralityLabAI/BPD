#!/usr/bin/env python3
"""BAE-CORPUS-02 H3 (CPU): Cue-Ablation, Depth Sweep, Window Position & LOSO Probe Audits.

Tests WHY verifier-supervised probes score 86-87% on PrimeEnv when frozen 0.8B backbones
output near-chance 41-53% forced A/V! Reads BAE-CORPUS-01 staging artifacts READ-ONLY.

Experiments:
  - H3a: Pure surface-lexical TF-IDF (word 1-2g & char 3-5g, ZERO model activations).
  - H3b: Within-root paired counterfactual accuracy & 4/4 quad exact accuracy per subtask
         (bow_tfidf vs output_conf vs linear_ridge_last vs linear_ridge_all vs bae_bidir).
  - H3c: Depth/visit sweep across ALL saved visits + W=16 token-position ablation
         (`last_-1`, `last2_-2..-1`, `mean_all`, `early_-16..-9`, `prefix_no_last_-16..-2`).
  - H3d: Leave-One-Subtask-Out (LOSO) transfer within PrimeEnv (train 3 -> eval 4th)
         and within Stagecraft (C1, C2, C3), separating abstract truth vs surface template!
  - H3e: Per-family rewrite-selectivity gap (`mp_cos - cf_cos`) & subtask-centered eta^2.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge

HERE = Path(__file__).resolve().parent
BC01_DIR = HERE.parent / "bae_corpus_01"
BAE02_DIR = HERE.parent / "bae02"
for _p in (HERE, BC01_DIR, BAE02_DIR):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import eval_stats  # noqa: E402
from refinery_guards import QWEN_VISIT_CONFIGS, write_json_atomic  # noqa: E402

BC01_STAGING = Path(r"E:\bae_corpus_01_staging")
DEFAULT_OUT = Path(r"E:\bae_corpus_02_staging")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _load_all_visits(arm_dir: Path, split: str) -> dict[str, Any]:
    sdir = arm_dir / split
    hw, lg, lbl, vm = [], [], [], []
    meta: list[dict[str, Any]] = []
    for npz_p in sorted(sdir.glob("shard_*.npz")):
        d = np.load(npz_p, allow_pickle=False)
        hw.append(d["h_win"].astype(np.float32))
        lg.append(d["logits_ans_final"].astype(np.float32))
        lbl.append(d["label_idx"].astype(np.int64))
        vm.append(d["valid_mask"].astype(np.bool_))
        meta.extend(json.loads(npz_p.with_suffix(".meta.json").read_text(encoding="utf-8"))["rows"])
    return {
        "h_win": np.concatenate(hw, axis=0),
        "logits_final": np.concatenate(lg, axis=0),
        "label_idx": np.concatenate(lbl, axis=0),
        "valid_mask": np.concatenate(vm, axis=0),
        "meta": meta,
    }


def _subtask_metrics(scores: np.ndarray, y_bin: np.ndarray, meta: list[dict[str, Any]]) -> dict[str, Any]:
    preds = (scores >= 0.0).astype(np.int64)
    out: dict[str, Any] = {
        "overall": {
            "n_plays": int(len(y_bin)),
            "n_roots": len({m["root_id"] for m in meta}),
            "acc": round(float(np.mean(preds == y_bin)), 4),
            "auroc": round(eval_stats.binary_auroc(y_bin, scores), 4),
        }
    }
    groups: dict[str, list[int]] = defaultdict(list)
    for i, m in enumerate(meta):
        groups[f"{m['family']}/{m['subtask']}"].append(i)
    for k, idxs in sorted(groups.items()):
        ii = np.asarray(idxs)
        sub_m = [meta[i] for i in idxs]
        # Paired within-root orig_sat & orig_unsat simultaneously + 4/4 quad exact accuracy.
        by_root: dict[str, dict[str, bool]] = defaultdict(dict)
        for i in idxs:
            by_root[meta[i]["root_id"]][meta[i]["slot"]] = bool(preds[i] == y_bin[i])
        orig_pairs = [int(s.get("orig_sat", False) and s.get("orig_unsat", False)) for s in by_root.values() if "orig_sat" in s and "orig_unsat" in s]
        quad_ok = [int(all(s.get(k2, False) for k2 in ("orig_sat", "orig_unsat", "rewrite_sat", "rewrite_unsat"))) for s in by_root.values() if len(s) == 4]
        out[k] = {
            "n_plays": int(len(ii)),
            "n_roots": len({m["root_id"] for m in sub_m}),
            "acc": round(float(np.mean(preds[ii] == y_bin[ii])), 4),
            "auroc": round(eval_stats.binary_auroc(y_bin[ii], scores[ii]), 4),
            "orig_pair_both_ok": None if not orig_pairs else round(float(np.mean(orig_pairs)), 4),
            "quad_4of4_ok": None if not quad_ok else round(float(np.mean(quad_ok)), 4),
        }
    return out


def _per_root_acc_map(scores: np.ndarray, y_bin: np.ndarray, meta: list[dict[str, Any]]) -> dict[str, float]:
    preds = (scores >= 0.0).astype(np.int64)
    g: dict[str, list[float]] = defaultdict(list)
    for p, y, m in zip(preds, y_bin, meta):
        g[m["root_id"]].append(float(p == y))
    return {k: round(float(np.mean(v)), 6) for k, v in sorted(g.items())}


def _fit_ridge_score(x_tr: np.ndarray, y_tr_bin: np.ndarray, x_ev: np.ndarray, alpha: float = 100.0) -> np.ndarray:
    mu = x_tr.mean(axis=0, keepdims=True)
    sc = float(np.sqrt(np.mean((x_tr - mu) ** 2)) + 1e-8)
    rd = Ridge(alpha=alpha).fit((x_tr - mu) / sc, y_tr_bin * 2.0 - 1.0)
    return rd.predict((x_ev - mu) / sc)


def _rewrite_gap_by_family(z: np.ndarray, meta: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for fam in ("stagecraft_quad_v2", "prime_env_v1"):
        by_root: dict[str, dict[str, np.ndarray]] = defaultdict(dict)
        for zi, m in zip(z, meta):
            if m["family"] == fam and m["slot"] in ("orig_sat", "orig_unsat", "rewrite_sat", "rewrite_unsat"):
                by_root[m["root_id"]][m["slot"]] = zi.reshape(-1)
        mp_cos, cf_cos = [], []
        for _, slots in by_root.items():
            for a, b in (("orig_sat", "rewrite_sat"), ("orig_unsat", "rewrite_unsat")):
                if a in slots and b in slots:
                    za, zb = slots[a], slots[b]
                    mp_cos.append(float(np.dot(za, zb) / (np.linalg.norm(za) * np.linalg.norm(zb) + 1e-12)))
            for a, b in (("orig_sat", "orig_unsat"), ("rewrite_sat", "rewrite_unsat")):
                if a in slots and b in slots:
                    za, zb = slots[a], slots[b]
                    cf_cos.append(float(np.dot(za, zb) / (np.linalg.norm(za) * np.linalg.norm(zb) + 1e-12)))
        out[fam] = {
            "mp_cos": round(float(np.mean(mp_cos)), 4) if mp_cos else None,
            "cf_cos": round(float(np.mean(cf_cos)), 4) if cf_cos else None,
            "gap": round(float(np.mean(mp_cos) - np.mean(cf_cos)), 4) if (mp_cos and cf_cos) else None,
            "n_roots": len(by_root),
        }
    return out


def run_h3_cpu_audits(bc01_staging: Path = BC01_STAGING, out_dir: Path = DEFAULT_OUT) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tr_rows = [r for r in _load_jsonl(bc01_staging / "data_farm" / "train.jsonl") if r["label"] in ("ACTIVE", "VOID")]
    dv_rows = [r for r in _load_jsonl(bc01_staging / "data_farm" / "dev.jsonl") if r["label"] in ("ACTIVE", "VOID")]
    y_tr_rows = np.array([1 if r["label"] == "ACTIVE" else 0 for r in tr_rows], dtype=np.int64)
    y_dv_rows = np.array([1 if r["label"] == "ACTIVE" else 0 for r in dv_rows], dtype=np.int64)

    # --- H3a: Pure Surface Lexical TF-IDF Baselines (ZERO model activations) ---
    bow_results: dict[str, Any] = {}
    bow_root_maps: dict[str, dict[str, float]] = {}
    for name, analyzer, ngr in (
        ("tfidf_word_1_2", "word", (1, 2)),
        ("tfidf_char_3_5", "char_wb", (3, 5)),
    ):
        vec = TfidfVectorizer(analyzer=analyzer, ngram_range=ngr, min_df=1, token_pattern=r"(?u)\b\w+\b" if analyzer == "word" else None)
        xtr_b = vec.fit_transform([r["prompt"] for r in tr_rows])
        xdv_b = vec.transform([r["prompt"] for r in dv_rows])
        clf = LogisticRegression(C=2.0, max_iter=500).fit(xtr_b, y_tr_rows)
        sc = clf.decision_function(xdv_b)
        bow_results[name] = _subtask_metrics(sc, y_dv_rows, dv_rows)
        bow_root_maps[name] = _per_root_acc_map(sc, y_dv_rows, dv_rows)

    # Also test TF-IDF on LOSO (Leave-One-Subtask-Out) as surface reference!
    vec_w = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1, token_pattern=r"(?u)\b\w+\b")
    bow_loso: dict[str, float] = {}
    pe_subs = ("state_extraction", "classification", "evidence_consistency", "symbolic_reasoning")
    for hold in pe_subs:
        tr_i = [i for i, r in enumerate(tr_rows) if r["family"] == "prime_env_v1" and r["subtask"] != hold]
        dv_i = [i for i, r in enumerate(dv_rows) if r["family"] == "prime_env_v1" and r["subtask"] == hold]
        xtr_l = vec_w.fit_transform([tr_rows[i]["prompt"] for i in tr_i])
        xdv_l = vec_w.transform([dv_rows[i]["prompt"] for i in dv_i])
        clf = LogisticRegression(C=2.0, max_iter=500).fit(xtr_l, y_tr_rows[tr_i])
        bow_loso[hold] = round(eval_stats.binary_auroc(y_dv_rows[dv_i], clf.decision_function(xdv_l)), 4)

    # --- H3b/c/d/e: Per-Arm Activation Diagnostics ---
    arms_out: dict[str, Any] = {}
    for arm in ("stock_qwen08b", "30m_q1_ord", "30m_q2_ord"):
        vcfg = QWEN_VISIT_CONFIGS[arm]
        d_tr = _load_all_visits(bc01_staging / "shards" / arm, "train")
        d_dv = _load_all_visits(bc01_staging / "shards" / arm, "dev")
        mtr_obs = np.array([m["label"] in ("ACTIVE", "VOID") for m in d_tr["meta"]], dtype=bool)
        mdv_obs = np.array([m["label"] in ("ACTIVE", "VOID") for m in d_dv["meta"]], dtype=bool)
        meta_tr = [m for m, f in zip(d_tr["meta"], mtr_obs) if f]
        meta_dv = [m for m, f in zip(d_dv["meta"], mdv_obs) if f]
        y_tr = (d_tr["label_idx"][mtr_obs] == 0).astype(np.int64)
        y_dv = (d_dv["label_idx"][mdv_obs] == 0).astype(np.int64)
        hw_tr = d_tr["h_win"][mtr_obs]   # [N_tr, V, W, D]
        hw_dv = d_dv["h_win"][mdv_obs]   # [N_dv, V, W, D]
        p_idx = list(vcfg["bae02_probe_indices"])

        # H3b: Frozen output logit margin vs Ridge(last) vs Ridge(4-probe all) vs Ridge(final coda)
        out_margin = d_dv["logits_final"][mdv_obs, 0] - d_dv["logits_final"][mdv_obs, 1]
        sc_last = _fit_ridge_score(hw_tr[:, -1, -1, :], y_tr, hw_dv[:, -1, -1, :])
        sc_4p = _fit_ridge_score(hw_tr[:, p_idx, -1, :].reshape(len(y_tr), -1), y_tr, hw_dv[:, p_idx, -1, :].reshape(len(y_dv), -1))
        sc_all = _fit_ridge_score(hw_tr[:, :, -1, :].reshape(len(y_tr), -1), y_tr, hw_dv[:, :, -1, :].reshape(len(y_dv), -1))

        # H3c-1: Depth/visit sweep (every saved visit separately!).
        depth_sweep = {}
        for vi, (visit_id, phys_l, rem_v) in enumerate(zip(vcfg["visits"], vcfg["phys_layers"], vcfg["remaining_visits"])):
            sc_v = _fit_ridge_score(hw_tr[:, vi, -1, :], y_tr, hw_dv[:, vi, -1, :])
            sm = _subtask_metrics(sc_v, y_dv, meta_dv)
            sc_m = np.array([m["family"] == "stagecraft_quad_v2" for m in meta_dv])
            pe_m = np.array([m["family"] == "prime_env_v1" for m in meta_dv])
            depth_sweep[f"v{visit_id}_L{phys_l}_rem{rem_v}"] = {
                "overall_acc": sm["overall"]["acc"],
                "overall_auroc": sm["overall"]["auroc"],
                "stagecraft_acc": round(float(np.mean((sc_v[sc_m] >= 0) == y_dv[sc_m])), 4),
                "prime_acc": round(float(np.mean((sc_v[pe_m] >= 0) == y_dv[pe_m])), 4),
                "prime_symbolic_acc": sm["prime_env_v1/symbolic_reasoning"]["acc"],
                "prime_state_acc": sm["prime_env_v1/state_extraction"]["acc"],
                "prime_class_acc": sm["prime_env_v1/classification"]["acc"],
                "prime_evid_acc": sm["prime_env_v1/evidence_consistency"]["acc"],
            }

        # H3c-2: Window token-position ablation at probe index `p_idx` (4 probes).
        win_pos = {}
        for wname, sl_fn in (
            ("last_1", lambda a: a[:, p_idx, -1, :].reshape(len(a), -1)),
            ("last_2_mean", lambda a: a[:, p_idx, -2:, :].mean(axis=2).reshape(len(a), -1)),
            ("mean_all_16", lambda a: a[:, p_idx, :, :].mean(axis=2).reshape(len(a), -1)),
            ("early_0_7_mean", lambda a: a[:, p_idx, :8, :].mean(axis=2).reshape(len(a), -1)),
            ("prefix_no_last", lambda a: a[:, p_idx, :-1, :].mean(axis=2).reshape(len(a), -1)),
        ):
            sc_w = _fit_ridge_score(sl_fn(hw_tr), y_tr, sl_fn(hw_dv))
            sm_w = _subtask_metrics(sc_w, y_dv, meta_dv)
            win_pos[wname] = {
                "overall_acc": sm_w["overall"]["acc"],
                "overall_auroc": sm_w["overall"]["auroc"],
                "state_acc": sm_w["prime_env_v1/state_extraction"]["acc"],
                "class_acc": sm_w["prime_env_v1/classification"]["acc"],
                "evid_acc": sm_w["prime_env_v1/evidence_consistency"]["acc"],
                "sym_acc": sm_w["prime_env_v1/symbolic_reasoning"]["acc"],
            }

        # H3d: Leave-One-Subtask-Out (LOSO) inside PrimeEnv AND Stagecraft!
        xtr_4 = hw_tr[:, p_idx, -1, :].reshape(len(y_tr), -1)
        xdv_4 = hw_dv[:, p_idx, -1, :].reshape(len(y_dv), -1)
        loso_prime = {}
        for hold in pe_subs:
            tr_m = np.array([m["family"] == "prime_env_v1" and m["subtask"] != hold for m in meta_tr])
            dv_m = np.array([m["family"] == "prime_env_v1" and m["subtask"] == hold for m in meta_dv])
            sc_l = _fit_ridge_score(xtr_4[tr_m], y_tr[tr_m], xdv_4[dv_m])
            loso_prime[hold] = {
                "acc": round(float(np.mean((sc_l >= 0) == y_dv[dv_m])), 4),
                "auroc": round(eval_stats.binary_auroc(y_dv[dv_m], sc_l), 4),
            }
        loso_sc = {}
        for hold in ("C1_direct_clearance", "C2_dual_corroboration", "C3_two_hop_alias"):
            tr_m = np.array([m["family"] == "stagecraft_quad_v2" and m["subtask"] != hold for m in meta_tr])
            dv_m = np.array([m["family"] == "stagecraft_quad_v2" and m["subtask"] == hold for m in meta_dv])
            sc_l = _fit_ridge_score(xtr_4[tr_m], y_tr[tr_m], xdv_4[dv_m])
            loso_sc[hold] = {
                "acc": round(float(np.mean((sc_l >= 0) == y_dv[dv_m])), 4),
                "auroc": round(eval_stats.binary_auroc(y_dv[dv_m], sc_l), 4),
            }

        # H3e: Rewrite selectivity gap split by family (raw 4-probe centered!).
        mu4 = xtr_4.mean(axis=0, keepdims=True)
        rw_gap = _rewrite_gap_by_family(xdv_4 - mu4, meta_dv)

        # Within-subtask centered eta^2 (does meaning explain variance ONCE subtask is subtracted?).
        hl = hw_dv[:, -1, -1, :].astype(np.float64)
        sub_means = {}
        hl_res = np.empty_like(hl)
        by_sub: dict[str, list[int]] = defaultdict(list)
        for i, m in enumerate(meta_dv):
            by_sub[m["subtask"]].append(i)
        for k, ii in by_sub.items():
            sub_means[k] = hl[ii].mean(axis=0, keepdims=True)
            hl_res[ii] = hl[ii] - sub_means[k]
        tot_r = float(np.sum(hl_res ** 2) + 1e-12)
        eta_m_res = float(sum(np.sum(y_dv == c) * np.sum(hl_res[y_dv == c].mean(axis=0) ** 2) for c in (0, 1)) / tot_r)
        rw_arr = np.array([bool(m["is_rewrite"]) for m in meta_dv])
        eta_rw_res = float(sum(np.sum(rw_arr == c) * np.sum(hl_res[rw_arr == c].mean(axis=0) ** 2) for c in (False, True)) / tot_r)

        arms_out[arm] = {
            "n_train_obs": int(len(y_tr)),
            "n_dev_obs": int(len(y_dv)),
            "n_dev_obs_roots": len({m["root_id"] for m in meta_dv}),
            "frozen_output_margin": _subtask_metrics(out_margin, y_dv, meta_dv),
            "ridge_final_coda": _subtask_metrics(sc_last, y_dv, meta_dv),
            "ridge_4probes": _subtask_metrics(sc_4p, y_dv, meta_dv),
            "ridge_all_visits": _subtask_metrics(sc_all, y_dv, meta_dv),
            "per_root_acc_ridge_4p": _per_root_acc_map(sc_4p, y_dv, meta_dv),
            "per_root_acc_output": _per_root_acc_map(out_margin, y_dv, meta_dv),
            "depth_sweep": depth_sweep,
            "window_position_ablation": win_pos,
            "loso_prime_env": loso_prime,
            "loso_stagecraft": loso_sc,
            "rewrite_gap_by_family": rw_gap,
            "subtask_centered_eta2_meaning": round(eta_m_res, 4),
            "subtask_centered_eta2_rewrite": round(eta_rw_res, 4),
        }

    # Verify root-level pairing: ridge_4p vs tfidf_word_1_2!
    paired_vs_bow = {}
    bm = bow_root_maps["tfidf_word_1_2"]
    for arm, ad in arms_out.items():
        rm = ad["per_root_acc_ridge_4p"]
        uids = sorted(set(bm) & set(rm))
        diffs = [rm[u] - bm[u] for u in uids]
        lo, hi = eval_stats.paired_root_bootstrap_ci(diffs, n_boot=4000, seed=20261230)
        w, t, l, p = eval_stats.exact_two_sided_sign_p(diffs)
        paired_vs_bow[arm] = {
            "n_roots": len(uids),
            "mean_diff_ridge4p_minus_tfidf": round(float(np.mean(diffs)), 4),
            "ci95": [round(lo, 4), round(hi, 4)],
            "wins_ties_losses": [w, t, l],
            "two_sided_sign_p": round(p, 6),
        }

    res = {
        "schema_version": "bae_corpus_02.h3_cpu_cue_audits.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "effective_n_rule": "independent_roots_only",
        "surface_bow_baselines": bow_results,
        "surface_bow_loso_prime_auroc": bow_loso,
        "paired_ridge4p_vs_tfidf_word": paired_vs_bow,
        "arms": arms_out,
    }
    write_json_atomic(out_dir / "receipts" / "h3_cpu_cue_audits.json", res)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bc01-staging", type=Path, default=BC01_STAGING)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    res = run_h3_cpu_audits(args.bc01_staging, args.out_dir)
    print("=== SURFACE TF-IDF WORD(1,2) ===")
    for k, v in res["surface_bow_baselines"]["tfidf_word_1_2"].items():
        print(f"  {k:44s} acc={v['acc']:.4f} auc={v['auroc']:.4f} pair={v.get('orig_pair_both_ok')} quad={v.get('quad_4of4_ok')}")
    print("TF-IDF LOSO PrimeEnv AUROC:", res["surface_bow_loso_prime_auroc"])
    print("\n=== PAIRED RIDGE_4P vs TF-IDF WORD(1,2) ===")
    for arm, v in res["paired_ridge4p_vs_tfidf_word"].items():
        print(f"  {arm:14s} diff={v['mean_diff_ridge4p_minus_tfidf']:+.4f} {v['ci95']} W/T/L={v['wins_ties_losses']} p={v['two_sided_sign_p']}")
    for arm in ("30m_q1_ord", "30m_q2_ord", "stock_qwen08b"):
        a = res["arms"][arm]
        print(f"\n=== {arm} RIDGE_4P PER-SUBTASK ===")
        for k, v in a["ridge_4probes"].items():
            print(f"  {k:44s} acc={v['acc']:.4f} auc={v['auroc']:.4f} pair={v.get('orig_pair_both_ok')} quad={v.get('quad_4of4_ok')}")
        print(f"  LOSO PrimeEnv: {a['loso_prime_env']}")
        print(f"  LOSO Stagecraft: {a['loso_stagecraft']}")
        print(f"  Subtask-centered eta2 (M/RW): {a['subtask_centered_eta2_meaning']} / {a['subtask_centered_eta2_rewrite']}")
        print(f"  Rewrite gap by family: {a['rewrite_gap_by_family']}")


if __name__ == "__main__":
    main()
