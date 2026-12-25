#!/usr/bin/env python3
"""BLC-21 Live Dual-Model XDNA2 NPU Counterfactual Flip vs Meaning-Preserving Rewrite Invariance Check.

Evaluates TWO distinct frozen looped reasoning models on local AMD Ryzen AI XDNA2 NPU
(`0 MiB` discrete GPU VRAM, `0` training, `0` paid compute, strictly read-only):
  1. `NVIDIA-Nemotron-Labs-Dory1.0-4B` (Q4_1 NPU, `n_loops = 2`)
  2. `Nanbeige/Nanbeige4.2-3B` (Q4_1 NPU, `n_loops = 2`)

Tests `4` fresh 4-play Quads (`1` each of `N1_repealed_protocol`, `N2_perjured_supersession`,
`N3_corroborated_indirect`, and `N4_independent_prose` [Author Pack A vs Author Pack B]
= `16` plays x `2` probes = `32` probes per model, `64` NPU probes total):
  - Counterfactual Semantic Flip Delta:
      dP_flip = 0.5 * ((p(W^-_orig) - p(W^+_orig)) + (p(W^-_rew) - p(W^+_rew)))
  - Meaning-Preserving Rewrite Drift:
      |dP_rewrite| = 0.5 * (|p(W^+_orig) - p(W^+_rew)| + |p(W^-_orig) - p(W^-_rew)|)
  - Invariance Signal-to-Noise Margin:
      M_SNR = dP_flip - |dP_rewrite|
  - Thresholded `binary_directed_flip`, `binary_rewrite_invariance`, `binary_joint_flip_and_invariance`,
    `pos_recall`, `neg_specificity`, `auroc`, and Hard Anti-Goodhart Gate!
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

BLC21_DIR = Path(__file__).resolve().parent
REPO_ROOT = BLC21_DIR.parents[3]
NPU_DELI_SRC = REPO_ROOT.parent / "Dexy-s-NPU-Runners" / "shared" / "xdna2-deli-engine"
for p in (str(REPO_ROOT), str(NPU_DELI_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("NPU_DELI_FLM_DIR", str(REPO_ROOT.parent / "bonsai-npu-runner" / "flm-bin" / "extracted"))
os.environ.setdefault("NPU_DELI_MODELS_DIR", str(Path("D:/bonsai-npu-models")))

from transformers import AutoTokenizer  # noqa: E402
from npu_deli.dory_runner import DoryNPURunner  # noqa: E402
from npu_deli.nanbeige_runner import NanbeigeNPURunner  # noqa: E402
from npu_deli.xdna2_backend import Xdna2DeliBackend  # noqa: E402

from mechinterp.bpd.experiments.blc17.stagecraft_renderer import OPTION_LETTERS, audit_narrative_zero_leakage  # noqa: E402
from mechinterp.bpd.experiments.blc17.storyworld_bridge import canonical_sha256  # noqa: E402
from mechinterp.bpd.experiments.blc19.stagecraft_compositional import idx_to_roman  # noqa: E402
from mechinterp.bpd.experiments.blc20.stagecraft_anti_goodhart import (  # noqa: E402
    NESTED_REGIMES,
    ORDINAL_WORDS,
    VARIANT_WORDS,
    generate_counterfactual_twin_pair,
)
from mechinterp.bpd.experiments.blc20.stagecraft_nested_extractors import (  # noqa: E402
    evaluate_goodhart_feasibility_gate,
)
from mechinterp.bpd.experiments.blc21.eval_stats import binary_auroc  # noqa: E402
from mechinterp.bpd.experiments.blc21.stagecraft_quad_plays import render_quad_play  # noqa: E402

BLC17_SEALED = BLC21_DIR.parent / "blc17" / "receipts" / "lattice_benchmark" / "sealed_cohort_manifest.json"
OUT_PATH = BLC21_DIR / "receipts" / "npu_invariance" / "blc21_npu_dual_quads_summary.json"


def _extract_discourse_excerpt(rendered_text: str, nested_regime: str, *, is_rewrite: bool) -> str:
    """Slice ONLY the nested continuity / prose ruling block (keeps NPU context focused & fast!)."""
    if nested_regime == "N4_independent_prose":
        prefix = "EVIDENTIARY RULING ON CONTINUITY." if is_rewrite else "Turning to cross-scene continuity"
        for para in rendered_text.split("\n\n"):
            if para.strip().startswith(prefix):
                return para.strip()
        return rendered_text.strip()
    lines = rendered_text.splitlines()
    start_i, end_i = 0, len(lines)
    for i, ln in enumerate(lines):
        if ln.strip().startswith(("Nested Protocol Pacts", "Witness Authority Ledger", "Witness Corroboration Charter")):
            start_i = i
            break
    stop_prefixes = ("Direct Continuity Stipulations:", "Final Curtain Conditions")
    for i in range(start_i + 1, len(lines)):
        if lines[i].strip().startswith(stop_prefixes):
            end_i = i
            break
    return "\n".join(lines[start_i:end_i]).strip()


def _rule_query(rule: dict[str, Any], nested_regime: str, *, is_rewrite: bool) -> str:
    sg, tg = int(rule["source_encounter"]), int(rule["target_encounter"])
    if nested_regime == "N4_independent_prose":
        if is_rewrite:
            cl = ("Case-1", "Case-2", "Case-3", "Case-4", "Case-5")
            sl, tl = cl[int(rule["source_option"])], cl[int(rule["target_option"])]
            return f"Selecting {tl} in Episode {tg + 1} cannot lawfully coexist with {sl} in Episode {sg + 1}."
        so, to = ORDINAL_WORDS[sg], ORDINAL_WORDS[tg]
        sl, tl = VARIANT_WORDS[int(rule["source_option"])], VARIANT_WORDS[int(rule["target_option"])]
        return f"Staging {sl} in the {so} scene forbids staging {tl} in the {to} scene."
    sr, tr = idx_to_roman(sg), idx_to_roman(tg)
    sl, tl = OPTION_LETTERS[int(rule["source_option"])], OPTION_LETTERS[int(rule["target_option"])]
    return f"Enacting variant ({sl}) at Tableau {sr} strictly bars enacting variant ({tl}) at Tableau {tr}."


def _eval_model_on_quads(
    model_key: str,
    model_dir: Path,
    quad_bundle: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run one frozen XDNA2 NPU model across 4 Quads (16 plays x 2 probes = 32 probes)."""
    t0 = time.perf_counter()
    print(f"[BLC-21 NPU] Loading {model_key} on AMD XDNA2 NPU (0 MiB GPU VRAM)...", flush=True)
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    yes_id = tok.encode(" YES", add_special_tokens=False)[-1]
    no_id = tok.encode(" NO", add_special_tokens=False)[-1]

    backend = Xdna2DeliBackend(lm_head_xclbin=None)
    if model_key == "dory_1.0_4b":
        runner = DoryNPURunner(model_dir, backend=backend, use_npu=True, fast_mode=True)
    else:
        runner = NanbeigeNPURunner(str(model_dir), backend=backend, use_npu=True, fast_mode=True)

    def _score_passage_queries(passage: str, queries: list[str]) -> list[float]:
        prompt = (
            "You are a strict legal and theatrical continuity auditor.\n"
            "Rules that are repealed/vacated by a sworn authority, revoked by a later countermand, or uncorroborated when corroboration is required are NOT binding (answer NO).\n"
            "Filings or claims by an impeached perjurer are legally null and void.\n\n"
            f"Passage:\n{passage}\n\n"
        )
        ids = tok.encode(prompt, add_special_tokens=True)
        base_len = len(ids)
        kv: dict[Any, Any] = {}
        with torch.no_grad():
            if model_key == "dory_1.0_4b":
                runner.forward(torch.tensor([ids], dtype=torch.long), n_loops=2, kv_cache=kv, pos_offset=0, last_token_logits_only=True)
            else:
                runner.forward(torch.tensor([ids], dtype=torch.long), n_loops=2, kv_cache=kv, pos_offset=0)

        probs_out: list[float] = []
        for q_stmt in queries:
            if model_key == "dory_1.0_4b":
                for entry in kv.values():
                    entry[2] = base_len
            else:
                for k_k, val in list(kv.items()):
                    if isinstance(val, tuple) and len(val) == 2:
                        kv[k_k] = (val[0][:, :, :base_len, :].contiguous(), val[1][:, :, :base_len, :].contiguous())
                    elif isinstance(val, list) and len(val) >= 2 and torch.is_tensor(val[0]):
                        val[0] = val[0][:, :, :base_len, :].contiguous()
                        val[1] = val[1][:, :, :base_len, :].contiguous()
            q_ids = tok.encode(
                f"Question: Based strictly on the passage above, is the following prohibition currently binding for tonight's performance?\n"
                f"Prohibition: {q_stmt}\nAnswer YES or NO:",
                add_special_tokens=False,
            )
            with torch.no_grad():
                if model_key == "dory_1.0_4b":
                    lg = runner.forward(torch.tensor([q_ids], dtype=torch.long), n_loops=2, kv_cache=kv, pos_offset=base_len, last_token_logits_only=True)
                else:
                    lg = runner.forward(torch.tensor([q_ids], dtype=torch.long), n_loops=2, kv_cache=kv, pos_offset=base_len)
            last = lg[0, -1].float()
            p_yes = float(torch.softmax(torch.tensor([float(last[yes_id]), float(last[no_id])]), dim=0)[0].item())
            probs_out.append(round(p_yes, 5))
        return probs_out

    records: list[dict[str, Any]] = []
    all_y: list[int] = []
    all_p: list[float] = []
    try:
        for item in quad_bundle:
            nr = item["nested_regime"]
            q_piv_o = _rule_query(item["pivot_rule"], nr, is_rewrite=False)
            q_dec_o = _rule_query(item["decoy_orig"], nr, is_rewrite=False)
            q_piv_r = _rule_query(item["pivot_rule"], nr, is_rewrite=True)
            q_dec_r = _rule_query(item["decoy_rew"], nr, is_rewrite=True)

            ex_sat_o = _extract_discourse_excerpt(item["orig"]["sat_text"], nr, is_rewrite=False)
            ex_uns_o = _extract_discourse_excerpt(item["orig"]["unsat_text"], nr, is_rewrite=False)
            ex_sat_r = _extract_discourse_excerpt(item["rewrite"]["sat_text"], nr, is_rewrite=True)
            ex_uns_r = _extract_discourse_excerpt(item["rewrite"]["unsat_text"], nr, is_rewrite=True)

            p_so_piv, p_so_dec = _score_passage_queries(ex_sat_o, [q_piv_o, q_dec_o])
            p_uo_piv, p_uo_dec = _score_passage_queries(ex_uns_o, [q_piv_o, q_dec_o])
            p_sr_piv, p_sr_dec = _score_passage_queries(ex_sat_r, [q_piv_r, q_dec_r])
            p_ur_piv, p_ur_dec = _score_passage_queries(ex_uns_r, [q_piv_r, q_dec_r])

            all_y.extend([0, 0, 1, 0, 0, 0, 1, 0])
            all_p.extend([p_so_piv, p_so_dec, p_uo_piv, p_uo_dec, p_sr_piv, p_sr_dec, p_ur_piv, p_ur_dec])

            dp_orig = p_uo_piv - p_so_piv
            dp_rew = p_ur_piv - p_sr_piv
            dp_flip = 0.5 * (dp_orig + dp_rew)
            dp_drift = 0.5 * (abs(p_so_piv - p_sr_piv) + abs(p_uo_piv - p_ur_piv))
            m_snr = dp_flip - dp_drift

            bf_o = (p_uo_piv >= 0.5 and p_so_piv < 0.5)
            bf_r = (p_ur_piv >= 0.5 and p_sr_piv < 0.5)
            b_inv = ((p_so_piv >= 0.5) == (p_sr_piv >= 0.5)) and ((p_uo_piv >= 0.5) == (p_ur_piv >= 0.5))
            b_joint = bool(bf_o and bf_r and b_inv)

            rec = {
                "quad_id": item["twin_id"], "nested_regime": nr,
                "author_pack_orig": item["orig"]["author_pack"],
                "author_pack_rewrite": item["rewrite"]["author_pack"],
                "p_orig_void_sat": p_so_piv, "p_orig_active_unsat": p_uo_piv,
                "p_rew_void_sat": p_sr_piv, "p_rew_active_unsat": p_ur_piv,
                "delta_p_flip_orig": round(dp_orig, 5),
                "delta_p_flip_rew": round(dp_rew, 5),
                "delta_p_flip_mean": round(dp_flip, 5),
                "rewrite_prob_drift_abs": round(dp_drift, 5),
                "invariance_M_SNR": round(m_snr, 5),
                "binary_directed_flip_orig": bool(bf_o),
                "binary_directed_flip_rew": bool(bf_r),
                "binary_rewrite_invariance": bool(b_inv),
                "binary_joint_flip_and_invariance": bool(b_joint),
                "contrastive_M_SNR_positive": bool(m_snr > 0.0),
            }
            records.append(rec)
            print(
                f"  [{model_key}] {item['twin_id']} ({nr}): orig {p_so_piv:.3f}->{p_uo_piv:.3f} | "
                f"rew {p_sr_piv:.3f}->{p_ur_piv:.3f} | dFlip={dp_flip:+.3f} Drift={dp_drift:.3f} M_SNR={m_snr:+.3f} | "
                f"BinJoint={int(b_joint)} BinInv={int(b_inv)}",
                flush=True,
            )
    finally:
        runner.close()
        backend.close()

    y_arr = np.array(all_y, dtype=np.int64)
    p_arr = np.array(all_p, dtype=np.float64)
    pred = (p_arr >= 0.5).astype(np.int64)
    tp = int(((pred == 1) & (y_arr == 1)).sum())
    fp = int(((pred == 1) & (y_arr == 0)).sum())
    fn = int(((pred == 0) & (y_arr == 1)).sum())
    tn = int(((pred == 0) & (y_arr == 0)).sum())
    pos_rec = tp / max(1, tp + fn)
    neg_spec = tn / max(1, tn + fp)
    auroc = binary_auroc(y_arr, p_arr)
    gate = evaluate_goodhart_feasibility_gate(mean_neg_specificity=neg_spec, mean_pos_recall=pos_rec, auroc=auroc)

    return {
        "model_key": model_key,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "n_quads": len(records),
        "n_plays": len(records) * 4,
        "n_probes": len(all_y),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "pos_recall": round(pos_rec, 5),
        "neg_specificity": round(neg_spec, 5),
        "balanced_extraction_fidelity": round(0.5 * (pos_rec + neg_spec), 5),
        "auroc": round(auroc, 5),
        "binary_directed_flip_orig_acc": round(float(np.mean([1.0 if r["binary_directed_flip_orig"] else 0.0 for r in records])), 5),
        "binary_directed_flip_rew_acc": round(float(np.mean([1.0 if r["binary_directed_flip_rew"] else 0.0 for r in records])), 5),
        "binary_rewrite_invariance_acc": round(float(np.mean([1.0 if r["binary_rewrite_invariance"] else 0.0 for r in records])), 5),
        "binary_joint_flip_and_invariance_acc": round(float(np.mean([1.0 if r["binary_joint_flip_and_invariance"] else 0.0 for r in records])), 5),
        "mean_delta_p_flip": round(float(np.mean([r["delta_p_flip_mean"] for r in records])), 5),
        "mean_rewrite_prob_drift_abs": round(float(np.mean([r["rewrite_prob_drift_abs"] for r in records])), 5),
        "mean_invariance_M_SNR": round(float(np.mean([r["invariance_M_SNR"] for r in records])), 5),
        "contrastive_M_SNR_positive_rate": round(float(np.mean([1.0 if r["contrastive_M_SNR_positive"] else 0.0 for r in records])), 5),
        "anti_goodhart_gate": gate,
        "quad_records": records,
    }


def main() -> None:
    t_all = time.perf_counter()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    sealed = json.loads(BLC17_SEALED.read_text(encoding="utf-8"))
    assert sealed.get("evaluated") is False
    seen = {r["canonical_csp_sha256"] for r in sealed["records"]}

    quad_bundle: list[dict[str, Any]] = []
    for nr_i, nr in enumerate(NESTED_REGIMES):
        seed = 99210000 + nr_i * 1013
        twin = generate_counterfactual_twin_pair(
            4, 4, 3, 2, dep_distance="D2_medium", seed=seed,
            twin_id=f"npu21_{nr[:2]}_Q0", style_bank="elizabethan", seen_canonical_hashes=seen,
        )
        quad = render_quad_play(twin, nested_regime=nr, style="elizabethan", seed=seed + 29)
        for vk in ("orig", "rewrite"):
            assert audit_narrative_zero_leakage(quad[vk]["sat_text"]) == []
            assert audit_narrative_zero_leakage(quad[vk]["unsat_text"]) == []
        quad_bundle.append({
            "twin_id": twin["twin_id"], "nested_regime": nr,
            "pivot_rule": twin["pivot_rule"],
            "decoy_orig": quad["orig"]["unsat_negative_constraints"][0],
            "decoy_rew": quad["rewrite"]["unsat_negative_constraints"][0],
            "orig": quad["orig"], "rewrite": quad["rewrite"],
        })

    models_root = Path(os.environ["NPU_DELI_MODELS_DIR"])
    res_dory = _eval_model_on_quads("dory_1.0_4b", models_root / "dory-1.0-4b-npu", quad_bundle)
    res_nan = _eval_model_on_quads("nanbeige_4.2_3b", models_root / "nanbeige-4.2-3b-npu", quad_bundle)

    receipt = {
        "schema_version": "blc21.npu_dual_flip_vs_rewrite_invariance.v1",
        "scope_warning": "BOUNDED EXPLORATORY READ-ONLY DUAL-MODEL XDNA2 NPU CHECK (4 Quads = 16 plays = 32 probes/model across N1-N4 incl. Author Pack A vs Author Pack B; 0 MiB GPU VRAM; 0 training; 0 paid compute).",
        "hardware": {
            "accelerator": "AMD Ryzen AI XDNA2 NPU (aie2p)",
            "discrete_gpu_vram_mib": 0,
            "models": ["NVIDIA-Nemotron-Labs-Dory1.0-4B (Q4_1, n_loops=2)", "Nanbeige/Nanbeige4.2-3B (Q4_1, n_loops=2)"],
            "total_elapsed_sec": round(time.perf_counter() - t_all, 2),
        },
        "sealed_reserve_untouched": True,
        "models": {"dory_1.0_4b": res_dory, "nanbeige_4.2_3b": res_nan},
    }
    receipt["receipt_sha256"] = canonical_sha256(receipt)
    OUT_PATH.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\n[BLC-21 NPU] Completed in {receipt['hardware']['total_elapsed_sec']}s -> {OUT_PATH}", flush=True)
    for mk, mv in receipt["models"].items():
        print(
            f"  {mk:18s} | PosR={mv['pos_recall']:.3f} NegSp={mv['neg_specificity']:.3f} AUROC={mv['auroc']:.3f} "
            f"| BinJoint={mv['binary_joint_flip_and_invariance_acc']:.3f} BinInv={mv['binary_rewrite_invariance_acc']:.3f} "
            f"| dFlip={mv['mean_delta_p_flip']:+.4f} Drift={mv['mean_rewrite_prob_drift_abs']:.4f} M_SNR={mv['mean_invariance_M_SNR']:+.4f}"
        )


if __name__ == "__main__":
    main()
