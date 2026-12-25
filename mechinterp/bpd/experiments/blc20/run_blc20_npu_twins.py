#!/usr/bin/env python3
"""BLC-20 Live Dual-Model XDNA2 NPU Anti-Goodhart Paired-Twin & Independent-Prose Check.

Evaluates TWO distinct frozen looped reasoning models on local AMD Ryzen AI XDNA2 NPU
(`0 MiB` discrete GPU VRAM, `0` training, `0` paid compute, strictly read-only):
  1. `NVIDIA-Nemotron-Labs-Dory1.0-4B` (Q4_1 NPU, `n_loops = 2`)
  2. `Nanbeige/Nanbeige4.2-3B` (Q4_1 NPU, `n_loops = 2`)

Tests `8` fresh minimal-edit counterfactual twin pairs (`2` each across `N1_repealed_protocol`,
`N2_perjured_supersession`, `N3_corroborated_indirect`, and `N4_independent_prose` = `16` plays):
  - Thresholded binary paired counterfactual flip (`p(piv|W^-) >= 0.5` AND `p(piv|W^+) < 0.5`)
  - Calibration-free contrastive sensitivity (`p(piv|W^-) > p(piv|W^+)`, mean delta_p)
  - Negative-constraint specificity, positive recall, AUROC & BLC-20 Hard Anti-Goodhart Gate!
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

BLC20_DIR = Path(__file__).resolve().parent
REPO_ROOT = BLC20_DIR.parents[3]
NPU_DELI_SRC = REPO_ROOT.parent / "Dexy-s-NPU-Runners" / "shared" / "xdna2-deli-engine"
for p in (str(REPO_ROOT), str(NPU_DELI_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("NPU_DELI_FLM_DIR", str(REPO_ROOT.parent / "bonsai-npu-runner" / "flm-bin" / "extracted"))
os.environ.setdefault("NPU_DELI_MODELS_DIR", r"D:\bonsai-npu-models")

from transformers import AutoTokenizer  # noqa: E402
from npu_deli.dory_runner import DoryNPURunner  # noqa: E402
from npu_deli.nanbeige_runner import NanbeigeNPURunner  # noqa: E402
from npu_deli.xdna2_backend import Xdna2DeliBackend  # noqa: E402

from mechinterp.bpd.experiments.blc17.stagecraft_renderer import OPTION_LETTERS, audit_narrative_zero_leakage  # noqa: E402
from mechinterp.bpd.experiments.blc17.storyworld_bridge import canonical_sha256  # noqa: E402
from mechinterp.bpd.experiments.blc19.stagecraft_compositional import idx_to_roman  # noqa: E402
from mechinterp.bpd.experiments.blc20.eval_stats import binary_auroc  # noqa: E402
from mechinterp.bpd.experiments.blc20.stagecraft_anti_goodhart import (  # noqa: E402
    NESTED_REGIMES,
    ORDINAL_WORDS,
    VARIANT_WORDS,
    generate_counterfactual_twin_pair,
    render_nested_twin,
)
from mechinterp.bpd.experiments.blc20.stagecraft_nested_extractors import (  # noqa: E402
    evaluate_goodhart_feasibility_gate,
)

BLC17_SEALED = BLC20_DIR.parent / "blc17" / "receipts" / "lattice_benchmark" / "sealed_cohort_manifest.json"
OUT_PATH = BLC20_DIR / "receipts" / "npu_anti_goodhart" / "blc20_npu_dual_twins_summary.json"


def _extract_discourse_excerpt(rendered_text: str, nested_regime: str) -> str:
    """Slice ONLY the nested continuity / prose discourse block (keeps NPU pass compact & focused!)."""
    if nested_regime == "N4_independent_prose":
        for para in rendered_text.split("\n\n"):
            if para.strip().startswith("Turning to cross-scene continuity"):
                return para.strip()
        return rendered_text.strip()
    lines = rendered_text.splitlines()
    start_i = 0
    end_i = len(lines)
    for i, ln in enumerate(lines):
        if ln.strip().startswith(("Nested Protocol Pacts", "Witness Authority Ledger", "Witness Corroboration Charter")):
            start_i = i
            break
    for i in range(start_i + 1, len(lines)):
        if lines[i].strip().startswith("Final Curtain Conditions"):
            end_i = i
            break
    return "\n".join(lines[start_i:end_i]).strip()


def _rule_query(rule: dict[str, Any], nested_regime: str) -> str:
    sg, tg = int(rule["source_encounter"]), int(rule["target_encounter"])
    if nested_regime == "N4_independent_prose":
        so, to = ORDINAL_WORDS[sg], ORDINAL_WORDS[tg]
        sl, tl = VARIANT_WORDS[int(rule["source_option"])], VARIANT_WORDS[int(rule["target_option"])]
        return f"Staging {sl} in the {so} scene forbids staging {tl} in the {to} scene."
    sr, tr = idx_to_roman(sg), idx_to_roman(tg)
    sl, tl = OPTION_LETTERS[int(rule["source_option"])], OPTION_LETTERS[int(rule["target_option"])]
    return f"Enacting variant ({sl}) at Tableau {sr} strictly bars enacting variant ({tl}) at Tableau {tr}."


def _eval_model_on_twins(
    model_key: str,
    model_dir: Path,
    twin_bundle: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run one frozen XDNA2 NPU model across all 8 twin pairs (16 plays x 2 probes = 32 probes)."""
    t0 = time.perf_counter()
    print(f"[BLC-20 NPU] Loading {model_key} on AMD XDNA2 NPU (0 MiB GPU VRAM)...", flush=True)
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
            "Rules that are repealed by a sworn authority, revoked by a later countermand, or uncorroborated when corroboration is required are NOT binding (answer NO).\n"
            "Claims by an impeached perjurer are void.\n\n"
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
            # Rewind KV cache cleanly back to `base_len`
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
        for item in twin_bundle:
            nr = item["nested_regime"]
            q_piv = _rule_query(item["pivot_rule"], nr)
            q_dec = _rule_query(item["decoy_rule"], nr)
            ex_sat = _extract_discourse_excerpt(item["sat_text"], nr)
            ex_uns = _extract_discourse_excerpt(item["unsat_text"], nr)

            p_sat_piv, p_sat_dec = _score_passage_queries(ex_sat, [q_piv, q_dec])
            p_uns_piv, p_uns_dec = _score_passage_queries(ex_uns, [q_piv, q_dec])

            # Ground truth labels:
            #   W_sat:   pivot=FALSE (0), decoy=FALSE (0)
            #   W_unsat: pivot=TRUE  (1), decoy=FALSE (0)
            all_y.extend([0, 0, 1, 0])
            all_p.extend([p_sat_piv, p_sat_dec, p_uns_piv, p_uns_dec])

            bin_flip = (p_uns_piv >= 0.5 and p_sat_piv < 0.5)
            dir_flip = (p_uns_piv > p_sat_piv)
            delta_p = round(p_uns_piv - p_sat_piv, 5)
            records.append({
                "twin_id": item["twin_id"], "nested_regime": nr, "voice": item["voice"],
                "pivot_query": q_piv,
                "p_pivot_when_VOID_sat": p_sat_piv,
                "p_pivot_when_ACTIVE_unsat": p_uns_piv,
                "delta_p_active_minus_void": delta_p,
                "p_decoy_sat": p_sat_dec,
                "p_decoy_unsat": p_uns_dec,
                "binary_paired_flip_correct": bool(bin_flip),
                "contrastive_directional_flip_correct": bool(dir_flip),
            })
            print(
                f"  [{model_key}] {item['twin_id']} ({nr}): p_VOID={p_sat_piv:.3f} -> p_ACTIVE={p_uns_piv:.3f} "
                f"(d={delta_p:+.3f}) | bin_flip={int(bin_flip)} | dir_flip={int(dir_flip)}",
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

    by_reg = {}
    for nr in NESTED_REGIMES:
        sub = [r for r in records if r["nested_regime"] == nr]
        by_reg[nr] = {
            "binary_paired_flip_acc": round(float(np.mean([1.0 if r["binary_paired_flip_correct"] else 0.0 for r in sub])), 5),
            "contrastive_directional_flip_acc": round(float(np.mean([1.0 if r["contrastive_directional_flip_correct"] else 0.0 for r in sub])), 5),
            "mean_delta_p": round(float(np.mean([r["delta_p_active_minus_void"] for r in sub])), 5),
        }

    return {
        "model_key": model_key,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "n_twin_pairs": len(records),
        "n_probes": len(all_y),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "pos_recall": round(pos_rec, 5),
        "neg_specificity": round(neg_spec, 5),
        "balanced_extraction_fidelity": round(0.5 * (pos_rec + neg_spec), 5),
        "auroc": round(auroc, 5),
        "binary_paired_flip_acc": round(float(np.mean([1.0 if r["binary_paired_flip_correct"] else 0.0 for r in records])), 5),
        "contrastive_directional_flip_acc": round(float(np.mean([1.0 if r["contrastive_directional_flip_correct"] else 0.0 for r in records])), 5),
        "mean_delta_p_active_minus_void": round(float(np.mean([r["delta_p_active_minus_void"] for r in records])), 5),
        "anti_goodhart_gate": gate,
        "by_nested_regime": by_reg,
        "twin_records": records,
    }


def main() -> None:
    t_all = time.perf_counter()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    sealed = json.loads(BLC17_SEALED.read_text(encoding="utf-8"))
    assert sealed.get("evaluated") is False
    seen = {r["canonical_csp_sha256"] for r in sealed["records"]}

    # Build 8 fresh twin pairs (2 per regime N1..N4 = 16 plays, G=4,T=4,K=3,W=2)
    twin_bundle: list[dict[str, Any]] = []
    for nr_i, nr in enumerate(NESTED_REGIMES):
        for k in range(2):
            seed = 99200000 + nr_i * 1009 + k * 97
            twin = generate_counterfactual_twin_pair(
                4, 4, 3, 2, dep_distance="D2_medium", seed=seed,
                twin_id=f"npu20_{nr[:2]}_{k}", style_bank="elizabethan", seen_canonical_hashes=seen
            )
            ren = render_nested_twin(twin, nested_regime=nr, style="elizabethan", seed=seed + 17)
            assert audit_narrative_zero_leakage(ren["sat_text"]) == []
            assert audit_narrative_zero_leakage(ren["unsat_text"]) == []
            # Unsat negative_constraints holds the always-void decoy rule!
            decoy_rule = ren["unsat_negative_constraints"][0]
            twin_bundle.append({
                "twin_id": twin["twin_id"], "nested_regime": nr, "voice": ren["voice"],
                "pivot_rule": twin["pivot_rule"], "decoy_rule": decoy_rule,
                "sat_text": ren["sat_text"], "unsat_text": ren["unsat_text"],
            })

    models_root = Path(os.environ["NPU_DELI_MODELS_DIR"])
    res_dory = _eval_model_on_twins("dory_1.0_4b", models_root / "dory-1.0-4b-npu", twin_bundle)
    res_nan = _eval_model_on_twins("nanbeige_4.2_3b", models_root / "nanbeige-4.2-3b-npu", twin_bundle)

    receipt = {
        "schema_version": "blc20.npu_dual_anti_goodhart_twins.v1",
        "scope_warning": "BOUNDED EXPLORATORY READ-ONLY DUAL-MODEL XDNA2 NPU BENCHMARK (8 twin pairs = 16 plays across N1-N4 including independent literary prose; 0 MiB GPU VRAM; 0 training; 0 paid compute).",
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
    print(f"\n[BLC-20 NPU] Completed in {receipt['hardware']['total_elapsed_sec']}s -> {OUT_PATH}", flush=True)
    for mk, mv in receipt["models"].items():
        print(
            f"  {mk:18s} | PosR={mv['pos_recall']:.3f} NegSp={mv['neg_specificity']:.3f} AUROC={mv['auroc']:.3f} "
            f"| BinFlip={mv['binary_paired_flip_acc']:.3f} DirFlip={mv['contrastive_directional_flip_acc']:.3f} "
            f"| dP={mv['mean_delta_p_active_minus_void']:+.4f} | Feasible={mv['anti_goodhart_gate']['feasible_anti_goodhart']}"
        )


if __name__ == "__main__":
    main()
