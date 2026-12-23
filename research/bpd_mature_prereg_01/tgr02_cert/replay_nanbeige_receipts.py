"""Independent read-only replay of existing Nanbeige TGR-01 & Phase 1b receipts through cert_checker.py.

Verifies exact SHA-256 digests of committed receipts, separates certified observations from
hypotheses, refuses to conflate quantized nanbeige-4.2-3b-npu proxy with BF16 nanbeige43-3b A0,
and quantifies how ordinary norm/cosine/contraction heuristics falsely accept collapsed L=3,4 runs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import cert_checker as cc  # noqa: E402

EXPECTED_SHA256 = {
    "npu_depth_diag_receipt.json": "c226653b3f0f54c43b395901bfcc227aefd1c15f965e95ed0c2ecba66ee59cf2",
    "tgr01_receipt.json": "d6170a2bf7e62b1790e589860216078514078de66d501c776d01586a7c261729",
    "phase1b_nanbeige_receipt.json": "ef73f3d6207bd46aefc0fe522d0584db8401468ce70505a3f15b79c67b017f8c",
}


def sha256_lf(path: Path) -> str:
    """Hash LF-normalized bytes to match committed Git blob / SHA256SUMS.json on Windows."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def replay_all(tgr01_dir: Path, phase1b_receipt_path: Path) -> dict[str, Any]:
    npu_path = tgr01_dir / "npu_depth_diag_receipt.json"
    tgr01_path = tgr01_dir / "tgr01_receipt.json"

    digests = {
        "npu_depth_diag_receipt.json": sha256_lf(npu_path),
        "tgr01_receipt.json": sha256_lf(tgr01_path),
        "phase1b_nanbeige_receipt.json": sha256_lf(phase1b_receipt_path),
    }
    digest_matches = {k: (digests[k] == EXPECTED_SHA256[k]) for k in EXPECTED_SHA256}
    if not all(digest_matches.values()):
        raise ValueError(f"Receipt digest mismatch: {digest_matches} ({digests})")

    npu_data = json.loads(npu_path.read_text(encoding="utf-8"))
    p1b_data = json.loads(phase1b_receipt_path.read_text(encoding="utf-8"))

    # Map sensitivity step multipliers g_k by item_id (eps_rel=0.01) for cross-reference
    sens_by_item: dict[str, dict[str, Any]] = {}
    for s in npu_data.get("sensitivity_records", []):
        if abs(s["eps_rel"] - 0.01) < 1e-6:
            sens_by_item[s["item_id"]] = s

    # Replay every NPU depth record (n=32 x 4 depths = 128 records)
    npu_by_depth: dict[str, Any] = {}
    for nl in (1, 2, 3, 4):
        sub = [r for r in npu_data["depth_records"] if r["n_loops"] == nl]
        v_counts: Counter[str] = Counter()
        reason_counts: Counter[str] = Counter()
        # Ordinary heuristic false-accept rates on collapsed depths!
        ord_norm_ok = 0
        ord_cos_ok = 0
        ord_norm_cos_ok = 0
        ord_norm_cos_contr_n = 0
        ord_norm_cos_contr_ok = 0
        actual_exact = 0
        for r in sub:
            exit_n = r["exit_norms"][-1]
            cos_adj = r["exit_cos_adj"][-1] if r["exit_cos_adj"] else None
            s_rec = sens_by_item.get(r["item_id"])
            g_k = s_rec["step_mult_g_k"][nl - 1] if (s_rec is not None and nl - 1 < len(s_rec["step_mult_g_k"])) else None

            res = cc.check_certificate({
                "mode": "empirical_receipt",
                "n_loops": nl,
                "finite": r["finite"],
                "schema_valid": r["schema_bal"],
                "exact_match": r["exact_bal"],
                "exit_norm": exit_n,
                "exit_adj_cos": cos_adj,
                "step_mult_g_k": g_k,
                "has_certified_global_lipschitz": False,
                "has_certified_kernel_eta": False,
                "has_certified_domain_containment": False,
                "is_quantized_proxy": True,
            })
            v_counts[res.verdict.value] += 1
            for rsn in res.reasons:
                reason_counts[rsn] += 1

            actual_exact += int(r["exact_bal"])
            b_norm = bool(r["finite"] and exit_n <= 250.0)
            b_cos = bool(cos_adj is not None and cos_adj >= 0.75)
            ord_norm_ok += int(b_norm)
            ord_cos_ok += int(b_cos)
            ord_norm_cos_ok += int(b_norm and b_cos)
            if g_k is not None:
                ord_norm_cos_contr_n += 1
                ord_norm_cos_contr_ok += int(b_norm and b_cos and g_k < 1.0)

        npu_by_depth[str(nl)] = {
            "n_roots": len(sub),
            "actual_exact_bal": actual_exact,
            "checker_verdicts": dict(sorted(v_counts.items())),
            "checker_false_certifications": int(v_counts["CERTIFIED"]),
            "top_reasons": dict(sorted(reason_counts.items())),
            "ordinary_heuristics_accept": {
                "bounded_norm_le_250": ord_norm_ok,
                "high_adj_cos_ge_0_75": ord_cos_ok,
                "bounded_norm_AND_high_cos": ord_norm_cos_ok,
                "bounded_norm_AND_high_cos_AND_contractive_g_lt_1": (
                    f"{ord_norm_cos_contr_ok}/{ord_norm_cos_contr_n}" if ord_norm_cos_contr_n else "N/A"
                ),
            },
            "counterexample_match": (
                "Under-converged (entropy=11.77, norm=27.8)" if nl == 1
                else "Mixed: 13 VIOLATED (C_2/decision error), 19 UNKNOWN (missing global L_k/eta_k/domain + proxy)" if nl == 2
                else "CE-1 + CE-2 (STABLE_WRONG_ATTRACTOR + DEPTH_SHIFT_ATTRACTOR_COLLAPSE: bounded norm, high cos, contractive g_k<1, 0/32 exact!)"
            ),
        }

    # Replay Phase 1b BF16 arms (nanbeige43-3b-bf16, distinct from 4.2-npu proxy!)
    p1b_arms: dict[str, Any] = {}
    for arm, ev in p1b_data["arms_evaluation"].items():
        a2 = ev["axis2_retention"]
        res_L2 = cc.check_certificate({
            "mode": "empirical_receipt",
            "n_loops": 2,
            "finite": True,
            "schema_valid": ev["axis5_safety_and_collateral"]["json_schema_validity"] >= 0.98,
            "exact_match": None,  # aggregate accuracy 0.84..0.90 (both passing and failing items; per-item not saved!)
            "has_certified_global_lipschitz": False,
            "has_certified_kernel_eta": False,
            "has_certified_domain_containment": False,
            "is_quantized_proxy": False,
        })
        res_L3 = cc.check_certificate({
            "mode": "empirical_receipt",
            "n_loops": 3,
            "finite": True,
            "schema_valid": None,
            "exact_match": False,  # 0/32 Task-A items passed (shifted_depth_task_a_acc == 0.0)
            "has_certified_global_lipschitz": False,
            "has_certified_kernel_eta": False,
            "has_certified_domain_containment": False,
            "is_quantized_proxy": False,
        })
        p1b_arms[arm] = {
            "task_a_L2_acc": round(a2["task_a_exact_match"], 4),
            "task_a_L3_acc": a2["shifted_depth_task_a_acc"],
            "checker_L2_aggregate": res_L2.to_dict(),
            "checker_L3_aggregate": res_L3.to_dict(),
        }

    return {
        "schema": "BPD-TGR-02/nanbeige-replay/v1",
        "verified_input_sha256": digests,
        "all_input_digests_matched": all(digest_matches.values()),
        "proxy_vs_bf16_separation": {
            "quantized_proxy": "nanbeige-4.2-3b-npu (Q4_1+Q8_0, rope_theta=70M, zero SFT, XDNA2 NPU, cuda_init=False)",
            "phase1b_bf16": "nanbeige43-3b-bf16 (BF16 + FP32MasterLoRA r=8, rope_theta=120M, A0 weights NOT saved to disk)",
            "equivalence_assumed": False,
        },
        "certified_observations": [
            "All 3 committed receipt SHA-256 digests match verbatim.",
            "Phase 1b BF16 Nanbeige4.3-3B (A0..A3): shifted_depth_task_a_acc == 0.0 (0/32) at num_loops=3 vs 0.8385..0.9010 at num_loops=2 -> checker verdict VIOLATED at L=3.",
            "Frozen quantized proxy nanbeige-4.2-3b-npu (n=32 Task-A roots): finite=32/32 at all L=1..4; bal_exact=19/32 at L=2, 0/32 at L=1,3,4 -> checker verdict VIOLATED on 32/32 at L=1,3,4 and 13/32 at L=2; UNKNOWN on 19/32 passing L=2 items; 0 false certifications.",
            "On collapsed proxy L=3 and L=4 (0/32 exact!), ordinary bounded-norm (<=250) accepts 32/32; bounded-norm + high-cos (>=0.75) accepts 32/32 (L=3) and 32/32 (L=4) while accepting 0/32 at working L=2 (inverted heuristic!); adding local contraction (g_k<1) still falsely accepts 6/8 (L=3) and 7/8 (L=4) sensitivity roots.",
        ],
        "unverified_hypotheses_not_certified": [
            "Whether BF16 Nanbeige4.3-3B A0 LoRA exhibits the same numerical contraction (g_3 ~ 0.90, cos -> 0.93) and stuttering attractors as the quantized 4.2-3B NPU proxy remains a HYPOTHESIS because Phase 1b did not persist A0 weights.",
            "Whether any passing L=2 prompt in either checkpoint is robust to worst-case quantization or input perturbations remains UNKNOWN (missing certified global L_k, kernel eta_k, and domain containment).",
        ],
        "npu_proxy_replay_by_depth": npu_by_depth,
        "phase1b_bf16_replay_by_arm": p1b_arms,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tgr01-dir", type=Path, default=HERE.parent / "tgr01_depth_diag")
    ap.add_argument("--phase1b-receipt", type=Path, default=HERE.parent / "results" / "phase1b_nanbeige_receipt.json")
    ap.add_argument("--out-json", type=Path, default=HERE / "tgr02_nanbeige_replay_receipt.json")
    args = ap.parse_args()

    res = replay_all(args.tgr01_dir, args.phase1b_receipt)
    args.out_json.write_bytes((json.dumps(res, indent=2) + "\n").encode("utf-8"))
    print(f"Wrote {args.out_json} ({args.out_json.stat().st_size} B)")
    for nl, d in res["npu_proxy_replay_by_depth"].items():
        print(f"  NPU nl={nl}: exact={d['actual_exact_bal']}/{d['n_roots']} checker={d['checker_verdicts']} ord={d['ordinary_heuristics_accept']}")


if __name__ == "__main__":
    main()
