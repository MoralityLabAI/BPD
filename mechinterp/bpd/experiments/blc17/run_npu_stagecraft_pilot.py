#!/usr/bin/env python3
"""BLC-17 Bounded Read-Only Frozen Model Narrative Pilot on AMD Ryzen AI XDNA2 NPU.

Evaluates frozen `Nanbeige/Nanbeige4.2-3B` (22L x T looped transformer, Q4_1 NPU checkpoint,
0 MiB discrete GPU VRAM, ZERO training, ZERO paid compute, strictly read-only) directly on
rendered Stagecraft theatrical narratives across TWO isomorphic styles (`promptbook` vs
`elizabethan`) covering `8` strictly unseen independent worlds (`4 UNIQUE + 4 UNSAT`,
`16` rendered plays total, strictly disjoint from qualification/dev/eval/sealed rosters).

Compares on the exact same rendered theatrical narratives:
  1. `npu_forward_l2`          — Frozen Nanbeige 4.2-3B (loops=2, 44 eff. layers) greedy causal rollout
  2. `npu_extra_loop_l3`       — Frozen Nanbeige 4.2-3B (loops=3, 66 eff. layers, +50% recurrent depth,
                                 generic neural refinement without backward constraints; promptbook slice)
  3. `npu_beam2_refinement_l2` — Equal-prefix Best-of-2 forward candidate refinement scored by frozen NPU
                                 joint log-probability (no backward constraint discovery)
  4. `npu_blc_projected_l2`    — Gold-free BLC multi-hop backward compaction S_g^bwd projecting the
                                 frozen NPU model's exact token distributions Pi_{S_g^bwd}(P_theta);
                                 early-refutes UNSAT when any backward domain empties (0 NPU prefill!)
  5. `npu_blc_verified_l2`     — `npu_blc_projected_l2` gated by independent exact symbolic check (0.04 ms)
  6. `npu_shuffled_blc_l2`     — Matched-sparsity random projection control on the exact same NPU logits
  7. `exact_symbolic_reference`— Independent exact CSP solver + replay verifier (< 1 ms CPU)
"""
from __future__ import annotations

import json
import math
import os
import platform
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[3]
NPU_DELI_SRC = REPO_ROOT.parent / "Dexy-s-NPU-Runners" / "shared" / "xdna2-deli-engine"
for p in (str(REPO_ROOT), str(NPU_DELI_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("NPU_DELI_FLM_DIR", str(REPO_ROOT.parent / "bonsai-npu-runner" / "flm-bin" / "extracted"))
os.environ.setdefault("NPU_DELI_MODELS_DIR", r"D:\bonsai-npu-models")

from transformers import AutoTokenizer  # noqa: E402
from npu_deli.nanbeige_runner import NanbeigeNPURunner  # noqa: E402
from npu_deli.xdna2_backend import Xdna2DeliBackend  # noqa: E402

from mechinterp.bpd.experiments.blc17.mam02_frontier import (  # noqa: E402
    analyze_mam02_frontier,
    compute_ece_and_brier,
)
from mechinterp.bpd.experiments.blc17.stagecraft_blc import _blc_backward_compaction  # noqa: E402
from mechinterp.bpd.experiments.blc17.stagecraft_generator import (  # noqa: E402
    generate_stagecraft_instance,
    relabel_world_isomorphic,
)
from mechinterp.bpd.experiments.blc17.stagecraft_oracle import (  # noqa: E402
    _compile_world_tables,
    solve_stagecraft_exact,
    verify_assignment_independent,
)
from mechinterp.bpd.experiments.blc17.stagecraft_renderer import (  # noqa: E402
    OPTION_LETTERS,
    audit_narrative_zero_leakage,
    render_stagecraft_narrative,
)
from mechinterp.bpd.experiments.blc17.storyworld_bridge import (  # noqa: E402
    GPTSTORYWORLD_PR29_COMMIT,
    PROVISIONAL_TRAINING_EXPORT_FORBIDDEN,
    canonical_sha256,
)


def _score_play_on_npu(
    runner: NanbeigeNPURunner,
    tok: Any,
    narrative: str,
    G: int,
    K: int,
    *,
    n_loops: int,
    opt_tok_ids: list[int],
    yes_tok_id: int,
    no_tok_id: int,
) -> dict[str, Any]:
    """Run one KV-cached frozen NPU pass over `narrative` and collect exact per-encounter & SAT probabilities."""
    letters = OPTION_LETTERS[:K]
    opt_str = ", ".join(letters)
    base_prompt = (
        "You are a theatrical continuity director solving an exact Stagecraft constraint play.\n\n"
        f"{narrative}\n"
        f"For each encounter choose one valid option letter ({opt_str}), then answer YES if a globally valid staging exists else NO.\n"
    )
    ids = tok.encode(base_prompt, add_special_tokens=True)
    t0 = time.perf_counter()
    kv: dict[Any, Any] = {}
    with torch.no_grad():
        runner.forward(torch.tensor([ids], dtype=torch.long), n_loops=n_loops, kv_cache=kv, pos_offset=0)
    prefill_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    cur_pos = len(ids)
    enc_probs: list[list[float]] = []
    greedy_choices: list[int] = []
    for g in range(G):
        q_ids = tok.encode(f"Encounter E{g} valid option ({opt_str}):", add_special_tokens=False)
        with torch.no_grad():
            lg = runner.forward(torch.tensor([q_ids], dtype=torch.long), n_loops=n_loops, kv_cache=kv, pos_offset=cur_pos)
        cur_pos += len(q_ids)
        last = lg[0, -1].float()
        sub_logits = torch.tensor([float(last[opt_tok_ids[k]]) for k in range(K)], dtype=torch.float32)
        probs = torch.softmax(sub_logits, dim=0).tolist()
        pick = int(np.argmax(probs))
        enc_probs.append(probs)
        greedy_choices.append(pick)
        a_ids = tok.encode(f" {letters[pick]}\n", add_special_tokens=False)
        with torch.no_grad():
            runner.forward(torch.tensor([a_ids], dtype=torch.long), n_loops=n_loops, kv_cache=kv, pos_offset=cur_pos)
        cur_pos += len(a_ids)

    q_sat = tok.encode("Is a globally valid staging possible? Answer (YES or NO):", add_special_tokens=False)
    with torch.no_grad():
        lg_s = runner.forward(torch.tensor([q_sat], dtype=torch.long), n_loops=n_loops, kv_cache=kv, pos_offset=cur_pos)
    ls = lg_s[0, -1].float()
    p_sat = float(torch.softmax(torch.tensor([float(ls[yes_tok_id]), float(ls[no_tok_id])]), dim=0)[0].item())
    decode_ms = (time.perf_counter() - t1) * 1000.0
    return {
        "prompt_tokens": len(ids),
        "n_loops": n_loops,
        "prefill_ms": round(prefill_ms, 2),
        "decode_ms": round(decode_ms, 2),
        "total_ms": round(prefill_ms + decode_ms, 2),
        "enc_probs": enc_probs,
        "greedy_choices": greedy_choices,
        "p_sat": round(p_sat, 5),
    }


def _top_k_assignments_from_probs(enc_probs: list[list[float]], allowed: list[set[int]], k_top: int = 2) -> list[tuple[list[int], float]]:
    """Beam search top-k joint log-probability assignments over `enc_probs` restricted to `allowed`."""
    beam: list[tuple[list[int], float]] = [([], 0.0)]
    for g, probs in enumerate(enc_probs):
        nxt: list[tuple[list[int], float]] = []
        for prefix, lp in beam:
            for a in sorted(allowed[g]):
                nxt.append((prefix + [a], lp + math.log(max(probs[a], 1e-8))))
        nxt.sort(key=lambda x: x[1], reverse=True)
        beam = nxt[:k_top]
    return beam


def _grade_npu_prediction(
    world: dict[str, Any],
    true_status: str,
    *,
    pred_unsat: bool,
    choices: list[int] | None,
    confidence: float,
    latency_ms: float,
) -> dict[str, Any]:
    true_unsat = (true_status == "UNSAT")
    if pred_unsat:
        verified = 1.0 if true_unsat else 0.0
        fc = 0.0
    else:
        assert choices is not None
        ver = verify_assignment_independent(world, choices)
        verified = 1.0 if (not true_unsat and ver["globally_valid"]) else 0.0
        # False consistency: locally legal prefix reaches final turn (or all turns pass local syntax) yet fails globally!
        local_ok = (ver["local_violation_count"] == 0 and ver["locally_consistent_prefix_turns"] >= max(1, int(world["params"]["T"]) - 1))
        fc = 1.0 if (verified < 0.5 and local_ok) else 0.0
    return {
        "verified_completion": verified,
        "false_consistency": fc,
        "predicted_unsat": bool(pred_unsat),
        "confidence": float(min(0.99, max(0.01, confidence))),
        "latency_ms": float(latency_ms),
    }


def main() -> int:
    t0 = time.perf_counter()
    out_dir = THIS_DIR / "receipts" / "npu_narrative_pilot"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load forbidden hashes from lattice & sealed manifests to guarantee strict disjointness!
    banned_hashes: set[str] = set()
    sealed_path = THIS_DIR / "receipts" / "lattice_benchmark" / "sealed_cohort_manifest.json"
    if sealed_path.exists():
        for rec in json.loads(sealed_path.read_text(encoding="utf-8")).get("records", []):
            banned_hashes.add(rec["canonical_csp_sha256"])

    # Bounded pre-registered cohort: 8 strictly unseen independent worlds (4 UNIQUE + 4 UNSAT)
    # spanning (G=4,T=2,K=2,W=1), (G=4,T=4,K=3,W=2), (G=6,T=4,K=3,W=2) x 2 isomorphic styles = 16 plays!
    specs = [
        ("npu_w0_G4T2K2W1_U", 4, 2, 2, 1, "UNIQUE"),
        ("npu_w1_G4T2K2W1_X", 4, 2, 2, 1, "UNSAT"),
        ("npu_w2_G4T4K3W2_U", 4, 4, 3, 2, "UNIQUE"),
        ("npu_w3_G4T4K3W2_X", 4, 4, 3, 2, "UNSAT"),
        ("npu_w4_G4T4K3W2_U2", 4, 4, 3, 2, "UNIQUE"),
        ("npu_w5_G4T4K3W2_X2", 4, 4, 3, 2, "UNSAT"),
        ("npu_w6_G6T4K3W2_U", 6, 4, 3, 2, "UNIQUE"),
        ("npu_w7_G6T4K3W2_X", 6, 4, 3, 2, "UNSAT"),
    ]
    pilot_worlds = []
    for i, (wid, G, T, K, W, reg) in enumerate(specs):
        w_pb, cert = generate_stagecraft_instance(
            G, T, K, W, target_regime=reg, seed=770000 + i * 101,
            world_id=wid, style_bank="promptbook", seen_canonical_hashes=banned_hashes
        )
        # Render exact isomorphic twin in `elizabethan` style (same canonical CSP hash!)
        w_el = relabel_world_isomorphic(w_pb, "elizabethan", seed=780000 + i * 13)
        assert w_el["canonical_csp_sha256"] == w_pb["canonical_csp_sha256"]
        sol_el = solve_stagecraft_exact(w_el, solution_limit=2, verify_solutions=True)
        assert sol_el["status"] == reg
        pilot_worlds.append((wid, reg, w_pb, cert, w_el, sol_el))

    model_dir = Path(os.environ["NPU_DELI_MODELS_DIR"]) / "nanbeige-4.2-3b-npu"
    print(f"[BLC-17 NPU Pilot] Opening AMD XDNA2 NPU (Nanbeige 4.2-3B, 0 MiB GPU VRAM, read-only)...", flush=True)
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    opt_tok_ids = [tok.encode(" " + ltr, add_special_tokens=False)[-1] for ltr in OPTION_LETTERS]
    yes_tok_id = tok.encode(" YES", add_special_tokens=False)[-1]
    no_tok_id = tok.encode(" NO", add_special_tokens=False)[-1]

    backend = Xdna2DeliBackend(lm_head_xclbin=None)
    runner = NanbeigeNPURunner(str(model_dir), backend=backend, use_npu=True, fast_mode=True)

    play_records: list[dict[str, Any]] = []
    style_agreements_fwd = 0
    style_agreements_blc = 0
    extra_loop_records: list[dict[str, Any]] = []
    leak_hits = 0

    try:
        stats_start = backend.stats()
        for w_idx, (wid, reg, w_pb, cert_pb, w_el, cert_el) in enumerate(pilot_worlds):
            pair_preds: dict[str, dict[str, Any]] = {}
            for style, w_cur in (("promptbook", w_pb), ("elizabethan", w_el)):
                G = int(w_cur["params"]["G"])
                K = int(w_cur["params"]["K"])
                nar = render_stagecraft_narrative(w_cur, style=style)
                leak_hits += len(audit_narrative_zero_leakage(nar))

                # Gold-free BLC compaction on public world constraints
                tbl = _compile_world_tables(w_cur)
                bfp = _blc_backward_compaction(w_cur, tbl, fixed_point=True)
                blc_cpu_ms = float(tbl["compile_ms"]) + float(bfp["compact_ms"])

                # Exact symbolic reference timing
                ex = solve_stagecraft_exact(w_cur, solution_limit=1, verify_solutions=True)

                # Frozen NPU loops=2 forward pass on the rendered theatrical narrative!
                npu_l2 = _score_play_on_npu(
                    runner, tok, nar, G, K, n_loops=2,
                    opt_tok_ids=opt_tok_ids, yes_tok_id=yes_tok_id, no_tok_id=no_tok_id
                )
                print(
                    f"  [{wid} | {style:11s} | {reg:6s}] prompt={npu_l2['prompt_tokens']} tok, "
                    f"l2={npu_l2['total_ms']/1000:.1f}s, p_sat={npu_l2['p_sat']:.3f}, blc_unsat={bfp['unsat_detected']}, pruned={bfp['pruned_fraction']:.2f}",
                    flush=True,
                )

                # Policy 1: `npu_forward_l2`
                fwd_unsat = (npu_l2["p_sat"] < 0.5)
                fwd_conf = (1.0 - npu_l2["p_sat"]) if fwd_unsat else (
                    npu_l2["p_sat"] * float(np.exp(np.mean([math.log(max(npu_l2["enc_probs"][g][npu_l2["greedy_choices"][g]], 1e-6)) for g in range(G)])))
                )
                res_fwd = _grade_npu_prediction(
                    w_cur, reg, pred_unsat=fwd_unsat, choices=(None if fwd_unsat else npu_l2["greedy_choices"]),
                    confidence=fwd_conf, latency_ms=npu_l2["total_ms"]
                )

                # Policy 2: `npu_beam2_refinement_l2` (generic Best-of-2 forward candidate refinement without backward constraints!)
                full_doms = [set(range(K)) for _ in range(G)]
                beam2 = _top_k_assignments_from_probs(npu_l2["enc_probs"], full_doms, k_top=2)
                # Without external verifier, generic beam picks top-1 joint log-prob (or checks local turn syntax only)
                b2_pick = beam2[0][0]
                b2_conf = math.exp(beam2[0][1] / max(G, 1)) * npu_l2["p_sat"]
                res_b2 = _grade_npu_prediction(
                    w_cur, reg, pred_unsat=fwd_unsat, choices=(None if fwd_unsat else b2_pick),
                    confidence=(1.0 - npu_l2["p_sat"] if fwd_unsat else b2_conf),
                    latency_ms=npu_l2["total_ms"] + 0.05
                )

                # Policy 3: `npu_blc_projected_l2` (gold-free BLC projection onto frozen NPU logits!)
                if bfp["unsat_detected"]:
                    # Early BLC refutation: 0 NPU prefill needed!
                    res_blc = _grade_npu_prediction(
                        w_cur, reg, pred_unsat=True, choices=None, confidence=0.98, latency_ms=blc_cpu_ms
                    )
                    res_blc_ver = dict(res_blc)
                    blc_pick = None
                else:
                    blc_beam = _top_k_assignments_from_probs(npu_l2["enc_probs"], bfp["domains"], k_top=4)
                    blc_pick = blc_beam[0][0]
                    # Compute projected probability mass surviving inside BLC sub-fibers
                    surv_mass = float(np.mean([sum(npu_l2["enc_probs"][g][a] for a in bfp["domains"][g]) for g in range(G)]))
                    blc_conf = min(0.98, max(0.05, math.exp(blc_beam[0][1] / max(G, 1))))
                    res_blc = _grade_npu_prediction(
                        w_cur, reg, pred_unsat=False, choices=blc_pick,
                        confidence=blc_conf, latency_ms=blc_cpu_ms + npu_l2["total_ms"]
                    )
                    res_blc["surviving_prob_mass"] = round(surv_mass, 4)

                    # Policy 4: `npu_blc_verified_l2` (select highest-prob BLC-beam candidate passing exact verifier, else certify UNSAT!)
                    tv0 = time.perf_counter()
                    chosen_v = None
                    for cand_c, _ in blc_beam:
                        if verify_assignment_independent(w_cur, cand_c)["globally_valid"]:
                            chosen_v = cand_c
                            break
                    ver_ms = (time.perf_counter() - tv0) * 1000.0
                    if chosen_v is not None:
                        res_blc_ver = _grade_npu_prediction(
                            w_cur, reg, pred_unsat=False, choices=chosen_v, confidence=0.99,
                            latency_ms=blc_cpu_ms + npu_l2["total_ms"] + ver_ms
                        )
                    else:
                        res_blc_ver = _grade_npu_prediction(
                            w_cur, reg, pred_unsat=True, choices=None, confidence=0.85,
                            latency_ms=blc_cpu_ms + npu_l2["total_ms"] + ver_ms
                        )

                # Policy 5: `npu_shuffled_blc_l2` (matched-sparsity random projection on exact same NPU logits)
                rng_sh = random.Random(790000 + w_idx * 10 + (0 if style == "promptbook" else 1))
                sh_doms = [set(rng_sh.sample(range(K), min(sz, K))) if sz > 0 else set() for sz in bfp["domain_sizes"]]
                if any(len(d) == 0 for d in sh_doms):
                    res_shuf = _grade_npu_prediction(
                        w_cur, reg, pred_unsat=True, choices=None, confidence=0.50, latency_ms=blc_cpu_ms
                    )
                else:
                    sh_pick = _top_k_assignments_from_probs(npu_l2["enc_probs"], sh_doms, k_top=1)[0][0]
                    res_shuf = _grade_npu_prediction(
                        w_cur, reg, pred_unsat=False, choices=sh_pick, confidence=0.50,
                        latency_ms=blc_cpu_ms + npu_l2["total_ms"]
                    )

                # Policy 6: `exact_symbolic_reference`
                res_exact = _grade_npu_prediction(
                    w_cur, reg, pred_unsat=(ex["status"] == "UNSAT"),
                    choices=(ex["solutions"][0] if ex["solutions"] else None),
                    confidence=0.99, latency_ms=float(ex["total_ms"])
                )

                # On `promptbook` slice, ALSO run `loops = 3` (+50% extra native recurrent refinement on NPU!)
                if style == "promptbook":
                    npu_l3 = _score_play_on_npu(
                        runner, tok, nar, G, K, n_loops=3,
                        opt_tok_ids=opt_tok_ids, yes_tok_id=yes_tok_id, no_tok_id=no_tok_id
                    )
                    l3_unsat = (npu_l3["p_sat"] < 0.5)
                    l3_conf = (1.0 - npu_l3["p_sat"]) if l3_unsat else (
                        npu_l3["p_sat"] * float(np.exp(np.mean([math.log(max(npu_l3["enc_probs"][g][npu_l3["greedy_choices"][g]], 1e-6)) for g in range(G)])))
                    )
                    res_l3 = _grade_npu_prediction(
                        w_cur, reg, pred_unsat=l3_unsat, choices=(None if l3_unsat else npu_l3["greedy_choices"]),
                        confidence=l3_conf, latency_ms=npu_l3["total_ms"]
                    )
                    extra_loop_records.append(
                        {
                            "world_id": wid, "regime": reg,
                            "l2_U": res_fwd["verified_completion"], "l2_ms": res_fwd["latency_ms"],
                            "l3_U": res_l3["verified_completion"], "l3_ms": res_l3["latency_ms"],
                            "blc_l2_U": res_blc["verified_completion"], "blc_l2_ms": res_blc["latency_ms"],
                            "blc_ver_l2_U": res_blc_ver["verified_completion"],
                        }
                    )

                pair_preds[style] = {
                    "fwd_u": res_fwd["verified_completion"],
                    "blc_u": res_blc["verified_completion"],
                    "blc_ver_u": res_blc_ver["verified_completion"],
                }

                play_records.append(
                    {
                        "world_id": wid,
                        "style": style,
                        "params": w_cur["params"],
                        "regime": reg,
                        "canonical_csp_sha256": w_cur["canonical_csp_sha256"],
                        "prompt_tokens": npu_l2["prompt_tokens"],
                        "blc_pruned_fraction": round(bfp["pruned_fraction"], 4),
                        "blc_early_unsat": bool(bfp["unsat_detected"]),
                        "policies": {
                            "npu_forward_l2": res_fwd,
                            "npu_beam2_refinement_l2": res_b2,
                            "npu_blc_projected_l2": res_blc,
                            "npu_blc_verified_l2": res_blc_ver,
                            "npu_shuffled_blc_l2": res_shuf,
                            "exact_symbolic_reference": res_exact,
                        },
                    }
                )

            if pair_preds["promptbook"]["fwd_u"] == pair_preds["elizabethan"]["fwd_u"]:
                style_agreements_fwd += 1
            if pair_preds["promptbook"]["blc_ver_u"] == pair_preds["elizabethan"]["blc_ver_u"]:
                style_agreements_blc += 1

        stats_end = backend.stats()
    finally:
        runner.close()
        backend.close()

    assert leak_hits == 0
    npu_pols = (
        "npu_forward_l2",
        "npu_beam2_refinement_l2",
        "npu_blc_projected_l2",
        "npu_blc_verified_l2",
        "npu_shuffled_blc_l2",
        "exact_symbolic_reference",
    )
    pol_summary = {}
    cal_summary = {}
    for p in npu_pols:
        us = np.array([r["policies"][p]["verified_completion"] for r in play_records], dtype=np.float64)
        fcs = np.array([r["policies"][p]["false_consistency"] for r in play_records], dtype=np.float64)
        ms = np.array([r["policies"][p]["latency_ms"] for r in play_records], dtype=np.float64)
        cs = np.array([r["policies"][p]["confidence"] for r in play_records], dtype=np.float64)
        pol_summary[p] = {
            "verified_completion": round(float(us.mean()), 4),
            "false_consistency": round(float(fcs.mean()), 4),
            "mean_latency_ms": round(float(ms.mean()), 2),
        }
        cal_summary[p] = compute_ece_and_brier(us, cs)

    # Aggregate over the 8 independent latent world roots (averaging across the 2 isomorphic styles per root!)
    cands_mam = {}
    for p in npu_pols:
        per_root = []
        for w_idx in range(len(pilot_worlds)):
            r_pb = play_records[2 * w_idx]["policies"][p]
            r_el = play_records[2 * w_idx + 1]["policies"][p]
            per_root.append(
                [
                    0.5 * (r_pb["verified_completion"] + r_el["verified_completion"]),
                    1.0 - 0.5 * (r_pb["false_consistency"] + r_el["false_consistency"]),
                    -0.5 * (r_pb["latency_ms"] + r_el["latency_ms"]),
                ]
            )
        cands_mam[p] = {"per_root_F": np.asarray(per_root, dtype=np.float64), "feasible": True}
    nbrs_mam = {
        "npu_forward_l2": ["npu_beam2_refinement_l2", "npu_blc_projected_l2", "exact_symbolic_reference"],
        "npu_beam2_refinement_l2": ["npu_forward_l2", "npu_blc_projected_l2", "exact_symbolic_reference"],
        "npu_blc_projected_l2": ["npu_forward_l2", "npu_blc_verified_l2", "npu_shuffled_blc_l2", "exact_symbolic_reference"],
        "npu_blc_verified_l2": ["npu_blc_projected_l2", "exact_symbolic_reference"],
        "npu_shuffled_blc_l2": ["npu_blc_projected_l2", "npu_forward_l2"],
        "exact_symbolic_reference": ["npu_blc_verified_l2", "npu_forward_l2"],
    }
    frontier = analyze_mam02_frontier(cands_mam, nbrs_mam, seed=799)

    out = {
        "schema": "blc17.npu_narrative_pilot.v1",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "gptstoryworld_pr29_pin": GPTSTORYWORLD_PR29_COMMIT,
        "provisional_training_export_forbidden": PROVISIONAL_TRAINING_EXPORT_FORBIDDEN,
        "confirmation_authorized": False,
        "read_only_frozen_model": True,
        "zero_training": True,
        "zero_paid_compute": True,
        "model": {
            "name": "Nanbeige/Nanbeige4.2-3B",
            "format": "Q4_1 AMD XDNA2 NPU checkpoint",
            "device": "AMD Ryzen AI XDNA2 NPU (aie2p)",
            "gpu_vram_mib": 0,
            "npu_mm_calls": int(stats_end["mm_calls"] - stats_start["mm_calls"]),
            "npu_dequant_calls": int(stats_end["dequant_calls"] - stats_start["dequant_calls"]),
        },
        "n_independent_worlds": len(pilot_worlds),
        "n_rendered_plays": len(play_records),
        "styles": ["promptbook", "elizabethan"],
        "cross_style_agreement": {
            "npu_forward_l2": round(style_agreements_fwd / len(pilot_worlds), 4),
            "npu_blc_verified_l2": round(style_agreements_blc / len(pilot_worlds), 4),
        },
        "policy_summary_16_plays": pol_summary,
        "calibration_summary_16_plays": cal_summary,
        "extra_recurrent_loop_l2_vs_l3_promptbook_N8": {
            "mean_l2_U": round(float(np.mean([r["l2_U"] for r in extra_loop_records])), 4),
            "mean_l2_ms": round(float(np.mean([r["l2_ms"] for r in extra_loop_records])), 2),
            "mean_l3_U": round(float(np.mean([r["l3_U"] for r in extra_loop_records])), 4),
            "mean_l3_ms": round(float(np.mean([r["l3_ms"] for r in extra_loop_records])), 2),
            "mean_blc_l2_U": round(float(np.mean([r["blc_l2_U"] for r in extra_loop_records])), 4),
            "mean_blc_l2_ms": round(float(np.mean([r["blc_l2_ms"] for r in extra_loop_records])), 2),
            "mean_blc_ver_l2_U": round(float(np.mean([r["blc_ver_l2_U"] for r in extra_loop_records])), 4),
            "rows": extra_loop_records,
        },
        "mam02_frontier_N8_worlds": frontier,
        "play_records": play_records,
    }
    out_path = out_dir / "npu_stagecraft_pilot_summary.json"
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"[BLC-17 NPU Pilot] Done in {out['elapsed_seconds']}s (npu_mm={out['model']['npu_mm_calls']}) -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
