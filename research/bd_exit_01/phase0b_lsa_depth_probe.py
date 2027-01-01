#!/usr/bin/env python3
"""BD-EXIT-01 Phase 0b: LSA-Typed Loop-Depth Ladder & F5 Competence Qualification (dev split ONLY!).

Tests:
  1. LSA-typed loop-depth reduction (preserving the `P4 -> A4 -> B4 -> M4 -> C8` type contract)
     instead of naive stage-skipping truncation (`A4/B4 -> C8`):
       - Q1 ladder (6 online-causal loop-break depths):
           D0=24v: P4 A4^1 B4^1 M4^1 C8  (break A4 after 1, B4 after 1, M4 after 1; saves 20v)
           D1=28v: P4 A4^2 B4^1 M4^1 C8  (saves 16v)
           D2=32v: P4 A4^3 B4^1 M4^1 C8  (saves 12v)
           D3=36v: P4 A4^4 B4^1 M4^1 C8  (saves 8v)
           D4=40v: P4 A4^4 B4^2 M4^1 C8  (saves 4v)
           D5=44v: P4 A4^4 B4^2 M4^2 C8  (full Q1, saves 0v)
       - Q2 ladder (5 online-causal loop-break depths):
           D0=24v: P4 (A4^1 B4 M4)^1 C8             (saves 20v)
           D1=28v: P4 (A4^2 B4 M4)^1 C8             (saves 16v)
           D2=36v: P4 (A4^1 B4 M4)^2 C8             (saves 8v)
           D3=40v: P4 (A4^2 B4 M4) (A4^1 B4 M4) C8  (saves 4v)
           D4=44v: P4 (A4^2 B4 M4)^2 C8             (full Q2, saves 0v)
  2. Candidate competent F5 task designs (to replace the 50%-chance 2-branch 3-hop F5):
       - F5a: Clean single-target 3-hop chain (`Leaf -> Mid -> Root -> Status`) with 1 decoy root
       - F5b: KV Double-Overwrite / Reversal (`T=1 INIT -> T=3 OVERWRITE -> T=8 REINSTATE/HOLD`)
       - F5c: Lineage Conditional Inheritance (`Parent` + `Quorum/Rule` flag gating inversion!)
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from runner import TrainedGimmeBF16Runner  # noqa: E402
from tasks import FAMILIES, _ENTITY_POOLS, _format_prompt, _status_str, generate_bd_exit_cohorts  # noqa: E402

P4 = (0, 1, 2, 3)
A4 = (4, 5, 6, 7)
B4 = (8, 9, 10, 11)
M4 = (12, 13, 14, 15)
C8 = (16, 17, 18, 19, 20, 21, 22, 23)

Q1_LADDER: list[tuple[str, tuple[int, ...]]] = [
    ("D0_24v", P4 + A4 * 1 + B4 * 1 + M4 * 1 + C8),
    ("D1_28v", P4 + A4 * 2 + B4 * 1 + M4 * 1 + C8),
    ("D2_32v", P4 + A4 * 3 + B4 * 1 + M4 * 1 + C8),
    ("D3_36v", P4 + A4 * 4 + B4 * 1 + M4 * 1 + C8),
    ("D4_40v", P4 + A4 * 4 + B4 * 2 + M4 * 1 + C8),
    ("D5_44v", P4 + A4 * 4 + B4 * 2 + M4 * 2 + C8),
]

Q2_LADDER: list[tuple[str, tuple[int, ...]]] = [
    ("D0_24v", P4 + A4 * 1 + B4 + M4 + C8),
    ("D1_28v", P4 + A4 * 2 + B4 + M4 + C8),
    ("D2_36v", P4 + (A4 * 1 + B4 + M4) * 2 + C8),
    ("D3_40v", P4 + (A4 * 2 + B4 + M4) + (A4 * 1 + B4 + M4) + C8),
    ("D4_44v", P4 + (A4 * 2 + B4 + M4) * 2 + C8),
]


def _make_f5_candidates(n_roots: int = 8) -> dict[str, list[dict[str, Any]]]:
    pool = _ENTITY_POOLS["dev"]
    out: dict[str, list[dict[str, Any]]] = {"F5a_3hop_clean": [], "F5b_kv_double_flip": [], "F5c_lineage_gate": []}
    for i in range(n_roots):
        seed = 2027890001 + i
        rng = random.Random(seed)
        keys = rng.sample(pool["keys"], 6)
        nodes = rng.sample(pool["nodes"], 6)
        aud1, aud2 = rng.sample(pool["auditors"], 2)
        ref = rng.randint(100, 999)
        orig_act = (i % 2) == 0

        # F5a: Clean ordered 3-hop chain (Leaf -> Mid -> Root -> Status) + 1 decoy root
        for fam_k in ("F5a_3hop_clean", "F5b_kv_double_flip", "F5c_lineage_gate"):
            plays = {}
            for pk, is_orig in (("orig", True), ("cf", False)):
                gt = orig_act if is_orig else (not orig_act)
                if fam_k == "F5a_3hop_clean":
                    leaf, mid, r_act, r_void = nodes[0], nodes[1], nodes[2], nodes[3]
                    chosen_r = r_act if gt else r_void
                    recs = [
                        "Rule: Leaf copies Mid, and Mid copies its Root.",
                        f"Link 1: leaf {leaf} copies mid {mid}.",
                        f"Link 2: mid {mid} copies root {chosen_r}.",
                        f"Root table ({aud1}): root {r_act} = ACTIVE; root {r_void} = VOID.",
                        f"Note (ref #{ref}): unrelated node {nodes[4]} = {_status_str(not gt)}.",
                    ]
                    p = _format_prompt(
                        "Trace the 3-hop chain Leaf -> Mid -> Root to determine the leaf's status.",
                        recs,
                        f"What is the status of leaf '{leaf}'?",
                    )
                elif fam_k == "F5b_kv_double_flip":
                    # Double-reversal false convergence trap:
                    # T=1: key = S_0, T=3: key = not S_0 (distractor update!), T=7: FINAL verdict either reverts target OR distractor!
                    tk, dk = keys[0], keys[1]
                    s0 = orig_act       # T=1 initial
                    s1 = not orig_act   # T=3 intermediate overwrite (strong recency trap!)
                    # orig: T=7 reverts tk back to s0 (= orig_act); cf: T=7 reverts dk (so tk stays s1 = not orig_act!)
                    final_target = tk if is_orig else dk
                    assert gt == (s0 if final_target == tk else s1)
                    recs = [
                        "Rule: Apply updates strictly in timestamp order T=1 -> T=3 -> T=7 for matching keys only.",
                        f"T=1 ({aud1}): key={tk} set to {_status_str(s0)}.",
                        f"T=2 (ref #{ref}): key={dk} set to {_status_str(s1)}.",
                        f"T=3 ({aud2}): key={tk} OVERWRITTEN to {_status_str(s1)}.",
                        f"T=4 (ref #{ref+1}): key={keys[2]} set to {_status_str(s1)}.",
                        f"T=5 ({aud1}): mid-log summary confirms key={tk} was {_status_str(s1)} after T=3.",
                        f"T=7 FINAL ({aud2}): key={final_target} is REVERTED to {_status_str(s0)}.",
                    ]
                    p = _format_prompt(
                        "You are auditing a multi-revision key-value ledger with chronological overwrites.",
                        recs,
                        f"After T=7, what is the final status of key '{tk}'?",
                    )
                else:  # F5c_lineage_gate
                    # Lineage + global inversion rule (2-stage reasoning: first resolve parent, then check if inversion applies!)
                    child, p_act, p_void, sib = nodes[0], nodes[1], nodes[2], nodes[3]
                    # Inherited parent status is always s_base = not orig_act;
                    # orig activates an explicit INVERT order on child (flipping to orig_act);
                    # cf puts the INVERT order on sibling (leaving child at s_base)!
                    s_base = not orig_act
                    parent = p_act if s_base else p_void
                    inv_target = child if is_orig else sib
                    assert gt == ((not s_base) if inv_target == child else s_base)
                    recs = [
                        "Rule: First inherit the parent's status. Then, if an INVERT directive names that exact child, flip ACTIVE<->VOID.",
                        f"Parent registry ({aud1}): {p_act} is ACTIVE; {p_void} is VOID.",
                        f"Lineage: child {child} inherits from parent {parent}.",
                        f"Lineage: child {sib} inherits from parent {parent}.",
                        f"Directive ({aud2}): INVERT the inherited status of child {inv_target} ONLY.",
                    ]
                    p = _format_prompt(
                        "You are evaluating a lineage inheritance table with a conditional status-inversion rule.",
                        recs,
                        f"After inheritance and any matching INVERT directive, what is the status of child '{child}'?",
                    )
                plays[pk] = {"prompt": p, "gt_label": 1 if gt else 0}
            out[fam_k].append({"root_id": f"{fam_k}_{i:02d}", "family": fam_k, "plays": plays})
    return out


@torch.no_grad()
def eval_schedule(runner: TrainedGimmeBF16Runner, ids: torch.Tensor, order: tuple[int, ...], cand: tuple[int, int]) -> float:
    cos, sin = runner.rope(ids.shape[1])
    h = runner.embed(ids)
    for phys in order:
        h, _ = runner.run_physical_block(h, phys, cos, sin, return_prefix_cache=False)
    m, _, _ = runner.readout_candidate_margins(h[0, -1], cand)
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--q1-dir", type=Path, required=True)
    ap.add_argument("--q2-dir", type=Path, required=True)
    ap.add_argument("--tok-dir", type=Path, required=True)
    ap.add_argument("--roots-per-fam", type=int, default=6)
    args = ap.parse_args()

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(str(args.tok_dir), local_files_only=True)
    cand = (
        int(tok.encode(" ACTIVE", add_special_tokens=False)[0]),
        int(tok.encode(" VOID", add_special_tokens=False)[0]),
    )
    cohorts = generate_bd_exit_cohorts()
    f5_cands = _make_f5_candidates(args.roots_per_fam)

    # Evaluate existing F1..F4 + candidate F5a/F5b/F5c on dev
    fams_to_test: dict[str, list[dict[str, Any]]] = {}
    for fam in FAMILIES[:4]:
        fams_to_test[fam] = [r for r in cohorts["splits"]["dev"] if r["family"] == fam][:args.roots_per_fam]
    fams_to_test.update(f5_cands)

    res: dict[str, Any] = {"arms": {}}
    for arm_name, mdir, ladder in (
        ("30m_q1_ord", args.q1_dir, Q1_LADDER),
        ("30m_q2_ord", args.q2_dir, Q2_LADDER),
    ):
        t_a = time.perf_counter()
        runner = TrainedGimmeBF16Runner(arm_name, mdir, device="cuda")
        print(f"\n[Phase0b] === {arm_name} ({[n for n, _ in ladder]}) ===", flush=True)
        arm_out: dict[str, Any] = {"ladder": [n for n, _ in ladder], "by_family": {}}

        for fam, roots in fams_to_test.items():
            n_p = len(roots) * 2
            corr = [0] * len(ladder)
            fc = [0] * (len(ladder) - 1)
            both_full = 0

            for r in roots:
                pair_full = []
                for pk in ("orig", "cf"):
                    play = r["plays"][pk]
                    gt = int(play["gt_label"])
                    ids = tok(play["prompt"], return_tensors="pt", add_special_tokens=True)["input_ids"].to(runner.device)
                    # Share prefix computations across ladder depths (3x faster!)
                    cos, sin = runner.rope(ids.shape[1])
                    h_p4 = runner.embed(ids)
                    for phys in P4:
                        h_p4, _ = runner.run_physical_block(h_p4, phys, cos, sin, return_prefix_cache=False)

                    def _run_seq(h_in: torch.Tensor, seq: tuple[int, ...]) -> torch.Tensor:
                        hx = h_in
                        for ph in seq:
                            hx, _ = runner.run_physical_block(hx, ph, cos, sin, return_prefix_cache=False)
                        return hx

                    ok_list = []
                    if "q1" in arm_name:
                        h_a1 = _run_seq(h_p4, A4)
                        h_a2 = _run_seq(h_a1, A4)
                        h_a3 = _run_seq(h_a2, A4)
                        h_a4 = _run_seq(h_a3, A4)
                        h_a4_b1 = _run_seq(h_a4, B4)
                        h_a4_b2 = _run_seq(h_a4_b1, B4)
                        h_a4_b2_m1 = _run_seq(h_a4_b2, M4)
                        final_states = [
                            _run_seq(h_a1, B4 + M4 + C8),         # D0_24v
                            _run_seq(h_a2, B4 + M4 + C8),         # D1_28v
                            _run_seq(h_a3, B4 + M4 + C8),         # D2_32v
                            _run_seq(h_a4_b1, M4 + C8),           # D3_36v
                            _run_seq(h_a4_b2_m1, C8),             # D4_40v
                            _run_seq(h_a4_b2_m1, M4 + C8),        # D5_44v
                        ]
                    else:
                        h_a1 = _run_seq(h_p4, A4)
                        h_c1_short = _run_seq(h_a1, B4 + M4)
                        h_a2 = _run_seq(h_a1, A4)
                        h_c1_full = _run_seq(h_a2, B4 + M4)
                        h_c1_full_a1 = _run_seq(h_c1_full, A4)
                        final_states = [
                            _run_seq(h_c1_short, C8),                         # D0_24v
                            _run_seq(h_c1_full, C8),                          # D1_28v
                            _run_seq(h_c1_short, A4 + B4 + M4 + C8),          # D2_36v
                            _run_seq(h_c1_full_a1, B4 + M4 + C8),             # D3_40v
                            _run_seq(h_c1_full_a1, A4 + B4 + M4 + C8),        # D4_44v
                        ]

                    for d_i, hf in enumerate(final_states):
                        m, _, _ = runner.readout_candidate_margins(hf[0, -1], cand)
                        ok = int((m > 0.0) == bool(gt))
                        ok_list.append(ok)
                        corr[d_i] += ok
                    pair_full.append(ok_list[-1])
                    for d_i in range(len(ladder) - 1):
                        if ok_list[-1] == 1 and ok_list[d_i] == 0:
                            fc[d_i] += 1
                both_full += int(pair_full[0] == 1 and pair_full[1] == 1)

            accs = [round(c / n_p, 4) for c in corr]
            arm_out["by_family"][fam] = {
                "n_plays": n_p,
                "acc_by_depth": accs,
                "full_both_correct": round(both_full / len(roots), 4),
                "early_wrong_full_right": fc,
            }
            print(
                f"  {fam:30s} | acc={[round(a*100,0) for a in accs]} | both_full={both_full/len(roots)*100:5.1f}% | fc={fc}",
                flush=True,
            )

        arm_out["elapsed_s"] = round(time.perf_counter() - t_a, 2)
        res["arms"][arm_name] = arm_out
        del runner
        torch.cuda.empty_cache()

    res["total_elapsed_s"] = round(time.perf_counter() - t0, 2)
    out_p = HERE / "receipts" / "phase0b_lsa_depth_probe.json"
    out_p.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"\n[Phase0b] DONE in {res['total_elapsed_s']}s -> {out_p.name}", flush=True)


if __name__ == "__main__":
    main()
