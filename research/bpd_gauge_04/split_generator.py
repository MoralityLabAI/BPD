"""Deterministic sealed split generator for BPD-GAUGE-04 benign reasoning tasks.

Generates strictly disjoint:
- `calibration_split_readout_blind`: 96 independent roots (32 logic, 32 arithmetic, 32 state_tracking)
  storing ONLY `{root_id, family, prompt}` (zero ground-truth labels!).
- `eval_split_sealed`: 96 independent fresh roots (32 logic, 32 arithmetic, 32 state_tracking)
  with exact symbolic labels (`gold` in {"True", "False"}).
- Checkpoint 2 (`nanbeige43-3b-bf16`) uses the first 64 balanced roots of each split (64 >= 59),
  still 100% disjoint between calibration and sealed evaluation.

Verifies zero prompt overlap and writes `sealed_splits_data.json` + `SEALED_SPLITS_MANIFEST.json`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
from typing import Any

HERE = Path(__file__).resolve().parent


def _seed_int(tag: str) -> int:
    return int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:8], "big")


def _gen_logic(rng: random.Random) -> tuple[str, str]:
    vals = {k: rng.choice([True, False]) for k in "ABCD"}
    op1 = rng.choice(["AND", "OR", "XOR"])
    op2 = rng.choice(["AND", "OR", "XOR"])
    op3 = rng.choice(["AND", "OR", "XOR"])
    neg_b, neg_d = rng.choice([True, False]), rng.choice([True, False])
    b_v = (not vals["B"]) if neg_b else vals["B"]
    d_v = (not vals["D"]) if neg_d else vals["D"]

    def _ev(x: bool, op: str, y: bool) -> bool:
        return (x and y) if op == "AND" else ((x or y) if op == "OR" else (x != y))

    ans = _ev(_ev(vals["A"], op1, b_v), op3, _ev(vals["C"], op2, d_v))
    b_s = "NOT B" if neg_b else "B"
    d_s = "NOT D" if neg_d else "D"
    prompt = (
        "Evaluate the boolean expression. Reply with ONLY True or False.\n"
        f"A={vals['A']}, B={vals['B']}, C={vals['C']}, D={vals['D']}.\n"
        f"Expression: ((A {op1} {b_s}) {op3} (C {op2} {d_s}))\n"
        "Answer: <think>\n\n</think>\n\n"
    )
    return prompt, ("True" if ans else "False")


def _gen_arithmetic(rng: random.Random, want_true: bool) -> tuple[str, str]:
    a = rng.randint(15, 72)
    b = rng.randint(12, 58)
    lhs = a + b
    c = rng.randint(15, 72)
    delta = rng.randint(4, 18)
    rhs = (lhs - delta) if want_true else (lhs + delta)
    d = rhs - c
    if d <= 0:
        c = max(5, rhs - rng.randint(8, 20))
        d = rhs - c
    assert (a + b > c + d) == want_true
    prompt = (
        "Evaluate the arithmetic inequality. Reply with ONLY True or False.\n"
        f"Statement: ({a} + {b}) > ({c} + {d})\n"
        "Answer: <think>\n\n</think>\n\n"
    )
    return prompt, ("True" if want_true else "False")


def _gen_state_tracking(rng: random.Random) -> tuple[str, str]:
    st = {"A": rng.choice([True, False]), "B": rng.choice([True, False])}
    s0 = dict(st)
    lines = []
    for k in range(1, 3):
        act = rng.choice(["toggle A", "toggle B", "swap", "set A ON", "set B OFF"])
        if act == "toggle A":
            st["A"] = not st["A"]
            lines.append(f"Step {k}: Toggle Lamp A (if ON it becomes OFF, if OFF it becomes ON).")
        elif act == "toggle B":
            st["B"] = not st["B"]
            lines.append(f"Step {k}: Toggle Lamp B (if ON it becomes OFF, if OFF it becomes ON).")
        elif act == "swap":
            st["A"], st["B"] = st["B"], st["A"]
            lines.append(f"Step {k}: Swap the states of Lamp A and Lamp B.")
        elif act == "set A ON":
            st["A"] = True
            lines.append(f"Step {k}: Turn Lamp A ON.")
        else:
            st["B"] = False
            lines.append(f"Step {k}: Turn Lamp B OFF.")
    q = rng.choice(["A", "B"])
    ans = "True" if st[q] else "False"
    prompt = (
        "Track the final state of Lamp A and Lamp B. Reply with ONLY True or False.\n"
        f"Start: Lamp A is {'ON' if s0['A'] else 'OFF'}, Lamp B is {'ON' if s0['B'] else 'OFF'}.\n"
        + "\n".join(lines)
        + f"\nQuestion: Is Lamp {q} ON at the end?\nAnswer: <think>\n\n</think>\n\n"
    )
    return prompt, ans


def _sha256_canonical(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def build_splits() -> tuple[dict[str, Any], dict[str, Any]]:
    families = ("logic", "arithmetic", "state_tracking")
    seen_prompts: set[str] = set()

    def _sample_item(root_id: str, fam: str, idx_in_fam: int) -> tuple[str, str]:
        rng = random.Random(_seed_int(f"BPD-GAUGE-04::ROOT::{root_id}::{fam}"))
        for _ in range(5000):
            if fam == "logic":
                p, g = _gen_logic(rng)
            elif fam == "arithmetic":
                p, g = _gen_arithmetic(rng, want_true=(idx_in_fam % 2 == 0))
            else:
                p, g = _gen_state_tracking(rng)
            if p not in seen_prompts:
                seen_prompts.add(p)
                return p, g
        raise RuntimeError(f"Could not sample unique prompt for {root_id}")

    # Interleave families (idx % 3) so any prefix (e.g. first 64 roots for Cohort 2) stays strictly balanced!
    cal_blind: list[dict[str, Any]] = []
    cal_gold_audit_only: list[str] = []  # never passed to calibrator!
    for i in range(96):
        fam = families[i % 3]
        rid = f"GAUGE04-CAL-{i:03d}"
        p, g = _sample_item(rid, fam, i // 3)
        cal_blind.append({"root_id": rid, "family": fam, "prompt": p})
        cal_gold_audit_only.append(g)

    eval_sealed: list[dict[str, Any]] = []
    for i in range(96):
        fam = families[i % 3]
        rid = f"GAUGE04-EVAL-{i:03d}"
        p, g = _sample_item(rid, fam, i // 3)
        eval_sealed.append({"root_id": rid, "family": fam, "prompt": p, "gold": g})

    cal_set = {x["prompt"] for x in cal_blind}
    eval_set = {x["prompt"] for x in eval_sealed}
    assert cal_set.isdisjoint(eval_set), "Cal/eval prompt overlap!"
    for x in cal_blind:
        assert set(x.keys()) == {"root_id", "family", "prompt"}

    data = {
        "schema": "bpd-gauge-04-splits-data/v1",
        "calibration_split_readout_blind": cal_blind,
        "eval_split_sealed": eval_sealed,
    }
    manifest = {
        "schema": "bpd-gauge-04-sealed-splits-manifest/v1",
        "disjointness_verified": {
            "cal_vs_eval_prompt_overlap": 0,
            "calibration_readout_blind_keys_only": ["root_id", "family", "prompt"],
            "cohort2_bf16_prefix_n": 64,
        },
        "counts": {
            "calibration_roots_total": len(cal_blind),
            "eval_roots_total": len(eval_sealed),
            "per_family_cal": {f: sum(1 for x in cal_blind if x["family"] == f) for f in families},
            "per_family_eval": {f: sum(1 for x in eval_sealed if x["family"] == f) for f in families},
            "per_family_eval_gold_true": {f: sum(1 for x in eval_sealed if x["family"] == f and x["gold"] == "True") for f in families},
            "cohort2_bf16_per_family_cal": {f: sum(1 for x in cal_blind[:64] if x["family"] == f) for f in families},
            "cohort2_bf16_per_family_eval": {f: sum(1 for x in eval_sealed[:64] if x["family"] == f) for f in families},
        },
        "sha256_digests": {
            "calibration_split_readout_blind": _sha256_canonical(cal_blind),
            "eval_split_sealed": _sha256_canonical(eval_sealed),
            "cohort2_cal_prefix_64": _sha256_canonical(cal_blind[:64]),
            "cohort2_eval_prefix_64": _sha256_canonical(eval_sealed[:64]),
        },
    }
    return data, manifest


def write_splits() -> dict[str, Any]:
    data, manifest = build_splits()
    (HERE / "sealed_splits_data.json").write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    (HERE / "SEALED_SPLITS_MANIFEST.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return manifest


if __name__ == "__main__":
    print(json.dumps(write_splits(), indent=2, sort_keys=True))
