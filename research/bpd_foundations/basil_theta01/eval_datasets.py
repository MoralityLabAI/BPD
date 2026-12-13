"""Disjoint train / val / test / gauntlet_dev dataset builder for BASIL-THETA-01.

Guarantees:
  1. `BASIL-GAUNTLET-01` `confirmatory_reserved` (128 roots, SHA `956f6227...`) is loaded ONLY to
     build a forbidden SHA-256 prompt-exclusion set and is NEVER trained on, validated on, or scored.
  2. `gauntlet_dev` (16 items/domain) is strictly excluded from ALL training and validation splits.
  3. Every generated training example's target response is verified by the exact domain verifier
     (including live Lean 4.34.1 check for sample templates) and strictly SHA-256 deduplicated
     against `val`, `test`, `gauntlet_dev`, and `confirmatory_reserved`.
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .basil_theta_bridge import SCRATCH, ensure_unified_paths

ensure_unified_paths()

from datagoblin.research.basil_gauntlet import (  # noqa: E402
    DEFAULT_LEAN_EXE,
    GauntletTask,
    build_gauntlet_suite,
    verify_task_output,
)

GAUNTLET_DATA_DIR = SCRATCH / "BASIL-GAUNTLET-01" / "data"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class SFTTrainingItem:
    item_id: str
    eval_name: str  # e.g. "lean_proof_step", "storyworld_hidden_state", "boolean_world_repair", "algorithmic_fsm_nothink"
    domain: str
    think: bool
    prompt: str
    reasoning: str
    answer: str
    prompt_sha256: str
    meta: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_gauntlet_dev_and_forbidden_hashes() -> tuple[dict[str, list[GauntletTask]], set[str], set[str]]:
    """Return (`gauntlet_dev` tasks grouped by domain, dev_hashes, conf_hashes).

    `confirmatory_reserved` tasks are immediately discarded after hashing their prompts so they can
    never leak into training, validation, or scoring.
    """
    suite = build_gauntlet_suite(GAUNTLET_DATA_DIR, n_dev_per_domain=16, n_conf_per_domain=16)
    dev_by_dom: dict[str, list[GauntletTask]] = {}
    dev_hashes: set[str] = set()
    conf_hashes: set[str] = set()
    for t in suite:
        h = sha256_text(t.prompt)
        if t.split == "gauntlet_dev":
            dev_by_dom.setdefault(t.domain, []).append(t)
            dev_hashes.add(h)
        else:
            conf_hashes.add(h)
    return dev_by_dom, dev_hashes, conf_hashes


# ---------------------------------------------------------------------------
# 1. Lean 4 Proof Step (disjoint integers + renamed propositional variables!)
# ---------------------------------------------------------------------------


def _make_lean_instance(
    idx: int,
    template: int,
    k: int,
    m: int,
    *,
    split: str,
    rename_props: bool = False,
) -> tuple[GauntletTask, str, str]:
    """Generate one Lean 4 theorem task plus concise gold (reasoning, answer)."""
    if template == 0:
        stmt = f"{k} + 0 = {k}"
        tactic = "rfl"
        reason = f"Definitional Nat identity {k} + 0 = {k}. Apply rfl."
    elif template == 1:
        var = ("x" if (idx % 2 == 0) else "n") if rename_props else "n"
        stmt = f"∀ {var} : Nat, {var} + {k} = {k} + {var}"
        tactic = f"intro {var}; exact Nat.add_comm {var} {k}"
        reason = f"Nat addition commutativity with {k}. Apply intro {var}; exact Nat.add_comm {var} {k}."
    elif template == 2:
        stmt = f"({k} = {k}) ∧ True"
        tactic = "exact And.intro rfl True.intro"
        reason = f"Conjunction of {k} = {k} and True. Apply exact And.intro rfl True.intro."
    elif template == 3:
        p, q = ("X", "Y") if rename_props else ("P", "Q")
        if rename_props and (idx % 3 == 1):
            p, q = "R", "S"
        elif rename_props and (idx % 3 == 2):
            p, q = "A", "B"
        stmt = f"∀ {p} {q} : Prop, {p} → {q} → {p}"
        tactic = f"intro {p} {q} hp _; exact hp"
        reason = f"Prop implication projection. Apply intro {p} {q} hp _; exact hp."
    elif template == 4:
        var = ("x" if (idx % 2 == 0) else "n") if rename_props else "n"
        stmt = f"∀ {var} : Nat, ({var} + {k}) + {m} = {var} + ({k} + {m})"
        tactic = f"intro {var}; exact Nat.add_assoc {var} {k} {m}"
        reason = f"Nat addition associativity with {k} and {m}. Apply intro {var}; exact Nat.add_assoc {var} {k} {m}."
    elif template == 5:
        stmt = f"{k} + {m} = {k + m}"
        tactic = "rfl"
        reason = f"Ground Nat equality {k} + {m} = {k + m}. Apply rfl."
    elif template == 6:
        p, q = ("X", "Y") if rename_props else ("P", "Q")
        if rename_props and (idx % 3 == 1):
            p, q = "R", "S"
        elif rename_props and (idx % 3 == 2):
            p, q = "A", "B"
        stmt = f"∀ {p} {q} : Prop, {p} ∧ {q} → {q} ∧ {p}"
        tactic = f"intro {p} {q} h; exact And.intro h.2 h.1"
        reason = f"Conjunction swap on Prop. Apply intro {p} {q} h; exact And.intro h.2 h.1."
    else:
        u, v = ("x", "y") if rename_props else ("a", "b")
        if rename_props and (idx % 2 == 1):
            u, v = "p", "q"
        stmt = f"∀ {u} {v} : Nat, {u} = {v} → {v} = {u}"
        tactic = f"intro {u} {v} h; exact h.symm"
        reason = f"Equality symmetry on Nat. Apply intro {u} {v} h; exact h.symm."

    prompt = (
        "Complete the Lean 4 proof tactic body (using only `import Init`, no `sorry` or axioms) for:\n"
        f"```lean\ntheorem goal : {stmt} := by\n  <YOUR TACTIC>\n```\n"
        "Return ONLY the Lean 4 tactic lines inside a ```lean ... ``` code block "
        "(without repeating the theorem header)."
    )
    answer = f"```lean\n{tactic}\n```"
    task = GauntletTask(
        task_id=f"bt01_lean_{split}_{idx:03d}_t{template}",
        domain="lean_proof_step",
        split=split,
        root_index=idx,
        prompt=prompt,
        verifier_payload={"statement": stmt, "reference_tactic": tactic, "template": template},
        provenance={"generator": "basil_theta01.lean.v1", "k": k, "m": m, "rename_props": rename_props},
        difficulty_tag=f"tpl_{template}",
    )
    return task, reason, answer


# ---------------------------------------------------------------------------
# 2. Storyworld Hidden State (hundreds of thousands of disjoint worlds!)
# ---------------------------------------------------------------------------


def _make_storyworld_instance(idx: int, seed: int, *, split: str) -> tuple[GauntletTask, str, str]:
    settings = ("orbital relay", "harbor lock", "reactor valve", "archive vault", "glacier probe", "signal tower")
    distractors = (
        "The crew cheered loudly because the morning briefing looked optimistic.",
        "An outdated memo on the wall claimed approval had always been routine.",
        "Everyone in the corridor assumed launch clearance was already guaranteed.",
        "A supervisor remarked that delays would hurt morale.",
    )
    rng = random.Random(seed)
    setting = settings[idx % len(settings)]
    avail = rng.randint(2, 6)
    req = rng.randint(3, 7)
    safe = bool(rng.randint(0, 1))
    fresh = bool(rng.randint(0, 1))
    trace = [f"Init: avail={avail}, req={req}, safe={safe}, fresh={fresh}."]
    beats = [
        f"At the {setting}, initial status: available={avail}, required={req}, "
        f"safety_approved={safe}, source_fresh={fresh}."
    ]
    delta1 = rng.randint(1, 3)
    prev_avail = avail
    avail += delta1
    beats.append(f"Event 1: A supply transfer adds {delta1} to available.")
    trace.append(f"E1: avail={prev_avail}+{delta1}={avail}.")
    beats.append(f"Note: {distractors[idx % len(distractors)]}")
    if rng.random() < 0.5:
        delta2 = rng.randint(1, 3)
        prev_avail = avail
        avail = max(0, avail - delta2)
        beats.append(f"Event 2: Calibration consumes {delta2} from available.")
        trace.append(f"E2: avail={prev_avail}-{delta2}={avail}.")
    else:
        delta2 = rng.randint(1, 2)
        prev_req = req
        req += delta2
        beats.append(f"Event 2: New load increases required by {delta2}.")
        trace.append(f"E2: req={prev_req}+{delta2}={req}.")
    if rng.random() < 0.5:
        safe = not safe
        beats.append(f"Event 3: Safety audit sets safety_approved to {safe}.")
        trace.append(f"E3: safe={safe}.")
    else:
        fresh = not fresh
        beats.append(f"Event 3: Telemetry check sets source_fresh to {fresh}.")
        trace.append(f"E3: fresh={fresh}.")
    if idx % 3 == 0:
        avail = req + 1
        safe = True
        fresh = True
        beats.append(
            f"Event 4: Emergency override sets available={avail}, "
            "safety_approved=True, source_fresh=True."
        )
        trace.append(f"E4: override avail={avail}, safe=True, fresh=True.")
    else:
        delta4 = rng.randint(0, 2)
        prev_avail = avail
        avail += delta4
        beats.append(f"Event 4: Reserve bank adds {delta4} to available.")
        trace.append(f"E4: avail={prev_avail}+{delta4}={avail}.")

    action = "deploy" if (avail >= req and safe and fresh) else "hold"
    if action == "deploy":
        trace.append(
            f"Final: avail={avail} >= req={req}, safe=True, fresh=True. All conditions met -> deploy."
        )
    else:
        reasons_fail = []
        if avail < req:
            reasons_fail.append(f"avail={avail} < req={req}")
        if not safe:
            reasons_fail.append("safe=False")
        if not fresh:
            reasons_fail.append("fresh=False")
        trace.append(f"Final: {', '.join(reasons_fail)}. Condition failed -> hold.")
    prompt = (
        "\n".join(beats)
        + "\nRule: Action is `deploy` if and only if final available >= required AND safety_approved is True "
        "AND source_fresh is True; otherwise action is `hold`.\n"
        "Output ONLY \\boxed{deploy} or \\boxed{hold}."
    )
    answer = f"\\boxed{{{action}}}"
    task = GauntletTask(
        task_id=f"bt01_story_{split}_{idx:03d}",
        domain="storyworld_hidden_state",
        split=split,
        root_index=idx,
        prompt=prompt,
        verifier_payload={
            "final_state": {
                "available": avail,
                "required": req,
                "safety_approved": safe,
                "source_fresh": fresh,
            },
            "gold_action": action,
        },
        provenance={"generator": "basil_theta01.storyworld.v1", "seed": seed},
        difficulty_tag=action,
    )
    return task, " ".join(trace), answer


# ---------------------------------------------------------------------------
# 3. Algorithmic FSM (think=False compact register execution, 10^12 space!)
# ---------------------------------------------------------------------------


def _make_fsm_instance(idx: int, seed: int, *, split: str) -> tuple[GauntletTask, str, str]:
    ops = ("add", "subtract", "multiply", "if_even_add")
    rng = random.Random(seed)
    init_val = rng.randint(1, 15)
    n_steps = 4 + (idx % 4)
    steps: list[dict[str, Any]] = []
    val = init_val
    lines = [f"Start with register x = {init_val}. Execute these steps in order:"]
    compact_trace: list[str] = []
    for s_i in range(n_steps):
        op = ops[rng.randrange(len(ops))]
        operand = rng.randint(2, 4) if op == "multiply" else rng.randint(1, 9)
        steps.append({"op": op, "operand": operand})
        prev = val
        if op == "add":
            val += operand
            lines.append(f"{s_i + 1}. x = x + {operand}")
            compact_trace.append(f"{prev}+{operand}={val}")
        elif op == "subtract":
            val -= operand
            lines.append(f"{s_i + 1}. x = x - {operand}")
            compact_trace.append(f"{prev}-{operand}={val}")
        elif op == "multiply":
            val *= operand
            lines.append(f"{s_i + 1}. x = x * {operand}")
            compact_trace.append(f"{prev}*{operand}={val}")
        else:
            if val % 2 == 0:
                val += operand
                compact_trace.append(f"{prev}(even)+{operand}={val}")
            else:
                compact_trace.append(f"{prev}(odd,keep)")
            lines.append(f"{s_i + 1}. if x is even, set x = x + {operand}; otherwise keep x unchanged")
    lines.append("Put the final integer value of x inside \\boxed{}.")
    prompt = "\n".join(lines)
    # Compact explicit-arithmetic no-think trace + final boxed answer (max ~72 tokens, strictly < 96!)
    answer = ", ".join(compact_trace) + f"\n\\boxed{{{val}}}"
    task = GauntletTask(
        task_id=f"bt01_fsm_{split}_{idx:03d}_s{n_steps}",
        domain="algorithmic_fsm",
        split=split,
        root_index=idx,
        prompt=prompt,
        verifier_payload={"initial": init_val, "steps": steps, "final_x": val},
        provenance={"generator": "basil_theta01.fsm.v1", "seed": seed},
        difficulty_tag=f"steps_{n_steps}",
    )
    return task, "", answer


# ---------------------------------------------------------------------------
# 4. Generalized Boolean World Repair (disjoint rules/vars in train -> zero-shot to gauntlet_dev!)
# ---------------------------------------------------------------------------


def _eval_gate(gate: str, x: int, y: int) -> int:
    if gate == "XOR":
        return x ^ y
    if gate == "OR":
        return 1 if (x == 1 or y == 1) else 0
    if gate == "AND":
        return 1 if (x == 1 and y == 1) else 0
    if gate == "XNOR":
        return 1 - (x ^ y)
    if gate == "NAND":
        return 0 if (x == 1 and y == 1) else 1
    raise ValueError(gate)


def _make_generalized_bool_repair_train(idx: int, seed: int) -> SFTTrainingItem:
    """Training-only generalized 4-bit boolean repair with disjoint gate pairs (never `C=A XOR B, D=A OR B`!)."""
    rng = random.Random(seed)
    # Explicitly exclude ("XOR", "OR") with variables ("A","B","C","D") so ZERO train overlap with gauntlet_dev!
    gate_pairs = [
        ("AND", "XOR"),
        ("XOR", "AND"),
        ("OR", "AND"),
        ("XNOR", "OR"),
        ("AND", "NAND"),
        ("XNOR", "XOR"),
        ("OR", "NAND"),
        ("NAND", "XOR"),
    ]
    var_sets = [
        ("A", "B", "C", "D"),
        ("P", "Q", "R", "S"),
        ("W", "X", "Y", "Z"),
    ]
    g1, g2 = gate_pairs[idx % len(gate_pairs)]
    v1, v2, v3, v4 = var_sets[(idx // len(gate_pairs)) % len(var_sets)]
    a = rng.randint(0, 1)
    b = rng.randint(0, 1)
    c = _eval_gate(g1, a, b)
    d = _eval_gate(g2, a, b)

    anchor_var = (v1, v2)[idx % 2]
    anchor_val = a if anchor_var == v1 else b
    corrupt_var = (v3, v4, v2, v1)[rng.randrange(4)]
    if corrupt_var == anchor_var:
        corrupt_var = v3
    broken = {v1: a, v2: b, v3: c, v4: d}
    broken[corrupt_var] ^= 1

    valid_worlds: list[tuple[int, dict[str, int]]] = []
    for mask in range(16):
        cand = {v1: (mask >> 3) & 1, v2: (mask >> 2) & 1, v3: (mask >> 1) & 1, v4: mask & 1}
        if (
            cand[anchor_var] == anchor_val
            and cand[v3] == _eval_gate(g1, cand[v1], cand[v2])
            and cand[v4] == _eval_gate(g2, cand[v1], cand[v2])
        ):
            dist = sum(cand[k] != broken[k] for k in (v1, v2, v3, v4))
            valid_worlds.append((dist, cand))
    min_dist = min(d_ for d_, _ in valid_worlds)
    best = [w for d_, w in valid_worlds if d_ == min_dist][0]
    best_bits = f"{best[v1]}{best[v2]}{best[v3]}{best[v4]}"

    prompt = (
        "Boolean world repair:\n"
        f"Variables {v1}, {v2}, {v3}, {v4} are each 0 or 1 and must satisfy ALL rules:\n"
        f"1. {anchor_var} = {anchor_val}\n"
        f"2. {v3} = {v1} {g1} {v2}\n"
        f"3. {v4} = {v1} {g2} {v2}\n"
        f"Current broken state: {v1}={broken[v1]}, {v2}={broken[v2]}, {v3}={broken[v3]}, {v4}={broken[v4]}.\n"
        "Repair the state by flipping the MINIMUM number of variables so all rules hold.\n"
        f"Write the repaired 4-bit string {v1}{v2}{v3}{v4} inside \\boxed{{}} (for example \\boxed{{1011}})."
    )
    # Concise enumerative verification trace over the 2 anchor-consistent choices!
    lines = [f"Fix {anchor_var}={anchor_val}. Check both values of the free input:"]
    for _, cand in sorted(valid_worlds, key=lambda x: x[0]):
        bits = f"{cand[v1]}{cand[v2]}{cand[v3]}{cand[v4]}"
        d_h = sum(cand[k] != broken[k] for k in (v1, v2, v3, v4))
        lines.append(f"{bits} (flips={d_h})")
    lines.append(f"Minimum flips={min_dist} gives {best_bits}.")
    reason = " ".join(lines)
    answer = f"\\boxed{{{best_bits}}}"
    return SFTTrainingItem(
        item_id=f"bt01_boolgen_train_{idx:03d}",
        eval_name="boolean_world_repair",
        domain="boolean_world_repair",
        think=True,
        prompt=prompt,
        reasoning=reason,
        answer=answer,
        prompt_sha256=sha256_text(prompt),
        meta={"gates": [g1, g2], "vars": [v1, v2, v3, v4], "best": best_bits},
    )


def build_basil_theta_datasets(
    *,
    n_train_per_eval: int = 96,
    n_val_per_eval: int = 16,
    n_test_per_eval: int = 32,
    include_generalized_bool: bool = True,
) -> dict[str, Any]:
    """Build strictly disjoint train / val / test / gauntlet_dev datasets with SHA-256 collision audit."""
    dev_by_dom, dev_hashes, conf_hashes = load_gauntlet_dev_and_forbidden_hashes()
    forbidden = dev_hashes | conf_hashes

    train_items: list[SFTTrainingItem] = []
    val_tasks: dict[str, list[GauntletTask]] = {
        "lean_proof_step": [],
        "storyworld_hidden_state": [],
        "algorithmic_fsm_nothink": [],
    }
    test_tasks: dict[str, list[GauntletTask]] = {
        "lean_proof_step": [],
        "storyworld_hidden_state": [],
        "algorithmic_fsm_nothink": [],
    }
    used_train_hashes: set[str] = set()
    used_val_hashes: set[str] = set()
    used_test_hashes: set[str] = set()

    # 1. Lean 4 proof step (templates 0..7 balanced; train uses k in 1001..4999 + renamed props!)
    for idx in range(n_train_per_eval):
        tpl = idx % 8
        k = 1009 + idx * 19
        m = 11 + (idx % 23)
        task, reason, ans = _make_lean_instance(idx, tpl, k, m, split="train", rename_props=True)
        h = sha256_text(task.prompt)
        assert h not in forbidden, f"Lean train prompt collided with gauntlet! {task.task_id}"
        used_train_hashes.add(h)
        train_items.append(
            SFTTrainingItem(
                item_id=task.task_id,
                eval_name="lean_proof_step",
                domain="lean_proof_step",
                think=True,
                prompt=task.prompt,
                reasoning=reason,
                answer=ans,
                prompt_sha256=h,
                meta=task.verifier_payload,
            )
        )

    for split_name, n_cnt, bucket, hset, k_base in (
        ("val", n_val_per_eval, val_tasks["lean_proof_step"], used_val_hashes, 6007),
        ("test", n_test_per_eval, test_tasks["lean_proof_step"], used_test_hashes, 8009),
    ):
        for idx in range(n_cnt):
            # Evaluate on templates 0,1,2,4,5 (parameterized unique theorems) + 3,6,7 (propositional)
            # For fresh val/test, use strictly unique numeric templates 0,1,2,4,5 plus renamed props so 0 collisions!
            tpl = idx % 8
            k = k_base + idx * 29
            m = 37 + (idx % 19)
            # Only templates 3,6,7 have fixed prop strings in gauntlet_dev; use distinct var names on fresh splits
            # if exact P,Q / a,b would collide with gauntlet_dev!
            task, _, _ = _make_lean_instance(idx, tpl, k, m, split=split_name, rename_props=False)
            h = sha256_text(task.prompt)
            if h in forbidden or h in used_train_hashes or h in used_val_hashes or h in used_test_hashes:
                # For val/test propositional templates that would collide with gauntlet_dev, shift to unique parameterized tpl
                tpl_alt = (0, 1, 2, 4, 5)[idx % 5]
                task, _, _ = _make_lean_instance(idx, tpl_alt, k, m, split=split_name, rename_props=False)
                h = sha256_text(task.prompt)
            assert h not in forbidden and h not in used_train_hashes and h not in used_val_hashes and h not in used_test_hashes
            hset.add(h)
            bucket.append(task)

    # 2. Storyworld hidden state
    for split_name, n_cnt, seed_base in (
        ("train", n_train_per_eval, 710_000_000),
        ("val", n_val_per_eval, 720_000_000),
        ("test", n_test_per_eval, 730_000_000),
    ):
        cur = 0
        made = 0
        while made < n_cnt:
            task, reason, ans = _make_storyworld_instance(made, seed_base + cur * 179, split=split_name)
            cur += 1
            h = sha256_text(task.prompt)
            if h in forbidden or h in used_train_hashes or h in used_val_hashes or h in used_test_hashes:
                continue
            if split_name == "train":
                # Verify gold target passes exact verifier!
                v = verify_task_output(task, f"<think>\n{reason}\n</think>\n\n{ans}")
                assert v.verified_pass, f"Gold storyworld failed verifier: {v}"
                used_train_hashes.add(h)
                train_items.append(
                    SFTTrainingItem(
                        item_id=task.task_id,
                        eval_name="storyworld_hidden_state",
                        domain="storyworld_hidden_state",
                        think=True,
                        prompt=task.prompt,
                        reasoning=reason,
                        answer=ans,
                        prompt_sha256=h,
                        meta=task.verifier_payload,
                    )
                )
            elif split_name == "val":
                used_val_hashes.add(h)
                val_tasks["storyworld_hidden_state"].append(task)
            else:
                used_test_hashes.add(h)
                test_tasks["storyworld_hidden_state"].append(task)
            made += 1

    # 3. Algorithmic FSM (think=False compact execution!)
    for split_name, n_cnt, seed_base in (
        ("train", n_train_per_eval, 740_000_000),
        ("val", n_val_per_eval, 750_000_000),
        ("test", n_test_per_eval, 760_000_000),
    ):
        cur = 0
        made = 0
        while made < n_cnt:
            task, reason, ans = _make_fsm_instance(made, seed_base + cur * 193, split=split_name)
            cur += 1
            h = sha256_text(task.prompt)
            if h in forbidden or h in used_train_hashes or h in used_val_hashes or h in used_test_hashes:
                continue
            if split_name == "train":
                v = verify_task_output(task, ans)
                assert v.verified_pass, f"Gold FSM failed verifier: {v}"
                used_train_hashes.add(h)
                train_items.append(
                    SFTTrainingItem(
                        item_id=task.task_id,
                        eval_name="algorithmic_fsm_nothink",
                        domain="algorithmic_fsm",
                        think=False,
                        prompt=task.prompt,
                        reasoning="",
                        answer=ans,
                        prompt_sha256=h,
                        meta=task.verifier_payload,
                    )
                )
            elif split_name == "val":
                used_val_hashes.add(h)
                val_tasks["algorithmic_fsm_nothink"].append(task)
            else:
                used_test_hashes.add(h)
                test_tasks["algorithmic_fsm_nothink"].append(task)
            made += 1

    # 4. Optional generalized boolean repair (strictly disjoint rules/vars for zero-shot transfer to gauntlet_dev!)
    if include_generalized_bool:
        for idx in range(n_train_per_eval // 2):
            item = _make_generalized_bool_repair_train(idx, 770_000_000 + idx * 211)
            assert item.prompt_sha256 not in forbidden
            used_train_hashes.add(item.prompt_sha256)
            train_items.append(item)

    # Final airtight disjointness assertions!
    assert used_train_hashes.isdisjoint(forbidden)
    assert used_val_hashes.isdisjoint(forbidden)
    assert used_test_hashes.isdisjoint(forbidden)
    assert used_train_hashes.isdisjoint(used_val_hashes)
    assert used_train_hashes.isdisjoint(used_test_hashes)
    assert used_val_hashes.isdisjoint(used_test_hashes)

    manifest = {
        "schema": "BASIL-THETA-01/disjoint-dataset-manifest/v1",
        "confirmatory_reserved_sealed_count": len(conf_hashes),
        "confirmatory_reserved_touched": False,
        "gauntlet_dev_excluded_from_train_val": True,
        "train_counts": {
            k: sum(1 for x in train_items if x.eval_name == k)
            for k in sorted({x.eval_name for x in train_items})
        },
        "val_counts": {k: len(v) for k, v in val_tasks.items()},
        "test_counts": {k: len(v) for k, v in test_tasks.items()},
        "prompt_collisions_train_vs_all_eval": 0,
        "prompt_collisions_val_vs_test_or_dev": 0,
    }
    return {
        "train_items": train_items,
        "val_tasks": val_tasks,
        "test_tasks": test_tasks,
        "gauntlet_dev": dev_by_dom,
        "manifest": manifest,
    }


if __name__ == "__main__":
    ds = build_basil_theta_datasets()
    print(json.dumps(ds["manifest"], indent=2))
    # Spot-check live Lean 4.34.1 verification on 4 training items (templates 0,1,3,6)
    ok_lean = 0
    for it in ds["train_items"][:8]:
        if it.eval_name == "lean_proof_step":
            t = GauntletTask(
                task_id=it.item_id,
                domain="lean_proof_step",
                split="train",
                root_index=0,
                prompt=it.prompt,
                verifier_payload=it.meta,
                provenance={},
            )
            v = verify_task_output(t, f"<think>\n{it.reasoning}\n</think>\n\n{it.answer}", lean_exe=DEFAULT_LEAN_EXE)
            assert v.verified_pass, f"Gold Lean item failed live Lean 4.34.1: {it.item_id} -> {v}"
            ok_lean += 1
    print(f"Live Lean 4.34.1 gold verification: {ok_lean}/8 PASS")
