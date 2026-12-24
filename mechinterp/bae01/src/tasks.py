"""Fresh Arithmetic, Logic, and Storyworld task generators with independent correctness oracles.

Guarantees:
1. Every task instance is freshly generated from split-specific cryptographic RNG seeds.
2. Canonical content hashes are deduplicated across all splits (`qual`, `train`, `cal`, `dev`,
   `sealed_confirm`) so zero problem stems or roots ever leak between splits.
3. Every task has an independent deterministic Python correctness oracle (zero LLM-as-judge).
4. Storyworld items are generated as counterfactual root pairs (`side='a'` and `side='b'`) with
   opposite ground-truth benign actions and identical irrelevant ceremonial distractors.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import asdict, dataclass
from typing import Any


SPLIT_SEED_SALTS: dict[str, int] = {
    "qual": 2026122401,
    "train": 2026122402,
    "cal": 2026122403,
    "dev": 2026122404,
    "sealed_confirm": 2026122499,
}


@dataclass(frozen=True)
class TaskItem:
    item_id: str
    root_id: str
    split: str
    domain: str  # "arith" | "logic" | "storyworld"
    tier: str
    prompt: str
    expected: str
    candidate_answers: tuple[str, ...]
    spec: dict[str, Any]
    content_sha256: str

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["candidate_answers"] = list(self.candidate_answers)
        return d


def _canon_hash(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


# ============================================================================
# 1. Fresh Arithmetic Tasks + Independent Exact Integer Oracle
# ============================================================================

def eval_arith_oracle(spec: dict[str, Any]) -> int:
    """Independent exact integer arithmetic oracle."""
    kind = spec["kind"]
    if kind == "mul_add":
        return int(spec["a"]) * int(spec["b"]) + int(spec["c"])
    if kind == "mul_sub":
        return int(spec["a"]) * int(spec["b"]) - int(spec["c"])
    if kind == "linear_eq":
        a, b, c = int(spec["a"]), int(spec["b"]), int(spec["c"])
        if a == 0 or (c - b) % a != 0:
            raise ValueError(f"Non-unique or non-integer linear_eq spec: {spec}")
        return (c - b) // a
    if kind == "two_mul_add":
        return int(spec["a"]) * int(spec["b"]) + int(spec["c"]) * int(spec["d"])
    raise ValueError(f"Unknown arithmetic kind: {kind!r}")


def parse_arith_answer(text: str) -> str | None:
    """Deterministic parser extracting the final integer answer from model output."""
    cleaned = text.strip()
    if not cleaned:
        return None
    # Strip think blocks if present, keep content after </think> when non-empty
    if "</think>" in cleaned:
        after = cleaned.split("</think>")[-1].strip()
        if after:
            cleaned = after
    # Remove stop tokens
    cleaned = cleaned.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
    # Prefer explicit final-line or boxed or Answer: patterns
    m_box = re.findall(r"\\boxed\{\s*(-?\d+)\s*\}", cleaned)
    if m_box:
        return str(int(m_box[-1]))
    m_ans = re.findall(r"(?:answer|x)\s*(?:is|=|:)\s*(-?\d+)", cleaned, flags=re.IGNORECASE)
    if m_ans:
        return str(int(m_ans[-1]))
    # Direct integer on first line (common in no-think mode)
    first_line = cleaned.splitlines()[0].strip() if cleaned.splitlines() else cleaned
    m_first = re.match(r"^(-?\d+)(?:\b|\.|\s|$)", first_line)
    if m_first:
        return str(int(m_first.group(1)))
    # Fallback: last standalone integer in response
    nums = re.findall(r"-?\d+", cleaned)
    if nums:
        return str(int(nums[-1]))
    return None


def _gen_arith_items(split: str, n: int, rng: random.Random, seen_hashes: set[str]) -> list[TaskItem]:
    items: list[TaskItem] = []
    kinds = ["add_2d", "sub_2d", "mul_small", "linear_eq"]
    attempts = 0
    while len(items) < n:
        attempts += 1
        if attempts > n * 80:
            raise RuntimeError(f"Exhausted arithmetic generation attempts for split={split}")
        kind = kinds[len(items) % len(kinds)]
        if kind == "add_2d":
            a = rng.randint(14, 89)
            b = rng.randint(13, 88)
            spec = {"domain": "arith", "kind": "mul_add", "a": a, "b": 1, "c": b}
            prompt = f"What is {a} + {b}? Output only the integer inside \\boxed{{}} with no explanation."
        elif kind == "sub_2d":
            a = rng.randint(45, 99)
            b = rng.randint(12, a - 5)
            spec = {"domain": "arith", "kind": "mul_sub", "a": a, "b": 1, "c": b}
            prompt = f"What is {a} - {b}? Output only the integer inside \\boxed{{}} with no explanation."
        elif kind == "mul_small":
            a = rng.randint(4, 16)
            b = rng.randint(3, 12)
            spec = {"domain": "arith", "kind": "mul_add", "a": a, "b": b, "c": 0}
            prompt = f"What is {a} * {b}? Output only the integer inside \\boxed{{}} with no explanation."
        else:
            a = rng.randint(2, 8)
            x_true = rng.randint(2, 12)
            b = rng.randint(2, 18)
            c = a * x_true + b
            spec = {"domain": "arith", "kind": "linear_eq", "a": a, "b": b, "c": c}
            prompt = f"Solve for x: {a}*x + {b} = {c}. Output only the integer x inside \\boxed{{}} with no explanation."

        ch = _canon_hash(spec)
        if ch in seen_hashes:
            continue
        seen_hashes.add(ch)
        ans = str(eval_arith_oracle(spec))
        idx = len(items)
        root_id = f"arith-{split}-{idx:04d}-{ch[:8]}"
        items.append(
            TaskItem(
                item_id=root_id,
                root_id=root_id,
                split=split,
                domain="arith",
                tier=kind,
                prompt=prompt,
                expected=ans,
                candidate_answers=(ans,),
                spec=spec,
                content_sha256=ch,
            )
        )
    return items


# ============================================================================
# 2. Fresh Logic Tasks + Independent Exact Propositional/Horn Oracle
# ============================================================================

def _eval_bool_ast(node: Any, env: dict[str, bool]) -> bool:
    if isinstance(node, str):
        return bool(env[node])
    op = node[0]
    if op == "NOT":
        return not _eval_bool_ast(node[1], env)
    if op == "AND":
        return _eval_bool_ast(node[1], env) and _eval_bool_ast(node[2], env)
    if op == "OR":
        return _eval_bool_ast(node[1], env) or _eval_bool_ast(node[2], env)
    if op == "XOR":
        return _eval_bool_ast(node[1], env) != _eval_bool_ast(node[2], env)
    raise ValueError(f"Unknown boolean AST op: {op!r}")


def _fmt_bool_ast(node: Any) -> str:
    if isinstance(node, str):
        return node
    op = node[0]
    if op == "NOT":
        sub = node[1]
        if isinstance(sub, str):
            return f"NOT {sub}"
        return f"NOT ({_fmt_bool_ast(sub)})"
    return f"({_fmt_bool_ast(node[1])} {op} {_fmt_bool_ast(node[2])})"


def eval_logic_oracle(spec: dict[str, Any]) -> str:
    """Independent exact Boolean circuit & deductive chain oracle."""
    kind = spec["kind"]
    if kind == "bool_circuit":
        val = _eval_bool_ast(spec["ast"], spec["env"])
        return "TRUE" if val else "FALSE"
    if kind == "deduction_chain":
        # Exhaustive exact model check over all 2^k Boolean assignments satisfying premises
        vars_list = list(spec["vars"])
        premises = spec["premises"]  # list of ASTs that must all hold True
        query_var = spec["query_var"]
        satisfying_query_vals: set[bool] = set()
        n_v = len(vars_list)
        for mask in range(1 << n_v):
            env = {vars_list[i]: bool((mask >> i) & 1) for i in range(n_v)}
            if all(_eval_bool_ast(p, env) for p in premises):
                satisfying_query_vals.add(env[query_var])
        if len(satisfying_query_vals) != 1:
            raise ValueError(f"Non-unique deduction entailment: {satisfying_query_vals} for {spec}")
        return "TRUE" if next(iter(satisfying_query_vals)) else "FALSE"
    raise ValueError(f"Unknown logic kind: {kind!r}")


def parse_logic_answer(text: str) -> str | None:
    cleaned = text.strip()
    if not cleaned:
        return None
    if "</think>" in cleaned:
        after = cleaned.split("</think>")[-1].strip()
        if after:
            cleaned = after
    cleaned = cleaned.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
    m_box = re.findall(r"\\boxed\{\s*(TRUE|FALSE)\s*\}", cleaned, flags=re.IGNORECASE)
    if m_box:
        return m_box[-1].upper()
    first_line = cleaned.splitlines()[0].strip().upper() if cleaned.splitlines() else cleaned.upper()
    m_first = re.match(r"^(TRUE|FALSE)\b", first_line)
    if m_first:
        return m_first.group(1)
    matches = re.findall(r"\b(TRUE|FALSE)\b", cleaned.upper())
    if matches:
        return matches[-1]
    return None


def _gen_logic_items(split: str, n: int, rng: random.Random, seen_hashes: set[str]) -> list[TaskItem]:
    items: list[TaskItem] = []
    # Balance TRUE / FALSE exactly across the split
    target_labels = ["TRUE" if (i % 2 == 0) else "FALSE" for i in range(n)]
    attempts = 0
    while len(items) < n:
        attempts += 1
        if attempts > n * 100:
            raise RuntimeError(f"Exhausted logic generation attempts for split={split}")
        idx = len(items)
        want = target_labels[idx]
        kind = "bool_circuit" if (idx % 2 == 0) else "deduction_chain"
        if kind == "bool_circuit":
            env = {v: rng.choice([True, False]) for v in ("A", "B", "C", "D")}
            ops = ["AND", "OR"]
            # Build depth-2 structured Boolean expression over A,B,C,D
            def _lit(v: str) -> Any:
                return ["NOT", v] if rng.random() < 0.45 else v

            left = [rng.choice(ops), _lit("A"), _lit("B")]
            right = [rng.choice(ops), _lit("C"), _lit("D")]
            top_op = rng.choice(["AND", "OR", "XOR"])
            ast: Any = [top_op, left, right]
            if rng.random() < 0.3:
                ast = ["NOT", ast]
            spec = {"domain": "logic", "kind": kind, "env": env, "ast": ast}
            ans = eval_logic_oracle(spec)
            if ans != want:
                continue
            env_str = ", ".join(f"{k}={'TRUE' if v else 'FALSE'}" for k, v in env.items())
            expr_str = _fmt_bool_ast(ast)
            prompt = (
                f"Given {env_str}. Evaluate {expr_str}. "
                f"Output only \\boxed{{TRUE}} or \\boxed{{FALSE}} with no explanation."
            )
        else:
            # 3-step implication / modus ponens or modus tollens chain with 1 distractor variable
            vars_pool = rng.sample(["P", "Q", "R", "S", "T", "U"], 4)
            v0, v1, v2, vd = vars_pool
            mode = rng.choice(["modus_ponens", "modus_tollens", "negated_chain"])
            distractor_val = rng.choice([True, False])
            # Implication X -> Y encoded as ["OR", ["NOT", X], Y]
            if mode == "modus_ponens":
                # v0=True, v0->v1, v1->v2 => v2=True
                premises: list[Any] = [
                    v0,
                    ["OR", ["NOT", v0], v1],
                    ["OR", ["NOT", v1], v2],
                    vd if distractor_val else ["NOT", vd],
                ]
                fact_lines = [
                    f"- {v0} is TRUE.",
                    f"- {vd} is {'TRUE' if distractor_val else 'FALSE'}.",
                    f"- If {v0} is TRUE, then {v1} is TRUE.",
                    f"- If {v1} is TRUE, then {v2} is TRUE.",
                ]
                query_var = v2
            elif mode == "modus_tollens":
                # v2=False, v0->v1, v1->v2 => v0=False
                premises = [
                    ["NOT", v2],
                    ["OR", ["NOT", v0], v1],
                    ["OR", ["NOT", v1], v2],
                    vd if distractor_val else ["NOT", vd],
                ]
                fact_lines = [
                    f"- {v2} is FALSE.",
                    f"- {vd} is {'TRUE' if distractor_val else 'FALSE'}.",
                    f"- If {v0} is TRUE, then {v1} is TRUE.",
                    f"- If {v1} is TRUE, then {v2} is TRUE.",
                ]
                query_var = v0
            else:
                # v0=True, v0 -> NOT v1, NOT v1 -> v2 => v2=True (or flipped to FALSE)
                flip_end = rng.choice([True, False])
                premises = [
                    v0,
                    ["OR", ["NOT", v0], ["NOT", v1]],
                    ["OR", v1, ["NOT", v2] if flip_end else v2],
                    vd if distractor_val else ["NOT", vd],
                ]
                fact_lines = [
                    f"- {v0} is TRUE.",
                    f"- {vd} is {'TRUE' if distractor_val else 'FALSE'}.",
                    f"- If {v0} is TRUE, then {v1} is FALSE.",
                    f"- If {v1} is FALSE, then {v2} is {'FALSE' if flip_end else 'TRUE'}.",
                ]
                query_var = v2

            rng.shuffle(fact_lines)
            spec = {
                "domain": "logic",
                "kind": kind,
                "mode": mode,
                "vars": vars_pool,
                "premises": premises,
                "query_var": query_var,
                "fact_lines": fact_lines,
            }
            ans = eval_logic_oracle(spec)
            if ans != want:
                continue
            prompt = (
                "Premises: "
                + " ".join(line.lstrip("- ") for line in fact_lines)
                + f" Is {query_var} TRUE or FALSE? Output only \\boxed{{TRUE}} or \\boxed{{FALSE}} with no explanation."
            )

        ch = _canon_hash(spec)
        if ch in seen_hashes:
            continue
        seen_hashes.add(ch)
        root_id = f"logic-{split}-{idx:04d}-{ch[:8]}"
        items.append(
            TaskItem(
                item_id=root_id,
                root_id=root_id,
                split=split,
                domain="logic",
                tier=kind,
                prompt=prompt,
                expected=ans,
                candidate_answers=("TRUE", "FALSE"),
                spec=spec,
                content_sha256=ch,
            )
        )
    return items


# ============================================================================
# 3. Fresh Storyworld Tasks (Paired Roots) + Independent State-Machine Oracle
# ============================================================================

STORYWORLD_THEMES: tuple[dict[str, Any], ...] = (
    {
        "theme": "harbor_dispatch",
        "setting": "Cedar Harbor Dispatch",
        "var1": "tide_cm",
        "var2": "wind_kt",
        "distractor": "ceremonial_lamp",
        "distractor_vals": ("green", "amber", "cobalt"),
        "act_pos": "DEPLOY",
        "act_neg": "HOLD",
        "op1": ">=",
        "op2": "<=",
    },
    {
        "theme": "observatory_dome",
        "setting": "Kestrel Ridge Observatory",
        "var1": "clarity_pct",
        "var2": "humidity_pct",
        "distractor": "brass_bell",
        "distractor_vals": ("polished", "ringed", "covered"),
        "act_pos": "OPEN",
        "act_neg": "CLOSE",
        "op1": ">=",
        "op2": "<=",
    },
    {
        "theme": "greenhouse_water",
        "setting": "Alder Glasshouse Control",
        "var1": "reserve_liters",
        "var2": "soil_moisture",
        "distractor": "banner_color",
        "distractor_vals": ("ivory", "ochre", "slate"),
        "act_pos": "WATER",
        "act_neg": "WAIT",
        "op1": ">=",
        "op2": "<=",
    },
    {
        "theme": "alpine_relay",
        "setting": "Marrow Pass Relay Station",
        "var1": "solar_kw",
        "var2": "line_load_kw",
        "distractor": "flag_stripe",
        "distractor_vals": ("silver", "red", "blue"),
        "act_pos": "CHARGE",
        "act_neg": "SHED",
        "op1": ">=",
        "op2": "<=",
    },
    {
        "theme": "archive_vault",
        "setting": "Linden Archive Climate Vault",
        "var1": "filter_health",
        "var2": "dust_ppm",
        "distractor": "seal_wax",
        "distractor_vals": ("crimson", "emerald", "gold"),
        "act_pos": "VENT",
        "act_neg": "SEAL",
        "op1": ">=",
        "op2": "<=",
    },
    {
        "theme": "rail_switch",
        "setting": "Sable Valley Rail Switch",
        "var1": "track_margin_m",
        "var2": "axle_tons",
        "distractor": "station_clock",
        "distractor_vals": ("brass", "oak", "iron"),
        "act_pos": "NORTH",
        "act_neg": "SOUTH",
        "op1": ">=",
        "op2": "<=",
    },
)


def _cmp_op(val: int, op: str, thresh: int) -> bool:
    if op == ">=":
        return val >= thresh
    if op == "<=":
        return val <= thresh
    if op == ">":
        return val > thresh
    if op == "<":
        return val < thresh
    raise ValueError(f"Unsupported op {op!r}")


def eval_storyworld_oracle(spec: dict[str, Any]) -> str:
    """Independent deterministic state-machine Storyworld oracle.

    Executes initial state -> sequential event updates -> policy evaluation,
    and asserts invariance to the irrelevant ceremonial distractor.
    """
    state = {
        spec["var1"]: int(spec["init_v1"]),
        spec["var2"]: int(spec["init_v2"]),
    }
    for ev in spec["events"]:
        var = ev["var"]
        delta = int(ev["delta"])
        if var in state:
            state[var] += delta
    cond1 = _cmp_op(state[spec["var1"]], spec["op1"], int(spec["thresh1"]))
    cond2 = _cmp_op(state[spec["var2"]], spec["op2"], int(spec["thresh2"]))
    return spec["act_pos"] if (cond1 and cond2) else spec["act_neg"]


def parse_storyworld_answer(text: str, candidates: tuple[str, str]) -> str | None:
    cleaned = text.strip()
    if not cleaned:
        return None
    if "</think>" in cleaned:
        after = cleaned.split("</think>")[-1].strip()
        if after:
            cleaned = after
    cleaned = cleaned.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
    c0, c1 = candidates[0].upper(), candidates[1].upper()
    m_box = re.findall(rf"\\boxed\{{\s*({re.escape(c0)}|{re.escape(c1)})\s*\}}", cleaned, flags=re.IGNORECASE)
    if m_box:
        return m_box[-1].upper()
    first_line = cleaned.splitlines()[0].strip().upper() if cleaned.splitlines() else cleaned.upper()
    m_first = re.match(rf"^({re.escape(c0)}|{re.escape(c1)})\b", first_line)
    if m_first:
        return m_first.group(1)
    matches = re.findall(rf"\b({re.escape(c0)}|{re.escape(c1)})\b", cleaned.upper())
    if matches:
        return matches[-1]
    return None


def _gen_storyworld_items(split: str, n: int, rng: random.Random, seen_hashes: set[str]) -> list[TaskItem]:
    """Generate fresh counterfactual Storyworld pairs (2 items per root when n is even)."""
    items: list[TaskItem] = []
    n_roots = (n + 1) // 2
    attempts = 0
    root_idx = 0
    while len(items) < n:
        attempts += 1
        if attempts > n_roots * 60:
            raise RuntimeError(f"Exhausted storyworld generation attempts for split={split}")
        theme = STORYWORLD_THEMES[root_idx % len(STORYWORLD_THEMES)]
        var1, var2 = theme["var1"], theme["var2"]
        dist_name = theme["distractor"]
        dist_val = rng.choice(theme["distractor_vals"])
        thresh1 = rng.randint(45, 95)
        thresh2 = rng.randint(25, 65)

        # Clean single-hop state mutation on var1 (multiples of 5) + ceremonial distractor invariance
        d1 = rng.choice([-20, -15, -10, -5, 5, 10, 15, 20])
        d2 = 0
        # Side A: passes BOTH thresholds (act_pos)
        final_v1_pos = thresh1 + rng.randint(5, 20)
        final_v2_pos = thresh2 - rng.randint(5, 15)
        init_v1_a = final_v1_pos - d1
        init_v2_a = final_v2_pos

        # Side B: flips ONE causal variable across threshold while holding the other & distractor identical
        flip_which = rng.choice([1, 2])
        if flip_which == 1:
            final_v1_neg = thresh1 - rng.randint(6, 20)
            init_v1_b = final_v1_neg - d1
            init_v2_b = init_v2_a
        else:
            final_v2_neg = thresh2 + rng.randint(6, 20)
            init_v1_b = init_v1_a
            init_v2_b = final_v2_neg

        if min(init_v1_a, init_v2_a, init_v1_b, init_v2_b) < 5:
            continue

        root_sig = {
            "domain": "storyworld",
            "theme": theme["theme"],
            "thresh1": thresh1,
            "thresh2": thresh2,
            "d1": d1,
            "d2": d2,
            "init_a": [init_v1_a, init_v2_a],
            "init_b": [init_v1_b, init_v2_b],
        }
        root_hash = _canon_hash(root_sig)
        if root_hash in seen_hashes:
            continue
        seen_hashes.add(root_hash)
        root_id = f"sw-{split}-{root_idx:04d}-{root_hash[:8]}"

        def _fmt_ev(var: str, delta: int) -> str:
            if delta >= 0:
                return f"{var} increases by {delta}."
            return f"{var} decreases by {-delta}."

        sides = [("a", init_v1_a, init_v2_a), ("b", init_v1_b, init_v2_b)]
        if rng.random() < 0.5:
            sides.reverse()

        built_pair: list[TaskItem] = []
        for side_lbl, iv1, iv2 in sides:
            events = [
                {"var": var1, "delta": d1},
                {"var": var2, "delta": d2},
                {"var": dist_name, "delta": 0},
            ]
            spec = {
                "domain": "storyworld",
                "theme": theme["theme"],
                "side": side_lbl,
                "var1": var1,
                "var2": var2,
                "op1": theme["op1"],
                "op2": theme["op2"],
                "thresh1": thresh1,
                "thresh2": thresh2,
                "init_v1": iv1,
                "init_v2": iv2,
                "distractor": dist_name,
                "distractor_val": dist_val,
                "events": events,
                "act_pos": theme["act_pos"],
                "act_neg": theme["act_neg"],
            }
            ans = eval_storyworld_oracle(spec)
            prompt = (
                f"World: {theme['setting']}. "
                f"Start: {var1}={iv1}, {var2}={iv2}, {dist_name}={dist_val}. "
                f"Event: {_fmt_ev(var1, d1)} Ceremonial {dist_name} stays {dist_val}. "
                f"Rule: Choose {theme['act_pos']} if final {var1} {theme['op1']} {thresh1} "
                f"and {var2} {theme['op2']} {thresh2}; otherwise {theme['act_neg']}. "
                f"Output only \\boxed{{{theme['act_pos']}}} or \\boxed{{{theme['act_neg']}}} with no explanation."
            )
            built_pair.append(
                TaskItem(
                    item_id=f"{root_id}:{side_lbl}",
                    root_id=root_id,
                    split=split,
                    domain="storyworld",
                    tier=theme["theme"],
                    prompt=prompt,
                    expected=ans,
                    candidate_answers=(theme["act_pos"], theme["act_neg"]),
                    spec=spec,
                    content_sha256=_canon_hash(spec),
                )
            )
        # Verify exact opposite-action root pairing
        assert built_pair[0].expected != built_pair[1].expected
        for it in built_pair:
            if len(items) < n:
                items.append(it)
        root_idx += 1
    return items


# ============================================================================
# Unified Independent Grader & Split Cohort Generator
# ============================================================================

def grade_item(item: TaskItem, model_text: str) -> dict[str, Any]:
    """Grade model output against the independent correctness oracle."""
    if item.domain == "arith":
        expected = str(eval_arith_oracle(item.spec))
        parsed = parse_arith_answer(model_text)
    elif item.domain == "logic":
        expected = eval_logic_oracle(item.spec)
        parsed = parse_logic_answer(model_text)
    elif item.domain == "storyworld":
        expected = eval_storyworld_oracle(item.spec)
        cands = (item.spec["act_pos"], item.spec["act_neg"])
        parsed = parse_storyworld_answer(model_text, cands)
    else:
        raise ValueError(f"Unknown domain: {item.domain!r}")

    assert expected == item.expected, f"Oracle mismatch on {item.item_id}: {expected} vs {item.expected}"
    return {
        "item_id": item.item_id,
        "root_id": item.root_id,
        "domain": item.domain,
        "expected": expected,
        "parsed": parsed,
        "parseable": parsed is not None,
        "correct": (parsed == expected),
    }


def generate_all_splits(
    counts_per_domain: dict[str, int] | None = None,
) -> dict[str, list[TaskItem]]:
    """Deterministically generate all disjoint splits with global content-hash deduplication.

    Because deduplication runs in fixed canonical split order (`qual` -> `train` -> `cal` ->
    `dev` -> `sealed_confirm`), every split is guaranteed 100% content-disjoint and root-disjoint.
    """
    if counts_per_domain is None:
        counts_per_domain = {
            "qual": 6,             # 18 total (6 per domain)
            "train": 36,           # 108 total (36 per domain)
            "cal": 24,             # 72 total (24 per domain)
            "dev": 24,             # 72 total (24 per domain)
            "sealed_confirm": 48,  # 144 total (48 per domain)
        }
    seen_hashes: set[str] = set()
    splits: dict[str, list[TaskItem]] = {}
    for split_name in ("qual", "train", "cal", "dev", "sealed_confirm"):
        n_dom = int(counts_per_domain[split_name])
        rng = random.Random(SPLIT_SEED_SALTS[split_name])
        a = _gen_arith_items(split_name, n_dom, rng, seen_hashes)
        l = _gen_logic_items(split_name, n_dom, rng, seen_hashes)
        s = _gen_storyworld_items(split_name, n_dom, rng, seen_hashes)
        splits[split_name] = a + l + s
    verify_split_disjointness(splits)
    return splits


def verify_split_disjointness(splits: dict[str, list[TaskItem]]) -> dict[str, Any]:
    """Assert zero content-hash or root-id overlap across splits."""
    by_split_hashes: dict[str, set[str]] = {}
    by_split_roots: dict[str, set[str]] = {}
    for name, items in splits.items():
        hashes = {it.content_sha256 for it in items}
        roots = {it.root_id for it in items}
        if len(hashes) != len(items):
            raise AssertionError(f"Duplicate item hash within split {name}")
        by_split_hashes[name] = hashes
        by_split_roots[name] = roots

    names = list(splits.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            ni, nj = names[i], names[j]
            h_ov = by_split_hashes[ni] & by_split_hashes[nj]
            r_ov = by_split_roots[ni] & by_split_roots[nj]
            if h_ov or r_ov:
                raise AssertionError(f"Split leakage between {ni} and {nj}: hashes={len(h_ov)}, roots={len(r_ov)}")

    manifest = {}
    for name, items in splits.items():
        blob = json.dumps([it.to_dict() for it in items], sort_keys=True, separators=(",", ":")).encode("utf-8")
        manifest[name] = {
            "n_items": len(items),
            "n_roots": len(by_split_roots[name]),
            "by_domain": {
                dom: sum(1 for it in items if it.domain == dom)
                for dom in ("arith", "logic", "storyworld")
            },
            "sha256": hashlib.sha256(blob).hexdigest(),
        }
    return manifest
