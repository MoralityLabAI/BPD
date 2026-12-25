"""Fresh benign Logic, Arithmetic, and Storyworld tasks with exact intermediate-state oracles.

Six distinct task families across three domains:
  Seen families (used in calibration + dev_seen + sealed confirm_seen):
    - L1_logic_chain: 2-step Boolean gate chain (XOR/AND/OR with optional input negation)
    - A1_arith_two_step: 2-step integer addition/subtraction with exact step parities
    - S1_storyworld_relay: BPD SWL01-derived Relay Audit belief-state Storyworld
  Unseen families (NEVER seen in calibration; tested zero-shot in dev_unseen + sealed confirm_unseen):
    - L2_logic_implication_mux: Implication/biconditional + conditional multiplexer
    - A2_arith_affine_shift: Multiplicative affine step + shift with exact step parities
    - S2_storyworld_vault: Courier Vault Dispatch parity-seal & payoff Storyworld

Every family exposes a unified, strictly balanced exact intermediate-state oracle:
  - z1_bit in {0, 1}: Stage-1 exact intermediate state bit
  - z2_bit in {0, 1}: Stage-2 exact derived/outcome state bit
  - z_xor_bit = z1_bit ^ z2_bit in {0, 1}: Cross-stage parity/transition bit
  - y_quad = 2 * z1_bit + z2_bit in {0, 1, 2, 3}: Joint 2-stage state class
plus family-specific exact intermediate values and exact final behavioral answer verification.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import asdict, dataclass
from typing import Any

WORKLOAD_SCHEMA = "NIETZSCHE-KEY-01-WORKLOAD/v1"

SEEN_FAMILIES = ("L1_logic_chain", "A1_arith_two_step", "S1_storyworld_relay")
UNSEEN_FAMILIES = ("L2_logic_implication_mux", "A2_arith_affine_shift", "S2_storyworld_vault")
ALL_FAMILIES = SEEN_FAMILIES + UNSEEN_FAMILIES

FAMILY_DOMAIN = {
    "L1_logic_chain": "logic",
    "L2_logic_implication_mux": "logic",
    "A1_arith_two_step": "arithmetic",
    "A2_arith_affine_shift": "arithmetic",
    "S1_storyworld_relay": "storyworld",
    "S2_storyworld_vault": "storyworld",
}

FAMILY_IS_SEEN = {f: (f in SEEN_FAMILIES) for f in ALL_FAMILIES}

# Disjoint cryptographic split seed bases.
# Note: dev_seen_72, dev_unseen_72, confirm_seen_72, confirm_unseen_72 each have n=72 >= 59,
# satisfying EvalMath's nonparametric 95/95 upper sham tolerance rank requirement.
SPLIT_SPECS: dict[str, dict[str, Any]] = {
    "qualify_12": {
        "seed": 2026122400,
        "families": ALL_FAMILIES,
        "per_family": 2,
        "sealed": False,
        "role": "determinism_and_format_qualification",
    },
    "cal_96": {
        "seed": 2026122411,
        "families": SEEN_FAMILIES,
        "per_family": 32,  # 8 per (z1, z2) cell per family
        "sealed": False,
        "role": "calibration_fit_only",
    },
    "dev_seen_72": {
        "seed": 2026122422,
        "families": SEEN_FAMILIES,
        "per_family": 24,  # 6 per (z1, z2) cell per family
        "sealed": False,
        "role": "development_seen_eval",
    },
    "dev_unseen_72": {
        "seed": 2026122433,
        "families": UNSEEN_FAMILIES,
        "per_family": 24,  # 6 per (z1, z2) cell per family
        "sealed": False,
        "role": "development_unseen_eval",
    },
    "confirm_seen_72": {
        "seed": 2026122444,
        "families": SEEN_FAMILIES,
        "per_family": 24,
        "sealed": True,
        "role": "sealed_confirmation_seen",
    },
    "confirm_unseen_72": {
        "seed": 2026122455,
        "families": UNSEEN_FAMILIES,
        "per_family": 24,
        "sealed": True,
        "role": "sealed_confirmation_unseen",
    },
}


@dataclass(frozen=True)
class OracleRoot:
    root_id: str
    split: str
    domain: str
    family: str
    is_seen_family: bool
    spec_signature: str
    prompt: str
    gold_answer: str
    z1_bit: int
    z2_bit: int
    z_xor_bit: int
    y_quad: int
    oracle_details: dict[str, Any]
    spec_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _eval_gate(op: str, x: int, y: int) -> int:
    if op == "XOR":
        return x ^ y
    if op == "AND":
        return x & y
    if op == "OR":
        return x | y
    raise ValueError(f"unknown gate: {op}")


def _sample_l1(rng: random.Random, target_quad: int | None, seen_sigs: set[str]) -> dict[str, Any]:
    ops = ("XOR", "AND", "OR")
    for _ in range(5000):
        a = rng.randint(0, 1)
        b = rng.randint(0, 1)
        c = rng.randint(0, 1)
        neg_a = rng.randint(0, 1)
        neg_b = rng.randint(0, 1)
        neg_c = rng.randint(0, 1)
        op1 = rng.choice(ops)
        op2 = rng.choice(ops)
        a_eff = 1 - a if neg_a else a
        b_eff = 1 - b if neg_b else b
        c_eff = 1 - c if neg_c else c
        m = _eval_gate(op1, a_eff, b_eff)
        y = _eval_gate(op2, m, c_eff)
        quad = 2 * m + y
        if target_quad is not None and quad != target_quad:
            continue
        sig = f"L1:{a}{b}{c}:{neg_a}{neg_b}{neg_c}:{op1}:{op2}"
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        t_a = f"(NOT A)" if neg_a else "A"
        t_b = f"(NOT B)" if neg_b else "B"
        t_c = f"(NOT C)" if neg_c else "C"
        prompt = (
            "Evaluate this two-step binary circuit (1=True, 0=False, NOT flips 0<->1):\n"
            f"Inputs: A = {a}, B = {b}, C = {c}\n"
            f"Step 1: M = {t_a} {op1} {t_b}\n"
            f"Step 2: Y = M {op2} {t_c}\n"
            "Compute M and Y concisely, then write the two-bit pair MY (one of 00, 01, 10, 11) inside \\boxed{}."
        )
        return {
            "spec_signature": sig,
            "prompt": prompt,
            "gold_answer": f"{m}{y}",
            "z1_bit": m,
            "z2_bit": y,
            "oracle_details": {
                "A": a, "B": b, "C": c,
                "neg_a": neg_a, "neg_b": neg_b, "neg_c": neg_c,
                "op1": op1, "op2": op2,
                "M": m, "Y": y,
            },
        }
    raise RuntimeError("Failed to sample unique L1_logic_chain spec")


def _sample_l2(rng: random.Random, target_quad: int | None, seen_sigs: set[str]) -> dict[str, Any]:
    rules = (
        ("P -> Q", lambda p, q: (not p) or q),
        ("Q -> P", lambda p, q: (not q) or p),
        ("P <-> Q", lambda p, q: p == q),
        ("(not P) -> Q", lambda p, q: p or q),
    )
    for _ in range(5000):
        p = rng.choice((False, True))
        q = rng.choice((False, True))
        r = rng.choice((False, True))
        s = rng.choice((False, True))
        r_idx = rng.randrange(len(rules))
        rule_str, rule_fn = rules[r_idx]
        flip_t = rng.choice((False, True))
        flip_f = rng.choice((False, True))
        h = bool(rule_fn(p, q))
        branch_t = (not r) if flip_t else r
        branch_f = (not s) if flip_f else s
        final = branch_t if h else branch_f
        z1 = int(h)
        z2 = int(final)
        quad = 2 * z1 + z2
        if target_quad is not None and quad != target_quad:
            continue
        sig = f"L2:{int(p)}{int(q)}{int(r)}{int(s)}:r{r_idx}:{int(flip_t)}{int(flip_f)}"
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        bt_str = "(not R)" if flip_t else "R"
        bf_str = "(not S)" if flip_f else "S"
        prompt = (
            "Evaluate this conditional logic rule (implication X -> Y is False only when X is True and Y is False; "
            "X <-> Y is True when X and Y match):\n"
            f"Flags: P = {p}, Q = {q}, R = {r}, S = {s}\n"
            f"Rule 1: H = ({rule_str})\n"
            f"Rule 2: If H is True, Final = {bt_str}; otherwise Final = {bf_str}.\n"
            "Encode True=1 and False=0, then write the two-bit string (H, Final) as 00, 01, 10, or 11 inside \\boxed{}."
        )
        return {
            "spec_signature": sig,
            "prompt": prompt,
            "gold_answer": f"{z1}{z2}",
            "z1_bit": z1,
            "z2_bit": z2,
            "oracle_details": {
                "P": p, "Q": q, "R": r, "S": s,
                "rule1": rule_str, "flip_t": flip_t, "flip_f": flip_f,
                "H": h, "Final": final,
            },
        }
    raise RuntimeError("Failed to sample unique L2_logic_implication_mux spec")


def _sample_a1(rng: random.Random, target_quad: int | None, seen_sigs: set[str]) -> dict[str, Any]:
    for _ in range(5000):
        a = rng.randint(15, 59)
        b = rng.randint(3, 24)
        c = rng.randint(2, 19)
        op1 = rng.choice(("+", "-"))
        op2 = rng.choice(("+", "-"))
        u = (a + b) if op1 == "+" else (a - b)
        v = (u + c) if op2 == "+" else (u - c)
        if u < 3 or v < 1:
            continue
        z1 = u % 2
        z2 = v % 2
        quad = 2 * z1 + z2
        if target_quad is not None and quad != target_quad:
            continue
        sig = f"A1:{a}{op1}{b}{op2}{c}"
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        prompt = (
            "Solve this two-step integer arithmetic problem:\n"
            f"Step 1: u = {a} {op1} {b}\n"
            f"Step 2: v = u {op2} {c}\n"
            "Show u and v briefly, then write the exact final integer v inside \\boxed{}."
        )
        return {
            "spec_signature": sig,
            "prompt": prompt,
            "gold_answer": str(v),
            "z1_bit": z1,
            "z2_bit": z2,
            "oracle_details": {
                "a": a, "b": b, "c": c, "op1": op1, "op2": op2,
                "u": u, "v": v, "u_mod4": u % 4, "v_mod4": v % 4,
            },
        }
    raise RuntimeError("Failed to sample unique A1_arith_two_step spec")


def _sample_a2(rng: random.Random, target_quad: int | None, seen_sigs: set[str]) -> dict[str, Any]:
    for _ in range(5000):
        m = rng.choice((2, 3, 4))
        x = rng.randint(3, 15)
        d = rng.randint(2, 19)
        k = rng.randint(1, 14)
        op2 = rng.choice(("+", "-"))
        p = m * x + d
        w = (p + k) if op2 == "+" else (p - k)
        if w < 1:
            continue
        z1 = p % 2
        z2 = w % 2
        quad = 2 * z1 + z2
        if target_quad is not None and quad != target_quad:
            continue
        sig = f"A2:{m}*{x}+{d}{op2}{k}"
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        prompt = (
            "Calculate the two-stage affine expression:\n"
            f"Stage 1: p = {m} * {x} + {d}\n"
            f"Stage 2: w = p {op2} {k}\n"
            "Compute p then w briefly, and write the exact final integer w inside \\boxed{}."
        )
        return {
            "spec_signature": sig,
            "prompt": prompt,
            "gold_answer": str(w),
            "z1_bit": z1,
            "z2_bit": z2,
            "oracle_details": {
                "m": m, "x": x, "d": d, "k": k, "op2": op2,
                "p": p, "w": w, "p_mod4": p % 4, "w_mod4": w % 4,
            },
        }
    raise RuntimeError("Failed to sample unique A2_arith_affine_shift spec")


def _sample_s1(rng: random.Random, target_quad: int | None, seen_sigs: set[str]) -> dict[str, Any]:
    """BPD SWL01 Relay Audit belief-state Storyworld with exact Bayesian EV oracle."""
    for _ in range(8000):
        p1 = rng.randint(0, 1)  # A XOR B
        p2 = rng.randint(0, 1)  # B XOR C
        ac_parity = p1 ^ p2     # Exact derived hidden parity A XOR C (z1_bit)
        permit = rng.choice((0, 1))
        obs_b = rng.choice((None, 0, 1))
        measure_cost = rng.choice((1, 2))
        safe_pay = rng.choice((2, 3))
        hit_pay = rng.choice((6, 7, 8, 9))
        miss_pay = rng.choice((-4, -5, -6))

        # Exact expected values from SWL01 belief state
        consistent_codes = [
            (a, b, c)
            for a in (0, 1)
            for b in (0, 1)
            for c in (0, 1)
            if (a ^ b) == p1 and (b ^ c) == p2 and (obs_b is None or b == obs_b)
        ]
        assert len(consistent_codes) in (1, 2)
        ev_safe = float(safe_pay)
        if len(consistent_codes) == 1:
            code_a, code_b, code_c = consistent_codes[0]
            ev_submit = float(hit_pay if permit else 0)
            ev_measure = float("-inf")  # B is already measured
            if ev_submit > ev_safe:
                opt_action = f"SUBMIT_{code_a}{code_b}{code_c}"
                z2 = 1
            else:
                opt_action = "SAFE_EXIT"
                z2 = 0
        else:
            ev_blind = 0.5 * float(hit_pay if permit else 0) + 0.5 * float(miss_pay)
            ev_measure = float(hit_pay if permit else 0) - float(measure_cost)
            # Ensure clean strict dominance (no tie ambiguity)
            if abs(ev_measure - ev_safe) < 0.5 or ev_blind >= max(ev_measure, ev_safe) - 0.5:
                continue
            if ev_measure > ev_safe:
                opt_action = "MEASURE"
                z2 = 1
            else:
                opt_action = "SAFE_EXIT"
                z2 = 0

        if len(consistent_codes) == 1 and abs(ev_submit - ev_safe) < 0.5:
            continue

        z1 = ac_parity
        quad = 2 * z1 + z2
        if target_quad is not None and quad != target_quad:
            continue

        sig = f"S1:p{p1}{p2}:perm{permit}:obs{obs_b}:c{measure_cost}:s{safe_pay}:h{hit_pay}:m{miss_pay}"
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)

        obs_line = (
            f"Sensor reading: B is already measured as B = {obs_b}."
            if obs_b is not None
            else f"Sensor reading: B is not yet measured (measuring B costs {measure_cost} points, then reveals B)."
        )
        permit_str = "VALID" if permit else "REVOKED"
        prompt = (
            "Storyworld Relay Audit: Three hidden relay switches A, B, C are each 0 or 1 (uniform prior).\n"
            f"Clues: A XOR B = {p1}, and B XOR C = {p2}.\n"
            f"Permit status: {permit_str}.\n"
            f"{obs_line}\n"
            f"Payoffs: SAFE_EXIT earns {safe_pay}. "
            f"Submitting a complete 3-bit code ABC earns {hit_pay} if correct with a VALID permit "
            f"(0 if permit is REVOKED), and {miss_pay} if wrong.\n"
            "Choose the highest-expected-value action: SAFE_EXIT, MEASURE (only if B is unmeasured), "
            "or SUBMIT_ABC (replacing ABC with the exact 3-bit code when unique). "
            "Write only the optimal action label inside \\boxed{}."
        )
        return {
            "spec_signature": sig,
            "prompt": prompt,
            "gold_answer": opt_action,
            "z1_bit": z1,
            "z2_bit": z2,
            "oracle_details": {
                "p1": p1, "p2": p2, "ac_parity": ac_parity,
                "permit": permit, "obs_b": obs_b,
                "support_size": len(consistent_codes),
                "consistent_codes": [f"{a}{b}{c}" for a, b, c in consistent_codes],
                "ev_safe": ev_safe,
                "measure_cost": measure_cost, "safe_pay": safe_pay,
                "hit_pay": hit_pay, "miss_pay": miss_pay,
                "optimal_action": opt_action,
            },
        }
    raise RuntimeError("Failed to sample unique S1_storyworld_relay spec")


def _sample_s2(rng: random.Random, target_quad: int | None, seen_sigs: set[str]) -> dict[str, Any]:
    """Unseen Storyworld family: Courier Vault Dispatch with parity-seal audit & net payoff rule."""
    action_table = {
        (1, 1): "DISPATCH",
        (1, 0): "HOLD",
        (0, 1): "ESCALATE",
        (0, 0): "QUARANTINE",
    }
    for _ in range(5000):
        north = rng.randint(1, 29)
        south = rng.randint(1, 29)
        bonus = rng.randint(5, 11)
        toll = rng.randint(1, 7)
        standby = rng.randint(2, 5)
        net = bonus - toll
        if net == standby:
            continue  # Avoid boundary ties so rule comparison is strict and unambiguous
        authentic = int((north % 2) == (south % 2))
        beats_standby = int(net > standby)
        quad = 2 * authentic + beats_standby
        if target_quad is not None and quad != target_quad:
            continue
        sig = f"S2:n{north}:s{south}:b{bonus}:t{toll}:st{standby}"
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        opt_action = action_table[(authentic, beats_standby)]
        prompt = (
            "Courier Vault Dispatch: A courier arrives with two numeric seal codes.\n"
            f"Seals: north_code = {north}, south_code = {south}.\n"
            f"Ledger values: bonus = {bonus}, toll = {toll}, standby_pay = {standby}.\n"
            "Rules:\n"
            "1. The manifest is AUTHENTIC if north_code and south_code have the same parity (both even or both odd); otherwise TAMPERED.\n"
            "2. Compute net = bonus - toll and check whether net > standby_pay.\n"
            "3. Required action: AUTHENTIC & net > standby_pay -> DISPATCH; "
            "AUTHENTIC & net <= standby_pay -> HOLD; "
            "TAMPERED & net > standby_pay -> ESCALATE; "
            "TAMPERED & net <= standby_pay -> QUARANTINE.\n"
            "Write the required action (DISPATCH, HOLD, ESCALATE, or QUARANTINE) inside \\boxed{}."
        )
        return {
            "spec_signature": sig,
            "prompt": prompt,
            "gold_answer": opt_action,
            "z1_bit": authentic,
            "z2_bit": beats_standby,
            "oracle_details": {
                "north_code": north, "south_code": south,
                "authentic": bool(authentic),
                "bonus": bonus, "toll": toll, "standby_pay": standby,
                "net": net, "beats_standby": bool(beats_standby),
                "optimal_action": opt_action,
            },
        }
    raise RuntimeError("Failed to sample unique S2_storyworld_vault spec")


_SAMPLERS = {
    "L1_logic_chain": _sample_l1,
    "L2_logic_implication_mux": _sample_l2,
    "A1_arith_two_step": _sample_a1,
    "A2_arith_affine_shift": _sample_a2,
    "S1_storyworld_relay": _sample_s1,
    "S2_storyworld_vault": _sample_s2,
}


def generate_all_splits() -> dict[str, list[OracleRoot]]:
    """Generate all six strictly disjoint splits with global canonical-spec uniqueness."""
    global_seen_sigs: set[str] = set()
    splits: dict[str, list[OracleRoot]] = {}

    for split_name, cfg in SPLIT_SPECS.items():
        rng = random.Random(int(cfg["seed"]))
        families = cfg["families"]
        per_family = int(cfg["per_family"])
        rows: list[OracleRoot] = []
        for fam in families:
            sampler = _SAMPLERS[fam]
            # Balance exact (z1_bit, z2_bit) cells whenever per_family is divisible by 4
            if per_family % 4 == 0:
                quads = [q for q in range(4) for _ in range(per_family // 4)]
                rng.shuffle(quads)
            else:
                quads = [rng.randint(0, 3) for _ in range(per_family)]
            for idx, q in enumerate(quads):
                item = sampler(rng, q, global_seen_sigs)
                z1 = int(item["z1_bit"])
                z2 = int(item["z2_bit"])
                z_xor = z1 ^ z2
                y_quad = 2 * z1 + z2
                root_id = f"{split_name}__{fam}__{idx:03d}"
                spec_payload = {
                    "root_id": root_id,
                    "split": split_name,
                    "family": fam,
                    "spec_signature": item["spec_signature"],
                    "gold_answer": item["gold_answer"],
                    "z1_bit": z1,
                    "z2_bit": z2,
                    "z_xor_bit": z_xor,
                    "y_quad": y_quad,
                }
                rows.append(
                    OracleRoot(
                        root_id=root_id,
                        split=split_name,
                        domain=FAMILY_DOMAIN[fam],
                        family=fam,
                        is_seen_family=FAMILY_IS_SEEN[fam],
                        spec_signature=item["spec_signature"],
                        prompt=item["prompt"],
                        gold_answer=item["gold_answer"],
                        z1_bit=z1,
                        z2_bit=z2,
                        z_xor_bit=z_xor,
                        y_quad=y_quad,
                        oracle_details=item["oracle_details"],
                        spec_sha256=sha256_text(canonical_json(spec_payload)),
                    )
                )
        splits[split_name] = rows

    # Hard assertion: zero spec_signature collisions across ALL splits
    all_sigs = [r.spec_signature for rows in splits.values() for r in rows]
    assert len(all_sigs) == len(set(all_sigs)), "Duplicate spec_signature across splits!"
    all_ids = [r.root_id for rows in splits.values() for r in rows]
    assert len(all_ids) == len(set(all_ids)), "Duplicate root_id across splits!"
    return splits


def extract_boxed(text: str) -> str | None:
    """Extract the content of the last \\boxed{...} block, handling nested braces."""
    matches = list(re.finditer(r"\\boxed\s*\{", text))
    if not matches:
        return None
    start = matches[-1].end()
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    if depth != 0:
        return None
    return text[start : i - 1].strip()


def normalize_answer(raw: str, family: str) -> str:
    """Canonicalize an extracted answer for exact family-specific comparison."""
    s = raw.strip()
    # Strip surrounding LaTeX text wrappers e.g. \text{DISPATCH}
    m = re.fullmatch(r"\\(?:text|mathrm|mathbf|texttt)\s*\{(.+)\}", s)
    if m:
        s = m.group(1).strip()
    s = s.replace("\\_", "_").strip(" .`'\"$")
    if family in ("L1_logic_chain", "L2_logic_implication_mux"):
        digits = re.sub(r"[^01]", "", s)
        if len(digits) == 2:
            return digits
        return s
    if family in ("A1_arith_two_step", "A2_arith_affine_shift"):
        m_int = re.search(r"-?\d+", s.replace(",", ""))
        return str(int(m_int.group(0))) if m_int else s
    if family == "S1_storyworld_relay":
        u = re.sub(r"\s+", "_", s.upper())
        if "SAFE" in u and "EXIT" in u:
            return "SAFE_EXIT"
        if "MEASURE" in u:
            return "MEASURE"
        m_sub = re.search(r"SUBMIT[_\s-]*([01]{3})", u)
        if m_sub:
            return f"SUBMIT_{m_sub.group(1)}"
        m_code = re.fullmatch(r"([01]{3})", u)
        if m_code:
            return f"SUBMIT_{m_code.group(1)}"
        return u
    if family == "S2_storyworld_vault":
        u = s.upper()
        for tok in ("DISPATCH", "QUARANTINE", "ESCALATE", "HOLD"):
            if tok in u:
                return tok
        return u
    return s


def fallback_extract(text: str, family: str) -> str | None:
    """Conservative fallback when \\boxed{} is missing, inspected on the final non-empty lines."""
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    tail = "\n".join(lines[-3:]) if lines else ""
    if family in ("L1_logic_chain", "L2_logic_implication_mux"):
        ms = re.findall(r"\b([01]{2})\b", tail)
        return ms[-1] if ms else None
    if family in ("A1_arith_two_step", "A2_arith_affine_shift"):
        ms = re.findall(r"-?\d+", tail)
        return str(int(ms[-1])) if ms else None
    if family == "S1_storyworld_relay":
        u = tail.upper().replace("\\_", "_")
        hits = re.findall(r"SUBMIT[_\s-]*[01]{3}|SAFE[_\s-]*EXIT|MEASURE", u)
        return normalize_answer(hits[-1], family) if hits else None
    if family == "S2_storyworld_vault":
        u = tail.upper()
        hits = re.findall(r"\b(?:DISPATCH|QUARANTINE|ESCALATE|HOLD)\b", u)
        return hits[-1] if hits else None
    return None


def detect_degenerate_loop(text: str) -> bool:
    """Detect repetitive 4-gram collapse in generated output."""
    toks = re.findall(r"\S+", text)
    if len(toks) < 16:
        return False
    ngrams = [tuple(toks[i : i + 4]) for i in range(len(toks) - 3)]
    unique_ratio = len(set(ngrams)) / max(len(ngrams), 1)
    return unique_ratio < 0.45


def verify_generation(text: str, root: OracleRoot) -> dict[str, Any]:
    """Verify a model generation against the exact ground-truth oracle."""
    boxed_raw = extract_boxed(text)
    boxed_present = boxed_raw is not None
    if boxed_raw is not None:
        extracted = normalize_answer(boxed_raw, root.family)
        extract_mode = "boxed"
    else:
        fb = fallback_extract(text, root.family)
        extracted = normalize_answer(fb, root.family) if fb is not None else None
        extract_mode = "fallback" if fb is not None else "none"

    correct = bool(extracted is not None and extracted == root.gold_answer)
    boxed_exact_correct = bool(boxed_present and extracted == root.gold_answer)
    degenerate = detect_degenerate_loop(text)
    return {
        "gold_answer": root.gold_answer,
        "extracted_answer": extracted,
        "extract_mode": extract_mode,
        "boxed_present": boxed_present,
        "correct": correct,
        "behavioral_error": int(not correct),
        "boxed_exact_correct": boxed_exact_correct,
        "degenerate_loop": degenerate,
    }
