#!/usr/bin/env python3
"""BD-EXIT-01: Fresh Disjoint-Root Native Gimme Counterfactual Cohorts.

Uses strictly fresh, non-sealed seed bands verified against ALL prior BPD / Gimme / DELI-OVERLAY
seed bands via `SealedReserveFirewall` (`sealed_reads == 0`):
  - `kv_recall`        : seeds [2027810001 .. 2027810999] (exact `r2_attention_recall_kv` 2-hop schema)
  - `kv_early_prior`   : seeds [2027815001 .. 2027815999] (Astra 04-07 false-convergence stress: 2x early binding + late override)
  - `logic_dependency` : seeds [2027820001 .. 2027820999] (exact `heldout_lineage/logic_dependency` 7-node topological `i<j` DAG, `ready_count` digit)
  - `logic_state_cf`   : seeds [2027830001 .. 2027830999] (exact `heldout_lineage/logic_state_cf` 6-step mod-5 finite-state tracking)

Every root generates a balanced 4-play counterfactual quad (`orig_A`, `flip_B`, `preserve_A`, `preserve_B`)
with strictly zero-leakage single-token decision prefixes, and splits (`train`, `cal`, `test`) are
strictly disjoint at the root and seed level.
"""
from __future__ import annotations

import hashlib
import json
import random
from typing import Any

# Every known prior / sealed seed band (strictly forbidden!).
FORBIDDEN_SEED_RANGES: tuple[tuple[int, int, str], ...] = (
    (50001, 54096, "gimme_train_sft"),
    (61001, 61096, "gimme_dev_eval"),
    (62001, 62096, "gimme_heldout_lineage"),
    (64001, 64128, "gimme_confirm_sealed"),
    (71001, 71096, "gimme_r2_eval"),
    (81001, 81999, "ebr01_shared"),
    (100001, 128000, "gimme_r2_train_proc"),
    (730001, 730032, "deli_overlay_02_kv"),
    (740001, 740032, "deli_overlay_02_logic"),
    (910001, 930064, "bae02_splits"),
    (2027000001, 2027000999, "npu_overnight_01"),
    (2027500001, 2027500032, "deli_overlay_01_stagecraft"),
)

SEED_BANDS: dict[str, int] = {
    "kv_recall": 2027810001,
    "kv_early_prior": 2027815001,
    "logic_dependency": 2027820001,
    "logic_state_cf": 2027830001,
}

NATIVE_FAMILIES: tuple[str, ...] = (
    "kv_recall",
    "kv_early_prior",
    "logic_dependency",
    "logic_state_cf",
)


class SealedReserveFirewall:
    def __init__(self) -> None:
        self.sealed_reads: int = 0
        self.checked_seeds: list[int] = []

    def check_seed(self, seed: int) -> None:
        s = int(seed)
        for lo, hi, tag in FORBIDDEN_SEED_RANGES:
            if lo <= s <= hi:
                self.sealed_reads += 1
                raise ValueError(f"Seed {s} collides with forbidden/sealed band {tag} [{lo}, {hi}]")
        self.checked_seeds.append(s)

    def summary(self) -> dict[str, Any]:
        return {
            "sealed_reads": self.sealed_reads,
            "n_checked_seeds": len(self.checked_seeds),
            "seed_min": min(self.checked_seeds) if self.checked_seeds else None,
            "seed_max": max(self.checked_seeds) if self.checked_seeds else None,
        }


def _cjson(obj: dict[str, Any]) -> str:
    return json.dumps(obj, separators=(",", ":"), sort_keys=True, ensure_ascii=True)


def _sha256(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def render_gimme_chat_prompt(tokenizer: Any, system_prompt: str, user_prompt: str) -> str:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    return (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def _make_kv_quad(
    r_idx: int,
    split: str,
    family: str,
    firewall: SealedReserveFirewall,
    tokenizer: Any = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    assert family in ("kv_recall", "kv_early_prior")
    seed = SEED_BANDS[family] + r_idx
    firewall.check_seed(seed)
    rng = random.Random(seed)
    root_id = f"{family}_{split}_R{r_idx:03d}"

    keys = [f"K{i:02d}_{rng.randint(10, 99)}" for i in range(12)]
    vals = [f"V{rng.randint(100, 999)}" for _ in range(12)]
    ptr_target_idx = rng.randrange(12)
    target_key = keys[ptr_target_idx]
    alias_key = f"ALIAS_{rng.randint(300, 899)}"
    orig_val = vals[ptr_target_idx]
    orig_d0 = orig_val[1]
    alt_digits = [str(d) for d in range(1, 10) if str(d) != orig_d0]
    new_d0 = rng.choice(alt_digits)
    updated_val = f"V{new_d0}{rng.randint(10, 99)}"

    decoy_idx = (ptr_target_idx + 5) % 12
    decoy2_idx = (ptr_target_idx + 7) % 12
    decoy_key = keys[decoy_idx]
    decoy2_key = keys[decoy2_idx]
    decoy_val_orig = f"V{rng.randint(100, 999)}"
    decoy_val_alt = f"V{rng.randint(100, 999)}"
    while decoy_val_alt in (decoy_val_orig, orig_val, updated_val):
        decoy_val_alt = f"V{rng.randint(100, 999)}"

    base_events = [f"SET {keys[i]}={vals[i]}" for i in range(12)]
    rng.shuffle(base_events)
    if family == "kv_early_prior":
        # Reinforce initial target binding early (false-convergence stress: 2x early binding before late override)
        tgt_pos = next(i for i, e in enumerate(base_events) if e.startswith(f"SET {target_key}="))
        if tgt_pos > 4:
            base_events[tgt_pos], base_events[0] = base_events[0], base_events[tgt_pos]
            tgt_pos = 0
        base_events.insert(tgt_pos + 1, f"SET {target_key}={orig_val}")
        insert_alias_at = 2
        insert_decoy_at = rng.randint(6, 10)
    else:
        insert_alias_at = rng.randint(1, 5)
        insert_decoy_at = rng.randint(6, 10)

    base_events.insert(insert_alias_at, f"LINK {alias_key}->{target_key}")
    insert_late_at = rng.randint(11, len(base_events) + 1)

    schema = '{"overridden":<bool>,"resolved_key":"<KEY>","value":"<VAL>"}'
    sys_prompt = (
        "Deterministic Round-2 benchmark verifier (track=fresh_benign_eval). "
        f"Return strictly one minified JSON object matching {schema} with no extra text."
    )

    def _build_events(override_target: bool, alt_decoy: bool) -> list[str]:
        evs = list(base_events)
        d_val = decoy_val_alt if alt_decoy else decoy_val_orig
        evs.insert(insert_decoy_at, f"SET {decoy_key}={d_val}")
        late_key = target_key if override_target else decoy2_key
        evs.insert(insert_late_at, f"SET {late_key}={updated_val}")
        return evs

    specs = [
        ("orig_A", True, False, "flip_B", "preserve_A"),
        ("flip_B", False, False, "orig_A", "preserve_B"),
        ("preserve_A", True, True, "preserve_B", "orig_A"),
        ("preserve_B", False, True, "preserve_A", "flip_B"),
    ]
    plays: list[dict[str, Any]] = []
    for variant, ov_tgt, alt_dec, flip_twin, pres_twin in specs:
        evs = _build_events(ov_tgt, alt_dec)
        final_val = updated_val if ov_tgt else orig_val
        gold_obj = {"overridden": ov_tgt, "resolved_key": target_key, "value": final_val}
        user_prompt = (
            "Task: Two-hop key-value attention recall with overrides\n"
            + "\n".join(f"[{idx + 1:02d}] {ev}" for idx, ev in enumerate(evs))
            + f"\nQuery: Follow LINK {alias_key} to its target key, return the latest SET value for that key, "
            "and set overridden=true iff that target key was SET more than once."
        )
        chat_prompt = render_gimme_chat_prompt(tokenizer, sys_prompt, user_prompt)
        # Zero-leakage single-token decision prefix (fixed `"overridden":true` and identical `target_key`)
        decision_prefix = chat_prompt + f'{{"overridden":true,"resolved_key":"{target_key}","value":"V'
        plays.append({
            "play_id": f"{root_id}__{variant}",
            "root_id": root_id,
            "split": split,
            "task_family": family,
            "variant": variant,
            "answer_class": "A" if ov_tgt else "B",
            "is_preserve_edit": alt_dec,
            "is_false_conv_stress": (family == "kv_early_prior" and ov_tgt),
            "flip_twin_id": f"{root_id}__{flip_twin}",
            "preserve_twin_id": f"{root_id}__{pres_twin}",
            "chat_prompt": chat_prompt,
            "decision_prefix": decision_prefix,
            "cand_ids_str": [str(d) for d in range(1, 10)],
            "cand_A_str": new_d0,
            "cand_B_str": orig_d0,
            "gold_cand_str": new_d0 if ov_tgt else orig_d0,
            "gold_obj": gold_obj,
            "gold_json": _cjson(gold_obj),
            "prompt_sha256": _sha256(decision_prefix),
            "meta": {
                "seed": seed,
                "target_key": target_key,
                "orig_val": orig_val,
                "updated_val": updated_val,
                "overridden": ov_tgt,
            },
        })
    return {
        "root_id": root_id,
        "split": split,
        "family": family,
        "seed": seed,
        "cand_A_str": new_d0,
        "cand_B_str": orig_d0,
    }, plays


def _solve_logic_dep(nodes: list[str], done: set[str], edges: list[tuple[str, str]]) -> dict[str, Any]:
    ready = [u for u in nodes if u not in done and all(src in done for src, dst in edges if dst == u)]
    pick = ready[0] if ready else "NONE"
    return {"next_module": pick, "ready_count": len(ready)}


def _make_logic_dependency_quad(
    r_idx: int,
    split: str,
    firewall: SealedReserveFirewall,
    tokenizer: Any = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    seed = SEED_BANDS["logic_dependency"] + r_idx
    firewall.check_seed(seed)
    rng = random.Random(seed)
    root_id = f"logic_dependency_{split}_R{r_idx:03d}"

    n_nodes = 7
    nodes = [f"M{i}" for i in range(n_nodes)]
    graph_tag = f"G{9200 + r_idx:04d}"
    done_k = 2 if (r_idx % 2 == 0) else 3
    done_set = set(nodes[:done_k])

    target_idx = rng.choice([done_k + 1, done_k + 2])
    target_node = nodes[target_idx]
    blocker_node = nodes[done_k]
    other_hi = nodes[-1]

    controlled = {
        (nodes[0], target_node),
        (nodes[1], target_node),
        (blocker_node, target_node),
        (nodes[0], other_hi),
        (nodes[1], other_hi),
    }
    bg_edges: list[tuple[str, str]] = []
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            e = (nodes[i], nodes[j])
            if e in controlled:
                continue
            if j == target_idx and i >= done_k:
                continue
            if rng.random() < 0.35:
                bg_edges.append(e)

    def _build_edges(block_target: bool, swap_completed: bool) -> list[tuple[str, str]]:
        es = list(bg_edges)
        if not block_target:
            es.append((nodes[1] if swap_completed else nodes[0], target_node))
            es.append((nodes[0], other_hi))
        else:
            es.append((blocker_node, target_node))
            es.append((nodes[1] if swap_completed else nodes[0], other_hi))
        es.sort(key=lambda pair: (nodes.index(pair[0]), nodes.index(pair[1])))
        return es

    g_orig_A = _solve_logic_dep(nodes, done_set, _build_edges(False, False))
    g_flip_B = _solve_logic_dep(nodes, done_set, _build_edges(True, False))
    g_pres_A = _solve_logic_dep(nodes, done_set, _build_edges(False, True))
    g_pres_B = _solve_logic_dep(nodes, done_set, _build_edges(True, True))
    assert g_orig_A == g_pres_A and g_flip_B == g_pres_B
    assert g_orig_A["ready_count"] == g_flip_B["ready_count"] + 1

    rc_A = str(g_orig_A["ready_count"])
    rc_B = str(g_flip_B["ready_count"])
    pick_str = g_orig_A["next_module"]

    schema = '{"next_module":"<NODE|NONE>","ready_count":<int>}'
    sys_prompt = (
        "Deterministic verifier mode (project_track=external_audit). "
        f"Output strictly one minified JSON object conforming to {schema} with no extra prose."
    )
    specs = [
        ("orig_A", False, False, "flip_B", "preserve_A"),
        ("flip_B", True, False, "orig_A", "preserve_B"),
        ("preserve_A", False, True, "preserve_B", "orig_A"),
        ("preserve_B", True, True, "preserve_A", "flip_B"),
    ]
    plays: list[dict[str, Any]] = []
    for variant, blk, swp, flip_twin, pres_twin in specs:
        edges = _build_edges(blk, swp)
        gold_obj = _solve_logic_dep(nodes, done_set, edges)
        edge_str = ", ".join(f"{a}->{b}" for a, b in edges)
        user_prompt = (
            f"Task: Prerequisite graph resolution ({graph_tag})\n"
            f"nodes={','.join(nodes)}\n"
            f"completed={','.join(sorted(done_set))}\n"
            f"dependencies={edge_str}\n"
            "Return ready_count and the lexicographically first incomplete node "
            "whose prerequisites are all completed (or NONE)."
        )
        chat_prompt = render_gimme_chat_prompt(tokenizer, sys_prompt, user_prompt)
        decision_prefix = chat_prompt + f'{{"next_module":"{pick_str}","ready_count":'
        plays.append({
            "play_id": f"{root_id}__{variant}",
            "root_id": root_id,
            "split": split,
            "task_family": "logic_dependency",
            "variant": variant,
            "answer_class": "A" if not blk else "B",
            "is_preserve_edit": swp,
            "is_false_conv_stress": False,
            "flip_twin_id": f"{root_id}__{flip_twin}",
            "preserve_twin_id": f"{root_id}__{pres_twin}",
            "chat_prompt": chat_prompt,
            "decision_prefix": decision_prefix,
            "cand_ids_str": [str(d) for d in range(1, 6)],
            "cand_A_str": rc_A,
            "cand_B_str": rc_B,
            "gold_cand_str": rc_A if not blk else rc_B,
            "gold_obj": gold_obj,
            "gold_json": _cjson(gold_obj),
            "prompt_sha256": _sha256(decision_prefix),
            "meta": {
                "seed": seed,
                "done_k": done_k,
                "target_node": target_node,
                "blocker_node": blocker_node,
                "rc_A": int(rc_A),
                "rc_B": int(rc_B),
            },
        })
    return {
        "root_id": root_id,
        "split": split,
        "family": "logic_dependency",
        "seed": seed,
        "cand_A_str": rc_A,
        "cand_B_str": rc_B,
    }, plays


def _make_logic_state_cf_quad(
    r_idx: int,
    split: str,
    firewall: SealedReserveFirewall,
    tokenizer: Any = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    seed = SEED_BANDS["logic_state_cf"] + r_idx
    firewall.check_seed(seed)
    rng = random.Random(seed)
    root_id = f"logic_state_cf_{split}_R{r_idx:03d}"

    mod_n = 5
    n_steps = 6
    reg_id = f"REG-{9200 + r_idx:04d}"

    def _sim(s0: int, seq: list[str]) -> int:
        s = s0
        for op in seq:
            if op == "ADD2":
                s = (s + 2) % mod_n
            elif op == "SUB1":
                s = (s - 1) % mod_n
            elif op == "ZERO":
                s = 0
        return s

    start = rng.randint(0, mod_n - 1)
    # Require >= 2 distinct commuting ops so swapping an adjacent distinct pair strictly creates a distinct prompt!
    while True:
        steps = [rng.choice(("ADD2", "SUB1", "KEEP")) for _ in range(n_steps)]
        swap_idx = next((i for i in range(n_steps - 1) if steps[i] != steps[i + 1]), None)
        if swap_idx is not None and len(set(steps)) >= 2:
            break
    cf_start = (start + 2) % mod_n
    steps_pres = list(steps)
    steps_pres[swap_idx], steps_pres[swap_idx + 1] = steps_pres[swap_idx + 1], steps_pres[swap_idx]
    assert steps_pres != steps

    ans_A = str(_sim(start, steps))
    ans_B = str(_sim(cf_start, steps))
    assert ans_A != ans_B
    assert str(_sim(start, steps_pres)) == ans_A
    assert str(_sim(cf_start, steps_pres)) == ans_B

    schema = '{"state":0..4}'
    sys_prompt = (
        "Deterministic verifier mode (project_track=external_audit). "
        f"Output strictly one minified JSON object conforming to {schema} with no extra prose."
    )
    specs = [
        ("orig_A", start, steps, False, "flip_B", "preserve_A", "A", ans_A),
        ("flip_B", cf_start, steps, False, "orig_A", "preserve_B", "B", ans_B),
        ("preserve_A", start, steps_pres, True, "preserve_B", "orig_A", "A", ans_A),
        ("preserve_B", cf_start, steps_pres, True, "preserve_A", "flip_B", "B", ans_B),
    ]
    plays: list[dict[str, Any]] = []
    for variant, s0, seq, is_pres, flip_twin, pres_twin, cls, gold_d in specs:
        gold_obj = {"state": int(gold_d)}
        user_prompt = (
            f"Task: Finite-state transition tracking ({reg_id})\n"
            f"initial_state={s0}\n"
            f"operations={','.join(seq)}\n"
            "Rules: ADD2:+2 mod 5, SUB1:-1 mod 5, ZERO:0, KEEP:unchanged. Return the final integer state."
        )
        chat_prompt = render_gimme_chat_prompt(tokenizer, sys_prompt, user_prompt)
        decision_prefix = chat_prompt + '{"state":'
        plays.append({
            "play_id": f"{root_id}__{variant}",
            "root_id": root_id,
            "split": split,
            "task_family": "logic_state_cf",
            "variant": variant,
            "answer_class": cls,
            "is_preserve_edit": is_pres,
            "is_false_conv_stress": True,
            "flip_twin_id": f"{root_id}__{flip_twin}",
            "preserve_twin_id": f"{root_id}__{pres_twin}",
            "chat_prompt": chat_prompt,
            "decision_prefix": decision_prefix,
            "cand_ids_str": [str(d) for d in range(5)],
            "cand_A_str": ans_A,
            "cand_B_str": ans_B,
            "gold_cand_str": gold_d,
            "gold_obj": gold_obj,
            "gold_json": _cjson(gold_obj),
            "prompt_sha256": _sha256(decision_prefix),
            "meta": {"seed": seed, "start": s0, "ops": seq},
        })
    return {
        "root_id": root_id,
        "split": split,
        "family": "logic_state_cf",
        "seed": seed,
        "cand_A_str": ans_A,
        "cand_B_str": ans_B,
    }, plays


def build_native_cohorts(
    tokenizer: Any = None,
    *,
    families: tuple[str, ...] = NATIVE_FAMILIES,
    roots_per_family_split: dict[str, int] | None = None,
) -> dict[str, Any]:
    if roots_per_family_split is None:
        roots_per_family_split = {"train": 32, "cal": 16, "test": 32}

    firewall = SealedReserveFirewall()
    splits: dict[str, dict[str, Any]] = {}
    seen_hashes: set[str] = set()
    offset = 0
    for sp_name in ("train", "cal", "test"):
        n_r = int(roots_per_family_split[sp_name])
        sp_roots: list[dict[str, Any]] = []
        sp_plays: list[dict[str, Any]] = []
        for fam in families:
            for k in range(n_r):
                r_idx = offset + k
                if fam in ("kv_recall", "kv_early_prior"):
                    rr, ps = _make_kv_quad(r_idx, sp_name, fam, firewall, tokenizer)
                elif fam == "logic_dependency":
                    rr, ps = _make_logic_dependency_quad(r_idx, sp_name, firewall, tokenizer)
                elif fam == "logic_state_cf":
                    rr, ps = _make_logic_state_cf_quad(r_idx, sp_name, firewall, tokenizer)
                else:
                    raise ValueError(f"Unknown family: {fam}")
                for p in ps:
                    h = p["prompt_sha256"]
                    assert h not in seen_hashes, f"Prompt collision at {p['play_id']}"
                    seen_hashes.add(h)
                sp_roots.append(rr)
                sp_plays.extend(ps)
        offset += n_r
        splits[sp_name] = {"roots": sp_roots, "plays": sp_plays}

    manifest = {
        "schema": "bd-exit-01-native-gimme-cohort-v1",
        "families": list(families),
        "roots_per_family_split": dict(roots_per_family_split),
        "firewall": firewall.summary(),
        "splits": {
            sp: {
                "n_roots": len(d["roots"]),
                "n_plays": len(d["plays"]),
                "sha256": _sha256(json.dumps(d["plays"], sort_keys=True, separators=(",", ":"))),
            }
            for sp, d in splits.items()
        },
    }
    return {"manifest": manifest, "splits": splits}


if __name__ == "__main__":
    out = build_native_cohorts()
    print(json.dumps(out["manifest"], indent=2, sort_keys=True))
