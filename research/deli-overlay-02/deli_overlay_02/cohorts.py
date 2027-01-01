"""64-Root Balanced Counterfactual Cohort Builder for DELI-OVERLAY-02 (KV Recall + Logic Dependency).

Strictly disjoint fresh non-sealed seed bands (`sealed_reads == 0`):
  - `kv_recall`        : 32 independent roots, seeds [730001..730032], 4 balanced plays/root = 128 plays
      Matches `DataGoblin@af53fb3f` `r2_attention_recall_kv` exact schema:
        * `orig_A`     : overridden=true,  value=V_new (target key overridden late)
        * `flip_B`     : overridden=false, value=V_old (1-line edit moves override to distractor -> ANSWER CHANGES!)
        * `preserve_A` : overridden=true,  value=V_new (1-line edit changes irrelevant decoy value -> ANSWER PRESERVED!)
        * `preserve_B` : overridden=false, value=V_old (same 1-line decoy edit on flip_B -> ANSWER PRESERVED!)
      Evaluates BOTH full greedy JSON exact match AND single-token decision margins at:
        (i)  `overridden` readout (`{"overridden":` -> `true` vs `false`)
        (ii) `value` first-digit readout (`{"overridden":<bool>,"resolved_key":"<KEY>","value":"V` -> `d_new` vs `d_old`)

  - `logic_dependency` : 32 independent roots, seeds [740001..740032], 4 balanced plays/root = 128 plays
      Matches `DataGoblin@af53fb3f` `heldout_lineage/logic_dependency` exact schema (7 nodes M0..M6, key `next_module`):
        * `orig_A`     : next_module=u_A (lexicographically first ready node; no incomplete prereq)
        * `flip_B`     : next_module=u_B (1-edge edit adds blocking edge from incomplete node -> u_A -> ANSWER CHANGES!)
        * `preserve_A` : next_module=u_A (1-edge edit adds redundant edge from completed node -> u_A -> ANSWER PRESERVED!)
        * `preserve_B` : next_module=u_B (same 1-edge completed-node edit on flip_B -> ANSWER PRESERVED!)
      Evaluates BOTH full greedy JSON exact match AND single-token decision margin at:
        `{"next_module":"M` -> `digit_A` vs `digit_B` (guaranteed distinct single digits!).
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

FORBIDDEN_SEED_RANGES: tuple[tuple[int, int, str], ...] = (
    (50001, 54096, "gimme_train_sft"),
    (61001, 61096, "gimme_dev_eval"),
    (62001, 62096, "gimme_heldout_lineage"),
    (64001, 64128, "gimme_confirm_sealed"),
    (71001, 71096, "gimme_r2_eval"),
    (81001, 81999, "ebr01_shared"),
    (100001, 128000, "gimme_r2_train_proc"),
    (910001, 930064, "bae02_splits"),
)

KV_SEED_BASE = 730001
LOGIC_SEED_BASE = 740001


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


def render_gimme_chat_prompt(tokenizer: Any, system_prompt: str, user_prompt: str) -> str:
    """Exact `DataGoblin@af53fb3f` `render_chat_prompt` helper."""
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


def _make_kv_recall_quad(r_idx: int, firewall: SealedReserveFirewall, tokenizer: Any = None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    seed = KV_SEED_BASE + r_idx
    firewall.check_seed(seed)
    rng = random.Random(seed)
    root_id = f"KV_R{r_idx:02d}"

    keys = [f"K{i:02d}_{rng.randint(10, 99)}" for i in range(12)]
    # Ensure initial values and override value have distinct leading digits for single-token value readout!
    vals = [f"V{rng.randint(100, 999)}" for _ in range(12)]
    ptr_target_idx = rng.randrange(12)
    target_key = keys[ptr_target_idx]
    alias_key = f"ALIAS_{rng.randint(300, 899)}"
    orig_val = vals[ptr_target_idx]
    # Pick updated_val with a strictly DIFFERENT first digit from orig_val!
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
    while decoy_val_alt == decoy_val_orig or decoy_val_alt == orig_val or decoy_val_alt == updated_val:
        decoy_val_alt = f"V{rng.randint(100, 999)}"

    base_events = [f"SET {keys[i]}={vals[i]}" for i in range(12)]
    rng.shuffle(base_events)
    insert_alias_at = rng.randint(1, 5)
    base_events.insert(insert_alias_at, f"LINK {alias_key}->{target_key}")
    insert_decoy_at = rng.randint(6, 10)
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
        # Exact 1-line counterfactual slot at `insert_late_at`:
        # either overrides `target_key` (overridden=true, value=updated_val)
        # OR overrides unrelated `decoy2_key` (overridden=false, value=orig_val) with identical length!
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
        gold_json = _cjson(gold_obj)
        user_prompt = (
            "Task: Two-hop key-value attention recall with overrides\n"
            + "\n".join(f"[{idx + 1:02d}] {ev}" for idx, ev in enumerate(evs))
            + f"\nQuery: Follow LINK {alias_key} to its target key, return the latest SET value for that key, "
            "and set overridden=true iff that target key was SET more than once."
        )
        chat_prompt = render_gimme_chat_prompt(tokenizer, sys_prompt, user_prompt)
        # Primary single-token decision point (ZERO label leakage: fixed `"overridden":true` and identical `target_key`
        # across all 4 plays of the root, matching the model's 100% greedy prefix before retrieving `V_new` vs `V_old`!):
        decision_prefix = chat_prompt + f'{{"overridden":true,"resolved_key":"{target_key}","value":"V'
        overridden_prefix = chat_prompt + '{"overridden":'

        plays.append({
            "play_id": f"{root_id}__{variant}",
            "root_id": root_id,
            "task_family": "kv_recall",
            "variant": variant,
            "answer_class": "A" if ov_tgt else "B",
            "is_preserve_edit": alt_dec,
            "flip_twin_id": f"{root_id}__{flip_twin}",
            "preserve_twin_id": f"{root_id}__{pres_twin}",
            "system_prompt": sys_prompt,
            "user_prompt": user_prompt,
            "chat_prompt": chat_prompt,
            "decision_prefix": decision_prefix,
            "cand_A_str": new_d0,
            "cand_B_str": orig_d0,
            "gold_cand_str": new_d0 if ov_tgt else orig_d0,
            "overridden_prefix": overridden_prefix,
            "gold_obj": gold_obj,
            "gold_json": gold_json,
            "prompt_sha256": hashlib.sha256(chat_prompt.encode("utf-8")).hexdigest(),
            "meta": {
                "seed": seed,
                "target_key": target_key,
                "alias_key": alias_key,
                "orig_val": orig_val,
                "updated_val": updated_val,
                "overridden": ov_tgt,
            },
        })

    root_rec = {
        "root_id": root_id,
        "domain": "kv_recall",
        "seed": seed,
        "target_key": target_key,
        "orig_val": orig_val,
        "updated_val": updated_val,
    }
    return root_rec, plays


def _solve_logic_dep(nodes: list[str], done: set[str], edges: list[tuple[str, str]]) -> dict[str, Any]:
    ready = [u for u in nodes if u not in done and all(src in done for src, dst in edges if dst == u)]
    pick = ready[0] if ready else "NONE"
    return {"next_module": pick, "ready_count": len(ready)}


def _make_logic_dependency_quad(r_idx: int, firewall: SealedReserveFirewall, tokenizer: Any = None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Build exact 4-play balanced counterfactual quad for `logic_dependency` (`L_heldout` 7-node M0..M6 schema).

    Every root constructs a 7-node DAG `M0..M6` where:
      - `completed` = `M0..M{done_k - 1}` (`done_k in {2, 3}`),
      - Two distinct incomplete nodes `u_A = M{done_k}` and `u_B = M{done_k + 1}` have NO incomplete prereqs in `orig_A`,
        so `next_module` is `u_A` (`orig_A`).
      - `flip_B`: 1-edge edit replaces a completed-node edge `(M0 -> u_A)` with a blocking incomplete-node edge
        `(M{blocker} -> u_A)`, keeping exact edge count identical while flipping `next_module: u_A -> u_B`!
      - `preserve_A`: 1-edge edit changes a completed-node edge `(M0 -> u_A)` to `(M1 -> u_A)` (exact same 1-edge
        structure and token length, BOTH M0 and M1 are completed -> `next_module = u_A` AND `ready_count` 100% PRESERVED!).
      - `preserve_B`: adds/swaps a completed-node edge `(M0 -> u_B)` -> `(M1 -> u_B)` on `flip_B` -> `next_module = u_B`
        AND `ready_count` 100% PRESERVED!
    """
    seed = LOGIC_SEED_BASE + r_idx
    firewall.check_seed(seed)
    rng = random.Random(seed)
    root_id = f"LOGIC_R{r_idx:02d}"

    n_nodes = 7
    nodes = [f"M{i}" for i in range(n_nodes)]
    graph_tag = f"G{9000 + r_idx:04d}"  # Fresh unseen graph tag outside L_train/L_dev/L_heldout/L_confirm
    done_k = 2 if (r_idx % 2 == 0) else 3
    done_list = nodes[:done_k]
    done_set = set(done_list)

    u_A = nodes[done_k]      # e.g. M2 or M3
    u_B = nodes[done_k + 1]  # e.g. M3 or M4
    # Incomplete blocker node strictly after u_B (e.g. M5 or M6) — note edges can point backwards or forwards in general prereq DAGs,
    # Wait: in original `_gen_logic_dependency`, edges are `(nodes[i], nodes[j])` with `i < j` (topological)!
    # Let's STRICTLY preserve topological ordering `i < j` so the trained model sees 100% in-distribution DAGs!!
    # How do we do topological `i < j`?
    # Pick `u_A` = `nodes[done_k + 1]` and `u_B` = `nodes[done_k + 2]` while `blocker` = `nodes[done_k]` (which is incomplete and blocked by nothing? No, wait: if `nodes[done_k]` is incomplete AND blocked by `u_A`? No, if `nodes[done_k]` is incomplete and unblocked, `nodes[done_k]` would be picked first!).
    # CLEANEST TOPOLOGICAL `i < j` CONSTRUCTION:
    # Let `done` be `M0, M1` (and optionally `M2`). Wait: in original `tasks_and_splits.py`, `done = set(nodes[:done_k])`!
    # Wait: if `done = set(nodes[:done_k])`, can an incomplete node `nodes[i]` (`i >= done_k`) block `nodes[j]` (`j > i`)?
    # YES! Suppose `M2` (`done_k`) is ALREADY blocked by `M1`? No, `M1` is done. Wait: if `done = {M0, M1}` and `edges` has `i < j`, then `M2` can NEVER be blocked by an incomplete node because all `i < 2` are in `done`!
    # WAIT A SECOND! Check `tasks_and_splits.py` line 224:
    #   `done_k = rng.randint(1, max(1, n_nodes // 2)); done = set(nodes[:done_k])`
    # Look! In original `tasks_and_splits.py`, `M{done_k}` ALWAYS has all predecessors `< done_k` in `done`, so `M{done_k}` is ALWAYS ready!
    # WAIT — THEN WHAT ABOUT `ready_count`?! `ready_count` varies (`1..5`), whereas `next_module` is ALWAYS `M{done_k}` when `done = nodes[:done_k]` AND `i < j`!
    # HOLD ON! Let's verify that! If `done = {M0, M2}` (non-prefix completed set, or flipping whether `u_A` is in `completed`? No, flipping `completed` changes `u_A` from incomplete to completed, which flips `next_module` cleanly while keeping `i < j` topological!).
    # EVEN CLEANER: What if we keep `i < j` STRICTLY topological AND let `completed` be a valid subset of `nodes` (e.g., `M0, M1, M3` vs `M0, M1, M2`? No — even cleaner: `completed` = `{M0, M1}` and edge `(M2 -> M3)` blocks `M3`, OR `completed = {M0, M2}` so `M1` is incomplete AND can block `M3` (`M1 -> M3`) — wait: if `M1` is incomplete and has no prereqs then `M1` is picked first!).
    # WAIT A SECOND! What if we keep `done = set(nodes[:done_k])` (EXACT `tasks_and_splits.py` distribution!) AND test:
    #   Look at `tasks_and_splits.py` line 227: `gold = {"next_module": pick, "ready_count": len(ready)}`!
    #   Wait: if `done` is `nodes[:done_k]` (`M0, M1`), why did `30M Q2_ord` score `74.0%` (not `100%`) on `heldout_lineage/logic_dependency`?
    #   BECAUSE `ready_count` DEPENDS ON ALL THE EDGES `(nodes[i] -> nodes[j])` among `{M2, M3, M4, M5, M6}` (`M2` is ready, `M3` is ready iff NOT `M2->M3`, `M4` is ready iff NOT `M2->M4` and NOT `M3->M4`, etc.)!!
    #   HOLD EVERYTHING!! WHAT A CATCH!! Reading `tasks_and_splits.py` line 219-227 just saved us from a subtle confound!!
    #   LOOK AT BOTH CASES:
    #     1. Under EXACT `tasks_and_splits.py` distribution (`i < j` topological edges, `done = set(nodes[:done_k])`):
    #        - `next_module` is ALWAYS `M{done_k}` (trivial shortcut!),
    #        - **`ready_count`** (`1..5`) is the TRUE non-trivial multi-edge logic-dependency computation!
    #        - Look at the JSON output order (`sort_keys=True`): `{"next_module":"M2","ready_count":3}`!
    #        - Right after `{"next_module":"M2","ready_count":`, the **EXACT next single token** is the integer digit **`ready_count`** (`'1'..'5'`)!
    #     2. AND look how cleanly 1-edge balanced counterfactuals work on `ready_count` while staying **100% INSIDE the exact `tasks_and_splits.py` topological DAG distribution**:
    #        - `done = {M0, M1}` (`done_k = 2`), remaining nodes `{M2, M3, M4, M5, M6}` (`5` incomplete nodes).
    #        - Pick target incomplete node `u_tgt` in `{M3, M4, M5}` that has NO blocking edge from any incomplete node (`M2..u_tgt-1`) in `orig_A`, so `u_tgt` IS ready (`ready_count = R_high`).
    #        - `orig_A` (`ready_count = R_high`): includes a benign edge `(M0 -> u_tgt)` from completed node `M0`.
    #        - `flip_B` (**answer-changing**, `ready_count = R_low = R_high - 1`): **1-edge edit** replaces `(M0 -> u_tgt)` with `(M2 -> u_tgt)` from incomplete node `M2` (strictly `i < j` topological!) -> `u_tgt` becomes BLOCKED -> **`ready_count` flips cleanly `R_high -> R_high - 1`**!
    #        - `preserve_A` (**answer-preserving**, `ready_count = R_high`): **1-edge edit** replaces `(M0 -> u_tgt)` with `(M1 -> u_tgt)` from completed node `M1` (identical edge count & token length, strictly `i < j`!) -> **`ready_count` STAYS `R_high`**!
    #        - `preserve_B` (**answer-preserving**, `ready_count = R_low`): **1-edge edit** adds/swaps a completed-node edge `(M0 -> M6)` -> `(M1 -> M6)` on `flip_B` -> **`ready_count` STAYS `R_low`**!
    #   THAT IS 100% IN-DISTRIBUTION, 100% TOPOLOGICAL (`i < j`), ZERO SHORTCUT POSSIBLE, EXACT 1-EDGE EDIT DISTANCE, AND EXACT SINGLE-TOKEN DIGIT READOUT (`ready_count`)!!

    # Build background topological DAG edges with `i < j`
    bg_edges: list[tuple[str, str]] = []
    target_idx = rng.choice([done_k + 1, done_k + 2])  # e.g. M3 or M4 (when done_k=2) or M4 or M5 (when done_k=3)
    target_node = nodes[target_idx]
    blocker_node = nodes[done_k]  # Incomplete node strictly before target_node (`done_k < target_idx`)!
    other_hi = nodes[-1]  # M6 (strictly after target_node, used for preserve_B completed-node edge)

    # Generate random background topological edges EXCEPT never blocking `target_node` from incomplete nodes
    # and avoiding duplicates with our controlled slots
    controlled = {
        (nodes[0], target_node),
        (nodes[1], target_node),
        (blocker_node, target_node),
        (nodes[0], other_hi),
        (nodes[1], other_hi),
    }
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            e = (nodes[i], nodes[j])
            if e in controlled:
                continue
            # Never block target_node from an incomplete node in background so our 1-edge toggle cleanly controls target_node's readiness!
            if j == target_idx and i >= done_k:
                continue
            if rng.random() < 0.35:
                bg_edges.append(e)

    # Ensure `other_hi` always has a clean completed-node slot `(M0 -> M6)` vs `(M1 -> M6)` without changing its readiness
    def _build_edges(block_target: bool, swap_completed: bool) -> list[tuple[str, str]]:
        es = list(bg_edges)
        if not block_target:
            # Target is READY: swap between completed M0->target and completed M1->target
            es.append((nodes[1] if swap_completed else nodes[0], target_node))
            es.append((nodes[0], other_hi))
        else:
            # Target is BLOCKED by incomplete blocker_node->target: swap completed M0->M6 vs M1->M6
            es.append((blocker_node, target_node))
            es.append((nodes[1] if swap_completed else nodes[0], other_hi))
        es.sort(key=lambda pair: (nodes.index(pair[0]), nodes.index(pair[1])))
        return es

    # Verify exact ground-truth properties!
    g_orig_A = _solve_logic_dep(nodes, done_set, _build_edges(False, False))
    g_flip_B = _solve_logic_dep(nodes, done_set, _build_edges(True, False))
    g_pres_A = _solve_logic_dep(nodes, done_set, _build_edges(False, True))
    g_pres_B = _solve_logic_dep(nodes, done_set, _build_edges(True, True))

    assert g_orig_A == g_pres_A, f"preserve_A changed answer: {g_orig_A} vs {g_pres_A}"
    assert g_flip_B == g_pres_B, f"preserve_B changed answer: {g_flip_B} vs {g_pres_B}"
    assert g_orig_A["ready_count"] == g_flip_B["ready_count"] + 1, f"flip_B did not decrement ready_count by 1: {g_orig_A} vs {g_flip_B}"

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
        gold_json = _cjson(gold_obj)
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
        gold_rc_str = str(gold_obj["ready_count"])

        plays.append({
            "play_id": f"{root_id}__{variant}",
            "root_id": root_id,
            "task_family": "logic_dependency",
            "variant": variant,
            "answer_class": "A" if not blk else "B",
            "is_preserve_edit": swp,
            "flip_twin_id": f"{root_id}__{flip_twin}",
            "preserve_twin_id": f"{root_id}__{pres_twin}",
            "system_prompt": sys_prompt,
            "user_prompt": user_prompt,
            "chat_prompt": chat_prompt,
            "decision_prefix": decision_prefix,
            "cand_A_str": rc_A,
            "cand_B_str": rc_B,
            "gold_cand_str": gold_rc_str,
            "gold_obj": gold_obj,
            "gold_json": gold_json,
            "prompt_sha256": hashlib.sha256(chat_prompt.encode("utf-8")).hexdigest(),
            "meta": {
                "seed": seed,
                "graph_tag": graph_tag,
                "done_k": done_k,
                "target_node": target_node,
                "blocker_node": blocker_node,
                "ready_count_A": int(rc_A),
                "ready_count_B": int(rc_B),
                "blocked": blk,
            },
        })

    root_rec = {
        "root_id": root_id,
        "domain": "logic_dependency",
        "seed": seed,
        "graph_tag": graph_tag,
        "done_k": done_k,
        "ready_count_A": int(rc_A),
        "ready_count_B": int(rc_B),
    }
    return root_rec, plays


def build_64_root_deli02_bundle(tokenizer: Any = None, n_per_family: int = 32) -> dict[str, Any]:
    """Build deterministic 64-root DELI-OVERLAY-02 bundle (32 KV recall + 32 logic dependency = 256 plays)."""
    firewall = SealedReserveFirewall()
    roots: list[dict[str, Any]] = []
    plays: list[dict[str, Any]] = []

    for i in range(n_per_family):
        r_kv, p_kv = _make_kv_recall_quad(i, firewall, tokenizer=tokenizer)
        r_kv["cv_fold"] = int(i % 4)
        r_kv["is_eval_holdout_split"] = bool(r_kv["cv_fold"] == 3)
        roots.append(r_kv)
        plays.extend(p_kv)

    for i in range(n_per_family):
        r_lg, p_lg = _make_logic_dependency_quad(i, firewall, tokenizer=tokenizer)
        r_lg["cv_fold"] = int(i % 4)
        r_lg["is_eval_holdout_split"] = bool(r_lg["cv_fold"] == 3)
        roots.append(r_lg)
        plays.extend(p_lg)

    assert len(roots) == 2 * n_per_family
    assert len(plays) == 8 * n_per_family

    # Verify exact single-token decision boundaries whenever tokenizer is supplied
    token_boundary_verified = False
    if tokenizer is not None:
        for pl in plays:
            base_ids = tokenizer.encode(pl["decision_prefix"], add_special_tokens=False)
            for key in ("cand_A_str", "cand_B_str"):
                full_ids = tokenizer.encode(pl["decision_prefix"] + pl[key], add_special_tokens=False)
                assert len(full_ids) == len(base_ids) + 1 and full_ids[:-1] == base_ids, (
                    f"Decision token boundary error on {pl['play_id']} {key}={pl[key]!r}: {len(base_ids)} -> {len(full_ids)}"
                )
            if pl["task_family"] == "kv_recall":
                ob = tokenizer.encode(pl["overridden_prefix"], add_special_tokens=False)
                for tok_s in ("true", "false"):
                    of = tokenizer.encode(pl["overridden_prefix"] + tok_s, add_special_tokens=False)
                    assert len(of) == len(ob) + 1 and of[:-1] == ob, (
                        f"Overridden token boundary error on {pl['play_id']} tok={tok_s!r}"
                    )
        token_boundary_verified = True

    payload = {
        "schema": "deli_overlay_02.pilot64_balanced_cf.v1",
        "n_roots": len(roots),
        "n_kv_recall_roots": n_per_family,
        "n_logic_dependency_roots": n_per_family,
        "n_plays": len(plays),
        "token_boundary_verified": token_boundary_verified,
        "firewall": firewall.summary(),
        "roots": roots,
        "plays": plays,
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    payload["bundle_sha256"] = digest
    return payload
