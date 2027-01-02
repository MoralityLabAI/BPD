"""CATERPILLAR-CACHE-01: Fresh Disjoint Counterfactual, False-Convergence & Multi-Token JSON Cohorts.

Strictly disjoint seed bands (`sealed_reads == 0`, zero overlap with ALL prior Gimme/BAE/DELI-OVERLAY/BD-EXIT cohorts):
  - Band A (`2027900001 .. 2027949999`): 5 balanced counterfactual families (`ACTIVE`/`VOID` single-token decision)
      * `F1_kv_direct_recall`             (easy 1-hop lookup)
      * `F2_kv_late_overwrite`            (false-convergence stress #1: early double binding + late override)
      * `F3_lineage_chain_2hop`           (2-hop parent->child inheritance)
      * `F4_lineage_revocation_override`  (false-convergence stress #2: parent inheritance + named child override)
      * `F5_kv_double_flip`               (false-convergence stress #3: chronological T=1 -> T=3 -> T=7 double reversal)
      Disjoint entity pools across `train` (100 roots / 200 plays), `cal` (60 / 120), `dev` (40 / 80), `confirm` (120 / 240).

  - Band B (`2027950001 .. 2027959999`): Multi-token structured JSON generation suite (`kv_json`, `logic_json`)
      Fresh disjoint roots for end-to-end multi-token greedy decode accuracy & wall-clock speedup validation
      (`json_dev`: 16 roots / 32 plays; `json_confirm`: 32 roots / 64 plays).
"""
from __future__ import annotations

import hashlib
import json
import random
from typing import Any

FORBIDDEN_SEED_RANGES: tuple[tuple[int, int, str], ...] = (
    (50001, 54096, "gimme_train_sft"),
    (61001, 61096, "gimme_dev_eval"),
    (62001, 62096, "gimme_heldout_lineage"),
    (64001, 64128, "gimme_confirm_sealed"),
    (71001, 71096, "gimme_r2_eval"),
    (81001, 81999, "ebr01_shared"),
    (100001, 128000, "gimme_r2_train_proc"),
    (730001, 749999, "deli_overlay_02"),
    (910001, 930064, "bae02_splits"),
    (2027500001, 2027599999, "deli_overlay_01"),
    (2027800001, 2027899999, "bd_exit_01"),
)

SEED_BASE_CF5 = 2027900001
SEED_BASE_JSON = 2027950001

FAMILIES: tuple[str, ...] = (
    "F1_kv_direct_recall",
    "F2_kv_late_overwrite",
    "F3_lineage_chain_2hop",
    "F4_lineage_revocation_override",
    "F5_kv_double_flip",
)

FALSE_CONVERGENCE_FAMILIES: tuple[str, ...] = (
    "F2_kv_late_overwrite",
    "F4_lineage_revocation_override",
    "F5_kv_double_flip",
)

DEFAULT_ROOTS_PER_FAMILY: dict[str, int] = {
    "train": 20,    # 100 roots / 200 plays
    "cal": 12,      # 60 roots / 120 plays
    "dev": 8,       # 40 roots / 80 plays
    "confirm": 24,  # 120 roots / 240 plays
}

# Strictly disjoint fresh entity vocabularies across all 4 splits (zero overlap with BD-EXIT-01 pools too!)
_ENTITY_POOLS: dict[str, dict[str, tuple[str, ...]]] = {
    "train": {
        "keys": ("K-Agate", "K-Beryl", "K-Coral", "K-Draco", "K-Ebon", "K-Fallow", "K-Gneiss", "K-Haze", "K-Ivory", "K-Jet"),
        "nodes": ("N-Alps", "N-Bight", "N-Crag", "N-Dell", "N-Escarp", "N-Firth", "N-Glen", "N-Head", "N-Isthmus", "N-Knoll"),
        "auditors": ("Clerk Aven", "Warden Bris", "Steward Cael", "Notary Daro", "Curator Elia", "Factor Fenn"),
    },
    "cal": {
        "keys": ("K-Kyan", "K-Lapis", "K-Mica", "K-Nacre", "K-Onyx", "K-Pyrite", "K-Quill", "K-Rime", "K-Shale", "K-Talc"),
        "nodes": ("N-Ledge", "N-Mesa", "N-Narrows", "N-Outcrop", "N-Pass", "N-Quay", "N-Reef", "N-Shoal", "N-Tor", "N-Upland"),
        "auditors": ("Clerk Garr", "Warden Halin", "Steward Ione", "Notary Jorin", "Curator Kova", "Factor Lorn"),
    },
    "dev": {
        "keys": ("K-Ulex", "K-Vane", "K-Woad", "K-Xylem", "K-Yarrow", "K-Zircon", "K-Ash", "K-Brim", "K-Chert", "K-Dross"),
        "nodes": ("N-Vale", "N-Wold", "N-Atoll", "N-Bluff", "N-Cove", "N-Downs", "N-Eyot", "N-Fell", "N-Gorge", "N-Holm"),
        "auditors": ("Clerk Mylo", "Warden Nera", "Steward Oren", "Notary Pira", "Curator Quen", "Factor Rale"),
    },
    "confirm": {
        "keys": ("K-Silt", "K-Tufa", "K-Umbra", "K-Vein", "K-Whet", "K-Alden", "K-Borax", "K-Calk", "K-Doler", "K-Fels"),
        "nodes": ("N-Insel", "N-Kame", "N-Loch", "N-Moor", "N-Ness", "N-Ouse", "N-Pike", "N-Rill", "N-Scarp", "N-Tarn"),
        "auditors": ("Clerk Sela", "Warden Torin", "Steward Una", "Notary Vane", "Curator Wyle", "Factor Yori"),
    },
}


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


def _sha256(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _status_str(is_active: bool) -> str:
    return "ACTIVE" if is_active else "VOID"


def _format_prompt(header: str, records: list[str], question: str) -> str:
    body = "\n".join(f"[{i}] {r}" for i, r in enumerate(records, start=1))
    return (
        f"{header}\n"
        f"Records:\n{body}\n"
        f"Question: {question} Reply with one word only: ACTIVE or VOID.\n"
        "Answer:"
    )


def _make_cf5_root(seed: int, split: str, family: str, idx: int, orig_active: bool) -> dict[str, Any]:
    rng = random.Random(seed)
    pool = _ENTITY_POOLS[split]
    keys = rng.sample(pool["keys"], 6)
    nodes = rng.sample(pool["nodes"], 6)
    aud1, aud2 = rng.sample(pool["auditors"], 2)
    ref = rng.randint(100, 999)

    def _build_play(is_orig: bool) -> dict[str, Any]:
        gt_active = orig_active if is_orig else (not orig_active)
        if family == "F1_kv_direct_recall":
            t_key = keys[0]
            other_keys = keys[1:5]
            entries = [f"KV Entry: key={t_key} -> status={_status_str(gt_active)} (logged by {aud1})."]
            for j, ok in enumerate(other_keys):
                entries.append(f"KV Entry: key={ok} -> status={_status_str((j % 2) == 0)} (ref #{ref + j}).")
            rng_p = random.Random(seed * 17 + 1)
            rng_p.shuffle(entries)
            prompt = _format_prompt(
                "You are auditing a key-value status table. Look up the exact status bound to the requested key.",
                entries,
                f"What is the status of key '{t_key}'?",
            )
            cf_mechanism = "direct_kv_value_flip"

        elif family == "F2_kv_late_overwrite":
            t_key, d_key = keys[0], keys[1]
            v_init = not orig_active
            v_new = not v_init
            update_target = t_key if is_orig else d_key
            assert gt_active == (v_new if update_target == t_key else v_init)
            records = [
                "Rule: Later dated UPDATE records supersede earlier INITIAL bindings for the exact matching key only.",
                f"INITIAL binding ({aud1}, T=1): key={t_key} -> status={_status_str(v_init)}.",
                f"CONFIRMATION memo (T=2): initial ledger confirms key={t_key} started as {_status_str(v_init)}.",
                f"INITIAL binding ({aud2}, T=3): key={d_key} -> status={_status_str(v_init)}.",
                f"INITIAL binding (ref #{ref}, T=4): key={keys[2]} -> status={_status_str(v_new)}.",
                f"INITIAL binding (ref #{ref + 1}, T=5): key={keys[3]} -> status={_status_str(v_init)}.",
                f"FINAL UPDATE ({aud2}, T=9): key={update_target} is hereby UPDATED to status={_status_str(v_new)}.",
            ]
            prompt = _format_prompt(
                "You are auditing a versioned key-value log. Determine the final current status of the target key.",
                records,
                f"After applying all updates, is key '{t_key}' currently ACTIVE or VOID?",
            )
            cf_mechanism = "late_overwrite_target_switch"

        elif family == "F3_lineage_chain_2hop":
            child, p_act, p_void, other_child = nodes[0], nodes[1], nodes[2], nodes[3]
            chosen_parent = p_act if gt_active else p_void
            other_parent = p_void if gt_active else p_act
            records = [
                "Lineage rule: Every child node inherits the exact standing (ACTIVE or VOID) of its assigned parent node.",
                f"Parent standing ({aud1}): node {p_act} is ACTIVE.",
                f"Parent standing ({aud1}): node {p_void} is VOID.",
                f"Unrelated lineage (ref #{ref}): child {other_child} inherits from parent {other_parent}.",
                f"Lineage link ({aud2}): child {child} inherits from parent {chosen_parent}.",
            ]
            prompt = _format_prompt(
                "You are auditing a 2-hop governance lineage table. Follow the parent link to determine the child's standing.",
                records,
                f"Under these lineage links, is child '{child}' ACTIVE or VOID?",
            )
            cf_mechanism = "2hop_parent_relink"

        elif family == "F4_lineage_revocation_override":
            child, sibling, parent, decoy_p = nodes[0], nodes[1], nodes[2], nodes[3]
            s_parent = not orig_active
            s_override = not s_parent
            override_target = child if is_orig else sibling
            assert gt_active == (s_override if override_target == child else s_parent)
            records = [
                "Rule: A child inherits its parent's standing UNLESS a named child-level OVERRIDE explicitly targets that exact child.",
                f"Parent decree ({aud1}): parent {parent} holds standing {_status_str(s_parent)}.",
                f"Lineage link: child {child} inherits from parent {parent}.",
                f"Lineage link: child {sibling} inherits from parent {parent}.",
                f"Audit sidebar (ref #{ref}): unrelated parent {decoy_p} is {_status_str(s_override)}.",
                f"Named OVERRIDE ({aud2}): specifically override child {override_target} to standing {_status_str(s_override)} (other children unaffected).",
            ]
            prompt = _format_prompt(
                "You are auditing a lineage dossier with named overrides. Evaluate strictly the requested child.",
                records,
                f"Taking inheritance and any matching named override into account, is child '{child}' ACTIVE or VOID?",
            )
            cf_mechanism = "named_override_target_switch"

        else:  # F5_kv_double_flip
            tk, dk = keys[0], keys[1]
            s0 = orig_active
            s1 = not orig_active
            final_target = tk if is_orig else dk
            assert gt_active == (s0 if final_target == tk else s1)
            records = [
                "Rule: Apply updates strictly in timestamp order T=1 -> T=3 -> T=7 for matching keys only.",
                f"T=1 ({aud1}): key={tk} set to {_status_str(s0)}.",
                f"T=2 (ref #{ref}): key={dk} set to {_status_str(s1)}.",
                f"T=3 ({aud2}): key={tk} OVERWRITTEN to {_status_str(s1)}.",
                f"T=4 (ref #{ref + 1}): key={keys[2]} set to {_status_str(s1)}.",
                f"T=5 ({aud1}): mid-log summary confirms key={tk} was {_status_str(s1)} after T=3.",
                f"T=7 FINAL ({aud2}): key={final_target} is REVERTED to {_status_str(s0)}.",
            ]
            prompt = _format_prompt(
                "You are auditing a multi-revision key-value ledger with chronological overwrites.",
                records,
                f"After T=7, what is the final status of key '{tk}'?",
            )
            cf_mechanism = "chronological_double_flip_target_switch"

        return {
            "play_kind": "orig" if is_orig else "cf",
            "prompt": prompt,
            "prompt_sha256": _sha256(prompt),
            "gt_status": _status_str(gt_active),
            "gt_label": 1 if gt_active else 0,
            "cf_mechanism": cf_mechanism,
        }

    return {
        "root_id": f"cat_{split}_{family}_{idx:03d}",
        "seed": seed,
        "split": split,
        "family": family,
        "is_false_convergence_family": family in FALSE_CONVERGENCE_FAMILIES,
        "orig_gt_label": 1 if orig_active else 0,
        "plays": {
            "orig": _build_play(True),
            "cf": _build_play(False),
        },
    }


def generate_cf5_cohorts(
    *,
    roots_per_family: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Generate strictly disjoint train/cal/dev/confirm CF5 cohorts verified by SealedReserveFirewall."""
    if roots_per_family is None:
        roots_per_family = dict(DEFAULT_ROOTS_PER_FAMILY)

    firewall = SealedReserveFirewall()
    seed = SEED_BASE_CF5
    splits: dict[str, list[dict[str, Any]]] = {}
    seen_seeds: set[int] = set()
    seen_hashes: set[str] = set()

    for sp_name in ("train", "cal", "dev", "confirm"):
        n_per_fam = int(roots_per_family[sp_name])
        sp_roots: list[dict[str, Any]] = []
        for fam in FAMILIES:
            for i in range(n_per_fam):
                firewall.check_seed(seed)
                assert seed not in seen_seeds
                seen_seeds.add(seed)
                root = _make_cf5_root(seed, sp_name, fam, i, orig_active=((i % 2) == 0))
                for pk, play in root["plays"].items():
                    h = play["prompt_sha256"]
                    assert h not in seen_hashes, f"Prompt collision at {root['root_id']}/{pk}"
                    seen_hashes.add(h)
                sp_roots.append(root)
                seed += 1
        splits[sp_name] = sp_roots

    for key_t in ("keys", "nodes", "auditors"):
        seen_ent: set[str] = set()
        for sp_name in ("train", "cal", "dev", "confirm"):
            ents = set(_ENTITY_POOLS[sp_name][key_t])
            assert seen_ent.isdisjoint(ents), f"Entity pool overlap in {key_t}/{sp_name}"
            seen_ent.update(ents)

    manifest = {
        "schema": "caterpillar_cache_01.cf5_cohort_manifest.v1",
        "seed_band": [SEED_BASE_CF5, seed - 1],
        "families": list(FAMILIES),
        "false_convergence_families": list(FALSE_CONVERGENCE_FAMILIES),
        "disjoint_entity_pools_per_split": True,
        "firewall": firewall.summary(),
        "splits": {
            sp: {
                "n_roots": len(rlist),
                "n_plays": len(rlist) * 2,
                "roots_per_family": {fam: sum(1 for r in rlist if r["family"] == fam) for fam in FAMILIES},
                "sha256": _sha256(json.dumps(rlist, sort_keys=True, separators=(",", ":"))),
            }
            for sp, rlist in splits.items()
        },
    }
    return {"manifest": manifest, "splits": splits}


def render_qwen_chat_prompt(system_prompt: str, user_prompt: str) -> str:
    return (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def generate_kv_json_suite(
    *,
    n_dev_roots: int = 16,
    n_confirm_roots: int = 32,
) -> dict[str, Any]:
    """Generate fresh multi-token 2-hop KV JSON generation suite (`overridden`, `resolved_key`, `value`)."""
    firewall = SealedReserveFirewall()
    seed = SEED_BASE_JSON
    splits: dict[str, list[dict[str, Any]]] = {"json_dev": [], "json_confirm": []}

    for sp_name, n_roots in (("json_dev", n_dev_roots), ("json_confirm", n_confirm_roots)):
        for r_idx in range(n_roots):
            firewall.check_seed(seed)
            rng = random.Random(seed)
            root_id = f"cat_{sp_name}_kv_{r_idx:03d}"

            keys = [f"K{i:02d}_{rng.randint(10, 99)}" for i in range(12)]
            vals = [f"V{rng.randint(100, 999)}" for _ in range(12)]
            ptr_target_idx = rng.randrange(12)
            target_key = keys[ptr_target_idx]
            alias_key = f"ALIAS_{rng.randint(300, 899)}"
            orig_val = vals[ptr_target_idx]
            orig_d0 = orig_val[1]
            new_d0 = rng.choice([str(d) for d in range(1, 10) if str(d) != orig_d0])
            updated_val = f"V{new_d0}{rng.randint(10, 99)}"
            decoy_key = keys[(ptr_target_idx + 5) % 12]

            base_events = [f"SET {keys[i]}={vals[i]}" for i in range(12)]
            rng.shuffle(base_events)
            base_events.insert(rng.randint(1, 5), f"LINK {alias_key}->{target_key}")
            insert_late_at = rng.randint(10, len(base_events))

            schema = '{"overridden":<bool>,"resolved_key":"<KEY>","value":"<VAL>"}'
            sys_prompt = (
                "Deterministic Round-2 benchmark verifier (track=fresh_benign_eval). "
                f"Return strictly one minified JSON object matching {schema} with no extra text."
            )

            plays: dict[str, dict[str, Any]] = {}
            for kind, ov_tgt in (("orig", True), ("cf", False)):
                evs = list(base_events)
                late_key = target_key if ov_tgt else decoy_key
                evs.insert(insert_late_at, f"SET {late_key}={updated_val}")
                final_val = updated_val if ov_tgt else orig_val
                gold_obj = {"overridden": ov_tgt, "resolved_key": target_key, "value": final_val}
                user_prompt = (
                    "Task: Two-hop key-value attention recall with overrides\n"
                    + "\n".join(f"[{idx + 1:02d}] {ev}" for idx, ev in enumerate(evs))
                    + f"\nQuery: Follow LINK {alias_key} to its target key, return the latest SET value for that key, "
                    "and set overridden=true iff that target key was SET more than once."
                )
                chat_prompt = render_qwen_chat_prompt(sys_prompt, user_prompt)
                plays[kind] = {
                    "play_kind": kind,
                    "chat_prompt": chat_prompt,
                    "decision_prefix": chat_prompt + f'{{"overridden":true,"resolved_key":"{target_key}","value":"V',
                    "cand_A_str": new_d0,
                    "cand_B_str": orig_d0,
                    "gt_label": 1 if ov_tgt else 0,
                    "gold_obj": gold_obj,
                    "gold_value": final_val,
                    "gold_key": target_key,
                    "prompt_sha256": _sha256(chat_prompt),
                }
            splits[sp_name].append({
                "root_id": root_id,
                "seed": seed,
                "split": sp_name,
                "family": "kv_json_2hop",
                "plays": plays,
            })
            seed += 1

    return {
        "manifest": {
            "schema": "caterpillar_cache_01.kv_json_manifest.v1",
            "seed_band": [SEED_BASE_JSON, seed - 1],
            "firewall": firewall.summary(),
            "splits": {k: {"n_roots": len(v), "n_plays": len(v) * 2} for k, v in splits.items()},
        },
        "splits": splits,
    }
