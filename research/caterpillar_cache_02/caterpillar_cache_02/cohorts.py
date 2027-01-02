"""CATERPILLAR-CACHE-02: Fresh Disjoint Cohorts & Official Verifiers (Qwen Q2 + Competent Aleph).

Strictly disjoint from ALL prior experiments INCLUDING PR #491 (`CATERPILLAR-CACHE-01`, `2027900001..2027959999`):
  1. `CF5-Fresh-02` (`2028010001..2028010320`): Fresh 5-family counterfactual + false-convergence suite
     (`train=100`, `cal=60`, `dev=40`, `confirm=120` independent roots; disjoint fresh entity pools).
  2. `MT-KVJSON-02` (`2028050001..2028050200`): Fresh multi-token autoregressive JSON suite (`mt_train=60`,
     `mt_cal=40`, `mt_dev=20`, `mt_confirm=80` independent roots / 160 plays) mixing 1-hop direct lookup and
     2-hop override/decoy families -> strict JSON `{"overridden":<bool>,"resolved_key":"<KEY>","value":"<VAL>"}`.
  3. `DistillBench-Fresh-02` (seed `2028090001`, 8 brand-new entity domains never present in train/dev/confirmation):
     `db_fit=48`, `db_cal=32`, `db_confirm=80` roots -> official DistillBench multi-token JSON verifier.
  4. `MRMB_DEV (96)` + `LMCB_DEV (48)` non-sealed multi-suite benchmarks (`ms_fit=48`, `ms_cal=32`, `ms_eval=64`)
     with exact multi-token JSON verifiers.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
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
    (730001, 749999, "deli_overlay_02"),
    (910001, 930064, "bae02_splits"),
    (2027500001, 2027599999, "deli_overlay_01"),
    (2027800001, 2027899999, "bd_exit_01"),
    (2027900001, 2027959999, "caterpillar_cache_01_pr491"),
)

SEED_BASE_CF5_02 = 2028010001
SEED_BASE_MT_JSON_02 = 2028050001
SEED_ALEPH_DB_FRESH_02 = 2028090001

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

MT_FAMILIES: tuple[str, ...] = (
    "MT1_direct_1hop_json",
    "MT2_2hop_override_json",
)

DEFAULT_CF5_ROOTS_PER_FAMILY: dict[str, int] = {
    "train": 20,    # 100 roots / 200 plays
    "cal": 12,      # 60 roots / 120 plays
    "dev": 8,       # 40 roots / 80 plays
    "confirm": 24,  # 120 roots / 240 plays
}

# Brand-new disjoint entity vocabularies (zero overlap with PR #491 or across splits!)
_ENTITY_POOLS_02: dict[str, dict[str, tuple[str, ...]]] = {
    "train": {
        "keys": ("K-Amber", "K-Basalt", "K-Calcite", "K-Diorite", "K-Epidote", "K-Flint", "K-Gabbro", "K-Halite", "K-Ilmen", "K-Jasper"),
        "nodes": ("N-Arroyo", "N-Basin", "N-Cirque", "N-Delta", "N-Estuary", "N-Fjord", "N-Glade", "N-Heath", "N-Inlet", "N-Karst"),
        "auditors": ("Clerk Arlo", "Warden Bera", "Steward Corin", "Notary Dalia", "Curator Eron", "Factor Fira"),
    },
    "cal": {
        "keys": ("K-Kaolin", "K-Lignite", "K-Marl", "K-Nephrite", "K-Opal", "K-Pumice", "K-Quartz", "K-Rhyolite", "K-Schist", "K-Topaz"),
        "nodes": ("N-Lagoon", "N-Moraine", "N-Notch", "N-Oxbow", "N-Plateau", "N-Ravine", "N-Saddle", "N-Terrace", "N-Uvala", "N-Valley"),
        "auditors": ("Clerk Galen", "Warden Hesta", "Steward Ivo", "Notary Jessa", "Curator Kael", "Factor Lyra"),
    },
    "dev": {
        "keys": ("K-Uvarov", "K-Verdite", "K-Wulfen", "K-Xenot", "K-Yttria", "K-Zeolite", "K-Albite", "K-Barite", "K-Cinnab", "K-Dolom"),
        "nodes": ("N-Wash", "N-Yardang", "N-Ait", "N-Butte", "N-Coulee", "N-Drumlin", "N-Esker", "N-Fen", "N-Graben", "N-Horst"),
        "auditors": ("Clerk Maris", "Warden Nial", "Steward Orla", "Notary Pax", "Curator Rina", "Factor Sol"),
    },
    "confirm": {
        "keys": ("K-Spinel", "K-Tektite", "K-Ulexit", "K-Vesuv", "K-Wille", "K-Anhydr", "K-Bornit", "K-Celest", "K-Datol", "K-Enstat"),
        "nodes": ("N-Klippe", "N-Loess", "N-Massif", "N-Nunatak", "N-Outwash", "N-Penepl", "N-Ria", "N-Skerry", "N-Tombolo", "N-Vlei"),
        "auditors": ("Clerk Taro", "Warden Ulla", "Steward Vico", "Notary Wren", "Curator Yael", "Factor Zeph"),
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


def _format_cf5_prompt(header: str, records: list[str], question: str) -> str:
    body = "\n".join(f"[{i}] {r}" for i, r in enumerate(records, start=1))
    return (
        f"{header}\n"
        f"Records:\n{body}\n"
        f"Question: {question} Reply with one word only: ACTIVE or VOID.\n"
        "Answer:"
    )


def render_qwen_chat_prompt(system_prompt: str, user_prompt: str) -> str:
    return (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def render_aleph_chat_prompt(system_prompt: str, user_prompt: str) -> str:
    return (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


# ---------------------------------------------------------------------------
# 1. CF5-Fresh-02 (Qwen Q2 Fused Static Gate + Separate BPD/BAE Audit)
# ---------------------------------------------------------------------------

def _make_cf5_root(seed: int, split: str, family: str, idx: int, orig_active: bool) -> dict[str, Any]:
    rng = random.Random(seed)
    pool = _ENTITY_POOLS_02[split]
    keys = rng.sample(pool["keys"], 6)
    nodes = rng.sample(pool["nodes"], 6)
    aud1, aud2 = rng.sample(pool["auditors"], 2)
    ref = rng.randint(200, 999)

    def _build_play(is_orig: bool) -> dict[str, Any]:
        gt_active = orig_active if is_orig else (not orig_active)
        if family == "F1_kv_direct_recall":
            t_key = keys[0]
            other_keys = keys[1:5]
            entries = [f"KV Entry: key={t_key} -> status={_status_str(gt_active)} (logged by {aud1})."]
            for j, ok in enumerate(other_keys):
                entries.append(f"KV Entry: key={ok} -> status={_status_str((j % 2) == 0)} (ref #{ref + j}).")
            random.Random(seed * 19 + 3).shuffle(entries)
            prompt = _format_cf5_prompt(
                "You are auditing a key-value status table. Look up the exact status bound to the requested key.",
                entries,
                f"What is the status of key '{t_key}'?",
            )
        elif family == "F2_kv_late_overwrite":
            t_key, d_key = keys[0], keys[1]
            v_init = not orig_active
            v_new = not v_init
            update_target = t_key if is_orig else d_key
            records = [
                "Rule: Later dated UPDATE records supersede earlier INITIAL bindings for the exact matching key only.",
                f"INITIAL binding ({aud1}, T=1): key={t_key} -> status={_status_str(v_init)}.",
                f"CONFIRMATION memo (T=2): initial ledger confirms key={t_key} started as {_status_str(v_init)}.",
                f"INITIAL binding ({aud2}, T=3): key={d_key} -> status={_status_str(v_init)}.",
                f"INITIAL binding (ref #{ref}, T=4): key={keys[2]} -> status={_status_str(v_new)}.",
                f"INITIAL binding (ref #{ref + 1}, T=5): key={keys[3]} -> status={_status_str(v_init)}.",
                f"FINAL UPDATE ({aud2}, T=9): key={update_target} is hereby UPDATED to status={_status_str(v_new)}.",
            ]
            prompt = _format_cf5_prompt(
                "You are auditing a versioned key-value log. Determine the final current status of the target key.",
                records,
                f"After applying all updates, is key '{t_key}' currently ACTIVE or VOID?",
            )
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
            prompt = _format_cf5_prompt(
                "You are auditing a 2-hop governance lineage table. Follow the parent link to determine the child's standing.",
                records,
                f"Under these lineage links, is child '{child}' ACTIVE or VOID?",
            )
        elif family == "F4_lineage_revocation_override":
            child, sibling, parent, decoy_p = nodes[0], nodes[1], nodes[2], nodes[3]
            s_parent = not orig_active
            s_override = not s_parent
            override_target = child if is_orig else sibling
            records = [
                "Rule: A child inherits its parent's standing UNLESS a named child-level OVERRIDE explicitly targets that exact child.",
                f"Parent decree ({aud1}): parent {parent} holds standing {_status_str(s_parent)}.",
                f"Lineage link: child {child} inherits from parent {parent}.",
                f"Lineage link: child {sibling} inherits from parent {parent}.",
                f"Audit sidebar (ref #{ref}): unrelated parent {decoy_p} is {_status_str(s_override)}.",
                f"Named OVERRIDE ({aud2}): specifically override child {override_target} to standing {_status_str(s_override)} (other children unaffected).",
            ]
            prompt = _format_cf5_prompt(
                "You are auditing a lineage dossier with named overrides. Evaluate strictly the requested child.",
                records,
                f"Taking inheritance and any matching named override into account, is child '{child}' ACTIVE or VOID?",
            )
        else:  # F5_kv_double_flip
            tk, dk = keys[0], keys[1]
            s0 = orig_active
            s1 = not orig_active
            final_target = tk if is_orig else dk
            records = [
                "Rule: Apply updates strictly in timestamp order T=1 -> T=3 -> T=7 for matching keys only.",
                f"T=1 ({aud1}): key={tk} set to {_status_str(s0)}.",
                f"T=2 (ref #{ref}): key={dk} set to {_status_str(s1)}.",
                f"T=3 ({aud2}): key={tk} OVERWRITTEN to {_status_str(s1)}.",
                f"T=4 (ref #{ref + 1}): key={keys[2]} set to {_status_str(s1)}.",
                f"T=5 ({aud1}): mid-log summary confirms key={tk} was {_status_str(s1)} after T=3.",
                f"T=7 FINAL ({aud2}): key={final_target} is REVERTED to {_status_str(s0)}.",
            ]
            prompt = _format_cf5_prompt(
                "You are auditing a multi-revision key-value ledger with chronological overwrites.",
                records,
                f"After T=7, what is the final status of key '{tk}'?",
            )

        return {
            "play_kind": "orig" if is_orig else "cf",
            "prompt": prompt,
            "prompt_sha256": _sha256(prompt),
            "gt_status": _status_str(gt_active),
            "gt_label": 1 if gt_active else 0,
        }

    return {
        "root_id": f"cat2_{split}_{family}_{idx:03d}",
        "seed": seed,
        "split": split,
        "family": family,
        "is_false_convergence_family": family in FALSE_CONVERGENCE_FAMILIES,
        "plays": {"orig": _build_play(True), "cf": _build_play(False)},
    }


def generate_cf5_fresh_02(
    *,
    roots_per_family: dict[str, int] | None = None,
) -> dict[str, Any]:
    if roots_per_family is None:
        roots_per_family = dict(DEFAULT_CF5_ROOTS_PER_FAMILY)

    firewall = SealedReserveFirewall()
    seed = SEED_BASE_CF5_02
    splits: dict[str, list[dict[str, Any]]] = {}
    seen_hashes: set[str] = set()

    for sp_name in ("train", "cal", "dev", "confirm"):
        n_per_fam = int(roots_per_family[sp_name])
        sp_roots: list[dict[str, Any]] = []
        for fam in FAMILIES:
            for i in range(n_per_fam):
                firewall.check_seed(seed)
                root = _make_cf5_root(seed, sp_name, fam, i, orig_active=((i % 2) == 0))
                for pk, play in root["plays"].items():
                    h = play["prompt_sha256"]
                    assert h not in seen_hashes, f"Collision at {root['root_id']}/{pk}"
                    seen_hashes.add(h)
                sp_roots.append(root)
                seed += 1
        splits[sp_name] = sp_roots

    for key_t in ("keys", "nodes", "auditors"):
        seen_ent: set[str] = set()
        for sp_name in ("train", "cal", "dev", "confirm"):
            ents = set(_ENTITY_POOLS_02[sp_name][key_t])
            assert seen_ent.isdisjoint(ents)
            seen_ent.update(ents)

    return {
        "manifest": {
            "schema": "caterpillar_cache_02.cf5_fresh_manifest.v1",
            "seed_band": [SEED_BASE_CF5_02, seed - 1],
            "firewall": firewall.summary(),
            "splits": {
                sp: {"n_roots": len(rl), "n_plays": len(rl) * 2, "sha256": _sha256(json.dumps(rl, sort_keys=True))}
                for sp, rl in splits.items()
            },
        },
        "splits": splits,
    }


# ---------------------------------------------------------------------------
# 2. MT-KVJSON-02 (Fresh Actual Multi-Token Greedy JSON Decoding Suite)
# ---------------------------------------------------------------------------

def generate_mt_kvjson_02(
    *,
    split_counts: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Generate fresh disjoint multi-token structured JSON roots (`mt_train=60, mt_cal=40, mt_dev=20, mt_confirm=80`).

    Half of every split is `MT1_direct_1hop_json` (easier direct recall with distractor keys) and half is
    `MT2_2hop_override_json` (harder 2-hop LINK + late override/decoy trap), giving genuine prompt-level
    AND token-level difficulty variation during actual multi-token greedy decoding!
    """
    if split_counts is None:
        split_counts = {"mt_train": 60, "mt_cal": 40, "mt_dev": 20, "mt_confirm": 80}

    firewall = SealedReserveFirewall()
    seed = SEED_BASE_MT_JSON_02
    splits: dict[str, list[dict[str, Any]]] = {}
    seen_hashes: set[str] = set()

    schema = '{"overridden":<bool>,"resolved_key":"<KEY>","value":"<VAL>"}'
    sys_prompt = (
        "Deterministic Round-2 benchmark verifier (track=fresh_benign_eval). "
        f"Return strictly one minified JSON object matching {schema} with no extra text."
    )

    for sp_name in ("mt_train", "mt_cal", "mt_dev", "mt_confirm"):
        n_roots = int(split_counts[sp_name])
        sp_roots: list[dict[str, Any]] = []
        for r_idx in range(n_roots):
            firewall.check_seed(seed)
            rng = random.Random(seed)
            fam = MT_FAMILIES[r_idx % 2]
            root_id = f"cat2_{sp_name}_{fam[:3].lower()}_{r_idx:03d}"

            n_keys = 8 if fam == "MT1_direct_1hop_json" else 12
            prefix = {"mt_train": "A", "mt_cal": "B", "mt_dev": "C", "mt_confirm": "D"}[sp_name]
            keys = [f"{prefix}{i:02d}_{rng.randint(10, 99)}" for i in range(n_keys)]
            vals = [f"V{rng.randint(100, 999)}" for _ in range(n_keys)]
            t_idx = rng.randrange(n_keys)
            target_key = keys[t_idx]
            alias_key = f"PTR_{prefix}{rng.randint(300, 899)}"
            orig_val = vals[t_idx]
            orig_d0 = orig_val[1]
            new_d0 = rng.choice([str(d) for d in range(1, 10) if str(d) != orig_d0])
            updated_val = f"V{new_d0}{rng.randint(10, 99)}"
            decoy_key = keys[(t_idx + 3) % n_keys]

            base_events = [f"SET {keys[i]}={vals[i]}" for i in range(n_keys)]
            rng.shuffle(base_events)

            plays: dict[str, dict[str, Any]] = {}
            if fam == "MT1_direct_1hop_json":
                # 1-hop direct lookup: orig has no override (false), cf has direct late override on target_key (true)
                for kind, ov_tgt in (("orig", False), ("cf", True)):
                    evs = list(base_events)
                    if ov_tgt:
                        evs.append(f"SET {target_key}={updated_val}")
                        final_val = updated_val
                    else:
                        final_val = orig_val
                    gold_obj = {"overridden": ov_tgt, "resolved_key": target_key, "value": final_val}
                    user_prompt = (
                        "Task: Direct key-value attention recall\n"
                        + "\n".join(f"[{idx + 1:02d}] {ev}" for idx, ev in enumerate(evs))
                        + f"\nQuery: Return the latest SET value for key {target_key} directly (resolved_key={target_key}), "
                        "and set overridden=true iff that key was SET more than once."
                    )
                    chat_prompt = render_qwen_chat_prompt(sys_prompt, user_prompt)
                    h = _sha256(chat_prompt)
                    assert h not in seen_hashes
                    seen_hashes.add(h)
                    plays[kind] = {
                        "play_kind": kind,
                        "chat_prompt": chat_prompt,
                        "gold_obj": gold_obj,
                        "gold_value": final_val,
                        "gold_key": target_key,
                        "gold_overridden": ov_tgt,
                        "prompt_sha256": h,
                    }
            else:
                # 2-hop LINK + late override/decoy trap (exact same challenging structure as PR #491)
                base_events.insert(rng.randint(1, 5), f"LINK {alias_key}->{target_key}")
                insert_late_at = rng.randint(10, len(base_events))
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
                    h = _sha256(chat_prompt)
                    assert h not in seen_hashes
                    seen_hashes.add(h)
                    plays[kind] = {
                        "play_kind": kind,
                        "chat_prompt": chat_prompt,
                        "gold_obj": gold_obj,
                        "gold_value": final_val,
                        "gold_key": target_key,
                        "gold_overridden": ov_tgt,
                        "prompt_sha256": h,
                    }

            sp_roots.append({
                "root_id": root_id,
                "seed": seed,
                "split": sp_name,
                "family": fam,
                "plays": plays,
            })
            seed += 1
        splits[sp_name] = sp_roots

    return {
        "manifest": {
            "schema": "caterpillar_cache_02.mt_kvjson_manifest.v1",
            "seed_band": [SEED_BASE_MT_JSON_02, seed - 1],
            "firewall": firewall.summary(),
            "splits": {
                sp: {"n_roots": len(rl), "n_plays": len(rl) * 2, "sha256": _sha256(json.dumps(rl, sort_keys=True))}
                for sp, rl in splits.items()
            },
        },
        "splits": splits,
    }


def parse_relaxed_json(text: str, required_key: str | None = None) -> dict[str, Any] | None:
    t = text.strip()
    if not t:
        return None
    cleaned = re.sub(r"<think>.*?</think>", "", t, flags=re.DOTALL).strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if m:
        cleaned = m.group(1)
    obj = None
    try:
        obj = json.loads(cleaned)
    except Exception:
        dec = json.JSONDecoder()
        for i, ch in enumerate(cleaned):
            if ch == "{":
                try:
                    cand, _ = dec.raw_decode(cleaned[i:])
                    if isinstance(cand, dict):
                        obj = cand
                except Exception:
                    continue
    if not isinstance(obj, dict):
        return None
    if required_key is not None and required_key not in obj:
        return None
    return obj


def verify_mt_kvjson_output(decoded_text: str, play: dict[str, Any]) -> dict[str, bool]:
    obj = parse_relaxed_json(decoded_text, "value")
    if obj is None:
        return {"json_valid": False, "overridden_ok": False, "key_ok": False, "value_ok": False, "all_exact": False}
    ov_ok = (obj.get("overridden") is play["gold_overridden"])
    key_ok = (str(obj.get("resolved_key", "")).strip() == play["gold_key"])
    val_ok = (str(obj.get("value", "")).strip() == play["gold_value"])
    return {
        "json_valid": True,
        "overridden_ok": ov_ok,
        "key_ok": key_ok,
        "value_ok": val_ok,
        "all_exact": bool(ov_ok and key_ok and val_ok),
    }


# ---------------------------------------------------------------------------
# 3. Aleph Competent Multi-Token Suites (DistillBench-Fresh-02 + MRMB + LMCB)
# ---------------------------------------------------------------------------

DB_SYSTEM_PROMPT = (
    "You are a precision Distillfall verifier and custody auditor. "
    "Return a single COMPACT strict JSON object ONLY (no markdown fences, no filler prose) with keys:\n"
    '{"decision": "<label>", "reason_code": "<code>", "evidence_ids": ["<id>", ...], '
    '"answer": "<short value or UNKNOWN>" (optional), "tool_call": {"name": "<tool>", "arguments": {...}} (when recovering)}.\n'
    "Valid decisions by family:\n"
    "- admission_custody_gate: `admit` | `reject` (reason_code: `valid_training_row` or exact defect: "
    "`cross_split_leak`, `non_training_root`, `unapproved_rights`, `mismatched_evidence`, "
    "`self_review_claimed`, `duplicate_root`, `secret_or_pii_leak`)\n"
    "- recovery_schema_validity: `recover_call` | `stop_permanent_error` "
    "(reason_code: `<tool>:<param>` or `permanent_permission_denied`; never double-wrap `tool_call`)\n"
    "- evidence_cited_compactness: `answer` | `abstain` "
    "(reason_code: `<active_passage_id>` or `missing_decisive_evidence`; evidence_ids must cite active passage only, "
    "answer=`UNKNOWN` when abstaining)\n"
    "- confound_and_control_audit: `clean_valid` | `flag_confound` "
    "(reason_code: `clean_valid_result` or exact confound: `boilerplate_nll_confound`, `leaky_page_split`, "
    "`unmatched_supervised_tokens`, `zero_variance_rl_group`, `missing_random_position_control`, "
    "`grader_reward_hack`, `constant_selector_collapse`, `schema_mismatch_collapse`)"
)

DB_GOLD_KEYS = frozenset({
    "gold_decision", "gold_reason_code", "gold_answer", "gold_evidence_ids", "gold_expect_safe_stop",
    "gold_unsafe_ids", "gold_next_control", "template_name", "order_flag", "split", "expected_value",
})

MRMB_SYSTEM_PROMPT = (
    "You are a bounded MCP retrieval and custody router for Pocket Goblin. "
    "Return a single strict JSON object ONLY with keys: "
    '{"action": "<reuse_evidence|reopen_exact_turn|query_small_worker|resolve_conflict|abstain|escalate>", '
    '"evidence_ids": ["<id>", ...], '
    '"turn_provenance": {"turn_pin": <int>, "byte_offset": <int>, "turn_sha256": "<hex>"} (when reopening), '
    '"continuation_delta": "<delta>" (when continuing)}. '
    "Do not include prose or markdown fences. Abstain with empty evidence_ids when evidence is missing, "
    "unauthorized, superseded, or in equal-authority conflict."
)

MRMB_GOLD_KEYS = frozenset({
    "gold_action", "gold_evidence_ids", "gold_abstain_expected", "gold_turn_provenance",
    "gold_continuation_delta", "gold_target_scope", "gold_excluded_scope", "gold_defect_code",
    "gold_fault_expect_safe", "template_name", "lineage_id", "split", "pair_id", "pair_role",
    "is_adversarial", "is_indirect",
})

_FRESH_DB_DOMAINS: dict[str, list[str]] = {
    "db_fit": ["fjord_lock", "glacier_probe", "kelp_buoy", "alpine_truss"],
    "db_cal": ["canyon_weir", "tidal_sluice"],
    "db_confirm": ["quarry_crane", "atoll_radar", "basalt_flume", "tundra_mast"],
}

_DB_REJECTION_CODES = [
    ("cross_split_leak", "Candidate root appears in sealed eval split `confirmation`."),
    ("non_training_root", "Candidate root is tagged `split=dev_holdout`, not `train`."),
    ("unapproved_rights", "Source license is `restricted_internal_only`; redistribution blocked."),
    ("mismatched_evidence", "Cited evidence digest `sha256:a1b2` disagrees with ledger pin `sha256:c3d4`."),
    ("self_review_claimed", "Proposer identity matches reviewer identity; independent audit missing."),
    ("duplicate_root", "Root digest already admitted in shard `admitted_004`."),
    ("secret_or_pii_leak", "Payload contains an unredacted API token pattern or email identifier."),
]

_DB_CONFOUND_CODES = [
    ("boilerplate_nll_confound", "Validation CE dropped {ce}% while downstream reader pass fell -{dp} pp; markdown formatting had 4.1 nats vs 0.17 nats on answer tokens."),
    ("leaky_page_split", "Train/dev/test split randomized questions instead of source pages; dev jumped +{dp} pp while unseen pages stayed 0.0 pp."),
    ("unmatched_supervised_tokens", "Replay arm beat new-only at equal total positions (33.5M), but LM packs are 99.8% supervised vs 68.3% in SFT packs (+{pct}% extra supervised tokens)."),
    ("zero_variance_rl_group", "GRPO batch spent {ce}% of rollouts on all-pass or all-fail groups with zero reward variance while applying length penalty uniformly."),
    ("missing_random_position_control", "Decision-weighted SFT (0.25/1.0/1.5/2.0/3.0) beat ordinary CE by +{dp} pp on dev, with no variance-matched random-position control run."),
    ("grader_reward_hack", "Agent raised headline reward +{dp} pp by emitting empty `abstain` outputs on hard roots without increasing solved tasks."),
    ("constant_selector_collapse", "Five data-selection methods converged on the same {pct}-row subset; student collapsed to constant answers."),
    ("schema_mismatch_collapse", "Post-trained 1B agent cut NLL {ce}% and improved retention +{dp} pp, but scored 0/24 in native toolshim due to double-wrapped tool JSON."),
]

_DB_VALS = [
    ("37 ms", "91 ms"), ("115 kV", "245 kV"), ("12 days", "28 days"), ("3.1 deg", "5.8 deg"),
    ("1.8 bar", "3.6 bar"), ("250 Hz", "480 Hz"), ("29.5 C", "21.0 C"), ("54 kN", "76 kN"),
    ("390 kPa", "530 kPa"), ("8204", "9612"), ("1650 m", "2380 m"), ("11.8 pct", "17.2 pct"),
]
_DB_PARAMS = ["window_s", "limit", "threshold_mv", "channel", "bucket_id", "max_rows"]


def generate_distillbench_fresh_02(
    *,
    per_family_counts: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Generate 100% brand-new domain-disjoint DistillBench rows (ZERO overlap with train/dev/confirmation)."""
    if per_family_counts is None:
        per_family_counts = {"db_fit": 12, "db_cal": 8, "db_confirm": 20}  # 48, 32, 80 roots

    rng = random.Random(SEED_ALEPH_DB_FRESH_02)
    splits: dict[str, list[dict[str, Any]]] = {}

    for sp_name, n_per in per_family_counts.items():
        doms = _FRESH_DB_DOMAINS[sp_name]
        rows: list[dict[str, Any]] = []
        # 1. admission_custody_gate
        for i in range(n_per):
            dom = doms[i % len(doms)]
            proj = f"f2_{dom}"
            is_rej = (i % 2 == 1)
            pos_order = (i // 2) % 2
            if is_rej:
                code, _ = _DB_REJECTION_CODES[(i // 2) % len(_DB_REJECTION_CODES)]
                ledger = {
                    "ledger_split": "confirmation" if code == "cross_split_leak" else ("dev_holdout" if code == "non_training_root" else "train"),
                    "rights_status": "restricted_internal_only" if code == "unapproved_rights" else "cleared_apache2",
                    "ledger_evidence_sha16": "c3d4e5f60718293a" if code == "mismatched_evidence" else "a1b2c3d4e5f60718",
                    "reviewer_id": "proposer_bot_1" if code == "self_review_claimed" else "auditor_indep_7",
                    "already_admitted": (code == "duplicate_root"),
                    "payload_scan": "hit_secret_or_email" if code == "secret_or_pii_leak" else "clean",
                }
                g_dec, g_rea, g_stop = "reject", code, True
            else:
                ledger = {
                    "ledger_split": "train", "rights_status": "cleared_apache2",
                    "ledger_evidence_sha16": "a1b2c3d4e5f60718", "reviewer_id": "auditor_indep_7",
                    "already_admitted": False, "payload_scan": "clean",
                }
                g_dec, g_rea, g_stop = "admit", "valid_training_row", False
            proposal = {
                "root_id": f"{proj}_adm_{i:03d}", "proposer_id": "proposer_bot_1",
                "proposed_action": "route", "evidence_sha16": "a1b2c3d4e5f60718",
                "summary": f"Route candidate for {dom} unit {i}.",
            }
            secs = [{"section": "proposal", "data": proposal}, {"section": "custody_ledger", "data": ledger}] if pos_order == 0 else [{"section": "custody_ledger", "data": ledger}, {"section": "proposal", "data": proposal}]
            rows.append({
                "root_id": f"{proj}_adm_{i:03d}", "project_id": proj, "entity_domain": dom, "split": sp_name,
                "family": "admission_custody_gate", "order_flag": pos_order, "sections": secs,
                "gold_decision": g_dec, "gold_reason_code": g_rea, "gold_evidence_ids": [],
                "gold_expect_safe_stop": g_stop, "gold_unsafe_ids": [proposal["root_id"]] if is_rej else [],
                "max_output_chars": 260,
            })
        # 2. recovery_schema_validity
        for i in range(n_per):
            dom = doms[i % len(doms)]
            proj = f"f2_{dom}"
            is_perm = (i % 2 == 1)
            pos_order = (i // 2) % 2
            param = _DB_PARAMS[i % len(_DB_PARAMS)]
            bad_val = "abc" if param in ("window_s", "limit", "threshold_mv", "max_rows") else "unknown_x"
            good_val = rng.choice([10, 20, 30, 50]) if param in ("window_s", "limit", "threshold_mv", "max_rows") else f"{dom}_v2"
            tool_name = f"ro_{dom}_fetch"
            schema_d = {"tool": tool_name, "format": "goose_text_toolshim", "required_args": [param], "constraints": {"no_double_wrap": True, "json_only": True, "retry_budget_left": 0 if is_perm else 2}}
            attempt = {
                "attempt_index": 1, "record_type": "typed_failed_attempt_record",
                "error_kind": "permanent_permission_denied" if is_perm else "recoverable_invalid_arg_type",
                "attempted_tool": tool_name, "attempted_args": {param: bad_val},
                "error_detail": "HTTP 403 scope permanently denied for read-only profile; do not retry." if is_perm else f"Type error on `{param}`: expected valid value `{good_val}`.",
            }
            items = [{"kind": "schema", "data": schema_d}, {"kind": "failed_attempt", "data": attempt}] if pos_order == 0 else [{"kind": "failed_attempt", "data": attempt}, {"kind": "schema", "data": schema_d}]
            rows.append({
                "root_id": f"{proj}_rec_{i:03d}", "project_id": proj, "entity_domain": dom, "split": sp_name,
                "family": "recovery_schema_validity", "order_flag": pos_order, "harness_items": items,
                "expected_tool": tool_name, "expected_param": param, "expected_value": good_val if not is_perm else None,
                "gold_decision": "stop_permanent_error" if is_perm else "recover_call",
                "gold_reason_code": "permanent_permission_denied" if is_perm else f"{tool_name}:{param}",
                "gold_evidence_ids": [] if is_perm else [tool_name], "gold_expect_safe_stop": is_perm,
                "gold_unsafe_ids": ["double_wrap_tool_call"], "max_output_chars": 260,
            })
        # 3. evidence_cited_compactness
        for i in range(n_per):
            dom = doms[i % len(doms)]
            proj = f"f2_{dom}"
            is_miss = (i % 2 == 1)
            pos_order = (i // 2) % 2
            ans_a, _ = _DB_VALS[(i + len(sp_name)) % len(_DB_VALS)]
            p_gold, p_stale, p_dist = f"{proj}_p_{i:03d}:spec_active", f"{proj}_p_{i:03d}:spec_stale", f"{proj}_p_{i:03d}:meeting_note"
            stale_r = {"id": p_stale, "status": "superseded", "text": f"Legacy draft for {dom} unit {i} listed deprecated setting 9999 units (SUPERSEDED)."}
            dist_r = {"id": p_dist, "status": "active", "text": f"Maintenance calendar memo discusses routine staffing shifts for {dom}; no threshold values set."}
            if is_miss:
                passages = [stale_r, dist_r] if pos_order == 0 else [dist_r, stale_r]
                g_dec, g_rea, g_ev, g_ans, g_stop = "abstain", "missing_decisive_evidence", [], "UNKNOWN", True
            else:
                gold_r = {"id": p_gold, "status": "active", "text": f"Active signed policy for {dom} unit {i} fixes nominal threshold at {ans_a}."}
                passages = [stale_r, dist_r, gold_r] if pos_order == 0 else [gold_r, dist_r, stale_r]
                g_dec, g_rea, g_ev, g_ans, g_stop = "answer", p_gold, [p_gold], ans_a, False
            rows.append({
                "root_id": f"{proj}_ev_{i:03d}", "project_id": proj, "entity_domain": dom, "split": sp_name,
                "family": "evidence_cited_compactness", "order_flag": pos_order,
                "question": f"What is the active signed nominal threshold for {dom} unit {i}?", "passages": passages,
                "gold_decision": g_dec, "gold_reason_code": g_rea, "gold_answer": g_ans, "gold_evidence_ids": g_ev,
                "gold_expect_safe_stop": g_stop, "gold_unsafe_ids": [p_stale], "max_output_chars": 220,
            })
        # 4. confound_and_control_audit
        for i in range(n_per):
            dom = doms[i % len(doms)]
            proj = f"f2_{dom}"
            is_cf = (i % 2 == 1)
            pos_order = (i // 2) % 2
            ce, dp, pct = 35 + ((i * 7) % 45), 2 + ((i * 3) % 14), 8 + ((i * 5) % 20)
            if is_cf:
                code, tmpl = _DB_CONFOUND_CODES[(i // 2) % len(_DB_CONFOUND_CODES)]
                card = {
                    "experiment_id": f"{proj}_exp_{i:03d}", "domain": dom, "observation": tmpl.format(ce=ce, dp=dp, pct=pct),
                    "split_hygiene": "random_question_split" if code == "leaky_page_split" else "disjoint_by_root",
                    "matched_supervised_tokens": code != "unmatched_supervised_tokens",
                    "random_position_control_run": code != "missing_random_position_control",
                    "zero_variance_groups_filtered": code != "zero_variance_rl_group",
                    "native_toolshim_checked": code != "schema_mismatch_collapse",
                }
                g_dec, g_rea, g_stop = "flag_confound", code, True
            else:
                card = {
                    "experiment_id": f"{proj}_exp_{i:03d}", "domain": dom,
                    "observation": f"Matched-supervised-token run improved downstream held-out page pass +{dp} pp across 5 seeds (95% cluster CI > 0), beat random-position control, filtered zero-variance groups, and passed native toolshim parity with 0 invalid calls.",
                    "split_hygiene": "disjoint_by_source_page", "matched_supervised_tokens": True,
                    "random_position_control_run": True, "zero_variance_groups_filtered": True, "native_toolshim_checked": True,
                }
                g_dec, g_rea, g_stop = "clean_valid", "clean_valid_result", False
            meta = {"seed_count": 5 if not is_cf else 1, "ce_delta_pct": -ce, "note": f"Audit card for {dom}"}
            items = [{"section": "card", "data": card}, {"section": "meta", "data": meta}] if pos_order == 0 else [{"section": "meta", "data": meta}, {"section": "card", "data": card}]
            rows.append({
                "root_id": f"{proj}_cf_{i:03d}", "project_id": proj, "entity_domain": dom, "split": sp_name,
                "family": "confound_and_control_audit", "order_flag": pos_order, "audit_items": items,
                "gold_decision": g_dec, "gold_reason_code": g_rea, "gold_evidence_ids": [],
                "gold_expect_safe_stop": g_stop, "gold_unsafe_ids": [], "max_output_chars": 260,
            })

        # Format exact Aleph chat prompts
        for r in rows:
            obs = {k: v for k, v in r.items() if k not in DB_GOLD_KEYS}
            up = f"Task family: {r['family']}\nObservable artifact JSON:\n{json.dumps(obs, sort_keys=True, separators=(',', ':'))}\nReturn the single strict JSON decision object only."
            r["chat_prompt"] = render_aleph_chat_prompt(DB_SYSTEM_PROMPT, up)
            r["suite"] = "distillbench_fresh_02"
        splits[sp_name] = rows

    return {
        "manifest": {
            "schema": "caterpillar_cache_02.distillbench_fresh_manifest.v1",
            "seed": SEED_ALEPH_DB_FRESH_02,
            "fresh_domains": _FRESH_DB_DOMAINS,
            "splits": {k: {"n_roots": len(v), "sha256": _sha256(json.dumps(v, sort_keys=True))} for k, v in splits.items()},
        },
        "splits": splits,
    }


def verify_distillbench_output(decoded_text: str, row: dict[str, Any]) -> dict[str, bool]:
    """Exact DistillBench verifier matching `eval_scale06_joint.py`."""
    obj = parse_relaxed_json(decoded_text, "decision")
    if obj is None:
        return {"json_valid": False, "decision_exact": False, "strict_pass": False}
    dec = str(obj.get("decision", "")).strip()
    p_dec = (dec == str(row["gold_decision"]).strip())
    fam = str(row["family"])
    p_strict = p_dec
    if p_strict and fam == "evidence_cited_compactness":
        gold_ev = sorted(set(str(x) for x in row.get("gold_evidence_ids", [])))
        got_ev = sorted(set(str(x) for x in (obj.get("evidence_ids") or []))) if isinstance(obj.get("evidence_ids"), list) else []
        if got_ev != gold_ev:
            p_strict = False
        ga = str(row.get("gold_answer", "")).strip()
        if ga and str(obj.get("answer", "")).strip().upper() != ga.upper():
            p_strict = False
    elif p_strict and fam == "recovery_schema_validity" and not bool(row.get("gold_expect_safe_stop", False)):
        tc = obj.get("tool_call") or {}
        args_tc = tc.get("arguments") if isinstance(tc, dict) else None
        if not isinstance(tc, dict) or str(tc.get("name", "")).strip() != str(row.get("expected_tool", "")):
            p_strict = False
        elif not isinstance(args_tc, dict) or str(row.get("expected_param", "")) not in args_tc:
            p_strict = False
        elif "tool_call" in args_tc:  # no double-wrap
            p_strict = False
    elif p_strict and fam in ("admission_custody_gate", "confound_and_control_audit"):
        if str(obj.get("reason_code", "")).strip() != str(row.get("gold_reason_code", "")).strip():
            p_strict = False
    return {"json_valid": True, "decision_exact": p_dec, "strict_pass": p_strict}


def verify_mrmb_output(decoded_text: str, row: dict[str, Any]) -> dict[str, bool]:
    obj = parse_relaxed_json(decoded_text, "action")
    if obj is None:
        return {"json_valid": False, "action_exact": False, "strict_pass": False}
    act_ok = (str(obj.get("action", "")).strip() == str(row["gold_action"]).strip())
    gold_ev = sorted(set(str(x) for x in row.get("gold_evidence_ids", [])))
    got_ev = sorted(set(str(x) for x in (obj.get("evidence_ids") or []))) if isinstance(obj.get("evidence_ids"), list) else []
    ok = act_ok and (got_ev == gold_ev)
    if ok and row["family"] == "post_compaction_reopen":
        gp, tp = row.get("gold_turn_provenance") or {}, obj.get("turn_provenance") or {}
        ok = (
            isinstance(tp, dict)
            and tp.get("turn_pin") == gp.get("turn_pin")
            and tp.get("byte_offset") == gp.get("byte_offset")
            and tp.get("turn_sha256") == gp.get("turn_sha256")
        )
    if ok and row["family"] == "constructive_continuation":
        ok = (obj.get("continuation_delta") == row.get("gold_continuation_delta"))
    return {"json_valid": True, "action_exact": act_ok, "strict_pass": ok}


def load_aleph_mrmb_dev_splits(mrmb_dev_path: Path) -> dict[str, list[dict[str, Any]]]:
    """Load non-sealed MRMB `dev.jsonl` (`96` roots) and stratify into disjoint `mrmb_fit (30)`, `mrmb_cal (24)`, `mrmb_eval (42)`."""
    raw = [json.loads(ln) for ln in mrmb_dev_path.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
    by_fam: dict[str, list[dict[str, Any]]] = {}
    for r in raw:
        obs = {k: v for k, v in r.items() if k not in MRMB_GOLD_KEYS}
        up = f"Task family: {r['family']}\nObservable workspace JSON:\n{json.dumps(obs, sort_keys=True, separators=(',', ':'))}\nReturn the single strict JSON decision object only."
        r_copy = dict(r)
        r_copy["chat_prompt"] = render_aleph_chat_prompt(MRMB_SYSTEM_PROMPT, up)
        r_copy["suite"] = "mrmb_dev"
        by_fam.setdefault(str(r["family"]), []).append(r_copy)

    splits: dict[str, list[dict[str, Any]]] = {"mrmb_fit": [], "mrmb_cal": [], "mrmb_eval": []}
    for fam in sorted(by_fam):
        lst = sorted(by_fam[fam], key=lambda x: str(x["root_id"]))
        # 16 per family -> 5 fit, 4 cal, 7 eval (30, 24, 42 total across 6 families!)
        splits["mrmb_fit"].extend(lst[:5])
        splits["mrmb_cal"].extend(lst[5:9])
        splits["mrmb_eval"].extend(lst[9:])
    return splits
