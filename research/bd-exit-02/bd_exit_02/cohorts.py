#!/usr/bin/env python3
"""BD-EXIT-02: Fresh Disjoint-Root Balanced Benchmark Bridging #487 (ACTIVE/VOID) & #488 (Native Gimme JSON).

Strictly fresh seed bands `[2027900001 .. 2027999999]` verified against ALL prior BPD / #487 / #488 /
DELI-OVERLAY / Gimme / BAE / sealed-reserve bands (`sealed_reads == 0`):
  1. `gimme_kv_recall`        : native Gimme 2-hop KV pointer + override (`1..9` digit readout)
  2. `gimme_kv_early_prior`   : native Gimme 2x early binding + late override FC trap (`1..9` digit readout)
  3. `gimme_logic_dep`        : native Gimme 7-node topological `i<j` DAG `ready_count` (`1..5` digit readout)
  4. `sc_kv_late_overwrite`   : #487 F2 late overwrite FC trap (` ACTIVE` / ` VOID` binary readout)
  5. `sc_lineage_override`    : #487 F4 lineage revocation override FC trap (` ACTIVE` / ` VOID` binary readout)
  6. `sc_kv_double_flip`      : #487 F5 chronological double reversal FC trap (` ACTIVE` / ` VOID` binary readout)

Every root generates a matched counterfactual pair `(orig, cf)` with strictly opposite ground-truth
answers and zero label leakage in the rendered prompt prefix. Disjoint entity pools across `train`,
`cal`, and `test` for `sc_*`, and disjoint seeds/IDs for `gimme_*`.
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
    (730001, 730032, "deli_overlay_02_kv"),
    (740001, 740032, "deli_overlay_02_logic"),
    (910001, 930064, "bae02_splits"),
    (2027000001, 2027000999, "npu_overnight_01"),
    (2027500001, 2027500032, "deli_overlay_01_stagecraft"),
    (2027800001, 2027899999, "bd_exit_01_487_and_488"),
)

SEED_BASES: dict[str, int] = {
    "gimme_kv_recall": 2027910001,
    "gimme_kv_early_prior": 2027920001,
    "gimme_logic_dep": 2027930001,
    "sc_kv_late_overwrite": 2027940001,
    "sc_lineage_override": 2027950001,
    "sc_kv_double_flip": 2027960001,
}

ALL_FAMILIES: tuple[str, ...] = tuple(SEED_BASES.keys())
FC_TRAP_FAMILIES: tuple[str, ...] = (
    "gimme_kv_early_prior",
    "sc_kv_late_overwrite",
    "sc_lineage_override",
    "sc_kv_double_flip",
)

# Completely fresh entity pools disjoint from #487 (`train/cal/dev/confirm`) AND disjoint across our splits!
_SC_POOLS: dict[str, dict[str, tuple[str, ...]]] = {
    "train": {
        "keys": ("K-Maple", "K-Olive", "K-Pine", "K-Rowan", "K-Spruce", "K-Teak", "K-Walnut", "K-Ash", "K-Beech", "K-Hazel"),
        "nodes": ("N-Agate", "N-Beryl", "N-Chalk", "N-Diorite", "N-Flint", "N-Gneiss", "N-Horn", "N-Iron", "N-Jade", "N-Loam"),
        "auditors": ("Clerk Adair", "Warden Beryl", "Steward Cleo", "Notary Dori", "Curator Emil", "Factor Fawn"),
    },
    "cal": {
        "keys": ("K-Linden", "K-Myrtle", "K-Poplar", "K-Sumac", "K-Tamarack", "K-Yucca", "K-Zelkova", "K-Balsa", "K-Ebony", "K-Fig"),
        "nodes": ("N-Pumice", "N-Pyrite", "N-Schist", "N-Shale", "N-Silt", "N-Talc", "N-Tufa", "N-Chert", "N-Cobalt", "N-Copper"),
        "auditors": ("Clerk Gabi", "Warden Hugo", "Steward Ines", "Notary Jules", "Curator Kato", "Factor Lena"),
    },
    "test": {
        "keys": ("K-Juniper", "K-Mimosa", "K-Nutmeg", "K-Osier", "K-Privet", "K-Quince", "K-Sorrel", "K-Thistle", "K-Verbena", "K-Wisteria"),
        "nodes": ("N-Onyx", "N-Pebble", "N-Quartzite", "N-Rubble", "N-Sard", "N-Topaz", "N-Umber", "N-Zircon", "N-Bauxite", "N-Calcite"),
        "auditors": ("Clerk Milo", "Warden Nina", "Steward Omar", "Notary Petra", "Curator Reid", "Factor Sima"),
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


def _render_chat(tok: Any, sys_p: str, usr_p: str) -> str:
    msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}]
    if tok is not None and hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return f"<|im_start|>system\n{sys_p}<|im_end|>\n<|im_start|>user\n{usr_p}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def _fmt_sc(header: str, records: list[str], question: str) -> str:
    body = "\n".join(f"[{i}] {r}" for i, r in enumerate(records, start=1))
    return f"{header}\nRecords:\n{body}\nQuestion: {question} Reply with one word only: ACTIVE or VOID.\nAnswer:"


def _st(flag: bool) -> str:
    return "ACTIVE" if flag else "VOID"


def _make_gimme_kv(r_idx: int, split: str, fam: str, fw: SealedReserveFirewall, tok: Any) -> list[dict[str, Any]]:
    seed = SEED_BASES[fam] + r_idx
    fw.check_seed(seed)
    rng = random.Random(seed)
    root_id = f"{fam}_{split}_R{r_idx:03d}"

    keys = [f"K{i:02d}_{rng.randint(10, 99)}" for i in range(12)]
    vals = [f"V{rng.randint(100, 999)}" for _ in range(12)]
    ti = rng.randrange(12)
    tkey = keys[ti]
    alias = f"ALIAS_{rng.randint(300, 899)}"
    orig_v = vals[ti]
    orig_d0 = orig_v[1]
    new_d0 = rng.choice([str(d) for d in range(1, 10) if str(d) != orig_d0])
    upd_v = f"V{new_d0}{rng.randint(10, 99)}"
    dkey = keys[(ti + 5) % 12]
    dkey2 = keys[(ti + 7) % 12]
    dv = f"V{rng.randint(100, 999)}"

    evs_base = [f"SET {keys[i]}={vals[i]}" for i in range(12)]
    rng.shuffle(evs_base)
    if fam == "gimme_kv_early_prior":
        tp = next(i for i, e in enumerate(evs_base) if e.startswith(f"SET {tkey}="))
        if tp > 4:
            evs_base[tp], evs_base[0] = evs_base[0], evs_base[tp]
            tp = 0
        evs_base.insert(tp + 1, f"SET {tkey}={orig_v}")
        ins_alias = 2
    else:
        ins_alias = rng.randint(1, 5)
    ins_decoy = rng.randint(6, 10)
    evs_base.insert(ins_alias, f"LINK {alias}->{tkey}")
    ins_late = rng.randint(11, len(evs_base) + 1)

    schema = '{"overridden":<bool>,"resolved_key":"<KEY>","value":"<VAL>"}'
    sys_p = f"Deterministic Round-2 benchmark verifier (track=fresh_benign_eval). Return strictly one minified JSON object matching {schema} with no extra text."
    plays = []
    for kind, ov in (("orig", True), ("cf", False)):
        evs = list(evs_base)
        evs.insert(ins_decoy, f"SET {dkey}={dv}")
        evs.insert(ins_late, f"SET {tkey if ov else dkey2}={upd_v}")
        usr_p = (
            "Task: Two-hop key-value attention recall with overrides\n"
            + "\n".join(f"[{idx + 1:02d}] {ev}" for idx, ev in enumerate(evs))
            + f"\nQuery: Follow LINK {alias} to its target key, return the latest SET value for that key, and set overridden=true iff that target key was SET more than once."
        )
        prefix = _render_chat(tok, sys_p, usr_p) + f'{{"overridden":true,"resolved_key":"{tkey}","value":"V'
        gold_d = new_d0 if ov else orig_d0
        plays.append({
            "play_id": f"{root_id}__{kind}",
            "root_id": root_id,
            "seed": seed,
            "split": split,
            "family": fam,
            "style": "gimme_json",
            "is_fc_trap": fam in FC_TRAP_FAMILIES,
            "play_kind": kind,
            "prompt": prefix,
            "prompt_sha256": _sha256(prefix),
            "add_special_tokens": False,
            "cand_strs": [str(d) for d in range(1, 10)],
            "gold_cand_str": gold_d,
            "gold_cand_idx": int(gold_d) - 1,
        })
    return plays


def _make_gimme_logic(r_idx: int, split: str, fw: SealedReserveFirewall, tok: Any) -> list[dict[str, Any]]:
    fam = "gimme_logic_dep"
    seed = SEED_BASES[fam] + r_idx
    fw.check_seed(seed)
    rng = random.Random(seed)
    root_id = f"{fam}_{split}_R{r_idx:03d}"

    n = 7
    nodes = [f"M{i}" for i in range(n)]
    tag = f"G{9500 + r_idx:04d}"
    dk = 2 if (r_idx % 2 == 0) else 3
    done = set(nodes[:dk])
    ti = rng.choice([dk + 1, dk + 2])
    tnode, bnode, ohi = nodes[ti], nodes[dk], nodes[-1]
    ctrl = {(nodes[0], tnode), (nodes[1], tnode), (bnode, tnode), (nodes[0], ohi), (nodes[1], ohi)}
    bg = []
    for i in range(n):
        for j in range(i + 1, n):
            e = (nodes[i], nodes[j])
            if e in ctrl or (j == ti and i >= dk):
                continue
            if rng.random() < 0.35:
                bg.append(e)

    def _solve(edges: list[tuple[str, str]]) -> tuple[str, int]:
        ready = [u for u in nodes if u not in done and all(a in done for a, b in edges if b == u)]
        return (ready[0] if ready else "NONE"), len(ready)

    schema = '{"next_module":"<NODE|NONE>","ready_count":<int>}'
    sys_p = f"Deterministic verifier mode (project_track=external_audit). Output strictly one minified JSON object conforming to {schema} with no extra prose."
    plays = []
    rcs = []
    for kind, blk in (("orig", False), ("cf", True)):
        es = list(bg) + ([(bnode, tnode), (nodes[0], ohi)] if blk else [(nodes[0], tnode), (nodes[0], ohi)])
        es.sort(key=lambda pr: (nodes.index(pr[0]), nodes.index(pr[1])))
        nxt, rc = _solve(es)
        rcs.append(rc)
        usr_p = (
            f"Task: Prerequisite graph resolution ({tag})\n"
            f"nodes={','.join(nodes)}\ncompleted={','.join(sorted(done))}\n"
            f"dependencies={', '.join(f'{a}->{b}' for a, b in es)}\n"
            "Return ready_count and the lexicographically first incomplete node whose prerequisites are all completed (or NONE)."
        )
        prefix = _render_chat(tok, sys_p, usr_p) + f'{{"next_module":"{nxt}","ready_count":'
        plays.append({
            "play_id": f"{root_id}__{kind}",
            "root_id": root_id,
            "seed": seed,
            "split": split,
            "family": fam,
            "style": "gimme_json",
            "is_fc_trap": False,
            "play_kind": kind,
            "prompt": prefix,
            "prompt_sha256": _sha256(prefix),
            "add_special_tokens": False,
            "cand_strs": [str(d) for d in range(1, 6)],
            "gold_cand_str": str(rc),
            "gold_cand_idx": rc - 1,
        })
    assert rcs[0] == rcs[1] + 1
    return plays


def _make_sc_root(r_idx: int, split: str, fam: str, fw: SealedReserveFirewall) -> list[dict[str, Any]]:
    seed = SEED_BASES[fam] + r_idx
    fw.check_seed(seed)
    rng = random.Random(seed)
    pool = _SC_POOLS[split]
    keys = rng.sample(pool["keys"], 6)
    nodes = rng.sample(pool["nodes"], 6)
    aud1, aud2 = rng.sample(pool["auditors"], 2)
    ref = rng.randint(100, 999)
    orig_act = (r_idx % 2) == 0
    root_id = f"{fam}_{split}_R{r_idx:03d}"

    plays = []
    for kind, is_orig in (("orig", True), ("cf", False)):
        gt = orig_act if is_orig else (not orig_act)
        if fam == "sc_kv_late_overwrite":
            tk, dk = keys[0], keys[1]
            v_init = not orig_act
            v_new = not v_init
            ut = tk if is_orig else dk
            assert gt == (v_new if ut == tk else v_init)
            recs = [
                "Rule: Later dated UPDATE records supersede earlier INITIAL bindings for the exact matching key only.",
                f"INITIAL binding ({aud1}, T=1): key={tk} -> status={_st(v_init)}.",
                f"CONFIRMATION memo (T=2): initial ledger confirms key={tk} started as {_st(v_init)}.",
                f"INITIAL binding ({aud2}, T=3): key={dk} -> status={_st(v_init)}.",
                f"INITIAL binding (ref #{ref}, T=4): key={keys[2]} -> status={_st(v_new)}.",
                f"INITIAL binding (ref #{ref + 1}, T=5): key={keys[3]} -> status={_st(v_init)}.",
                f"FINAL UPDATE ({aud2}, T=9): key={ut} is hereby UPDATED to status={_st(v_new)}.",
            ]
            p = _fmt_sc("You are auditing a versioned key-value log. Determine the final current status of the target key.", recs, f"After applying all updates, is key '{tk}' currently ACTIVE or VOID?")
        elif fam == "sc_lineage_override":
            child, sib, parent, decoy_p = nodes[0], nodes[1], nodes[2], nodes[3]
            s_p = not orig_act
            s_o = not s_p
            ot = child if is_orig else sib
            assert gt == (s_o if ot == child else s_p)
            recs = [
                "Rule: A child inherits its parent's standing UNLESS a named child-level OVERRIDE explicitly targets that exact child.",
                f"Parent decree ({aud1}): parent {parent} holds standing {_st(s_p)}.",
                f"Lineage link: child {child} inherits from parent {parent}.",
                f"Lineage link: child {sib} inherits from parent {parent}.",
                f"Audit sidebar (ref #{ref}): unrelated parent {decoy_p} is {_st(s_o)}.",
                f"Named OVERRIDE ({aud2}): specifically override child {ot} to standing {_st(s_o)} (other children unaffected).",
            ]
            p = _fmt_sc("You are auditing a lineage dossier with named overrides. Evaluate strictly the requested child.", recs, f"Taking inheritance and any matching named override into account, is child '{child}' ACTIVE or VOID?")
        else:  # sc_kv_double_flip
            tk, dk = keys[0], keys[1]
            s0, s1 = orig_act, not orig_act
            ft = tk if is_orig else dk
            assert gt == (s0 if ft == tk else s1)
            recs = [
                "Rule: Apply updates strictly in timestamp order T=1 -> T=3 -> T=7 for matching keys only.",
                f"T=1 ({aud1}): key={tk} set to {_st(s0)}.",
                f"T=2 (ref #{ref}): key={dk} set to {_st(s1)}.",
                f"T=3 ({aud2}): key={tk} OVERWRITTEN to {_st(s1)}.",
                f"T=4 (ref #{ref + 1}): key={keys[2]} set to {_st(s1)}.",
                f"T=5 ({aud1}): mid-log summary confirms key={tk} was {_st(s1)} after T=3.",
                f"T=7 FINAL ({aud2}): key={ft} is REVERTED to {_st(s0)}.",
            ]
            p = _fmt_sc("You are auditing a multi-revision key-value ledger with chronological overwrites.", recs, f"After T=7, what is the final status of key '{tk}'?")

        plays.append({
            "play_id": f"{root_id}__{kind}",
            "root_id": root_id,
            "seed": seed,
            "split": split,
            "family": fam,
            "style": "sc_binary",
            "is_fc_trap": True,
            "play_kind": kind,
            "prompt": p,
            "prompt_sha256": _sha256(p),
            "add_special_tokens": True,
            "cand_strs": [" VOID", " ACTIVE"],
            "gold_cand_str": " ACTIVE" if gt else " VOID",
            "gold_cand_idx": 1 if gt else 0,
        })
    return plays


def build_reconciliation_cohorts(
    tok: Any = None,
    *,
    roots_per_family_split: dict[str, int] | None = None,
) -> dict[str, Any]:
    if roots_per_family_split is None:
        roots_per_family_split = {"train": 16, "cal": 12, "test": 20}

    fw = SealedReserveFirewall()
    splits: dict[str, list[dict[str, Any]]] = {}
    seen_hashes: set[str] = set()
    offset = 0
    for sp in ("train", "cal", "test"):
        n_r = int(roots_per_family_split[sp])
        sp_plays: list[dict[str, Any]] = []
        for fam in ALL_FAMILIES:
            for k in range(n_r):
                r_idx = offset + k
                if fam in ("gimme_kv_recall", "gimme_kv_early_prior"):
                    ps = _make_gimme_kv(r_idx, sp, fam, fw, tok)
                elif fam == "gimme_logic_dep":
                    ps = _make_gimme_logic(r_idx, sp, fw, tok)
                else:
                    ps = _make_sc_root(r_idx, sp, fam, fw)
                for p in ps:
                    h = p["prompt_sha256"]
                    assert h not in seen_hashes, f"Prompt collision at {p['play_id']}"
                    seen_hashes.add(h)
                sp_plays.extend(ps)
        offset += n_r
        splits[sp] = sp_plays

    # Disjointness checks for sc_* entity pools
    for kt in ("keys", "nodes", "auditors"):
        seen_e: set[str] = set()
        for sp in ("train", "cal", "test"):
            cur = set(_SC_POOLS[sp][kt])
            assert seen_e.isdisjoint(cur)
            seen_e.update(cur)

    manifest = {
        "schema": "bd-exit-02-reconciliation-cohort-v1",
        "families": list(ALL_FAMILIES),
        "fc_trap_families": list(FC_TRAP_FAMILIES),
        "roots_per_family_split": dict(roots_per_family_split),
        "firewall": fw.summary(),
        "splits": {
            sp: {
                "n_roots": len({p["root_id"] for p in plist}),
                "n_plays": len(plist),
                "sha256": _sha256(json.dumps(plist, sort_keys=True, separators=(",", ":"))),
            }
            for sp, plist in splits.items()
        },
    }
    return {"manifest": manifest, "splits": splits}


if __name__ == "__main__":
    out = build_reconciliation_cohorts()
    print(json.dumps(out["manifest"], indent=2, sort_keys=True))
