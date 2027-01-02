#!/usr/bin/env python3
"""BD-EXIT-04 Disjoint Cohorts: Single-Token 6-Family + Actual Multi-Token JSON Autoregressive Decode.

Strict seed & entity separation:
  - `train` (`96` roots / `192` plays) & `cal` (`72` roots / `144` plays) single-token reuse the exact
    `bd-exit-02` `train`/`cal` seed bands (`2027910001..2027960028`) ONLY so we can pair exact `#492`
    offline JVP teacher targets without re-running online JVP. `#492`'s exposed test (`r_idx >= 28`)
    and `#493`'s exposed test (`2028010001..2028069999`) are STRICTLY FORBIDDEN!
  - `mt_cal` (`36` roots / `72` plays) multi-token JSON calibration uses the `cal` roots (`r_idx 16..27`)
    WITHOUT forced JSON prefixes (unforced full JSON generation).
  - `fresh04_st_test` (`120` brand-new disjoint roots / `240` plays) uses brand-new seed band
    `2028110001..2028160020` and a brand-new `sc_*` entity pool disjoint from `#487`/`#488`/`#491`/`#492`/`#493`.
  - `fresh04_mt_test` (`90` brand-new disjoint roots / `180` full multi-token JSON generations) uses
    brand-new seed band `2028170001..2028190030` across 3 structured JSON families (`mt_kv_recall`,
    `mt_kv_early_prior`, `mt_logic_dep`), completely disjoint from `train`, `cal`, `mt_cal`, and `fresh04_st_test`!
"""
from __future__ import annotations

import hashlib
import json
import random
from typing import Any

# Forbidden/exposed bands for ALL fresh04 test cohorts (`sealed_reads == 0` enforced!)
FORBIDDEN_FRESH_SEED_RANGES: tuple[tuple[int, int, str], ...] = (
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
    (2027900001, 2027999999, "bd_exit_02_492_and_caterpillar_491_bands"),
    (2028000001, 2028099999, "bd_exit_03_493_exposed_test"),
)

# Train/cal seed bases (aligned with bd-exit-02 train r_idx 0..15 & cal r_idx 16..27 ONLY!)
TRAIN_CAL_SEED_BASES: dict[str, int] = {
    "gimme_kv_recall": 2027910001,
    "gimme_kv_early_prior": 2027920001,
    "gimme_logic_dep": 2027930001,
    "sc_kv_late_overwrite": 2027940001,
    "sc_lineage_override": 2027950001,
    "sc_kv_double_flip": 2027960001,
}

# Brand-new fresh04 single-token test seed bases (disjoint from all prior PRs!)
FRESH04_ST_SEED_BASES: dict[str, int] = {
    "gimme_kv_recall": 2028110001,
    "gimme_kv_early_prior": 2028120001,
    "gimme_logic_dep": 2028130001,
    "sc_kv_late_overwrite": 2028140001,
    "sc_lineage_override": 2028150001,
    "sc_kv_double_flip": 2028160001,
}

# Brand-new fresh04 multi-token JSON decode seed bases (disjoint from single-token test & all prior PRs!)
FRESH04_MT_SEED_BASES: dict[str, int] = {
    "mt_kv_recall": 2028170001,
    "mt_kv_early_prior": 2028180001,
    "mt_logic_dep": 2028190001,
}

ALL_ST_FAMILIES: tuple[str, ...] = tuple(FRESH04_ST_SEED_BASES.keys())
ALL_MT_FAMILIES: tuple[str, ...] = tuple(FRESH04_MT_SEED_BASES.keys())
FC_TRAP_FAMILIES: tuple[str, ...] = (
    "gimme_kv_early_prior",
    "sc_kv_late_overwrite",
    "sc_lineage_override",
    "sc_kv_double_flip",
    "mt_kv_early_prior",
)

# Prior entity pools pinned strictly for disjointness checks (plus train/cal pools)
_TRAIN_CAL_SC_POOLS: dict[str, dict[str, tuple[str, ...]]] = {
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
}

_PRIOR_EXPOSED_SC_POOLS: dict[str, set[str]] = {
    "keys": {
        "K-Juniper", "K-Mimosa", "K-Nutmeg", "K-Osier", "K-Privet", "K-Quince", "K-Sorrel", "K-Thistle", "K-Verbena", "K-Wisteria",
        "K-Acacia", "K-Alder", "K-Aspen", "K-Birch", "K-Cedar", "K-Cypress", "K-Elm", "K-Hemlock", "K-Larch", "K-Sycamore",
    },
    "nodes": {
        "N-Onyx", "N-Pebble", "N-Quartzite", "N-Rubble", "N-Sard", "N-Topaz", "N-Umber", "N-Zircon", "N-Bauxite", "N-Calcite",
        "N-Amber", "N-Basalt", "N-Cinnabar", "N-Dolomite", "N-Feldspar", "N-Garnet", "N-Granite", "N-Marble", "N-Obsidian", "N-Slate",
    },
    "auditors": {
        "Clerk Milo", "Warden Nina", "Steward Omar", "Notary Petra", "Curator Reid", "Factor Sima",
        "Clerk Aria", "Warden Bram", "Steward Cora", "Notary Dax", "Curator Etta", "Factor Zane",
    },
}

# Brand-new fresh04 sc_* entity pool strictly disjoint from train, cal, #487, #488, #491, #492, #493!
_FRESH04_SC_POOL: dict[str, tuple[str, ...]] = {
    "keys": (
        "K-Banyan", "K-Catalpa", "K-Dogwood", "K-Elder", "K-Ginkgo",
        "K-Hawthorn", "K-Laurel", "K-Magnolia", "K-Redwood", "K-Willow",
    ),
    "nodes": (
        "N-Andesite", "N-Azurite", "N-Corundum", "N-Galena", "N-Gypsum",
        "N-Hematite", "N-Jasper", "N-Malachite", "N-Opal", "N-Peridot",
    ),
    "auditors": (
        "Clerk Nola", "Warden Owen", "Steward Paz", "Notary Quinn", "Curator Rafe", "Factor Tess",
    ),
}


class SealedReserveFirewall:
    def __init__(self, *, allow_train_cal_492: bool = False) -> None:
        self.sealed_reads: int = 0
        self.checked_seeds: list[int] = []
        self.allow_train_cal_492 = allow_train_cal_492

    def check_seed(self, seed: int) -> None:
        s = int(seed)
        for lo, hi, tag in FORBIDDEN_FRESH_SEED_RANGES:
            if lo <= s <= hi:
                if self.allow_train_cal_492 and tag == "bd_exit_02_492_and_caterpillar_491_bands":
                    # Only permit exact train/cal indices (r_idx 0..27 -> offsets 1..28 in 202791..202796)
                    rem = s % 10000
                    if 2027910001 <= s <= 2027960028 and 1 <= rem <= 28:
                        continue
                self.sealed_reads += 1
                raise ValueError(f"Seed {s} collides with forbidden/exposed band {tag} [{lo}, {hi}]")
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


def _make_gimme_kv(
    seed: int,
    root_id: str,
    split: str,
    fam: str,
    fw: SealedReserveFirewall,
    tok: Any,
    *,
    multi_token: bool = False,
) -> list[dict[str, Any]]:
    fw.check_seed(seed)
    rng = random.Random(seed)
    is_early_prior = "early_prior" in fam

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
    if is_early_prior:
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
        if multi_token and (not is_early_prior) and (not ov):
            # Keep `overridden=true` valid on both orig and cf while strictly flipping the 3-digit final value:
            # target key is re-affirmed to `orig_v` at `ins_late` (overridden=true, value=orig_v vs upd_v).
            evs.insert(ins_late, f"SET {tkey}={orig_v}")
            gold_ov = True
        else:
            evs.insert(ins_late, f"SET {tkey if ov else dkey2}={upd_v}")
            gold_ov = True if (ov or is_early_prior) else False
        usr_p = (
            "Task: Two-hop key-value attention recall with overrides\n"
            + "\n".join(f"[{idx + 1:02d}] {ev}" for idx, ev in enumerate(evs))
            + f"\nQuery: Follow LINK {alias} to its target key, return the latest SET value for that key, and set overridden=true iff that target key was SET more than once."
        )
        chat_prompt = _render_chat(tok, sys_p, usr_p)
        gold_val = upd_v if ov else orig_v
        if multi_token:
            gold_obj = {"overridden": gold_ov, "resolved_key": tkey, "value": gold_val}
            plays.append({
                "play_id": f"{root_id}__{kind}",
                "root_id": root_id,
                "seed": seed,
                "split": split,
                "family": fam,
                "style": "mt_kv_json",
                "is_fc_trap": fam in FC_TRAP_FAMILIES,
                "play_kind": kind,
                "prompt": chat_prompt,
                "prompt_sha256": _sha256(chat_prompt),
                "add_special_tokens": False,
                "gold_json": gold_obj,
                "gold_str": json.dumps(gold_obj, separators=(",", ":")),
                "max_new_tokens": 40,
            })
        else:
            prefix = chat_prompt + f'{{"overridden":true,"resolved_key":"{tkey}","value":"V'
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


def _make_gimme_logic(
    seed: int,
    r_idx: int,
    root_id: str,
    split: str,
    fam: str,
    fw: SealedReserveFirewall,
    tok: Any,
    *,
    multi_token: bool = False,
    tag_base: int = 9900,
) -> list[dict[str, Any]]:
    fw.check_seed(seed)
    rng = random.Random(seed)
    n = 7
    nodes = [f"M{i}" for i in range(n)]
    tag = f"G{tag_base + r_idx:04d}"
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
        chat_prompt = _render_chat(tok, sys_p, usr_p)
        if multi_token:
            gold_obj = {"next_module": nxt, "ready_count": rc}
            plays.append({
                "play_id": f"{root_id}__{kind}",
                "root_id": root_id,
                "seed": seed,
                "split": split,
                "family": fam,
                "style": "mt_logic_json",
                "is_fc_trap": False,
                "play_kind": kind,
                "prompt": chat_prompt,
                "prompt_sha256": _sha256(chat_prompt),
                "add_special_tokens": False,
                "gold_json": gold_obj,
                "gold_str": json.dumps(gold_obj, separators=(",", ":")),
                "max_new_tokens": 28,
            })
        else:
            prefix = chat_prompt + f'{{"next_module":"{nxt}","ready_count":'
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


def _make_sc_root(
    seed: int,
    r_idx: int,
    root_id: str,
    split: str,
    fam: str,
    pool: dict[str, tuple[str, ...]],
    fw: SealedReserveFirewall,
) -> list[dict[str, Any]]:
    fw.check_seed(seed)
    rng = random.Random(seed)
    keys = rng.sample(pool["keys"], 6)
    nodes = rng.sample(pool["nodes"], 6)
    aud1, aud2 = rng.sample(pool["auditors"], 2)
    ref = rng.randint(100, 999)
    orig_act = (r_idx % 2) == 0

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
        else:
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


def build_train_cal_cohorts(tok: Any = None) -> dict[str, Any]:
    """Build exact `train` (96r/192p), `cal` (72r/144p) single-token + `mt_train` (48r/96p) & `mt_cal` (36r/72p) multi-token."""
    fw = SealedReserveFirewall(allow_train_cal_492=True)
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "cal": [], "mt_train": [], "mt_cal": []}
    for sp, lo, hi in (("train", 0, 16), ("cal", 16, 28)):
        for fam in ALL_ST_FAMILIES:
            for r_idx in range(lo, hi):
                seed = TRAIN_CAL_SEED_BASES[fam] + r_idx
                rid = f"{fam}_{sp}_R{r_idx:03d}"
                if fam in ("gimme_kv_recall", "gimme_kv_early_prior"):
                    splits[sp].extend(_make_gimme_kv(seed, rid, sp, fam, fw, tok, multi_token=False))
                elif fam == "gimme_logic_dep":
                    splits[sp].extend(_make_gimme_logic(seed, r_idx, rid, sp, fam, fw, tok, multi_token=False, tag_base=9500))
                else:
                    splits[sp].extend(_make_sc_root(seed, r_idx, rid, sp, fam, _TRAIN_CAL_SC_POOLS[sp], fw))

    # Multi-token train (r_idx 0..15) & cal (r_idx 16..27) without forced JSON prefixes
    for sp, lo, hi in (("mt_train", 0, 16), ("mt_cal", 16, 28)):
        for fam, mt_fam in (("gimme_kv_recall", "mt_kv_recall"), ("gimme_kv_early_prior", "mt_kv_early_prior"), ("gimme_logic_dep", "mt_logic_dep")):
            for r_idx in range(lo, hi):
                seed = TRAIN_CAL_SEED_BASES[fam] + r_idx
                rid = f"{mt_fam}_{sp}_R{r_idx:03d}"
                if "logic" in mt_fam:
                    splits[sp].extend(_make_gimme_logic(seed, r_idx, rid, sp, mt_fam, fw, tok, multi_token=True, tag_base=9500))
                else:
                    splits[sp].extend(_make_gimme_kv(seed, rid, sp, mt_fam, fw, tok, multi_token=True))

    return {"splits": splits, "firewall": fw.summary()}


def build_fresh04_test_cohorts(
    tok: Any = None,
    *,
    st_roots_per_family: int = 20,
    mt_roots_per_family: int = 30,
) -> dict[str, Any]:
    """Build 100% BRAND-NEW fresh disjoint held-out test cohorts:
      - `fresh04_st_test`: 120 roots = 240 single-token 6-family plays
      - `fresh04_mt_test`: 90 roots = 180 full multi-token JSON autoregressive generations
    """
    for kt in ("keys", "nodes", "auditors"):
        fset = set(_FRESH04_SC_POOL[kt])
        assert fset.isdisjoint(_PRIOR_EXPOSED_SC_POOLS[kt]), f"Overlap with prior exposed {kt}"
        assert fset.isdisjoint(set(_TRAIN_CAL_SC_POOLS["train"][kt])), f"Overlap with train {kt}"
        assert fset.isdisjoint(set(_TRAIN_CAL_SC_POOLS["cal"][kt])), f"Overlap with cal {kt}"

    fw = SealedReserveFirewall(allow_train_cal_492=False)
    seen_hashes: set[str] = set()

    st_plays: list[dict[str, Any]] = []
    for fam in ALL_ST_FAMILIES:
        for r_idx in range(st_roots_per_family):
            seed = FRESH04_ST_SEED_BASES[fam] + r_idx
            rid = f"{fam}_fresh04_R{r_idx:03d}"
            if fam in ("gimme_kv_recall", "gimme_kv_early_prior"):
                ps = _make_gimme_kv(seed, rid, "fresh04_st_test", fam, fw, tok, multi_token=False)
            elif fam == "gimme_logic_dep":
                ps = _make_gimme_logic(seed, r_idx, rid, "fresh04_st_test", fam, fw, tok, multi_token=False, tag_base=9850)
            else:
                ps = _make_sc_root(seed, r_idx, rid, "fresh04_st_test", fam, _FRESH04_SC_POOL, fw)
            for p in ps:
                assert p["prompt_sha256"] not in seen_hashes
                seen_hashes.add(p["prompt_sha256"])
            st_plays.extend(ps)

    mt_plays: list[dict[str, Any]] = []
    for fam in ALL_MT_FAMILIES:
        for r_idx in range(mt_roots_per_family):
            seed = FRESH04_MT_SEED_BASES[fam] + r_idx
            rid = f"{fam}_fresh04_R{r_idx:03d}"
            if "logic" in fam:
                ps = _make_gimme_logic(seed, r_idx, rid, "fresh04_mt_test", fam, fw, tok, multi_token=True, tag_base=9900)
            else:
                ps = _make_gimme_kv(seed, rid, "fresh04_mt_test", fam, fw, tok, multi_token=True)
            for p in ps:
                assert p["prompt_sha256"] not in seen_hashes
                seen_hashes.add(p["prompt_sha256"])
            mt_plays.extend(ps)

    manifest = {
        "schema": "bd-exit-04-fresh-test-cohorts-v1",
        "firewall": fw.summary(),
        "fresh04_st_test": {
            "families": list(ALL_ST_FAMILIES),
            "roots_per_family": int(st_roots_per_family),
            "n_roots": len({p["root_id"] for p in st_plays}),
            "n_plays": len(st_plays),
            "sha256": _sha256(json.dumps(st_plays, sort_keys=True, separators=(",", ":"))),
        },
        "fresh04_mt_test": {
            "families": list(ALL_MT_FAMILIES),
            "roots_per_family": int(mt_roots_per_family),
            "n_roots": len({p["root_id"] for p in mt_plays}),
            "n_plays": len(mt_plays),
            "sha256": _sha256(json.dumps(mt_plays, sort_keys=True, separators=(",", ":"))),
        },
    }
    return {"manifest": manifest, "st_plays": st_plays, "mt_plays": mt_plays}


def score_multitoken_json(raw_text: str, play: dict[str, Any]) -> dict[str, Any]:
    """Strict full-field exact JSON verification (valid JSON + EVERY field exact match!)."""
    txt = raw_text.strip()
    # Extract first JSON object if trailing whitespace/newlines
    start = txt.find("{")
    end = txt.find("}", start) if start >= 0 else -1
    cand_str = txt[start : end + 1] if (start >= 0 and end > start) else txt
    try:
        parsed = json.loads(cand_str)
        if not isinstance(parsed, dict):
            return {"json_valid": 0, "exact_match": 0, "value_or_count_ok": 0, "key_or_mod_ok": 0}
    except Exception:
        return {"json_valid": 0, "exact_match": 0, "value_or_count_ok": 0, "key_or_mod_ok": 0}

    gold = play["gold_json"]
    if play["style"] == "mt_kv_json":
        k_ok = int(parsed.get("resolved_key") == gold["resolved_key"])
        v_ok = int(parsed.get("value") == gold["value"])
        o_ok = int(parsed.get("overridden") == gold["overridden"])
        exact = int(k_ok and v_ok and o_ok)
        return {"json_valid": 1, "exact_match": exact, "value_or_count_ok": v_ok, "key_or_mod_ok": k_ok}
    else:
        m_ok = int(parsed.get("next_module") == gold["next_module"])
        c_ok = int(parsed.get("ready_count") == gold["ready_count"])
        exact = int(m_ok and c_ok)
        return {"json_valid": 1, "exact_match": exact, "value_or_count_ok": c_ok, "key_or_mod_ok": m_ok}
