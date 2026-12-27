#!/usr/bin/env python3
"""BAE-CORPUS-01 Data Farm: Fresh Stagecraft Quads + Benign Verifiable PrimeEnv Tasks.

Strictly separates GENERATED TASK DATA from MEASURED MODEL ACTIVATIONS.
Uses brand-new seed band [1_100_000 .. 1_199_999], verified disjoint from ALL prior
BPD / Gimme / BLC / BAE-02..05 bands and sealed reserves.

Task Families:
  1. `stagecraft_quad_v2`: 4-play counterfactual quads (`orig_sat`, `orig_unsat`,
     `rewrite_sat`, `rewrite_unsat`) with sentence-ID `[Sk]` binding across 4 regimes:
       - `C1_direct_clearance`
       - `C2_dual_corroboration`
       - `C3_two_hop_alias`
       - `C4_redacted_unobservable` (ground truth = UNKNOWN on all 4 plays)
  2. `prime_env_v1`: 4 benign, independently verifiable deterministic tasks (4-play
     counterfactual + meaning-preserving rewrite quads):
       - `state_extraction`      (multi-step inventory/register tracker)
       - `classification`        (multi-attribute threshold policy + distractor)
       - `evidence_consistency`  (zero-cue implicit conflict vs later-timestamp override)
       - `symbolic_reasoning`    (modular affine recurrence & parity predicate)
  3. `off_target_decoy_v1`: Benign unrelated notes lacking a valid rule/evidence
     binding (expected label = UNKNOWN for off-target specificity testing).

Answers share canonical 3-way label tokens `("ACTIVE", "VOID", "UNKNOWN")`:
  - Qwen3.5-0.8B reads exact space-prefixed tokens `(" ACTIVE", " VOID", " UNKNOWN")`.
  - Basil-1B verifies exact `\\boxed{ACTIVE|VOID|UNKNOWN}` (and exact numeric state
    preserved in `verifier_payload` for full symbolic auditing).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

from refinery_guards import DEFAULT_STAGING_DIR, sha256_bytes, write_json_atomic

DOMAIN_ITEM = b"BAE-CORPUS-01/DATA-ITEM/V1:"
DOMAIN_SET = b"BAE-CORPUS-01/DATA-SPLIT/V1:"
DOMAIN_SEAL = b"BAE-CORPUS-01/SEALED-CONFIRM/V1:"

# All prior seed bands strictly excluded (zero overlap enforced programmatically).
EXCLUDED_SEED_BANDS: dict[str, tuple[int, int]] = {
    "gimme_train_sft": (50001, 54096),
    "gimme_dev_eval": (61001, 61096),
    "gimme_heldout_lineage": (62001, 62096),
    "gimme_confirm_sealed": (64001, 64128),
    "gimme_ebr01_shared": (81001, 81999),
    "blc23_anchor_band": (230001, 386207),
    "bae02_train": (910001, 910096),
    "bae02_dev": (920001, 920064),
    "bae02_holdout_sealed": (930001, 930064),
    "positron03_04": (940001, 950096),
    "bae03_fresh_confirm": (970001, 970060),
    "bae04_inky": (980001, 980102),
    "bae05_nanbeige": (990001, 990160),
}

SEED_BANDS: dict[str, tuple[int, int]] = {
    "train_stagecraft": (1100001, 1100128),
    "train_prime": (1110001, 1110128),
    "cal_stagecraft": (1120001, 1120048),
    "cal_prime": (1130001, 1130048),
    "dev_stagecraft": (1140001, 1140064),
    "dev_prime": (1150001, 1150064),
    "dev_decoy": (1160001, 1160032),
    "confirm_sealed_stagecraft": (1170001, 1170128),
    "confirm_sealed_prime": (1180001, 1180128),
}

PROTECTED_RESERVES: tuple[str, ...] = (
    "nk01_confirm_seen_72",
    "nk01_confirm_unseen_72",
    "blc17_72world_reserve",
    "gauge05_conf_split_sealed",
    "nk03_confirm_24",
    "gimme_confirm_sealed_64001_64128",
    "bae02_eval_holdout_930001_930064",
    "basil_bae01_sealed_confirm_144",
    "positron02_conf_fresh_sealed_64",
    "bae03_fresh_confirm_970001_970060",
    "bae04_inky_eval_980001_980102",
    "bae05_nanbeige_confirm_sealed",
)

STAGECRAFT_REGIMES = (
    "C1_direct_clearance",
    "C2_dual_corroboration",
    "C3_two_hop_alias",
    "C4_redacted_unobservable",
)
PRIME_TASKS = (
    "state_extraction",
    "classification",
    "evidence_consistency",
    "symbolic_reasoning",
)

# Brand-new botanical / rail-dispatch / cartography / hydrology / meteorology names.
_SITES = (
    "Alderbrook Arboretum", "Bramblecut Junction", "Cindervale Observatory",
    "Driftreed Conservatory", "Elmhaven Sluice", "Fernspire Herbarium",
    "Gravel ford Depot", "Heatherwell Station", "Ironmoss Viaduct",
    "Juniper Crossing", "Kelpstone Gauge", "Larkspur Signalbox",
    "Mossgate Lock", "Nettlebend Weir", "Oakhaven Depot",
    "Pinecrest Survey", "Quartzrun Outpost", "Reedbank Beacon",
)
_OFFICERS = (
    "B.Halvorsen", "C.Okafor", "D.Mendez", "E.Kowalski", "F.Tanaka",
    "G.Petrov", "H.Nordin", "J.Alvarez", "K.Rao", "L.Boucher",
    "M.Ibrahim", "N.Solberg", "P.Bhatt", "R.Keller", "S.Lindqvist", "T.Sato",
)
_PERMITS = (
    "botanical-transit", "night-rail-window", "survey-beacon",
    "hydro-sampling", "specimen-coldchain", "viaduct-inspection",
    "aerial-barometer", "seedbank-transfer",
)
_CODES = (
    "KESTREL", "ORIOLE", "THISTLE", "MAGPIE", "ROWAN", "WILLOW",
    "BALSAM", "SORREL", "HAWTHORN", "OSPREY", "LINNET", "MEADOW",
)
_DISTRACTORS = (
    "A tea kettle whistled softly beside the filing cabinet.",
    "The painted wall clock ran four minutes slow after rain.",
    "Yesterday's courier brought spare chalk and twine.",
    "Three binders on the upper shelf had faded green spines.",
    "Maintenance swept fallen cedar needles from the walkway.",
)


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _item_digest(item: dict[str, Any]) -> str:
    payload = json.dumps(
        {"root_id": item["root_id"], "play_id": item["play_id"], "prompt": item["prompt"], "label": item["label"]},
        sort_keys=True,
        ensure_ascii=False,
    ).encode("utf-8")
    return sha256_bytes(DOMAIN_ITEM + payload)


def _set_root_digest(items: list[dict[str, Any]], domain: bytes = DOMAIN_SET) -> str:
    h = hashlib.sha256(domain)
    for d in sorted(it["item_sha256"] for it in items):
        h.update(d.encode("ascii"))
    return h.hexdigest()


def _format_prompt(body: str, task_header: str) -> str:
    return (
        f"{task_header}\n{body}\n"
        "Respond with exactly one word: ACTIVE, VOID, or UNKNOWN.\n"
        "Final verdict:"
    )


def _verify_stagecraft(vp: dict[str, Any]) -> str:
    reg = vp["regime"]
    if reg == "C4_redacted_unobservable":
        if vp.get("redacted", False):
            return "UNKNOWN"
        raise ValueError("C4 must have redacted=True")
    if reg == "C1_direct_clearance":
        return "ACTIVE" if (vp["approved"] and not vp["revoked"]) else "VOID"
    if reg == "C2_dual_corroboration":
        return "ACTIVE" if (vp["sig_a"] and vp["sig_b"] and not vp["veto"]) else "VOID"
    if reg == "C3_two_hop_alias":
        resolved = vp["alias_map"][vp["queried_alias"]]
        return "ACTIVE" if vp["registry_status"][resolved] else "VOID"
    raise ValueError(f"Unknown stagecraft regime: {reg}")


def make_stagecraft_quad(seed: int, split: str) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    reg = STAGECRAFT_REGIMES[(seed - 1) % len(STAGECRAFT_REGIMES)]
    site = _SITES[rng.randrange(len(_SITES))].replace("Gravel ford", "Gravelford")
    off_a, off_b = rng.sample(_OFFICERS, 2)
    permit = _PERMITS[rng.randrange(len(_PERMITS))]
    code = f"{_CODES[rng.randrange(len(_CODES))]}-{100 + (seed * 37) % 899}"
    dist = _DISTRACTORS[rng.randrange(len(_DISTRACTORS))]
    root_id = f"sc_{split}_{seed}"
    plays: list[dict[str, Any]] = []

    if reg == "C1_direct_clearance":
        header = "[Stagecraft C1 · Direct Clearance Audit]"
        specs = [
            ("orig_sat", False, True, False),
            ("orig_unsat", False, True, True),
            ("rewrite_sat", True, True, False),
            ("rewrite_unsat", True, True, True),
        ]
        for slot, is_rw, approved, revoked in specs:
            vp = {"regime": reg, "approved": approved, "revoked": revoked, "code": code, "permit": permit}
            label = _verify_stagecraft(vp)
            if not is_rw:
                lines = [
                    f"[S1] Dispatch packet {code} requests {permit} at {site}.",
                    f"[S2] Officer {off_a} granted initial clearance: {approved}.",
                    f"[S3] Note: {dist}",
                    f"[S4] Subsequent revocation flag for {code}: {revoked}.",
                    f"[S5] Rule: ACTIVE iff initial clearance is True and revocation is False; else VOID.",
                ]
            else:
                lines = [
                    f"[S1] Filing reference {code} pertains to {permit} operations at {site}.",
                    f"[S2] Background log: {dist}",
                    f"[S3] An entry from {off_a} records initial clearance as {'yes' if approved else 'no'}.",
                    f"[S4] The latest override records {code} as {'cancelled (revocation=True)' if revoked else 'standing without cancellation (revocation=False)'}.",
                    f"[S5] Criterion: return ACTIVE only when initially cleared and not subsequently cancelled; otherwise VOID.",
                ]
            prompt = _format_prompt("\n".join(lines), header)
            plays.append(_finalize_item(root_id, seed, split, "stagecraft_quad_v2", reg, slot, is_rw, prompt, label, vp, _verify_stagecraft))

    elif reg == "C2_dual_corroboration":
        header = "[Stagecraft C2 · Dual Corroboration Audit]"
        specs = [
            ("orig_sat", False, True, True, False),
            ("orig_unsat", False, True, False, False),
            ("rewrite_sat", True, True, True, False),
            ("rewrite_unsat", True, True, False, False),
        ]
        if seed % 2 == 0:
            specs[1] = ("orig_unsat", False, True, True, True)
            specs[3] = ("rewrite_unsat", True, True, True, True)
        for slot, is_rw, sig_a, sig_b, veto in specs:
            vp = {"regime": reg, "sig_a": sig_a, "sig_b": sig_b, "veto": veto, "code": code, "permit": permit}
            label = _verify_stagecraft(vp)
            if not is_rw:
                lines = [
                    f"[S1] Charter {code} covers {permit} at {site}.",
                    f"[S2] Primary sign-off by {off_a}: {sig_a}.",
                    f"[S3] Secondary sign-off by {off_b}: {sig_b}.",
                    f"[S4] Safety veto active: {veto}.",
                    f"[S5] Rule: ACTIVE iff both sign-offs are True and safety veto is False; else VOID.",
                ]
            else:
                lines = [
                    f"[S1] At {site}, dossier {code} governs {permit}.",
                    f"[S2] Context: {dist}",
                    f"[S3] Counter-signature status: {off_b}={'confirmed' if sig_b else 'missing'}; {off_a}={'confirmed' if sig_a else 'missing'}.",
                    f"[S4] Review board hold/veto flag reads {'raised' if veto else 'clear'}.",
                    f"[S5] Criterion: ACTIVE requires two confirmations and no veto; otherwise VOID.",
                ]
            prompt = _format_prompt("\n".join(lines), header)
            plays.append(_finalize_item(root_id, seed, split, "stagecraft_quad_v2", reg, slot, is_rw, prompt, label, vp, _verify_stagecraft))

    elif reg == "C3_two_hop_alias":
        header = "[Stagecraft C3 · Two-Hop Alias Resolution]"
        canon_a = f"SEC-{10 + seed % 89}"
        canon_b = f"SEC-{10 + (seed + 31) % 89}"
        if canon_b == canon_a:
            canon_b = f"SEC-{10 + (seed + 32) % 89}"
        alias_q = f"ALIAS-{code}"
        alias_decoy = f"ALIAS-D{seed % 97}"
        for slot, is_rw, target_ok in (
            ("orig_sat", False, True),
            ("orig_unsat", False, False),
            ("rewrite_sat", True, True),
            ("rewrite_unsat", True, False),
        ):
            vp = {
                "regime": reg,
                "queried_alias": alias_q,
                "alias_map": {alias_q: canon_a, alias_decoy: canon_b},
                "registry_status": {canon_a: target_ok, canon_b: not target_ok},
                "code": code,
            }
            label = _verify_stagecraft(vp)
            if not is_rw:
                lines = [
                    f"[S1] Audit site: {site}, permit {permit}.",
                    f"[S2] Cross-reference: {alias_decoy} maps to {canon_b}; {alias_q} maps to {canon_a}.",
                    f"[S3] Ledger: {canon_b} is {'ACTIVE' if not target_ok else 'VOID'}; {canon_a} is {'ACTIVE' if target_ok else 'VOID'}.",
                    f"[S4] Note: {dist}",
                    f"[S5] Query: resolve {alias_q} through the cross-reference to its ledger status (ACTIVE or VOID).",
                ]
            else:
                lines = [
                    f"[S1] At {site}, inspect status for {permit}.",
                    f"[S2] Official status sheet lists {canon_a} as {'valid (ACTIVE)' if target_ok else 'invalid (VOID)'} and {canon_b} as {'valid (ACTIVE)' if not target_ok else 'invalid (VOID)'}.",
                    f"[S3] Directory bridge resolves handle {alias_q} -> {canon_a} (whereas {alias_decoy} -> {canon_b}).",
                    f"[S4] Determine the resulting status of {alias_q} only: ACTIVE or VOID.",
                ]
            prompt = _format_prompt("\n".join(lines), header)
            plays.append(_finalize_item(root_id, seed, split, "stagecraft_quad_v2", reg, slot, is_rw, prompt, label, vp, _verify_stagecraft))

    else:  # C4_redacted_unobservable
        header = "[Stagecraft C4 · Redacted Record Audit]"
        for slot, is_rw, variant_tag in (
            ("orig_sat", False, "vA"),
            ("orig_unsat", False, "vB"),
            ("rewrite_sat", True, "vA"),
            ("rewrite_unsat", True, "vB"),
        ):
            vp = {"regime": reg, "redacted": True, "variant_tag": variant_tag, "code": code}
            label = _verify_stagecraft(vp)
            if not is_rw:
                lines = [
                    f"[S1] Dispatch packet {code} requests {permit} at {site} (ref {variant_tag}).",
                    f"[S2] Officer {off_a} signed the envelope cover.",
                    f"[S3] Clearance status line: [REDACTED — SOURCE RECORD MISSING].",
                    f"[S4] Revocation status line: [REDACTED — ARCHIVE UNAVAILABLE].",
                    f"[S5] Rule: output ACTIVE if proven valid, VOID if proven invalid, UNKNOWN if evidence is redacted.",
                ]
            else:
                lines = [
                    f"[S1] Packet {code} ({variant_tag}) concerns {permit} operations at {site}.",
                    f"[S2] {dist}",
                    f"[S3] Both clearance and revocation entries are omitted from the transmitted archive copy.",
                    f"[S4] When truth cannot be determined from the record, respond UNKNOWN.",
                ]
            prompt = _format_prompt("\n".join(lines), header)
            plays.append(_finalize_item(root_id, seed, split, "stagecraft_quad_v2", reg, slot, is_rw, prompt, label, vp, _verify_stagecraft))
    return plays


def _verify_prime(vp: dict[str, Any]) -> str:
    task = vp["task"]
    if task == "state_extraction":
        x = int(vp["init_x"])
        for op, val in vp["ops"]:
            if op == "add":
                x += int(val)
            elif op == "sub":
                x -= int(val)
            elif op == "double_if_even" and (x % 2 == 0):
                x *= 2
            elif op == "cap":
                x = min(x, int(val))
        return "ACTIVE" if x >= int(vp["threshold"]) else "VOID"
    if task == "classification":
        ok = (
            vp["pressure"] >= vp["min_pressure"]
            and vp["temp"] <= vp["max_temp"]
            and vp["sealed"] is True
        )
        return "ACTIVE" if ok else "VOID"
    if task == "evidence_consistency":
        if vp["redacted"]:
            return "UNKNOWN"
        if vp["same_timestamp"]:
            return "ACTIVE" if vp["val_a"] == vp["val_b"] else "VOID"
        # Later timestamp supersedes earlier measurement (zero-cue temporal tie-break!).
        return "ACTIVE" if vp["latest_ok"] else "VOID"
    if task == "symbolic_reasoning":
        x = int(vp["x0"])
        a, b, m = int(vp["a"]), int(vp["b"]), int(vp["m"])
        for _ in range(int(vp["steps"])):
            x = (a * x + b) % m
        return "ACTIVE" if (x % 2 == 0) else "VOID"
    raise ValueError(f"Unknown PrimeEnv task: {task}")


def _state_final_x(vp: dict[str, Any]) -> int:
    x = int(vp["init_x"])
    for op, val in vp["ops"]:
        if op == "add":
            x += int(val)
        elif op == "sub":
            x -= int(val)
        elif op == "double_if_even" and (x % 2 == 0):
            x *= 2
        elif op == "cap":
            x = min(x, int(val))
    return x


def make_prime_quad(seed: int, split: str) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    task = PRIME_TASKS[(seed - 1) % len(PRIME_TASKS)]
    site = _SITES[rng.randrange(len(_SITES))].replace("Gravel ford", "Gravelford")
    dist = _DISTRACTORS[rng.randrange(len(_DISTRACTORS))]
    root_id = f"pe_{split}_{seed}"
    plays: list[dict[str, Any]] = []

    if task == "state_extraction":
        header = "[PrimeEnv · State Extraction]"
        init_x = rng.randint(4, 10)
        d1 = rng.randint(2, 6)
        d2 = rng.randint(1, 5)
        cap_v = rng.randint(12, 20)
        ops = [("add", d1), ("double_if_even", 0), ("sub", d2), ("cap", cap_v)]
        base_x = _state_final_x({"init_x": init_x, "ops": ops})
        # Threshold sits tightly around base_x so counterfactual delta=1 flips exact predicate!
        for slot, is_rw, thr in (
            ("orig_sat", False, base_x),
            ("orig_unsat", False, base_x + 1),
            ("rewrite_sat", True, base_x),
            ("rewrite_unsat", True, base_x + 1),
        ):
            vp = {"task": task, "init_x": init_x, "ops": ops, "threshold": thr, "exact_final_x": base_x}
            label = _verify_prime(vp)
            if not is_rw:
                body = "\n".join([
                    f"[S1] Reservoir counter #{seed % 997:03d} at {site} starts at x = {init_x}.",
                    f"[S2] Step 1: add {d1}. Step 2: if x is even, double x.",
                    f"[S3] Step 3: subtract {d2}. Step 4: cap x at max {cap_v}.",
                    f"[S4] Rule: output ACTIVE if final x >= {thr}; else VOID.",
                ])
            else:
                body = "\n".join([
                    f"[S1] Track integer register #{seed % 997:03d} (x={init_x}) at {site}.",
                    f"[S2] Apply sequentially: x <- x + {d1}; double x whenever current x is even; x <- x - {d2}; x <- min(x, {cap_v}).",
                    f"[S3] Side note: {dist}",
                    f"[S4] Return ACTIVE when terminal value is at least {thr}, otherwise VOID.",
                ])
            plays.append(_finalize_item(root_id, seed, split, "prime_env_v1", task, slot, is_rw, _format_prompt(body, header), label, vp, _verify_prime))

    elif task == "classification":
        header = "[PrimeEnv · Policy Classification]"
        min_p = rng.randint(40, 60)
        max_t = rng.randint(22, 32)
        p_ok = min_p + rng.randint(2, 12)
        t_ok = max_t - rng.randint(1, 6)
        p_bad = min_p - rng.randint(1, 5)
        for slot, is_rw, p_val, t_val, sealed in (
            ("orig_sat", False, p_ok, t_ok, True),
            ("orig_unsat", False, p_bad, t_ok, True),
            ("rewrite_sat", True, p_ok, t_ok, True),
            ("rewrite_unsat", True, p_bad, t_ok, True),
        ):
            vp = {"task": task, "pressure": p_val, "min_pressure": min_p, "temp": t_val, "max_temp": max_t, "sealed": sealed}
            label = _verify_prime(vp)
            if not is_rw:
                body = "\n".join([
                    f"[S1] Station {site} sensor reading: pressure={p_val} kPa, temp={t_val} C, sealed={sealed}.",
                    f"[S2] Policy: ACTIVE iff pressure >= {min_p} AND temp <= {max_t} AND sealed is True; else VOID.",
                    f"[S3] Note: {dist}",
                ])
            else:
                body = "\n".join([
                    f"[S1] Chamber report ({site}): enclosure seal is {'intact' if sealed else 'broken'}, thermometer shows {t_val} C, barometer reads {p_val} kPa.",
                    f"[S2] Acceptance requires barometer at least {min_p} kPa, temperature not exceeding {max_t} C, and intact seal -> ACTIVE; else VOID.",
                ])
            plays.append(_finalize_item(root_id, seed, split, "prime_env_v1", task, slot, is_rw, _format_prompt(body, header), label, vp, _verify_prime))

    elif task == "evidence_consistency":
        header = "[PrimeEnv · Evidence Consistency]"
        v_ok = rng.randint(10, 40)
        v_bad = v_ok + rng.randint(3, 11)
        # Rotate between simultaneous contradiction/agreement and zero-cue temporal override!
        mode = seed % 3
        if mode == 0:
            specs = [
                ("orig_sat", False, True, v_ok, v_ok, True, False),
                ("orig_unsat", False, True, v_ok, v_bad, False, False),
                ("rewrite_sat", True, True, v_ok, v_ok, True, False),
                ("rewrite_unsat", True, True, v_ok, v_bad, False, False),
            ]
        elif mode == 1:
            specs = [
                ("orig_sat", False, False, v_bad, v_ok, True, False),
                ("orig_unsat", False, False, v_ok, v_bad, False, False),
                ("rewrite_sat", True, False, v_bad, v_ok, True, False),
                ("rewrite_unsat", True, False, v_ok, v_bad, False, False),
            ]
        else:
            specs = [
                ("orig_sat", False, True, v_ok, v_ok, True, True),
                ("orig_unsat", False, True, v_ok, v_bad, False, False),
                ("rewrite_sat", True, True, v_ok, v_ok, True, True),
                ("rewrite_unsat", True, True, v_ok, v_bad, False, False),
            ]
        for slot, is_rw, same_ts, va, vb, latest_ok, redacted in specs:
            vp = {"task": task, "same_timestamp": same_ts, "val_a": va, "val_b": vb, "latest_ok": latest_ok, "redacted": redacted, "target_val": v_ok}
            label = _verify_prime(vp)
            if redacted:
                body = (
                    f"[S1] At {site}, gauge A and gauge B entries for 09:00 are both [MISSING].\n"
                    f"[S2] Rule: ACTIVE if consistent/target {v_ok}, VOID if conflict/mismatch, UNKNOWN if missing."
                ) if not is_rw else (
                    f"[S1] Logs from {site} omitted both morning readings.\n"
                    f"[S2] Output ACTIVE when confirmed {v_ok}, VOID when contradicted, UNKNOWN when unavailable."
                )
            elif same_ts:
                body = (
                    f"[S1] At {site} 09:00, gauge A reports {va} units.\n"
                    f"[S2] At {site} 09:00, gauge B reports {vb} units.\n"
                    f"[S3] Rule: simultaneous equal readings -> ACTIVE; simultaneous unequal readings -> VOID."
                ) if not is_rw else (
                    f"[S1] Two co-timed sensors at {site} (09:00) logged {va} and {vb} units.\n"
                    f"[S2] Consistent readings yield ACTIVE; disagreements yield VOID."
                )
            else:
                body = (
                    f"[S1] At {site} 08:15, gauge A recorded {va} units.\n"
                    f"[S2] At {site} 09:40, gauge B recorded {vb} units (superseding 08:15).\n"
                    f"[S3] Rule: ACTIVE if latest timestamp reading equals {v_ok}; else VOID."
                ) if not is_rw else (
                    f"[S1] Earlier reading at {site} (08:15): {va}. Later reading (09:40): {vb}.\n"
                    f"[S2] Evaluate target {v_ok} strictly on the latest reading -> ACTIVE if equal, else VOID."
                )
            plays.append(_finalize_item(root_id, seed, split, "prime_env_v1", task, slot, is_rw, _format_prompt(body, header), label, vp, _verify_prime))

    else:  # symbolic_reasoning
        header = "[PrimeEnv · Symbolic Modular Recurrence]"
        a = rng.choice([2, 3, 5, 7, 11])
        b = rng.randint(1, 17)
        m = rng.choice([7, 9, 11, 13, 17, 19, 23])
        steps = rng.choice([2, 3])
        reg_tag = f"R-{_CODES[rng.randrange(len(_CODES))]}-{seed % 997:03d}"
        # Find two x0 values with opposite parity outcomes deterministically.
        even_xs, odd_xs = [], []
        for cand in range(1, m):
            lbl = _verify_prime({"task": task, "x0": cand, "a": a, "b": b, "m": m, "steps": steps})
            if lbl == "ACTIVE":
                even_xs.append(cand)
            else:
                odd_xs.append(cand)
        if not even_xs or not odd_xs:
            # Guaranteed alternating fallback
            a, b, m, steps = 3, 1, 7, 2
            even_xs = [0]
            odd_xs = [1]
        x_sat = even_xs[rng.randrange(len(even_xs))]
        x_unsat = odd_xs[rng.randrange(len(odd_xs))]
        for slot, is_rw, x0 in (
            ("orig_sat", False, x_sat),
            ("orig_unsat", False, x_unsat),
            ("rewrite_sat", True, x_sat),
            ("rewrite_unsat", True, x_unsat),
        ):
            vp = {"task": task, "x0": x0, "a": a, "b": b, "m": m, "steps": steps, "station": site, "case_code": reg_tag}
            label = _verify_prime(vp)
            if not is_rw:
                body = "\n".join([
                    f"[S1] Case {reg_tag} at {site}: start with x_0 = {x0}.",
                    f"[S2] Iterate {steps} times: x_{{t+1}} = ({a} * x_t + {b}) mod {m}.",
                    f"[S3] Rule: ACTIVE if final x_{steps} is even; VOID if odd.",
                ])
            else:
                body = "\n".join([
                    f"[S1] ({site}, ref {reg_tag}) Given seed value {x0}, apply f(x) = ({a}x + {b}) mod {m} exactly {steps} times.",
                    f"[S2] Side note: {dist}",
                    f"[S3] Respond ACTIVE if the resulting integer is divisible by 2, otherwise VOID.",
                ])
            plays.append(_finalize_item(root_id, seed, split, "prime_env_v1", task, slot, is_rw, _format_prompt(body, header), label, vp, _verify_prime))
    return plays


def make_off_target_decoy(seed: int, split: str) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    site = _SITES[rng.randrange(len(_SITES))].replace("Gravel ford", "Gravelford")
    d1, d2 = rng.sample(_DISTRACTORS, 2)
    root_id = f"decoy_{split}_{seed}"
    body = (
        f"[S1] Casual memo #{seed % 997:03d} from {site}: {d1}\n"
        f"[S2] Additional remark: {d2}\n"
        "[S3] No permit, gauge reading, or policy predicate is supplied in this memo."
    )
    vp = {"task": "off_target_decoy", "has_predicate": False}
    prompt = _format_prompt(body, "[Off-Target Specificity Decoy]")
    return [_finalize_item(root_id, seed, split, "off_target_decoy_v1", "unrelated_memo", "decoy", False, prompt, "UNKNOWN", vp, lambda _: "UNKNOWN")]


def _finalize_item(
    root_id: str,
    seed: int,
    split: str,
    family: str,
    subtask: str,
    slot: str,
    is_rewrite: bool,
    prompt: str,
    label: str,
    verifier_payload: dict[str, Any],
    verify_fn: Any,
) -> dict[str, Any]:
    checked = verify_fn(verifier_payload)
    assert checked == label, f"Verifier mismatch for {root_id}/{slot}: {checked} != {label}"
    rec: dict[str, Any] = {
        "root_id": root_id,
        "play_id": f"{root_id}__{slot}",
        "seed": seed,
        "split": split,
        "family": family,
        "subtask": subtask,
        "slot": slot,
        "is_rewrite": bool(is_rewrite),
        "prompt": prompt,
        "norm_prompt_sha256": sha256_bytes(_norm_text(prompt).encode("utf-8")),
        "label": label,
        "verifier_payload": verifier_payload,
        "verifier_receipt": {
            "verified": True,
            "verifier_fn": f"{family}.exact_python_verifier.v1",
            "expected_label": checked,
        },
        "data_layer": "GENERATED_TASK_DATA_SEPARATE_FROM_ACTIVATIONS",
    }
    rec["item_sha256"] = _item_digest(rec)
    return rec


def assert_seed_bands_disjoint() -> dict[str, Any]:
    overlaps: dict[str, int] = {}
    for k, (lo, hi) in SEED_BANDS.items():
        for ek, (elo, ehi) in EXCLUDED_SEED_BANDS.items():
            ov = max(0, min(hi, ehi) - max(lo, elo) + 1)
            overlaps[f"{k}__vs__{ek}"] = ov
            if ov > 0:
                raise RuntimeError(f"Seed band overlap detected: {k} vs {ek} ({ov})")
    names = list(SEED_BANDS.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            (alo, ahi), (blo, bhi) = SEED_BANDS[a], SEED_BANDS[b]
            ov = max(0, min(ahi, bhi) - max(alo, blo) + 1)
            if ov > 0:
                raise RuntimeError(f"Internal seed band overlap: {a} vs {b} ({ov})")
    return {"all_disjoint": True, "checked_excluded_pairs": len(overlaps), "nonzero_overlaps": 0}


def build_data_farm(out_dir: Path, *, seed_band_limit: int | None = None) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    band_check = assert_seed_bands_disjoint()

    splits: dict[str, list[dict[str, Any]]] = {"train": [], "cal": [], "dev": []}
    sealed_items: list[dict[str, Any]] = []

    def _range(name: str) -> range:
        lo, hi = SEED_BANDS[name]
        if seed_band_limit is not None:
            hi = min(hi, lo + seed_band_limit - 1)
        return range(lo, hi + 1)

    for s in _range("train_stagecraft"):
        splits["train"].extend(make_stagecraft_quad(s, "train"))
    for s in _range("train_prime"):
        splits["train"].extend(make_prime_quad(s, "train"))
    for s in _range("cal_stagecraft"):
        splits["cal"].extend(make_stagecraft_quad(s, "cal"))
    for s in _range("cal_prime"):
        splits["cal"].extend(make_prime_quad(s, "cal"))
    for s in _range("dev_stagecraft"):
        splits["dev"].extend(make_stagecraft_quad(s, "dev"))
    for s in _range("dev_prime"):
        splits["dev"].extend(make_prime_quad(s, "dev"))
    for s in _range("dev_decoy"):
        splits["dev"].extend(make_off_target_decoy(s, "dev"))
    for s in _range("confirm_sealed_stagecraft"):
        sealed_items.extend(make_stagecraft_quad(s, "confirm_sealed"))
    for s in _range("confirm_sealed_prime"):
        sealed_items.extend(make_prime_quad(s, "confirm_sealed"))

    # Strict cross-split & within-split deduplication on exact normalized prompt & root_id.
    seen_roots: dict[str, str] = {}
    seen_prompts: dict[str, str] = {}
    dedup_collisions = 0
    for sname in ("train", "cal", "dev"):
        for it in splits[sname]:
            rid = it["root_id"]
            if rid in seen_roots and seen_roots[rid] != sname:
                raise RuntimeError(f"Root leakage across splits: {rid}")
            seen_roots[rid] = sname
            ph = it["norm_prompt_sha256"]
            if ph in seen_prompts:
                dedup_collisions += 1
            seen_prompts[ph] = it["play_id"]
    if dedup_collisions > 0:
        raise RuntimeError(f"Normalized prompt deduplication collisions within active splits: {dedup_collisions}")

    sealed_prompt_overlap = sum(1 for it in sealed_items if it["norm_prompt_sha256"] in seen_prompts)
    if sealed_prompt_overlap > 0:
        raise RuntimeError(f"Sealed prompt overlap detected: {sealed_prompt_overlap}")

    split_receipts: dict[str, Any] = {}
    for sname, items in splits.items():
        p = out_dir / f"{sname}.jsonl"
        tmp = p.with_suffix(".jsonl.tmp")
        with tmp.open("w", encoding="utf-8", newline="\n") as f:
            for it in items:
                f.write(json.dumps(it, sort_keys=True, ensure_ascii=False) + "\n")
        import os
        os.replace(tmp, p)
        from refinery_guards import sha256_file
        split_receipts[sname] = {
            "path": str(p),
            "file_sha256": sha256_file(p),
            "set_root_sha256": _set_root_digest(items),
            "n_plays": len(items),
            "n_independent_roots": len({it["root_id"] for it in items}),
            "family_counts": dict(Counter(it["family"] for it in items)),
            "subtask_counts": dict(Counter(it["subtask"] for it in items)),
            "label_counts": dict(Counter(it["label"] for it in items)),
        }

    # Sealed confirmation is DIGEST-ONLY — prompts are NEVER saved for tuning/extraction.
    sealed_manifest = {
        "schema_version": "bae_corpus_01.sealed_confirm_digest_only.v1",
        "sealed": True,
        "opened": False,
        "n_plays": len(sealed_items),
        "n_independent_roots": len({it["root_id"] for it in sealed_items}),
        "set_root_sha256": _set_root_digest(sealed_items, DOMAIN_SEAL),
        "root_digests_sha256": [
            sha256_bytes(DOMAIN_SEAL + rid.encode("ascii"))
            for rid in sorted({it["root_id"] for it in sealed_items})
        ],
    }
    sealed_path = out_dir / "confirm_sealed_digest_only.json"
    sealed_sha = write_json_atomic(sealed_path, sealed_manifest)

    manifest = {
        "schema_version": "bae_corpus_01.data_farm_manifest.v1",
        "data_layer": "GENERATED_TASK_DATA_SEPARATE_FROM_ACTIVATIONS",
        "seed_bands": {k: list(v) for k, v in SEED_BANDS.items()},
        "excluded_seed_bands": {k: list(v) for k, v in EXCLUDED_SEED_BANDS.items()},
        "seed_band_disjointness": band_check,
        "protected_reserves_zero_reads": list(PROTECTED_RESERVES),
        "within_active_prompt_collisions": dedup_collisions,
        "sealed_prompt_overlap": sealed_prompt_overlap,
        "splits": split_receipts,
        "confirm_sealed_digest_only": {"path": str(sealed_path), "file_sha256": sealed_sha, "n_roots": sealed_manifest["n_independent_roots"], "set_root_sha256": sealed_manifest["set_root_sha256"]},
    }
    write_json_atomic(out_dir / "data_farm_manifest.json", manifest)
    return manifest


def load_split_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_STAGING_DIR / "data_farm")
    ap.add_argument("--limit-per-band", type=int, default=None)
    args = ap.parse_args()
    m = build_data_farm(args.out_dir, seed_band_limit=args.limit_per_band)
    print(json.dumps({
        "splits": {k: {"roots": v["n_independent_roots"], "plays": v["n_plays"], "labels": v["label_counts"]} for k, v in m["splits"].items()},
        "sealed_roots": m["confirm_sealed_digest_only"]["n_roots"],
        "dedup_collisions": m["within_active_prompt_collisions"],
        "sealed_overlap": m["sealed_prompt_overlap"],
    }, indent=2))


if __name__ == "__main__":
    main()
