#!/usr/bin/env python3
"""Exact train-only reproduction of BAE-CORPUS-01 (#453 @ 2fec7ecc).

Reproduces strictly the non-sealed `train` split (`train_stagecraft` [1100001..1100128]
and `train_prime` [1110001..1110128], 256 roots = 1,024 plays) and verifies its
exact JSONL SHA-256 against `#453`'s `shard_manifest.json`:
  expected train.jsonl sha256 = 3ae61b2e8489646ad55b5cb30da7ca253d3ee2e0ffd33ca2f799791f73c09bad

NEVER generates, reads, or touches the 256 historic sealed confirmation roots.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from typing import Any

DOMAIN_ITEM = b"BAE-CORPUS-01/DATA-ITEM/V1:"
EXPECTED_PR453_TRAIN_JSONL_SHA256 = (
    "3ae61b2e8489646ad55b5cb30da7ca253d3ee2e0ffd33ca2f799791f73c09bad"
)

TRAIN_SEED_BANDS: dict[str, tuple[int, int]] = {
    "train_stagecraft": (1100001, 1100128),
    "train_prime": (1110001, 1110128),
}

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


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _item_digest(item: dict[str, Any]) -> str:
    payload = json.dumps(
        {"root_id": item["root_id"], "play_id": item["play_id"], "prompt": item["prompt"], "label": item["label"]},
        sort_keys=True,
        ensure_ascii=False,
    ).encode("utf-8")
    return _sha256_bytes(DOMAIN_ITEM + payload)


def _format_prompt(body: str, task_header: str) -> str:
    return (
        f"{task_header}\n{body}\n"
        "Respond with exactly one word: ACTIVE, VOID, or UNKNOWN.\n"
        "Final verdict:"
    )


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
        "norm_prompt_sha256": _sha256_bytes(_norm_text(prompt).encode("utf-8")),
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


def _make_stagecraft_quad(seed: int, split: str) -> list[dict[str, Any]]:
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

    else:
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


def _make_prime_quad(seed: int, split: str) -> list[dict[str, Any]]:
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

    else:
        header = "[PrimeEnv · Symbolic Modular Recurrence]"
        a = rng.choice([2, 3, 5, 7, 11])
        b = rng.randint(1, 17)
        m = rng.choice([7, 9, 11, 13, 17, 19, 23])
        steps = rng.choice([2, 3])
        reg_tag = f"R-{_CODES[rng.randrange(len(_CODES))]}-{seed % 997:03d}"
        even_xs, odd_xs = [], []
        for cand in range(1, m):
            lbl = _verify_prime({"task": task, "x0": cand, "a": a, "b": b, "m": m, "steps": steps})
            if lbl == "ACTIVE":
                even_xs.append(cand)
            else:
                odd_xs.append(cand)
        if not even_xs or not odd_xs:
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


def generate_bc01_train_only() -> dict[str, Any]:
    """Generate ONLY the non-sealed BAE-CORPUS-01 train split (256 roots, 1,024 plays)."""
    items: list[dict[str, Any]] = []
    lo_sc, hi_sc = TRAIN_SEED_BANDS["train_stagecraft"]
    for s in range(lo_sc, hi_sc + 1):
        items.extend(_make_stagecraft_quad(s, "train"))
    lo_pe, hi_pe = TRAIN_SEED_BANDS["train_prime"]
    for s in range(lo_pe, hi_pe + 1):
        items.extend(_make_prime_quad(s, "train"))

    raw_jsonl = "".join(json.dumps(it, sort_keys=True, ensure_ascii=False) + "\n" for it in items).encode("utf-8")
    got_sha = _sha256_bytes(raw_jsonl)
    matches = got_sha == EXPECTED_PR453_TRAIN_JSONL_SHA256
    assert matches, f"BC01 train.jsonl SHA-256 mismatch: got {got_sha}, expected {EXPECTED_PR453_TRAIN_JSONL_SHA256}"
    return {
        "n_roots": len({it["root_id"] for it in items}),
        "n_plays": len(items),
        "train_jsonl_sha256": got_sha,
        "expected_pr453_sha256": EXPECTED_PR453_TRAIN_JSONL_SHA256,
        "matches_pr453_manifest": matches,
        "items": items,
    }


if __name__ == "__main__":
    res = generate_bc01_train_only()
    print(f"BC01 train verified: roots={res['n_roots']} plays={res['n_plays']} sha={res['train_jsonl_sha256']} match={res['matches_pr453_manifest']}")
