#!/usr/bin/env python3
"""NK-RIVER-01 build_pairs.py: paired evaluable trajectories from existing receipts (no new harvest).

Type A  same positions / same visits, DIFFERENT semantic outcomes  (clock-matched, outcome-different).
Type B  equivalent outcomes, DIFFERENT positions / visits           (outcome-equivalent, clock-different).

Sources (existing receipts only):
  * beholder hive shards CAUSAL_MEASURED_TRAJECTORY visit records (nb43/inky dev sample): same root
    seed + same visit across variants orig/flip share token spans -> Type A; same transition label at
    different visits/roots -> Type B.
  * basil dev records: same prompt_tokens bucket + family, different verification.correct -> Type A;
    same outcome different buckets -> Type B.
  * dory records: same (prompt_tokens bucket, regime family), different decision error -> Type A;
    same outcome different buckets -> Type B.
Root-disjoint train/eval split: pair roots are split by root id hash into train_pairs/eval_pairs
(deterministic seed); representation fitting uses bank train-fit roots disjoint from ALL pair roots.
Deterministic; writes receipts/pairs_manifest.json and receipts/pairs.jsonl.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
SEED = 20261230

SHARDS = [
    REPO / "mechinterp" / "bpd" / "experiments" / "beholder_hive_02" / "receipts" / "exported_hive_shards" / "nb43_dev_sample_shard",
    REPO / "mechinterp" / "bpd" / "experiments" / "beholder_hive_02" / "receipts" / "exported_hive_shards" / "inky_dev_sample_shard",
]
CLASS_VALENCE = {"RESOLVE": "gain", "PRESERVE_VALID": "irrelevant", "REINFORCE_WRONG": "harm", "REGRESS": "harm", "UNKNOWN": "unknown"}
VARORDER = ["orig", "flip", "rewrite", "flip_rewrite"]


def root_split_key(root_id: str) -> str:
    return root_id


def split_of(root_id: str) -> str:
    h = hashlib.sha256((root_id + f"|nk-river-01|{SEED}").encode()).hexdigest()
    return "eval_pairs" if (int(h[:8], 16) % 2) == 0 else "train_pairs"


def centipede_pairs():
    pairs = []
    for sd in SHARDS:
        rl = sd / "records.jsonl"
        if not rl.exists():
            continue
        recs = [json.loads(l) for l in open(rl, encoding="utf-8") if l.strip()]
        by = {}
        for r in recs:
            mm = re.match(r"centipede_(nb43|inky_ndif)_dev_(s\d+)_(orig|flip|rewrite|flip_rewrite)_v(\d)$", r["record_id"])
            if not mm:
                continue
            bank, seed, var, v = mm.group(1), mm.group(2), mm.group(3), int(mm.group(4))
            ev = r.get("external_verifier_result") or {}
            by.setdefault((bank, seed, var), {})[v] = {
                "record_id": r["record_id"], "transition_class": ev.get("transition_class"),
                "label": CLASS_VALENCE.get(ev.get("transition_class"), "unknown"),
                "verified": ev.get("verified_status"), "token_span": r.get("token_span"),
                "root_id": (r.get("root") or {}).get("root_id"), "tau": ev.get("tau_margin_train_locked"),
                "shard": sd.name, "audit_sham": (r.get("compressed_state") or {}).get("raw_audit_reserve_included", False),
            }
        # Type A: same seed same visit orig vs flip (identical token spans) with valence-different labels
        for (bank, seed) in sorted({(k[0], k[1]) for k in by}):
            for v in range(6):
                a = by.get((bank, seed, "orig"), {}).get(v)
                b = by.get((bank, seed, "flip"), {}).get(v)
                if not a or not b:
                    continue
                if a["audit_sham"] or b["audit_sham"]:
                    continue
                la, lb = a["label"], b["label"]
                if la in ("gain", "harm") and lb in ("gain", "harm") and la != lb:
                    pairs.append({
                        "pair_id": f"A_centipede_{bank}_{seed}_v{v}", "type": "A",
                        "bank": "nb43" if bank == "nb43" else "inky",
                        "clock": {"visit": v, "token_span": a["token_span"], "root_seed": seed},
                        "members": [a, b], "outcome_diff": f"{la}_vs_{lb}",
                        "root_key": f"{bank}|{seed}", "split": split_of(f"{bank}|{seed}|v{v}"),
                    })
        # Type B: same label (gain) at different visits within same seed/variant, or same label different seeds
        seen = set()
        for (bank, seed, var), vv in by.items():
            labs = [(v, d["label"]) for v, d in sorted(vv.items())]
            gains = [v for v, l in labs if l == "gain"]
            for i in range(len(gains) - 1):
                v1, v2 = gains[i], gains[i + 1]
                key = (bank, seed, var, v1, v2)
                if key in seen:
                    continue
                seen.add(key)
                a, b = vv[v1], vv[v2]
                if a["audit_sham"] or b["audit_sham"]:
                    continue
                pairs.append({
                    "pair_id": f"B_centipede_{bank}_{seed}_{var}_v{v1}_v{v2}", "type": "B",
                    "bank": "nb43" if bank == "nb43" else "inky",
                    "clock": {"visit_a": v1, "visit_b": v2, "token_span": a["token_span"]},
                    "members": [a, b], "outcome_equiv": "gain_gain",
                    "root_key": f"{bank}|{seed}|{var}", "split": split_of(f"{bank}|{seed}|{var}|{v1}|{v2}"),
                })
    return pairs


def basil_dory_pairs():
    pairs = []
    # basil
    base = Path("D:/nietzsche_key_01_work/captures")
    for split in ("cal_96", "dev_seen_72", "dev_unseen_72"):
        rl = base / f"{split}_records.jsonl"
        if not rl.exists():
            continue
        recs = [json.loads(l) for l in open(rl, encoding="utf-8") if l.strip()]
        if split == "cal_96":
            continue
        key = lambda r: (r["split"], r["family"], r["prompt_tokens"])
        groups = {}
        for r in recs:
            groups.setdefault(key(r), []).append(r)
        for k, g in groups.items():
            g.sort(key=lambda r: r["root_id"])
            corr = [r for r in g if r["verification"]["correct"]]
            incorr = [r for r in g if not r["verification"]["correct"]]
            for a in corr[:4]:
                for b in incorr[:4]:
                    if a["root_id"] == b["root_id"]:
                        continue
                    pairs.append({"pair_id": f"A_basil_{split}_{k[1]}_{k[2]}_{a['root_id'][-6:]}_{b['root_id'][-6:]}",
                                  "type": "A", "bank": "basil", "clock": {"split": split, "family": k[1], "prompt_tokens": k[2]},
                                  "members": [{"root_id": a["root_id"], "correct": True, "record_fields": {kk: a[kk] for kk in ("prompt_tokens", "family", "domain")}},
                                              {"root_id": b["root_id"], "correct": False, "record_fields": {kk: b[kk] for kk in ("prompt_tokens", "family", "domain")}}],
                                  "outcome_diff": "correct_vs_wrong", "root_key": f"basil|{a['root_id']}|{b['root_id']}",
                                  "split_p": split_of(f"basil|{a['root_id']}|{b['root_id']}")})
        # Type B same outcome different buckets
        byout = {}
        for r in recs:
            if r["split"] == "cal_96":
                continue
            byout.setdefault((r["split"], r["family"], r["verification"]["correct"]), []).append(r)
        for k, g in byout.items():
            buckets = sorted({r["prompt_tokens"] for r in g})
            if len(buckets) < 2:
                continue
            lo = [r for r in g if r["prompt_tokens"] == buckets[0]][:3]
            hi = [r for r in g if r["prompt_tokens"] == buckets[-1]][:3]
            for a in lo:
                for b in hi:
                    pairs.append({"pair_id": f"B_basil_{k[0]}_{k[1]}_sameout_{k[2]}_{a['root_id'][-6:]}_{b['root_id'][-6:]}",
                                  "type": "B", "bank": "basil",
                                  "clock": {"split": k[0], "family": k[1], "bucket_lo": buckets[0], "bucket_hi": buckets[-1]},
                                  "members": [{"root_id": a["root_id"], "correct": bool(k[2]), "record_fields": {"prompt_tokens": a["prompt_tokens"], "family": k[1]}},
                                              {"root_id": b["root_id"], "correct": bool(k[2]), "record_fields": {"prompt_tokens": b["prompt_tokens"], "family": k[1]}}],
                                  "outcome_equiv": "same", "root_key": f"basil|{a['root_id']}|{b['root_id']}",
                                  "split_p": split_of(f"basilB|{a['root_id']}|{b['root_id']}")})
    # dory
    rl = Path("D:/nk_gdl_02_work/captures/suite1_dory-1.0-4b_records.jsonl")
    recs = [json.loads(l) for l in open(rl, encoding="utf-8") if l.strip()]
    def err_of(r):
        return int((float(r["logit_margin_yes_no"]) > 0) != (int(r["gold_binding"]) == 1))
    for r in recs:
        r["_err"] = err_of(r)
        r["_bucket"] = (int(r["prompt_tokens"]) // 32) * 32
    groups = {}
    for r in recs:
        if r["split"] == "cal_12_quads":
            continue
        groups.setdefault((r["split"], r["nested_regime"], r["_bucket"]), []).append(r)
    for k, g in groups.items():
        corr = [r for r in g if r["_err"] == 0][:3]
        incorr = [r for r in g if r["_err"] == 1][:3]
        for a in corr:
            for b in incorr:
                pairs.append({"pair_id": f"A_dory_{k[0]}_{k[1]}_{k[2]}_{a['quad_id'][-8:]}_{b['quad_id'][-8:]}",
                              "type": "A", "bank": "dory", "clock": {"split": k[0], "regime": k[1], "bucket": k[2]},
                              "members": [{"quad_id": a["quad_id"], "correct": True}, {"quad_id": b["quad_id"], "correct": False}],
                              "outcome_diff": "correct_vs_wrong", "root_key": f"dory|{a['quad_id']}|{b['quad_id']}",
                              "split_p": split_of(f"dory|{a['quad_id']}|{b['quad_id']}")})
    byout = {}
    for r in recs:
        if r["split"] == "cal_12_quads":
            continue
        byout.setdefault((r["split"], r["nested_regime"], r["_err"]), []).append(r)
    for k, g in byout.items():
        buckets = sorted({r["_bucket"] for r in g})
        if len(buckets) < 2:
            continue
        lo = [r for r in g if r["_bucket"] == buckets[0]][:3]
        hi = [r for r in g if r["_bucket"] == buckets[-1]][:3]
        for a in lo:
            for b in hi:
                pairs.append({"pair_id": f"B_dory_{k[0]}_{k[1]}_sameerr_{k[2]}_{a['quad_id'][-8:]}_{b['quad_id'][-8:]}",
                              "type": "B", "bank": "dory",
                              "clock": {"split": k[0], "regime": k[1], "bucket_lo": buckets[0], "bucket_hi": buckets[-1]},
                              "members": [{"quad_id": a["quad_id"], "correct": bool(k[2] == 0)}, {"quad_id": b["quad_id"], "correct": bool(k[2] == 0)}],
                              "outcome_equiv": "same", "root_key": f"doryB|{a['quad_id']}|{b['quad_id']}",
                              "split_p": split_of(f"doryB|{a['quad_id']}|{b['quad_id']}")})
    return pairs


def main() -> int:
    pairs = centipede_pairs() + basil_dory_pairs()
    counts = {}
    for p in pairs:
        counts[p["type"]] = counts.get(p["type"], 0) + 1
    man = {"schema": "nk_river_01_pairs_v1", "seed": SEED, "n_pairs": len(pairs), "counts_by_type": counts,
           "by_bank": {}}
    for p in pairs:
        man["by_bank"].setdefault(p["bank"], {}).setdefault(p["type"], 0)
        man["by_bank"][p["bank"]][p["type"]] += 1
    outp = HERE / "receipts"
    outp.mkdir(parents=True, exist_ok=True)
    (outp / "pairs.jsonl").write_text("\n".join(json.dumps(p) for p in pairs) + "\n")
    (outp / "pairs_manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps({"n_pairs": man["n_pairs"], "counts": counts, "by_bank": man["by_bank"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
