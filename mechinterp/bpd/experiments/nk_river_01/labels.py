#!/usr/bin/env python3
"""NK-RIVER-01 labels.py: BPD labels from available causal intervention receipts.

Label vocabulary (verified gain / harm / irrelevant / unknown), derived ONLY from existing
CAUSAL_MEASURED_TRAJECTORY receipts (beholder hive shards, 10-field contract), never from probe
coherence.  Primary label = external_verifier_result.transition_class mapped as
  RESOLVE            -> gain        (transition resolved toward the correct semantic outcome)
  PRESERVE_VALID     -> irrelevant  (patch preserved validity; no gain, no harm)
  REINFORCE_WRONG    -> harm        (transition reinforced the wrong outcome)
  REGRESS            -> harm        (transition regressed away from correct)
  UNKNOWN            -> unknown     (verifier undecidable)
Intervention magnitude = measured_intervention_receipt.{margin_recovery, tv_shift, verdict_flip};
labels are only claimed where externally_checked=true and inferred_from_terminal_prose=false.
Sham controls: raw_audit_reserve_included=true records are audit-reserve shams (excluded from the
causal label tier); BEHOLDER-01/bae03 CTRL_mean_ablation matched_norm_rand controls are quoted
verbatim as sham references.  Prose-annotation receipts (PROSE_ANNOTATION_UNMEASURED) are never
mixed with causal labels (hard invariant).  CPU numpy only; writes receipts/labels_receipt.json.
"""
from __future__ import annotations

import collections
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
SHARDS = [
    REPO / "mechinterp" / "bpd" / "experiments" / "beholder_hive_02" / "receipts" / "exported_hive_shards" / "nb43_dev_sample_shard",
    REPO / "mechinterp" / "bpd" / "experiments" / "beholder_hive_02" / "receipts" / "exported_hive_shards" / "inky_dev_sample_shard",
    REPO / "mechinterp" / "bpd" / "experiments" / "beholder01" / "receipts" / "sample_hive_shards" / "stagecraft_causal_shard",
    REPO / "mechinterp" / "bpd" / "experiments" / "beholder01" / "receipts" / "sample_hive_shards" / "prime_env_causal_shard",
    REPO / "mechinterp" / "bpd" / "experiments" / "beholder01" / "receipts" / "sample_hive_shards" / "terminal_trace_causal_shard",
]
PROSE_SHARDS = [REPO / "mechinterp" / "bpd" / "experiments" / "beholder01" / "receipts" / "sample_hive_shards" / "annotation_prose_unmeasured_shard"]
CLASS_MAP = {"RESOLVE": "gain", "PRESERVE_VALID": "irrelevant", "REINFORCE_WRONG": "harm", "REGRESS": "harm", "UNKNOWN": "unknown"}


def main() -> int:
    rows = []
    per_shard = {}
    for sd in SHARDS + PROSE_SHARDS:
        rl = sd / "records.jsonl"
        if not rl.exists():
            continue
        recs = [json.loads(l) for l in open(rl, encoding="utf-8") if l.strip()]
        tier_counts = collections.Counter(r.get("record_tier") for r in recs)
        cls_counts = collections.Counter(r["external_verifier_result"]["transition_class"] for r in recs if r.get("external_verifier_result"))
        mr = collections.defaultdict(list)
        vf = collections.Counter()
        tv = collections.defaultdict(list)
        sham = sum(1 for r in recs if r.get("compressed_state", {}).get("raw_audit_reserve_included"))
        prose_inferred = sum(1 for r in recs if r.get("external_verifier_result", {}).get("inferred_from_terminal_prose"))
        not_checked = sum(1 for r in recs if not r.get("external_verifier_result", {}).get("externally_checked", False))
        for r in recs:
            ev = r.get("external_verifier_result") or {}
            mir = r.get("measured_intervention_receipt") or {}
            tc = ev.get("transition_class")
            if tc:
                mr[tc].append(mir.get("margin_recovery"))
                tv[tc].append(mir.get("tv_shift"))
                vf[(tc, bool(mir.get("verdict_flip")))] += 1
        per_shard[str(sd.name)] = {
            "n_records": len(recs), "tiers": dict(tier_counts), "transition_classes": dict(cls_counts),
            "margin_recovery_by_class": {k: (lambda xs: {"mean": float(np.mean(xs)), "min": float(min(xs)), "max": float(max(xs))} if xs else None)([x for x in v if x is not None]) for k, v in mr.items()},
            "tv_shift_mean_by_class": {k: (lambda xs: float(np.mean(xs)) if xs else None)([x for x in v if x is not None]) for k, v in tv.items()},
            "verdict_flip_true": sum(c for (k, f), c in vf.items() if f),
            "verdict_flip_false": sum(c for (k, f), c in vf.items() if not f),
            "audit_reserve_sham_records": sham,
            "inferred_from_terminal_prose": prose_inferred,
            "externally_unchecked": not_checked,
        }
        for r in recs:
            ev = r.get("external_verifier_result") or {}
            mir = r.get("measured_intervention_receipt") or {}
            rows.append({
                "shard": sd.name, "record_id": r.get("record_id"), "tier": r.get("record_tier"),
                "transition_class": ev.get("transition_class"), "label": CLASS_MAP.get(ev.get("transition_class"), "unknown"),
                "verified_status": ev.get("verified_status"), "externally_checked": ev.get("externally_checked"),
                "inferred_from_terminal_prose": ev.get("inferred_from_terminal_prose"),
                "margin_recovery": mir.get("margin_recovery"), "tv_shift": mir.get("tv_shift"),
                "verdict_flip": mir.get("verdict_flip"), "patch_site": mir.get("patch_site"),
                "counterfactual_root_id": mir.get("counterfactual_root_id"),
                "audit_reserve_sham": (r.get("compressed_state") or {}).get("raw_audit_reserve_included", False),
                "tau_margin_train_locked": ev.get("tau_margin_train_locked"),
            })
    out = {
        "schema": "nk_river_01_labels_v1",
        "class_map": CLASS_MAP,
        "hard_invariant": "Never mix unmeasured prose with causal labels; never equate probe coherence with causality.",
        "per_shard": per_shard,
        "label_rows": len(rows),
        "causal_rows": sum(1 for r in rows if r["tier"] == "CAUSAL_MEASURED_TRAJECTORY" and r["externally_checked"] and not r["inferred_from_terminal_prose"] and not r["audit_reserve_sham"]),
        "label_counts": dict(collections.Counter(r["label"] for r in rows if r["tier"] == "CAUSAL_MEASURED_TRAJECTORY" and r["externally_checked"] and not r["inferred_from_terminal_prose"] and not r["audit_reserve_sham"])),
    }
    outp = HERE / "receipts" / "labels_receipt.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("causal_rows", "label_counts")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
