#!/usr/bin/env python3
"""Offline receipt, SHA-256, wire-byte parity, and zero-leak verifier for BAE-04-INKY."""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mechinterp.bpd.experiments.bae04_inky.stagecraft_roots import generate_bae04_stagecraft_splits


def _sha256_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _verify_self_sha(path: Path) -> dict:
    d = json.loads(path.read_text(encoding="utf-8"))
    exp = d.pop("receipt_sha256", None)
    assert exp is not None, f"Missing receipt_sha256 in {path.name}"
    got = _sha256_json(d)
    assert got == exp, f"SHA mismatch in {path.name}: {got} != {exp}"
    d["receipt_sha256"] = exp
    return d


def main() -> None:
    rdir = HERE / "receipts"
    sc = generate_bae04_stagecraft_splits()
    man = sc["manifest"]
    saved_man = json.loads((rdir / "bae04_stagecraft_manifest.json").read_text(encoding="utf-8"))
    assert saved_man == man, "Stagecraft manifest mismatch!"

    prereg = json.loads((HERE / "PREREGISTRATION.json").read_text(encoding="utf-8"))
    assert prereg["cohort"]["train_split"]["sha256"] == man["splits"]["train"]["sha256"]
    assert prereg["cohort"]["eval_split"]["sha256"] == man["splits"]["eval"]["sha256"]

    qual = json.loads((rdir / "ndif_qualification.json").read_text(encoding="utf-8"))
    assert qual["q1_q2_forward_and_stagecraft"]["status"] == "PASS"
    assert qual["q3_remote_detached_training"]["status"] == "PASS"
    assert qual["q4a_backward_spliced_param"]["status"] == "PASS"
    assert qual["q4b_backward_3pass_attres_leaf_adjoints"]["status"] == "PASS"
    assert all(v == 0.0 for v in qual["q5_identity_splice_and_hook_efficacy"]["identity_splice_max_logit_diff"].values())

    s1 = _verify_self_sha(rdir / "bae04_stage1_prelude_coda_sae.json")
    s2 = _verify_self_sha(rdir / "bae04_stage2_dense_bae_attres.json")
    s3 = _verify_self_sha(rdir / "bae04_stage3_bibae_positron.json")

    for r in (s1, s2, s3):
        assert r["frozen_weights"] is True
        assert r["local_weights_downloaded"] is False
        assert r["local_gpu_used"] is False
        assert r["stagecraft_manifest"]["splits"]["eval"]["sha256"] == man["splits"]["eval"]["sha256"]

    for bk in ("256", "512"):
        assert s1["wire_byte_audit"][bk]["matches_budget"] is True
        assert s2["wire_byte_audit"][bk]["matches_budget"] is True

    # Zero host path / secret / UUID leak audit across all tracked files in bae04_inky
    leak_pat = re.compile(
        r"C:\\Users\\|Users/patri|D:\\hf_cache|D:\\bae01|hug\.txt|hf_[A-Za-z0-9]{20}|ghp_[A-Za-z0-9]{20}|"
        r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
        re.IGNORECASE,
    )
    leaks = []
    for p in HERE.rglob("*"):
        if not p.is_file() or "__pycache__" in p.parts or "local_artifacts" in p.parts:
            continue
        if p.name == "verify_receipts.py" or p.name == "ndif_auth.py":
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for m in leak_pat.finditer(txt):
            leaks.append((str(p.relative_to(HERE)), m.group(0)))
    assert not leaks, f"Leaks detected: {leaks}"

    print(
        json.dumps(
            {
                "status": "ALL_BAE04_INKY_RECEIPTS_VERIFIED",
                "prereg_sha256": hashlib.sha256((HERE / "PREREGISTRATION.json").read_bytes()).hexdigest(),
                "stage1_sha256": s1["receipt_sha256"],
                "stage2_sha256": s2["receipt_sha256"],
                "stage3_sha256": s3["receipt_sha256"],
                "stage2_verdicts": {b: s2["budgets"][b]["verdict_label"] for b in ("256", "512")},
                "stage3_bibae_k8_recovery": s3["eval_3B_counterfactual_swap"]["LoopedBidirBAE"]["k8"]["margin_recovery_mean"],
                "stage3_bibae_k8_flip": s3["eval_3B_counterfactual_swap"]["LoopedBidirBAE"]["k8"]["verdict_flip_rate"],
                "leak_audit": "ZERO_LEAKS_FOUND",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
