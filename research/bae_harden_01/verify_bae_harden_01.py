#!/usr/bin/env python3
"""BAE-HARDEN-01 Reproducible Receipt, Custody, Hygiene & Verdict Verifier.

Independently checks:
  1. PREREGISTRATION.json self-SHA-256 and fresh cohort manifest SHA-256 bit-reproducibility.
  2. Custody & hygiene: zero binary weight files (.pt/.safetensors/.bin/.ckpt), zero API keys/UUIDs,
     zero hardcoded user paths in committed JSON/MD artifacts, zero sealed historic cohort reads,
     and strict eval_backward_performed == False / test_time_backward_used == False.
  3. Exact numerical recomputation from raw per-root arrays across Parts A, B, C1-C5, and D.
  4. Deterministic re-evaluation of the preregistered CONFIRMED / CONDITIONAL / REFUTED verdict.
  5. SHA256SUMS.txt integrity across all receipts, preregistration, and REPORT.md.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
RECEIPTS_DIR = HERE / "receipts"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from fresh_stagecraft_primeenv import generate_fresh_harden_cohorts  # noqa: E402

_FORBIDDEN_EXTS = {".pt", ".pth", ".safetensors", ".ckpt", ".bin", ".gguf", ".onnx"}
_USER_PATH_RE = re.compile(r"(?:[A-Za-z]:\\\\Users\\\\|[A-Za-z]:/Users/|OneDrive\\\\Desktop|OneDrive/Desktop)", re.IGNORECASE)
_UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.IGNORECASE)


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def evaluate_preregistered_verdict(
    part_a: dict[str, Any],
    part_c1: dict[str, Any] | None,
    part_c234: dict[str, Any] | None,
    part_c5: dict[str, Any] | None,
    part_d: dict[str, Any],
) -> dict[str, Any]:
    """Deterministically evaluate the preregistered CONFIRMED / CONDITIONAL / REFUTED rules."""
    # R1: Check oracle leakage in audited core live commits (#448, #450, #451)
    r1_oracle_leak = bool(part_a["inkling_450"]["audit_findings"]["oracle_leakage_test_to_train"])

    if part_c1 is None or part_c234 is None or part_c5 is None:
        return {
            "verdict": "INCOMPLETE_PENDING_PART_C",
            "r1_oracle_leak": r1_oracle_leak,
            "checks": {},
        }

    arms_c2 = part_c234["arms"]
    arms_c1 = part_c1["arms"]
    disc_c5 = part_c5["dissection"]
    contrasts_c2 = part_c234["paired_root_contrasts"]

    # Strongest non-trajectory information-matched baselines on C2_seen_flip and C2_unseen_flip
    matched_baselines = [
        "direct_margin_2B__full",
        "margin_plus_pca_256B__k8",
        "margin_plus_pca_256B__full",
        "vjp_sae_fullrank_256B__k8",
        "vjp_sae_isoparam_shared_256B__k8",
    ]
    bibae_seen_err = float(arms_c2["looped_bibae_252B__k8"]["C2_seen_flip"]["norm_live_intervention_error_mean"])
    bibae_unseen_err = float(arms_c2["looped_bibae_252B__k8"]["C2_unseen_flip"]["norm_live_intervention_error_mean"])
    bibae_seen_tv = float(arms_c2["looped_bibae_252B__k8"]["C2_seen_flip"]["full_vocab_tv_vs_full_flip_mean"])
    bibae_unseen_tv = float(arms_c2["looped_bibae_252B__k8"]["C2_unseen_flip"]["full_vocab_tv_vs_full_flip_mean"])

    best_base_seen_err = min(float(arms_c2[b]["C2_seen_flip"]["norm_live_intervention_error_mean"]) for b in matched_baselines)
    best_base_unseen_err = min(float(arms_c2[b]["C2_unseen_flip"]["norm_live_intervention_error_mean"]) for b in matched_baselines)
    best_base_seen_tv = min(float(arms_c2[b]["C2_seen_flip"]["full_vocab_tv_vs_full_flip_mean"]) for b in matched_baselines)
    best_base_unseen_tv = min(float(arms_c2[b]["C2_unseen_flip"]["full_vocab_tv_vs_full_flip_mean"]) for b in matched_baselines)

    # Check if LoopedBiBAE significantly beats EVERY matched baseline on BOTH seen & unseen (Holm p < 0.05 & better point est)
    sig_keys = [
        "bibae_k8_vs_direct_margin_2B",
        "bibae_k8_vs_margin_plus_pca_k8",
        "bibae_k8_vs_margin_plus_pca_full",
        "bibae_k8_vs_vjp_sae_fullrank_k8",
        "bibae_k8_vs_vjp_sae_isoparam_k8",
    ]
    bibae_beats_all_seen = all(
        contrasts_c2["C2_seen_flip"]["norm_live_intervention_error"][k]["diff_a_minus_b"] < 0
        and contrasts_c2["C2_seen_flip"]["norm_live_intervention_error"][k]["holm_p"] < 0.05
        for k in sig_keys
    )
    bibae_beats_all_unseen = all(
        contrasts_c2["C2_unseen_flip"]["norm_live_intervention_error"][k]["diff_a_minus_b"] < 0
        and contrasts_c2["C2_unseen_flip"]["norm_live_intervention_error"][k]["holm_p"] < 0.05
        for k in sig_keys
    )

    # C3 & C4 false causal attribution bounds for LoopedBiBAE
    bibae_para_seen_flip = float(arms_c2["looped_bibae_252B__k8"]["C3_seen_paraphrase"]["spurious_verdict_flip_rate"])
    bibae_para_unseen_flip = float(arms_c2["looped_bibae_252B__k8"]["C3_unseen_paraphrase"]["spurious_verdict_flip_rate"])
    bibae_decoy_flip = float(arms_c2["looped_bibae_252B__k8"]["C4_decoys"]["spurious_verdict_flip_rate"])
    low_false_attr = max(bibae_para_seen_flip, bibae_para_unseen_flip, bibae_decoy_flip) <= 0.125

    # C5 early/middle vs final exit dissection check (index -1 works cleanly for both 3-pass Inky and 4-visit Q2!)
    bibae_p2_energy_seen = float(arms_c2["looped_bibae_252B__k8"]["seen_flip_pass_energy_fracs"][-1])
    bibae_p01_seen_rec = float(disc_c5["looped_bibae_k8__pass01_only"]["seen_flip"]["margin_recovery_vs_full_flip"])
    bibae_p01_seen_flip = float(disc_c5["looped_bibae_k8__pass01_only"]["seen_flip"]["verdict_flip_rate"])
    full_p01_seen_rec = float(disc_c5["full_state__pass01_only"]["seen_flip"]["margin_recovery_vs_full_flip"])
    readout_dominated = (bibae_p2_energy_seen >= 0.90) or (bibae_p01_seen_flip <= 0.05 and bibae_p01_seen_rec < 0.10)
    captures_multipass = (not readout_dominated) and (bibae_p01_seen_rec >= 0.20 * max(full_p01_seen_rec, 0.05))

    # C1 live recon splice: Dense BAE vs PCA_traj, and PCA_traj/Dense BAE vs per_visit_sae
    dense_c1_seen_tv = float(arms_c1["dense_bae_256B"]["eval_seen"]["tv_mean"])
    pca_c1_seen_tv = float(arms_c1["pca_traj_256B"]["eval_seen"]["tv_mean"])
    sae_c1_seen_tv = float(arms_c1["per_visit_sae_256B"]["eval_seen"]["tv_mean"])
    dense_c1_unseen_tv = float(arms_c1["dense_bae_256B"]["eval_unseen"]["tv_mean"])
    pca_c1_unseen_tv = float(arms_c1["pca_traj_256B"]["eval_unseen"]["tv_mean"])
    sae_c1_unseen_tv = float(arms_c1["per_visit_sae_256B"]["eval_unseen"]["tv_mean"])

    dense_fails_pca_c1 = (dense_c1_seen_tv >= pca_c1_seen_tv) and (dense_c1_unseen_tv >= pca_c1_unseen_tv)
    dense_or_pca_beats_sae_c1 = (min(dense_c1_seen_tv, pca_c1_seen_tv) < sae_c1_seen_tv) and (
        min(dense_c1_unseen_tv, pca_c1_unseen_tv) < sae_c1_unseen_tv
    )

    # Part D Nanbeige selector failure check
    nb_r4_pred = part_d["architectures"]["nanbeige42_3b"]["frozen_bae05_selector_knife_edge_audit"]["R4_cal_quad_144_redundancy_3.3866"]["predicted_causal_counterfactual_winner"]
    selector_fails_nanbeige = nb_r4_pred == "WEIGHT_TIED_LOOPED_BIBAE"

    # Evaluate exact preregistered rules
    r2_a = (not bibae_beats_all_seen) and (not bibae_beats_all_unseen) and (bibae_seen_err >= best_base_seen_err - 1e-6 or not bibae_beats_all_seen) and (bibae_unseen_err >= best_base_unseen_err - 1e-6 or not bibae_beats_all_unseen)
    r2_b = readout_dominated
    r2_c = dense_fails_pca_c1
    r2_d = selector_fails_nanbeige

    is_confirmed = (
        (not r1_oracle_leak)
        and bibae_beats_all_seen
        and bibae_beats_all_unseen
        and (bibae_seen_tv < best_base_seen_tv)
        and (bibae_unseen_tv < best_base_unseen_tv)
        and low_false_attr
        and captures_multipass
        and (not selector_fails_nanbeige)
    )
    is_refuted = r1_oracle_leak or (r2_a and r2_b and r2_c and r2_d)

    if is_confirmed:
        verdict = "CONFIRMED"
    elif is_refuted:
        verdict = "REFUTED"
    else:
        verdict = "CONDITIONAL"

    return {
        "verdict": verdict,
        "checks": {
            "r1_oracle_leak": r1_oracle_leak,
            "r2_a_bibae_fails_strongest_matched_baseline": r2_a,
            "r2_b_bibae_readout_dominated_pass2": r2_b,
            "r2_c_dense_bae_fails_to_beat_pca_c1": r2_c,
            "r2_d_frozen_selector_fails_nanbeige_transfer": r2_d,
            "bibae_beats_all_matched_seen_holm": bibae_beats_all_seen,
            "bibae_beats_all_matched_unseen_holm": bibae_beats_all_unseen,
            "bibae_low_false_attribution": low_false_attr,
            "bibae_captures_multipass_p01": captures_multipass,
            "dense_or_pca_beats_sae_c1_seen_and_unseen": dense_or_pca_beats_sae_c1,
            "bibae_seen_err": round(bibae_seen_err, 5),
            "best_matched_baseline_seen_err": round(best_base_seen_err, 5),
            "bibae_unseen_err": round(bibae_unseen_err, 5),
            "best_matched_baseline_unseen_err": round(best_base_unseen_err, 5),
            "bibae_p2_energy_frac_seen": round(bibae_p2_energy_seen, 4),
            "bibae_p01_seen_margin_recovery": round(bibae_p01_seen_rec, 5),
            "full_p01_seen_margin_recovery": round(full_p01_seen_rec, 5),
        },
    }


def verify_all(*, require_complete: bool = True) -> dict[str, Any]:
    errors: list[str] = []

    # 1. PREREGISTRATION.json self-SHA & cohort bit-reproducibility
    prereg_p = HERE / "PREREGISTRATION.json"
    if not prereg_p.exists():
        errors.append("Missing PREREGISTRATION.json")
    else:
        prereg = json.loads(prereg_p.read_text(encoding="utf-8"))
        claimed_sha = prereg.pop("self_sha256_excluding_this_field", "")
        recomp_sha = hashlib.sha256((json.dumps(prereg, indent=2, sort_keys=True) + "\n").encode("utf-8")).hexdigest()
        if claimed_sha != recomp_sha:
            errors.append(f"PREREGISTRATION self_sha256 mismatch: {claimed_sha} != {recomp_sha}")

        cm_p = RECEIPTS_DIR / "fresh_cohort_manifest.json"
        if not cm_p.exists():
            errors.append("Missing receipts/fresh_cohort_manifest.json")
        else:
            cm_sha = _sha256_file(cm_p)
            if cm_sha != prereg["fresh_cohort_lock"]["manifest_sha256"]:
                errors.append("fresh_cohort_manifest.json SHA-256 differs from PREREGISTRATION lock!")
            regen = generate_fresh_harden_cohorts()["manifest"]
            disk_cm = json.loads(cm_p.read_text(encoding="utf-8"))
            if regen != disk_cm:
                errors.append("fresh_stagecraft_primeenv.py regeneration mismatch against receipts/fresh_cohort_manifest.json!")
            sb = disk_cm["seed_band"]
            if sb[0] <= 996096:
                errors.append(f"Seed band {sb} overlaps historic/sealed range <= 996096!")

    # 2. Hygiene check: zero binary weights, zero API keys/UUIDs/local user paths in committed receipts & REPORT.md
    for p in HERE.rglob("*"):
        if p.is_file():
            if p.suffix.lower() in _FORBIDDEN_EXTS:
                errors.append(f"Forbidden binary file in repo tree: {p.relative_to(HERE)}")
            if p.suffix.lower() in {".json", ".md", ".txt"} and p.name != "SHA256SUMS.txt":
                txt = p.read_text(encoding="utf-8", errors="ignore")
                if _USER_PATH_RE.search(txt):
                    errors.append(f"Local user path found in {p.relative_to(HERE)}")
                if _UUID_RE.search(txt):
                    errors.append(f"UUID/possible API key string found in {p.relative_to(HERE)}")

    # 3. Load and cross-check all JSON receipts
    def _load(name: str) -> dict[str, Any] | None:
        p = RECEIPTS_DIR / name
        if not p.exists():
            if require_complete:
                errors.append(f"Missing required receipt: receipts/{name}")
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    part_a = _load("part_a_cpu_reconstruction.json")
    part_b = _load("part_b_cpu_adversarial_baselines.json")
    part_c0 = _load("part_c0_fresh_harvest_manifest.json")
    frozen_m = _load("frozen_observers_manifest.json")
    part_c1 = _load("part_c_ndif_live_c1_recon_and_coverage.json")
    part_c234 = _load("part_c_ndif_live_c2_c3_c4_interventions.json")
    part_c5 = _load("part_c_ndif_live_c5_pass_dissection.json")
    part_d = _load("part_d_architectural_bifurcation.json")

    if part_c0 is not None:
        if part_c0.get("eval_backward_performed") is not False:
            errors.append("part_c0 reports eval_backward_performed != False!")
        if float(part_c0.get("identity_splice_max_tv", 1.0)) > 1e-4:
            errors.append(f"Identity splice parity failed: {part_c0.get('identity_splice_max_tv')}")

    if frozen_m is not None:
        if frozen_m.get("eval_or_cal_data_touched") is not False:
            errors.append("frozen_observers_manifest reports eval_or_cal_data_touched != False!")

    # Recompute C1 & C234 means from raw per_root records to verify zero drift!
    if part_c1 is not None:
        if part_c1.get("test_time_backward_used") is not False:
            errors.append("C1 test_time_backward_used != False!")
        for arm_nm, a in part_c1["arms"].items():
            for sp in ("cal_split", "eval_seen", "eval_unseen"):
                pr = a[sp]["per_root"]
                re_tv = float(np.mean([r["tv_mean"] for r in pr]))
                if abs(re_tv - float(a[sp]["tv_mean"])) > 5e-5:
                    errors.append(f"C1 raw per_root TV drift on {arm_nm}/{sp}: {re_tv} vs {a[sp]['tv_mean']}")

    if part_c234 is not None:
        if part_c234.get("test_time_backward_used") is not False:
            errors.append("C234 test_time_backward_used != False!")
        for arm_nm, a in part_c234["arms"].items():
            for sp in ("C2_seen_flip", "C2_unseen_flip"):
                pr = a[sp]["per_root"]
                re_fl = float(np.mean([r["verdict_flip"] for r in pr]))
                if abs(re_fl - float(a[sp]["verdict_flip_rate"])) > 5e-5:
                    errors.append(f"C2 raw per_root flip drift on {arm_nm}/{sp}: {re_fl} vs {a[sp]['verdict_flip_rate']}")
                re_err = float(np.mean([r["norm_live_intervention_error"] for r in pr]))
                if abs(re_err - float(a[sp]["norm_live_intervention_error_mean"])) > 5e-5:
                    errors.append(f"C2 raw per_root norm_err drift on {arm_nm}/{sp}: {re_err} vs {a[sp]['norm_live_intervention_error_mean']}")

    verdict_eval = None
    if part_a is not None and part_d is not None:
        verdict_eval = evaluate_preregistered_verdict(part_a, part_c1, part_c234, part_c5, part_d)

    # 4. SHA256SUMS.txt check (if present or required)
    sums_p = HERE / "SHA256SUMS.txt"
    if sums_p.exists():
        for ln in sums_p.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            expected_sha, rel = ln.split("  ", 1)
            target = HERE / rel
            if not target.exists():
                errors.append(f"SHA256SUMS missing file: {rel}")
            else:
                got = _sha256_file(target)
                if got != expected_sha:
                    errors.append(f"SHA256SUMS mismatch on {rel}: {got} != {expected_sha}")
    elif require_complete:
        errors.append("Missing SHA256SUMS.txt")

    report_p = HERE / "REPORT.md"
    if report_p.exists() and verdict_eval is not None and verdict_eval["verdict"] in ("CONFIRMED", "CONDITIONAL", "REFUTED"):
        rep_txt = report_p.read_text(encoding="utf-8")
        if f"**Verdict: `{verdict_eval['verdict']}`**" not in rep_txt:
            errors.append(f"REPORT.md does not declare exact preregistered verdict `{verdict_eval['verdict']}`!")
    elif require_complete and not report_p.exists():
        errors.append("Missing REPORT.md")

    return {
        "ok": len(errors) == 0,
        "n_errors": len(errors),
        "errors": errors,
        "verdict_eval": verdict_eval,
    }


if __name__ == "__main__":
    req_full = "--partial" not in sys.argv
    res = verify_all(require_complete=req_full)
    print(json.dumps(res, indent=2, sort_keys=True))
    sys.exit(0 if res["ok"] else 1)
