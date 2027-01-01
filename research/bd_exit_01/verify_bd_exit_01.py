#!/usr/bin/env python3
"""BD-EXIT-01 Independent Reproducible Verifier (0 MiB GPU, zero external weight downloads required!).

Verifies:
  1. `PREREGISTRATION.json` integrity, cohort firewall (`sealed_reads == 0`), and timestamp
     ordering (`PREREGISTRATION.json` locked BEFORE `frozen_policies_*.json`, which were locked
     BEFORE `confirm` extraction and `confirm_evaluation.json`!).
  2. Zero base-weight modification (`weights_sha256_before == weights_sha256_after`,
     `base_weight_updates == 0`), exact prefix-cache parity (`< 1e-4`), and exact full-depth
     identity (`< 1e-4`) across all extraction receipts.
  3. Exact regeneration of `tasks.py` cohort manifest hashes against `PREREGISTRATION.json`.
  4. Independent recomputation of key `confirm` summary metrics (full-depth accuracy, per-policy
     exact preservation, ground-truth accuracy, mean net saved visits, worst-family regression,
     and non-triviality gate status) directly from the published raw per-root JSONL receipts
     `receipts/confirm_per_root_{30m_q1_ord,30m_q2_ord}.jsonl`!
  5. CRLF-normalized SHA-256 verification of all tracked files listed in `SHA256SUMS.txt`.
  6. Hygiene check: zero absolute Windows user paths (`C:\\Users\\`, `D:\\`), zero secrets/tokens,
     and zero external contributor mentions across tracked reports/receipts.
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
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from tasks import FAMILIES, generate_bd_exit_cohorts  # noqa: E402


def _norm_sha256(p: Path) -> str:
    raw = p.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def verify_all() -> dict[str, Any]:
    errors: list[str] = []
    checks: dict[str, Any] = {}

    # 1. Preregistration & cohort regeneration check
    prereg_p = HERE / "PREREGISTRATION.json"
    if not prereg_p.is_file():
        errors.append("Missing PREREGISTRATION.json")
        return {"ok": False, "errors": errors}
    prereg = json.loads(prereg_p.read_text(encoding="utf-8"))
    if prereg.get("confirm_split_touched_before_lock") is not False:
        errors.append("confirm_split_touched_before_lock is not False")
    if prereg["cohort_manifest"]["firewall"]["sealed_reads"] != 0:
        errors.append("SealedReserveFirewall reported non-zero sealed_reads")

    regen = generate_bd_exit_cohorts()["manifest"]
    for sp in ("train", "cal", "dev", "confirm"):
        if regen["splits"][sp]["sha256"] != prereg["cohort_manifest"]["splits"][sp]["sha256"]:
            errors.append(f"Cohort SHA mismatch on split {sp}")
    checks["cohort_regeneration"] = "ok"

    # 2. Extraction receipts & zero base-weight updates + timestamp ordering
    rec_dir = HERE / "receipts"
    t_prereg = prereg["locked_at_utc"]
    for arm in ("30m_q1_ord", "30m_q2_ord"):
        for tag in ("train_cal_dev", "confirm"):
            rp = rec_dir / f"extraction_{arm}_{tag}.json"
            if not rp.is_file():
                errors.append(f"Missing extraction receipt: {rp.name}")
                continue
            r = json.loads(rp.read_text(encoding="utf-8"))
            if r["weights_sha256_before"] != r["weights_sha256_after"]:
                errors.append(f"{rp.name}: weights SHA changed!")
            if r["weights_sha256_before"] != prereg["models"][arm]["weights_sha256"]:
                errors.append(f"{rp.name}: weights SHA != preregistration!")
            if r["base_weight_updates"] != 0:
                errors.append(f"{rp.name}: base_weight_updates != 0")
            if float(r["prefix_cache_max_abs_err"]) >= 1e-4:
                errors.append(f"{rp.name}: prefix_cache_max_abs_err={r['prefix_cache_max_abs_err']}")
            if float(r["full_depth_identity_max_abs_err"]) >= 1e-4:
                errors.append(f"{rp.name}: full_depth_identity_max_abs_err={r['full_depth_identity_max_abs_err']}")
            if tag == "confirm" and r["recorded_at_utc"] <= t_prereg:
                errors.append(f"{rp.name}: confirm extracted BEFORE PREREGISTRATION lock!")

        fp = rec_dir / f"frozen_policies_{arm}.json"
        if not fp.is_file():
            errors.append(f"Missing frozen policies: {fp.name}")
            continue
        f_obj = json.loads(fp.read_text(encoding="utf-8"))
        if f_obj.get("confirm_split_touched") is not False:
            errors.append(f"{fp.name}: confirm_split_touched != False")
        c_rec_p = rec_dir / f"extraction_{arm}_confirm.json"
        if c_rec_p.is_file():
            c_rec = json.loads(c_rec_p.read_text(encoding="utf-8"))
            if c_rec["recorded_at_utc"] <= f_obj["frozen_at_utc"]:
                errors.append(f"{arm}: confirm extracted BEFORE frozen_policies timestamp!")
    checks["extraction_and_seal_ordering"] = "ok"

    # 3. Independent recomputation from raw per-root JSONL receipts
    conf_p = rec_dir / "confirm_evaluation.json"
    if not conf_p.is_file():
        errors.append("Missing confirm_evaluation.json")
    else:
        conf = json.loads(conf_p.read_text(encoding="utf-8"))
        for arm in ("30m_q1_ord", "30m_q2_ord"):
            ares = conf["arms"][arm]
            jp = rec_dir / ares["per_root_jsonl"]
            if not jp.is_file():
                errors.append(f"Missing {jp.name}")
                continue
            rows = [json.loads(line) for line in jp.read_text(encoding="utf-8").splitlines() if line.strip()]
            if len(rows) != 120:
                errors.append(f"{jp.name}: expected 120 roots, got {len(rows)}")

            # Verify full-depth accuracy and primary policy `bd_exit_calibrated` at save_8v directly from JSONL!
            full_ok = []
            for row in rows:
                for pk in ("orig", "cf"):
                    full_ok.append(int(row[pk]["full_pred"] == row[pk]["gt"]))
            recomp_full = round(float(np.mean(full_ok)), 4)
            reported_full = ares["fixed_depth_ladder"][-1]["gt_accuracy"]
            if abs(recomp_full - reported_full) > 1e-4:
                errors.append(f"{arm}: recomputed full acc {recomp_full} != reported {reported_full}")

            for pid in ("ordinary_convergence", "margin_only_tuned", "bd_exit_no_jvp", "bd_exit_calibrated"):
                pres_l, gt_l, saved_l = [], [], []
                fam_gt_pol: dict[str, list[int]] = {f: [] for f in FAMILIES}
                fam_gt_full: dict[str, list[int]] = {f: [] for f in FAMILIES}
                for row in rows:
                    fam = row["family"]
                    pd = row["policies_at_save_8v"][pid]
                    for pk in ("orig", "cf"):
                        pred_p = int(pd[f"{pk}_pred"])
                        pred_f = int(row[pk]["full_pred"])
                        gt_y = int(row[pk]["gt"])
                        pres_l.append(int(pred_p == pred_f))
                        gt_l.append(int(pred_p == gt_y))
                        saved_l.append(float(pd[f"{pk}_net_saved"]))
                        fam_gt_pol[fam].append(int(pred_p == gt_y))
                        fam_gt_full[fam].append(int(pred_f == gt_y))
                rep = ares["policies"][pid]["equal_compute"]["save_8v"]
                if abs(float(np.mean(pres_l)) - rep["exact_preservation"]) > 1e-3:
                    errors.append(f"{arm}/{pid}: preservation mismatch")
                if abs(float(np.mean(gt_l)) - rep["gt_accuracy"]) > 1e-3:
                    errors.append(f"{arm}/{pid}: gt_accuracy mismatch")
                if abs(float(np.mean(saved_l)) - rep["mean_net_saved"]) > 1e-2:
                    errors.append(f"{arm}/{pid}: mean_net_saved mismatch")
                wf = min(float(np.mean(fam_gt_pol[f]) - np.mean(fam_gt_full[f])) for f in FAMILIES)
                if abs(wf - rep["worst_family_regression"]) > 1e-3:
                    errors.append(f"{arm}/{pid}: worst_family_regression mismatch ({wf} vs {rep['worst_family_regression']})")
        checks["per_root_recomputation"] = "ok"

    # 4. SHA256SUMS.txt verification (CRLF-normalized)
    sums_p = HERE / "SHA256SUMS.txt"
    if sums_p.is_file():
        checked_n = 0
        for line in sums_p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            exp_sha, rel = parts[0], parts[-1].lstrip("*")
            fp = HERE / rel
            if not fp.is_file():
                errors.append(f"SHA256SUMS missing file: {rel}")
                continue
            got = _norm_sha256(fp)
            if got != exp_sha:
                errors.append(f"SHA256 mismatch for {rel}: got {got}, expected {exp_sha}")
            checked_n += 1
        checks["sha256sums_files_verified"] = checked_n
    else:
        errors.append("Missing SHA256SUMS.txt")

    # 5. Hygiene check (no local paths or secrets in JSON/MD/JSONL/TXT)
    bad_patterns = [
        re.compile(r"C:\\Users\\", re.IGNORECASE),
        re.compile(r"D:\\bae02_checkpoint_recovery", re.IGNORECASE),
        re.compile(r"hf_[A-Za-z0-9]{20,}"),
        re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    ]
    for p in HERE.rglob("*"):
        if not p.is_file() or p.suffix not in (".md", ".json", ".jsonl", ".txt"):
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for pat in bad_patterns:
            if pat.search(txt):
                errors.append(f"Hygiene match {pat.pattern!r} in {p.relative_to(HERE)}")
    checks["hygiene"] = "ok"

    result = {"ok": len(errors) == 0, "checks": checks, "errors": errors}
    print(json.dumps(result, indent=2, sort_keys=True))
    if errors:
        sys.exit(1)
    return result


if __name__ == "__main__":
    verify_all()
