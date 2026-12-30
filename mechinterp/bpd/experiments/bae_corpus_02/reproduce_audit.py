#!/usr/bin/env python3
"""Offline integrity and scientific hygiene audit for BAE-CORPUS-02."""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
FORBIDDEN_SUFFIXES = {".pt", ".pth", ".npz", ".safetensors", ".bin"}
SECRET_PATTERNS = [
    re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"Users[\\/]+patri", re.IGNORECASE),
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    # 1. Verify pinned EvalMath preflight git blob SHA-1.
    blob = subprocess.check_output(
        ["git", "hash-object", str(HERE / "evalmath_preflight.py")],
        text=True,
    ).strip()
    assert blob == "bc45006d675378ab963aae42dd3270939e25e150", f"Bad EvalMath blob: {blob}"

    # 2. Verify PREREGISTRATION invariants.
    prereg = json.loads((HERE / "PREREGISTRATION.json").read_text(encoding="utf-8"))
    assert prereg["fresh_seed_band"][0] > 1180128
    assert prereg["bc01_confirm_sealed_opened"] is False
    assert prereg["paid_api_or_gpu_fallback"] is False
    assert prereg["evalmath_preflight_blob_sha1"] == blob

    # 3. Verify cue-ablated manifest disjointness.
    rec = HERE / "receipts"
    man = json.loads((rec / "cue_ablated_manifest.json").read_text(encoding="utf-8"))
    assert man["seed_band"] == [1190001, 1190064]
    assert man["n_independent_roots"] == 64
    assert man["n_plays"] == 256
    assert man["bc01_prompt_overlap"] == 0

    # 4. Verify H2 batch-size confound control receipt.
    h2bs = json.loads((rec / "h2_batch_size_control.json").read_text(encoding="utf-8"))
    assert h2bs["effective_n_rule"] == "independent_roots_only"
    assert "W1_bs16_ep60" in h2bs["basil_coda_grid"]
    assert "W16_bs16_ep60" in h2bs["basil_coda_grid"]
    assert "W16_zeroprefix_bs16_ep60" in h2bs["basil_coda_grid"]
    for slug, em in h2bs["evalmath_controls"].items():
        assert em["strict_exit_code"] == 2, f"Unexpected exit for {slug}: {em['strict_exit_code']}"

    # 5. Verify H2 ablation receipt & H3 CPU receipt + EvalMath H3 CPU.
    h2 = json.loads((rec / "h2_basil_qwen_ctx_ablations.json").read_text(encoding="utf-8"))
    assert h2["effective_n_rule"] == "independent_roots_only"
    for slug, em in h2["evalmath_h2"].items():
        assert em["strict_exit_code"] == 2, f"Unexpected H2 exit for {slug}"

    h3c = json.loads((rec / "h3_cpu_cue_audits.json").read_text(encoding="utf-8"))
    assert h3c["effective_n_rule"] == "independent_roots_only"
    em_h3c = json.loads((rec / "evalmath_h3_cpu.json").read_text(encoding="utf-8"))
    for arm, em in em_h3c.items():
        assert em["strict_exit_code"] == 2, f"Unexpected H3 CPU exit for {arm}"

    h3g_path = rec / "h3_polarity_swap_and_embed.json"
    assert h3g_path.is_file(), "Missing receipts/h3_polarity_swap_and_embed.json"
    h3g = json.loads(h3g_path.read_text(encoding="utf-8"))
    assert set(h3g["arms"].keys()) == {"stock_qwen08b", "30m_q1_ord", "30m_q2_ord"}
    for arm, av in h3g["arms"].items():
        assert av["weights_unchanged"] is True, f"Weights changed for {arm}!"
        assert av["base_weight_updates"] == 0, f"Base updated for {arm}!"
    assert len(h3g["evalmath_h3_gpu_or_cpu"]) == 6
    for slug, em in h3g["evalmath_h3_gpu_or_cpu"].items():
        assert em["strict_exit_code"] == 2, f"Unexpected H3 exit for {slug}"
    h3_gpu_status = "COMPLETE_3_ARMS_VERIFIED"

    # 6. Hygiene scan (no binaries/weights/secrets/personal paths).
    bad_files = []
    secret_hits = []
    crlf_hits = []
    for p in sorted(HERE.rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts:
            continue
        if p.suffix.lower() in FORBIDDEN_SUFFIXES:
            bad_files.append(str(p.relative_to(HERE)))
            continue
        data = p.read_bytes()
        if b"\r\n" in data:
            crlf_hits.append(str(p.relative_to(HERE)))
        txt = data.decode("utf-8", errors="ignore")
        for pat in SECRET_PATTERNS:
            if pat.search(txt):
                secret_hits.append(f"{p.relative_to(HERE)}:{pat.pattern}")
    assert not bad_files, f"Forbidden binary/weight files: {bad_files}"
    assert not secret_hits, f"Secret/path hygiene hits: {secret_hits}"
    assert not crlf_hits, f"CRLF line endings found: {crlf_hits}"

    # 7. Verify SHA256SUMS.txt.
    sums_p = HERE / "SHA256SUMS.txt"
    checked = 0
    if sums_p.is_file():
        for line in sums_p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            exp, rel = line.split("  ", 1)
            fp = HERE / rel
            assert fp.is_file(), f"Missing {rel}"
            got = sha256_file(fp)
            assert got == exp, f"SHA mismatch {rel}: {got} != {exp}"
            checked += 1

    print(json.dumps({
        "audit": "PASS",
        "evalmath_blob_sha1": blob,
        "cue_ablated_prompt_overlap": man["bc01_prompt_overlap"],
        "h3_gpu_status": h3_gpu_status,
        "hygiene_bad_files": 0,
        "hygiene_secret_hits": 0,
        "hygiene_crlf_hits": 0,
        "sha256sums_checked": checked,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
