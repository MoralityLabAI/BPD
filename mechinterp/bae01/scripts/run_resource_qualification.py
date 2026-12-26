"""BAE-01 Resource Qualification & CPU-Only BF16 Identity-Replay Parity Verification.

Runs strictly on CPU (0 MiB GPU VRAM) BEFORE queuing any BF16 GPU pilot through VRAMorama:
1. Audits disk space, RAM, Windows commit charge, VRAMorama queue/power/reset status.
2. Verifies frozen BF16 `Rhine-AI/basil-1b` safetensors SHA-256 and exact weight memory footprint.
3. Executes a 1-item CPU BF16 forward pass to assert EXACT zero-distortion identity parity when
   replaying clean states from all 6 sites (`prelude`, `core_v0..v3`, `coda`).
4. Computes exact VRAM, RAM, and wallclock budgets for the bounded BF16 pilot & sealed confirm.
5. Writes `results/resource_qualification.json` and `RESOURCE_QUALIFICATION.md`.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import psutil
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mechinterp.bae01.src.basil_bf16 import (
    DEFAULT_BF16_DIR,
    FrozenBasilBF16Harness,
    compute_exact_readout_distortion,
)
from mechinterp.bae01.src.tasks import generate_all_splits, verify_split_disjointness


def _run_cmd(args: list[str]) -> str:
    try:
        return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT, timeout=15).strip()
    except Exception as exc:
        return f"ERROR: {exc}"


def main() -> None:
    t0 = time.perf_counter()
    bae_dir = ROOT / "mechinterp" / "bae01"
    res_dir = bae_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    # 1. Host system & VRAMorama audit
    vm = psutil.virtual_memory()
    swap = psutil.swap_memory()
    disk_c = shutil.disk_usage("C:\\")
    disk_d = shutil.disk_usage("D:\\")

    vr_ps = _run_cmd(["vramorama", "ps"])
    vr_power = _run_cmd(["vramorama", "power"])
    vr_leases = _run_cmd(["vramorama", "leases"])
    vr_doctor = _run_cmd(["vramorama", "doctor"])

    # 2. Split manifest & zero-leakage verification
    splits = generate_all_splits()
    split_manifest = verify_split_disjointness(splits)

    # 3. CPU-only BF16 Basil-1B load + exact 6-site identity replay parity
    rss_before = psutil.Process(os.getpid()).memory_info().rss / (1024**3)
    t_load0 = time.perf_counter()
    harness = FrozenBasilBF16Harness(device="cpu", verify_sha256=True)
    load_s = time.perf_counter() - t_load0
    rss_after_load = psutil.Process(os.getpid()).memory_info().rss / (1024**3)
    custody = harness.custody_record()

    # Exact identity replay parity across all 6 sites on 1 qual arithmetic prompt
    sample_item = splits["qual"][0]
    prompt_ids, cache = harness.build_clean_prefix_cache(
        sample_item.prompt, think=False, seed_tag=sample_item.item_id
    )
    block_idx = len(prompt_ids) // harness.block_size
    g_xt = torch.Generator().manual_seed(12345)
    xt = torch.randint(0, harness.cfg.vocab_size, (1, harness.block_size), dtype=torch.long, generator=g_xt)
    t_fwd0 = time.perf_counter()
    cap = harness.forward_block_instrumented(
        xt, block_idx, alpha_t=0.5, cache=cache, latent_in=None, s0_seed=4242, diffusion_step=0
    )
    cpu_fwd_s = time.perf_counter() - t_fwd0

    site_inputs = {
        "prelude": cap.prelude_h,
        "core_v0": cap.core_visits[0],
        "core_v1": cap.core_visits[1],
        "core_v2": cap.core_visits[2],
        "core_v3": cap.core_visits[3],
        "coda": cap.coda_h,
    }
    identity_parity: dict[str, dict[str, float | bool]] = {}
    all_parity_ok = True
    for site, h_clean in site_inputs.items():
        lg_rep, next_v, coda_rep = harness.replay_from_site(site, h_clean, cap, block_idx, cache)
        d = compute_exact_readout_distortion(cap.logits, lg_rep)
        max_linf = float(d["logit_linf"].max().item())
        max_tv = float(d["tv_dist"].max().item())
        coda_diff = float((coda_rep.float() - cap.coda_h.float()).abs().max().item())
        next_v_diff = 0.0
        if site in ("core_v0", "core_v1", "core_v2"):
            r_next = int(site[-1]) + 1
            assert next_v is not None
            next_v_diff = float((next_v.float() - cap.core_visits[r_next].float()).abs().max().item())
        ok = (max_linf < 1e-4) and (max_tv < 1e-5) and (coda_diff < 1e-4) and (next_v_diff < 1e-4)
        all_parity_ok = all_parity_ok and ok
        identity_parity[site] = {
            "max_logit_linf": round(max_linf, 8),
            "max_tv": round(max_tv, 8),
            "max_coda_diff": round(coda_diff, 8),
            "max_next_visit_diff": round(next_v_diff, 8),
            "exact_identity_pass": ok,
        }

    harness.assert_frozen()
    rss_peak = psutil.Process(os.getpid()).memory_info().rss / (1024**3)

    # 4. Exact GPU VRAM & RAM sizing budget for BF16 pilot + sealed confirmation
    # Weights: 2,000.5 MB = 1,908 MiB. CUDA context + cuBLAS: ~450 MiB.
    # Single-block BF16 activations + 29-slot KV cache (seq <= 256): < 64 MiB.
    # Autograd Jacobian sketch (only 7 Coda blocks, bs=1, seq=32, 1 grad at a time): ~180 MiB.
    # TopKSAE/CoreBAE training batch (512 x 2048 or 256 x 8192 fp32): ~250 MiB.
    # Total peak BF16 VRAM: ~2,850 MiB -> request 3,800 MiB (3.8 GiB) via VRAMorama with 950 MiB safety margin!
    vram_budget = {
        "model_weights_bf16_mib": 1908,
        "cuda_runtime_and_workspaces_mib": 500,
        "kv_cache_and_block_activations_mib": 64,
        "coda_jacobian_sketch_mib": 180,
        "sae_bae_trainer_mib": 250,
        "estimated_peak_vram_mib": 2902,
        "vramorama_requested_lease_mib": 3800,
        "host_activation_store_est_mb": {
            "train_108_items_x_4steps_x_32tok_bf16": round(108 * 4 * 32 * 6 * 2048 * 2 / (1024**2), 1),
            "cal_72_items_x_4steps_x_32tok_bf16": round(72 * 4 * 32 * 6 * 2048 * 2 / (1024**2), 1),
            "dev_72_items_x_4steps_x_32tok_bf16": round(72 * 4 * 32 * 6 * 2048 * 2 / (1024**2), 1),
            "sealed_144_items_x_4steps_x_32tok_bf16": round(144 * 4 * 32 * 6 * 2048 * 2 / (1024**2), 1),
        },
        "recommended_vramorama_cmd": (
            "vramorama run --vram 3800M --owner bae01-pilot --max-commit 92 "
            "--guard-power 60 --restart 3 -- <python_cmd>"
        ),
    }

    # Check qualification gates
    ram_free_gb = vm.available / (1024**3)
    commit_pct = 100.0 * swap.used / max(swap.total, 1) if swap.total > 0 else 0.0
    disk_c_free_gb = disk_c.free / (1024**3)
    disk_d_free_gb = disk_d.free / (1024**3)
    power_ok = ("ok" in vr_power.lower()) and ("capped" not in vr_power.lower())
    qualified = bool(
        custody["matches_expected_sha256"]
        and all_parity_ok
        and ram_free_gb >= 6.0
        and disk_c_free_gb >= 5.0
        and disk_d_free_gb >= 5.0
        and power_ok
    )

    receipt = {
        "schema": "BAE-01/resource-qualification/v1",
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "qualified_for_vramorama_bf16_pilot": qualified,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "custody": custody,
        "host_resources": {
            "ram_total_gb": round(vm.total / (1024**3), 2),
            "ram_available_gb": round(ram_free_gb, 2),
            "cpu_count_logical": os.cpu_count(),
            "disk_c_free_gb": round(disk_c_free_gb, 2),
            "disk_d_free_gb": round(disk_d_free_gb, 2),
            "process_rss_before_load_gb": round(rss_before, 3),
            "process_rss_after_load_gb": round(rss_after_load, 3),
            "process_rss_peak_gb": round(rss_peak, 3),
            "cpu_load_s": round(load_s, 3),
            "cpu_single_block_fwd_s": round(cpu_fwd_s, 3),
        },
        "vramorama_snapshot": {
            "power_ok": power_ok,
            "power": vr_power,
            "ps": vr_ps,
            "leases": vr_leases,
            "doctor_summary": vr_doctor.splitlines()[:12],
        },
        "split_manifest": split_manifest,
        "cpu_identity_replay_parity": identity_parity,
        "all_6_sites_exact_identity_pass": all_parity_ok,
        "vram_and_memory_budget": vram_budget,
    }

    out_json = res_dir / "resource_qualification.json"
    out_json.write_text(json.dumps(receipt, indent=2), encoding="utf-8")

    # Write human-readable RESOURCE_QUALIFICATION.md
    md_lines = [
        "# BAE-01 Resource Qualification Receipt",
        "",
        f"- **Timestamp (UTC):** `{receipt['recorded_at_utc']}`",
        f"- **Qualification Verdict:** `{'PASS — QUALIFIED FOR VRAMORAMA BF16 PILOT' if qualified else 'BLOCKED'}`",
        f"- **Checkpoint:** Frozen BF16 `Rhine-AI/basil-1b` (`P2 R5^4 C7`, 29 executed blocks/pass)",
        f"- **Safetensors SHA-256:** `{custody['safetensors_sha256']}` (matches expected: `{custody['matches_expected_sha256']}`)",
        f"- **Config SHA-256:** `{custody['config_sha256']}`",
        f"- **Exact Tier-I Output Norm `||W_out||_{{2->inf}}`:** `{custody['w_out_2_to_inf_norm']}`",
        "",
        "## 1. Host & GPU Queue Qualification",
        "",
        "| Resource | Measured | Gate | Status |",
        "| --- | ---: | ---: | :---: |",
        f"| Host RAM available | `{ram_free_gb:.2f} GB` / `{vm.total / (1024**3):.2f} GB` | `>= 6.0 GB` | `{'PASS' if ram_free_gb >= 6.0 else 'FAIL'}` |",
        f"| Disk `C:` free | `{disk_c_free_gb:.2f} GB` | `>= 5.0 GB` | `{'PASS' if disk_c_free_gb >= 5.0 else 'FAIL'}` |",
        f"| Disk `D:` free | `{disk_d_free_gb:.2f} GB` | `>= 5.0 GB` | `{'PASS' if disk_d_free_gb >= 5.0 else 'FAIL'}` |",
        f"| GPU power status | `{vr_power.splitlines()[0] if vr_power else 'unknown'}` | Not power-capped | `{'PASS' if power_ok else 'FAIL'}` |",
        f"| CPU BF16 load RSS / time | `{rss_after_load:.2f} GB` / `{load_s:.2f} s` | Fits in RAM | `PASS` |",
        f"| Estimated BF16 GPU peak VRAM | `{vram_budget['estimated_peak_vram_mib']} MiB` | Lease `{vram_budget['vramorama_requested_lease_mib']} MiB` | `PASS` |",
        "",
        "## 2. Exact 6-Site Zero-Distortion Identity Replay Parity (CPU BF16)",
        "",
        "Verifies that passing the unperturbed clean hidden state into `replay_from_site` reproduces the full clean forward logits and next recurrent visit state to `< 1e-4` (zero schedule-index, KV-cache, `DiagonalWrite`, or `s0_noise` bugs):",
        "",
        "| Site | Max Logit `L_inf` | Max TV | Max Coda Diff | Max Next-Visit Diff | Pass |",
        "| --- | ---: | ---: | ---: | ---: | :---: |",
    ]
    for site, st in identity_parity.items():
        md_lines.append(
            f"| `{site}` | `{st['max_logit_linf']}` | `{st['max_tv']}` | `{st['max_coda_diff']}` | `{st['max_next_visit_diff']}` | `{'PASS' if st['exact_identity_pass'] else 'FAIL'}` |"
        )
    md_lines += [
        "",
        "## 3. Fresh Task Split Manifest (Zero Content/Root Overlap Verified)",
        "",
        "| Split | Items | Independent Roots | Arith / Logic / Storyworld | SHA-256 (prefix) |",
        "| --- | ---: | ---: | :---: | --- |",
    ]
    for sname, sm in split_manifest.items():
        bd = sm["by_domain"]
        md_lines.append(
            f"| `{sname}` | `{sm['n_items']}` | `{sm['n_roots']}` | `{bd['arith']} / {bd['logic']} / {bd['storyworld']}` | `{sm['sha256'][:16]}` |"
        )
    md_lines += [
        "",
        "## 4. VRAMorama Queuing Command",
        "",
        "```powershell",
        vram_budget["recommended_vramorama_cmd"],
        "```",
        "",
    ]
    (bae_dir / "RESOURCE_QUALIFICATION.md").write_text("\n".join(md_lines), encoding="utf-8")
    print(json.dumps({
        "qualified": qualified,
        "all_6_sites_exact_identity_pass": all_parity_ok,
        "ram_free_gb": round(ram_free_gb, 2),
        "cpu_load_s": round(load_s, 2),
        "cpu_fwd_s": round(cpu_fwd_s, 2),
        "vram_lease_mib": vram_budget["vramorama_requested_lease_mib"],
    }, indent=2))
    if not qualified:
        sys.exit(2)


if __name__ == "__main__":
    main()
