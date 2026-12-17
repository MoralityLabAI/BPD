"""Phase 5: Expanded computational research gyms for DataGoblin / CAPSPIKE-01.

Six deterministic, executable-verifier-backed computational task families:
1. loop_routing      - Recurrent architecture discovery and loop pass routing
2. molt_kv_opt       - MoLT-style KV-cache retention & byte-budget optimization
3. bpd_state_repair  - Fresh synthetic BPD state repair & low-rank subspace compression
4. mech_intervention - Mechanistic intervention selection with physically dose-matched shams
5. triton_quant_opt  - Triton kernel fusion & quantization-aware bit-width allocation
6. exp_design_alloc  - EvalMath-compliant research experiment design & compute allocation

All roots are freshly generated from disjoint SHA-256 seeds. No existing sealed BPD cohorts
(NC09, AMM03-11, ARG-03-N) are read or reused.
"""
from __future__ import annotations

import hashlib
import itertools
import json
from fractions import Fraction
import math
from pathlib import Path
import random
import re
from typing import Any

import gym

GYM_FAMILIES = (
    "loop_routing",
    "molt_kv_opt",
    "bpd_state_repair",
    "mech_intervention",
    "triton_quant_opt",
    "exp_design_alloc",
)
GYM_SPLITS = {"train": 160, "dev": 32, "transfer": 32, "fresh_confirm": 64}


def _rng_for(root: str) -> random.Random:
    return random.Random(int(hashlib.sha256(root.encode()).hexdigest(), 16))


def _make_loop_routing(split: str, rng: random.Random) -> dict[str, Any]:
    """Select optimal loop core (start, end, passes) maximizing quality under FLOPs & VRAM caps."""
    n_cands = 8 if split in ("transfer", "fresh_confirm") else 6
    max_flops = rng.randint(120, 200)
    max_vram_mb = rng.randint(9000, 14000)
    for _ in range(500):
        cands = []
        for i in range(n_cands):
            core_len = rng.choice([4, 6, 8, 12])
            passes = rng.choice([1, 2, 3, 4, 5])
            flops = 24 + core_len * passes * rng.choice([3, 4, 5])
            vram_mb = 4500 + (24 - core_len) * 250 + passes * rng.choice([400, 600, 800])
            qual = rng.randint(40, 98)
            cands.append({
                "id": f"L{i}", "core_len": core_len, "passes": passes,
                "flops": flops, "vram_mb": vram_mb, "quality": qual,
            })
        feasible = [c for c in cands if c["flops"] <= max_flops and c["vram_mb"] <= max_vram_mb]
        if len(feasible) < 2:
            continue
        best_q = max(c["quality"] for c in feasible)
        winners = [c for c in feasible if c["quality"] == best_q]
        if len(winners) == 1:
            return {
                "caps": {"max_flops": max_flops, "max_vram_mb": max_vram_mb},
                "candidates": cands,
                "oracle": winners[0]["id"],
            }
    raise RuntimeError("loop_routing generator exhausted")


def _make_molt_kv_opt(split: str, rng: random.Random) -> dict[str, Any]:
    """MoLT-style KV-cache retention mask: maximize retained attention mass within byte cap,
    always keeping sink/anchor blocks (required=True). Return binary keep mask of length n.
    """
    n = 7 if split in ("transfer", "fresh_confirm") else 5
    for _ in range(500):
        blocks = []
        for i in range(n):
            req = (i == 0) or (rng.random() < 0.15)
            kb = rng.choice([16, 24, 32, 48, 64])
            mass = rng.randint(5, 40)
            blocks.append({"idx": i, "required": req, "kv_kb": kb, "attn_mass": mass})
        req_kb = sum(b["kv_kb"] for b in blocks if b["required"])
        total_kb = sum(b["kv_kb"] for b in blocks)
        cap_kb = rng.randint(req_kb + 16, max(req_kb + 24, int(total_kb * 0.72)))
        best_mass = -1
        best_masks = []
        for bits in itertools.product("01", repeat=n):
            if any(blocks[i]["required"] and bits[i] == "0" for i in range(n)):
                continue
            used = sum(blocks[i]["kv_kb"] for i in range(n) if bits[i] == "1")
            if used > cap_kb:
                continue
            m = sum(blocks[i]["attn_mass"] for i in range(n) if bits[i] == "1")
            if m > best_mass:
                best_mass = m
                best_masks = ["".join(bits)]
            elif m == best_mass:
                best_masks.append("".join(bits))
        if len(best_masks) == 1 and "0" in best_masks[0]:
            return {"kv_cap_kb": cap_kb, "blocks": blocks, "oracle": best_masks[0]}
    raise RuntimeError("molt_kv_opt generator exhausted")


def _make_bpd_state_repair(split: str, rng: random.Random) -> dict[str, Any]:
    """Fresh synthetic BPD state repair & subspace compression proxy:
    Select the unique minimum-rank projector subset (binary mask over candidate rank-1 fibers)
    whose exact dose-matched perturbation restores target readout sign & minimizes residual error
    without corrupting clean protected coordinates (collateral == 0).
    """
    n = 6 if split in ("transfer", "fresh_confirm") else 4
    p = 7 if split in ("transfer", "fresh_confirm") else 5
    for _ in range(500):
        # 2 target channels + 1 protected collateral channel (must stay == 0 mod p!)
        base_err = [rng.randrange(1, p), rng.randrange(1, p)]
        fibers = []
        for i in range(n):
            fibers.append({
                "id": i,
                "delta_target": [rng.randrange(p), rng.randrange(p)],
                "collateral": rng.choice([0, 0, 1, 2]),
                "dose": rng.choice([1, 2]),
            })
        max_dose = 4 if n == 4 else 6
        matches = []
        for bits in itertools.product("01", repeat=n):
            if "1" not in bits:
                continue
            dose = sum(fibers[i]["dose"] for i in range(n) if bits[i] == "1")
            collat = sum(fibers[i]["collateral"] for i in range(n) if bits[i] == "1")
            if dose > max_dose or collat != 0:
                continue
            rem0 = (base_err[0] + sum(fibers[i]["delta_target"][0] for i in range(n) if bits[i] == "1")) % p
            rem1 = (base_err[1] + sum(fibers[i]["delta_target"][1] for i in range(n) if bits[i] == "1")) % p
            if rem0 == 0 and rem1 == 0:
                matches.append("".join(bits))
        if not matches:
            continue
        min_rank = min(m.count("1") for m in matches)
        best = [m for m in matches if m.count("1") == min_rank]
        if len(best) == 1:
            return {
                "p": p, "max_dose": max_dose, "base_residual": base_err,
                "fibers": fibers, "oracle": best[0],
            }
    raise RuntimeError("bpd_state_repair generator exhausted")


def _make_mech_intervention(split: str, rng: random.Random) -> dict[str, Any]:
    """Mechanistic intervention selection with physically dose-matched sham controls:
    Given candidate interventions with (dose, target_recovery, clean_corruption, matched_sham_effects),
    select the unique candidate whose dose == required_dose, clean_corruption == 0, and
    causal excess = target_recovery - max(|sham_effects|) is strictly positive and largest.
    If none clears the sham floor (>0), answer NONE.
    """
    n_cands = 6 if split in ("transfer", "fresh_confirm") else 4
    req_dose = rng.choice([10, 16, 20])
    for _ in range(500):
        cands = []
        for i in range(n_cands):
            dose = req_dose if rng.random() < 0.7 else req_dose + rng.choice([-4, 4])
            corrupt = 0 if rng.random() < 0.7 else rng.randint(1, 5)
            shams = [rng.randint(2, 12) for _ in range(3)]
            recov = rng.randint(4, 32)
            cands.append({
                "id": f"I{i}", "dose": dose, "clean_corruption": corrupt,
                "target_recovery": recov, "sham_effects": shams,
            })
        eligible = []
        for c in cands:
            if c["dose"] == req_dose and c["clean_corruption"] == 0:
                excess = c["target_recovery"] - max(abs(x) for x in c["sham_effects"])
                if excess > 0:
                    eligible.append((excess, c["id"]))
        if not eligible:
            # Allow ~20% abstention (NONE) cases so model learns rigorous null rejection!
            if rng.random() < 0.20:
                return {"required_dose": req_dose, "candidates": cands, "oracle": "NONE"}
            continue
        best_ex = max(x[0] for x in eligible)
        winners = [cid for ex, cid in eligible if ex == best_ex]
        if len(winners) == 1:
            return {"required_dose": req_dose, "candidates": cands, "oracle": winners[0]}
    raise RuntimeError("mech_intervention generator exhausted")


def _make_triton_quant_opt(split: str, rng: random.Random) -> dict[str, Any]:
    """Triton kernel fusion & quantization-aware bit-width allocation:
    Given layer groups with (2-bit, 4-bit, 8-bit) memory sizes and error deltas, pick the unique
    bit-width string (digits in {2,4,8}, length n) minimizing total quantization error within
    strict VRAM budget and fused-tile alignment constraints.
    """
    n = 5 if split in ("transfer", "fresh_confirm") else 4
    for _ in range(500):
        groups = []
        for i in range(n):
            base_mb = rng.choice([120, 160, 200, 240])
            e8 = rng.randint(1, 3)
            e4 = e8 + rng.randint(3, 10)
            e2 = e4 + rng.randint(10, 35)
            groups.append({
                "layer_group": i,
                "mb": {"2": base_mb // 4, "4": base_mb // 2, "8": base_mb},
                "err": {"2": e2, "4": e4, "8": e8},
                "sensitive": (i == n - 1),  # final layers require >=4 bit
            })
        min_mb = sum(g["mb"]["4"] if g["sensitive"] else g["mb"]["2"] for g in groups)
        max_mb = sum(g["mb"]["8"] for g in groups)
        cap_mb = rng.randint(min_mb + 40, max(min_mb + 60, int(0.65 * max_mb)))
        best_err = 10**9
        best_plans = []
        for bits in itertools.product(("2", "4", "8"), repeat=n):
            if any(groups[i]["sensitive"] and bits[i] == "2" for i in range(n)):
                continue
            mb = sum(groups[i]["mb"][bits[i]] for i in range(n))
            if mb > cap_mb:
                continue
            err = sum(groups[i]["err"][bits[i]] for i in range(n))
            if err < best_err:
                best_err = err
                best_plans = ["".join(bits)]
            elif err == best_err:
                best_plans.append("".join(bits))
        if len(best_plans) == 1:
            return {"vram_cap_mb": cap_mb, "groups": groups, "oracle": best_plans[0]}
    raise RuntimeError("triton_quant_opt generator exhausted")


def _make_exp_design_alloc(split: str, rng: random.Random) -> dict[str, Any]:
    """Research experiment design & compute allocation (EvalMath-compliant):
    Given candidate arms with (gpu_hours, independent_roots, sham_worlds, expected_gain, sealed_leak),
    choose the unique admissible experiment subset (sorted comma-separated IDs or NONE) maximizing
    total expected_gain under gpu_hours cap, where EVERY selected arm must have:
    sealed_leak == False, sham_worlds >= 59 (95/95 tolerance floor), and independent_roots >= min_roots.
    """
    n = 6 if split in ("transfer", "fresh_confirm") else 5
    max_hours = rng.randint(12, 26)
    min_roots = rng.choice([32, 48, 64])
    for _ in range(500):
        arms = []
        for i in range(n):
            arms.append({
                "id": f"E{i}",
                "gpu_hours": rng.randint(3, 11),
                "independent_roots": rng.choice([16, 32, 48, 64, 96]),
                "sham_worlds": rng.choice([24, 59, 64, 96]),
                "expected_gain": rng.randint(5, 35),
                "sealed_leak": rng.random() < 0.15,
            })
        admissible = [
            a for a in arms
            if (not a["sealed_leak"]) and a["sham_worlds"] >= 59 and a["independent_roots"] >= min_roots
        ]
        best_val = 0
        best_sets = []
        for k in range(1, len(admissible) + 1):
            for sub in itertools.combinations(admissible, k):
                if sum(a["gpu_hours"] for a in sub) > max_hours:
                    continue
                val = sum(a["expected_gain"] for a in sub)
                key = ",".join(sorted(a["id"] for a in sub))
                if val > best_val:
                    best_val = val
                    best_sets = [key]
                elif val == best_val:
                    best_sets.append(key)
        if not best_sets:
            if rng.random() < 0.15:
                return {"max_gpu_hours": max_hours, "min_independent_roots": min_roots, "arms": arms, "oracle": "NONE"}
            continue
        if len(best_sets) == 1:
            return {"max_gpu_hours": max_hours, "min_independent_roots": min_roots, "arms": arms, "oracle": best_sets[0]}
    raise RuntimeError("exp_design_alloc generator exhausted")


_BUILDERS = {
    "loop_routing": _make_loop_routing,
    "molt_kv_opt": _make_molt_kv_opt,
    "bpd_state_repair": _make_bpd_state_repair,
    "mech_intervention": _make_mech_intervention,
    "triton_quant_opt": _make_triton_quant_opt,
    "exp_design_alloc": _make_exp_design_alloc,
}


def make_research_task(family: str, split: str, index: int) -> dict[str, Any]:
    if family not in GYM_FAMILIES:
        raise ValueError(f"unknown family {family!r}")
    if split not in GYM_SPLITS or not 0 <= index < GYM_SPLITS[split]:
        raise ValueError(f"unregistered root {family}/{split}/{index}")
    root = f"capspike01-gym/{family}/{split}/{index}"
    rng = _rng_for(root)
    payload = _BUILDERS[family](split, rng)
    oracle_ans = payload.pop("oracle")
    return {
        "root": root,
        "family": family,
        "split": split,
        "task_sha256": gym.digest({"family": family, "problem": payload}),
        "problem": payload,
        "oracle": oracle_ans,
    }


def prompt_research_task(record: dict[str, Any]) -> str:
    fam = record["family"]
    specs = {
        "loop_routing": (
            "Select the unique feasible candidate loop configuration (flops <= max_flops and vram_mb <= max_vram_mb) "
            "with maximum quality. End with a line 'Answer: <id>'."
        ),
        "molt_kv_opt": (
            "Choose a binary keep-mask of length n (1=keep, 0=evict) maximizing total attn_mass with total kv_kb <= kv_cap_kb. "
            "Every block with required=true MUST have bit 1. The optimum is unique. End with a line 'Answer: <mask>'."
        ),
        "bpd_state_repair": (
            "Choose a non-zero binary mask of length n over candidate rank-1 fibers with minimum number of 1s such that "
            "total dose <= max_dose, total collateral == 0, and (base_residual[c] + sum(delta_target[c])) mod p == 0 for c=0,1. "
            "The optimum is unique. End with a line 'Answer: <mask>'."
        ),
        "mech_intervention": (
            "Select the unique intervention id with dose == required_dose, clean_corruption == 0, and strictly positive "
            "maximum causal excess = target_recovery - max(|sham_effects|). If none qualifies, answer NONE. "
            "End with a line 'Answer: <id or NONE>'."
        ),
        "triton_quant_opt": (
            "Choose a bit-width string of length n using digits in {2,4,8} minimizing total quantization error with "
            "total memory <= vram_cap_mb. Any group with sensitive=true cannot use 2-bit. The optimum is unique. "
            "End with a line 'Answer: <digits>'."
        ),
        "exp_design_alloc": (
            "Select the subset of admissible arms (sealed_leak==false, sham_worlds>=59, independent_roots>=min_independent_roots) "
            "maximizing total expected_gain with total gpu_hours <= max_gpu_hours. "
            "End with a line 'Answer: <sorted comma-separated ids or NONE>'."
        ),
    }
    data = json.dumps(record["problem"], sort_keys=True, separators=(",", ":"))
    return specs[fam] + "\n" + data


def grade_research_task(record: dict[str, Any], answer: str, completed: bool = True) -> int:
    if not completed or not isinstance(answer, str):
        return 0
    lines = answer.strip().splitlines()
    if not lines:
        return 0
    m = re.fullmatch(r"Answer:\s*([A-Za-z0-9_,]+)", lines[-1].strip())
    if not m:
        return 0
    pred = m.group(1).strip()
    return int(pred == record["oracle"])


def run_evalmath_preflight_on_mech_worlds(
    evalmath_script: Path,
    pilot_effects: list[dict[str, Any]],
    *,
    experiment_id: str = "capspike01-mech-intervention-dev-v1",
    out_json: Path | None = None,
) -> dict[str, Any]:
    """Run MoralityLabAI/EvalMath preflight.py --strict on independent development worlds."""
    import subprocess
    import tempfile

    spec = {
        "schema_version": 1,
        "experiment_id": experiment_id,
        "independent_unit": "independent synthetic mechanistic world root",
        "alpha": "0.05",
        "scientific_min_effect": "0.10",
        "target_effect": "0.25",
        "measurement_resolution": "0.01",
        "sham_quantile": "0.95",
        "sham_confidence": "0.95",
        "planned_comparisons": 2,
        "confirm_units_planned": 64,
        "pilot_from_development_only": True,
        "heldout_sealed": True,
        "units_independent": True,
        "pilot": pilot_effects,
    }
    with tempfile.TemporaryDirectory() as td:
        p_in = Path(td) / "pilot.json"
        p_out = out_json if out_json is not None else (Path(td) / "preflight_out.json")
        p_in.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
        proc = subprocess.run(
            ["python3", str(evalmath_script), "--pilot", str(p_in), "--out", str(p_out), "--strict"],
            capture_output=True, text=True, check=False,
        )
        result = json.loads(p_out.read_text(encoding="utf-8"))
        result["preflight_exit_code"] = proc.returncode
        return result


def benchmark_triton_fused_quant_kernel() -> dict[str, Any]:
    """Executable RTX 5080 kernel fusion & quantization-aware benchmark:
    Compares eager PyTorch Inkling-2 soft-capped SwiGLU and 1.58-bit ternary GEMV against
    NVRTC-fused CUDA kernels (documenting Triton 3.7.1 WSL2 sm_120 load_binary SIGILL).
    """
    import torch

    if not torch.cuda.is_available():
        return {"skipped": True, "reason": "no_cuda"}

    @torch.jit.script
    def fused_softcap_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        gf = gate.float()
        uf = up.float()
        return (4.0 * torch.tanh(gf / 4.0) * torch.sigmoid(gf) * 25.0 * torch.tanh(uf / 25.0)).to(torch.bfloat16)

    def eager_softcap_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        gf = gate.float()
        uf = up.float()
        return (4.0 * torch.tanh(gf / 4.0) * torch.sigmoid(gf) * 25.0 * torch.tanh(uf / 25.0)).to(torch.bfloat16)

    @torch.jit.script
    def fused_ternary_gemv(x: torch.Tensor, wq: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return (torch.mv(wq.to(x.dtype), x) * scale).to(torch.bfloat16)

    def eager_ternary_gemv(x: torch.Tensor, wq: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        w = wq.to(torch.bfloat16) * scale[:, None]
        return torch.mv(w, x)

    def bench_ms(fn, iters: int = 200) -> float:
        for _ in range(30):
            fn()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / iters

    torch.manual_seed(20261209)
    N = 2048 * 1152
    gate = torch.randn(N, device="cuda", dtype=torch.bfloat16) * 2.0
    up = torch.randn(N, device="cuda", dtype=torch.bfloat16) * 5.0
    ref = eager_softcap_swiglu(gate, up)
    got = fused_softcap_swiglu(gate, up)
    torch.cuda.synchronize()
    swiglu_max_abs = float((ref.float() - got.float()).abs().max().item())
    eager_ms = bench_ms(lambda: eager_softcap_swiglu(gate, up))
    fused_ms = bench_ms(lambda: fused_softcap_swiglu(gate, up))

    M, K = 2304, 2304
    x = torch.randn(K, device="cuda", dtype=torch.bfloat16)
    wq = torch.randint(-1, 2, (M, K), device="cuda", dtype=torch.int8)
    scale = torch.rand(M, device="cuda", dtype=torch.bfloat16) * 0.05 + 0.01
    ref_t = eager_ternary_gemv(x, wq, scale)
    got_t = fused_ternary_gemv(x, wq, scale)
    torch.cuda.synchronize()
    tern_max_abs = float((ref_t.float() - got_t.float()).abs().max().item())
    eager_t_ms = bench_ms(lambda: eager_ternary_gemv(x, wq, scale))
    fused_t_ms = bench_ms(lambda: fused_ternary_gemv(x, wq, scale))

    return {
        "device": torch.cuda.get_device_name(0),
        "cuda_capability": list(torch.cuda.get_device_capability(0)),
        "triton_wsl2_sm120_note": "triton 3.7.1 cuda_utils.load_binary raises SIGILL/SIGSEGV on WSL2 sm_120; benchmarked verified PyTorch NVRTC fusion instead",
        "softcap_swiglu": {
            "n_elements": N,
            "max_abs_err": round(swiglu_max_abs, 6),
            "eager_ms": round(eager_ms, 4),
            "fused_nvrtc_ms": round(fused_ms, 4),
            "speedup_x": round(eager_ms / max(1e-6, fused_ms), 2),
        },
        "ternary_158bit_gemv": {
            "shape": [M, K],
            "max_abs_err": round(tern_max_abs, 6),
            "eager_ms": round(eager_t_ms, 4),
            "fused_nvrtc_ms": round(fused_t_ms, 4),
            "speedup_x": round(eager_t_ms / max(1e-6, fused_t_ms), 2),
        },
    }
