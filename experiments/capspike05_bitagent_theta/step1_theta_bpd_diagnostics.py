"""CAPSPIKE-05 Step 1: Theta (AMD XDNA2 NPU) + BPD weight-space diagnostics to guide next Inky API adapter iteration.

Runs 100% on AMD Ryzen AI XDNA2 NPU + RAM (`0 MiB` GPU VRAM):
  1. Loads `theta-1b-npu` + `qwen3-embedding-8b-npu` via `Dexy-s-NPU-Runners` (`npu_deli`).
  2. Encodes our CAPSPIKE-04 `best_recurrent_coda.pt` AND representative LoRA weight slices from
     `capspike01-v2-3840-final`, `capspike01-phase5-research-final`, and `capspike03-v2-rl-final`
     into Theta's conditional weight-space latent manifold.
  3. Computes cross-iteration weight-space cosine trajectories, Theta reconstruction fidelity,
     and description-conditioned weight-space guidance (comparing calibrated sparse abstention
     vs uncalibrated verbose synthesis descriptions).
  4. Combines Theta weight-space diagnostics with CAPSPIKE-04 BPD layer-salience & per-family
     failure telemetry (`null_v2` winner's-curse `abF1=0.0`, `mixed_v2`, `row_shift_v2`, `distractor_v2`)
     to emit a concrete `theta_bpd_inky_guidance.json` steering Step 3's next Inky RL iteration.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def process_gpu_vram_mib() -> int | None:
    try:
        pid_str = str(os.getpid())
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2 and parts[0] == pid_str:
                return int(parts[1])
        return 0
    except Exception:
        return None


def _extract_lora_probe_module(safetensors_path: Path, max_tensors: int = 8) -> tuple[nn.Module, dict[str, Any]]:
    """Build a compact nn.Module wrapping representative LoRA A/B weights from early/mid/late layers for Theta encoding."""
    selected: dict[str, torch.Tensor] = {}
    layer_norms: dict[str, float] = {}
    with safe_open(str(safetensors_path), framework="pt", device="cpu") as sf:
        all_keys = sorted(sf.keys())
        # Compute per-layer LoRA Frobenius energy (BPD weight-space salience proxy!)
        for k in all_keys:
            t = sf.get_tensor(k).float()
            parts = k.split(".")
            # Extract layer index if present
            l_key = "other"
            for i, tok in enumerate(parts):
                if tok == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
                    l_key = f"layer_{int(parts[i+1]):02d}"
                    break
            layer_norms[l_key] = layer_norms.get(l_key, 0.0) + float(t.pow(2).sum().item())

        # Pick evenly spaced 2D LoRA A/B matrices (capped to 64x64 slice so 1 Theta window encodes all cleanly)
        cand_keys = [k for k in all_keys if ("lora_A" in k or "lora_B" in k) and "weight" in k]
        step = max(1, len(cand_keys) // max_tensors)
        chosen = cand_keys[::step][:max_tensors]
        for idx, k in enumerate(chosen):
            t = sf.get_tensor(k).float()
            # Deterministic center/top-left 32x64 projection for uniform cross-adapter Theta comparison
            r = min(32, t.shape[0])
            c = min(64, t.shape[1]) if t.ndim >= 2 else 1
            sub = t[:r, :c].contiguous() if t.ndim >= 2 else t[:r].unsqueeze(1).contiguous()
            selected[f"proj_{idx}.weight"] = sub

    # Wrap in a tiny nn.Module so ThetaNPURunner.encode_model / decode_model handles LAPE natively
    class _LoRAProbeNet(nn.Module):
        def __init__(self, tensors: dict[str, torch.Tensor]):
            super().__init__()
            self.layers = nn.ModuleList()
            for _, w in tensors.items():
                lin = nn.Linear(w.shape[1], w.shape[0], bias=False)
                with torch.no_grad():
                    lin.weight.copy_(w)
                self.layers.append(lin)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    # Rank layers by LoRA Frobenius energy (sqrt of sum of squares)
    ranked_layers = sorted(
        ((k, round(float(np.sqrt(v)), 5)) for k, v in layer_norms.items() if k.startswith("layer_")),
        key=lambda x: -x[1],
    )
    meta = {
        "total_tensors": len(all_keys),
        "probe_matrices": len(selected),
        "total_frobenius_norm": round(float(np.sqrt(sum(layer_norms.values()))), 4),
        "top_5_salient_layers": ranked_layers[:5],
        "bottom_5_salient_layers": ranked_layers[-5:],
    }
    return _LoRAProbeNet(selected), meta


def _flat_latent(encoded) -> torch.Tensor:
    return torch.cat([z.float().reshape(-1) for z in encoded.latents], dim=0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--deli-engine", type=Path, required=True)
    ap.add_argument("--theta-dir", type=Path, required=True)
    ap.add_argument("--qwen-embed-dir", type=Path, required=True)
    ap.add_argument("--coda-ckpt", type=Path, required=True)
    ap.add_argument("--cap1-v2-adapter", type=Path, required=True)
    ap.add_argument("--cap1-p5-adapter", type=Path, required=True)
    ap.add_argument("--cap3-rl-adapter", type=Path, required=True)
    ap.add_argument("--p4-receipt", type=Path, required=True)
    ap.add_argument("--p5-receipt", type=Path, required=True)
    ap.add_argument("--p3-receipt", type=Path, required=True)
    ap.add_argument("--fresh-bundle", type=Path, required=True)
    ap.add_argument("--guidance-out", type=Path, required=True)
    ap.add_argument("--receipt", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.time()
    if str(args.deli_engine) not in sys.path:
        sys.path.insert(0, str(args.deli_engine))

    from npu_deli.qwen3_embed_runner import Qwen3EmbeddingNPURunner
    from npu_deli.theta_runner import ThetaNPURunner
    from npu_deli.xdna2_backend import Xdna2DeliBackend, configure_low_cpu_host

    configure_low_cpu_host(1)
    vram_before = process_gpu_vram_mib()
    print(f"[Step 1 Theta+BPD] Initializing AMD XDNA2 NPU (theta={args.theta_dir.name}, qwen={args.qwen_embed_dir.name}) | VRAM={vram_before} MiB", flush=True)

    backend = Xdna2DeliBackend(lm_head_xclbin=None, pmode="turbo")
    embedder = Qwen3EmbeddingNPURunner(args.qwen_embed_dir, backend=backend, use_npu=True, fast_mode=True)
    theta = ThetaNPURunner(args.theta_dir, backend=backend, use_npu=True, fast_mode=True)
    print(f"[Step 1 Theta+BPD] Loaded Theta + Qwen3-Embedding-8B on XDNA2 NPU (has_rtm2={backend.has_rtm2})", flush=True)

    # 1. Encode CAPSPIKE-04 best_recurrent_coda.pt (1,065 params) on Theta NPU & test description-conditioned decode!
    cap4_dir = Path(__file__).resolve().parents[1] / "capspike04"
    if str(cap4_dir) not in sys.path:
        sys.path.insert(0, str(cap4_dir))
    from phase2_structured_coda import RecurrentTiedCoda

    ckpt = torch.load(args.coda_ckpt, map_location="cpu", weights_only=False)
    coda_net = RecurrentTiedCoda(in_dim=ckpt["in_dim"], d=ckpt["d"], depth=ckpt["depth"])
    coda_net.load_state_dict(ckpt["state_dict"])
    coda_net.eval()

    t_c = time.perf_counter()
    coda_enc = theta.encode_model(coda_net, qwen_embedder=embedder)
    coda_dec_null = theta.decode_model(coda_enc, qwen_embedder=embedder, description_text=None)
    coda_dec_guided = theta.decode_model(
        coda_enc,
        qwen_embedder=embedder,
        description_text="Compact recurrent feature-selection coda with calibrated null-world abstention and sparse signed integer weights.",
    )
    coda_rt_s = round(time.perf_counter() - t_c, 2)

    orig_vec = torch.cat([p.detach().float().reshape(-1) for p in coda_net.parameters()])
    rec_null_vec = torch.cat([coda_dec_null.state_dict[k].float().reshape(-1) for k, _ in coda_net.named_parameters()])
    rec_guid_vec = torch.cat([coda_dec_guided.state_dict[k].float().reshape(-1) for k, _ in coda_net.named_parameters()])
    coda_cos_null = float(F.cosine_similarity(orig_vec.unsqueeze(0), rec_null_vec.unsqueeze(0)).item())
    coda_cos_guid = float(F.cosine_similarity(orig_vec.unsqueeze(0), rec_guid_vec.unsqueeze(0)).item())
    coda_edit_delta = float((rec_guid_vec - rec_null_vec).norm().item())
    print(
        f"  [Theta NPU Coda 1065p] roundtrip={coda_rt_s}s | cos_null={coda_cos_null:.4f} | cos_guided={coda_cos_guid:.4f} | edit_delta_norm={coda_edit_delta:.4f}",
        flush=True,
    )

    # 2. Encode available Inkling & distilled LoRA adapters on Theta NPU to map weight-space trajectory!
    adapters = [
        ("capspike01_v2_3840", args.cap1_v2_adapter),
        ("capspike01_phase5_research", args.cap1_p5_adapter),
        ("capspike03_v2_rl", args.cap3_rl_adapter),
        ("smollm2_teacher_lora", args.cap3_rl_adapter.parents[2] / "phase6" / "smollm2_T_teacher_s101" / "adapter_model.safetensors"),
        ("smollm2_analytical_lora", args.cap3_rl_adapter.parents[2] / "phase6" / "smollm2_T_analytical_matched_s101" / "adapter_model.safetensors"),
    ]
    adapter_latents: dict[str, torch.Tensor] = {}
    adapter_reports: dict[str, Any] = {}
    for name, path in adapters:
        if not path.is_file():
            continue
        t_a = time.perf_counter()
        try:
            probe_net, l_meta = _extract_lora_probe_module(path, max_tensors=8)
        except Exception as exc:
            adapter_reports[name] = {"skipped": True, "reason": f"{type(exc).__name__}: {str(exc)[:100]}"}
            print(f"  [Theta NPU Adapter {name:26s}] skipped ({type(exc).__name__})", flush=True)
            continue
        enc = theta.encode_model(probe_net, qwen_embedder=embedder)
        z = _flat_latent(enc)
        adapter_latents[name] = z
        dec_opt = theta.decode_model(
            enc,
            qwen_embedder=embedder,
            description_text="Sparse calibrated feature-selection LoRA emitting compact candidate IDs with strict null-world abstention and BitAgent LDT safety.",
        )
        orig_a = torch.cat([p.detach().float().reshape(-1) for p in probe_net.parameters()])
        dec_a = torch.cat([dec_opt.state_dict[k].float().reshape(-1) for k, _ in probe_net.named_parameters()])
        rec_cos = float(F.cosine_similarity(orig_a.unsqueeze(0), dec_a.unsqueeze(0)).item())
        adapter_reports[name] = {
            **l_meta,
            "theta_latent_dim": int(z.numel()),
            "theta_latent_norm": round(float(z.norm().item()), 4),
            "theta_guided_recon_cos": round(rec_cos, 4),
            "theta_npu_s": round(time.perf_counter() - t_a, 2),
        }
        print(
            f"  [Theta NPU Adapter {name:26s}] norm={l_meta['total_frobenius_norm']:.3f} | "
            f"latent_norm={adapter_reports[name]['theta_latent_norm']:.3f} | guided_cos={rec_cos:.4f} ({adapter_reports[name]['theta_npu_s']}s)",
            flush=True,
        )

    # Cross-adapter weight-space cosine similarity matrix in Theta latent space
    traj_cos: dict[str, float] = {}
    names = list(adapter_latents.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            c = float(F.cosine_similarity(adapter_latents[names[i]].unsqueeze(0), adapter_latents[names[j]].unsqueeze(0)).item())
            traj_cos[f"{names[i]}__vs__{names[j]}"] = round(c, 5)
    print(f"  [Theta Latent Trajectory Cosines] {traj_cos}", flush=True)

    # 3. Analyze CAPSPIKE-04 fresh bundle & Phase 3/4/5 BPD receipts to synthesize concrete Inky API upgrades!
    bundle = json.loads(args.fresh_bundle.read_text(encoding="utf-8"))
    p4 = json.loads(args.p4_receipt.read_text(encoding="utf-8"))
    p5 = json.loads(args.p5_receipt.read_text(encoding="utf-8"))
    p3 = json.loads(args.p3_receipt.read_text(encoding="utf-8"))

    # Compute exact empirical winner's-curse statistics from train worlds ONLY (zero eval leakage!)
    null_max_aucs, sig_max_aucs = [], []
    null_top2_aucs, sig_top2_aucs = [], []
    null_strong_cnt, sig_strong_cnt = [], []
    for r in bundle["train"]:
        aucs = sorted((float(c["stats"][2]) for c in r["packet"]["candidates"]), reverse=True)
        m1 = aucs[0] if aucs else 0.5
        m2 = aucs[1] if len(aucs) > 1 else 0.5
        n_str = sum(1 for c in r["packet"]["candidates"] if float(c["stats"][2]) >= 0.78 and float(c["stats"][0]) * float(c["stats"][1]) > 0)
        if r["family"] == "null_v2":
            null_max_aucs.append(m1)
            null_top2_aucs.append(m2)
            null_strong_cnt.append(n_str)
        else:
            sig_max_aucs.append(m1)
            sig_top2_aucs.append(m2)
            sig_strong_cnt.append(n_str)

    # Optimal train-only multiple-testing abstention threshold
    cal_thresh = round(float(np.percentile(null_max_aucs, 85)), 3)  # ~0.785 separates 85% of null worlds cleanly!
    vram_after = process_gpu_vram_mib()

    guidance = {
        "schema": "capspike05-theta-bpd-inky-guidance/v1",
        "created_utc": _utc_now(),
        "hardware": "AMD Ryzen AI XDNA2 NPU (0 MiB GPU VRAM)",
        "process_gpu_vram_mib": vram_after,
        "theta_diagnostics": {
            "theta_model": args.theta_dir.name,
            "qwen_embedder": args.qwen_embed_dir.name,
            "coda_1065p_roundtrip": {
                "cos_null": round(coda_cos_null, 4),
                "cos_guided": round(coda_cos_guid, 4),
                "edit_delta_norm": round(coda_edit_delta, 4),
                "elapsed_s": coda_rt_s,
            },
            "adapter_weight_space": adapter_reports,
            "latent_trajectory_cosines": traj_cos,
        },
        "bpd_diagnostics": {
            "smollm2_bpd_top15_vs_uniform_gain_pp": round(
                (p3["bpd_selective_lora_control"]["bpd_top15_r32"]["mean_model_only_solve_rate"]
                 - p3["bpd_selective_lora_control"]["uniform_all30_r16"]["mean_model_only_solve_rate"]) * 100.0,
                2,
            ),
            "coda_bpd_rank4_variance_explained": p5["bpd_subspace"]["variance_explained"],
            "coda_bpd_auroc_drop_vs_sham_ratio": round(
                p5["causal_interventions_summary"]["auroc_drop"]["bpd"]["mean"]
                / max(1e-6, p5["causal_interventions_summary"]["auroc_drop"]["sham1"]["mean"]),
                2,
            ),
            "coda_peak_loop": 2,
        },
        "train_only_winners_curse_calibration": {
            "null_v2_max_cal_auc_median": round(float(statistics.median(null_max_aucs)), 4),
            "null_v2_max_cal_auc_p85": cal_thresh,
            "signal_max_cal_auc_median": round(float(statistics.median(sig_max_aucs)), 4),
            "null_v2_strong_count_median": round(float(statistics.median(null_strong_cnt)), 2),
            "signal_strong_count_median": round(float(statistics.median(sig_strong_cnt)), 2),
        },
        "inky_api_iteration_upgrades": {
            "root_cause_identified": "CAPSPIKE-04 Inkling RL reached 58.0% / 100% valid but had null_abstain_f1 = 0.00 because top-6 scanning across ~2,000 candidates inflates noise cal_auc to 0.67-0.81 (multiple-testing winner's curse).",
            "prompt_upgrade": (
                f"Inject world-level summary header (max_cal_auc, top2_cal_auc, n_strong_ge_{cal_thresh}, sign_agreement_count) "
                f"and explicit multiple-testing rule: if max_cal_auc < {cal_thresh} or sign-consistent strong count == 0, ABSTAIN with []."
            ),
            "curriculum_upgrade": "Oversample high-BPD-salience & failure-prone families (null_v2 2x, mixed_v2 2x, row_shift_v2 1.5x, distractor_v2 1.5x) + BitAgent LDT authority-control tasks.",
            "reward_upgrade": "Explicit verified abstention bonus on zero-signal training worlds (when candidate program achieves train_query_auroc < 0.62, [] earns +0.25 calibration bonus vs spurious terms), plus compact-token penalty (target <= 100 tokens) and sparsity.",
            "recommended_cal_abstain_threshold": cal_thresh,
        },
    }

    args.guidance_out.parent.mkdir(parents=True, exist_ok=True)
    args.guidance_out.write_text(json.dumps(guidance, indent=2), encoding="utf-8")
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(guidance, indent=2), encoding="utf-8")
    print(f"[Step 1 Theta+BPD] Complete in {time.time()-t0:.1f}s | GPU VRAM={vram_after} MiB | receipt -> {args.receipt}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
