"""Track 1.5: Real Frozen Pretrained `weightspacelabs/theta-200M` (FP32 CPU, SHA-256 Verified) Continual-Learning Witness.

Bridges Track 1 (64-root FP64 exact surrogate) and Track 3 (native 1.0B `Rhine-AI/basil-1b` on CUDA) by running
genuine sequential continual learning (`Stage 1 -> Stage 2 -> Stage 3`, ZERO replay) directly through the ACTUAL
frozen pretrained `weightspacelabs/theta-200M` neural autoencoder in FP32 on CPU (zero GPU contention):
  - Exact zero-padding 1-window encoding (`16 x 64 = 1024` params -> `4` exact `256`-param Theta tokens -> `512` latents).
  - Exact zero-anchor parity (`max_abs == 0.0`) and FP32 finite-difference VJP agreement on real `Theta-200M`.
  - Paired 6-root continual-learning comparison through real `Theta-200M`:
      `frozen_stage1`, `theta200m_naive`, `theta200m_triadic_live_kccl`,
      `theta200m_stale_gate_eval`, `theta200m_wrong_state_gate`, `theta200m_dose_matched_sham`.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ..basil_theta01.basil_theta_bridge import ensure_unified_paths
from .basil_triadic_cl import KCCLLatentProjector

ensure_unified_paths()

from research.bpd_foundations.theta02_functional.hardware import configure_determinism  # noqa: E402
from research.bpd_foundations.theta02_functional.lape_provider import OfflineLAPEProvider  # noqa: E402
from research.bpd_foundations.theta02_functional.theta_adapter import DifferentiableThetaAdapter  # noqa: E402


def _orthonormal(rng: np.random.Generator, rows: int, cols: int) -> np.ndarray:
    m = rng.normal(size=(max(rows, cols), min(rows, cols)))
    q, _ = np.linalg.qr(m)
    return q[:rows, :cols] if rows >= cols else q[:cols, :rows].T


def run_root_real_theta(
    root_idx: int,
    adapter: DifferentiableThetaAdapter,
    lape_dict: dict[str, torch.Tensor],
    lape_audit: dict[str, Any],
    *,
    n_steps_per_stage: int = 12,
    lr: float = 0.045,
    kccl_lam: float = 0.04,
) -> dict[str, Any]:
    """Run one independent 3-stage triadic continual-learning root through real frozen Theta-200M (CPU FP32)."""
    rng = np.random.default_rng(750_000 + root_idx * 1009)
    # State dim = 16, 4 blocks of 16 = 64 features (`[h_f, g0*h_f, g1*h_f, g0*g1*h_f]`), 16 readout rows (4 classes x 4 replicas -> exact 16x64 = 1024 params = 4 exact Theta tokens!)
    d_state = 16
    d_feat = 64
    n_out = 16
    n_classes = 4
    n_slots = 5

    Q = _orthonormal(rng, d_state, d_state)
    S1, S2, S3 = Q[:, 0:5], Q[:, 5:10], Q[:, 10:15]
    subspaces = [S1, S2, S3]

    # Nonnormal contractive 4-loop core
    U_r = _orthonormal(rng, d_state, d_state)
    ang = rng.uniform(0.35, 0.75, size=d_state // 2)
    R_b = np.zeros((d_state, d_state), dtype=np.float64)
    for bi in range(d_state // 2):
        c, s = math.cos(ang[bi]), math.sin(ang[bi])
        R_b[2 * bi : 2 * bi + 2, 2 * bi : 2 * bi + 2] = [[c, -s], [s, c]]
    W_core = 0.76 * (U_r @ R_b @ U_r.T) + 0.07 * (S2 @ S1.T)

    # Exact XOR delayed parity cues in h_0 -> written into p_gate at loop 2!
    P_g = _orthonormal(rng, d_state, 6)
    u_a, u_b = P_g[:, 3], P_g[:, 4]
    protos = [_orthonormal(rng, 5, n_slots) for _ in range(3)]
    labels_tbl = [rng.integers(0, n_classes, size=(n_slots, 2)) for _ in range(3)]
    for si in (1, 2):
        for ci in range(n_slots):
            if labels_tbl[si][ci, 0] == labels_tbl[si][ci, 1]:
                labels_tbl[si][ci, 1] = (labels_tbl[si][ci, 0] + 1) % n_classes

    def sample(si: int, n: int, off: int) -> dict[str, np.ndarray]:
        lrng = np.random.default_rng(950_000 + root_idx * 3001 + si * 97 + off)
        slots = lrng.integers(0, n_slots, size=n)
        x = protos[si][:, slots].T @ subspaces[si].T + lrng.normal(scale=0.09, size=(n, d_state))
        sa = lrng.choice([-1.0, 1.0], size=n)
        sb = lrng.choice([-1.0, 1.0], size=n)
        x = x + (0.75 * sa[:, None]) * u_a[None, :] + (0.75 * sb[:, None]) * u_b[None, :]
        tdir = P_g[:, si]
        x = x - (x @ tdir)[:, None] * tdir[None, :]
        h = x.copy()
        traj = [h.copy()]
        for li in range(4):
            pre = h @ W_core.T + 0.55 * x
            if li == 1:
                par = (traj[0] @ u_a) * (traj[0] @ u_b)
                pre = pre + (1.70 * par)[:, None] * tdir[None, :]
            h = np.tanh(pre)
            traj.append(h.copy())
        h2 = traj[2]
        reg = (h2 @ tdir > 0.0).astype(np.int64)
        y = labels_tbl[0][slots, 0] if si == 0 else labels_tbl[si][slots, reg]
        return {"h0": traj[0], "h2": h2, "hf": traj[-1], "y": y, "slots": slots}

    tr = [sample(s, 64, 11) for s in range(3)]
    dv = [sample(s, 48, 77) for s in range(3)]

    # Train-only delayed gate axes
    g_dirs = []
    for s in (1, 2):
        _, _, vt = np.linalg.svd(tr[s]["h2"] - tr[s]["h0"], full_matrices=False)
        best_sc, best_v = -1.0, vt[0]
        for cv in vt[:6]:
            b = (tr[s]["h2"] @ cv > 0).astype(np.float64)
            sc = 0.0
            for ci in range(n_slots):
                m0 = (tr[s]["slots"] == ci) & (b == 0)
                m1 = (tr[s]["slots"] == ci) & (b == 1)
                if m0.sum() >= 2 and m1.sum() >= 2:
                    p0 = np.bincount(tr[s]["y"][m0], minlength=n_classes) / m0.sum()
                    p1 = np.bincount(tr[s]["y"][m1], minlength=n_classes) / m1.sum()
                    sc += float(np.sum(np.abs(p0 - p1)))
            if sc > best_sc:
                best_sc, best_v = sc, cv
        g_dirs.append(best_v)
    G_gate = np.stack(g_dirs, axis=0)  # (2, 16)

    def feats(batch: dict[str, np.ndarray], mode: str = "live") -> torch.Tensor:
        hf = batch["hf"]
        if mode == "live":
            s_in = batch["h2"]
        elif mode == "stale":
            s_in = batch["h0"]
        elif mode == "wrong_state":
            s_in = np.roll(batch["h2"], 1, axis=0)
        else:
            raise ValueError(mode)
        m = 1.0 / (1.0 + np.exp(-np.clip(5.0 * (s_in @ G_gate.T), -20.0, 20.0)))
        ge = 2.0 * m - 1.0
        cat = np.concatenate([hf, ge[:, 0:1] * hf, ge[:, 1:2] * hf, (ge[:, 0:1] * ge[:, 1:2]) * hf], axis=1)
        return torch.from_numpy(cat).float()

    def class_logits(W_mat: torch.Tensor, F_in: torch.Tensor) -> torch.Tensor:
        # Fold 16 rows into 4 classes (mean over 4 head channels per class)
        raw = F_in @ W_mat.T  # (N, 16)
        return raw.view(-1, n_classes, 4).mean(dim=-1)

    # Fit shared Stage-1 base weight W0 (16 x 64) via cross-entropy
    F1_tr = feats(tr[0], "live")
    y1_tr = torch.from_numpy(tr[0]["y"]).long()
    W0 = torch.zeros((n_out, d_feat), dtype=torch.float32, requires_grad=True)
    opt0 = torch.optim.SGD([W0], lr=0.9)
    for _ in range(55):
        opt0.zero_grad()
        loss0 = F.cross_entropy(class_logits(W0, F1_tr), y1_tr) + 0.003 * W0.pow(2).mean()
        loss0.backward()
        opt0.step()
    W0_det = W0.detach().clone()

    # Encode W0 through ACTUAL frozen pretrained `weightspacelabs/theta-200M` (0% padding, 4 exact tokens!)
    sd = {"readout.weight": W0_det}
    bundle = adapter.encode_state_dict(sd, lape_dict, lape_audit=lape_audit, pad_windows=False, encode_on_gpu=False)

    # Verify exact zero-anchor & FP32 finite-difference VJP through real Theta-200M on root 0!
    audit_root0: dict[str, Any] = {}
    if root_idx == 0:
        w_init_sd = adapter.decode_to_state_dict(bundle, bundle.z0_windows, anchored=True)
        z_anchor_err = float((w_init_sd["readout.weight"] - W0_det).abs().max().item())

        z_probe = [z.clone().detach().requires_grad_(True) for z in bundle.z0_windows]
        w_dec = adapter.decode_to_state_dict(bundle, z_probe, anchored=True)["readout.weight"]
        F2_tr = feats(tr[1], "live")
        y2_tr = torch.from_numpy(tr[1]["y"]).long()
        loss_p = F.cross_entropy(class_logits(w_dec, F2_tr), y2_tr)
        (gz_an,) = torch.autograd.grad(loss_p, z_probe)
        d_dir = gz_an / gz_an.norm().clamp_min(1e-12)
        eps = 2e-3
        with torch.no_grad():
            wp = adapter.decode_to_state_dict(bundle, [z_probe[0].detach() + eps * d_dir], anchored=True)["readout.weight"]
            wm = adapter.decode_to_state_dict(bundle, [z_probe[0].detach() - eps * d_dir], anchored=True)["readout.weight"]
            lp = float(F.cross_entropy(class_logits(wp, F2_tr), y2_tr).item())
            lm = float(F.cross_entropy(class_logits(wm, F2_tr), y2_tr).item())
        fd = (lp - lm) / (2.0 * eps)
        an = float((gz_an * d_dir).sum().item())
        audit_root0 = {
            "theta_total_params": bundle.total_params,
            "theta_latent_numel": bundle.latent_numel,
            "theta_compression_ratio": round(bundle.total_params / max(bundle.latent_numel, 1), 2),
            "theta_padded_windows": bundle.padded_windows,
            "zero_anchor_max_abs_err": z_anchor_err,
            "real_theta_vjp_fd_rel_err": round(abs(fd - an) / max(abs(an), 1e-8), 6),
        }

    def eval_W(W_m: torch.Tensor, mode: str = "live") -> dict[str, float]:
        accs = []
        with torch.no_grad():
            for s in range(3):
                Fs = feats(dv[s], mode)
                pred = class_logits(W_m, Fs).argmax(dim=-1).numpy()
                accs.append(float(np.mean(pred == dv[s]["y"])))
        return {"s1": accs[0], "s2": accs[1], "s3": accs[2], "mean": float(np.mean(accs))}

    def train_theta_seq(use_kccl: bool) -> tuple[torch.Tensor, list[torch.Tensor], float]:
        z_cur = [torch.nn.Parameter(z.clone().detach()) for z in bundle.z0_windows]
        kccl = KCCLLatentProjector(lam=kccl_lam, rank_per_stage=6)

        if use_kccl:
            # Extract Stage-1 pulled-back Theta latent sensitivity basis via 12 mini-batches!
            g_s1_list = []
            for bi in range(12):
                sl = slice(bi * 5, (bi + 1) * 5)
                w_d = adapter.decode_to_state_dict(bundle, z_cur, anchored=True)["readout.weight"]
                l1 = F.cross_entropy(class_logits(w_d, F1_tr[sl]), y1_tr[sl])
                (gz1,) = torch.autograd.grad(l1, z_cur)
                g_s1_list.append(gz1.detach().clone())
            kccl.add_stage_samples("stage1", {"z0": g_s1_list})

        for si in (1, 2):
            Fs = feats(tr[si], "live")
            ys = torch.from_numpy(tr[si]["y"]).long()
            opt = torch.optim.Adam(z_cur, lr=lr, betas=(0.9, 0.99))
            for _ in range(n_steps_per_stage):
                opt.zero_grad()
                w_d = adapter.decode_to_state_dict(bundle, z_cur, anchored=True)["readout.weight"]
                loss = F.cross_entropy(class_logits(w_d, Fs), ys)
                loss.backward()
                if use_kccl:
                    g_proj, _ = kccl.project("z0", z_cur[0].grad, preserve_norm=True)
                    z_cur[0].grad.copy_(g_proj)
                opt.step()
            if use_kccl and si == 1:
                g_s2_list = []
                for bi in range(12):
                    sl = slice(bi * 5, (bi + 1) * 5)
                    w_d = adapter.decode_to_state_dict(bundle, z_cur, anchored=True)["readout.weight"]
                    l2 = F.cross_entropy(class_logits(w_d, Fs[sl]), ys[sl])
                    (gz2,) = torch.autograd.grad(l2, z_cur)
                    g_s2_list.append(gz2.detach().clone())
                kccl.add_stage_samples("stage2", {"z0": g_s2_list})

        with torch.no_grad():
            W_fin = adapter.decode_to_state_dict(bundle, z_cur, anchored=True)["readout.weight"].detach()
            rf = float((W_fin - W0_det).norm() / W0_det.norm().clamp_min(1e-12))
        return W_fin, [z.detach().clone() for z in z_cur], rf

    res: dict[str, Any] = {}
    res["frozen_stage1"] = {**eval_W(W0_det, "live"), "rel_frob": 0.0}
    W_naive, _, rf_n = train_theta_seq(use_kccl=False)
    res["theta200m_naive"] = {**eval_W(W_naive, "live"), "rel_frob": rf_n}
    W_kccl, z_kccl, rf_k = train_theta_seq(use_kccl=True)
    res["theta200m_triadic_live_kccl"] = {**eval_W(W_kccl, "live"), "rel_frob": rf_k}
    res["theta200m_stale_gate_eval"] = {**eval_W(W_kccl, "stale"), "rel_frob": rf_k}
    res["theta200m_wrong_state_gate"] = {**eval_W(W_kccl, "wrong_state"), "rel_frob": rf_k}

    # Exact dose-matched random Theta-200M latent sham (bounded bisection -> exact rel_frob match!)
    target_dn = float((W_kccl - W0_det).norm().item())
    gr = torch.Generator().manual_seed(890_000 + root_idx * 41)
    u_d = torch.randn(bundle.z0_windows[0].shape, generator=gr)
    u_d = u_d / u_d.norm().clamp_min(1e-12)
    z_step_norm = float((z_kccl[0] - bundle.z0_windows[0]).norm().item())
    lo, hi = 0.0, max(z_step_norm * 2.5, 1.0)
    with torch.no_grad():
        # Ensure hi reaches target_dn
        for _ in range(4):
            w_hi = adapter.decode_to_state_dict(bundle, [bundle.z0_windows[0] + hi * u_d], anchored=True)["readout.weight"]
            if float((w_hi - W0_det).norm().item()) >= target_dn:
                break
            hi *= 2.0
        for _ in range(8):
            mid = 0.5 * (lo + hi)
            w_m = adapter.decode_to_state_dict(bundle, [bundle.z0_windows[0] + mid * u_d], anchored=True)["readout.weight"]
            if float((w_m - W0_det).norm().item()) < target_dn:
                lo = mid
            else:
                hi = mid
        sc = 0.5 * (lo + hi)
        W_sham = adapter.decode_to_state_dict(bundle, [bundle.z0_windows[0] + sc * u_d], anchored=True)["readout.weight"]
        rf_sh = float((W_sham - W0_det).norm() / W0_det.norm().clamp_min(1e-12))
    res["theta200m_dose_matched_sham"] = {**eval_W(W_sham, "live"), "rel_frob": rf_sh}

    return {"root_idx": root_idx, "arms": res, "audit_root0": audit_root0}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-roots", type=int, default=8)
    p.add_argument(
        "--out",
        type=Path,
        default=Path("research/bpd_foundations/triad_cl01/results/track15_real_theta200m_cpu_receipt.json"),
    )
    args = p.parse_args()

    configure_determinism(cpu_threads=2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    adapter = DifferentiableThetaAdapter(device="cpu", offload_encoder_to_cpu=True, verify_hashes=True)
    lape_provider = OfflineLAPEProvider()
    lape_dict, lape_audit = lape_provider.resolve_state_dict(
        {"readout.weight": torch.zeros(16, 64)}, mode="auto", seed=17
    )
    lape_provider.unload_qwen()

    roots = []
    for i in range(args.n_roots):
        rt = run_root_real_theta(i, adapter, lape_dict, lape_audit)
        roots.append(rt)
        a = rt["arms"]
        print(
            f"[root {i+1}/{args.n_roots}] Live+KCCL={100*a['theta200m_triadic_live_kccl']['mean']:5.1f}% "
            f"(S1={100*a['theta200m_triadic_live_kccl']['s1']:4.1f}%) | "
            f"Naive={100*a['theta200m_naive']['mean']:5.1f}% (S1={100*a['theta200m_naive']['s1']:4.1f}%) | "
            f"Stale={100*a['theta200m_stale_gate_eval']['mean']:5.1f}% | "
            f"Sham={100*a['theta200m_dose_matched_sham']['mean']:5.1f}%",
            flush=True,
        )

    arm_names = list(roots[0]["arms"].keys())
    summary = {}
    for arm in arm_names:
        summary[arm] = {
            "s1_ret_pct": round(100.0 * float(np.mean([r["arms"][arm]["s1"] for r in roots])), 2),
            "s2_acc_pct": round(100.0 * float(np.mean([r["arms"][arm]["s2"] for r in roots])), 2),
            "s3_acc_pct": round(100.0 * float(np.mean([r["arms"][arm]["s3"] for r in roots])), 2),
            "mean_all_pct": round(100.0 * float(np.mean([r["arms"][arm]["mean"] for r in roots])), 2),
            "mean_rel_frob": round(float(np.mean([r["arms"][arm]["rel_frob"] for r in roots])), 4),
        }

    def contrast(a: str, b: str) -> dict[str, Any]:
        d = np.array([r["arms"][a]["mean"] - r["arms"][b]["mean"] for r in roots])
        s1d = np.array([r["arms"][a]["s1"] - r["arms"][b]["s1"] for r in roots])
        return {
            "mean_delta_pp": round(100.0 * float(d.mean()), 2),
            "s1_ret_delta_pp": round(100.0 * float(s1d.mean()), 2),
            "roots_positive": int(np.sum(d > 0)),
            "n_roots": len(d),
        }

    receipt = {
        "schema": "BPD-TRIAD-CL-01/real-theta200m-cpu-witness/v1",
        "evidence_tier": "real_frozen_theta200m_fp32_cpu_synthetic_world_development_only",
        "theta_checkpoint_verified_sha256": adapter.checkpoint_audit.get("manifest_sha256"),
        "theta_total_params": int(adapter.total_parameters),
        "n_roots": args.n_roots,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "root0_exact_audit": roots[0]["audit_root0"],
        "arm_summary": summary,
        "paired_contrasts": {
            "kccl_live_vs_naive_theta200m": contrast("theta200m_triadic_live_kccl", "theta200m_naive"),
            "kccl_live_vs_stale_gate": contrast("theta200m_triadic_live_kccl", "theta200m_stale_gate_eval"),
            "kccl_live_vs_wrong_state": contrast("theta200m_triadic_live_kccl", "theta200m_wrong_state_gate"),
            "kccl_live_vs_dose_sham": contrast("theta200m_triadic_live_kccl", "theta200m_dose_matched_sham"),
        },
        "confirmatory_reserved_touched": False,
    }
    args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print("\n=== TRACK 1.5 REAL FROZEN THETA-200M (FP32 CPU) RECEIPT ===")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
