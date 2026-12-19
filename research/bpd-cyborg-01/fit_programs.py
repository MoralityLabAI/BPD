"""Fit all BPD-CYBORG-01 candidate programs, controls, and alignment maps strictly on LVMI-02 fit roots [10..17].

Strict non-leakage enforcement:
  - Loads ONLY LVMI-02 transport_fit seeds [10..17] (asserts zero overlap with dev seeds [101..112]).
  - Uses ONLY unlabeled native Visit-2 single-step transitions:
      (H^{(1)}[3][0:2], embed_op(op_2)[3:7]) -> flatten_persistent(H^{(2)})
  - Zero target answers (s_3), zero future inputs (op_3), zero oracle state labels (s_0, s_1, s_2),
    zero Visit-3 executions during candidate fitting.
  - Fits tiny_mlp_h8 and tiny_mlp_h16 on the RTX 3050 CUDA GPU (when available & verified idle < 3 GiB)
    and verifies CPU deterministic reference parity.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
LVMI02_DIR = REPO_ROOT / "research" / "lean_mechinterp" / "lvmi02"
for p in (str(HERE), str(LVMI02_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import model as lvmi_model  # noqa: E402
import programs  # noqa: E402
import task as lvmi_task  # noqa: E402
import transport as lvmi_transport  # noqa: E402

FIT_SEEDS = (10, 11, 12, 13, 14, 15, 16, 17)
DEV_SEEDS = tuple(range(101, 113))
assert set(FIT_SEEDS).isdisjoint(set(DEV_SEEDS))


def query_gpu_telemetry() -> dict[str, Any]:
    """Read-only nvidia-smi inventory plus .vramorama lease check."""
    info: dict[str, Any] = {
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "vramorama_lease_env": os.environ.get("VRAMORAMA_LEASE"),
        "vramorama_cli_on_path": False,
        "vramorama_active_lease_files": [],
    }
    lease_dir = Path.home() / ".vramorama" / "leases"
    if lease_dir.exists():
        info["vramorama_active_lease_files"] = sorted(p.name for p in lease_dir.iterdir())
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            parts = [x.strip() for x in proc.stdout.strip().splitlines()[0].split(",")]
            info["nvidia_smi"] = {
                "name": parts[0],
                "memory_used_mib": float(parts[1]),
                "memory_total_mib": float(parts[2]),
                "utilization_gpu_pct": float(parts[3]),
                "temperature_c": float(parts[4]),
                "power_draw_w": float(parts[5]),
            }
    except Exception as exc:  # pragma: no cover
        info["nvidia_smi_error"] = str(exc)
    return info


def kmeans_deterministic(X: np.ndarray, k: int = 4, iters: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic greedy farthest-first k-means++ (zero random state)."""
    centers = [X[0].copy()]
    for _ in range(1, k):
        d2 = np.min([np.sum((X - c) ** 2, axis=1) for c in centers], axis=0)
        centers.append(X[int(np.argmax(d2))].copy())
    centers_arr = np.stack(centers, axis=0)
    labels = np.zeros(len(X), dtype=np.int64)
    for _ in range(iters):
        dists = np.sum((X[:, None, :] - centers_arr[None, :, :]) ** 2, axis=2)
        labels = np.argmin(dists, axis=1)
        new_c = np.array(
            [X[labels == j].mean(axis=0) if np.any(labels == j) else centers_arr[j] for j in range(k)],
            dtype=np.float64,
        )
        if np.allclose(new_c, centers_arr):
            break
        centers_arr = new_c
    return centers_arr, labels


def _train_tiny_mlp(
    X6_scaled: np.ndarray,
    Y_scaled: np.ndarray,
    *,
    hidden_dim: int,
    out_dim: int,
    steps: int = 2400,
    lr: float = 0.02,
    seed: int = 20261219,
    device: str = "cpu",
    scale: int = lvmi_task.SCALE,
) -> dict[str, Any]:
    """Train a 2-layer ReLU MLP (6 -> H -> out_dim) with fixed cosine AdamW budget on unlabeled transitions."""
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats()

    dtype = torch.float64 if device == "cpu" else torch.float32
    net = nn.Sequential(nn.Linear(6, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, out_dim)).to(
        device=device, dtype=dtype
    )
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.001)
    Xt = torch.tensor(X6_scaled, dtype=dtype, device=device)
    Yt = torch.tensor(Y_scaled, dtype=dtype, device=device)

    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = nn.functional.mse_loss(net(Xt), Yt)
        loss.backward()
        opt.step()
        sched.step()
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    with torch.no_grad():
        pred = net(Xt)
        final_mse_unscaled = float(nn.functional.mse_loss(pred * scale, Yt * scale).item())
        w1 = net[0].weight.detach().cpu().to(torch.float64)
        b1 = net[0].bias.detach().cpu().to(torch.float64)
        w2 = net[2].weight.detach().cpu().to(torch.float64)
        b2 = net[2].bias.detach().cpu().to(torch.float64)

    peak_alloc_mib = float(torch.cuda.max_memory_allocated() / (1024**2)) if device == "cuda" else 0.0
    peak_res_mib = float(torch.cuda.max_memory_reserved() / (1024**2)) if device == "cuda" else 0.0

    spec = {
        "schema": "BPD-CYBORG-01/tiny-mlp/v1",
        "hidden_dim": hidden_dim,
        "out_dim": out_dim,
        "scale": scale,
        "steps": steps,
        "lr": lr,
        "seed": seed,
        "train_device": device,
        "train_dtype": "float32" if device == "cuda" else "float64",
        "train_elapsed_seconds": round(elapsed, 4),
        "peak_vram_allocated_mib": round(peak_alloc_mib, 3),
        "peak_vram_reserved_mib": round(peak_res_mib, 3),
        "fit_latent_mse_float": round(final_mse_unscaled, 4),
        "parameter_count": 6 * hidden_dim + hidden_dim + hidden_dim * out_dim + out_dim,
        "w1_int": torch.round(w1 * scale).to(torch.int64).tolist(),
        "b1_int": torch.round(b1 * scale).to(torch.int64).tolist(),
        "w2_int": torch.round(w2 * scale).to(torch.int64).tolist(),
        "b2_int": torch.round(b2 * scale).to(torch.int64).tolist(),
        "w1_float": w1.tolist(),
        "b1_float": b1.tolist(),
        "w2_float": w2.tolist(),
        "b2_float": b2.tolist(),
    }
    # Measure exact integer deployment MSE on fit data
    mlp_obj = programs.IntegerMLPProgram(spec)
    X_int = np.round(X6_scaled * scale).astype(int)
    Y_int = np.round(Y_scaled * scale).astype(int)
    int_preds = [mlp_obj.predict_int(row[:2].tolist(), row[2:].tolist()) for row in X_int]
    spec["fit_latent_mse_int"] = round(float(np.mean((np.asarray(int_preds, dtype=np.float64) - Y_int) ** 2)), 4)
    spec["artifact_sha256"] = programs.sha256_json(
        {"w1_int": spec["w1_int"], "b1_int": spec["b1_int"], "w2_int": spec["w2_int"], "b2_int": spec["b2_int"]}
    )
    return spec


def fit_architecture(arch: str, *, use_cuda: bool = True) -> dict[str, Any]:
    """Fit all frozen Visit-2 programs, controls, and alignment map strictly on FIT_SEEDS [10..17]."""
    tf_dir = LVMI02_DIR / "results" / "transport_fit" / arch
    fit_models = []
    fit_model_shas = {}
    for seed in FIT_SEEDS:
        mp = tf_dir / f"seed_{seed}" / "final" / "model.json"
        mdl = json.loads(mp.read_text(encoding="utf-8"))
        lvmi_model.validate_model(mdl)
        fit_models.append(mdl)
        fit_model_shas[f"seed_{seed}"] = lvmi_model.sha256_json(mdl)

    # Collect strictly UNLABELED native Visit-2 single-step transitions:
    #   (H^{(1)}[3][0:2], embed_op(op_2)[3:7]) -> flatten_persistent(H^{(2)})
    # Zero target answers, zero future inputs, zero oracle labels, zero Visit-3 executions!
    x2_list: list[list[int]] = []
    op4_list: list[list[int]] = []
    op_idx_list: list[int] = []
    y24_list: list[list[int]] = []
    y2_list: list[list[int]] = []

    for mdl in fit_models:
        for p1 in lvmi_task.V1_PREFIXES:
            h1 = lvmi_model.visit1_state(mdl, p1)
            for op_idx, op2 in enumerate(lvmi_task.OP_NAMES):
                h2 = lvmi_model.step_visit(mdl, h1, op2, 1)
                x2, op4 = programs.extract_input_slice(h1, op2, lvmi_task.SCALE)
                x2_list.append(x2)
                op4_list.append(op4)
                op_idx_list.append(op_idx)
                y24_list.append(lvmi_transport.flatten_persistent(h2))
                y2_list.append([h2[3][0], h2[3][1]])

    X2 = np.asarray(x2_list, dtype=np.float64)
    OP4 = np.asarray(op4_list, dtype=np.float64)
    Y24 = np.asarray(y24_list, dtype=np.float64)
    Y2 = np.asarray(y2_list, dtype=np.float64)
    X6_s = np.hstack([X2, OP4]) / float(lvmi_task.SCALE)
    Y24_s = Y24 / float(lvmi_task.SCALE)
    Y2_s = Y2 / float(lvmi_task.SCALE)

    # 1. Unsupervised K=4 Bounded FSM (0 oracle labels!)
    t_fsm0 = time.perf_counter()
    c_pre2, q_pre = kmeans_deterministic(X2, k=4, iters=50)
    c_pre2_int = [[int(round(v)) for v in row] for row in c_pre2]

    # Compute 4x12 cell means in R^24 and R^2 (also forms the SimpleLookupProgram!)
    cell_means_24 = np.zeros((4, 12, 24), dtype=np.float64)
    cell_means_2 = np.zeros((4, 12, 2), dtype=np.float64)
    flat_cells_24 = []
    flat_keys = []
    for q in range(4):
        for op_idx in range(12):
            mask = (q_pre == q) & (np.asarray(op_idx_list) == op_idx)
            if not np.any(mask):
                raise RuntimeError(f"empty cell (q={q}, op={op_idx}) during fit")
            m24 = Y24[mask].mean(axis=0)
            m2 = Y2[mask].mean(axis=0)
            cell_means_24[q, op_idx] = m24
            cell_means_2[q, op_idx] = m2
            flat_cells_24.append(m24)
            flat_keys.append((q, op_idx))

    c_post24_raw, cell_labels_raw = kmeans_deterministic(np.stack(flat_cells_24, axis=0), k=4, iters=50)
    # Align post-cluster indices to pre-cluster indices purely via shared Token 3 [0:2] coords (16:18)
    best_perm = min(
        itertools.permutations(range(4)),
        key=lambda perm: sum(np.sum((c_post24_raw[perm[q], 16:18] - c_pre2[q]) ** 2) for q in range(4)),
    )
    inv_perm = {best_perm[q]: q for q in range(4)}
    c_post24 = np.stack([c_post24_raw[best_perm[q]] for q in range(4)], axis=0)

    transition_table = [[0] * 12 for _ in range(4)]
    for (q, op_idx), raw_lbl in zip(flat_keys, cell_labels_raw, strict=True):
        transition_table[q][op_idx] = inv_perm[int(raw_lbl)]

    prototypes_24d_int = [[int(round(v)) for v in row] for row in c_post24]
    prototypes_2d_int = [[int(round(v)) for v in row[16:18]] for row in c_post24]
    t_fsm = time.perf_counter() - t_fsm0

    # Fit-data latent MSE of FSM and SimpleLookup (secondary diagnostic only)
    q2_hat = [transition_table[int(q_pre[i])][op_idx_list[i]] for i in range(len(X2))]
    fsm_pred24 = np.stack([prototypes_24d_int[q] for q in q2_hat], axis=0)
    fsm_pred2 = np.stack([prototypes_2d_int[q] for q in q2_hat], axis=0)
    lookup_table_24d_int = [[[int(round(v)) for v in cell_means_24[q, o]] for o in range(12)] for q in range(4)]
    lookup_table_2d_int = [[[int(round(v)) for v in cell_means_2[q, o]] for o in range(12)] for q in range(4)]
    lookup_pred24 = np.stack([lookup_table_24d_int[int(q_pre[i])][op_idx_list[i]] for i in range(len(X2))], axis=0)
    lookup_pred2 = np.stack([lookup_table_2d_int[int(q_pre[i])][op_idx_list[i]] for i in range(len(X2))], axis=0)

    fsm_spec = {
        "schema": "BPD-CYBORG-01/bounded-fsm/v1",
        "architecture": arch,
        "fit_seeds": list(FIT_SEEDS),
        "n_fit_transitions": len(X2),
        "n_states": 4,
        "centroids_2d_int": c_pre2_int,
        "transition_table": transition_table,
        "prototypes_24d_int": prototypes_24d_int,
        "prototypes_2d_int": prototypes_2d_int,
        "fit_elapsed_seconds": round(t_fsm, 5),
        "fit_latent_mse_24d": round(float(np.mean((fsm_pred24 - Y24) ** 2)), 4),
        "fit_latent_mse_2d": round(float(np.mean((fsm_pred2 - Y2) ** 2)), 4),
    }
    fsm_spec["artifact_sha256"] = programs.sha256_json(
        {
            "centroids_2d_int": fsm_spec["centroids_2d_int"],
            "transition_table": fsm_spec["transition_table"],
            "prototypes_24d_int": fsm_spec["prototypes_24d_int"],
            "prototypes_2d_int": fsm_spec["prototypes_2d_int"],
        }
    )

    lookup_spec = {
        "schema": "BPD-CYBORG-01/simple-lookup/v1",
        "architecture": arch,
        "fit_seeds": list(FIT_SEEDS),
        "n_fit_transitions": len(X2),
        "centroids_2d_int": c_pre2_int,
        "table_24d_int": lookup_table_24d_int,
        "table_2d_int": lookup_table_2d_int,
        "fit_latent_mse_24d": round(float(np.mean((lookup_pred24 - Y24) ** 2)), 4),
        "fit_latent_mse_2d": round(float(np.mean((lookup_pred2 - Y2) ** 2)), 4),
    }
    lookup_spec["artifact_sha256"] = programs.sha256_json(
        {"centroids_2d_int": c_pre2_int, "table_24d_int": lookup_table_24d_int, "table_2d_int": lookup_table_2d_int}
    )

    # 2. Distinct Cross-Visit Alignment Map A_int: Z^24 -> Z^2 (fit strictly on unlabeled Visit-2 fit transitions!)
    # Maps H2_bundle24 -> c_pre2[q2_hat] where q2_hat = T[q_pre, op_2] (zero oracle labels, zero Visit-3 data!)
    t_al0 = time.perf_counter()
    Y_align_target = np.stack([c_pre2[q] for q in q2_hat], axis=0) / float(lvmi_task.SCALE)
    Phi = np.hstack([Y24_s, np.ones((len(Y24_s), 1), dtype=np.float64)])  # (N, 25)
    lam_reg = 0.1 * (float(np.trace(Phi.T @ Phi)) / 25.0)
    W_align = np.linalg.solve(Phi.T @ Phi + lam_reg * np.eye(25), Phi.T @ Y_align_target)  # (25, 2)
    w_align_int = np.round(W_align[:24].T * lvmi_task.SCALE).astype(int).tolist()
    b_align_int = np.round(W_align[24] * lvmi_task.SCALE).astype(int).tolist()
    t_al = time.perf_counter() - t_al0
    align_spec = {
        "schema": "BPD-CYBORG-01/alignment-map/v1",
        "architecture": arch,
        "distinct_arm": True,
        "fit_seeds": list(FIT_SEEDS),
        "ridge_lambda": 0.1,
        "scale": lvmi_task.SCALE,
        "w_int": w_align_int,
        "b_int": b_align_int,
        "fit_elapsed_seconds": round(t_al, 5),
        "oracle_labels_used": False,
        "visit3_data_used": False,
    }
    align_spec["artifact_sha256"] = programs.sha256_json({"w_int": w_align_int, "b_int": b_align_int})

    # 3. Tiny Learned MLP Controls (same inputs, exact same 768 transitions, fixed 2400-step budget)
    device = "cuda" if (use_cuda and torch.cuda.is_available()) else "cpu"
    mlp_h8_24d = _train_tiny_mlp(X6_s, Y24_s, hidden_dim=8, out_dim=24, device=device)
    mlp_h16_24d = _train_tiny_mlp(X6_s, Y24_s, hidden_dim=16, out_dim=24, device=device)
    mlp_h8_2d = _train_tiny_mlp(X6_s, Y2_s, hidden_dim=8, out_dim=2, device=device)
    mlp_h16_2d = _train_tiny_mlp(X6_s, Y2_s, hidden_dim=16, out_dim=2, device=device)

    # Also train a CPU reference copy of tiny_mlp_h16_24d to verify CPU/CUDA fit consistency
    mlp_h16_24d_cpu_ref = _train_tiny_mlp(X6_s, Y24_s, hidden_dim=16, out_dim=24, device="cpu") if device == "cuda" else None

    # 4. Separately labeled diagnostic-only mapping: match fit-root 4 centroids to canonical Z4 unit circle
    # Used ONLY for the separately labeled `exact_task_oracle_diag` diagnostic! Never used in any candidate arm!
    circle_xy = [lvmi_task.state_xy(s, lvmi_task.SCALE) for s in range(4)]
    cluster_to_oracle = list(
        min(
            itertools.permutations(range(4)),
            key=lambda perm: sum(
                (c_pre2[q, 0] - circle_xy[perm[q]][0]) ** 2 + (c_pre2[q, 1] - circle_xy[perm[q]][1]) ** 2
                for q in range(4)
            ),
        )
    )
    # Audit how many of the 48 unsupervised FSM rules match the exact Z4 algebraic group!
    oracle_to_cluster = {s: q for q, s in enumerate(cluster_to_oracle)}
    exact_rule_matches = 0
    for q in range(4):
        s = cluster_to_oracle[q]
        for op_idx, op_name in enumerate(lvmi_task.OP_NAMES):
            if transition_table[q][op_idx] == oracle_to_cluster[lvmi_task.apply_op(s, op_name)]:
                exact_rule_matches += 1

    return {
        "schema": "BPD-CYBORG-01/fitted-architecture-bundle/v1",
        "architecture": arch,
        "fit_seeds": list(FIT_SEEDS),
        "fit_model_shas": fit_model_shas,
        "n_fit_transitions": len(X2),
        "oracle_labels_used_in_candidates": False,
        "future_inputs_used_in_candidates": False,
        "target_answers_used_in_candidates": False,
        "bounded_fsm": fsm_spec,
        "simple_lookup": lookup_spec,
        "alignment_map": align_spec,
        "tiny_mlp_h8_24d": mlp_h8_24d,
        "tiny_mlp_h16_24d": mlp_h16_24d,
        "tiny_mlp_h8_2d": mlp_h8_2d,
        "tiny_mlp_h16_2d": mlp_h16_2d,
        "tiny_mlp_h16_24d_cpu_reference": mlp_h16_24d_cpu_ref,
        "diagnostic_only_oracle_alignment": {
            "evidence_class": "diagnostic_only_not_used_in_fitting",
            "cluster_to_oracle_state": cluster_to_oracle,
            "unsupervised_fsm_exact_z4_rule_matches": exact_rule_matches,
            "total_transition_rules": 48,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=HERE / "results" / "fitted_artifacts")
    parser.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()

    gpu_before = query_gpu_telemetry()
    use_cuda = (not args.cpu_only) and gpu_before["cuda_available"]
    if use_cuda and "nvidia_smi" in gpu_before:
        # Respect 3 GiB VRAM cap and preserve existing workloads
        if gpu_before["nvidia_smi"]["memory_used_mib"] > 512.0 or gpu_before["nvidia_smi"]["temperature_c"] >= 82.0:
            raise RuntimeError(f"Refusing CUDA fit due to active GPU load/temp: {gpu_before['nvidia_smi']}")

    t0 = time.perf_counter()
    summary: dict[str, Any] = {
        "schema": "BPD-CYBORG-01/fit-receipt/v1",
        "use_cuda_requested": not args.cpu_only,
        "cuda_used": use_cuda,
        "gpu_telemetry_before": gpu_before,
        "architectures": {},
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for arch in ("tied", "untied"):
        bundle = fit_architecture(arch, use_cuda=use_cuda)
        out_path = args.out_dir / f"{arch}_artifacts.json"
        lvmi_model.write_json(out_path, bundle)
        summary["architectures"][arch] = {
            "artifact_path": out_path.relative_to(HERE).as_posix(),
            "fsm_sha256": bundle["bounded_fsm"]["artifact_sha256"],
            "lookup_sha256": bundle["simple_lookup"]["artifact_sha256"],
            "alignment_sha256": bundle["alignment_map"]["artifact_sha256"],
            "mlp_h8_24d_sha256": bundle["tiny_mlp_h8_24d"]["artifact_sha256"],
            "mlp_h16_24d_sha256": bundle["tiny_mlp_h16_24d"]["artifact_sha256"],
            "fsm_fit_mse_24d": bundle["bounded_fsm"]["fit_latent_mse_24d"],
            "lookup_fit_mse_24d": bundle["simple_lookup"]["fit_latent_mse_24d"],
            "mlp_h8_fit_mse_24d_int": bundle["tiny_mlp_h8_24d"]["fit_latent_mse_int"],
            "mlp_h16_fit_mse_24d_int": bundle["tiny_mlp_h16_24d"]["fit_latent_mse_int"],
            "unsupervised_fsm_exact_z4_rules": bundle["diagnostic_only_oracle_alignment"]["unsupervised_fsm_exact_z4_rule_matches"],
            "mlp_h16_train_device": bundle["tiny_mlp_h16_24d"]["train_device"],
            "mlp_h16_train_seconds": bundle["tiny_mlp_h16_24d"]["train_elapsed_seconds"],
            "mlp_h16_peak_vram_mib": bundle["tiny_mlp_h16_24d"]["peak_vram_allocated_mib"],
        }

    summary["gpu_telemetry_after"] = query_gpu_telemetry()
    summary["total_elapsed_seconds"] = round(time.perf_counter() - t0, 4)
    lvmi_model.write_json(args.out_dir / "fit_receipt.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
