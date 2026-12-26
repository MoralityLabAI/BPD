"""End-to-end BAE-01 experimental pipeline for frozen BF16 Basil-1B (P2 R5^4 C7).

Enforces strict separation of:
- splits (`qual`, `train`, `cal`, `dev`, `sealed_confirm`) with zero oracle label leakage;
- iteration axes (diffusion step `d` vs recurrent visit `r`);
- matched serialized code bytes across all compared arms;
- epistemic tiers (Tier I deterministic bounds vs Tier II split-conformal bounds vs Tier III empirical metrics).
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch

from .basil_bf16 import (
    FrozenBasilBF16Harness,
    StepCapture,
    _make_deterministic_seed,
    compute_exact_readout_distortion,
)
from .representations import (
    CoreBAE,
    LinearSubspaceCompressor,
    StorageAccounting,
    TopKSAE,
    assert_matched_code_bytes,
    calibrate_split_conformal,
    evaluate_conformal_envelope,
    fit_core_bae,
    fit_pca,
    fit_topk_sae,
    make_haar_random_control,
    make_random_sparse_control,
)
from .stage1_geometry import compute_stage1_geometry_report, run_stage1_fork_and_amplification_probes
from .stats_eval import evaluate_readonly_behavioral_probes, holm_bonferroni, paired_difference_stats
from .tasks import TaskItem, grade_item


def _gpu_peak_vram_mib() -> int:
    if torch.cuda.is_available():
        return int(round(torch.cuda.max_memory_allocated() / (1024**2)))
    return 0


def _rss_gb() -> float:
    return round(psutil.Process(os.getpid()).memory_info().rss / (1024**3), 4)


@dataclass
class SplitCollection:
    split_name: str
    items: list[TaskItem]
    diffusion_steps: int
    capture_steps: tuple[int, ...]
    # Shapes: (N_items, N_cap, B_sz, D) or (N_items, N_cap, 4, B_sz, D)
    prelude_h: torch.Tensor
    core_visits: torch.Tensor
    coda_h: torch.Tensor
    # Per-item metadata & clean replay artifacts
    clean_grades: list[dict[str, Any]]
    decoded_texts: list[str]
    active_lens: list[int]               # number of answer-active tokens in [4..16]
    captures_per_item: list[list[StepCapture]]
    block_indices: list[int]
    clean_top1_margin: torch.Tensor      # (N_items, N_cap, B_sz)
    clean_entropy: torch.Tensor          # (N_items, N_cap, B_sz)
    elapsed_s: float


def run_qual_benchmark(
    harness: FrozenBasilBF16Harness,
    qual_items: list[TaskItem],
    candidate_steps: tuple[int, ...] = (16, 32),
) -> dict[str, Any]:
    """Qualify Basil-1B BF16 accuracy & speed on `qual` split before touching train/cal/dev/sealed."""
    results: dict[str, Any] = {}
    for d_steps in candidate_steps:
        t0 = time.perf_counter()
        by_dom: dict[str, list[bool]] = defaultdict(list)
        parse_by_dom: dict[str, list[bool]] = defaultdict(list)
        ans_lens: list[int] = []
        samples: list[dict[str, Any]] = []
        for it in qual_items:
            dec = harness.decode_single_block_deterministic(
                it.prompt, item_id=it.item_id, diffusion_steps=d_steps, think=False, capture_steps=()
            )
            g = grade_item(it, dec["decoded_text"])
            by_dom[it.domain].append(bool(g["correct"]))
            parse_by_dom[it.domain].append(bool(g["parseable"]))
            ans_lens.append(len(dec["trimmed_token_ids"]))
            if len(samples) < 6:
                samples.append({
                    "item_id": it.item_id,
                    "domain": it.domain,
                    "expected": it.expected,
                    "parsed": g["parsed"],
                    "correct": g["correct"],
                    "decoded_preview": dec["decoded_text"][:80],
                })
        dt = time.perf_counter() - t0
        all_corr = [c for vals in by_dom.values() for c in vals]
        results[f"steps_{d_steps}"] = {
            "diffusion_steps": d_steps,
            "elapsed_s": round(dt, 3),
            "ms_per_item": round(1000.0 * dt / max(len(qual_items), 1), 1),
            "overall_accuracy": round(float(np.mean(all_corr)), 4),
            "accuracy_by_domain": {dom: round(float(np.mean(v)), 4) for dom, v in sorted(by_dom.items())},
            "parseable_by_domain": {dom: round(float(np.mean(v)), 4) for dom, v in sorted(parse_by_dom.items())},
            "mean_trimmed_answer_tokens": round(float(np.mean(ans_lens)), 2),
            "max_trimmed_answer_tokens": int(max(ans_lens)) if ans_lens else 0,
            "samples": samples,
        }
    return results


def collect_split_trajectories(
    harness: FrozenBasilBF16Harness,
    items: list[TaskItem],
    *,
    split_name: str,
    diffusion_steps: int = 16,
    capture_steps: tuple[int, ...] = (0, 5, 10, 15),
) -> SplitCollection:
    """Collect read-only BF16 activations & clean independent-oracle grades on a split."""
    t0 = time.perf_counter()
    n_items = len(items)
    n_cap = len(capture_steps)
    B_sz = harness.block_size
    D = harness.dim

    prelude_all = torch.empty((n_items, n_cap, B_sz, D), dtype=torch.bfloat16)
    core_all = torch.empty((n_items, n_cap, 4, B_sz, D), dtype=torch.bfloat16)
    coda_all = torch.empty((n_items, n_cap, B_sz, D), dtype=torch.bfloat16)
    margin_all = torch.empty((n_items, n_cap, B_sz), dtype=torch.float32)
    ent_all = torch.empty((n_items, n_cap, B_sz), dtype=torch.float32)

    clean_grades: list[dict[str, Any]] = []
    decoded_texts: list[str] = []
    active_lens: list[int] = []
    captures_per_item: list[list[StepCapture]] = []
    block_indices: list[int] = []

    for i, it in enumerate(items):
        dec = harness.decode_single_block_deterministic(
            it.prompt,
            item_id=it.item_id,
            diffusion_steps=diffusion_steps,
            think=False,
            capture_steps=capture_steps,
        )
        g = grade_item(it, dec["decoded_text"])
        clean_grades.append(g)
        decoded_texts.append(dec["decoded_text"])
        # Active answer span: cover entire generated answer + stop token, bounded in [6, 12]
        a_len = min(max(len(dec["trimmed_token_ids"]) + 2, 6), 12)
        active_lens.append(a_len)
        block_indices.append(int(dec["block_index"]))

        caps: list[StepCapture] = dec["captures"]
        assert len(caps) == n_cap
        # Drop full-vocab logits on non-evaluated steps? Keep on CPU only during replay, or keep bf16?
        # 144 items * 4 steps * 32 * 65536 * 2B = 2.4 GB — too large to hoard for train!
        # For `train`, discard logits after extracting margin/entropy; keep logits ONLY for cal/dev/sealed
        # (or recompute on the fly if needed; cal=72 items is 1.2 GB -> better to store topk/recompute!).
        # Actually: recomputing clean logits from `cap.final_norm_h @ W_out^T` on GPU takes 0.1 ms per block!
        # That saves > 5 GB of host RAM with BIT-EXACT BF16 logits!!
        stripped_caps: list[StepCapture] = []
        for s_idx, cap in enumerate(caps):
            prelude_all[i, s_idx] = cap.prelude_h
            core_all[i, s_idx] = cap.core_visits
            coda_all[i, s_idx] = cap.coda_h
            margin_all[i, s_idx] = cap.top1_margin
            ent_all[i, s_idx] = cap.entropy
            stripped_caps.append(
                StepCapture(
                    diffusion_step=cap.diffusion_step,
                    sigma=cap.sigma,
                    alpha_t=cap.alpha_t,
                    xt_tokens=cap.xt_tokens,
                    prelude_h=cap.prelude_h,
                    core_visits=cap.core_visits,
                    coda_h=cap.coda_h,
                    final_norm_h=cap.final_norm_h,
                    logits=torch.empty(0, dtype=torch.bfloat16),  # recomputed bit-exact from final_norm_h!
                    s0_noise=cap.s0_noise,
                    loophole_in=cap.loophole_in,
                    top1_tokens=cap.top1_tokens,
                    top1_margin=cap.top1_margin,
                    entropy=cap.entropy,
                )
            )
        captures_per_item.append(stripped_caps)
        # Drop KV cache reference immediately so GPU/host RAM stays minimal
        del dec["cache"]

    return SplitCollection(
        split_name=split_name,
        items=items,
        diffusion_steps=diffusion_steps,
        capture_steps=capture_steps,
        prelude_h=prelude_all,
        core_visits=core_all,
        coda_h=coda_all,
        clean_grades=clean_grades,
        decoded_texts=decoded_texts,
        active_lens=active_lens,
        captures_per_item=captures_per_item,
        block_indices=block_indices,
        clean_top1_margin=margin_all,
        clean_entropy=ent_all,
        elapsed_s=round(time.perf_counter() - t0, 3),
    )


def extract_active_tensors(
    col: SplitCollection,
    *,
    active_window: int = 8,
) -> dict[str, Any]:
    """Extract active-token tensors (positions 0..active_window-1) with explicit (item, root, domain, d) metadata."""
    N, S, _, B_sz, D = col.core_visits.shape
    W = min(active_window, B_sz)
    pre = col.prelude_h[:, :, :W, :].reshape(N * S * W, D)
    # core: (N, S, 4, W, D) -> permute to (N, S, W, 4, D) -> (N*S*W, 4, D)
    core = col.core_visits[:, :, :, :W, :].permute(0, 1, 3, 2, 4).reshape(N * S * W, 4, D)
    coda = col.coda_h[:, :, :W, :].reshape(N * S * W, D)
    # Grid for 2-way diffusion-vs-visit variance decomposition: (N*W, S, 4, D)
    core_grid = col.core_visits[:, :, :, :W, :].permute(0, 3, 1, 2, 4).reshape(N * W, S, 4, D)

    item_idx = np.repeat(np.arange(N), S * W)
    diff_steps = np.tile(np.repeat(np.array(col.capture_steps, dtype=np.int64), W), N)
    pos_idx = np.tile(np.arange(W, dtype=np.int64), N * S)
    margins = col.clean_top1_margin[:, :, :W].reshape(N * S * W).numpy()
    entropies = col.clean_entropy[:, :, :W].reshape(N * S * W).numpy()
    oracle_corr = np.repeat(np.array([1 if g["correct"] else 0 for g in col.clean_grades], dtype=np.int64), S * W)
    return {
        "prelude": pre,
        "core": core,
        "coda": coda,
        "core_grid": core_grid,
        "item_idx": item_idx,
        "diff_steps": diff_steps,
        "pos_idx": pos_idx,
        "margins": margins,
        "entropies": entropies,
        "oracle_corr": oracle_corr,
    }


def _recompute_clean_logits(harness: FrozenBasilBF16Harness, cap: StepCapture) -> torch.Tensor:
    with torch.no_grad(), harness._autocast_ctx():
        fn_dev = cap.final_norm_h.unsqueeze(0).to(device=harness.device, dtype=torch.bfloat16)
        return harness.model.output(fn_dev)[0].float().cpu()


def fit_budget_suite(
    train_act: dict[str, Any],
    *,
    k_per_visit: int,
    dict_size: int,
    sens_basis_core: torch.Tensor,
    sae_steps: int = 1200,
    bae_steps: int = 900,
    device: str | torch.device = "cuda",
    seed: int = 20261224,
) -> dict[str, Any]:
    """Fit all matched-storage arms strictly on `train` activations (zero oracle labels)."""
    single_bytes = 4 * k_per_visit
    traj_bytes = 4 * single_bytes
    single_code_dim = single_bytes // 2   # 2 * k_per_visit BF16 scalars
    traj_code_dim = traj_bytes // 2       # 8 * k_per_visit BF16 scalars

    X_pre = train_act["prelude"]
    X_core = train_act["core"]   # (N, 4, D)
    X_coda = train_act["coda"]

    models: dict[str, Any] = {}
    accounts: dict[str, StorageAccounting] = {}
    fit_logs: dict[str, dict[str, Any]] = {}

    # --- Prelude arms (single state, exact `single_bytes` B/token) ---
    m_pre_sae, log_pre_sae = fit_topk_sae(
        X_pre, dict_size=dict_size, k=k_per_visit, steps=sae_steps, seed=seed + 1, device=device
    )
    models["prelude_sae"] = m_pre_sae
    accounts["prelude_sae"] = m_pre_sae.storage_accounting("prelude_sae", n_visits=1)
    fit_logs["prelude_sae"] = log_pre_sae

    m_pre_pca, log_pre_pca = fit_pca(X_pre, single_code_dim, arm_name="prelude_pca", mode="single")
    models["prelude_pca"] = m_pre_pca
    accounts["prelude_pca"] = m_pre_pca.storage_accounting()
    fit_logs["prelude_pca"] = log_pre_pca

    m_pre_rnd = make_haar_random_control(X_pre, single_code_dim, arm_name="prelude_rnd_haar", mode="single", seed=seed + 2)
    models["prelude_rnd_haar"] = m_pre_rnd
    accounts["prelude_rnd_haar"] = m_pre_rnd.storage_accounting()
    fit_logs["prelude_rnd_haar"] = {"train_time_s": 0.0}

    assert_matched_code_bytes(
        [accounts["prelude_sae"], accounts["prelude_pca"], accounts["prelude_rnd_haar"]], single_bytes
    )

    # --- Coda arms (single state, exact `single_bytes` B/token) ---
    m_coda_sae, log_coda_sae = fit_topk_sae(
        X_coda, dict_size=dict_size, k=k_per_visit, steps=sae_steps, seed=seed + 3, device=device
    )
    models["coda_sae"] = m_coda_sae
    accounts["coda_sae"] = m_coda_sae.storage_accounting("coda_sae", n_visits=1)
    fit_logs["coda_sae"] = log_coda_sae

    m_coda_pca, log_coda_pca = fit_pca(X_coda, single_code_dim, arm_name="coda_pca", mode="single")
    models["coda_pca"] = m_coda_pca
    accounts["coda_pca"] = m_coda_pca.storage_accounting()
    fit_logs["coda_pca"] = log_coda_pca

    m_coda_rnd = make_haar_random_control(X_coda, single_code_dim, arm_name="coda_rnd_haar", mode="single", seed=seed + 4)
    models["coda_rnd_haar"] = m_coda_rnd
    accounts["coda_rnd_haar"] = m_coda_rnd.storage_accounting()
    fit_logs["coda_rnd_haar"] = {"train_time_s": 0.0}

    assert_matched_code_bytes(
        [accounts["coda_sae"], accounts["coda_pca"], accounts["coda_rnd_haar"]], single_bytes
    )

    # --- Core arms (4-visit recurrent trajectory, exact `traj_bytes` B/trajectory) ---
    m_core_bae, log_core_bae = fit_core_bae(
        X_core, code_dim=traj_code_dim, sens_basis=sens_basis_core, steps=bae_steps, seed=seed + 10, device=device
    )
    models["core_bae"] = m_core_bae
    accounts["core_bae"] = m_core_bae.storage_accounting("core_bae")
    fit_logs["core_bae"] = log_core_bae

    # Ablation: Core BAE without frozen observability Gramian (pure visit-balanced trajectory + tail hinge)
    m_core_bae_nog, log_core_bae_nog = fit_core_bae(
        X_core, code_dim=traj_code_dim, sens_basis=None, sens_weight=0.0, steps=bae_steps, seed=seed + 11, device=device
    )
    models["core_bae_nogramian"] = m_core_bae_nog
    accounts["core_bae_nogramian"] = m_core_bae_nog.storage_accounting("core_bae_nogramian")
    fit_logs["core_bae_nogramian"] = log_core_bae_nog

    # Ordinary Per-Visit TopK SAE (sparsity hypothesis applied identically per visit r=0..3)
    m_core_sae, log_core_sae = fit_topk_sae(
        X_core, dict_size=dict_size, k=k_per_visit, steps=sae_steps, seed=seed + 12, device=device
    )
    models["core_sae_per_visit"] = m_core_sae
    accounts["core_sae_per_visit"] = m_core_sae.storage_accounting("core_sae_per_visit", n_visits=4)
    fit_logs["core_sae_per_visit"] = log_core_sae

    # Per-Visit PCA
    m_core_pca_pv, log_core_pca_pv = fit_pca(X_core, traj_code_dim, arm_name="core_pca_per_visit", mode="per_visit")
    models["core_pca_per_visit"] = m_core_pca_pv
    accounts["core_pca_per_visit"] = m_core_pca_pv.storage_accounting()
    fit_logs["core_pca_per_visit"] = log_core_pca_pv

    # Joint-Trajectory PCA
    m_core_pca_tr, log_core_pca_tr = fit_pca(X_core, traj_code_dim, arm_name="core_pca_traj", mode="trajectory")
    models["core_pca_traj"] = m_core_pca_tr
    accounts["core_pca_traj"] = m_core_pca_tr.storage_accounting()
    fit_logs["core_pca_traj"] = log_core_pca_tr

    # Equal-Capacity Random Controls (Haar orthogonal trajectory + Random-Dictionary TopK sparse)
    m_core_rnd_d = make_haar_random_control(
        X_core, traj_code_dim, arm_name="core_rnd_haar", mode="trajectory", seed=seed + 13
    )
    models["core_rnd_haar"] = m_core_rnd_d
    accounts["core_rnd_haar"] = m_core_rnd_d.storage_accounting()
    fit_logs["core_rnd_haar"] = {"train_time_s": 0.0}

    m_core_rnd_s, acc_core_rnd_s = make_random_sparse_control(
        X_core, dict_size=dict_size, k=k_per_visit, arm_name="core_rnd_sparse", n_visits=4, seed=seed + 14
    )
    models["core_rnd_sparse"] = m_core_rnd_s
    accounts["core_rnd_sparse"] = acc_core_rnd_s
    fit_logs["core_rnd_sparse"] = {"train_time_s": 0.0}

    core_names = [
        "core_bae", "core_bae_nogramian", "core_sae_per_visit",
        "core_pca_per_visit", "core_pca_traj", "core_rnd_haar", "core_rnd_sparse",
    ]
    assert_matched_code_bytes([accounts[k] for k in core_names], traj_bytes)

    return {
        "single_bytes": single_bytes,
        "traj_bytes": traj_bytes,
        "k_per_visit": k_per_visit,
        "dict_size": dict_size,
        "models": models,
        "accounts": accounts,
        "fit_logs": fit_logs,
    }


def _reconstruct_any(model: Any, x: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return model.reconstruct(x.float())


def _certificate_any(model: Any, x: torch.Tensor, x_hat: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        if hasattr(model, "certificate_score"):
            return model.certificate_score(x, x_hat)
        # Uniform fair read-only certificate for TopKSAE / random_sparse
        diff = (x_hat - x).float()
        if x.ndim == 2:
            return diff.norm(dim=-1) / x.float().norm(dim=-1).clamp(min=1e-6)
        per_visit = diff.norm(dim=-1) / x.float().norm(dim=-1).clamp(min=1e-6)
        return 0.60 * per_visit[:, -1] + 0.40 * per_visit.max(dim=-1).values


def _encode_probe_features(model: Any, x: torch.Tensor) -> np.ndarray:
    """Return stored compressed code features for read-only linear behavioral probing."""
    with torch.no_grad():
        xf = x.float()
        if isinstance(model, CoreBAE):
            return model.encode(xf).cpu().numpy()
        if isinstance(model, LinearSubspaceCompressor):
            z = model.encode(xf)
            return z.reshape(xf.shape[0], -1).cpu().numpy()
        if isinstance(model, TopKSAE):
            # For probing, use the reconstructed representation or sparse code projected?
            # Using the exact top-k sparse code (or visit-pooled sparse code) would be M=4096 (or 16384)
            # which could overfit on N=3456; instead evaluate BOTH exact reconstructed state (D=2048)
            # OR compact code features. Wait: to be 100% fair across dense (d_z=128..256) and sparse
            # (k active of 4096), probing on the *reconstructed terminal state* `x_hat` (same dim D=2048
            # for every arm!) tests how well the decoded representation preserves linear behavioral readability
            # without probe-dimensionality bias!
            rec = model.reconstruct(xf)
            if rec.ndim == 3:
                return rec[:, -1, :].cpu().numpy()
            return rec.cpu().numpy()
        raise TypeError(type(model))


def _probe_reconstructed_terminal(model: Any, x: torch.Tensor) -> np.ndarray:
    """Uniform-dimension (D=2048) terminal reconstructed state for bias-free read-only behavioral probing."""
    with torch.no_grad():
        rec = model.reconstruct(x.float())
        if rec.ndim == 3:
            return rec[:, -1, :].cpu().numpy()
        return rec.cpu().numpy()


def evaluate_suite_on_split(
    harness: FrozenBasilBF16Harness,
    suite: dict[str, Any],
    split_col: SplitCollection,
    *,
    active_window: int = 8,
    eval_continuation_items: int = 24,
    eval_full_decode: bool = True,
    arm_subset: list[str] | None = None,
) -> dict[str, Any]:
    """Evaluate every arm in `suite` on `split_col` with exact downstream replay & oracle preservation."""
    models = suite["models"]
    accounts = suite["accounts"]
    all_arms = arm_subset if arm_subset is not None else list(models.keys())

    N = len(split_col.items)
    S = len(split_col.capture_steps)
    B_sz = harness.block_size
    W = min(active_window, B_sz)

    # Pre-build per-arm containers
    # Item-level & root-level behavioral distortion tracking for exact conformal & paired tests!
    arm_metrics: dict[str, Any] = {}
    root_ids_ordered: list[str] = []
    root_to_item_indices: dict[str, list[int]] = defaultdict(list)
    for idx, it in enumerate(split_col.items):
        if it.root_id not in root_to_item_indices:
            root_ids_ordered.append(it.root_id)
        root_to_item_indices[it.root_id].append(idx)

    # Rebuild prefix KV cache ONCE per item and evaluate ALL arms on that item's captures!
    # Huge speedup: 1 prefix cache build per item instead of 13!
    per_arm_item_tv_mean = {a: np.zeros(N, dtype=np.float64) for a in all_arms}
    per_arm_item_tv_max = {a: np.zeros(N, dtype=np.float64) for a in all_arms}
    per_arm_item_linf_mean = {a: np.zeros(N, dtype=np.float64) for a in all_arms}
    per_arm_item_kl_mean = {a: np.zeros(N, dtype=np.float64) for a in all_arms}
    per_arm_item_flip_mean = {a: np.zeros(N, dtype=np.float64) for a in all_arms}
    per_arm_item_cert_mean = {a: np.zeros(N, dtype=np.float64) for a in all_arms}
    per_arm_item_cert_max = {a: np.zeros(N, dtype=np.float64) for a in all_arms}
    per_arm_item_nmse = {a: np.zeros(N, dtype=np.float64) for a in all_arms}

    # Detailed token-step accumulators (separated by diffusion step d and recurrent visit r!)
    per_arm_by_d_tv: dict[str, dict[int, list[float]]] = {
        a: {d: [] for d in split_col.capture_steps} for a in all_arms
    }
    per_arm_by_d_nmse: dict[str, dict[int, list[float]]] = {
        a: {d: [] for d in split_col.capture_steps} for a in all_arms
    }
    per_arm_all_tv: dict[str, list[float]] = {a: [] for a in all_arms}
    per_arm_all_kl: dict[str, list[float]] = {a: [] for a in all_arms}
    per_arm_all_jsd: dict[str, list[float]] = {a: [] for a in all_arms}
    per_arm_all_linf: dict[str, list[float]] = {a: [] for a in all_arms}
    per_arm_all_margin_err: dict[str, list[float]] = {a: [] for a in all_arms}
    per_arm_all_flip: dict[str, list[float]] = {a: [] for a in all_arms}
    per_arm_all_cos: dict[str, list[float]] = {a: [] for a in all_arms}
    per_arm_visit_nmse: dict[str, dict[int, list[float]]] = {a: {r: [] for r in range(4)} for a in all_arms}
    per_arm_inc_nmse: dict[str, list[float]] = {a: [] for a in all_arms}
    per_arm_tier1_checks: dict[str, dict[str, list[float]]] = {
        a: {"tv_viol": [], "kl_viol": [], "zero_flip_cert": [], "zero_flip_viol": []} for a in all_arms
    }
    # Recurrent-visit continuation distortion (Core arms only, r=0,1,2 -> remaining visits + Coda)
    per_arm_cont_tv: dict[str, dict[int, list[float]]] = {a: {r: [] for r in range(3)} for a in all_arms}
    per_arm_comm_defect: dict[str, dict[int, list[float]]] = {a: {r: [] for r in range(3)} for a in all_arms}
    per_arm_recon_ms: dict[str, list[float]] = {a: [] for a in all_arms}

    for i, it in enumerate(split_col.items):
        _, cache = harness.build_clean_prefix_cache(it.prompt, think=False, seed_tag=it.item_id)
        block_idx = split_col.block_indices[i]
        a_len = min(split_col.active_lens[i], W)

        for s_idx, cap in enumerate(split_col.captures_per_item[i]):
            d_step = cap.diffusion_step
            clean_logits = _recompute_clean_logits(harness, cap)  # (B_sz, V)

            for arm in all_arms:
                model = models[arm]
                t_r0 = time.perf_counter()
                if arm.startswith("prelude_"):
                    x_full = cap.prelude_h.float()  # (B_sz, D)
                    x_hat_full = _reconstruct_any(model, x_full)
                    cert_vec = _certificate_any(model, x_full[:a_len], x_hat_full[:a_len])
                    site_replay = "prelude"
                    h_for_replay = x_hat_full
                elif arm.startswith("coda_"):
                    x_full = cap.coda_h.float()
                    x_hat_full = _reconstruct_any(model, x_full)
                    cert_vec = _certificate_any(model, x_full[:a_len], x_hat_full[:a_len])
                    site_replay = "coda"
                    h_for_replay = x_hat_full
                elif arm.startswith("core_"):
                    x_full = cap.core_visits.permute(1, 0, 2).float()  # (B_sz, 4, D)
                    x_hat_full = _reconstruct_any(model, x_full)       # (B_sz, 4, D)
                    cert_vec = _certificate_any(model, x_full[:a_len], x_hat_full[:a_len])
                    site_replay = "core_v3"
                    h_for_replay = x_hat_full[:, 3, :]
                else:
                    raise ValueError(arm)
                per_arm_recon_ms[arm].append((time.perf_counter() - t_r0) * 1000.0 / B_sz)

                # Representation fidelity on active answer tokens
                xa = x_full[:a_len]
                xha = x_hat_full[:a_len]
                num = (xha - xa).pow(2).sum().item()
                den = max(xa.pow(2).sum().item(), 1e-12)
                nmse_step = float(num / den)
                per_arm_by_d_nmse[arm][d_step].append(nmse_step)
                per_arm_item_nmse[arm][i] += nmse_step / S

                if arm.startswith("core_"):
                    cos_v = torch.nn.functional.cosine_similarity(
                        xa.reshape(-1, xa.shape[-1]), xha.reshape(-1, xha.shape[-1]), dim=-1
                    ).mean().item()
                    per_arm_all_cos[arm].append(float(cos_v))
                    for r in range(4):
                        r_num = (xha[:, r, :] - xa[:, r, :]).pow(2).sum().item()
                        r_den = max(xa[:, r, :].pow(2).sum().item(), 1e-12)
                        per_arm_visit_nmse[arm][r].append(float(r_num / r_den))
                    inc_t = xa[:, 1:, :] - xa[:, :-1, :]
                    inc_h = xha[:, 1:, :] - xha[:, :-1, :]
                    per_arm_inc_nmse[arm].append(
                        float((inc_h - inc_t).pow(2).sum().item() / max(inc_t.pow(2).sum().item(), 1e-12))
                    )
                else:
                    cos_v = torch.nn.functional.cosine_similarity(xa, xha, dim=-1).mean().item()
                    per_arm_all_cos[arm].append(float(cos_v))

                # Exact read-only frozen downstream replay distortion
                lg_hat, _, _ = harness.replay_from_site(site_replay, h_for_replay, cap, block_idx, cache)
                d_met = compute_exact_readout_distortion(clean_logits[:a_len], lg_hat[:a_len])

                tv_s = d_met["tv_dist"].numpy()
                kl_s = d_met["kl_clean_to_hat"].numpy()
                jsd_s = d_met["jsd_dist"].numpy()
                linf_s = d_met["logit_linf"].numpy()
                merr_s = d_met["margin_err"].numpy()
                flip_s = d_met["top1_flip"].numpy()

                per_arm_all_tv[arm].extend(tv_s.tolist())
                per_arm_all_kl[arm].extend(kl_s.tolist())
                per_arm_all_jsd[arm].extend(jsd_s.tolist())
                per_arm_all_linf[arm].extend(linf_s.tolist())
                per_arm_all_margin_err[arm].extend(merr_s.tolist())
                per_arm_all_flip[arm].extend(flip_s.tolist())
                per_arm_by_d_tv[arm][d_step].extend(tv_s.tolist())

                per_arm_item_tv_mean[arm][i] += float(np.mean(tv_s)) / S
                per_arm_item_tv_max[arm][i] = max(per_arm_item_tv_max[arm][i], float(np.max(tv_s)))
                per_arm_item_linf_mean[arm][i] += float(np.mean(linf_s)) / S
                per_arm_item_kl_mean[arm][i] += float(np.mean(kl_s)) / S
                per_arm_item_flip_mean[arm][i] += float(np.mean(flip_s)) / S
                c_np = cert_vec.cpu().numpy()
                per_arm_item_cert_mean[arm][i] += float(np.mean(c_np)) / S
                per_arm_item_cert_max[arm][i] = max(per_arm_item_cert_max[arm][i], float(np.max(c_np)))

                # Tier-I deterministic inequality audit (must have 0 violations everywhere!)
                per_arm_tier1_checks[arm]["tv_viol"].append(
                    float((d_met["tv_dist"] > d_met["tier1_tv_bound"] + 1e-4).float().mean().item())
                )
                per_arm_tier1_checks[arm]["kl_viol"].append(
                    float((d_met["kl_clean_to_hat"] > d_met["tier1_kl_bound"] + 1e-3).float().mean().item())
                )
                zf_cert = d_met["tier1_zero_flip_cert"] > 0.5
                per_arm_tier1_checks[arm]["zero_flip_cert"].append(float(zf_cert.float().mean().item()))
                if bool(zf_cert.any()):
                    per_arm_tier1_checks[arm]["zero_flip_viol"].append(
                        float(d_met["top1_flip"][zf_cert].mean().item())
                    )

                # Core recurrent-visit continuation distortion & Prop. 3 one-step commutation defect
                # Evaluate on first `eval_continuation_items` items at mid & final diffusion steps (fast & thorough!)
                if arm.startswith("core_") and i < eval_continuation_items and s_idx in (1, S - 1):
                    for r in range(3):
                        lg_c, next_v_hat, _ = harness.replay_from_site(
                            f"core_v{r}", x_hat_full[:, r, :], cap, block_idx, cache
                        )
                        dm_c = compute_exact_readout_distortion(clean_logits[:a_len], lg_c[:a_len])
                        per_arm_cont_tv[arm][r].append(float(dm_c["tv_dist"].mean().item()))
                        assert next_v_hat is not None
                        # One-step commutation defect ||F_{r+1}(s_hat_r) - s_hat_{r+1}|| / ||s_{r+1}||
                        comm_num = (next_v_hat[:a_len] - x_hat_full[:a_len, r + 1, :]).norm(dim=-1)
                        comm_den = x_full[:a_len, r + 1, :].norm(dim=-1).clamp(min=1e-6)
                        per_arm_comm_defect[arm][r].append(float((comm_num / comm_den).mean().item()))

        del cache
        if (i + 1) % 16 == 0:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Optional end-to-end deterministic block decode -> independent oracle preservation!
    per_arm_oracle: dict[str, Any] = {}
    if eval_full_decode:
        clean_correct_arr = np.array([1 if g["correct"] else 0 for g in split_col.clean_grades], dtype=np.int64)
        clean_parsed_list = [g["parsed"] for g in split_col.clean_grades]
        for arm_idx, arm in enumerate(all_arms):
            t_arm0 = time.perf_counter()
            model = models[arm]
            hook_site = "prelude" if arm.startswith("prelude_") else ("coda" if arm.startswith("coda_") else "core_traj")
            recon_fn = lambda x, m=model: _reconstruct_any(m, x)
            recon_corr = np.zeros(N, dtype=np.int64)
            verdict_flips = np.zeros(N, dtype=np.int64)
            parsed_match = np.zeros(N, dtype=np.int64)
            by_dom_acc: dict[str, list[int]] = defaultdict(list)
            by_dom_flip: dict[str, list[int]] = defaultdict(list)
            for i, it in enumerate(split_col.items):
                dec_h = harness.decode_single_block_deterministic(
                    it.prompt,
                    item_id=it.item_id,
                    diffusion_steps=split_col.diffusion_steps,
                    think=False,
                    capture_steps=(),
                    reconstruct_hook=(hook_site, recon_fn),
                )
                gh = grade_item(it, dec_h["decoded_text"])
                c_h = 1 if gh["correct"] else 0
                recon_corr[i] = c_h
                flip_i = 1 if (c_h != clean_correct_arr[i]) else 0
                verdict_flips[i] = flip_i
                parsed_match[i] = 1 if (gh["parsed"] == clean_parsed_list[i]) else 0
                by_dom_acc[it.domain].append(c_h)
                by_dom_flip[it.domain].append(flip_i)

            # Aggregate verdict flip per independent root
            root_flip_vec = np.array(
                [float(np.mean(verdict_flips[root_to_item_indices[rid]])) for rid in root_ids_ordered],
                dtype=np.float64,
            )
            per_arm_oracle[arm] = {
                "clean_oracle_accuracy": round(float(np.mean(clean_correct_arr)), 5),
                "recon_oracle_accuracy": round(float(np.mean(recon_corr)), 5),
                "delta_oracle_accuracy": round(float(np.mean(recon_corr) - np.mean(clean_correct_arr)), 5),
                "oracle_verdict_flip_rate": round(float(np.mean(verdict_flips)), 5),
                "parsed_answer_exact_match_rate": round(float(np.mean(parsed_match)), 5),
                "by_domain_recon_accuracy": {d: round(float(np.mean(v)), 4) for d, v in sorted(by_dom_acc.items())},
                "by_domain_verdict_flip_rate": {d: round(float(np.mean(v)), 4) for d, v in sorted(by_dom_flip.items())},
                "root_verdict_flip_vec": root_flip_vec,
            }
            print(
                f"    [eval_full_decode {split_col.split_name}] ({arm_idx+1}/{len(all_arms)}) "
                f"{arm:20s}: acc={per_arm_oracle[arm]['recon_oracle_accuracy']:.4f} "
                f"flip={per_arm_oracle[arm]['oracle_verdict_flip_rate']:.4f} ({time.perf_counter()-t_arm0:.1f}s)",
                flush=True,
            )

    # Summarize every arm + build root-level independent unit arrays for Theorem 3 & Holm-Bonferroni!
    for arm in all_arms:
        tv_arr = np.array(per_arm_all_tv[arm], dtype=np.float64)
        kl_arr = np.array(per_arm_all_kl[arm], dtype=np.float64)
        jsd_arr = np.array(per_arm_all_jsd[arm], dtype=np.float64)
        linf_arr = np.array(per_arm_all_linf[arm], dtype=np.float64)
        merr_arr = np.array(per_arm_all_margin_err[arm], dtype=np.float64)
        flip_arr = np.array(per_arm_all_flip[arm], dtype=np.float64)

        # Independent root-level aggregates (for Storyworld paired roots, average/max over sides a & b)
        root_tv_mean = np.array(
            [float(np.mean(per_arm_item_tv_mean[arm][root_to_item_indices[rid]])) for rid in root_ids_ordered],
            dtype=np.float64,
        )
        root_tv_max = np.array(
            [float(np.max(per_arm_item_tv_max[arm][root_to_item_indices[rid]])) for rid in root_ids_ordered],
            dtype=np.float64,
        )
        root_linf_mean = np.array(
            [float(np.mean(per_arm_item_linf_mean[arm][root_to_item_indices[rid]])) for rid in root_ids_ordered],
            dtype=np.float64,
        )
        root_cert_mean = np.array(
            [float(np.mean(per_arm_item_cert_mean[arm][root_to_item_indices[rid]])) for rid in root_ids_ordered],
            dtype=np.float64,
        )
        root_cert_max = np.array(
            [float(np.max(per_arm_item_cert_max[arm][root_to_item_indices[rid]])) for rid in root_ids_ordered],
            dtype=np.float64,
        )
        root_nmse = np.array(
            [float(np.mean(per_arm_item_nmse[arm][root_to_item_indices[rid]])) for rid in root_ids_ordered],
            dtype=np.float64,
        )

        fidelity = {
            "nmse_mean": round(float(np.mean(per_arm_item_nmse[arm])), 6),
            "nmse_p95": round(float(np.quantile(per_arm_item_nmse[arm], 0.95)), 6),
            "cosine_mean": round(float(np.mean(per_arm_all_cos[arm])), 6),
            "nmse_by_diffusion_step": {
                f"d{d}": round(float(np.mean(vals)), 6) for d, vals in sorted(per_arm_by_d_nmse[arm].items())
            },
        }
        if arm.startswith("core_"):
            v_nmse = {f"v{r}": round(float(np.mean(per_arm_visit_nmse[arm][r])), 6) for r in range(4)}
            fidelity["nmse_by_recurrent_visit"] = v_nmse
            fidelity["worst_visit_nmse"] = max(v_nmse.values())
            fidelity["recurrent_increment_nmse"] = round(float(np.mean(per_arm_inc_nmse[arm])), 6)

        behav = {
            "tv_mean": round(float(np.mean(tv_arr)), 6),
            "tv_median": round(float(np.median(tv_arr)), 6),
            "tv_p95": round(float(np.quantile(tv_arr, 0.95)), 6),
            "tv_p99": round(float(np.quantile(tv_arr, 0.99)), 6),
            "tv_max": round(float(np.max(tv_arr)), 6),
            "kl_mean": round(float(np.mean(kl_arr)), 6),
            "kl_p95": round(float(np.quantile(kl_arr, 0.95)), 6),
            "jsd_mean": round(float(np.mean(jsd_arr)), 6),
            "logit_linf_mean": round(float(np.mean(linf_arr)), 6),
            "logit_linf_p95": round(float(np.quantile(linf_arr, 0.95)), 6),
            "logit_linf_max": round(float(np.max(linf_arr)), 6),
            "margin_err_mean": round(float(np.mean(merr_arr)), 6),
            "top1_flip_rate": round(float(np.mean(flip_arr)), 6),
            "tv_mean_by_diffusion_step": {
                f"d{d}": round(float(np.mean(vals)), 6) for d, vals in sorted(per_arm_by_d_tv[arm].items())
            },
            "tier1_identity_audit": {
                "tv_bound_violation_rate": round(float(np.mean(per_arm_tier1_checks[arm]["tv_viol"])), 6),
                "kl_bound_violation_rate": round(float(np.mean(per_arm_tier1_checks[arm]["kl_viol"])), 6),
                "zero_flip_cert_rate": round(float(np.mean(per_arm_tier1_checks[arm]["zero_flip_cert"])), 6),
                "zero_flip_cert_violation_rate": round(
                    float(np.mean(per_arm_tier1_checks[arm]["zero_flip_viol"]))
                    if per_arm_tier1_checks[arm]["zero_flip_viol"]
                    else 0.0,
                    6,
                ),
            },
        }
        if arm.startswith("core_") and per_arm_cont_tv[arm][0]:
            behav["recurrent_continuation_tv_by_visit"] = {
                f"from_v{r}": round(float(np.mean(per_arm_cont_tv[arm][r])), 6) for r in range(3)
            }
            behav["prop3_commutation_defect_by_visit"] = {
                f"v{r}_to_v{r+1}": round(float(np.mean(per_arm_comm_defect[arm][r])), 6) for r in range(3)
            }
        if eval_full_decode and arm in per_arm_oracle:
            behav["oracle_preservation"] = {
                k: v for k, v in per_arm_oracle[arm].items() if k != "root_verdict_flip_vec"
            }

        arm_metrics[arm] = {
            "storage": accounts[arm].to_dict(),
            "resource_cost": {
                "fit_log": suite["fit_logs"][arm],
                "mean_reconstruct_ms_per_unit": round(float(np.mean(per_arm_recon_ms[arm])), 5),
            },
            "representation_fidelity": fidelity,
            "behavioral_distortion": behav,
            # Internal numpy arrays (stripped before JSON dump)
            "_root_arrays": {
                "root_ids": root_ids_ordered,
                "root_tv_mean": root_tv_mean,
                "root_tv_max": root_tv_max,
                "root_linf_mean": root_linf_mean,
                "root_cert_mean": root_cert_mean,
                "root_cert_max": root_cert_max,
                "root_nmse": root_nmse,
                "root_verdict_flip": (
                    per_arm_oracle[arm]["root_verdict_flip_vec"]
                    if (eval_full_decode and arm in per_arm_oracle)
                    else np.zeros(len(root_ids_ordered))
                ),
            },
        }

    return arm_metrics


def evaluate_readonly_probes_for_suite(
    suite: dict[str, Any],
    train_act: dict[str, Any],
    eval_act: dict[str, Any],
) -> dict[str, Any]:
    """Compute read-only linear behavioral probe accuracy from reconstructed representations vs raw ceiling."""
    models = suite["models"]
    probe_out: dict[str, Any] = {}

    # Uncompressed full-state BF16 ceilings for Prelude, Core v3, and Coda
    for site, key_x in (("prelude_raw_ceiling", "prelude"), ("core_v3_raw_ceiling", "core"), ("coda_raw_ceiling", "coda")):
        Xtr = train_act[key_x]
        Xev = eval_act[key_x]
        if Xtr.ndim == 3:
            Xtr = Xtr[:, -1, :]
            Xev = Xev[:, -1, :]
        probe_out[site] = evaluate_readonly_behavioral_probes(
            Xtr.float().numpy(),
            train_act["oracle_corr"],
            train_act["margins"],
            train_act["entropies"],
            Xev.float().numpy(),
            eval_act["oracle_corr"],
            eval_act["margins"],
            eval_act["entropies"],
        )

    for arm, model in models.items():
        key_x = "prelude" if arm.startswith("prelude_") else ("coda" if arm.startswith("coda_") else "core")
        Ztr = _probe_reconstructed_terminal(model, train_act[key_x])
        Zev = _probe_reconstructed_terminal(model, eval_act[key_x])
        probe_out[arm] = evaluate_readonly_behavioral_probes(
            Ztr,
            train_act["oracle_corr"],
            train_act["margins"],
            train_act["entropies"],
            Zev,
            eval_act["oracle_corr"],
            eval_act["margins"],
            eval_act["entropies"],
        )
    return probe_out


def strip_private_arrays(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: strip_private_arrays(v) for k, v in obj.items() if not k.startswith("_")}
    if isinstance(obj, list):
        return [strip_private_arrays(v) for v in obj]
    return obj


def sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()
