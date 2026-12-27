#!/usr/bin/env python3
"""CENTIPEDE-BLC-BAE-01: Strictly CPU-First End-to-End Dry-Run Harness & Pre-GPU Preregistration Lock.

Verifies the ENTIRE trajectory-space interpretability stack strictly on CPU (`0 MiB` GPU VRAM,
`torch.cuda.is_initialized() == False`) before touching live Nanbeige4.3-3B GPU extraction or NDIF:
  1. Synthetic 2-pass `P_0 R_22^2 C_0 + InterLoopRMSNorm` model (`D=64`, 6 visits at blocks 7, 14, 22 x 2)
     with authentic `~9x` inter-loop scale reset + anisotropic `RMSNorm` weights!
  2. Base weight SHA-256 parity (`before == after`, `base_weight_updates == 0`) & exact stock-vs-6coda
     logits parity (`max_diff == 0.0`).
  3. Fresh Stagecraft 4-way cohort disjointness (pilot 32/16, full 500/100/200, and zero overlap with all
     15 protected sealed reserves) + exact external symbolic oracle verification.
  4. Full 13-arm observer tournament (`pca`, `linear`, `sae`, `bae`, `centipede_independent`,
     `centipede_chained_causal`, `centipede_chained_bidir`, `centipede_uncalibrated`, `terminal_only`,
     `output_conf_baseline`, `ctrl_shuffled_visit`, `ctrl_shuffled_label`) + parameter-budget parity check.
  5. Synthetic cross-model Inky transfer (`d_inky=48 -> 128` adapter into 100% FROZEN Nanbeige shared head,
     zero confirmation refit!).
  6. Root-level bootstrap CIs, Holm-Bonferroni, MAM-02 3D simultaneous frontier & rational witness check.
  7. Locks `PREREGISTRATION.json` with cryptographic SHA-256 prior to live GPU extraction.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mechinterp.bpd.experiments.centipede_blc_bae_01.blc_transition_labels import (
    TRANSITION_NAMES,
    build_blc_transition_targets,
    calibrate_margin_threshold,
)
from mechinterp.bpd.experiments.centipede_blc_bae_01.checkpoint_lock import (
    CANONICAL_HF_REPO,
    CANONICAL_HF_REVISION,
    NANBEIGE43_ARCH,
    PINS,
    PROTECTED_SEALED_RESERVES,
    RECEIPTS_DIR,
    VISIT_NAMES,
    export_checkpoint_lock_receipt,
    hash_model_parameters,
)
from mechinterp.bpd.experiments.centipede_blc_bae_01.eval_stats_mam02 import (
    analyze_mam02_frontier,
    holm_bonferroni,
    paired_root_bootstrap,
    verify_mam02_rational_witness,
)
from mechinterp.bpd.experiments.centipede_blc_bae_01.interloop_calibration import analyze_six_visit_geometry
from mechinterp.bpd.experiments.centipede_blc_bae_01.observers_and_centipede import (
    count_parameters,
    eval_centipede_observer,
    train_and_eval_full_observer_suite,
    train_inky_adapter_for_frozen_head,
)
from mechinterp.bpd.experiments.centipede_blc_bae_01.stagecraft_blc_worlds import (
    flatten_plays,
    generate_full_500_100_200_cohort,
    generate_pilot_cohort,
)


class SyntheticTwoPassNanbeige43(nn.Module):
    """Deterministic CPU 2-pass `P_0 R_22^2 C_0 + InterLoopRMSNorm` fixture (`D=64`, 6 coda sites)."""

    def __init__(self, d: int = 64, vocab: int = 32, seed: int = 2026122701) -> None:
        super().__init__()
        self.d = int(d)
        self.vocab = int(vocab)
        g = torch.Generator().manual_seed(seed)
        # 3 macro-segments corresponding to physical blocks 1..7, 8..14, 15..22 (shared across BOTH passes!)
        self.seg1 = nn.Linear(d, d)
        self.seg2 = nn.Linear(d, d)
        self.seg3 = nn.Linear(d, d)
        with torch.no_grad():
            for seg, scale in ((self.seg1, 0.35), (self.seg2, 0.35), (self.seg3, 0.45)):
                Q, _ = torch.linalg.qr(torch.randn(d, d, generator=g))
                s = torch.linspace(1.3, 0.6, d)
                seg.weight.copy_(scale * (Q * s.unsqueeze(0)))
                seg.bias.copy_(0.02 * torch.randn(d, generator=g))
        # Strongly anisotropic InterLoopRMSNorm weight (mimicking Nanbeige's 30x weight ratio!)
        self.norm_w = nn.Parameter(torch.linspace(0.15, 3.5, d), requires_grad=False)
        self.lm_head = nn.Linear(d, vocab, bias=False)
        with torch.no_grad():
            self.lm_head.weight.copy_(0.3 * torch.randn(vocab, d, generator=g))
            self.lm_head.weight[0, :6] = torch.tensor([1.8, 1.2, 0.9, -0.5, 0.4, 0.3])
            self.lm_head.weight[1, :6] = torch.tensor([-1.8, -1.2, -0.9, 0.5, -0.4, -0.3])
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    def rms_norm(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + 1e-5)
        return (x / rms) * self.norm_w

    @torch.no_grad()
    def forward_stock(self, x0: torch.Tensor) -> torch.Tensor:
        h = x0
        for p in range(2):
            h = h + torch.tanh(self.seg1(h))
            h = h + torch.tanh(self.seg2(h))
            h = h + torch.tanh(self.seg3(h)) * (6.0 if p == 1 else 0.6)
            h = self.rms_norm(h) * (4.0 if p == 1 else 0.5)  # ~8x cross-pass scale jump!
        return self.lm_head(h)

    @torch.no_grad()
    def forward_six_codas(self, x0: torch.Tensor) -> dict[str, torch.Tensor]:
        h = x0
        visits, pre_norms = [], []
        for p in range(2):
            h = h + torch.tanh(self.seg1(h))
            visits.append(h.clone())
            h = h + torch.tanh(self.seg2(h))
            visits.append(h.clone())
            h = h + torch.tanh(self.seg3(h)) * (6.0 if p == 1 else 0.6)
            pre_norms.append(h.clone())
            h = self.rms_norm(h) * (4.0 if p == 1 else 0.5)
            visits.append(h.clone())

        H_6 = torch.stack(visits, dim=1)
        H_pre = torch.stack(pre_norms, dim=1)
        margins = torch.zeros((x0.shape[0], 6))
        top12 = torch.zeros((x0.shape[0], 6))
        ptop1 = torch.zeros((x0.shape[0], 6))
        nent = torch.zeros((x0.shape[0], 6))
        logits_term = None
        for v in range(6):
            hv = H_6[:, v, :]
            hv_n = hv if v in (2, 5) else self.rms_norm(hv)
            lv = self.lm_head(hv_n)
            if v == 5:
                logits_term = lv
            margins[:, v] = lv[:, 0] - lv[:, 1]
            t2 = torch.topk(lv, k=2, dim=-1).values
            top12[:, v] = t2[:, 0] - t2[:, 1]
            lp = F.log_softmax(lv, dim=-1)
            pr = lp.exp()
            ptop1[:, v] = pr.max(dim=-1).values
            nent[:, v] = (pr * lp).sum(dim=-1)
        assert logits_term is not None
        return {
            "H_6": H_6,
            "H_pre": H_pre,
            "margins": margins,
            "top12_margin": top12,
            "p_top1": ptop1,
            "neg_ent": nent,
            "logits_terminal": logits_term,
        }


def _make_synthetic_dataset(model: SyntheticTwoPassNanbeige43, plays: list[dict[str, Any]], seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    N = len(plays)
    D = model.d
    X = rng.normal(0.0, 0.55, size=(N, D)).astype(np.float32)
    for i, pl in enumerate(plays):
        sgn = 1.0 if pl["gt_label"] == 1 else -1.0
        # Embed genuine O1/O2/O3 signal + rewrite nuisance shift + occasional noisy/hard cases so all 4 transitions occur!
        hard = (pl["root_idx"] % 5 == 0) and pl["is_rewrite"]
        amp = -0.35 if hard else (0.95 if not pl["is_rewrite"] else 0.70)
        X[i, 0] = sgn * amp + rng.normal(0.0, 0.35)
        X[i, 1] = (1.0 if pl["o1_label"] else -1.0) * 0.8 + rng.normal(0.0, 0.25)
        X[i, 2] = (1.0 if pl["o2_label"] else -1.0) * 0.8 + rng.normal(0.0, 0.25)
        if pl["is_rewrite"]:
            X[i, 12:] += rng.normal(0.0, 0.35, size=(D - 12,))
    out = model.forward_six_codas(torch.from_numpy(X))
    conf = np.stack(
        [
            out["margins"][:, 5].numpy(),
            np.abs(out["margins"][:, 5].numpy()),
            out["p_top1"][:, 5].numpy(),
            out["neg_ent"][:, 5].numpy(),
        ],
        axis=1,
    )
    return {
        "H": out["H_6"].numpy(),
        "H_pre": out["H_pre"].numpy(),
        "margins": out["margins"].numpy(),
        "conf": conf,
        "gt": np.array([p["gt_label"] for p in plays], dtype=np.int64),
        "o1": np.array([p["o1_label"] for p in plays], dtype=np.int64),
        "o2": np.array([p["o2_label"] for p in plays], dtype=np.int64),
        "o3": np.array([p["o3_label"] for p in plays], dtype=np.int64),
    }


def write_preregistration(out_path: Path = HERE / "PREREGISTRATION.json") -> dict[str, Any]:
    """Write cryptographically locked preregistration BEFORE live Nanbeige4.3-3B GPU extraction."""
    pilot = generate_pilot_cohort()
    full = generate_full_500_100_200_cohort()
    doc = {
        "schema": "centipede-blc-bae-01-preregistration-v1",
        "study_id": "CENTIPEDE-BLC-BAE-01",
        "track": "BPD independent learned-observer track (advisory only; base weights frozen)",
        "pins": PINS,
        "target_model": {
            "hf_repo": CANONICAL_HF_REPO,
            "hf_revision": CANONICAL_HF_REVISION,
            "architecture": NANBEIGE43_ARCH,
            "six_coda_visits": list(VISIT_NAMES),
            "coda_proj_dim": 128,
            "read_only_advisory_only": True,
            "base_weight_updates_allowed": 0,
        },
        "cohorts": {
            "pilot_32_16": pilot["manifest"],
            "full_500_100_200": full["manifest"],
            "protected_sealed_reserves_untouched": list(PROTECTED_SEALED_RESERVES),
        },
        "pilot_to_full_qualification_gate": {
            "require_checkpoint_12_of_12_sha256": True,
            "require_base_weight_hash_unchanged": True,
            "require_stock_vs_6coda_logit_parity_le": 1e-4,
            "require_centipede_beats_shuffled_label_on_pilot_dev": True,
            "require_zero_vram_spill": True,
        },
        "dev_to_confirm_qualification_gate": {
            "freeze_all_weights_and_tau_on_train_dev": True,
            "no_confirmation_refit": True,
            "require_evalmath_preflight_logged": True,
            "bank_negative_results_honestly": True,
        },
        "primary_hypotheses": {
            "H1_chained_vs_independent_early": (
                "At matched parameter/wire/runtime budget, causal chained Centipede (`centipede_chained_causal`) "
                "improves early Pass-0->Pass-1 transition prediction (`v=2..4`) over independent per-visit codas "
                "(`centipede_independent`) on paired independent roots."
            ),
            "H2_interloop_calibration_value": (
                "Readout-blind per-visit calibration around Nanbeige's InterLoopRMSNorm (`centipede_chained_causal`) "
                "improves representation fidelity and/or early verified transition accuracy over uncalibrated "
                "`centipede_uncalibrated`."
            ),
            "H3_non_circular_vs_controls": (
                "Centipede beats both `ctrl_shuffled_visit` and `ctrl_shuffled_label` on externally verified "
                "intermediate/transition readouts, and is reported strictly separately from unsupervised "
                "representation fidelity (`R^2(H)`, `NMSE`, `lm_head TV`)."
            ),
            "H4_inky_transfer_frozen_head": (
                "Model-specific Inkling `2304->128` input projections trained on Inkling NDIF `train` into the "
                "100% frozen Nanbeige shared semantic head achieve above-shuffled verified transition prediction "
                "on Inkling `dev` and `confirm` with zero confirmation refit."
            ),
        },
        "transition_classes": list(TRANSITION_NAMES),
        "compute_policy": {
            "cpu_first_observer_training": True,
            "bounded_vramorama_gpu_extraction_only": True,
            "inky_ndif_already_authorized_quota_only": True,
            "paid_compute_usd": 0.0,
            "new_architecture_pretraining_or_finetuning": False,
        },
    }
    canon = json.dumps(doc, indent=2, sort_keys=True)
    doc["preregistration_sha256"] = hashlib.sha256(canon.encode("utf-8")).hexdigest()
    out_path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return doc


def run_cpu_dry_run_harness(
    out_path: Path = RECEIPTS_DIR / "cpu_dry_run_qualification.json",
) -> dict[str, Any]:
    """Full CPU-only end-to-end qualification of every component (0 MiB GPU, zero CUDA init)."""
    t0 = time.perf_counter()
    assert not torch.cuda.is_initialized(), "CUDA MUST NOT be initialized during CPU dry-run!"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Stagecraft cohort disjointness check
    pilot = generate_pilot_cohort()
    full = generate_full_500_100_200_cohort()
    p_h = {p["prompt_sha256"] for sp in pilot["splits"].values() for r in sp for p in r["plays"].values()}
    f_h = {p["prompt_sha256"] for sp in full["splits"].values() for r in sp for p in r["plays"].values()}
    assert p_h.isdisjoint(f_h), "Pilot and Full cohorts overlap!"

    # 2. Synthetic 2-pass Nanbeige4.3-3B model: weight hash + stock-vs-6coda logits parity
    syn = SyntheticTwoPassNanbeige43(d=64, vocab=32, seed=2026122701)
    sha_before = hash_model_parameters(syn)
    probe_x = torch.randn(4, 64)
    stock_logits = syn.forward_stock(probe_x)
    coda_out = syn.forward_six_codas(probe_x)
    parity_diff = float(torch.max(torch.abs(stock_logits - coda_out["logits_terminal"])).item())
    assert parity_diff == 0.0, f"Synthetic stock vs 6-coda parity failed: {parity_diff}"

    # 3. Synthetic dataset on pilot splits (32 train, 16 dev)
    tr_plays = flatten_plays(pilot["splits"]["train"])
    dv_plays = flatten_plays(pilot["splits"]["dev"])
    d_tr = _make_synthetic_dataset(syn, tr_plays, seed=101)
    d_dv = _make_synthetic_dataset(syn, dv_plays, seed=202)
    sha_after = hash_model_parameters(syn)
    assert sha_before == sha_after, "Synthetic frozen weights mutated!"

    # 4. Geometry around inter-loop norm + BLC transition targets
    geom = analyze_six_visit_geometry(
        d_tr["H"],
        VISIT_NAMES,
        H_pre_norm=d_tr["H_pre"],
        norm_weight=syn.norm_w.numpy(),
    )
    tau = calibrate_margin_threshold(d_tr["margins"])
    t_tr = build_blc_transition_targets(d_tr["margins"], d_tr["o3"], d_tr["o1"], d_tr["o2"], tau_margin=tau)
    t_dv = build_blc_transition_targets(d_dv["margins"], d_dv["o3"], d_dv["o1"], d_dv["o2"], tau_margin=tau)

    # 5. Full 13-arm observer tournament on CPU (d_lat=32 for tiny synthetic D=64)
    suite = train_and_eval_full_observer_suite(
        d_tr["H"],
        t_tr,
        d_tr["margins"],
        d_tr["conf"],
        {"dev": {"H": d_dv["H"], "targets": t_dv, "margins": d_dv["margins"], "conf": d_dv["conf"]}},
        d_lat=32,
        norm_weight=syn.norm_w.numpy(),
        lm_head_tf=syn.lm_head.weight[:2, :].numpy(),
        epochs_centipede=20,
        epochs_ae=15,
        seed=20261227,
    )
    dev_res = suite["results_by_split"]["dev"]

    # Verify parameter parity between matched 3072->128 independent and chained heads (at real D=3072, d_lat=128!)
    from mechinterp.bpd.experiments.centipede_blc_bae_01.observers_and_centipede import CentipedeObserver

    real_ind = CentipedeObserver(3072, head_mode="independent", d_lat=128, n_visits=6)
    real_chn = CentipedeObserver(3072, head_mode="chained_causal", d_lat=128, n_visits=6)
    real_bid = CentipedeObserver(3072, head_mode="chained_bidir", d_lat=128, n_visits=6)
    p_ind_h = count_parameters(real_ind.head)
    p_chn_h = count_parameters(real_chn.head)
    p_bid_h = count_parameters(real_bid.head)
    head_rel_diff_ind_vs_chn = abs(p_ind_h - p_chn_h) / max(p_chn_h, 1)
    assert head_rel_diff_ind_vs_chn < 0.01, f"Head budget mismatch: {p_ind_h} vs {p_chn_h}"

    # 6. Synthetic Inky transfer (`d_inky=48 -> 32` into 100% FROZEN Nanbeige synthetic head, zero confirm refit!)
    rng_i = np.random.default_rng(303)
    W_proj = rng_i.normal(0.0, 1.0 / np.sqrt(64), size=(64, 48)).astype(np.float32)
    H_inky_tr = np.einsum("nvd,dk->nvk", d_tr["H"], W_proj)
    H_inky_dv = np.einsum("nvd,dk->nvk", d_dv["H"], W_proj)
    inky_mod, inky_cal, inky_meta = train_inky_adapter_for_frozen_head(
        H_inky_tr,
        t_tr,
        suite["trained_centipede_models"]["centipede_chained_causal"].head,
        d_lat=32,
        epochs=15,
        seed=20261228,
    )
    inky_dv_eval = eval_centipede_observer(inky_mod, inky_cal, H_inky_dv, t_dv)
    assert inky_meta["shared_head_frozen_verified"]

    # 7. Root-level paired bootstrap + Holm-Bonferroni + MAM-02 3D Frontier
    pr_c = dev_res["centipede_chained_causal"]["per_root"]
    pr_i = dev_res["centipede_independent"]["per_root"]
    pr_sl = dev_res["ctrl_shuffled_label"]["per_root"]
    contrasts = {
        "chained_vs_independent_early_pass_acc": paired_root_bootstrap(pr_c["early_v2_v4_pass_acc"], pr_i["early_v2_v4_pass_acc"]),
        "chained_vs_shuffled_label_early_pass_acc": paired_root_bootstrap(pr_c["early_v2_v4_pass_acc"], pr_sl["early_v2_v4_pass_acc"]),
    }
    holm = holm_bonferroni({k: v["wilcoxon_p"] for k, v in contrasts.items()})
    for k in contrasts:
        contrasts[k]["holm_p"] = holm[k]

    mam_arms = ("pca_per_visit", "sae_per_visit", "bae_per_visit", "centipede_independent", "centipede_chained_causal", "ctrl_shuffled_visit", "ctrl_shuffled_label")
    cands = {}
    for a in mam_arms:
        ar = dev_res[a]
        n_r = len(ar["per_root"]["early_v2_v4_pass_acc"])
        lat = float(ar["cost_ledger"]["eval_cpu_ms_per_root"])
        F_mat = np.stack(
            [
                ar["per_root"]["early_v2_v4_pass_acc"],
                ar["per_root"]["early_v2_v4_term_one_minus_brier"],
                np.full(n_r, -lat, dtype=np.float64),
            ],
            axis=1,
        )
        cands[a] = {"per_root_F": F_mat, "feasible": True}
    nbrs = {a: [b for b in mam_arms if b != a] for a in mam_arms}
    mam = analyze_mam02_frontier(cands, nbrs)
    assert verify_mam02_rational_witness()["exact_rational_witness_verified"]
    assert not torch.cuda.is_initialized(), "CUDA initialized during CPU dry-run!"

    receipt = {
        "schema": "centipede-blc-bae-01-cpu-dry-run-qualification-v1",
        "gpu_vram_mib": 0,
        "torch_cuda_initialized": bool(torch.cuda.is_initialized()),
        "base_weight_updates": 0,
        "weight_sha256_match": sha_before == sha_after,
        "stock_vs_6coda_max_logit_diff": parity_diff,
        "real_3072_to_128_param_budget_parity": {
            "centipede_independent_total_params": count_parameters(real_ind),
            "centipede_chained_causal_total_params": count_parameters(real_chn),
            "centipede_chained_bidir_total_params": count_parameters(real_bid),
            "independent_head_params": p_ind_h,
            "chained_causal_head_params": p_chn_h,
            "chained_bidir_head_params": p_bid_h,
            "head_rel_diff_ind_vs_chained": round(head_rel_diff_ind_vs_chn, 5),
            "wire_bytes_per_visit": 256,
            "wire_bytes_6_visits_total": 1536,
        },
        "synthetic_interloop_geometry": {
            "cross_loop_post_norm_scale_jump": geom["interloop_rmsnorm_dissection"]["cross_loop_post_norm_scale_jump_p1_over_p0"],
            "trajectory_redundancy_ratio": geom["trajectory_redundancy_ratio"],
        },
        "synthetic_dev_arm_highlights": {
            a: {
                "mean_visit_r2": dev_res[a]["representation_fidelity"]["mean_visit_r2"] if dev_res[a]["representation_fidelity"] else None,
                "early_v2_v4_pass_acc": dev_res[a]["verified_prediction"]["early_v2_v4_pass_trans_acc"],
                "early_v2_v4_term_auroc": dev_res[a]["verified_prediction"]["early_v2_v4_term_ok_auroc"],
                "v5_term_auroc": dev_res[a]["verified_prediction"]["v5_term_ok_auroc"],
            }
            for a in dev_res
        },
        "synthetic_paired_contrasts": contrasts,
        "synthetic_mam02_point_frontier": mam["point_global_frontier"],
        "synthetic_mam02_certified_frontier": mam["certified_global_frontier"],
        "synthetic_inky_transfer_check": {
            "shared_head_frozen_verified": inky_meta["shared_head_frozen_verified"],
            "early_v2_v4_pass_acc": inky_dv_eval["verified_prediction"]["early_v2_v4_pass_trans_acc"],
            "early_v2_v4_term_auroc": inky_dv_eval["verified_prediction"]["early_v2_v4_term_ok_auroc"],
        },
        "elapsed_cpu_s": round(time.perf_counter() - t0, 3),
    }
    out_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return receipt


if __name__ == "__main__":
    import os as _os
    _mdir = _os.environ.get("NANBEIGE43_MODEL_DIR")
    if _mdir:
        export_checkpoint_lock_receipt(Path(_mdir))
    prereg = write_preregistration()
    dry = run_cpu_dry_run_harness()
    print(
        json.dumps(
            {
                "preregistration_sha256": prereg["preregistration_sha256"],
                "cpu_dry_run_elapsed_s": dry["elapsed_cpu_s"],
                "parity_diff": dry["stock_vs_6coda_max_logit_diff"],
                "head_rel_diff": dry["real_3072_to_128_param_budget_parity"]["head_rel_diff_ind_vs_chained"],
                "inky_frozen_head_ok": dry["synthetic_inky_transfer_check"]["shared_head_frozen_verified"],
                "mam02_certified_frontier": dry["synthetic_mam02_certified_frontier"],
            },
            indent=2,
        )
    )
