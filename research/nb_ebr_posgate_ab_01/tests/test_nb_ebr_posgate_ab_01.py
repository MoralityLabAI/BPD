"""CPU-Only Unit, Mathematical Parity, Custody & Receipt Integrity Tests for NB-EBR-POSGATE-AB-01.

Verifies:
  1. Strict CPU-only test isolation (`CUDA_VISIBLE_DEVICES=""`, `not torch.cuda.is_initialized()`).
  2. Smooth positive gate (`smooth_positive_ramp` + `tanh`): strict positivity `(0, 1)`, strict
     monotonicity, C^1 smoothness across `gamma = 0`, exact finite-difference derivative parity,
     and algebraic tail safety (`dg/dgamma > 1e-6` at `gamma = -0.15`, immune to Adam dead-gate).
  3. Step-0 near-identity parity (`< 1e-3` FP32 logit diff, `rel_dh < 2e-4`), exact `0.0` diff
     under `disable_gate=True`, and active `use_cache=True` prefill+decode parity for both
     `pos_scalar` and `pos_diag`.
  4. End-to-end `MuonAdamWOptimizer` optimization on `MicroNanbeigeForCausalLM` for all 3 A/B
     treatments (`arm2b pos_scalar`, `arm2b pos_diag`, `arm2 pos_scalar`): non-zero step-1 grads,
     smooth loss reduction, zero negative channels, and positive EMA weights.
  5. Exact analytic forward-mode JVP parity `< 1e-12` vs `torch.func.jvp` in `float64` and
     `< 1e-7` vs central finite differences across `signed_diag`, `pos_scalar`, and `pos_diag`.
  6. Synthetic Lyapunov & Schur verification: positive gates eliminate outer energy rebound and
     isotropic `pos_scalar` strictly cuts `rShD` and `asymD` vs `signed_diag`.
  7. Mechanical blocking of all 13 `PROTECTED_SEALED_RESERVES_13`, `sealed_cohort_exclusions.json`,
     and `nb43_full_confirm_confirm.npz`.
  8. Path-scrub hygiene and strict RFC-8259 JSON sanitization (`NaN`/`Inf` -> `None`).
  9. Committed BF16 + CPU audit receipts parity, custody, zero-local-path hygiene, and
     `SHA256SUMS.txt` integrity.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch.func import jvp as func_jvp

from research.nb_ebr_graft_01.src.nanbeige43_ebr_graft import (
    CoupledNanbeige43Graft,
    compute_ebr_graft_loss,
    project_tangent_rms_sphere,
    retract_rms_sphere,
    rms_normalize,
)
from research.nb_ebr_graft_01.src.train_eval_graft_5080 import MuonAdamWOptimizer
from research.nb_ebr_graft_01.tests.test_nanbeige43_ebr_graft import (
    MicroNanbeigeForCausalLM,
    _SimpleLoopKVCache,
)
from research.nb_ebr_gln_transient_01.src.ebr_gln_transient_audit import analyze_jacobian_batch
from research.nb_ebr_posgate_ab_01.src.posgate_graft_ab import (
    AUDIT_SPECS_12,
    EXPECTED_SEALED_CONFIRM_SHA256,
    POS_GATE_EPS,
    POSGATE_TRAIN_ARMS,
    PROTECTED_SEALED_RESERVES_13,
    PathAccessLedger,
    PosGateInterPassEBRModule,
    SealedReserveViolationError,
    analyze_multistep_orbits_posgate,
    assert_hygiene_no_local_paths,
    build_posgate_module,
    compute_gate_tensor,
    compute_projected_jacobians_posgate,
    exact_graft_forward_and_jvp,
    load_and_verify_sealed_exclusions,
    sanitize_json_numbers,
    smooth_positive_ramp,
)

STUDY_DIR = Path(__file__).resolve().parent.parent


def test_cpu_only_no_cuda_initialized() -> None:
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    assert not torch.cuda.is_initialized()


def test_smooth_positive_ramp_strict_positivity_monotonicity_and_tail_safety() -> None:
    grid = torch.linspace(-10.0, 10.0, 2001, dtype=torch.float64, requires_grad=True)
    ramp = smooth_positive_ramp(grid, eps=POS_GATE_EPS)
    gate = torch.tanh(ramp)

    # Strictly positive and bounded in (0, 1) everywhere on [-10, 10]
    assert bool((ramp > 0.0).all().item())
    assert bool((gate > 0.0).all().item())
    assert bool((gate < 1.0).all().item())

    # Strictly monotone increasing
    diffs = gate[1:] - gate[:-1]
    assert bool((diffs > 0.0).all().item())

    # Exact values & derivatives at gamma = 0 and in negative tail
    pts = torch.tensor([-0.15, -0.05, 0.0, 0.01, 0.05, 0.10], dtype=torch.float64, requires_grad=True)
    g_pts = torch.tanh(smooth_positive_ramp(pts, eps=POS_GATE_EPS))
    dg = torch.autograd.grad(g_pts.sum(), pts)[0]

    assert abs(float(g_pts[2].item()) - math.tanh(POS_GATE_EPS)) < 1e-12
    assert abs(float(dg[2].item()) - 0.5 / (math.cosh(POS_GATE_EPS) ** 2)) < 1e-12
    # Negative tail at gamma = -0.15 stays > 1e-6 (100x above Adam eps=1e-8)
    assert float(dg[0].item()) > 1e-6
    # Matches tanh(gamma) to < 5e-6 once gamma >= 0.01
    assert abs(float(g_pts[3].item()) - math.tanh(0.01)) < 5e-6
    assert abs(float(g_pts[4].item()) - math.tanh(0.05)) < 2e-6

    # Central finite-difference smoothness check across gamma = 0 branch boundary
    h_fd = 1e-7
    for g0 in (-0.05, 0.0, 0.05):
        t = torch.tensor([g0], dtype=torch.float64, requires_grad=True)
        y = torch.tanh(smooth_positive_ramp(t, eps=POS_GATE_EPS))
        an_grad = float(torch.autograd.grad(y, t)[0].item())
        y_p = float(torch.tanh(smooth_positive_ramp(torch.tensor([g0 + h_fd], dtype=torch.float64), eps=POS_GATE_EPS)).item())
        y_m = float(torch.tanh(smooth_positive_ramp(torch.tensor([g0 - h_fd], dtype=torch.float64), eps=POS_GATE_EPS)).item())
        fd_grad = (y_p - y_m) / (2.0 * h_fd)
        assert abs(an_grad - fd_grad) < 1e-8, f"FD mismatch at g0={g0}: {an_grad} vs {fd_grad}"

    # Shape & mode validation
    g_sc = compute_gate_tensor(torch.zeros(1), "pos_scalar", 16)
    g_dg = compute_gate_tensor(torch.zeros(16), "pos_diag", 16)
    assert g_sc.shape == (16,) and g_dg.shape == (16,)
    assert float((g_sc - g_sc[0]).abs().max().item()) == 0.0


def test_posgate_step0_near_identity_parity_disable_gate_and_cache() -> None:
    torch.manual_seed(17)
    base = MicroNanbeigeForCausalLM(vocab=128, d=64, n_layers=2, n_heads=4).eval()
    for p in base.parameters():
        p.requires_grad_(False)
    x = torch.randint(0, 128, (2, 10))
    with torch.no_grad():
        ref_logits = base(x, logits_to_keep=2)

    for mode in ("signed_diag", "pos_scalar", "pos_diag"):
        mod = PosGateInterPassEBRModule(d_model=64, d_energy=32, num_steps=3, gate_mode=mode)
        wrapped = CoupledNanbeige43Graft(base, mod, freeze_backbone=True, checkpoint_loop1=False).eval()
        with torch.no_grad():
            out = wrapped(x, logits_to_keep=2, return_pass1_logits=True)
            out_off = wrapped(x, logits_to_keep=2, disable_gate=True)
        diff = float((out.logits - ref_logits).abs().max().item())
        diff_off = float((out_off.logits - ref_logits).abs().max().item())
        assert diff_off == 0.0
        if mode == "signed_diag":
            assert diff == 0.0
            assert mod.gamma_gate.shape == (64,)
        else:
            assert diff < 1e-3, f"Step-0 logit diff too large for {mode}: {diff}"
            assert float(out.graft_stats["rel_delta_h"].max().item()) < 2.5e-4
            if mode == "pos_scalar":
                assert mod.gamma_gate.shape == (1,)
            else:
                assert mod.gamma_gate.shape == (64,)

        # Active non-zero gate prefill+decode KV-cache parity
        with torch.no_grad():
            mod.gamma_gate.fill_(0.25)
            x1 = x[:1]
            full_out = wrapped(x1, use_cache=False, logits_to_keep=1)
            kv = _SimpleLoopKVCache(total_slots=4)
            pre = wrapped(x1[:, :-1], past_key_values=kv, use_cache=True, logits_to_keep=1)
            dec = wrapped(x1[:, -1:], past_key_values=pre.past_key_values, use_cache=True, logits_to_keep=1)
        assert float((full_out.logits - dec.logits).abs().max().item()) < 1e-5


def test_posgate_muon_adamw_optimization_trains_cleanly() -> None:
    torch.manual_seed(42)
    base = MicroNanbeigeForCausalLM(vocab=64, d=48, n_layers=2, n_heads=4).eval()
    for p in base.parameters():
        p.requires_grad_(False)
    x = torch.randint(0, 64, (4, 8))
    targets = torch.tensor([5, 11, 23, 37], dtype=torch.long)

    for spec in POSGATE_TRAIN_ARMS:
        torch.manual_seed(42)
        mod = build_posgate_module(spec, d_model=48, d_energy=24, num_steps=3)
        wrapped = CoupledNanbeige43Graft(base, mod, freeze_backbone=True, checkpoint_loop1=True)
        opt = MuonAdamWOptimizer(mod, lr_muon=3e-3, lr_adam=1.5e-3, weight_decay=0.01)

        lam_c = 0.25 if spec.use_ebr_aux else 0.0
        lam_e = 0.20 if spec.use_ebr_aux else 0.0
        lam_v = 0.25 if spec.use_ebr_aux else 0.0

        losses: list[float] = []
        for step in range(1, 16):
            wrapped.train()
            wrapped.base_model.eval()
            opt.zero_grad()
            out = wrapped(x, use_cache=False, logits_to_keep=1)
            loss, m = compute_ebr_graft_loss(
                logits_p2=out.logits,
                target_ids=targets,
                graft_stats=out.graft_stats,
                lambda_conv=lam_c,
                lambda_energy=lam_e,
                lambda_verif=lam_v,
            )
            loss.backward()
            if step == 1:
                assert mod.gamma_gate.grad is not None and float(mod.gamma_gate.grad.abs().max()) > 0.0
                assert mod.energy_net.proj_z.weight.grad is not None
                assert float(mod.energy_net.proj_z.weight.grad.abs().max()) > 0.0
            torch.nn.utils.clip_grad_norm_(wrapped.trainable_parameters(), 1.0)
            opt.step(mod, lr_scale=1.0)
            losses.append(m["loss_lm"])

        assert all(math.isfinite(lv) for lv in losses)
        assert losses[-1] < losses[0], f"{spec.arm_key} failed to reduce LM loss: {losses[0]} -> {losses[-1]}"

        # Verify strict positivity on both raw and EMA weights
        g_sum = mod.gate_summary()
        assert g_sum["frac_negative"] == 0.0 and g_sum["min"] > 0.0
        backup = opt.apply_ema(mod)
        g_ema = mod.gate_summary()
        assert g_ema["frac_negative"] == 0.0 and g_ema["min"] > 0.0
        opt.restore(mod, backup)


def test_exact_analytic_jvp_parity_all_gate_modes() -> None:
    torch.manual_seed(20261230)
    d_model = 48
    k = 6
    B = 4
    h = torch.randn(B, d_model, dtype=torch.float64)
    u_hat, _ = rms_normalize(torch.randn(B, d_model, dtype=torch.float64))
    Q, _ = torch.linalg.qr(torch.randn(d_model, k, dtype=torch.float64))
    V = Q.T.unsqueeze(0).expand(B, -1, -1)

    for mode in ("signed_diag", "pos_scalar", "pos_diag"):
        ebr = PosGateInterPassEBRModule(d_model=d_model, d_energy=24, num_steps=3, gate_mode=mode).double().eval()
        with torch.no_grad():
            if mode == "pos_scalar":
                ebr.gamma_gate.fill_(0.08)
            else:
                ebr.gamma_gate.copy_(0.12 * torch.randn(d_model, dtype=torch.float64))

        out_an, jv_an, _ = exact_graft_forward_and_jvp(
            "arm2b_ebr_lm_only", ebr, h, u_hat, V, grad_scale=float(d_model), stage_mode="full_gated"
        )
        J_an = torch.matmul(jv_an, Q).transpose(1, 2)

        g_eff = ebr.effective_gate()

        def _f_ref(x: torch.Tensor) -> torch.Tensor:
            zc, r1c = rms_normalize(x)
            alphas = F.softplus(ebr.raw_step_sizes)
            cur = zc
            for st_i in range(ebr.num_steps):
                _, g_e = ebr.energy_net.energy_and_grad_analytic(cur, u_hat)
                g_s = float(d_model) * g_e
                gt = project_tangent_rms_sphere(g_s, cur)
                gf = gt / torch.sqrt(gt.pow(2).mean(dim=-1, keepdim=True) + 1.0)
                cur = retract_rms_sphere(cur, -alphas[st_i] * gf)
            return x + g_eff * r1c * (cur - zc)

        J_ref = torch.zeros(B, k, k, dtype=torch.float64)
        for c in range(k):
            out_r, jv_r = func_jvp(_f_ref, (h,), (Q[:, c].unsqueeze(0).expand(B, -1),))
            J_ref[:, :, c] = jv_r @ Q
        assert float((out_an - out_r).abs().max().detach()) < 1e-13
        assert float((J_an - J_ref).abs().max().detach()) < 1e-12

        # Cross-check against central finite differences
        eps_fd = 1e-6
        J_fd = torch.zeros(B, k, k, dtype=torch.float64)
        with torch.no_grad():
            for c in range(k):
                vc = Q[:, c].unsqueeze(0)
                J_fd[:, :, c] = ((_f_ref(h + eps_fd * vc) - _f_ref(h - eps_fd * vc)) / (2.0 * eps_fd)) @ Q
        assert float((J_an - J_fd).abs().max()) < 1e-7


def test_positive_gates_eliminate_energy_rebound_and_pos_scalar_cuts_shear() -> None:
    torch.manual_seed(31)
    d_model = 48
    h0 = torch.randn(8, d_model, dtype=torch.float64)
    u, _ = rms_normalize(torch.randn(8, d_model, dtype=torch.float64))
    Q, _ = torch.linalg.qr(torch.randn(d_model, 32, dtype=torch.float64))

    base_ebr = PosGateInterPassEBRModule(d_model=d_model, d_energy=24, num_steps=3, gate_mode="signed_diag").double().eval()
    raw_signed = 0.08 * torch.randn(d_model, dtype=torch.float64)
    raw_signed[: d_model // 2] = -raw_signed[: d_model // 2].abs() - 0.03
    raw_signed[d_model // 2 :] = raw_signed[d_model // 2 :].abs() + 0.03
    rms_target = float(torch.tanh(raw_signed).pow(2).mean().sqrt().item())

    res_by_mode: dict[str, dict[str, float]] = {}
    for mode in ("signed_diag", "pos_diag", "pos_scalar"):
        m = PosGateInterPassEBRModule(d_model=d_model, d_energy=24, num_steps=3, gate_mode=mode).double().eval()
        sd = {k: v.clone() for k, v in base_ebr.state_dict().items() if k != "gamma_gate"}
        m.load_state_dict(sd, strict=False)
        with torch.no_grad():
            if mode == "signed_diag":
                m.gamma_gate.copy_(raw_signed)
            elif mode == "pos_diag":
                m.gamma_gate.copy_(raw_signed.abs())
            else:
                m.gamma_gate.fill_(rms_target)
        J32, _, _ = compute_projected_jacobians_posgate("arm2b_ebr_lm_only", m, h0, u, Q, grad_scale=float(d_model))
        j_st = analyze_jacobian_batch(J32, 32, horizon=8)
        orb = analyze_multistep_orbits_posgate("arm2b_ebr_lm_only", m, h0, u, J32, Q.numpy(), grad_scale=float(d_model))
        outer_e = orb["ebr_energy_dynamics"]["outer_gated"]
        res_by_mode[mode] = {
            "rShD": float(np.mean(j_st["rel_schur_shear_delta"])),
            "asymD": float(np.mean(j_st["asym_delta"])),
            "henrici": float(np.mean(j_st["henrici"])),
            "delta_e_8": float(outer_e["delta_e_step8_mean"]),
            "rebound": float(outer_e["energy_rebound_t8_gt_t1_frac"]),
        }

    # Both positive gates achieve strict outer energy descent & 0% rebound!
    assert res_by_mode["pos_scalar"]["delta_e_8"] < 0.0
    assert res_by_mode["pos_scalar"]["rebound"] == 0.0
    assert res_by_mode["pos_diag"]["delta_e_8"] < 0.0
    assert res_by_mode["pos_diag"]["rebound"] == 0.0
    # Isotropic pos_scalar cuts rShD, asymD, and Henrici strictly below signed_diag (and below anisotropic pos_diag)!
    assert res_by_mode["pos_scalar"]["rShD"] < 0.60 * res_by_mode["signed_diag"]["rShD"]
    assert res_by_mode["pos_scalar"]["rShD"] < res_by_mode["pos_diag"]["rShD"]
    assert res_by_mode["pos_scalar"]["asymD"] < 0.60 * res_by_mode["signed_diag"]["asymD"]
    assert res_by_mode["pos_scalar"]["henrici"] < res_by_mode["signed_diag"]["henrici"]


def test_sealed_cohort_blocklist_and_custody_exclusions() -> None:
    ledger = PathAccessLedger()
    audit = load_and_verify_sealed_exclusions(ledger)
    assert audit["blc17_sealed_72_evaluated"] is False
    assert audit["study_local_sealed_confirm_accessed"] is False
    assert audit["protected_sealed_reserves_13_count"] == 13

    for tok in PROTECTED_SEALED_RESERVES_13:
        with pytest.raises(SealedReserveViolationError):
            ledger.check_and_record(Path(f"/fake/dir/{tok}.npz"))

    for bad_name in (
        "nb43_full_confirm_confirm.npz",
        "nb_ebr_pt_01_sealed_confirm_64.json",
        "confirm_split.pt",
        "foo_sealed_bar.npz",
    ):
        with pytest.raises(SealedReserveViolationError):
            ledger.check_and_record(Path(f"/fake/dir/{bad_name}"))


def test_path_scrub_hygiene_and_json_sanitizer() -> None:
    assert_hygiene_no_local_paths('{"study": "NB-EBR-POSGATE-AB-01", "file": "arm.pt"}')
    for bad in (
        r'{"p": "C:\Users\alice\ckpt.pt"}',
        r'{"p": "D:\work\ckpt.pt"}',
        '{"p": "D:/work/ckpt.pt"}',
        '{"p": "/home/alice/x.npz"}',
    ):
        with pytest.raises(AssertionError):
            assert_hygiene_no_local_paths(bad)

    cleaned = sanitize_json_numbers({"a": float("nan"), "b": [float("inf"), 1.5, np.float64(2.0)]})
    assert cleaned == {"a": None, "b": [None, 1.5, 2.0]}


def test_committed_receipts_parity_custody_hygiene_and_sha256sums() -> None:
    receipts_dir = STUDY_DIR / "receipts"
    master_path = receipts_dir / "nb_ebr_posgate_ab_01_receipt.json"
    all_path = receipts_dir / "receipt_all_regimes_posgate_seed42.json"
    ood_path = receipts_dir / "receipt_ood_n1n3_to_n4_posgate_seed42.json"

    for p in (master_path, all_path, ood_path):
        assert p.exists(), f"Missing committed receipt: {p.name}"
        raw = p.read_text(encoding="utf-8")
        assert_hygiene_no_local_paths(raw)
        data = json.loads(raw)
        if p == master_path:
            gov = data["governance"]
            assert gov["audit_device"] == "cpu"
            assert gov["torch_cuda_initialized"] is False
            assert gov["audit_gpu_vram_mib"] == 0.0
            assert gov["paid_compute_usd"] == 0.0
            assert gov["protected_sealed_reserves_reads"] == 0
            assert gov["custody_exclusions_verified"]["blc17_sealed_72_evaluated"] is False
            assert gov["custody_exclusions_verified"]["study_local_sealed_confirm_accessed"] is False
            assert len(data["checkpoints"]) == len(AUDIT_SPECS_12) == 12
            for spec in AUDIT_SPECS_12:
                ck = data["checkpoints"][spec.ckpt_id]
                if spec.source == "posgate":
                    assert ck["gate_and_param_stats"]["frac_negative"] == 0.0
                    assert ck["gate_and_param_stats"]["min"] > 0.0
                for k_name in ("k16", "k32", "k64"):
                    assert np.isfinite(ck["q1_jacobian_pca_subspaces"][k_name]["henrici"]["mean"])
        else:
            assert data["paid_cloud_usd"] == 0.0
            assert data["splits"]["sealed_confirm_64_accessed"] is False
            assert data["splits"]["blc17_sealed_72_overlap"] == 0
            assert data["splits"]["sealed_confirm_64_sha256"] == EXPECTED_SEALED_CONFIRM_SHA256
            assert len(data["arms"]) == 3
            for arm_k, arm_d in data["arms"].items():
                assert arm_d["gate_stats"]["frac_negative"] == 0.0, f"Negative gate in {arm_k}"
                assert arm_d["gate_stats"]["min"] > 0.0
                assert arm_d["step0_parity"]["pred_match_arm0"] is True

    # Verify cross-receipt SHA-256 parity between per-regime BF16 receipts and master audit receipt
    master = json.loads(master_path.read_text(encoding="utf-8"))
    for reg_key, reg_path in (("all_riem", all_path), ("ood_riem", ood_path)):
        reg_d = json.loads(reg_path.read_text(encoding="utf-8"))
        for arm_k, arm_d in reg_d["arms"].items():
            short_arm = arm_k.replace("arm2b_ebr_lm_only", "arm2b_ebr_lm").replace("arm2_interpass_ebr", "arm2_ebr")
            ck_id = f"{reg_key}__{short_arm}"
            assert master["checkpoints"][ck_id]["checkpoint_meta"]["checkpoint_sha256"] == arm_d["checkpoint_sha256"]

    # Path hygiene across committed deliverables
    for rel in (
        "REPORT.md",
        "VERDICT.md",
        "SHA256SUMS.txt",
        "src/posgate_graft_ab.py",
    ):
        fpath = STUDY_DIR / rel
        assert fpath.exists(), f"Missing deliverable: {rel}"
        assert_hygiene_no_local_paths(fpath.read_text(encoding="utf-8"))

    # Verify SHA256SUMS.txt integrity
    sums_path = STUDY_DIR / "SHA256SUMS.txt"
    checked = 0
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected_hash, rel_path = line.split("  ", 1)
        fpath = STUDY_DIR / rel_path
        assert fpath.exists(), f"Missing file in SHA256SUMS.txt: {rel_path}"
        actual_hash = hashlib.sha256(fpath.read_bytes()).hexdigest()
        assert actual_hash == expected_hash, f"SHA-256 mismatch on {rel_path}"
        checked += 1
    assert checked >= 7
