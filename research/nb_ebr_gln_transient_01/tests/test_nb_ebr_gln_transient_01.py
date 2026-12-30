"""CPU-Only Unit & Receipt Integrity Tests for NB-EBR-GLN-TRANSIENT-01.

Verifies:
  1. Strict CPU-only execution (`CUDA_VISIBLE_DEVICES=""`, `not torch.cuda.is_initialized()`).
  2. Machine-precision (`< 1e-12`) parity of exact vectorized analytic JVP vs `torch.func.jvp`
     and central finite differences for both `OrdinaryInterPassMLP` and `InterPassEBRModule`
     across all 5 mechanistic stages and gradient scales.
  3. Exact zero non-normality (`Henrici = 0`, `asym = 0`) of Stage-0 unconstrained gradient descent.
  4. Exact Schur shift invariance and Jordan-shear transient overshoot under contractive rho < 1.
  5. Exact discrete p-curvature Psi_1 = 0, Psi_p = 0 on identity/linear maps, Psi_p > 0 on nonlinear.
  6. Exact O(d) gauge & column-permutation invariance of BPD #460 `continuous_dist_at`.
  7. Mechanical blocking of all 13 `PROTECTED_SEALED_RESERVES_13`, `sealed_cohort_exclusions.json`
     reserves, and `*confirm*` / `*_sealed*` paths.
  8. Automated local-path hygiene scrubber.
  9. Deterministic AUROC, Holm-Bonferroni, and paired root-cluster bootstrap inference.
 10. Committed receipt schema, custody, zero-path hygiene, and `SHA256SUMS.txt` integrity.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch.func import jvp as func_jvp

from research.nb_ebr_graft_01.src.nanbeige43_ebr_graft import (
    InterPassEBRModule,
    OrdinaryInterPassMLP,
    project_tangent_rms_sphere,
    retract_rms_sphere,
    rms_normalize,
)
from research.nb_ebr_gln_transient_01.src.ebr_gln_transient_audit import (
    CHECKPOINT_SPECS,
    PROTECTED_SEALED_RESERVES_13,
    PathAccessLedger,
    SealedReserveViolationError,
    analyze_jacobian_batch,
    analyze_multistep_orbits,
    assert_hygiene_no_local_paths,
    binary_auroc,
    compute_projected_jacobians,
    continuous_dist_at,
    exact_ebr_forward_and_jvp,
    exact_mlp_forward_and_jvp,
    holm_bonferroni,
    load_and_verify_sealed_exclusions,
    paired_root_mean_contrasts,
)

STUDY_DIR = Path(__file__).resolve().parent.parent


def test_cpu_only_no_cuda_initialized() -> None:
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    assert not torch.cuda.is_initialized()


def test_exact_analytic_jvp_vs_torch_func_jvp_and_central_fd() -> None:
    torch.manual_seed(20261230)
    d_model = 48
    k = 6
    B = 4
    h = torch.randn(B, d_model, dtype=torch.float64)
    hm = torch.randn(B, d_model, dtype=torch.float64)
    u_hat, _ = rms_normalize(hm)
    z0, _ = rms_normalize(h)
    Q, _ = torch.linalg.qr(torch.randn(d_model, k, dtype=torch.float64))
    V = Q.T.unsqueeze(0).expand(B, -1, -1)

    # 1. OrdinaryInterPassMLP (active non-zero gate, both full_gated and ungated_sphere_core)
    mlp = OrdinaryInterPassMLP(d_model=d_model, d_bottleneck=24).double().eval()
    with torch.no_grad():
        mlp.gamma_gate.copy_(0.15 * torch.randn(d_model, dtype=torch.float64))

    for ungated in (False, True):
        inp = z0 if ungated else h
        out_an, jv_an = exact_mlp_forward_and_jvp(mlp, inp, u_hat, V, ungated_sphere_core=ungated)
        J_an = torch.matmul(jv_an, Q).transpose(1, 2)

        def _f_mlp(x: torch.Tensor) -> torch.Tensor:
            if ungated:
                zc = x
                r1c = torch.ones((x.shape[0], 1), dtype=x.dtype)
            else:
                zc, r1c = rms_normalize(x)
            a = F.silu(mlp.down_z(zc) + mlp.down_u(u_hat))
            b = F.silu(mlp.mid(a))
            d0 = mlp.up(b)
            dd = d0 / torch.sqrt(d0.pow(2).mean(dim=-1, keepdim=True) + 1.0)
            if ungated:
                return zc + dd
            return x + torch.tanh(mlp.gamma_gate) * r1c * dd

        J_ref = torch.zeros(B, k, k, dtype=torch.float64)
        for c in range(k):
            out_r, jv_r = func_jvp(_f_mlp, (inp,), (Q[:, c].unsqueeze(0).expand(B, -1),))
            J_ref[:, :, c] = jv_r @ Q
        assert float((out_an - out_r).abs().max().detach()) < 1e-13
        assert float((J_an - J_ref).abs().max().detach()) < 1e-12

    # 2. InterPassEBRModule across all 5 mechanistic stages & both grad_scales
    ebr = InterPassEBRModule(d_model=d_model, d_energy=24, num_steps=3).double().eval()
    with torch.no_grad():
        ebr.gamma_gate.copy_(0.12 * torch.randn(d_model, dtype=torch.float64))

    for grad_scale in (1.0, float(d_model)):
        for stage in ("unconstrained_1step", "spherical_1step", "spherical_kstep", "isotropic_gate", "full_gated"):
            inp = z0 if stage in ("unconstrained_1step", "spherical_1step", "spherical_kstep") else h
            out_an, jv_an, _ = exact_ebr_forward_and_jvp(
                ebr, inp, u_hat, V, grad_scale=grad_scale, stage_mode=stage
            )
            J_an = torch.matmul(jv_an, Q).transpose(1, 2)

            def _f_ebr(x: torch.Tensor) -> torch.Tensor:
                if stage in ("unconstrained_1step", "spherical_1step", "spherical_kstep"):
                    zc = x
                    r1c = torch.ones((x.shape[0], 1), dtype=x.dtype)
                else:
                    zc, r1c = rms_normalize(x)
                n_s = 1 if stage in ("unconstrained_1step", "spherical_1step") else 3
                alphas = F.softplus(ebr.raw_step_sizes)
                cur = zc
                for st_i in range(n_s):
                    _, g_e = ebr.energy_net.energy_and_grad_analytic(cur, u_hat)
                    g_s = float(grad_scale) * g_e
                    if stage == "unconstrained_1step":
                        cur = cur - alphas[st_i] * g_s
                    else:
                        gt = project_tangent_rms_sphere(g_s, cur)
                        gf = gt / torch.sqrt(gt.pow(2).mean(dim=-1, keepdim=True) + 1.0)
                        cur = retract_rms_sphere(cur, -alphas[st_i] * gf)
                if stage in ("unconstrained_1step", "spherical_1step", "spherical_kstep"):
                    return cur
                if stage == "isotropic_gate":
                    g_use = torch.full_like(ebr.gamma_gate, float(torch.tanh(ebr.gamma_gate).abs().mean()))
                else:
                    g_use = torch.tanh(ebr.gamma_gate)
                return x + g_use * r1c * (cur - zc)

            J_ref = torch.zeros(B, k, k, dtype=torch.float64)
            for c in range(k):
                out_r, jv_r = func_jvp(_f_ebr, (inp,), (Q[:, c].unsqueeze(0).expand(B, -1),))
                J_ref[:, :, c] = jv_r @ Q
            assert float((out_an - out_r).abs().max().detach()) < 1e-13
            assert float((J_an - J_ref).abs().max().detach()) < 1e-12

            # Cross-check against central finite differences on full_gated
            if stage == "full_gated":
                eps = 1e-6
                J_fd = torch.zeros(B, k, k, dtype=torch.float64)
                with torch.no_grad():
                    for c in range(k):
                        vc = Q[:, c].unsqueeze(0)
                        J_fd[:, :, c] = ((_f_ebr(inp + eps * vc) - _f_ebr(inp - eps * vc)) / (2.0 * eps)) @ Q
                assert float((J_an - J_fd).abs().max()) < 1e-7


def test_unconstrained_1step_ebr_has_zero_nonnormality() -> None:
    torch.manual_seed(7)
    d_model = 32
    ebr = InterPassEBRModule(d_model=d_model, d_energy=16, num_steps=3).double().eval()
    z = torch.randn(5, d_model, dtype=torch.float64)
    u, _ = rms_normalize(torch.randn(5, d_model, dtype=torch.float64))
    Q, _ = torch.linalg.qr(torch.randn(d_model, 12, dtype=torch.float64))
    J, _, _ = compute_projected_jacobians(
        "arm2_interpass_ebr", ebr, z, u, Q, grad_scale=float(d_model), stage_mode="unconstrained_1step"
    )
    st = analyze_jacobian_batch(J, 12, horizon=8)
    assert float(np.max(st["henrici"])) < 1e-11
    assert float(np.max(st["rel_schur_shear"])) < 1e-11
    assert float(np.max(st["asym_delta"])) < 1e-11


def test_schur_shift_invariance_and_transient_overshoot_synthetic() -> None:
    A_normal = np.diag([0.8, 0.7, 0.6, 0.5])
    A_shear = np.array(
        [
            [0.8, 3.0, 0.0, 0.0],
            [0.0, 0.8, 0.0, 0.0],
            [0.0, 0.0, 0.6, 0.0],
            [0.0, 0.0, 0.0, 0.5],
        ],
        dtype=np.float64,
    )
    A_shifted = np.eye(4) + A_shear
    res = analyze_jacobian_batch(np.stack([A_normal, A_shear, A_shifted], axis=0), 4, horizon=12)

    assert res["henrici"][0] < 1e-12
    assert abs(res["henrici"][1] - 3.0) < 1e-10
    # Exact shift invariance of Henrici & Schur nilpotent norm: Delta_F(I + A) == Delta_F(A)
    assert abs(res["henrici"][2] - res["henrici"][1]) < 1e-10
    assert abs(res["n_frob"][2] - res["n_frob"][1]) < 1e-10
    # Strictly contractive rho = 0.8 < 1 yet transient amplification max_t ||A^t||_2 > 1!
    assert abs(res["rho"][1] - 0.8) < 1e-10
    assert res["contractive_frac"][1] == 1.0
    assert res["max_Jt_norm_1_12"][1] > 2.5
    assert res["contractive_amp_frac"][1] == 1.0
    assert res["overshoot_clamped"][1] > 2.5


def test_discrete_p_curvature_properties_zero_gate_vs_active() -> None:
    torch.manual_seed(13)
    d_model = 48
    h0 = torch.randn(6, d_model, dtype=torch.float64)
    u, _ = rms_normalize(torch.randn(6, d_model, dtype=torch.float64))
    Q, _ = torch.linalg.qr(torch.randn(d_model, 32, dtype=torch.float64))

    # Zero-gate module is exact identity -> Psi_p == 0 for all p!
    ebr_zero = InterPassEBRModule(d_model=d_model, d_energy=24, num_steps=3).double().eval()
    J_z, _, _ = compute_projected_jacobians("arm2_interpass_ebr", ebr_zero, h0, u, Q, grad_scale=float(d_model))
    orb_z = analyze_multistep_orbits("arm2_interpass_ebr", ebr_zero, h0, u, J_z, Q.numpy(), grad_scale=float(d_model))
    for p in (1, 2, 3, 4, 6, 8):
        assert orb_z["by_p"][str(p)]["psi_ambient_mean"] == 0.0

    # Active gate -> Psi_1 == 0 identically, Psi_8 > 0 strictly, isotropic gate drops energy monotonically!
    ebr_act = InterPassEBRModule(d_model=d_model, d_energy=24, num_steps=3).double().eval()
    with torch.no_grad():
        ebr_act.gamma_gate.copy_(0.15 * torch.randn(d_model, dtype=torch.float64))
    J_a, _, _ = compute_projected_jacobians("arm2_interpass_ebr", ebr_act, h0, u, Q, grad_scale=float(d_model))
    orb_a = analyze_multistep_orbits("arm2_interpass_ebr", ebr_act, h0, u, J_a, Q.numpy(), grad_scale=float(d_model))
    assert orb_a["by_p"]["1"]["psi_ambient_mean"] < 1e-12
    assert orb_a["by_p"]["8"]["psi_ambient_mean"] > 0.0
    assert orb_a["ebr_energy_dynamics"]["inner_spherical_ungated"]["delta_e_step8_mean"] < 0.0
    assert orb_a["ebr_energy_dynamics"]["stage3_positive_isotropic_gate"]["delta_e_step8_mean"] < 0.0


def test_continuous_dist_at_o_d_gauge_and_permutation_invariance() -> None:
    rng = np.random.default_rng(42)
    d = 32
    A = rng.normal(size=(d, 4))
    B = rng.normal(size=(d, 4))
    Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    perm_a = rng.permutation(4)
    perm_b = rng.permutation(4)

    d_orig = continuous_dist_at(A, B)
    d_rot = continuous_dist_at(Q @ A[:, perm_a], Q @ B[:, perm_b])
    assert abs(d_orig - d_rot) < 1e-12
    assert continuous_dist_at(A, A) < 1e-12

    # Rank-1 exact trigonometric identity: distAt(x, y) == 2 * sin^2(theta)
    x = rng.normal(size=(d, 1))
    y = rng.normal(size=(d, 1))
    cos_t = float((x.T @ y).item()) / (float(np.linalg.norm(x)) * float(np.linalg.norm(y)))
    expected = 2.0 * (1.0 - cos_t ** 2)
    assert abs(continuous_dist_at(x, y) - expected) < 1e-12


def test_sealed_reserve_ledger_blocks_all_13_reserves_and_confirm_paths() -> None:
    ledger = PathAccessLedger()
    audit = load_and_verify_sealed_exclusions(ledger)
    assert audit["blc17_sealed_72_evaluated"] is False
    assert audit["study_local_sealed_confirm_accessed"] is False
    assert audit["protected_sealed_reserves_13_count"] == 13

    for tok in PROTECTED_SEALED_RESERVES_13:
        with pytest.raises(SealedReserveViolationError):
            ledger.check_and_record(Path(f"/fake/dir/{tok}.npz"))

    for forbidden_name in (
        "nb43_full_confirm_confirm.npz",
        "nb_ebr_pt_01_sealed_confirm_64.json",
        "my_sealed_split.pt",
        "confirm_unseen_eval.npz",
    ):
        with pytest.raises(SealedReserveViolationError):
            ledger.check_and_record(Path(f"/fake/dir/{forbidden_name}"))


def test_hygiene_path_scrub_rejects_local_paths() -> None:
    assert_hygiene_no_local_paths('{"file": "arm1_all_regimes.pt", "uri": "https://github.com/MoralityLabAI/BPD"}')
    for bad in (
        r'{"path": "C:\Users\alice\file.pt"}',
        r'{"path": "D:\work\ckpt.pt"}',
        '{"path": "D:/work/ckpt.pt"}',
        '{"path": "/home/alice/data.npz"}',
    ):
        with pytest.raises(AssertionError):
            assert_hygiene_no_local_paths(bad)


def test_bootstrap_holm_and_auroc_exactness() -> None:
    y = np.array([0, 0, 1, 1, 0, 1, 0, 1], dtype=np.int64)
    assert binary_auroc(y, y.astype(np.float64)) == 1.0
    assert binary_auroc(y, 1.0 - y.astype(np.float64)) == 0.0
    assert binary_auroc(y, np.ones_like(y, dtype=np.float64)) == 0.5

    adj = holm_bonferroni([0.001, 0.02, 0.04, 0.5])
    assert adj == pytest.approx([0.004, 0.06, 0.08, 0.5])

    rng = np.random.default_rng(7)
    roots = np.repeat(np.arange(40), 4)
    a = rng.normal(loc=1.5, scale=0.2, size=160)
    b = rng.normal(loc=1.0, scale=0.2, size=160)
    c1 = paired_root_mean_contrasts({"a": a, "b": b}, roots, [("a_vs_b", "a", "b")], n_boot=500, seed=99)
    c2 = paired_root_mean_contrasts({"a": a, "b": b}, roots, [("a_vs_b", "a", "b")], n_boot=500, seed=99)
    assert c1 == c2
    assert c1[0]["verdict"] == "HIGHER_SIG"


def test_committed_receipt_schema_custody_hygiene_and_sha256sums() -> None:
    receipt_path = STUDY_DIR / "receipts" / "nb_ebr_gln_transient_01_receipt.json"
    assert receipt_path.exists(), "Missing committed audit receipt"
    raw = receipt_path.read_text(encoding="utf-8")
    assert_hygiene_no_local_paths(raw)
    data = json.loads(raw)

    gov = data["governance"]
    assert gov["device"] == "cpu"
    assert gov["torch_cuda_initialized"] is False
    assert gov["gpu_vram_mib"] == 0.0
    assert gov["paid_compute_usd"] == 0.0
    assert gov["protected_sealed_reserves_reads"] == 0
    assert gov["custody_exclusions_verified"]["blc17_sealed_72_evaluated"] is False
    assert gov["custody_exclusions_verified"]["study_local_sealed_confirm_accessed"] is False

    # All 9 checkpoints present with complete Q1/Q2/Q3/Q4 blocks
    assert len(data["checkpoints"]) == 9
    for spec in CHECKPOINT_SPECS:
        ck = data["checkpoints"][spec.ckpt_id]
        for k_name in ("k16", "k32", "k64"):
            assert k_name in ck["q1_jacobian_pca_subspaces"]
            assert np.isfinite(ck["q1_jacobian_pca_subspaces"][k_name]["henrici"]["mean"])
        for p_str in ("1", "2", "3", "4", "6", "8"):
            assert p_str in ck["q2_multistep_pcurvature_orbits"]["by_p"]
        assert "dist_at" in ck["q3_hn_distat_dark_fiber"]
        assert "dark_fiber_vs_readout" in ck["q3_hn_distat_dark_fiber"]
        assert "terminal_failure" in ck["q4_nb43_dev_1d_failure_auroc"]
        assert "premature_convergence" in ck["q4_nb43_dev_1d_failure_auroc"]

    # Path hygiene across committed deliverables
    for rel in (
        "REPORT.md",
        "VERDICT.md",
        "SHA256SUMS.txt",
        "src/ebr_gln_transient_audit.py",
        "tests/test_nb_ebr_gln_transient_01.py",
    ):
        fpath = STUDY_DIR / rel
        assert fpath.exists(), f"Missing deliverable: {rel}"
        text = fpath.read_text(encoding="utf-8")
        if rel != "tests/test_nb_ebr_gln_transient_01.py":
            assert_hygiene_no_local_paths(text)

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
    assert checked >= 5
