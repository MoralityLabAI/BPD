"""Unit tests for Stage E translators and Stage F PTO displacement projection."""

import torch
import torch.nn as nn

from translators import (
    build_all_translators,
    fit_error_probe_and_incremental_value,
    make_matched_dose_random_delta,
)
from pto_optimizer import (
    EntropyRegulatedTempField,
    SphericalZonePartition,
    build_protected_subspace,
    fold_ridge_head,
    sample_random_orthonormal_subspace,
    step_with_displacement_projection,
)


def test_translators_and_error_probe():
    torch.manual_seed(0)
    x = torch.randn(80, 64)
    w_true = torch.randn(64, 64) * 0.1
    # Orthogonalize true map roughly
    q, _ = torch.linalg.qr(w_true)
    y = x @ q + 0.05 * torch.randn(80, 64)
    right = y[:, 0] > 0
    tr = build_all_translators(x[:60], y[:60], right[:60], rank=16, lam=1.0)
    assert set(tr.keys()) == {"ridge", "low_rank", "bpd_subspace", "gated_mlp", "procrustes"}
    for name, mod in tr.items():
        pred = mod(x[60:])
        assert pred.shape == (20, 64), f"{name} bad shape"

    delta = tr["ridge"](x[60:]) - y[60:]
    rnd = make_matched_dose_random_delta(delta, seed=1)
    torch.testing.assert_close(delta.norm(dim=-1), rnd.norm(dim=-1), atol=1e-4, rtol=1e-4)

    x_tr = torch.randn(120, 64)
    y_lbl_tr = (x_tr[:, 0] > 0).float()
    x_ev = torch.randn(60, 64)
    y_lbl_ev = (x_ev[:, 0] > 0).float()
    probe = fit_error_probe_and_incremental_value(
        x_goblin=torch.randn(120, 8),
        x_voltron=x_tr[:, :8],
        y_correct=y_lbl_tr,
        x_goblin_eval=torch.randn(60, 8),
        x_voltron_eval=x_ev[:, :8],
        y_correct_eval=y_lbl_ev,
        lam=1.0,
    )
    assert probe["incremental_auroc_over_goblin"] > 0.1, probe


def test_pto_displacement_projection_zeros_protected_activation_drift():
    torch.manual_seed(42)
    # Make genuine rank-8 traces in R^32
    basis_true, _ = torch.linalg.qr(torch.randn(32, 8))
    h_prot = torch.randn(64, 8) @ basis_true.T
    u_p, expl = build_protected_subspace(h_prot, rank=8)
    assert expl[-1] > 0.999

    layer = nn.Linear(32, 16, bias=False)
    w0 = layer.weight.detach().clone()
    y_prot0 = h_prot @ w0.T

    opt = torch.optim.AdamW(layer.parameters(), lr=1e-2, weight_decay=0.1)
    x_target = torch.randn(16, 32)
    for _ in range(5):
        opt.zero_grad()
        loss = (layer(x_target) - 1.0).pow(2).mean()
        loss.backward()
        stats = step_with_displacement_projection(opt, [layer.weight], u_p, mode="hard_proj")
        assert stats.prot_disp_after == 0.0

    y_prot1 = h_prot @ layer.weight.detach().T
    drift = (y_prot1 - y_prot0).abs().max().item()
    assert drift < 1e-5, f"Hard displacement projection leaked {drift} onto protected subspace!"

    # Also test spherical zones, temperature field, random control, and ridge folding
    zones = SphericalZonePartition.fit(h_prot, n_zones=4)
    idx, sim = zones.zone_proximity(h_prot)
    assert idx.shape == (64,) and sim.max() <= 1.0001
    temp = EntropyRegulatedTempField(32)
    torch.testing.assert_close(temp(h_prot).mean(), torch.tensor(1.0), atol=1e-5, rtol=1e-5)
    u_rnd = sample_random_orthonormal_subspace(32, 8, seed=7)
    torch.testing.assert_close(u_rnd.T @ u_rnd, torch.eye(8), atol=1e-5, rtol=1e-5)
    folded = fold_ridge_head(w0, torch.randn(40, 32), torch.randn(40, 16), subspace_perp_basis=u_p, lam=10.0)
    assert ((folded - w0) @ u_p).abs().max().item() < 1e-5


if __name__ == "__main__":
    test_translators_and_error_probe()
    test_pto_displacement_projection_zeros_protected_activation_drift()
    print("PASS: all Stage E & F unit tests")
