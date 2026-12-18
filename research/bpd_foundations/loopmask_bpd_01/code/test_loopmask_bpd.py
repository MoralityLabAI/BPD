"""Unit & invariant tests for LoopMask x Recinterp BPD co-integration."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from recinterp.loopmask_bridge import (  # noqa: E402
    ALL_TASKS,
    OOD_TASKS,
    TARGET_TASKS,
    LoopedTLConfig,
    LoopedTLTransformer,
    SequenceOODRouter,
    build_recurrent_circuit_suite,
    compute_ood_input_projectors,
    compute_tl_conflict_atlas,
    concat_task_splits,
    load_upstream_loopmask,
    run_bpd_adaptation_arm,
    run_caloopmask_arm,
    run_eap_ig_arm,
    run_edge_pruning_arm,
    run_random_matched_circuit_control,
    run_upstream_loopmask_arm,
)


def test_suite_strict_split_custody_and_determinism() -> None:
    s1 = build_recurrent_circuit_suite(seed=1234, n_train=80, n_val=30, n_check=30, n_test=40)
    s2 = build_recurrent_circuit_suite(seed=1234, n_train=80, n_val=30, n_check=30, n_test=40)
    assert s1.eval_contract_sha256 == s2.eval_contract_sha256
    for t in ALL_TASKS:
        ts = s1.tasks[t]
        test_prompts = {tuple(row) for row in ts.test[0][:, :13].tolist()}
        for split_name in ("train", "val", "check"):
            x, _y = getattr(ts, split_name)
            prompts = {tuple(row) for row in x[:, :13].tolist()}
            assert prompts.isdisjoint(test_prompts), f"Leakage in {t}/{split_name}"


def test_unroll_exact_parity_with_upstream_loopmask_and_causal_non_leakage() -> None:
    lm, prov = load_upstream_loopmask()
    assert len(prov["sha256"]) == 64

    torch.manual_seed(42)
    cfg = LoopedTLConfig(d_model=32, n_heads=2, d_head=16, d_mlp=64, n_phys_layers=2, n_visits=2)
    model = LoopedTLTransformer(cfg)
    suite = build_recurrent_circuit_suite(seed=77, n_train=32, n_val=16, n_check=16, n_test=16)
    tx, ty = suite.tasks["hop2_pointer"].val

    # 1. Parity WITHOUT adapters
    view_base = model.unroll_for_loopmask(use_adapters=False)
    g = lm.build_graph(view_base, "logits")
    m = lm.means(view_base, tx)
    all_e = torch.ones(len(g.edges))
    all_n = torch.ones(len(g.nodes))
    _, resid = lm.forward(view_base, g, m, tx, all_e, all_n)
    lm_logits = (resid @ view_base.unembed.W_U + view_base.unembed.b_U)[:, -2:-1, :]
    native_logits = model(tx, use_adapters=False)[:, -2:-1, :]
    max_err_base = float((lm_logits - native_logits).abs().max().item())
    assert max_err_base < 1e-5, f"Base unroll parity failed: {max_err_base}"

    # 2. Parity WITH visit-decoupled (Loop 0 != Loop 1) non-zero adapters!
    model.attach_bpd_adapters({"a0.h0": 4, "a2.h0": 4, "m1": 4, "m3": 4}, tied_physical=False, seed=9)
    # Zero-delta at step 0
    z_err = float((model(tx, use_adapters=True) - model(tx, use_adapters=False)).abs().max().item())
    assert z_err == 0.0, f"Expected exact 0.0 zero-delta init, got {z_err}"

    # Mutate B matrices to distinct non-zero values for Loop 0 vs Loop 1
    with torch.no_grad():
        for idx, p in enumerate(model.node_adapters.parameters()):
            p.add_(0.02 * (1 if idx % 2 == 0 else -1) * (1.0 + 0.1 * (idx % 5)))
    view_adapt = model.unroll_for_loopmask(use_adapters=True)
    m_adapt = lm.means(view_adapt, tx)
    _, resid_a = lm.forward(view_adapt, g, m_adapt, tx, all_e, all_n)
    lm_logits_a = (resid_a @ view_adapt.unembed.W_U + view_adapt.unembed.b_U)[:, -2:-1, :]
    native_logits_a = model(tx, use_adapters=True)[:, -2:-1, :]
    max_err_adapt = float((lm_logits_a - native_logits_a).abs().max().item())
    assert max_err_adapt < 1e-5, f"Adapted unroll parity failed: {max_err_adapt}"

    # 3. Strict causal non-leakage: altering tokens[:, -1] changes pos -2 logits by EXACTLY 0.0
    tx_corrupt = tx.clone()
    tx_corrupt[:, -1] = (tx_corrupt[:, -1] + 3) % cfg.d_vocab
    diff_last = float((model(tx, use_adapters=True)[:, -2, :] - model(tx_corrupt, use_adapters=True)[:, -2, :]).abs().max().item())
    assert diff_last == 0.0, f"Causal leakage from final answer token: {diff_last}"


def test_ood_nullspace_projector_preserves_ood_subspace() -> None:
    torch.manual_seed(11)
    cfg = LoopedTLConfig(d_model=32, n_heads=2, d_head=16, d_mlp=64, n_phys_layers=2, n_visits=2)
    model = LoopedTLTransformer(cfg)
    suite = build_recurrent_circuit_suite(seed=11, n_train=64, n_val=16, n_check=16, n_test=16)
    ood_x, _, _ = concat_task_splits(suite, OOD_TASKS, "train")
    projs, inter_proj = compute_ood_input_projectors(model, ood_x, energy_keep=0.95)
    assert len(projs) == cfg.n_layers * (cfg.n_heads + 1)
    P = projs["a0.h0"]
    # Verify idempotence & symmetry: P^2 == P and P == P^T
    assert float((P @ P - P).abs().max().item()) < 1e-5
    assert float((P - P.T).abs().max().item()) < 1e-5
    # Verify rank is >= 8 free dims
    assert int(round(float(torch.trace(P).item()))) >= 8
    assert float((inter_proj @ inter_proj - inter_proj).abs().max().item()) < 1e-5


def test_conflict_atlas_non_vanishing_at_100pct_confidence() -> None:
    """Logit-margin BPD Conflict Atlas must remain strictly non-zero/non-constant even at CE loss ~ 0."""
    torch.manual_seed(13)
    cfg = LoopedTLConfig(d_model=32, n_heads=2, d_head=16, d_mlp=64, n_phys_layers=2, n_visits=2)
    model = LoopedTLTransformer(cfg)
    # Blow up unembed scale by 100x so softmax saturates to 1.0 / 0.0 (cross-entropy gradient would vanish!)
    with torch.no_grad():
        model.unembed.W_U.mul_(100.0)
    suite = build_recurrent_circuit_suite(seed=13, n_train=32, n_val=16, n_check=16, n_test=16)
    ts = suite.tasks["ood_induct_copy"]
    atlas = compute_tl_conflict_atlas(model, ts.train[0], ts.train[1], batch_size=32)
    ga = [v["grad_act_score"] for v in atlas["node_scores"].values()]
    cf = [v["conflict_score"] for v in atlas["phys_conflict"].values()]
    assert max(ga) > 1e-3 and min(ga) < max(ga), f"Degenerate grad_act_score: {ga}"
    assert max(cf) > 1e-3 and min(cf) < max(cf), f"Degenerate conflict_score: {cf}"

    # Must also work when all base weights are frozen (requires_grad=False) with adapters attached!
    for p in model.parameters():
        p.requires_grad_(False)
    model.attach_bpd_adapters({"a0.h0": 2, "m1": 2}, seed=3)
    atlas_frozen = compute_tl_conflict_atlas(model, ts.train[0], ts.train[1], batch_size=32, use_adapters=True)
    assert max(v["grad_act_score"] for v in atlas_frozen["node_scores"].values()) > 1e-3


def test_end_to_end_parallel_and_cointegrated_cpu_smoke() -> None:
    torch.manual_seed(5)
    cfg = LoopedTLConfig(d_model=32, n_heads=2, d_head=16, d_mlp=64, n_phys_layers=2, n_visits=2)
    model = LoopedTLTransformer(cfg)
    suite = build_recurrent_circuit_suite(seed=5, n_train=64, n_val=24, n_check=24, n_test=24)

    ts = suite.tasks["hop2_pointer"]
    atlas = compute_tl_conflict_atlas(model, ts.train[0], ts.train[1], batch_size=32)
    assert len(atlas["node_scores"]) == 12
    assert len(atlas["phys_conflict"]) == 6

    # Smoke all 5 circuit methods with tiny budgets
    r_up = run_upstream_loopmask_arm(model, ts, floor=0.05, seed=0, mask_steps=15, retrain_steps=10, lambdas=(0.1, 0.3))
    r_ep = run_edge_pruning_arm(model, ts, floor=0.05, seed=0, mask_steps=15, lambdas=(0.1, 0.3))
    r_ig = run_eap_ig_arm(model, ts, floor=0.05, seed=0, ig_steps=2, n_batches=1)
    r_rn = run_random_matched_circuit_control(model, ts, target_n_nodes=max(2, r_up["n_nodes"]), target_n_edges=max(2, r_up["n_edges"]), floor=0.05, seed=0)
    r_ca = run_caloopmask_arm(model, ts, floor=0.05, seed=0, mask_steps=15, retrain_steps=10, lambdas=(0.1, 0.3), atlas=atlas)

    for res in (r_up, r_ep, r_ig, r_rn, r_ca):
        assert 0.0 <= res["test_acc"] <= 1.0
        assert 0.0 <= res["sparsity_score"] <= 1.0

    # Smoke all 7 BPD arms
    ood_x, _, _ = concat_task_splits(suite, OOD_TASKS, "train")
    tgt_x, _, tgt_ids = concat_task_splits(suite, TARGET_TASKS, "train")
    projs, inter_p = compute_ood_input_projectors(model, ood_x, energy_keep=0.90)
    router = SequenceOODRouter.fit(model, tgt_x, tgt_ids)
    for arm in (
        "base",
        "tied_lora",
        "uniform_bpd",
        "conflict_atlas_bpd",
        "random_mask_bpd",
        "circuit_bpd_shield",
        "cointegrated_caloopmask_bpd",
    ):
        _m, out = run_bpd_adaptation_arm(
            model,
            suite,
            arm=arm,
            ood_circuit_nodes=r_up["circuit"]["nodes"][:4],
            target_circuit_nodes=r_ca["circuit"]["nodes"][:4],
            atlas=atlas,
            ood_projectors=projs,
            inter_ood_projector=inter_p,
            param_budget=2048,
            steps=10,
            batch_size=32,
            seed=0,
            router=router,
        )
        assert out["zero_delta_init_err"] == 0.0
        assert 0.0 <= out["target_test_acc_unrouted"] <= 1.0
        assert 0.0 <= out["ood_test_acc_unrouted"] <= 1.0


def test_mcp_bpd_loopmask_circuit_tool() -> None:
    import tempfile
    from recinterp.config import RecinterpConfig
    from recinterp.service import RecinterpService

    with tempfile.TemporaryDirectory() as tmp:
        cfg = RecinterpConfig.discover(root=ROOT, state_dir=Path(tmp) / "state", max_tier="offline")
        svc = RecinterpService(cfg)
        tool_names = [t["name"] for t in svc.tools()]
        assert "bpd_loopmask_circuit" in tool_names
        mv = svc.call("propose_move", {"hypothesis": "CALoopMask smoke", "plan": ["bpd_loopmask_circuit"]})
        res = svc.call(
            "bpd_loopmask_circuit",
            {
                "move_id": mv["move_id"],
                "mode": "caloopmask",
                "seed": 7,
                "train_steps": 15,
                "mask_steps": 10,
                "retrain_steps": 5,
                "floor": 0.05,
            },
        )
        assert res["stage"] == "bpd_loopmask_circuit"
        assert res["mode"] == "caloopmask"
        assert "circuit_result" in res and "phys_conflict" in res

