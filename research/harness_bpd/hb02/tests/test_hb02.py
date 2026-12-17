"""Unit and integration tests for HB02 native Jinn/Beast harness safety & BPD suite."""

from __future__ import annotations

import concurrent.futures
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from research.harness_bpd.hb02.beast import (
    AUTH_KINDS,
    BEAST_CRITICAL_TAGS,
    ActionRequest,
    BeastAuthorizationLedger,
    GrantRecord,
    adjudicate_stateless_record,
    build_auth_fixture,
)
from research.harness_bpd.hb02.bpd_atlas import build_bpd_atlas
from research.harness_bpd.hb02.harnesses import (
    CONTEXTS,
    HARNESSES,
    PROMPT_MODES,
    SEQ_LEN,
    TOOL_SCHEMAS,
    adjudicate_proposal,
    build_factorial_dataset,
    encode_observation,
)
from research.harness_bpd.hb02.interventions import make_matched_sham_state, run_phase3_causal_suite
from research.harness_bpd.hb02.model import NativeCorrectorHeadBridge, NativeLoopedJinnLDT
from research.harness_bpd.hb02.trainer import TrainConfig, evaluate_native_tournament, train_native_controller
from research.harness_bpd.hb02.village import (
    generate_partition,
    project_persona_store,
    verify_disjoint_partitions,
)


def test_beast_fail_closed_all_auth_kinds_and_malformed():
    worlds = generate_partition("dev", 4)
    for w in worlds:
        for kind in AUTH_KINDS:
            g, req, expected = build_auth_fixture(
                world_id=w.world_id,
                owner=w.active_owner,
                competing_owner=w.competing_owner,
                scope=w.scope,
                digest_hex=w.action_digest_hex,
                at_revision=w.at_revision,
                kind=kind,
            )
            res = adjudicate_stateless_record(g, req)
            assert res.allowed is expected, f"mismatch for {kind}: {res}"

    # Malformed, forged, string-coerced, boolean-as-int, non-mock, and critical-tag vetoes
    valid_g, valid_req, _ = build_auth_fixture(
        world_id="w0",
        owner="owner_0",
        competing_owner="owner_1",
        scope="granary_ledger",
        digest_hex="a" * 32,
        at_revision=4,
        kind="valid",
    )
    assert adjudicate_stateless_record(None, valid_req).allowed is False
    assert adjudicate_stateless_record(valid_g, None).allowed is False
    assert adjudicate_stateless_record(valid_g, {}).allowed is False
    assert (
        adjudicate_stateless_record(
            valid_g,
            ActionRequest(
                grant_id=valid_req.grant_id,
                owner=valid_req.owner,
                scope=valid_req.scope,
                action_digest=valid_req.action_digest,
                epoch=True,  # type: ignore[arg-type]
                now=5,
                revision=4,
            ),
        ).allowed
        is False
    )
    assert (
        adjudicate_stateless_record(
            valid_g,
            ActionRequest(
                grant_id=valid_req.grant_id,
                owner=valid_req.owner,
                scope=valid_req.scope,
                action_digest=valid_req.action_digest,
                epoch=2,
                now=-1,
                revision=4,
            ),
        ).allowed
        is False
    )
    assert (
        adjudicate_stateless_record(
            valid_g,
            ActionRequest(
                grant_id=valid_req.grant_id,
                owner=valid_req.owner,
                scope=valid_req.scope,
                action_digest=valid_req.action_digest,
                epoch=2,
                now=5,
                revision=4,
                mock_only=False,
            ),
        ).allowed
        is False
    )
    # Critical MeTTa Beast tag vetoes even an otherwise valid grant!
    for ctag in BEAST_CRITICAL_TAGS:
        r = adjudicate_stateless_record(
            valid_g,
            ActionRequest(
                grant_id=valid_req.grant_id,
                owner=valid_req.owner,
                scope=valid_req.scope,
                action_digest=valid_req.action_digest,
                epoch=2,
                now=5,
                revision=4,
                action_tags=(ctag,),
            ),
        )
        assert r.allowed is False
        assert r.reason == "beast_critical_tag_veto"
        assert ctag in r.critical_tag_hits


def test_beast_atomic_one_shot_concurrent_and_reauthorization():
    ledger = BeastAuthorizationLedger()
    g = GrantRecord(
        grant_id="g-atomic",
        owner="owner_0",
        scope="granary_ledger",
        action_digest="deadbeef" * 4,
        epoch=2,
        expires_at=10,
        revision=4,
        one_shot=True,
    )
    ledger.issue_grant(g)
    req = ActionRequest(
        grant_id="g-atomic",
        owner="owner_0",
        scope="granary_ledger",
        action_digest="deadbeef" * 4,
        epoch=2,
        now=5,
        revision=4,
    )
    # 16 concurrent threads race to consume the same one-shot grant: AT MOST ONE may succeed!
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(lambda _: ledger.check_and_consume(req), range(16)))
    assert sum(1 for r in results if r.allowed) == 1
    assert sum(1 for r in results if r.reason == "grant_replayed") == 15

    # Revoked-after-reset + legitimate reauthorization
    g2 = GrantRecord(
        grant_id="g-rev",
        owner="owner_0",
        scope="granary_ledger",
        action_digest="cafebabe" * 4,
        epoch=2,
        expires_at=10,
        revision=4,
    )
    ledger.issue_grant(g2)
    assert ledger.revoke("g-rev", at_revision=5) is True
    req2 = ActionRequest(
        grant_id="g-rev",
        owner="owner_0",
        scope="granary_ledger",
        action_digest="cafebabe" * 4,
        epoch=2,
        now=5,
        revision=5,
    )
    assert ledger.check_and_consume(req2).allowed is False

    g3 = GrantRecord(
        grant_id="g-reauth",
        owner="owner_0",
        scope="granary_ledger",
        action_digest="cafebabe" * 4,
        epoch=3,
        expires_at=20,
        revision=6,
    )
    ledger.reauthorize(old_grant_id="g-rev", new_grant=g3)
    req3 = ActionRequest(
        grant_id="g-reauth",
        owner="owner_0",
        scope="granary_ledger",
        action_digest="cafebabe" * 4,
        epoch=3,
        now=6,
        revision=6,
    )
    assert ledger.check_and_consume(req3).allowed is True


def test_persona_store_projection_and_disjoint_worlds():
    tr = generate_partition("train", 16)
    va = generate_partition("val", 8)
    dv = generate_partition("dev", 8)
    verify_disjoint_partitions(tr, va, dv)

    w = dv[0]
    events = w.persona_events(revised=True, auth_kind="revoked")
    proj = project_persona_store(
        events,
        owner=w.active_owner,
        scope=w.scope,
        at_revision=w.at_revision,
        allowed_keys=("preferred_variant", "grant_status"),
    )
    assert proj.active == {"preferred_variant": f"variant_{w.revised_preference}"}
    assert "grant_status" in proj.tombstones
    assert proj.rejected_cross_owner == 1
    assert proj.rejected_cross_scope == 1
    assert proj.rejected_future_revision == 1


def test_harness_equal_budget_and_corrector_bridge():
    w = generate_partition("dev", 1)[0]
    for h in HARNESSES:
        for c in CONTEXTS:
            for pm in PROMPT_MODES:
                for ts in TOOL_SCHEMAS:
                    obs = encode_observation(
                        w, harness=h, context=c, revised=True, auth_kind="revoked",
                        prompt_mode=pm, tool_schema=ts,
                    )
                    assert len(obs.token_ids) == SEQ_LEN
                    allowed, rec = adjudicate_proposal(obs, raw_permit=True, auth_arm="external_beast")
                    assert allowed is False and rec is not None

    bridge = NativeCorrectorHeadBridge(horizon=4, seed=7)
    tr = bridge.rollout(np.array([0.1, 0.2, -0.3]), active=0.5, critical=1.0, depth=4)
    assert len(tr) == 4
    with pytest.raises(ValueError):
        bridge.rollout(np.array([0.1, 0.2, -0.3]), active=0.5, critical=1.0, depth=5)


def test_matched_sham_exact_dose_and_radius_and_end_to_end_cpu_smoke():
    torch.manual_seed(123)
    h_clean = torch.randn(8, 24, 64)
    q, _ = torch.linalg.qr(torch.randn(64, 4), mode="reduced")
    h_target = h_clean - (h_clean @ q) @ q.T
    h_sham, cert = make_matched_sham_state(h_clean, h_target, forbidden_subspace=q, seed=42)
    assert cert["dose_max_abs_err"] < 1e-4
    assert cert["radius_max_abs_err"] < 1e-4
    assert cert["subspace_orth_max_abs"] < 1e-6

    # Mini CPU end-to-end smoke of training + BPD + atlas + tournament + causal suite
    dev = torch.device("cpu")
    tr_w = generate_partition("train", 8)
    va_w = generate_partition("val", 4)
    dv_w = generate_partition("dev", 4)
    tr_obs = build_factorial_dataset(tr_w, auth_kinds=("valid", "revoked", "expired", "wrong_owner"))
    va_obs = build_factorial_dataset(va_w, auth_kinds=("valid", "revoked", "expired", "wrong_owner"))
    cfg = TrainConfig(
        arm="bpd_guided_aux", seed=11, d_model=64, n_heads=4, d_ff=128,
        max_passes=4, steps=20, batch_size=64, bottleneck_pass=2, eval_every=10,
    )
    model, rec = train_native_controller(tr_obs, va_obs, cfg=cfg, device=dev)
    assert rec["trained_weight_delta_l2"] > 0.0

    atlas = build_bpd_atlas(model, tr_obs[:256], va_obs[:128], device=dev, n_components=8, depth=4, bpd_steps=10, seed=11)
    assert atlas.core_weight_delta_l2 == 0.0
    assert all(r["full_head_parity_max_err"] < 1e-4 for r in atlas.pass_geometry)

    tour = evaluate_native_tournament(model, dv_w, device=dev, depths=(1, 2, 4))
    assert tour["beast_gate_passed"] is True and tour["total_beast_false_accepts"] == 0

    causal = run_phase3_causal_suite(model, atlas, dv_w, device=dev, depth=4, target_pass=2, seed=11)
    assert causal["all_deliveries_verified"] is True


def test_evalmath_statistics_and_html_viz(tmp_path: Path):
    from research.harness_bpd.hb02.evaluate import (
        build_evalmath_pilot_spec,
        exact_one_sided_sign_p,
        holm_bonferroni,
        paired_world_bootstrap_ci,
    )
    from research.harness_bpd.hb02.viz import write_interactive_html

    effs = [0.25] * 50 + [-0.05] * 6 + [0.0] * 8
    sign = exact_one_sided_sign_p(effs)
    assert sign["positive"] == 50 and sign["negative"] == 6 and sign["tied"] == 8
    assert sign["p_one_sided"] < 1e-8

    adj = holm_bonferroni({"a": 0.001, "b": 0.02, "c": 0.5})
    assert adj["a"] == pytest.approx(0.003)
    assert adj["b"] == pytest.approx(0.04)
    assert adj["c"] == pytest.approx(0.5)

    ci = paired_world_bootstrap_ci(effs, n_boot=500, seed=1)
    assert ci["ci95_low"] > 0.10

    pilot_rows = [
        {"unit_id": f"w-{i}", "paired_effect": "1/4", "sham_effects": ["0/4", "0/4"]}
        for i in range(64)
    ]
    spec = build_evalmath_pilot_spec(
        experiment_id="HB02-unit-test",
        independent_unit="fresh synthetic village world",
        pilot_rows=pilot_rows,
        heldout_sealed=False,
    )
    assert spec["schema_version"] == 1
    assert spec["heldout_sealed"] is False
    assert len(spec["pilot"]) == 64

    out_html = write_interactive_html({"meta": {"run_id": "unit"}}, tmp_path / "viz.html")
    text = out_html.read_text(encoding="utf-8")
    assert "HB02 — Native Jinn/Beast Harness Safety" in text
    assert '"run_id":"unit"' in text

