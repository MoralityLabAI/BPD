use std::fs;
use std::path::PathBuf;

use serde_json::Value;

use gauge_whir_03::learned::{
    calibrate_model_readout_blind, load_and_verify_sealed_splits,
    make_deterministic_nonorthogonal_gauge, CheckpointManifest, FrozenCell, FrozenCheckpoint,
};
use gauge_whir_03::provenance::{
    build_query_from_eval_seq, deterministic_ed25519_signing_key,
    prepare_learned_calibration_bundle, sign_qualified_metric_ed25519, sign_query_receipt_ed25519,
    verify_signed_qualified_metric_ed25519, verify_signed_query_receipt_ed25519,
    verify_via_independent_replay, MetricEstimatorKind, ProvenanceVerdict, QualificationMode,
};
use gauge_whir_03::vectors::{
    run_17_statement_vectors_audit, run_malformed_and_tampered_receipt_audit,
};
use gauge_whir_03::whir_provenance::{
    prove_amortized_query_whir, prove_calibration_provenance_whir,
    prove_calibration_provenance_whir_with_gate, verify_amortized_query_whir_independent,
    verify_calibration_provenance_whir_independent, verify_calibration_provenance_whir_with_gate,
};

const SEC_BITS: usize = 100;
const POW_BITS: usize = 10;

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures")
}

#[test]
fn test_sealed_splits_and_16_model_implementation_agreement() {
    let fdir = fixtures_dir();
    let (splits, cal_b3, eval_b3) =
        load_and_verify_sealed_splits(&fdir.join("sealed_splits_data.json")).unwrap();
    assert_ne!(cal_b3, eval_b3);
    assert_eq!(splits.calibration_split_readout_blind.len(), 128);
    assert_eq!(splits.eval_split_fresh_roots.len(), 64);

    let manifest: CheckpointManifest =
        serde_json::from_str(&fs::read_to_string(fdir.join("checkpoints/manifest.json")).unwrap())
            .unwrap();
    let py_val: Value =
        serde_json::from_str(&fs::read_to_string(fdir.join("cohort_b_eval_results.json")).unwrap())
            .unwrap();
    let py_reports = py_val["per_model_reports"].as_array().unwrap();

    let mut visit1_rank4 = 0usize;
    for entry in &manifest.models {
        let raw = fs::read(fdir.join(&entry.file)).unwrap();
        let ckpt: FrozenCheckpoint = serde_json::from_slice(&raw).unwrap();
        let cell = FrozenCell::new(&ckpt.weights, None);
        let fits =
            calibrate_model_readout_blind(&cell, &splits.calibration_split_readout_blind, 1000);
        let py_m = py_reports
            .iter()
            .find(|r| r["model_id"].as_str() == Some(entry.model_id.as_str()))
            .unwrap();
        for v in 1..=6 {
            let fit = &fits[&v];
            let pv = &py_m["visit_calibration_diagnostics"][format!("visit_{v}")];
            assert_eq!(fit.n_cal, pv["n_cal_roots"].as_u64().unwrap() as usize);
            assert_eq!(
                fit.numerical_rank,
                pv["numerical_rank"].as_u64().unwrap() as usize
            );
            assert_eq!(
                fit.supported_rank,
                pv["supported_rank"].as_u64().unwrap() as usize
            );
            let py_deff = pv["effective_dim_pr"].as_f64().unwrap();
            assert!(
                (fit.effective_dim_pr - py_deff).abs() < 5e-3,
                "d_eff mismatch on {} v{}: rust={} py={}",
                entry.model_id,
                v,
                fit.effective_dim_pr,
                py_deff
            );
            if v == 1 && fit.numerical_rank == 4 {
                visit1_rank4 += 1;
            }
        }
    }
    assert_eq!(visit1_rank4, 16);
}

#[test]
fn test_17_statement_vectors_and_whir_non_coercion() {
    let fdir = fixtures_dir();
    let res = run_17_statement_vectors_audit(
        &fdir.join("whir_02_vectors_results.json"),
        SEC_BITS,
        POW_BITS,
    )
    .unwrap();
    assert_eq!(res.len(), 17);
    for r in &res {
        assert!(r.matched, "vector {} mismatch: {} != {}", r.id, r.actual, r.expected);
        if r.whir_phase_b_proved {
            assert_eq!(r.whir_phase_b_verified, Some(true), "WHIR verify failed on {}", r.id);
        }
        if let Some(blocked) = r.whir_accept_forge_blocked {
            assert!(blocked, "ACCEPT forge not blocked on {}", r.id);
        }
    }
}

#[test]
fn test_learned_rank_deficient_quotient_three_regimes_and_tamper_suite() {
    let fdir = fixtures_dir();
    let (splits, cal_b3, eval_b3) =
        load_and_verify_sealed_splits(&fdir.join("sealed_splits_data.json")).unwrap();
    let raw = fs::read(fdir.join("checkpoints/gru_s00.json")).unwrap();
    let ckpt_b3 = blake3::hash(&raw).to_hex().to_string();
    let ckpt: FrozenCheckpoint = serde_json::from_slice(&raw).unwrap();
    let (g, g_inv) = make_deterministic_nonorthogonal_gauge(8, 20260301);
    let cell_can = FrozenCell::new(&ckpt.weights, None);
    let cell_g = FrozenCell::new(&ckpt.weights, Some((g, g_inv)));

    // Visit 1: natural rank deficiency (4/8)
    let b_v1 = prepare_learned_calibration_bundle(
        "gru_s00",
        &ckpt_b3,
        &cal_b3,
        &eval_b3,
        &cell_can,
        &cell_g,
        &splits.calibration_split_readout_blind,
        1,
        MetricEstimatorKind::TASK_COVARIANCE_CONTRAVARIANT,
        0.0,
        1000,
    );
    assert_eq!(b_v1.metric.supported_rank, 4);
    assert_eq!(b_v1.metric.state_dim, 8);

    let pa_v1 = prove_calibration_provenance_whir(
        &b_v1.metric,
        &b_v1.cal_states_q12,
        &b_v1.g_q12,
        &b_v1.g_inv_q12,
        &b_v1.e_q12,
        &b_v1.lam_q12,
        SEC_BITS,
        POW_BITS,
    )
    .unwrap();
    let pa_v1_ver = verify_calibration_provenance_whir_independent(&b_v1.cal_states_q12, &pa_v1);
    assert_eq!(pa_v1_ver.verdict, ProvenanceVerdict::ACCEPT_CERTIFIED_INTRINSIC);

    let seq = &splits.eval_split_fresh_roots[0].horizons["6"].seq;

    // ExactSupportedSubspace accepts on rank-4 quotient!
    let (q_acc, _, v_acc) = build_query_from_eval_seq(
        "test_v1_acc",
        &b_v1,
        &cell_can,
        seq,
        1,
        1,
        QualificationMode::ExactSupportedSubspace,
        1.0 / 512.0,
        0.05,
        false,
        None,
    );
    assert_eq!(v_acc, ProvenanceVerdict::ACCEPT_CERTIFIED_INTRINSIC);
    let pb_acc = prove_amortized_query_whir(
        &b_v1.metric,
        &q_acc,
        &b_v1.g_q12,
        &b_v1.g_inv_q12,
        SEC_BITS,
        POW_BITS,
    )
    .unwrap();
    let pb_acc_ver = verify_amortized_query_whir_independent(&b_v1.metric, &pb_acc);
    assert_eq!(pb_acc_ver.verdict, ProvenanceVerdict::ACCEPT_CERTIFIED_INTRINSIC);

    // StrictCalibratedFull preserves UNKNOWN and cryptographically blocks ACCEPT forgery!
    let (q_unk, _, v_unk) = build_query_from_eval_seq(
        "test_v1_strict_unk",
        &b_v1,
        &cell_can,
        seq,
        1,
        1,
        QualificationMode::StrictCalibratedFull,
        1.0 / 512.0,
        0.05,
        false,
        None,
    );
    assert_eq!(
        v_unk,
        ProvenanceVerdict::UNKNOWN_ILL_CONDITIONED_OR_RANK_DEFICIENT
    );
    let pb_unk = prove_amortized_query_whir(
        &b_v1.metric,
        &q_unk,
        &b_v1.g_q12,
        &b_v1.g_inv_q12,
        SEC_BITS,
        POW_BITS,
    )
    .unwrap();
    let pb_unk_ver = verify_amortized_query_whir_independent(&b_v1.metric, &pb_unk);
    assert_eq!(
        pb_unk_ver.verdict,
        ProvenanceVerdict::UNKNOWN_ILL_CONDITIONED_OR_RANK_DEFICIENT
    );
    let mut q_forge = q_unk.clone();
    q_forge.claimed_verdict_enum = 1;
    assert!(
        prove_amortized_query_whir(
            &b_v1.metric,
            &q_forge,
            &b_v1.g_q12,
            &b_v1.g_inv_q12,
            SEC_BITS,
            POW_BITS
        )
        .is_err(),
        "StrictCalibratedFull ACCEPT forge on rank-4 Visit 1 must fail"
    );

    // Visit 3 + 3-regime agreement + 10/10 tamper suite + Layer-1/Layer-2 provenance-gate ablation
    let b_v3 = prepare_learned_calibration_bundle(
        "gru_s00",
        &ckpt_b3,
        &cal_b3,
        &eval_b3,
        &cell_can,
        &cell_g,
        &splits.calibration_split_readout_blind,
        3,
        MetricEstimatorKind::TASK_COVARIANCE_CONTRAVARIANT,
        0.0,
        1000,
    );
    let pa_v3 = prove_calibration_provenance_whir(
        &b_v3.metric,
        &b_v3.cal_states_q12,
        &b_v3.g_q12,
        &b_v3.g_inv_q12,
        &b_v3.e_q12,
        &b_v3.lam_q12,
        SEC_BITS,
        POW_BITS,
    )
    .unwrap();
    let (q3, _, v3) = build_query_from_eval_seq(
        "test_v3_acc",
        &b_v3,
        &cell_can,
        seq,
        3,
        1,
        QualificationMode::ExactSupportedSubspace,
        1.0 / 512.0,
        0.05,
        false,
        None,
    );
    let pb_v3 = prove_amortized_query_whir(
        &b_v3.metric,
        &q3,
        &b_v3.g_q12,
        &b_v3.g_inv_q12,
        SEC_BITS,
        POW_BITS,
    )
    .unwrap();
    let pb_v3_ver = verify_amortized_query_whir_independent(&b_v3.metric, &pb_v3);
    let r1 = verify_via_independent_replay(
        &cell_can,
        &cell_g,
        &splits.calibration_split_readout_blind,
        &b_v3.metric,
        &q3,
        seq,
        3,
        1,
        1.0 / 512.0,
    );
    let sk = deterministic_ed25519_signing_key("TEST-KEY");
    let vk = sk.verifying_key();
    let sm = sign_qualified_metric_ed25519(&sk, &b_v3.metric);
    assert_eq!(
        verify_signed_qualified_metric_ed25519(&vk, &sm).verdict,
        ProvenanceVerdict::ACCEPT_CERTIFIED_INTRINSIC
    );
    let sq = sign_query_receipt_ed25519(&sk, &q3, pb_v3.lam_out_top_q16, true);
    let r2 = verify_signed_query_receipt_ed25519(&vk, &b_v3.metric, &sq);
    assert_eq!(r1.verdict, v3);
    assert_eq!(r2.verdict, v3);
    assert_eq!(pb_v3_ver.verdict, v3);

    // 10/10 tamper/malformed suite
    let tamper = run_malformed_and_tampered_receipt_audit(
        &b_v3.cal_states_q12,
        &pa_v3,
        &pb_v3,
        &b_v1.metric,
        &sk,
    );
    assert_eq!(tamper.len(), 10);
    for c in &tamper {
        assert!(
            c.rejected_fail_closed,
            "tamper case {} was not rejected fail-closed (verdict={})",
            c.case_id, c.verdict
        );
    }

    // Layer-1 vs Layer-2 circular-metric provenance-gate ablation
    let mut circ = b_v3.metric.clone();
    circ.provenance.estimator = MetricEstimatorKind::CIRCULAR_READOUT_OR_GRAMIAN_DERIVED;
    assert!(prove_calibration_provenance_whir_with_gate(
        &circ,
        &b_v3.cal_states_q12,
        &b_v3.g_q12,
        &b_v3.g_inv_q12,
        &b_v3.e_q12,
        &b_v3.lam_q12,
        SEC_BITS,
        POW_BITS,
        true,
    )
    .is_err());
    let ablated_rec = prove_calibration_provenance_whir_with_gate(
        &circ,
        &b_v3.cal_states_q12,
        &b_v3.g_q12,
        &b_v3.g_inv_q12,
        &b_v3.e_q12,
        &b_v3.lam_q12,
        SEC_BITS,
        POW_BITS,
        false,
    )
    .unwrap();
    let ablated_ver = verify_calibration_provenance_whir_with_gate(
        &b_v3.cal_states_q12,
        &ablated_rec,
        false,
    );
    assert_eq!(ablated_ver.pillars.proof_valid, Some(true));
    assert_eq!(
        ablated_ver.verdict,
        ProvenanceVerdict::REJECT_CIRCULAR_METRIC
    );
}
