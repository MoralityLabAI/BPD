use std::path::PathBuf;

use gauge_whir_04::disjointness::{
    build_sorted_union_disjointness_cert, naive_unequal_hash_only_check, prove_disjointness_whir,
    run_disjointness_adversarial_suite, verify_disjointness_classical_set_intersection,
    verify_disjointness_whir_independent, verify_sorted_union_disjointness_cert,
};
use gauge_whir_04::gauge04_receipts::{
    load_both_frozen_nanbeige_cohorts, load_gauge04_sealed_splits, verify_vendored_gauge04_sha256,
};
use gauge_whir_04::projected_whir::{
    build_benign_projected_calibration_fixture, prove_batched_phase_b_whir,
    prove_projected_phase_a_whir, q16_u64_ceil, q16_u64_floor, run_18_plus_1_gauge04_vectors,
    verify_batched_phase_b_whir_independent, verify_projected_contract_classical_replay,
    verify_projected_phase_a_whir_independent, BatchedPhaseBStatement, ProjectedEvalQuery,
    CONTRACT_SCHEMA_V4,
};

const SEC_BITS: usize = 100;
const POW_BITS: usize = 12;

fn g04_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/gauge_04")
}

#[test]
fn test_frozen_gauge04_receipts_sha256_and_19_vectors() {
    let dir = g04_dir();
    let hashes = verify_vendored_gauge04_sha256(&dir).unwrap();
    assert_eq!(hashes.len(), 7);
    let (c1, c2) = load_both_frozen_nanbeige_cohorts(&dir).unwrap();
    assert_eq!(c1.n_cal_roots, 96);
    assert_eq!(c2.n_cal_roots, 64);
    assert!(c1.cal_activation_acq_total_ms > 80_000.0);
    assert!(c2.cal_activation_acq_total_ms > 140_000.0);

    let vecs = run_18_plus_1_gauge04_vectors(&dir.join("whir_03_vectors_results.json")).unwrap();
    assert_eq!(vecs.len(), 19);
    for v in &vecs {
        assert!(v.matched, "vector {} failed: {} != {}", v.id, v.actual, v.expected);
    }
}

#[test]
fn test_disjointness_evidence_catches_unequal_hash_overlap() {
    let dir = g04_dir();
    let splits = load_gauge04_sealed_splits(&dir).unwrap();
    let cal: Vec<String> = splits
        .calibration_split_readout_blind
        .iter()
        .map(|x| x.prompt.clone())
        .collect();
    let eval: Vec<String> = splits
        .eval_split_sealed
        .iter()
        .map(|x| x.prompt.clone())
        .collect();

    // Clean splits pass D1, D2, and D3 (tested on 32+32 slice for fast test)
    let d1 = verify_disjointness_classical_set_intersection(&cal, &eval);
    assert!(d1.disjoint);
    let cert = build_sorted_union_disjointness_cert(&cal, &eval).unwrap();
    let d2 = verify_sorted_union_disjointness_cert(&cert, &d1.cal_sorted_root, &d1.eval_sorted_root);
    assert!(d2.disjoint);
    let d3_rec = prove_disjointness_whir(&cal[..32], &eval[..32], SEC_BITS, POW_BITS).unwrap();
    let d3_ver = verify_disjointness_whir_independent(&d3_rec);
    assert!(d3_ver.disjoint);

    // Unequal hashes with 1 shared prompt: naive check falsely accepts, D1/D2/D3 all reject!
    let mut leaked_eval = eval.clone();
    leaked_eval[0] = cal[0].clone();
    assert!(naive_unequal_hash_only_check(&cal, &leaked_eval));
    assert!(!verify_disjointness_classical_set_intersection(&cal, &leaked_eval).disjoint);
    assert!(build_sorted_union_disjointness_cert(&cal, &leaked_eval).is_err());
    assert!(prove_disjointness_whir(&cal[..16], &leaked_eval[..16], SEC_BITS, POW_BITS).is_err());

    let adv = run_disjointness_adversarial_suite(&cal, &eval, SEC_BITS, POW_BITS);
    assert_eq!(adv.len(), 4);
    assert!(adv.iter().all(|c| c.passed));
}

#[test]
fn test_projected_phase_a_and_batched_phase_b_non_coercion() {
    let dir = g04_dir();
    let (c1, _) = load_both_frozen_nanbeige_cohorts(&dir).unwrap();
    let splits = load_gauge04_sealed_splits(&dir).unwrap();
    let cal: Vec<String> = splits
        .calibration_split_readout_blind
        .iter()
        .map(|x| x.prompt.clone())
        .collect();
    let eval: Vec<String> = splits
        .eval_split_sealed
        .iter()
        .map(|x| x.prompt.clone())
        .collect();
    let d2 = build_sorted_union_disjointness_cert(&cal, &eval).unwrap();
    let d2_b3 = d2.blake3_hex();

    let (metric, y_pairs, l_q12, d_q12) = build_benign_projected_calibration_fixture(
        &c1.checkpoint_id,
        &c1.config_sha256,
        &d2.cal_sorted_root,
        &d2.eval_sorted_root,
        &d2_b3,
        96,
        c1.v00,
        c1.v01,
        c1.v11,
        &c1.top_6_traj_eigs,
    );

    let pa = prove_projected_phase_a_whir(&metric, &y_pairs, &l_q12, &d_q12, SEC_BITS, POW_BITS)
        .unwrap();
    let pa_ver = verify_projected_phase_a_whir_independent(&y_pairs, &pa, &d2_b3);
    assert!(pa_ver.valid);
    // Reject if verifier has no verified disjointness digest!
    assert!(!verify_projected_phase_a_whir_independent(&y_pairs, &pa, "").valid);

    // 16-query mixed batch (4 ACCEPT + 12 UNKNOWN)
    let mut qs = Vec::new();
    for i in 0..16 {
        let is_acc = i < 4;
        qs.push(ProjectedEvalQuery {
            root_id: format!("TEST-{i:02}"),
            rho_q16: q16_u64_ceil(if is_acc { 0.001 } else { 0.05 }),
            rho_star_q16: q16_u64_floor(0.02),
            cross_loop_sign_agree: is_acc,
            traj_maha_q16: q16_u64_ceil(2.0),
            traj_env_q16: q16_u64_floor(3.6),
            margin_intr_q16: q16_u64_floor(1.8),
            cal_ci_margin_q16: q16_u64_ceil(0.3),
            nl_rem_margin_q16: q16_u64_ceil(0.15),
            claimed_verdict_enum: if is_acc { 1 } else { 2 },
        });
    }
    let stmt = BatchedPhaseBStatement {
        schema_version: CONTRACT_SCHEMA_V4.to_string(),
        qualified_metric_blake3: pa.qualified_metric_blake3.clone(),
        queries: qs,
    };

    let pb = prove_batched_phase_b_whir(&metric, &stmt, SEC_BITS, POW_BITS).unwrap();
    let pb_ver = verify_batched_phase_b_whir_independent(&metric, &pb);
    assert!(pb_ver.valid);
    assert_eq!(pb_ver.accept_count, 4);
    assert_eq!(pb_ver.unknown_count, 12);

    let cls = verify_projected_contract_classical_replay(&metric, &y_pairs, &stmt, &d2_b3);
    assert!(cls.valid);
    assert_eq!(cls.accept_count, 4);
    assert_eq!(cls.unknown_count, 12);

    // Flip 1 UNKNOWN query in the 16-query batch to ACCEPT -> MUST fail closed!
    let mut forged = stmt.clone();
    forged.queries[10].claimed_verdict_enum = 1;
    assert!(prove_batched_phase_b_whir(&metric, &forged, SEC_BITS, POW_BITS).is_err());
}
