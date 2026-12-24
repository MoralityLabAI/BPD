use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use serde::Deserialize;
use serde_json::Value;

use gauge_whir_02::intrinsic::{
    verify_intrinsic_certificate_json, IntrinsicCertificate, IntrinsicMode, IntrinsicVerdict,
};
use gauge_whir_02::pknt_intrinsic::run_pknt_intrinsic_whir_qualification;
use gauge_whir_02::whir_intrinsic::{
    audit_typed_certificate_both_layers, prove_intrinsic_whir_logup,
    prove_intrinsic_whir_logup_with_gate, run_six_tamper_tests,
    verify_intrinsic_whir_logup_independent,
};

#[derive(Debug, Deserialize)]
struct FixtureManifest {
    fixture_count: usize,
    fixtures: BTreeMap<String, ManifestEntry>,
}

#[derive(Debug, Deserialize)]
struct ManifestEntry {
    file: String,
    expected_verdict: String,
    commitment_all_ok: bool,
}

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures")
}

#[test]
fn all_14_frozen_gauge02_fixtures_match_classical_and_whir_witness_free() {
    let dir = fixtures_dir();
    let manifest: FixtureManifest =
        serde_json::from_slice(&fs::read(dir.join("manifest.json")).unwrap()).unwrap();
    assert_eq!(manifest.fixture_count, 14);

    for (name, entry) in &manifest.fixtures {
        let raw_val: Value =
            serde_json::from_slice(&fs::read(dir.join(&entry.file)).unwrap()).unwrap();
        let cert_val = &raw_val["certificate"];
        let classical = verify_intrinsic_certificate_json(cert_val);
        assert_eq!(
            classical.verdict.as_str(),
            entry.expected_verdict,
            "classical verdict mismatch on {name}"
        );
        assert_eq!(
            classical.commitment_all_ok, entry.commitment_all_ok,
            "commitment_all_ok mismatch on {name}"
        );

        if let Ok(typed_cert) = serde_json::from_value::<IntrinsicCertificate>(cert_val.clone()) {
            let (_, receipt_opt, chk_opt, err_opt) =
                audit_typed_certificate_both_layers(&typed_cert, 100, 12);
            if entry.expected_verdict.starts_with("ACCEPT_") {
                let receipt = receipt_opt.unwrap_or_else(|| {
                    panic!("positive fixture {name} failed WHIR proving: {err_opt:?}")
                });
                let chk = chk_opt.unwrap();
                assert!(!receipt.zero_knowledge);
                assert!(chk.layer1_crypto_accepted, "{name}: L1 failed {:?}", chk.reasons);
                assert!(chk.layer2_semantic_accepted, "{name}: L2 failed {:?}", chk.reasons);
                assert_eq!(chk.verdict.as_str(), entry.expected_verdict);
            } else if entry.expected_verdict.starts_with("UNKNOWN_") {
                if typed_cert.mode == IntrinsicMode::NonlinearEnclosure {
                    // Nonlinear UNKNOWN fixtures prove cleanly under enum=3 (UNKNOWN)
                    let receipt = receipt_opt.unwrap_or_else(|| {
                        panic!("nonlinear UNKNOWN fixture {name} should prove as UNKNOWN: {err_opt:?}")
                    });
                    let chk = chk_opt.unwrap();
                    assert_eq!(receipt.statement.claimed_verdict_enum, 3);
                    assert!(chk.verdict.is_unknown(), "{name} coerced to {:?}", chk.verdict);
                    // Forging ACCEPT (enum=2) MUST be blocked!
                    let forge = prove_intrinsic_whir_logup(&typed_cert, 2, 100, 12);
                    assert!(forge.is_err(), "{name} allowed forging ACCEPT!");
                } else {
                    // Singular pencil has rank-deficient M1 -> Gadget 3 SPD unsatisfiable
                    assert!(
                        receipt_opt.is_none(),
                        "singular pencil {name} must NOT forge ACCEPT proof"
                    );
                }
            } else {
                // Mandatory negative: MUST NOT produce an accepted proof
                if let Some(chk) = chk_opt {
                    assert!(
                        chk.verdict.is_reject(),
                        "negative fixture {name} was not rejected: {:?}",
                        chk.verdict
                    );
                }
            }
        }
    }
}

#[test]
fn six_cryptographic_tamper_tests_all_reject_fail_closed() {
    let dir = fixtures_dir();
    let raw_val: Value = serde_json::from_slice(
        &fs::read(dir.join("pos_nonlinear_bounded_contractive.json")).unwrap(),
    )
    .unwrap();
    let cert: IntrinsicCertificate =
        serde_json::from_value(raw_val["certificate"].clone()).unwrap();
    let receipt = prove_intrinsic_whir_logup(&cert, 2, 100, 12).unwrap();
    let results = run_six_tamper_tests(&cert, &receipt);
    assert_eq!(results.len(), 6);
    for r in &results {
        assert!(
            r.rejected_fail_closed,
            "tamper case {} was NOT rejected fail-closed: {:?}",
            r.case_name, r.verdict
        );
    }
}

#[test]
fn circular_metric_demonstrates_layer1_vs_layer2_separation() {
    let dir = fixtures_dir();
    let raw_val: Value = serde_json::from_slice(
        &fs::read(dir.join("neg_circular_metric_from_gramian.json")).unwrap(),
    )
    .unwrap();
    let cert: IntrinsicCertificate =
        serde_json::from_value(raw_val["certificate"].clone()).unwrap();

    // Full GAUGE-02 contract blocks circular metric at proving time
    assert!(prove_intrinsic_whir_logup(&cert, 1, 100, 12).is_err());

    // Ablating ONLY the metric_source gate lets Layer-1 algebra accept, yet Layer 2 STILL rejects!
    let ablated_receipt =
        prove_intrinsic_whir_logup_with_gate(&cert, 1, 100, 12, false).unwrap();
    let chk = verify_intrinsic_whir_logup_independent(
        &cert.circuit_1,
        &cert.circuit_2,
        &cert.metric_1,
        &cert.metric_2,
        &cert.gramian_1,
        &cert.gramian_2,
        None,
        None,
        &ablated_receipt,
    );
    assert!(chk.layer1_crypto_accepted);
    assert!(!chk.layer2_semantic_accepted);
    assert_eq!(chk.verdict, IntrinsicVerdict::REJECT_CIRCULAR_METRIC);
}

#[test]
fn pknt3_intrinsic_whir_qualification_passes_and_beats_euclidean() {
    let rep = run_pknt_intrinsic_whir_qualification(
        &fixtures_dir().join("pknt3_models_pinned.json"),
        100,
        12,
    )
    .unwrap();
    assert!(rep.all_seeds_x_gauges_max_rel_err_m_in < 1e-11);
    assert!(rep.all_seeds_x_gauges_max_rel_err_m_cov < 1e-11);
    assert!(rep.all_seeds_x_gauges_max_rel_err_euclidean > 10.0);
    assert!(rep.all_seeds_x_gauges_max_rel_err_fc1_ridge > 0.3);
    assert_eq!(rep.whir_proved_cases.len(), 6);
    for (idx, c) in rep.whir_proved_cases.iter().enumerate() {
        if idx < 5 {
            assert_eq!(c.classical_verdict, IntrinsicVerdict::ACCEPT_INTRINSIC_NONLINEAR);
            assert_eq!(c.whir_verdict, IntrinsicVerdict::ACCEPT_INTRINSIC_NONLINEAR);
        } else {
            // 6th case: T=3 expansive regime on Seed 0 -> honest UNKNOWN, never coerced to ACCEPT
            assert_eq!(c.classical_verdict, IntrinsicVerdict::UNKNOWN_ENCLOSURE_AMBIGUOUS);
            assert!(c.whir_verdict.is_unknown());
        }
        assert!(c.whir_layer1_ok && c.whir_layer2_ok);
        assert!(!c.zero_knowledge);
        assert!(c.lam_dark_intrinsic_rel_err < 1e-10);
    }
}
