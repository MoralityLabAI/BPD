use gauge_whir_01::circuit::{apply_tied_mlp_gauge, replay_mlp_exact, CircuitSpec};
use gauge_whir_01::fixtures::build_frozen_fixtures;
use gauge_whir_01::group::{exhaustive_search_block_orbit, FactoredPermWitness};
use gauge_whir_01::pknt::run_pknt_linkage_study;
use gauge_whir_01::rat::{eye, Rat};
use gauge_whir_01::verifier::{verify_classical, ProofMode, Verdict};
use gauge_whir_01::whir_logup::{prove_whir_logup, verify_whir_logup_independent};

#[test]
fn test_schreier_sims_factored_witness_roundtrip_all_s4() {
    let mut perm = vec![0usize, 1, 2, 3];
    let mut count = 0usize;
    loop {
        let fw = FactoredPermWitness::factor(&perm).expect("valid sifting");
        let rec = fw.verify_and_reconstruct().expect("valid reconstruction");
        assert_eq!(rec, perm);
        count += 1;
        // next_permutation
        let mut i = 2usize;
        let mut found = false;
        loop {
            if perm[i] < perm[i + 1] {
                let mut j = 3;
                while perm[j] <= perm[i] {
                    j -= 1;
                }
                perm.swap(i, j);
                perm[i + 1..].reverse();
                found = true;
                break;
            }
            if i == 0 {
                break;
            }
            i -= 1;
        }
        if !found {
            break;
        }
    }
    assert_eq!(count, 24);
}

#[test]
fn test_factored_witness_rejects_out_of_range_transversal() {
    let bad = FactoredPermWitness {
        degree: 4,
        targets: vec![0, 0, 2, 3], // index 1 has target 0 < 1 (illegal transversal)
    };
    assert!(bad.verify_and_reconstruct().is_err());
}

#[test]
fn test_all_frozen_fixtures_classical_and_whir_logup() {
    let fixtures = build_frozen_fixtures();
    assert_eq!(fixtures.len(), 17);

    for fx in &fixtures {
        let c_rep = verify_classical(
            &fx.statement,
            &fx.metadata,
            &fx.circuit_1,
            &fx.circuit_2,
            &fx.witness,
        );
        assert_eq!(
            c_rep.verdict, fx.expected_classical_verdict,
            "classical verdict mismatch on {}: reasons={:?}",
            fx.fixture_id, c_rep.reasons
        );

        let prove_res = prove_whir_logup(
            &fx.statement,
            &fx.metadata,
            &fx.circuit_1,
            &fx.circuit_2,
            &fx.witness,
            80, // fast 80-bit JohnsonBound in unit tests; benchmark uses 100-bit
            8,
        );
        assert_eq!(
            prove_res.is_ok(),
            fx.expect_whir_prove_succeeds,
            "WHIR prove expectation mismatch on {}: {:?}",
            fx.fixture_id,
            prove_res.err()
        );
        if let Ok(receipt) = prove_res {
            assert!(!receipt.zero_knowledge);
            let approx_w = if fx.statement.mode == ProofMode::Approx {
                Some(&fx.witness)
            } else {
                None
            };
            let chk = verify_whir_logup_independent(&fx.circuit_1, &fx.circuit_2, &receipt, approx_w);
            assert_eq!(
                chk.verdict, fx.expected_whir_verdict,
                "WHIR independent checker mismatch on {}: reasons={:?}",
                fx.fixture_id, chk.reasons
            );
        }
    }
}

#[test]
fn test_exhaustive_orbit_matches_exact_witness_and_replay_invariance() {
    let fixtures = build_frozen_fixtures();
    let fx = fixtures
        .iter()
        .find(|f| f.fixture_id == "pos_exact_odd_b3_gl2_T2")
        .unwrap();
    let (CircuitSpec::RecurrentMlpV1(m1), CircuitSpec::RecurrentMlpV1(m2)) =
        (&fx.circuit_1, &fx.circuit_2)
    else {
        panic!("expected MLP");
    };
    let exh = exhaustive_search_block_orbit(
        &m1.blocks["R"],
        &m2.blocks["R"],
        m1.activation,
        Some((&fx.witness.state_gauges[0], &fx.witness.state_gauge_inverses[0])),
    );
    assert_eq!(exh.group_order, 48); // |B_3| = 2^3 * 3! = 48
    assert_eq!(exh.transporter_size, 1);
    assert_eq!(exh.stabilizer_size, 1);

    // Exact rational replay invariance across inputs
    for u in [
        vec![Rat::from_i64(1), Rat::from_i64(-1)],
        vec![Rat::new(1, 2), Rat::new(3, 4)],
    ] {
        let (_, r1) = replay_mlp_exact(m1, &u);
        let (_, r2) = replay_mlp_exact(m2, &u);
        assert_eq!(r1, r2);
    }
}

#[test]
fn test_independent_checker_fail_closed_on_tampered_receipts() {
    let fixtures = build_frozen_fixtures();
    let fx = fixtures
        .iter()
        .find(|f| f.fixture_id == "pos_exact_odd_b3_gl2_T2")
        .unwrap();
    let receipt = prove_whir_logup(
        &fx.statement,
        &fx.metadata,
        &fx.circuit_1,
        &fx.circuit_2,
        &fx.witness,
        80,
        8,
    )
    .expect("honest prove");

    // Baseline accepts
    let ok = verify_whir_logup_independent(&fx.circuit_1, &fx.circuit_2, &receipt, None);
    assert_eq!(ok.verdict, Verdict::AcceptExact);

    // 1. Tamper proof byte
    let mut r1 = receipt.clone();
    let mut raw = hex::decode(&r1.proof_bytes_hex).unwrap();
    let mid = raw.len() / 2;
    raw[mid] ^= 0xFF;
    r1.proof_bytes_hex = hex::encode(&raw);
    assert_eq!(
        verify_whir_logup_independent(&fx.circuit_1, &fx.circuit_2, &r1, None).verdict,
        Verdict::Reject
    );

    // 2. False zero_knowledge claim
    let mut r2 = receipt.clone();
    r2.zero_knowledge = true;
    assert_eq!(
        verify_whir_logup_independent(&fx.circuit_1, &fx.circuit_2, &r2, None).verdict,
        Verdict::Reject
    );

    // 3. Tamper metadata
    let mut r3 = receipt.clone();
    r3.metadata.provenance = "forged".into();
    assert_eq!(
        verify_whir_logup_independent(&fx.circuit_1, &fx.circuit_2, &r3, None).verdict,
        Verdict::Reject
    );

    // 4. Trailing garbage
    let mut r4 = receipt.clone();
    r4.proof_bytes_hex.push_str("ab");
    r4.proof_bytes_len += 1;
    assert_eq!(
        verify_whir_logup_independent(&fx.circuit_1, &fx.circuit_2, &r4, None).verdict,
        Verdict::Reject
    );

    // 5. Wrong public circuit
    assert_eq!(
        verify_whir_logup_independent(&fx.circuit_1, &fx.circuit_1, &receipt, None).verdict,
        Verdict::Reject
    );
}

#[test]
fn test_pknt_linkage_and_counterexamples() {
    let rep = run_pknt_linkage_study();
    assert!(rep.pknt_seed0_exact_gauge_max_score_diff < 1e-12);
    assert!(rep.pknt_seed0_opposite_cue_dark_fiber_preserved);
    assert_eq!(rep.counterexamples.len(), 4);
    for cx in &rep.counterexamples {
        assert!(cx.structural_check_passed, "{} structural check", cx.id);
        assert!(cx.behavioral_assurance_failed, "{} behavioral failure", cx.id);
    }
    // Check that contractive stays safe while expansive becomes UNKNOWN
    let contractive_t8 = rep
        .horizon_distortion_sweep
        .iter()
        .find(|r| r.regime == "contractive_L<1" && r.horizon_t == 8)
        .unwrap();
    let expansive_t8 = rep
        .horizon_distortion_sweep
        .iter()
        .find(|r| r.regime == "expansive_L>1" && r.horizon_t == 8)
        .unwrap();
    assert_eq!(contractive_t8.verifier_verdict, Verdict::AcceptApproxMarginSafe);
    assert_eq!(expansive_t8.verifier_verdict, Verdict::UnknownMarginUnresolved);
    let _ = (apply_tied_mlp_gauge, eye);
}
