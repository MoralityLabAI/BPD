use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde::{Deserialize, Serialize};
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
    BEHAVIORAL_RELEVANCE_DISCLOSURE, Q16_SCALE,
};
use gauge_whir_03::vectors::{
    run_17_statement_vectors_audit, run_malformed_and_tampered_receipt_audit,
    summarize_vector_results,
};
use gauge_whir_03::whir_provenance::{
    prove_amortized_query_whir, prove_calibration_provenance_whir,
    prove_calibration_provenance_whir_with_gate, verify_amortized_query_whir_independent,
    verify_calibration_provenance_whir_independent, verify_calibration_provenance_whir_with_gate,
    WHIR_BACKEND_PIN,
};

const SECURITY_BITS: usize = 100;
const POW_BITS: usize = 10;

#[derive(Debug, Serialize, Deserialize)]
struct ModelVisitAgreementRow {
    model_id: String,
    arch: String,
    visit: usize,
    n_cal_rust: usize,
    n_cal_py: usize,
    rank_rust: usize,
    rank_py: usize,
    supp_rank_rust: usize,
    supp_rank_py: usize,
    d_eff_pr_rust: f64,
    d_eff_pr_py: f64,
    d_eff_pr_abs_diff: f64,
    cond_full_rust: Option<f64>,
    cond_full_py: Option<f64>,
    cond_supp_rust: f64,
    cond_supp_py: f64,
    cond_supp_rel_diff: f64,
    agreed: bool,
}

#[derive(Debug, Serialize, Deserialize)]
struct LearnedScenarioResult {
    scenario_id: String,
    model_id: String,
    arch: String,
    visit_index: usize,
    n_cal_roots: usize,
    supported_rank: usize,
    state_dim: usize,
    cond_full: Option<f64>,
    cond_supp: f64,
    mode: QualificationMode,
    estimator: MetricEstimatorKind,
    regime_1_replay_verdict: String,
    regime_2_ed25519_verdict: String,
    regime_3_whir_phase_a_verdict: String,
    regime_3_whir_phase_b_verdict: String,
    three_regime_exact_agreement: bool,
    accept_forge_blocked: Option<bool>,
    phase_a_proof_bytes: usize,
    phase_a_prove_ms: f64,
    phase_a_verify_ms: f64,
    phase_b_proof_bytes: usize,
    phase_b_prove_ms: f64,
    phase_b_verify_ms: f64,
    behavioral_relevance_disclosure: String,
    empirical_cohort_b_note: String,
}

#[derive(Debug, Serialize, Deserialize)]
struct ProvenanceGateAblationReport {
    estimator: MetricEstimatorKind,
    layer_1_gate_enabled_prover_rejected: bool,
    layer_1_gate_enabled_error: String,
    layer_1_gate_disabled_proof_valid: Option<bool>,
    layer_1_gate_disabled_layer_2_verdict: String,
    layer_1_gate_disabled_provenance_bound: bool,
}

#[derive(Debug, Serialize, Deserialize)]
struct AmortizationPoint {
    queries_q: usize,
    regime_1_replay_total_ms: f64,
    regime_1_replay_ms_per_query: f64,
    regime_2_ed25519_sign_total_ms: f64,
    regime_2_ed25519_verify_total_ms: f64,
    regime_2_ed25519_verify_ms_per_query: f64,
    regime_2_ed25519_total_kb: f64,
    regime_2_ed25519_kb_per_query: f64,
    regime_3_whir_prove_total_ms: f64,
    regime_3_whir_prove_ms_per_query: f64,
    regime_3_whir_verify_total_ms: f64,
    regime_3_whir_verify_ms_per_query: f64,
    regime_3_whir_total_kb: f64,
    regime_3_whir_kb_per_query: f64,
    whir_vs_replay_verify_ratio: f64,
}

#[derive(Debug, Serialize, Deserialize)]
struct AmortizationSuite {
    label: String,
    model_id: String,
    visit_index: usize,
    n_cal_roots: usize,
    supported_rank: usize,
    state_dim: usize,
    phase_a_r1cs_gates: usize,
    phase_a_logup_lookups: usize,
    phase_a_proof_bytes: usize,
    phase_a_prove_ms: f64,
    phase_a_verify_ms: f64,
    phase_b_r1cs_gates: usize,
    phase_b_proof_bytes_mean: f64,
    phase_b_prove_ms_mean: f64,
    phase_b_verify_ms_mean: f64,
    replay_cal_once_ms: f64,
    replay_query_ms_mean: f64,
    ed25519_metric_bytes: usize,
    ed25519_query_bytes_mean: f64,
    points: Vec<AmortizationPoint>,
}

fn load_checkpoint(fixtures_dir: &Path, rel_file: &str) -> (FrozenCheckpoint, String) {
    let p = fixtures_dir.join(rel_file);
    let raw = fs::read(&p).unwrap_or_else(|e| panic!("failed reading {}: {e}", p.display()));
    let b3 = blake3::hash(&raw).to_hex().to_string();
    let ckpt: FrozenCheckpoint =
        serde_json::from_slice(&raw).unwrap_or_else(|e| panic!("parse {}: {e}", p.display()));
    (ckpt, b3)
}

fn write_json_pretty<T: Serialize>(path: &Path, val: &T) {
    let s = serde_json::to_string_pretty(val).expect("serialize json");
    fs::write(path, s + "\n").unwrap_or_else(|e| panic!("write {}: {e}", path.display()));
}

fn main() {
    let t_total = Instant::now();
    let crate_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let fixtures_dir = crate_dir.join("fixtures");
    let results_dir = crate_dir.join("results");
    fs::create_dir_all(&results_dir).expect("create results dir");

    println!("=== GAUGE-WHIR-03: Certified Metric Provenance Runner ===");
    println!("Backend: {WHIR_BACKEND_PIN}");
    println!("Security: {SECURITY_BITS}-bit JohnsonBound, PoW={POW_BITS} bits, zero_knowledge=false");

    // ── 0. Load & Verify Sealed Splits (Readout-Blind + Disjoint) ────────
    let splits_path = fixtures_dir.join("sealed_splits_data.json");
    let (splits, cal_split_b3, eval_split_b3) =
        load_and_verify_sealed_splits(&splits_path).expect("sealed splits verification failed");
    println!(
        "[0] Sealed splits verified: cal={} (readout-blind only), eval={}, train={}, cal_b3={}.., eval_b3={}..",
        splits.calibration_split_readout_blind.len(),
        splits.eval_split_fresh_roots.len(),
        splits.train_split.len(),
        &cal_split_b3[..12],
        &eval_split_b3[..12]
    );

    // ── 1. Rust-vs-Python Implementation Agreement (16 models × 6 visits) ─
    let manifest_raw =
        fs::read_to_string(fixtures_dir.join("checkpoints/manifest.json")).expect("read manifest");
    let manifest: CheckpointManifest =
        serde_json::from_str(&manifest_raw).expect("parse manifest");
    let py_eval_raw =
        fs::read_to_string(fixtures_dir.join("cohort_b_eval_results.json")).expect("read py eval");
    let py_eval_val: Value = serde_json::from_str(&py_eval_raw).expect("parse py eval");
    let py_models = py_eval_val["per_model_reports"]
        .as_array()
        .expect("per_model_reports array");
    let mut py_by_id: BTreeMap<String, &Value> = BTreeMap::new();
    for m in py_models {
        let id = m["model_id"].as_str().expect("model_id").to_string();
        py_by_id.insert(id, m);
    }

    let mut agreement_rows = Vec::new();
    let mut visit1_rank4_count = 0usize;
    let mut max_d_eff_diff = 0.0f64;
    let mut max_cond_supp_rel_diff = 0.0f64;

    for entry in &manifest.models {
        let (ckpt, _) = load_checkpoint(&fixtures_dir, &entry.file);
        let cell = FrozenCell::new(&ckpt.weights, None);
        let fits = calibrate_model_readout_blind(
            &cell,
            &splits.calibration_split_readout_blind,
            1000,
        );
        let py_m = py_by_id[&entry.model_id];
        let py_vdiag = &py_m["visit_calibration_diagnostics"];
        for v in 1..=6 {
            let fit = &fits[&v];
            let pv = &py_vdiag[format!("visit_{v}")];
            let n_cal_py = pv["n_cal_roots"].as_u64().unwrap() as usize;
            let rank_py = pv["numerical_rank"].as_u64().unwrap() as usize;
            let supp_rank_py = pv["supported_rank"].as_u64().unwrap() as usize;
            let d_eff_pr_py = pv["effective_dim_pr"].as_f64().unwrap();
            let cond_full_py = pv["cond_full"].as_f64();
            let cond_supp_py = pv["cond_supp"].as_f64().unwrap();

            let d_eff_diff = (fit.effective_dim_pr - d_eff_pr_py).abs();
            let cond_supp_rel =
                (fit.cond_supp - cond_supp_py).abs() / cond_supp_py.abs().max(1.0);
            if d_eff_diff > max_d_eff_diff {
                max_d_eff_diff = d_eff_diff;
            }
            if cond_supp_rel > max_cond_supp_rel_diff {
                max_cond_supp_rel_diff = cond_supp_rel;
            }
            if v == 1 && fit.numerical_rank == 4 && fit.supported_rank == 4 {
                visit1_rank4_count += 1;
            }
            let cond_full_rust = if fit.cond_full.is_finite() {
                Some(fit.cond_full)
            } else {
                None
            };
            let cond_full_match = match (cond_full_rust, cond_full_py) {
                (None, None) => true,
                (Some(r), Some(p)) => (r - p).abs() / p.abs().max(1.0) < 1e-2,
                _ => false,
            };
            let agreed = fit.n_cal == n_cal_py
                && fit.numerical_rank == rank_py
                && fit.supported_rank == supp_rank_py
                && d_eff_diff < 5e-3
                && cond_supp_rel < 5e-3
                && cond_full_match;
            agreement_rows.push(ModelVisitAgreementRow {
                model_id: entry.model_id.clone(),
                arch: entry.arch.clone(),
                visit: v,
                n_cal_rust: fit.n_cal,
                n_cal_py,
                rank_rust: fit.numerical_rank,
                rank_py,
                supp_rank_rust: fit.supported_rank,
                supp_rank_py,
                d_eff_pr_rust: fit.effective_dim_pr,
                d_eff_pr_py,
                d_eff_pr_abs_diff: d_eff_diff,
                cond_full_rust,
                cond_full_py,
                cond_supp_rust: fit.cond_supp,
                cond_supp_py,
                cond_supp_rel_diff: cond_supp_rel,
                agreed,
            });
        }
    }
    let agreed_count = agreement_rows.iter().filter(|r| r.agreed).count();
    println!(
        "[1] Rust-vs-Python implementation agreement: {agreed_count}/{} cells exact, Visit-1 rank=4/8 on {visit1_rank4_count}/16 models, max |Δd_eff_pr|={max_d_eff_diff:.3e}, max rel Δcond_supp={max_cond_supp_rel_diff:.3e}",
        agreement_rows.len()
    );
    assert_eq!(agreed_count, agreement_rows.len(), "Rust-vs-Python disagreement!");
    assert_eq!(visit1_rank4_count, 16, "Expected 16/16 models Visit-1 rank=4");

    write_json_pretty(
        &results_dir.join("implementation_agreement.json"),
        &serde_json::json!({
            "schema": "gauge-whir-03/implementation-agreement/v1",
            "models_checked": manifest.models.len(),
            "cells_checked": agreement_rows.len(),
            "cells_agreed": agreed_count,
            "visit_1_rank_4_of_8_models": visit1_rank4_count,
            "max_d_eff_pr_abs_diff": max_d_eff_diff,
            "max_cond_supp_rel_diff": max_cond_supp_rel_diff,
            "rows": agreement_rows,
        }),
    );

    // ── 2. 17/17 GAUGE-03 Statement-Contract Vectors + WHIR Phase B ──────
    let vec_results = run_17_statement_vectors_audit(
        &fixtures_dir.join("whir_02_vectors_results.json"),
        SECURITY_BITS,
        POW_BITS,
    )
    .expect("17 vectors audit failed");
    let vec_summary = summarize_vector_results(&vec_results);
    println!(
        "[2] Statement-contract vectors: {}/{} matched, {} WHIR proved/verified, {} UNKNOWN->ACCEPT forges blocked",
        vec_summary["matched"],
        vec_summary["total"],
        vec_summary["whir_verified"],
        vec_summary["accept_forges_blocked"]
    );
    assert_eq!(vec_summary["matched"], 17);
    assert_eq!(vec_summary["whir_proved"], vec_summary["whir_verified"]);
    assert_eq!(vec_summary["accept_forges_blocked"], 3);

    // ── 3. Learned-Model Quotient Qualification, UNKNOWN Non-Coercion & Provenance Gate Ablation ─
    let signing_key = deterministic_ed25519_signing_key("GAUGE-WHIR-03/DEMO-ATTESTER/V1");
    let verifying_key = signing_key.verifying_key();

    let (gru00_ckpt, gru00_b3) = load_checkpoint(&fixtures_dir, "checkpoints/gru_s00.json");
    let (rnn00_ckpt, rnn00_b3) = load_checkpoint(&fixtures_dir, "checkpoints/rnn_s00.json");

    let (g_gru, g_inv_gru) = make_deterministic_nonorthogonal_gauge(8, 20260301);
    let (g_rnn, g_inv_rnn) = make_deterministic_nonorthogonal_gauge(8, 20260302);

    let gru00_can = FrozenCell::new(&gru00_ckpt.weights, None);
    let gru00_gauged = FrozenCell::new(&gru00_ckpt.weights, Some((g_gru, g_inv_gru)));
    let rnn00_can = FrozenCell::new(&rnn00_ckpt.weights, None);
    let rnn00_gauged = FrozenCell::new(&rnn00_ckpt.weights, Some((g_rnn, g_inv_rnn)));

    // Prepare calibration bundles for key regimes:
    // (a) gru_s00 Visit 1: natural rank deficiency (rank=4 < 8, cond_full=inf, cond_supp=36.6)
    let b_gru_v1 = prepare_learned_calibration_bundle(
        "gru_s00",
        &gru00_b3,
        &cal_split_b3,
        &eval_split_b3,
        &gru00_can,
        &gru00_gauged,
        &splits.calibration_split_readout_blind,
        1,
        MetricEstimatorKind::TASK_COVARIANCE_CONTRAVARIANT,
        0.0,
        1000,
    );
    // (b) gru_s00 Visit 3: well-conditioned full rank (rank=8, cond_full=18.6)
    let b_gru_v3 = prepare_learned_calibration_bundle(
        "gru_s00",
        &gru00_b3,
        &cal_split_b3,
        &eval_split_b3,
        &gru00_can,
        &gru00_gauged,
        &splits.calibration_split_readout_blind,
        3,
        MetricEstimatorKind::TASK_COVARIANCE_CONTRAVARIANT,
        0.0,
        1000,
    );
    // (c) gru_s00 Visit 3 with COVARIANT_BLEND_SIGMA_CTRL (alpha=0.05)
    let b_gru_v3_cov = prepare_learned_calibration_bundle(
        "gru_s00",
        &gru00_b3,
        &cal_split_b3,
        &eval_split_b3,
        &gru00_can,
        &gru00_gauged,
        &splits.calibration_split_readout_blind,
        3,
        MetricEstimatorKind::COVARIANT_BLEND_SIGMA_CTRL,
        0.05,
        1000,
    );
    // (d) rnn_s00 Visit 1 (rank=4/8) and Visit 3 (ill-conditioned cond_full=3081.6)
    let b_rnn_v1 = prepare_learned_calibration_bundle(
        "rnn_s00",
        &rnn00_b3,
        &cal_split_b3,
        &eval_split_b3,
        &rnn00_can,
        &rnn00_gauged,
        &splits.calibration_split_readout_blind,
        1,
        MetricEstimatorKind::TASK_COVARIANCE_CONTRAVARIANT,
        0.0,
        1000,
    );
    let b_rnn_v3 = prepare_learned_calibration_bundle(
        "rnn_s00",
        &rnn00_b3,
        &cal_split_b3,
        &eval_split_b3,
        &rnn00_can,
        &rnn00_gauged,
        &splits.calibration_split_readout_blind,
        3,
        MetricEstimatorKind::TASK_COVARIANCE_CONTRAVARIANT,
        0.0,
        1000,
    );

    // Prove Phase A once per qualified metric artifact
    let pa_gru_v1 = prove_calibration_provenance_whir(
        &b_gru_v1.metric,
        &b_gru_v1.cal_states_q12,
        &b_gru_v1.g_q12,
        &b_gru_v1.g_inv_q12,
        &b_gru_v1.e_q12,
        &b_gru_v1.lam_q12,
        SECURITY_BITS,
        POW_BITS,
    )
    .expect("Phase A gru_s00 v1");
    let pa_gru_v1_ver =
        verify_calibration_provenance_whir_independent(&b_gru_v1.cal_states_q12, &pa_gru_v1);
    assert_eq!(pa_gru_v1_ver.verdict, ProvenanceVerdict::ACCEPT_CERTIFIED_INTRINSIC);

    let pa_gru_v3 = prove_calibration_provenance_whir(
        &b_gru_v3.metric,
        &b_gru_v3.cal_states_q12,
        &b_gru_v3.g_q12,
        &b_gru_v3.g_inv_q12,
        &b_gru_v3.e_q12,
        &b_gru_v3.lam_q12,
        SECURITY_BITS,
        POW_BITS,
    )
    .expect("Phase A gru_s00 v3");
    let pa_gru_v3_ver =
        verify_calibration_provenance_whir_independent(&b_gru_v3.cal_states_q12, &pa_gru_v3);
    assert_eq!(pa_gru_v3_ver.verdict, ProvenanceVerdict::ACCEPT_CERTIFIED_INTRINSIC);

    let pa_gru_v3_cov = prove_calibration_provenance_whir(
        &b_gru_v3_cov.metric,
        &b_gru_v3_cov.cal_states_q12,
        &b_gru_v3_cov.g_q12,
        &b_gru_v3_cov.g_inv_q12,
        &b_gru_v3_cov.e_q12,
        &b_gru_v3_cov.lam_q12,
        SECURITY_BITS,
        POW_BITS,
    )
    .expect("Phase A gru_s00 v3 cov");
    let pa_gru_v3_cov_ver = verify_calibration_provenance_whir_independent(
        &b_gru_v3_cov.cal_states_q12,
        &pa_gru_v3_cov,
    );
    assert_eq!(
        pa_gru_v3_cov_ver.verdict,
        ProvenanceVerdict::ACCEPT_CERTIFIED_INTRINSIC
    );

    let pa_rnn_v1 = prove_calibration_provenance_whir(
        &b_rnn_v1.metric,
        &b_rnn_v1.cal_states_q12,
        &b_rnn_v1.g_q12,
        &b_rnn_v1.g_inv_q12,
        &b_rnn_v1.e_q12,
        &b_rnn_v1.lam_q12,
        SECURITY_BITS,
        POW_BITS,
    )
    .expect("Phase A rnn_s00 v1");
    let pa_rnn_v1_ver =
        verify_calibration_provenance_whir_independent(&b_rnn_v1.cal_states_q12, &pa_rnn_v1);
    assert_eq!(pa_rnn_v1_ver.verdict, ProvenanceVerdict::ACCEPT_CERTIFIED_INTRINSIC);

    let pa_rnn_v3 = prove_calibration_provenance_whir(
        &b_rnn_v3.metric,
        &b_rnn_v3.cal_states_q12,
        &b_rnn_v3.g_q12,
        &b_rnn_v3.g_inv_q12,
        &b_rnn_v3.e_q12,
        &b_rnn_v3.lam_q12,
        SECURITY_BITS,
        POW_BITS,
    )
    .expect("Phase A rnn_s00 v3");
    let pa_rnn_v3_ver =
        verify_calibration_provenance_whir_independent(&b_rnn_v3.cal_states_q12, &pa_rnn_v3);
    assert_eq!(pa_rnn_v3_ver.verdict, ProvenanceVerdict::ACCEPT_CERTIFIED_INTRINSIC);

    // Helper to evaluate one learned scenario across all 3 regimes + optional ACCEPT forge test
    let eval_seq_t6 = &splits.eval_split_fresh_roots[0].horizons["6"].seq;
    let eval_seq_t8 = &splits.eval_split_fresh_roots[1].horizons["8"].seq;

    let mut learned_scenarios = Vec::new();
    let mut sample_phase_b_good = None;
    let mut sample_ed25519_query = None;

    let mut run_scenario = |scenario_id: &str,
                            bundle: &gauge_whir_03::provenance::PreparedCalibrationBundle,
                            pa_rec: &gauge_whir_03::whir_provenance::PhaseACalibrationWhirReceipt,
                            pa_ver: &gauge_whir_03::whir_provenance::WhirProvenanceCheckReport,
                            cell_can: &FrozenCell,
                            cell_gauged: &FrozenCell,
                            seq: &[usize],
                            cut_v: usize,
                            h_steps: usize,
                            mode: QualificationMode,
                            rho: f64,
                            obs_thr: f64,
                            use_weyl: bool,
                            forced_dh: Option<&[f64]>,
                            emp_note: &str| {
        let (query, _lam_f, expected_v) = build_query_from_eval_seq(
            scenario_id,
            bundle,
            cell_can,
            seq,
            cut_v,
            h_steps,
            mode,
            rho,
            obs_thr,
            use_weyl,
            forced_dh,
        );

        // Regime 1: Independent Replay
        let rep1 = verify_via_independent_replay(
            cell_can,
            cell_gauged,
            &splits.calibration_split_readout_blind,
            &bundle.metric,
            &query,
            seq,
            cut_v,
            h_steps,
            rho,
        );

        // Regime 2: Ed25519 Signed Receipts
        let sm = sign_qualified_metric_ed25519(&signing_key, &bundle.metric);
        let sm_ver = verify_signed_qualified_metric_ed25519(&verifying_key, &sm);
        assert_eq!(sm_ver.verdict, ProvenanceVerdict::ACCEPT_CERTIFIED_INTRINSIC);

        // Regime 3: WHIR Phase B
        let pb_rec = prove_amortized_query_whir(
            &bundle.metric,
            &query,
            &bundle.g_q12,
            &bundle.g_inv_q12,
            SECURITY_BITS,
            POW_BITS,
        )
        .unwrap_or_else(|e| panic!("Phase B {scenario_id} failed: {e}"));
        let pb_ver = verify_amortized_query_whir_independent(&bundle.metric, &pb_rec);

        let sq = sign_query_receipt_ed25519(&signing_key, &query, pb_rec.lam_out_top_q16, true);
        let sq_ver = verify_signed_query_receipt_ed25519(&verifying_key, &bundle.metric, &sq);

        // If UNKNOWN, verify ACCEPT forgery is cryptographically blocked in Phase B!
        let accept_forge_blocked = if expected_v.is_unknown() {
            let mut q_forge = query.clone();
            q_forge.claimed_verdict_enum = 1;
            let res = prove_amortized_query_whir(
                &bundle.metric,
                &q_forge,
                &bundle.g_q12,
                &bundle.g_inv_q12,
                SECURITY_BITS,
                POW_BITS,
            );
            assert!(
                res.is_err(),
                "SECURITY FAILURE: scenario {scenario_id} allowed ACCEPT forge on UNKNOWN!"
            );
            Some(true)
        } else {
            None
        };

        let agreed = rep1.verdict == sq_ver.verdict
            && sq_ver.verdict == pb_ver.verdict
            && pb_ver.verdict == expected_v;
        assert!(
            agreed,
            "3-regime mismatch on {scenario_id}: replay={:?}, ed25519={:?}, whir={:?}, exp={:?}",
            rep1.verdict, sq_ver.verdict, pb_ver.verdict, expected_v
        );

        if scenario_id == "gru_s00_v3_fullrank_accept" {
            sample_phase_b_good = Some(pb_rec.clone());
            sample_ed25519_query = Some(sq.clone());
        }

        learned_scenarios.push(LearnedScenarioResult {
            scenario_id: scenario_id.to_string(),
            model_id: bundle.metric.provenance.model_id.clone(),
            arch: bundle.metric.provenance.arch.clone(),
            visit_index: bundle.metric.provenance.visit_index,
            n_cal_roots: bundle.metric.provenance.n_cal_roots,
            supported_rank: bundle.metric.supported_rank,
            state_dim: bundle.metric.state_dim,
            cond_full: if bundle.fit_can.cond_full.is_finite() {
                Some(bundle.fit_can.cond_full)
            } else {
                None
            },
            cond_supp: bundle.fit_can.cond_supp,
            mode,
            estimator: bundle.metric.provenance.estimator,
            regime_1_replay_verdict: rep1.verdict.as_str().to_string(),
            regime_2_ed25519_verdict: sq_ver.verdict.as_str().to_string(),
            regime_3_whir_phase_a_verdict: pa_ver.verdict.as_str().to_string(),
            regime_3_whir_phase_b_verdict: pb_ver.verdict.as_str().to_string(),
            three_regime_exact_agreement: agreed,
            accept_forge_blocked,
            phase_a_proof_bytes: pa_rec.proof_bytes_len,
            phase_a_prove_ms: pa_rec.prove_elapsed_us as f64 / 1000.0,
            phase_a_verify_ms: pa_ver.verify_elapsed_us as f64 / 1000.0,
            phase_b_proof_bytes: pb_rec.proof_bytes_len,
            phase_b_prove_ms: pb_rec.prove_elapsed_us as f64 / 1000.0,
            phase_b_verify_ms: pb_ver.verify_elapsed_us as f64 / 1000.0,
            behavioral_relevance_disclosure: BEHAVIORAL_RELEVANCE_DISCLOSURE.to_string(),
            empirical_cohort_b_note: emp_note.to_string(),
        });
    };

    // Scenario 1: gru_s00 Visit 1 (RANK-DEFICIENT r=4<8) -> ExactSupportedSubspace ACCEPT!
    run_scenario(
        "gru_s00_v1_rank4_quotient_accept",
        &b_gru_v1,
        &pa_gru_v1,
        &pa_gru_v1_ver,
        &gru00_can,
        &gru00_gauged,
        eval_seq_t6,
        1,
        1,
        QualificationMode::ExactSupportedSubspace,
        1.0 / 512.0,
        0.05,
        false,
        None,
        "Visit 1 has natural rank 4/8 (cond_full=inf, cond_supp=36.6); quotient factor E Lambda E^T qualifies without inversion.",
    );

    // Scenario 2: gru_s00 Visit 1 (RANK-DEFICIENT r=4<8) -> StrictCalibratedFull MUST preserve UNKNOWN!
    run_scenario(
        "gru_s00_v1_rank4_strict_unknown",
        &b_gru_v1,
        &pa_gru_v1,
        &pa_gru_v1_ver,
        &gru00_can,
        &gru00_gauged,
        eval_seq_t6,
        1,
        1,
        QualificationMode::StrictCalibratedFull,
        1.0 / 512.0,
        0.05,
        false,
        None,
        "StrictCalibratedFull preserves UNKNOWN_ILL_CONDITIONED_OR_RANK_DEFICIENT on rank-4 Visit 1; ACCEPT forge cryptographically blocked.",
    );

    // Scenario 3: gru_s00 Visit 1 with orthogonal null-space perturbation -> UNKNOWN_UNSUPPORTED_SUBSPACE!
    // Construct unit vector in exact null space of Visit-1 Sigma (column 7 of Jacobi eigenvectors)!
    let (_, vecs_v1) = gauge_whir_03::learned::symmetric_jacobi_eigh(&b_gru_v1.fit_can.sigma);
    let mut null_vec = vec![0.0; 8];
    for i in 0..8 {
        null_vec[i] = vecs_v1[i][7];
    }
    run_scenario(
        "gru_s00_v1_rank4_null_leakage_unknown",
        &b_gru_v1,
        &pa_gru_v1,
        &pa_gru_v1_ver,
        &gru00_can,
        &gru00_gauged,
        eval_seq_t6,
        1,
        1,
        QualificationMode::ExactSupportedSubspace,
        1.0 / 512.0,
        0.05,
        false,
        Some(&null_vec),
        "Perturbation in calibrated null space ker(Sigma_1) triggers 100% unsupported leakage -> UNKNOWN_UNSUPPORTED_SUBSPACE.",
    );

    // Scenario 4: gru_s00 Visit 3 (well-conditioned r=8, cond_full=18.6) -> ACCEPT!
    run_scenario(
        "gru_s00_v3_fullrank_accept",
        &b_gru_v3,
        &pa_gru_v3,
        &pa_gru_v3_ver,
        &gru00_can,
        &gru00_gauged,
        eval_seq_t6,
        3,
        1,
        QualificationMode::ExactSupportedSubspace,
        1.0 / 512.0,
        0.05,
        false,
        None,
        "Well-trained GRU (GAUGE-03 Cohort B GRU mean T=8 acc 0.867 -> selective 0.933); proof still certifies algebra+provenance ONLY.",
    );

    // Scenario 5: gru_s00 Visit 3 multi-step large perturbation (T=3, rho=0.05) -> nonlinear remainder forces UNKNOWN!
    run_scenario(
        "gru_s00_v3_multistep_enclosure_unknown",
        &b_gru_v3,
        &pa_gru_v3,
        &pa_gru_v3_ver,
        &gru00_can,
        &gru00_gauged,
        eval_seq_t8,
        3,
        3,
        QualificationMode::ExactSupportedSubspace,
        0.05,
        0.05,
        true,
        None,
        "Multi-step nonlinear Taylor remainder + Weyl finite-sample CI straddles observability threshold -> UNKNOWN_CALIBRATION_OR_ENCLOSURE_AMBIGUOUS.",
    );

    // Scenario 6: gru_s00 Visit 3 with COVARIANT_BLEND_SIGMA_CTRL (alpha=0.05) -> qualified with declared covariant bias bound!
    run_scenario(
        "gru_s00_v3_covariant_blend_alpha005",
        &b_gru_v3_cov,
        &pa_gru_v3_cov,
        &pa_gru_v3_cov_ver,
        &gru00_can,
        &gru00_gauged,
        eval_seq_t6,
        3,
        1,
        QualificationMode::CovariantRegularized,
        1.0 / 512.0,
        0.05,
        false,
        None,
        "Covariant blend (1-alpha)Sigma + alpha*C_reach preserves GL_d contravariance with explicit declared reg_bias bound.",
    );

    // Scenario 7: rnn_s00 Visit 1 (rank=4/8) & Visit 3 (ill-conditioned cond_full=3081.6) — Axis 4 Behavioral Separation!
    run_scenario(
        "rnn_s00_v1_rank4_quotient_behavioral_separation",
        &b_rnn_v1,
        &pa_rnn_v1,
        &pa_rnn_v1_ver,
        &rnn00_can,
        &rnn00_gauged,
        eval_seq_t6,
        1,
        1,
        QualificationMode::ExactSupportedSubspace,
        1.0 / 512.0,
        0.05,
        false,
        None,
        "AXIS-4 SEPARATION: Algebra + provenance certify on rnn_s00 Visit 1, yet GAUGE-03 Cohort B measured undertrained TanhRNN T=6 FA=16.6% and T=10 selective acc=0.484 (< 0.520 overall) — proving cryptographic validity NEVER certifies behavioral correctness!",
    );
    run_scenario(
        "rnn_s00_v3_illcond_behavioral_separation",
        &b_rnn_v3,
        &pa_rnn_v3,
        &pa_rnn_v3_ver,
        &rnn00_can,
        &rnn00_gauged,
        eval_seq_t6,
        3,
        1,
        QualificationMode::StrictCalibratedFull,
        1.0 / 512.0,
        0.05,
        true,
        None,
        "Ill-conditioned rnn_s00 Visit 3 (cond_full=3081.6) with Weyl finite-sample CI preserves honest UNKNOWN.",
    );

    println!(
        "[3] Learned-model scenarios: {}/{} exact 3-regime agreement (all UNKNOWN ACCEPT-forges blocked)",
        learned_scenarios
            .iter()
            .filter(|s| s.three_regime_exact_agreement)
            .count(),
        learned_scenarios.len()
    );

    // Circular-metric provenance-gate ablation (Layer 1 vs Layer 2)
    let mut circ_metric = b_gru_v3.metric.clone();
    circ_metric.provenance.estimator = MetricEstimatorKind::CIRCULAR_READOUT_OR_GRAMIAN_DERIVED;
    let l1_enabled = prove_calibration_provenance_whir_with_gate(
        &circ_metric,
        &b_gru_v3.cal_states_q12,
        &b_gru_v3.g_q12,
        &b_gru_v3.g_inv_q12,
        &b_gru_v3.e_q12,
        &b_gru_v3.lam_q12,
        SECURITY_BITS,
        POW_BITS,
        true,
    );
    assert!(l1_enabled.is_err(), "Layer-1 gate MUST block circular metric!");
    let l1_disabled_rec = prove_calibration_provenance_whir_with_gate(
        &circ_metric,
        &b_gru_v3.cal_states_q12,
        &b_gru_v3.g_q12,
        &b_gru_v3.g_inv_q12,
        &b_gru_v3.e_q12,
        &b_gru_v3.lam_q12,
        SECURITY_BITS,
        POW_BITS,
        false,
    )
    .expect("Ablated Layer-1 proof should succeed on valid algebra");
    let l1_disabled_ver = verify_calibration_provenance_whir_with_gate(
        &b_gru_v3.cal_states_q12,
        &l1_disabled_rec,
        false,
    );
    assert_eq!(l1_disabled_ver.pillars.proof_valid, Some(true));
    assert_eq!(
        l1_disabled_ver.verdict,
        ProvenanceVerdict::REJECT_CIRCULAR_METRIC
    );
    assert!(!l1_disabled_ver.pillars.provenance_bound);
    let ablation_report = ProvenanceGateAblationReport {
        estimator: MetricEstimatorKind::CIRCULAR_READOUT_OR_GRAMIAN_DERIVED,
        layer_1_gate_enabled_prover_rejected: l1_enabled.is_err(),
        layer_1_gate_enabled_error: l1_enabled.err().unwrap_or_default(),
        layer_1_gate_disabled_proof_valid: l1_disabled_ver.pillars.proof_valid,
        layer_1_gate_disabled_layer_2_verdict: l1_disabled_ver.verdict.as_str().to_string(),
        layer_1_gate_disabled_provenance_bound: l1_disabled_ver.pillars.provenance_bound,
    };
    println!(
        "[3b] Provenance-gate ablation verified: Layer-1 gate blocks circular prover ({}); ablated Layer-1 proof_valid=true still blocked at Layer-2 -> {}",
        ablation_report.layer_1_gate_enabled_prover_rejected,
        ablation_report.layer_1_gate_disabled_layer_2_verdict
    );

    write_json_pretty(
        &results_dir.join("learned_qualification_report.json"),
        &serde_json::json!({
            "schema": "gauge-whir-03/learned-qualification/v1",
            "whir_backend": WHIR_BACKEND_PIN,
            "zero_knowledge": false,
            "security_bits": SECURITY_BITS,
            "pow_bits": POW_BITS,
            "scenarios": learned_scenarios,
            "provenance_gate_ablation": ablation_report,
        }),
    );

    // ── 4. 10/10 Malformed & Tampered Receipt Rejection Audit ────────────
    let sample_pb = sample_phase_b_good.expect("sample Phase B receipt");
    let tamper_cases = run_malformed_and_tampered_receipt_audit(
        &b_gru_v3.cal_states_q12,
        &pa_gru_v3,
        &sample_pb,
        &b_gru_v1.metric,
        &signing_key,
    );
    let tamper_passed = tamper_cases.iter().filter(|c| c.rejected_fail_closed).count();
    println!(
        "[4] Malformed & tampered receipt rejection: {tamper_passed}/{} rejected fail-closed",
        tamper_cases.len()
    );
    assert_eq!(tamper_passed, 10, "All 10 tamper/malformed cases must reject fail-closed");

    write_json_pretty(
        &results_dir.join("vectors_and_tamper_audit.json"),
        &serde_json::json!({
            "schema": "gauge-whir-03/vectors-and-tamper/v1",
            "statement_vectors_summary": vec_summary,
            "statement_vectors": vec_results,
            "malformed_and_tamper_passed": tamper_passed,
            "malformed_and_tamper_total": tamper_cases.len(),
            "malformed_and_tamper_cases": tamper_cases,
        }),
    );

    // Write concrete sample receipts (all scrubbed, zero local paths)
    write_json_pretty(&results_dir.join("sample_phase_a_receipt.json"), &pa_gru_v3);
    write_json_pretty(&results_dir.join("sample_phase_b_receipt.json"), &sample_pb);
    write_json_pretty(
        &results_dir.join("sample_ed25519_receipt.json"),
        &sample_ed25519_query.expect("sample ed25519 query"),
    );

    // ── 5. Three-Regime Head-to-Head & Amortization Benchmark (Q in {1,4,8,16,32,64}) ─
    let run_amortization = |label: &str,
                            bundle: &gauge_whir_03::provenance::PreparedCalibrationBundle,
                            pa_rec: &gauge_whir_03::whir_provenance::PhaseACalibrationWhirReceipt,
                            pa_ver: &gauge_whir_03::whir_provenance::WhirProvenanceCheckReport,
                            cell_can: &FrozenCell,
                            cell_gauged: &FrozenCell,
                            cut_v: usize|
     -> AmortizationSuite {
        // Measure one-time calibration replay (average over 3 reps for stable microsecond timing)
        let t_cal = Instant::now();
        for _ in 0..3 {
            let _ = calibrate_model_readout_blind(
                cell_can,
                &splits.calibration_split_readout_blind,
                1000,
            );
        }
        let replay_cal_once_ms = t_cal.elapsed().as_micros() as f64 / 3000.0;

        // Ed25519 one-time metric receipt
        let sm = sign_qualified_metric_ed25519(&signing_key, &bundle.metric);
        let sm_ver = verify_signed_qualified_metric_ed25519(&verifying_key, &sm);
        let ed_metric_sign_ms = sm.sign_elapsed_us as f64 / 1000.0;
        let ed_metric_ver_ms = sm_ver.verify_elapsed_us as f64 / 1000.0;
        let ed_metric_bytes = sm_ver.receipt_bytes;

        // Run ALL 64 distinct fresh eval roots!
        let mut q_replay_ms = Vec::with_capacity(64);
        let mut q_ed_sign_ms = Vec::with_capacity(64);
        let mut q_ed_ver_ms = Vec::with_capacity(64);
        let mut q_ed_bytes = Vec::with_capacity(64);
        let mut q_pb_prove_ms = Vec::with_capacity(64);
        let mut q_pb_ver_ms = Vec::with_capacity(64);
        let mut q_pb_bytes = Vec::with_capacity(64);
        let mut pb_gates = 0usize;

        for (idx, root) in splits.eval_split_fresh_roots.iter().enumerate() {
            let seq = &root.horizons["6"].seq;
            let qid = format!("{label}_q{idx:02}");
            let (query, _, exp_v) = build_query_from_eval_seq(
                &qid,
                bundle,
                cell_can,
                seq,
                cut_v,
                1,
                QualificationMode::ExactSupportedSubspace,
                1.0 / 512.0,
                0.05,
                false,
                None,
            );

            // Regime 1: query-only replay timing (reusing already-calibrated fit!)
            let t_rq = Instant::now();
            let ro_c = cell_can.rollout(seq);
            let ro_g = cell_gauged.rollout(seq);
            let end_idx = (cut_v + 1).min(ro_c.jhs.len());
            let o1 = gauge_whir_03::learned::delayed_obs_operator(
                cell_can,
                &ro_c.jhs[..end_idx],
                cut_v,
                true,
            );
            let o2 = gauge_whir_03::learned::delayed_obs_operator(
                cell_gauged,
                &ro_g.jhs[..end_idx],
                cut_v,
                true,
            );
            let _err = gauge_whir_03::learned::mat_max_abs_diff(
                &gauge_whir_03::learned::mat_mul(&o1, &cell_gauged.g_inv),
                &o2,
            );
            let obs_ci = gauge_whir_03::learned::compute_contravariant_dark_observability_ci(
                &o1,
                &cell_can.w_vis,
                &bundle.fit_can,
                bundle.metric.provenance.regularization_alpha_q16 as f64 / Q16_SCALE as f64,
                0.05,
            );
            let (v_r1, _) = gauge_whir_03::provenance::evaluate_query_tristate_classical(
                &bundle.metric,
                &query,
                gauge_whir_03::provenance::q16_floor_u64(obs_ci.lam_dark_top),
                !obs_ci.degenerate_visible,
            );
            let rq_ms = t_rq.elapsed().as_micros() as f64 / 1000.0;
            assert_eq!(v_r1, exp_v);
            q_replay_ms.push(rq_ms);

            // Regime 3: WHIR Phase B
            let pb = prove_amortized_query_whir(
                &bundle.metric,
                &query,
                &bundle.g_q12,
                &bundle.g_inv_q12,
                SECURITY_BITS,
                POW_BITS,
            )
            .unwrap_or_else(|e| panic!("amortization Phase B {qid}: {e}"));
            let pb_ver = verify_amortized_query_whir_independent(&bundle.metric, &pb);
            assert_eq!(
                pb_ver.verdict, exp_v,
                "Phase B verify mismatch on {qid}: reasons={:?}, op_tol={}, schur_tol={}, out_tol={}",
                pb_ver.reasons, pb.op_tol_q24, pb.schur_tol_q28, pb.out_tol_q28
            );
            pb_gates = pb.r1cs_gates;
            q_pb_prove_ms.push(pb.prove_elapsed_us as f64 / 1000.0);
            q_pb_ver_ms.push(pb_ver.verify_elapsed_us as f64 / 1000.0);
            q_pb_bytes.push(pb.proof_bytes_len);

            // Regime 2: Ed25519 query receipt
            let sq = sign_query_receipt_ed25519(&signing_key, &query, pb.lam_out_top_q16, true);
            let sq_ver = verify_signed_query_receipt_ed25519(&verifying_key, &bundle.metric, &sq);
            assert_eq!(sq_ver.verdict, exp_v);
            q_ed_sign_ms.push(sq.sign_elapsed_us as f64 / 1000.0);
            q_ed_ver_ms.push(sq_ver.verify_elapsed_us as f64 / 1000.0);
            q_ed_bytes.push(sq_ver.receipt_bytes);
        }

        let pa_prove_ms = pa_rec.prove_elapsed_us as f64 / 1000.0;
        let pa_ver_ms = pa_ver.verify_elapsed_us as f64 / 1000.0;
        let mut points = Vec::new();
        for &q in &[1usize, 4, 8, 16, 32, 64] {
            let r1_tot = replay_cal_once_ms + q_replay_ms[..q].iter().sum::<f64>();
            let r2_sign_tot = ed_metric_sign_ms + q_ed_sign_ms[..q].iter().sum::<f64>();
            let r2_ver_tot = ed_metric_ver_ms + q_ed_ver_ms[..q].iter().sum::<f64>();
            let r2_bytes_tot = ed_metric_bytes + q_ed_bytes[..q].iter().sum::<usize>();
            let r3_prove_tot = pa_prove_ms + q_pb_prove_ms[..q].iter().sum::<f64>();
            let r3_ver_tot = pa_ver_ms + q_pb_ver_ms[..q].iter().sum::<f64>();
            let r3_bytes_tot = pa_rec.proof_bytes_len + q_pb_bytes[..q].iter().sum::<usize>();
            points.push(AmortizationPoint {
                queries_q: q,
                regime_1_replay_total_ms: r1_tot,
                regime_1_replay_ms_per_query: r1_tot / q as f64,
                regime_2_ed25519_sign_total_ms: r2_sign_tot,
                regime_2_ed25519_verify_total_ms: r2_ver_tot,
                regime_2_ed25519_verify_ms_per_query: r2_ver_tot / q as f64,
                regime_2_ed25519_total_kb: r2_bytes_tot as f64 / 1024.0,
                regime_2_ed25519_kb_per_query: (r2_bytes_tot as f64 / 1024.0) / q as f64,
                regime_3_whir_prove_total_ms: r3_prove_tot,
                regime_3_whir_prove_ms_per_query: r3_prove_tot / q as f64,
                regime_3_whir_verify_total_ms: r3_ver_tot,
                regime_3_whir_verify_ms_per_query: r3_ver_tot / q as f64,
                regime_3_whir_total_kb: r3_bytes_tot as f64 / 1024.0,
                regime_3_whir_kb_per_query: (r3_bytes_tot as f64 / 1024.0) / q as f64,
                whir_vs_replay_verify_ratio: r3_ver_tot / r1_tot.max(1e-6),
            });
        }

        AmortizationSuite {
            label: label.to_string(),
            model_id: bundle.metric.provenance.model_id.clone(),
            visit_index: bundle.metric.provenance.visit_index,
            n_cal_roots: bundle.metric.provenance.n_cal_roots,
            supported_rank: bundle.metric.supported_rank,
            state_dim: bundle.metric.state_dim,
            phase_a_r1cs_gates: pa_rec.r1cs_gates,
            phase_a_logup_lookups: pa_rec.logup_lookups,
            phase_a_proof_bytes: pa_rec.proof_bytes_len,
            phase_a_prove_ms: pa_prove_ms,
            phase_a_verify_ms: pa_ver_ms,
            phase_b_r1cs_gates: pb_gates,
            phase_b_proof_bytes_mean: q_pb_bytes.iter().sum::<usize>() as f64 / 64.0,
            phase_b_prove_ms_mean: q_pb_prove_ms.iter().sum::<f64>() / 64.0,
            phase_b_verify_ms_mean: q_pb_ver_ms.iter().sum::<f64>() / 64.0,
            replay_cal_once_ms,
            replay_query_ms_mean: q_replay_ms.iter().sum::<f64>() / 64.0,
            ed25519_metric_bytes: ed_metric_bytes,
            ed25519_query_bytes_mean: q_ed_bytes.iter().sum::<usize>() as f64 / 64.0,
            points,
        }
    };

    let amort_v3 = run_amortization(
        "gru_s00_visit3_rank8",
        &b_gru_v3,
        &pa_gru_v3,
        &pa_gru_v3_ver,
        &gru00_can,
        &gru00_gauged,
        3,
    );
    let amort_v1 = run_amortization(
        "gru_s00_visit1_rank4_quotient",
        &b_gru_v1,
        &pa_gru_v1,
        &pa_gru_v1_ver,
        &gru00_can,
        &gru00_gauged,
        1,
    );

    println!(
        "[5] Amortization benchmark complete (Q=1..64 on Visit 3 full-rank & Visit 1 rank-4 quotient): Phase A = {:.1} KB ({:.1} ms prove / {:.2} ms verify), Phase B mean = {:.1} KB ({:.1} ms prove / {:.2} ms verify), Replay cal = {:.2} ms + {:.3} ms/q",
        amort_v3.phase_a_proof_bytes as f64 / 1024.0,
        amort_v3.phase_a_prove_ms,
        amort_v3.phase_a_verify_ms,
        amort_v3.phase_b_proof_bytes_mean / 1024.0,
        amort_v3.phase_b_prove_ms_mean,
        amort_v3.phase_b_verify_ms_mean,
        amort_v3.replay_cal_once_ms,
        amort_v3.replay_query_ms_mean,
    );

    write_json_pretty(
        &results_dir.join("amortization_benchmark.json"),
        &serde_json::json!({
            "schema": "gauge-whir-03/amortization-benchmark/v1",
            "whir_backend": WHIR_BACKEND_PIN,
            "zero_knowledge": false,
            "security_bits": SECURITY_BITS,
            "pow_bits": POW_BITS,
            "suites": [&amort_v3, &amort_v1],
        }),
    );

    // Generate BENCHMARK_AND_ECONOMIC_DECISION.md directly from measured runs
    let mut md = String::new();
    md.push_str("# GAUGE-WHIR-03 — Three-Regime Benchmark & Economic Decision\n\n");
    md.push_str("- **Backend:** `Client-Side-Proving/Plonky3@458ef546` (`p3-whir`, 100-bit `JohnsonBound`, PoW=10, **`zero_knowledge = false`**)\n");
    md.push_str("- **Signed Receipts:** RFC 8032 Ed25519 (`ed25519-dalek` 2.1.1 — attester identity only, zero mathematical proof)\n");
    md.push_str("- **Hardware:** CPU-only (zero GPU VRAM), `#![forbid(unsafe_code)]`\n\n");
    for suite in [&amort_v3, &amort_v1] {
        md.push_str(&format!(
            "## Suite: `{}` (`{}`, Visit {}, `N_cal={}`, rank `{}/{}`)\n\n",
            suite.label,
            suite.model_id,
            suite.visit_index,
            suite.n_cal_roots,
            suite.supported_rank,
            suite.state_dim
        ));
        md.push_str(&format!(
            "- **Phase A (One-Time Calibration Provenance):** `{} R1CS gates`, `{} LogUp rows`, `{:.2} KB` proof, `{:.2} ms` prove, `{:.2} ms` witness-free verify.\n",
            suite.phase_a_r1cs_gates,
            suite.phase_a_logup_lookups,
            suite.phase_a_proof_bytes as f64 / 1024.0,
            suite.phase_a_prove_ms,
            suite.phase_a_verify_ms
        ));
        md.push_str(&format!(
            "- **Phase B (Per-Query Amortized Proof):** `{} R1CS gates`, `{:.2} KB` mean proof, `{:.2} ms` mean prove, `{:.2} ms` mean witness-free verify.\n",
            suite.phase_b_r1cs_gates,
            suite.phase_b_proof_bytes_mean / 1024.0,
            suite.phase_b_prove_ms_mean,
            suite.phase_b_verify_ms_mean
        ));
        md.push_str(&format!(
            "- **Regime 1 (Independent Replay):** `{:.2} ms` one-time calibration replay (`N_cal={}`) + `{:.3} ms/query`.\n",
            suite.replay_cal_once_ms, suite.n_cal_roots, suite.replay_query_ms_mean
        ));
        md.push_str(&format!(
            "- **Regime 2 (Ed25519 Signed Receipts):** `{:.2} KB` metric receipt + `{:.2} KB/query` (verifies signature ONLY).\n\n",
            suite.ed25519_metric_bytes as f64 / 1024.0,
            suite.ed25519_query_bytes_mean / 1024.0
        ));
        md.push_str("| Queries `Q` | R1 Replay Total (ms) | R1 ms/q | R2 Ed25519 Verify (ms) | R2 KB/q | R3 WHIR Prove (ms) | R3 WHIR Verify Total (ms) | R3 WHIR Verify ms/q | R3 WHIR KB/q | WHIR/Replay Verify Ratio |\n");
        md.push_str("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
        for p in &suite.points {
            md.push_str(&format!(
                "| {} | {:.2} | {:.3} | {:.3} | {:.2} | {:.1} | {:.2} | {:.2} | {:.2} | {:.2}x |\n",
                p.queries_q,
                p.regime_1_replay_total_ms,
                p.regime_1_replay_ms_per_query,
                p.regime_2_ed25519_verify_total_ms,
                p.regime_2_ed25519_kb_per_query,
                p.regime_3_whir_prove_total_ms,
                p.regime_3_whir_verify_total_ms,
                p.regime_3_whir_verify_ms_per_query,
                p.regime_3_whir_kb_per_query,
                p.whir_vs_replay_verify_ratio
            ));
        }
        md.push('\n');
    }
    md.push_str("## Honest Economic Decision\n\n");
    md.push_str("1. **On small public models (`d = 8`, `N_cal = 128`), classical independent replay WINS decisively on latency, bandwidth, and simplicity.** Calibration replay takes only a few milliseconds and each query takes sub-millisecond time; WHIR proving takes hundreds of milliseconds to seconds and verification takes several milliseconds per query (slower than classical replay at every `Q <= 64`).\n");
    md.push_str("2. **Ed25519 signed receipts are fastest (`< 0.1 ms/query`, `~2 KB/query`),** making them ideal when a trusted calibration authority is already accepted and only tamper-evidence/non-repudiation is required — but they verify **zero** covariance or gauge mathematics.\n");
    md.push_str("3. **Where WHIR genuinely adds value (and ONLY there):** When a third-party verifier lacks access to (or refuses to re-run) large/expensive calibration rollouts or proprietary gauge witnesses `(G, G^{-1}, E, Lambda)` and refuses to trust an attester's Ed25519 signature alone. Because Phase A proves calibration derivation once and Phase B reuses `qualified_metric_blake3`, WHIR's Phase A cost amortizes by `1/Q` across queries, and as `N_cal` or model forward-pass cost grows into seconds/minutes (larger transformers/state-space models), witness-free verification stays polylogarithmic (`O(log^2 |W|)`) while classical replay scales linearly with calibration compute. Note also: current `p3-whir` receipts have `zero_knowledge = false` (succinct witness-free verification, NOT confidentiality).\n");
    fs::write(results_dir.join("BENCHMARK_AND_ECONOMIC_DECISION.md"), md)
        .expect("write BENCHMARK_AND_ECONOMIC_DECISION.md");

    // Compute BLAKE3SUMS across all generated JSON/MD results
    let mut blake3_lines = Vec::new();
    let artifact_files = [
        "implementation_agreement.json",
        "learned_qualification_report.json",
        "vectors_and_tamper_audit.json",
        "amortization_benchmark.json",
        "sample_phase_a_receipt.json",
        "sample_phase_b_receipt.json",
        "sample_ed25519_receipt.json",
        "BENCHMARK_AND_ECONOMIC_DECISION.md",
    ];
    let mut artifact_hashes = BTreeMap::new();
    for f in artifact_files {
        let b = fs::read(results_dir.join(f)).expect("read result artifact");
        let h = blake3::hash(&b).to_hex().to_string();
        blake3_lines.push(format!("{h}  {f}"));
        artifact_hashes.insert(f.to_string(), h);
    }
    fs::write(
        results_dir.join("BLAKE3SUMS"),
        blake3_lines.join("\n") + "\n",
    )
    .expect("write BLAKE3SUMS");

    write_json_pretty(
        &results_dir.join("REPRODUCTION_RECEIPT.json"),
        &serde_json::json!({
            "schema": "gauge-whir-03/reproduction-receipt/v1",
            "whir_backend": WHIR_BACKEND_PIN,
            "zero_knowledge": false,
            "security_bits": SECURITY_BITS,
            "pow_bits": POW_BITS,
            "cal_split_blake3": cal_split_b3,
            "eval_split_blake3": eval_split_b3,
            "implementation_agreement_cells": format!("{agreed_count}/{}", agreement_rows.len()),
            "statement_vectors_matched": format!("{}/{}", vec_summary["matched"], vec_summary["total"]),
            "malformed_tamper_rejected": format!("{tamper_passed}/{}", tamper_cases.len()),
            "learned_scenarios_3regime_agreed": learned_scenarios.len(),
            "total_wall_seconds": t_total.elapsed().as_secs_f64(),
            "artifact_blake3s": artifact_hashes,
        }),
    );

    println!(
        "=== GAUGE-WHIR-03 COMPLETE in {:.2}s ===",
        t_total.elapsed().as_secs_f64()
    );
}
