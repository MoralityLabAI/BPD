use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use ed25519_dalek::{SigningKey, VerifyingKey};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::learned::{
    compute_schur_dark_covariance, mat_inv_f64, mat_max_abs_diff, mat_mul, mat_t, mat_vec,
    symmetric_jacobi_eigh, symmetrize, MatF,
};
use crate::provenance::{
    blake3_domain_hex, q12_round, q16_ceil_u64, q16_floor_u64, quantize_mat_q12, quantize_mat_q16,
    sign_qualified_metric_ed25519, sign_query_receipt_ed25519,
    verify_signed_qualified_metric_ed25519, verify_signed_query_receipt_ed25519,
    AmortizedQueryStatement, CalibrationProvenanceSpec, MetricEstimatorKind, ProvenanceVerdict,
    QualificationMode, QualifiedMetricArtifact, QueryUncertaintyEnvelope,
    BEHAVIORAL_RELEVANCE_DISCLOSURE, DOMAIN_CAL_STATES, PROVENANCE_SCHEMA_VERSION,
};
use crate::whir_provenance::{
    prove_amortized_query_whir, verify_amortized_query_whir_independent,
    verify_calibration_provenance_whir_independent, PhaseACalibrationWhirReceipt,
    PhaseBQueryWhirReceipt,
};

// ── 17 Mandatory GAUGE-03 Statement-Contract Vectors (Exact Port of whir_02_vectors.py) ─

#[derive(Debug, Clone)]
pub struct StatementVectorCert {
    pub id: String,
    pub expected_verdict: String,
    pub schema_version: String,
    pub metric_source: String,
    pub readout_blind_attested: bool,
    pub calibration_split_blake3: String,
    pub eval_split_blake3: String,
    pub missing_calibration_metric_tensor: bool,
    pub incomplete_evidence: bool,
    pub tampered_commitment: bool,
    pub diagonal_consistency_ok: bool,
    pub g: MatF,
    pub sigma_1: MatF,
    pub sigma_2: MatF,
    pub e_factor: MatF,
    pub lam_factor: Vec<f64>,
    pub c_vis_1: Vec<f64>,
    pub c_vis_2: Vec<f64>,
    pub o_del_1: MatF,
    pub o_del_2: MatF,
    pub unsupported_leakage: f64,
    pub leakage_tol: f64,
    pub cal_ci_radius: f64,
    pub reg_bias: f64,
    pub nonlinear_rem_over_rho: f64,
    pub obs_threshold: f64,
    pub decision_margin: f64,
    pub readout_err_total: f64,
    pub singular_pencil_nonidentifiable: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VectorCheckResult {
    pub id: String,
    pub expected: String,
    pub actual: String,
    pub matched: bool,
    pub whir_phase_b_proved: bool,
    pub whir_phase_b_verified: Option<bool>,
    pub whir_accept_forge_blocked: Option<bool>,
    pub whir_proof_bytes: Option<usize>,
}

/// Evaluate one statement-contract vector using the exact GAUGE-03 verdict semantics.
pub fn evaluate_statement_vector(cert: &StatementVectorCert) -> String {
    if cert.incomplete_evidence
        || cert.schema_version != "gauge-whir-02/statement-contract/v1"
        || cert.metric_source.is_empty()
    {
        return "REJECT_INCOMPLETE_EVIDENCE".to_string();
    }
    if cert.tampered_commitment {
        return "REJECT_COMMITMENT_MISMATCH".to_string();
    }
    if cert.missing_calibration_metric_tensor {
        return "UNKNOWN_MISSING_CALIBRATION_METRIC_TENSOR".to_string();
    }
    match cert.metric_source.as_str() {
        "CIRCULAR_READOUT_OR_GRAMIAN_DERIVED" => return "REJECT_CIRCULAR_METRIC".to_string(),
        "AD_HOC_EUCLIDEAN_RIDGE" => return "REJECT_AD_HOC_EUCLIDEAN_RIDGE".to_string(),
        "MOORE_PENROSE_PSEUDOINVERSE" => return "REJECT_MOORE_PENROSE_PSEUDOINVERSE".to_string(),
        "EVAL_SPLIT_LEAKED_COVARIANCE" => {
            return "REJECT_READOUT_LEAKED_CALIBRATION".to_string();
        }
        "TASK_COVARIANCE_CONTRAVARIANT"
        | "REACHABILITY_CONTRAVARIANT"
        | "COVARIANT_BLEND_SIGMA_CTRL"
        | "INPUT_ANCHORED" => {}
        _ => return "REJECT_INCOMPLETE_EVIDENCE".to_string(),
    }
    if !cert.readout_blind_attested
        || cert.calibration_split_blake3.is_empty()
        || cert.eval_split_blake3.is_empty()
        || cert.calibration_split_blake3 == cert.eval_split_blake3
    {
        return "REJECT_READOUT_LEAKED_CALIBRATION".to_string();
    }
    if !cert.diagonal_consistency_ok {
        return "REJECT_DIAGONAL_CONSISTENCY".to_string();
    }
    // Check PSD factor eigenvalues
    if cert.lam_factor.iter().any(|&l| l < -1e-12) {
        return "REJECT_INDEFINITE_METRIC".to_string();
    }
    // Check contravariant metric transport G Sigma_1 G^T == Sigma_2
    let transported = mat_mul(&cert.g, &mat_mul(&cert.sigma_1, &mat_t(&cert.g)));
    if mat_max_abs_diff(&transported, &cert.sigma_2) > 1e-6 {
        return "REJECT_INCONSISTENT_METRIC_TRANSPORT".to_string();
    }
    // Check singular pencil / degenerate metric unbounded observable gain
    let (eigs_s, vecs_s) = symmetric_jacobi_eigh(&cert.sigma_1);
    let d = cert.sigma_1.len();
    let max_eig = eigs_s.first().copied().unwrap_or(0.0).max(1e-12);
    for k in 0..d {
        if eigs_s[k] <= 1e-10 * max_eig {
            let v_null: Vec<f64> = (0..d).map(|i| vecs_s[i][k]).collect();
            let ov = mat_vec(&cert.o_del_1, &v_null);
            let ov_norm_sq: f64 = ov.iter().map(|x| x * x).sum();
            let cv = cert
                .c_vis_1
                .iter()
                .zip(v_null.iter())
                .map(|(a, b)| a * b)
                .sum::<f64>();
            if ov_norm_sq > 1e-8 && cv.abs() < 1e-8 && !cert.singular_pencil_nonidentifiable {
                // Zero metric direction with nonzero dark observable gain (when not intentionally restricted to supported quotient!)
                let e_norm_sq: f64 = (0..cert.lam_factor.len())
                    .map(|j| {
                        let dot: f64 = (0..d).map(|i| cert.e_factor[i][j] * v_null[i]).sum();
                        dot * dot
                    })
                    .sum();
                if e_norm_sq < 1e-10 && cert.unsupported_leakage == 0.0 && cert.obs_threshold > 1e5 {
                    return "REJECT_DEGENERATE_METRIC_UNBOUNDED".to_string();
                }
            }
        }
    }
    // Explicit unbounded zero-metric gain check: Sigma_1 == 0 while O_1 != 0
    if eigs_s.first().copied().unwrap_or(0.0) <= 1e-12 {
        let o_norm_sq: f64 = cert
            .o_del_1
            .iter()
            .flat_map(|r| r.iter())
            .map(|x| x * x)
            .sum();
        if o_norm_sq > 1e-10 {
            return "REJECT_DEGENERATE_METRIC_UNBOUNDED".to_string();
        }
    }
    if cert.singular_pencil_nonidentifiable {
        return "UNKNOWN_NON_IDENTIFIABLE_SUBSPACE".to_string();
    }
    if cert.unsupported_leakage > cert.leakage_tol {
        return "UNKNOWN_UNSUPPORTED_SUBSPACE".to_string();
    }
    let schur = compute_schur_dark_covariance(&cert.sigma_1, &cert.c_vis_1);
    if schur.degenerate_visible {
        return "UNKNOWN_NON_IDENTIFIABLE_SUBSPACE".to_string();
    }
    let s_out = symmetrize(&mat_mul(
        &cert.o_del_1,
        &mat_mul(&schur.sigma_dark, &mat_t(&cert.o_del_1)),
    ));
    let (eigs_out, _) = symmetric_jacobi_eigh(&s_out);
    let lam_top = eigs_out.first().copied().unwrap_or(0.0).max(0.0);
    let lam_lo = (lam_top - cert.cal_ci_radius - cert.reg_bias).max(0.0);
    if lam_lo.sqrt() - cert.nonlinear_rem_over_rho <= cert.obs_threshold {
        return "UNKNOWN_CALIBRATION_OR_ENCLOSURE_AMBIGUOUS".to_string();
    }
    if cert.decision_margin <= cert.readout_err_total {
        return "UNKNOWN_MARGIN_UNRESOLVED".to_string();
    }
    "ACCEPT_GAUGE_WHIR_02_INTRINSIC".to_string()
}

fn base_positive_vector(id: &str, source: &str, rank1_shear: bool) -> StatementVectorCert {
    // 3D dyadic non-orthogonal gauge G with exact inverse
    let g = vec![
        vec![2.0, 0.5, 0.0],
        vec![0.0, 0.5, -0.5],
        vec![0.0, 0.0, 1.0],
    ];
    let g_inv = mat_inv_f64(&g).expect("invertible");
    let (sigma_1, e_factor, lam_factor) = if rank1_shear {
        // Rank-2 supported subspace in R^3 (1 visible + 1 dark direction, 1 null direction!)
        let e = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![0.0, 0.0]];
        let lam = vec![4.0, 2.0];
        let s1 = vec![
            vec![4.0, 0.0, 0.0],
            vec![0.0, 2.0, 0.0],
            vec![0.0, 0.0, 0.0],
        ];
        (s1, e, lam)
    } else {
        // Full-rank covariant blend in R^3
        let e = vec![
            vec![1.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0],
            vec![0.0, 0.0, 1.0],
        ];
        let lam = vec![4.0, 2.0, 1.0];
        let s1 = vec![
            vec![4.0, 0.0, 0.0],
            vec![0.0, 2.0, 0.0],
            vec![0.0, 0.0, 1.0],
        ];
        (s1, e, lam)
    };
    let sigma_2 = mat_mul(&g, &mat_mul(&sigma_1, &mat_t(&g)));
    let c_vis_1 = vec![1.0, 0.0, 0.0];
    let c_vis_2 = mat_vec(&mat_t(&g_inv), &c_vis_1);
    let o_del_1 = vec![vec![0.0, 1.5, 0.0], vec![0.25, 0.5, 0.0]];
    let o_del_2 = mat_mul(&o_del_1, &g_inv);

    StatementVectorCert {
        id: id.to_string(),
        expected_verdict: "ACCEPT_GAUGE_WHIR_02_INTRINSIC".to_string(),
        schema_version: "gauge-whir-02/statement-contract/v1".to_string(),
        metric_source: source.to_string(),
        readout_blind_attested: true,
        calibration_split_blake3: "1111111111111111111111111111111111111111111111111111111111111111".to_string(),
        eval_split_blake3: "2222222222222222222222222222222222222222222222222222222222222222".to_string(),
        missing_calibration_metric_tensor: false,
        incomplete_evidence: false,
        tampered_commitment: false,
        diagonal_consistency_ok: true,
        g,
        sigma_1,
        sigma_2,
        e_factor,
        lam_factor,
        c_vis_1,
        c_vis_2,
        o_del_1,
        o_del_2,
        unsupported_leakage: 0.01,
        leakage_tol: 0.15,
        cal_ci_radius: 0.15,
        reg_bias: if rank1_shear { 0.0 } else { 0.05 },
        nonlinear_rem_over_rho: 0.10,
        obs_threshold: 0.50,
        decision_margin: 1.25,
        readout_err_total: 0.10,
        singular_pencil_nonidentifiable: false,
    }
}

pub fn build_all_17_statement_vectors() -> Vec<StatementVectorCert> {
    let mut vs = Vec::with_capacity(17);

    // 2 positives
    vs.push(base_positive_vector(
        "pos_supported_subspace_rank1_shear",
        "TASK_COVARIANCE_CONTRAVARIANT",
        true,
    ));
    vs.push(base_positive_vector(
        "pos_covariant_blend_full_rank",
        "COVARIANT_BLEND_SIGMA_CTRL",
        false,
    ));

    // 10 mandatory negatives
    let mut v = base_positive_vector(
        "neg_circular_metric_from_gramian",
        "CIRCULAR_READOUT_OR_GRAMIAN_DERIVED",
        false,
    );
    v.expected_verdict = "REJECT_CIRCULAR_METRIC".to_string();
    vs.push(v);

    let mut v = base_positive_vector(
        "neg_ad_hoc_euclidean_ridge",
        "AD_HOC_EUCLIDEAN_RIDGE",
        false,
    );
    v.expected_verdict = "REJECT_AD_HOC_EUCLIDEAN_RIDGE".to_string();
    vs.push(v);

    let mut v = base_positive_vector(
        "neg_fc5_moore_penrose_pseudoinverse",
        "MOORE_PENROSE_PSEUDOINVERSE",
        true,
    );
    v.expected_verdict = "REJECT_MOORE_PENROSE_PSEUDOINVERSE".to_string();
    vs.push(v);

    let mut v = base_positive_vector(
        "neg_readout_leaked_calibration_split",
        "TASK_COVARIANCE_CONTRAVARIANT",
        false,
    );
    v.eval_split_blake3 = v.calibration_split_blake3.clone();
    v.expected_verdict = "REJECT_READOUT_LEAKED_CALIBRATION".to_string();
    vs.push(v);

    let mut v = base_positive_vector(
        "neg_inconsistent_metric_transport",
        "TASK_COVARIANCE_CONTRAVARIANT",
        false,
    );
    v.sigma_2[0][0] += 1.25;
    v.expected_verdict = "REJECT_INCONSISTENT_METRIC_TRANSPORT".to_string();
    vs.push(v);

    let mut v = base_positive_vector(
        "neg_degenerate_metric_unbounded",
        "TASK_COVARIANCE_CONTRAVARIANT",
        false,
    );
    v.sigma_1 = vec![vec![0.0; 3]; 3];
    v.sigma_2 = vec![vec![0.0; 3]; 3];
    v.lam_factor = vec![0.0];
    v.expected_verdict = "REJECT_DEGENERATE_METRIC_UNBOUNDED".to_string();
    vs.push(v);

    let mut v = base_positive_vector(
        "neg_inconsistent_visit_gauge",
        "TASK_COVARIANCE_CONTRAVARIANT",
        false,
    );
    v.diagonal_consistency_ok = false;
    v.expected_verdict = "REJECT_DIAGONAL_CONSISTENCY".to_string();
    vs.push(v);

    let mut v = base_positive_vector(
        "neg_tampered_commitment",
        "TASK_COVARIANCE_CONTRAVARIANT",
        false,
    );
    v.tampered_commitment = true;
    v.expected_verdict = "REJECT_COMMITMENT_MISMATCH".to_string();
    vs.push(v);

    let mut v = base_positive_vector(
        "neg_incomplete_evidence",
        "TASK_COVARIANCE_CONTRAVARIANT",
        false,
    );
    v.incomplete_evidence = true;
    v.expected_verdict = "REJECT_INCOMPLETE_EVIDENCE".to_string();
    vs.push(v);

    let mut v = base_positive_vector(
        "neg_indefinite_metric_factor",
        "TASK_COVARIANCE_CONTRAVARIANT",
        false,
    );
    v.lam_factor = vec![4.0, -0.5, 1.0];
    v.expected_verdict = "REJECT_INDEFINITE_METRIC".to_string();
    vs.push(v);

    // 5 mandatory UNKNOWNs
    let mut v = base_positive_vector(
        "unknown_singular_pencil_nonidentifiable",
        "TASK_COVARIANCE_CONTRAVARIANT",
        true,
    );
    v.singular_pencil_nonidentifiable = true;
    v.expected_verdict = "UNKNOWN_NON_IDENTIFIABLE_SUBSPACE".to_string();
    vs.push(v);

    let mut v = base_positive_vector(
        "unknown_shifted_horizon_unsupported_subspace",
        "TASK_COVARIANCE_CONTRAVARIANT",
        true,
    );
    v.unsupported_leakage = 0.42;
    v.expected_verdict = "UNKNOWN_UNSUPPORTED_SUBSPACE".to_string();
    vs.push(v);

    let mut v = base_positive_vector(
        "unknown_calibration_or_enclosure_ambiguous",
        "TASK_COVARIANCE_CONTRAVARIANT",
        false,
    );
    v.nonlinear_rem_over_rho = 2.50;
    v.expected_verdict = "UNKNOWN_CALIBRATION_OR_ENCLOSURE_AMBIGUOUS".to_string();
    vs.push(v);

    let mut v = base_positive_vector(
        "unknown_margin_unresolved",
        "TASK_COVARIANCE_CONTRAVARIANT",
        false,
    );
    v.decision_margin = 0.08;
    v.readout_err_total = 0.25;
    v.expected_verdict = "UNKNOWN_MARGIN_UNRESOLVED".to_string();
    vs.push(v);

    let mut v = base_positive_vector(
        "unknown_missing_calibration_metric_tensor",
        "TASK_COVARIANCE_CONTRAVARIANT",
        false,
    );
    v.missing_calibration_metric_tensor = true;
    v.expected_verdict = "UNKNOWN_MISSING_CALIBRATION_METRIC_TENSOR".to_string();
    vs.push(v);

    vs
}

fn vector_to_whir_metric_and_query(
    cert: &StatementVectorCert,
    claimed_verdict_enum: u8,
) -> (QualifiedMetricArtifact, AmortizedQueryStatement, Vec<Vec<i64>>, Vec<Vec<i64>>) {
    let d = cert.sigma_1.len();
    let est = MetricEstimatorKind::from_str_name(&cert.metric_source)
        .unwrap_or(MetricEstimatorKind::TASK_COVARIANCE_CONTRAVARIANT);
    let g_q12 = quantize_mat_q12(&cert.g);
    let g_inv = mat_inv_f64(&cert.g).expect("invertible");
    let g_inv_q12 = quantize_mat_q12(&g_inv);
    let s1_q16 = quantize_mat_q16(&cert.sigma_1);
    let s2_q16 = quantize_mat_q16(&cert.sigma_2);
    let dummy_cal_states = vec![vec![0i64; d]; 8];
    let prov = CalibrationProvenanceSpec {
        schema_version: PROVENANCE_SCHEMA_VERSION.to_string(),
        model_id: format!("vector::{}", cert.id),
        arch: "synthetic_contract_vector".to_string(),
        checkpoint_blake3: blake3::hash(cert.id.as_bytes()).to_hex().to_string(),
        calibration_split_blake3: cert.calibration_split_blake3.clone(),
        eval_split_blake3: cert.eval_split_blake3.clone(),
        visit_index: 1,
        n_cal_roots: 8,
        readout_blind_attested: cert.readout_blind_attested,
        estimator: est,
        regularization_alpha_q16: q16_ceil_u64(cert.reg_bias),
        rel_support_tol_q16: 7,
        n_boot: 200,
        boot_seed: 1,
        ci_alpha_q16: q16_ceil_u64(0.05),
        uncertainty_assumptions: "contract vector".to_string(),
    };
    let metric = QualifiedMetricArtifact {
        provenance: prov,
        state_dim: d,
        numerical_rank: cert.lam_factor.len(),
        supported_rank: cert.lam_factor.len(),
        cond_full_q16: if cert.lam_factor.len() < d {
            u64::MAX / 4
        } else {
            q16_ceil_u64(4.0)
        },
        cond_supp_q16: q16_ceil_u64(4.0),
        sigma_1_q16: s1_q16.clone(),
        sigma_2_q16: s2_q16.clone(),
        sigma_supp_1_q16: s1_q16,
        sigma_supp_2_q16: s2_q16,
        c_reach_1_q16: None,
        c_reach_2_q16: None,
        supp_recon_tol_q24: 4096,
        transport_tol_q28: 4096,
        calibration_states_q12_blake3: blake3_domain_hex(DOMAIN_CAL_STATES, &dummy_cal_states),
        behavioral_relevance_disclosure: BEHAVIORAL_RELEVANCE_DISCLOSURE.to_string(),
    };
    let query = AmortizedQueryStatement {
        schema_version: PROVENANCE_SCHEMA_VERSION.to_string(),
        query_id: format!("vec_q::{}", cert.id),
        qualified_metric_blake3: metric.blake3_hex(),
        mode: QualificationMode::ExactSupportedSubspace,
        state_dim: d,
        out_dim: cert.o_del_1.len(),
        c_vis_1_q12: cert.c_vis_1.iter().map(|&x| q12_round(x)).collect(),
        c_vis_2_q12: cert.c_vis_2.iter().map(|&x| q12_round(x)).collect(),
        o_del_1_q12: quantize_mat_q12(&cert.o_del_1),
        o_del_2_q12: quantize_mat_q12(&cert.o_del_2),
        uncertainty: QueryUncertaintyEnvelope {
            cal_ci_radius_q16: q16_ceil_u64(cert.cal_ci_radius),
            reg_bias_q16: q16_ceil_u64(cert.reg_bias),
            nonlinear_rem_over_rho_q16: q16_ceil_u64(cert.nonlinear_rem_over_rho),
            unsupported_leakage_q16: q16_ceil_u64(cert.unsupported_leakage),
            leakage_tol_q16: q16_floor_u64(cert.leakage_tol),
            obs_threshold_q16: q16_ceil_u64(cert.obs_threshold),
            decision_margin_q16: q16_floor_u64(cert.decision_margin),
            readout_err_total_q16: q16_ceil_u64(cert.readout_err_total),
            cond_strict_max_q16: q16_floor_u64(10_000.0),
        },
        claimed_verdict_enum,
        behavioral_relevance_disclosure: BEHAVIORAL_RELEVANCE_DISCLOSURE.to_string(),
    };
    (metric, query, g_q12, g_inv_q12)
}

/// Run all 17 statement-contract vectors, verify 17/17 exact match against the frozen
/// `fixtures/whir_02_vectors_results.json`, AND execute real `p3-whir` Phase B proofs
/// (plus `ACCEPT` forgery blocking on eligible `UNKNOWN` vectors).
pub fn run_17_statement_vectors_audit(
    frozen_vectors_json_path: &Path,
    security_bits: usize,
    pow_bits: usize,
) -> Result<Vec<VectorCheckResult>, String> {
    let raw = fs::read_to_string(frozen_vectors_json_path)
        .map_err(|e| format!("read frozen vectors json: {e}"))?;
    let val: Value = serde_json::from_str(&raw).map_err(|e| format!("parse vectors json: {e}"))?;
    let frozen_map = val["vectors"]
        .as_object()
        .ok_or_else(|| "missing vectors object".to_string())?;

    let mut out = Vec::new();
    for cert in build_all_17_statement_vectors() {
        let actual = evaluate_statement_vector(&cert);
        let frozen_exp = frozen_map
            .get(&cert.id)
            .and_then(|v| v["expected"].as_str())
            .ok_or_else(|| format!("missing frozen expected verdict for {}", cert.id))?;
        let matched = actual == cert.expected_verdict && actual == frozen_exp;

        // Run real p3-whir Phase B proof on the 2 positive vectors and the 3 algebraic UNKNOWN vectors
        let mut whir_proved = false;
        let mut whir_verified = None;
        let mut forge_blocked = None;
        let mut proof_bytes = None;

        if cert.id.starts_with("pos_") {
            let (metric, query, g_q12, g_inv_q12) = vector_to_whir_metric_and_query(&cert, 1);
            let rec = prove_amortized_query_whir(
                &metric,
                &query,
                &g_q12,
                &g_inv_q12,
                security_bits,
                pow_bits,
            )?;
            let rep = verify_amortized_query_whir_independent(&metric, &rec);
            whir_proved = true;
            whir_verified = Some(rep.verdict == ProvenanceVerdict::ACCEPT_CERTIFIED_INTRINSIC);
            proof_bytes = Some(rec.proof_bytes_len);
        } else if matches!(
            cert.id.as_str(),
            "unknown_shifted_horizon_unsupported_subspace"
                | "unknown_calibration_or_enclosure_ambiguous"
                | "unknown_margin_unresolved"
        ) {
            // Prove UNKNOWN honestly (enum = 2)
            let (metric, query_u, g_q12, g_inv_q12) = vector_to_whir_metric_and_query(&cert, 2);
            let rec = prove_amortized_query_whir(
                &metric,
                &query_u,
                &g_q12,
                &g_inv_q12,
                security_bits,
                pow_bits,
            )?;
            let rep = verify_amortized_query_whir_independent(&metric, &rec);
            whir_proved = true;
            whir_verified = Some(rep.verdict.is_unknown() && rep.pillars.proof_valid == Some(true));
            proof_bytes = Some(rec.proof_bytes_len);

            // Attempt to forge ACCEPT (enum = 1) -> MUST fail closed!
            let (metric_f, query_f, _, _) = vector_to_whir_metric_and_query(&cert, 1);
            let forge_res = prove_amortized_query_whir(
                &metric_f,
                &query_f,
                &g_q12,
                &g_inv_q12,
                security_bits,
                pow_bits,
            );
            forge_blocked = Some(forge_res.is_err());
        }

        out.push(VectorCheckResult {
            id: cert.id,
            expected: frozen_exp.to_string(),
            actual,
            matched,
            whir_phase_b_proved: whir_proved,
            whir_phase_b_verified: whir_verified,
            whir_accept_forge_blocked: forge_blocked,
            whir_proof_bytes: proof_bytes,
        });
    }
    Ok(out)
}

// ── 10-Case Malformed & Tampered Receipt Rejection Audit (Regimes 2 & 3) ──

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MalformedAuditCase {
    pub case_id: String,
    pub regime: String,
    pub mutation: String,
    pub rejected_fail_closed: bool,
    pub verdict: String,
    pub detail: String,
}

fn flip_hex_byte(hex_str: &str, byte_offset: usize) -> String {
    let mut bytes = hex::decode(hex_str).expect("valid hex");
    let idx = byte_offset % bytes.len();
    bytes[idx] ^= 0x01;
    hex::encode(bytes)
}

pub fn run_malformed_and_tampered_receipt_audit(
    cal_states_q12: &[Vec<i64>],
    phase_a_good: &PhaseACalibrationWhirReceipt,
    phase_b_good: &PhaseBQueryWhirReceipt,
    other_metric: &QualifiedMetricArtifact,
    signing_key: &SigningKey,
) -> Vec<MalformedAuditCase> {
    let vk: VerifyingKey = signing_key.verifying_key();
    let mut cases = Vec::new();

    // 1. Phase A WHIR proof byte flip
    {
        let mut r = phase_a_good.clone();
        r.proof_bytes_hex = flip_hex_byte(&r.proof_bytes_hex, r.proof_bytes_len / 2);
        let rep = verify_calibration_provenance_whir_independent(cal_states_q12, &r);
        cases.push(MalformedAuditCase {
            case_id: "tamper_01_phase_a_proof_bitflip".to_string(),
            regime: "REGIME_3_WHIR_PHASE_A".to_string(),
            mutation: "Flip 1 bit in middle of Phase A p3-whir proof bytes".to_string(),
            rejected_fail_closed: rep.verdict.is_reject() && rep.pillars.proof_valid == Some(false),
            verdict: rep.verdict.as_str().to_string(),
            detail: rep.reasons.join("; "),
        });
    }

    // 2. Phase B WHIR proof byte flip
    {
        let mut r = phase_b_good.clone();
        r.proof_bytes_hex = flip_hex_byte(&r.proof_bytes_hex, r.proof_bytes_len / 3);
        let rep = verify_amortized_query_whir_independent(&phase_a_good.metric, &r);
        cases.push(MalformedAuditCase {
            case_id: "tamper_02_phase_b_proof_bitflip".to_string(),
            regime: "REGIME_3_WHIR_PHASE_B".to_string(),
            mutation: "Flip 1 bit in Phase B amortized query p3-whir proof bytes".to_string(),
            rejected_fail_closed: rep.verdict.is_reject() && rep.pillars.proof_valid == Some(false),
            verdict: rep.verdict.as_str().to_string(),
            detail: rep.reasons.join("; "),
        });
    }

    // 3. Truncated Phase B proof
    {
        let mut r = phase_b_good.clone();
        let mut bytes = hex::decode(&r.proof_bytes_hex).unwrap();
        bytes.truncate(bytes.len().saturating_sub(17));
        r.proof_bytes_len = bytes.len();
        r.proof_bytes_hex = hex::encode(bytes);
        let rep = verify_amortized_query_whir_independent(&phase_a_good.metric, &r);
        cases.push(MalformedAuditCase {
            case_id: "tamper_03_truncated_proof".to_string(),
            regime: "REGIME_3_WHIR_PHASE_B".to_string(),
            mutation: "Truncate 17 bytes from serialized WHIR proof (header updated)".to_string(),
            rejected_fail_closed: rep.verdict.is_reject(),
            verdict: rep.verdict.as_str().to_string(),
            detail: rep.reasons.join("; "),
        });
    }

    // 4. Trailing garbage byte appended to Phase A proof
    {
        let mut r = phase_a_good.clone();
        let mut bytes = hex::decode(&r.proof_bytes_hex).unwrap();
        bytes.push(0xAA);
        r.proof_bytes_len = bytes.len();
        r.proof_bytes_hex = hex::encode(bytes);
        let rep = verify_calibration_provenance_whir_independent(cal_states_q12, &r);
        cases.push(MalformedAuditCase {
            case_id: "tamper_04_trailing_garbage_byte".to_string(),
            regime: "REGIME_3_WHIR_PHASE_A".to_string(),
            mutation: "Append 1 trailing byte 0xAA to valid Phase A WHIR proof".to_string(),
            rejected_fail_closed: rep.verdict.is_reject(),
            verdict: rep.verdict.as_str().to_string(),
            detail: rep.reasons.join("; "),
        });
    }

    // 5. False zero_knowledge = true claim
    {
        let mut r = phase_a_good.clone();
        r.zero_knowledge = true;
        let rep = verify_calibration_provenance_whir_independent(cal_states_q12, &r);
        cases.push(MalformedAuditCase {
            case_id: "tamper_05_false_zero_knowledge_claim".to_string(),
            regime: "REGIME_3_WHIR_PHASE_A".to_string(),
            mutation: "Set zero_knowledge=true on non-ZK p3-whir receipt".to_string(),
            rejected_fail_closed: rep.verdict.is_reject(),
            verdict: rep.verdict.as_str().to_string(),
            detail: rep.reasons.join("; "),
        });
    }

    // 6. Cross-receipt splicing (Phase B query verified against DIFFERENT qualified metric)
    {
        let rep = verify_amortized_query_whir_independent(other_metric, phase_b_good);
        cases.push(MalformedAuditCase {
            case_id: "tamper_06_cross_receipt_splicing".to_string(),
            regime: "REGIME_3_WHIR_PHASE_B".to_string(),
            mutation: "Splice Phase B query onto different visit/model QualifiedMetricArtifact".to_string(),
            rejected_fail_closed: rep.verdict == ProvenanceVerdict::REJECT_COMMITMENT_MISMATCH,
            verdict: rep.verdict.as_str().to_string(),
            detail: rep.reasons.join("; "),
        });
    }

    // 7. Eval-split leakage (calibration_split_blake3 == eval_split_blake3)
    {
        let mut r = phase_a_good.clone();
        r.metric.provenance.eval_split_blake3 =
            r.metric.provenance.calibration_split_blake3.clone();
        r.qualified_metric_blake3 = r.metric.blake3_hex();
        let rep = verify_calibration_provenance_whir_independent(cal_states_q12, &r);
        cases.push(MalformedAuditCase {
            case_id: "tamper_07_eval_split_leakage".to_string(),
            regime: "REGIME_3_WHIR_PHASE_A".to_string(),
            mutation: "Set eval_split_blake3 == calibration_split_blake3 and recompute header digest".to_string(),
            rejected_fail_closed: rep.verdict.is_reject(),
            verdict: rep.verdict.as_str().to_string(),
            detail: rep.reasons.join("; "),
        });
    }

    // 8. readout_blind_attested = false on signed metric receipt
    {
        let mut m = phase_a_good.metric.clone();
        m.provenance.readout_blind_attested = false;
        let signed = sign_qualified_metric_ed25519(signing_key, &m);
        let rep = verify_signed_qualified_metric_ed25519(&vk, &signed);
        cases.push(MalformedAuditCase {
            case_id: "tamper_08_readout_blind_false_signed".to_string(),
            regime: "REGIME_2_ED25519".to_string(),
            mutation: "Valid Ed25519 signature over readout_blind_attested=false metric".to_string(),
            rejected_fail_closed: rep.verdict == ProvenanceVerdict::REJECT_READOUT_LEAKED_CALIBRATION
                && rep.signature_valid,
            verdict: rep.verdict.as_str().to_string(),
            detail: rep.reasons.join("; "),
        });
    }

    // 9. Prohibited estimator (AD_HOC_EUCLIDEAN_RIDGE) even with valid Ed25519 signature
    {
        let mut m = phase_a_good.metric.clone();
        m.provenance.estimator = MetricEstimatorKind::AD_HOC_EUCLIDEAN_RIDGE;
        let signed = sign_qualified_metric_ed25519(signing_key, &m);
        let rep = verify_signed_qualified_metric_ed25519(&vk, &signed);
        cases.push(MalformedAuditCase {
            case_id: "tamper_09_prohibited_ridge_signed".to_string(),
            regime: "REGIME_2_ED25519".to_string(),
            mutation: "Valid Ed25519 signature over prohibited AD_HOC_EUCLIDEAN_RIDGE estimator".to_string(),
            rejected_fail_closed: rep.verdict == ProvenanceVerdict::REJECT_AD_HOC_EUCLIDEAN_RIDGE
                && rep.signature_valid,
            verdict: rep.verdict.as_str().to_string(),
            detail: rep.reasons.join("; "),
        });
    }

    // 10. Ed25519 query receipt signature flip & lam_out_top tampering
    {
        let mut sq = sign_query_receipt_ed25519(
            signing_key,
            &phase_b_good.query,
            phase_b_good.lam_out_top_q16,
            true,
        );
        sq.lam_out_top_q16 = sq.lam_out_top_q16.saturating_add(65536);
        let rep = verify_signed_query_receipt_ed25519(&vk, &phase_a_good.metric, &sq);
        cases.push(MalformedAuditCase {
            case_id: "tamper_10_ed25519_query_payload_tamper".to_string(),
            regime: "REGIME_2_ED25519".to_string(),
            mutation: "Inflate lam_out_top_q16 by +1.0 on Ed25519-signed query receipt".to_string(),
            rejected_fail_closed: rep.verdict == ProvenanceVerdict::REJECT_SIGNATURE_INVALID
                && !rep.signature_valid,
            verdict: rep.verdict.as_str().to_string(),
            detail: rep.reasons.join("; "),
        });
    }

    cases
}

/// Summary helper for vector match counts.
pub fn summarize_vector_results(results: &[VectorCheckResult]) -> BTreeMap<String, usize> {
    let mut m = BTreeMap::new();
    m.insert("total".to_string(), results.len());
    m.insert(
        "matched".to_string(),
        results.iter().filter(|r| r.matched).count(),
    );
    m.insert(
        "whir_proved".to_string(),
        results.iter().filter(|r| r.whir_phase_b_proved).count(),
    );
    m.insert(
        "whir_verified".to_string(),
        results
            .iter()
            .filter(|r| r.whir_phase_b_verified == Some(true))
            .count(),
    );
    m.insert(
        "accept_forges_blocked".to_string(),
        results
            .iter()
            .filter(|r| r.whir_accept_forge_blocked == Some(true))
            .count(),
    );
    m
}
