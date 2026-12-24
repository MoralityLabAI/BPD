use std::fs;
use std::path::Path;
use std::time::Instant;

use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use p3_field::PrimeCharacteristicRing;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::whir_core::{
    add_bit_range, bit_width, blake3_domain_hex, fill_bit_ranges, i128_to_f, i64_to_f,
    next_pow2_min, prove_generic_whir_logup, verify_generic_whir_logup, BaseF, GenericSystem,
    LogUpEntry, SparseGate,
};

pub const CONTRACT_SCHEMA_V4: &str = "gauge-whir-04/projected-mature-contract/v1";
pub const DOMAIN_PROJECTED_METRIC: &str = "GAUGE-WHIR-04/PROJECTED-METRIC/V1";
pub const DOMAIN_BATCH_QUERY: &str = "GAUGE-WHIR-04/BATCHED-QUERY/V1";
pub const DOMAIN_ED25519_BATCH: &str = "GAUGE-WHIR-04/ED25519-BATCH/V1";
pub const WHIR_PROJ_PHASE_A_TAG: &[u8] = b"GAUGE-WHIR-04/PROJ-PHASE-A/V1";
pub const WHIR_BATCH_PHASE_B_TAG: &[u8] = b"GAUGE-WHIR-04/BATCH-PHASE-B/V1";

pub const Q12: i64 = 1i64 << 12; // 4096
pub const Q16: i64 = 1i64 << 16; // 65536

pub fn q12(v: f64) -> i64 {
    (v * Q12 as f64).round() as i64
}

pub fn q16_u64_floor(v: f64) -> u64 {
    if !v.is_finite() || v <= 0.0 {
        0
    } else {
        (v * Q16 as f64).floor().min((1u64 << 28) as f64) as u64
    }
}

pub fn q16_u64_ceil(v: f64) -> u64 {
    if !v.is_finite() || v <= 0.0 {
        0
    } else {
        (v * Q16 as f64).ceil().min((1u64 << 28) as f64) as u64
    }
}

// ── 18 Frozen GAUGE-04 Contract Vectors + 1 Mandatory Disjointness-Gap Vector ─

#[derive(Debug, Clone)]
pub struct Gauge04ContractVector {
    pub id: String,
    pub expected: String,
    pub schema_version: String,
    pub zero_knowledge: bool,
    pub tampered_commitment: bool,
    pub steering_or_weight_edits_applied: bool,
    pub native_schedule_preserved: bool,
    pub cal_split_blake3: String,
    pub eval_split_blake3: String,
    pub disjointness_cert_present: bool,
    pub readout_blind_attested: bool,
    pub metric_source_enum: String,
    pub v00: f64,
    pub v01: f64,
    pub v11: f64,
    pub schur_dark_tilde: f64,
    pub sigma_z_supp: [[f64; 2]; 2],
    pub rho: f64,
    pub rho_star_ceiling: f64,
    pub cross_loop_sign_agree: bool,
    pub traj_maha: f64,
    pub traj_maha_cal_envelope: f64,
    pub margin_intr: f64,
    pub cal_ci_margin: f64,
    pub nl_rem_margin: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VectorAuditRow {
    pub id: String,
    pub expected: String,
    pub actual: String,
    pub matched: bool,
}

pub fn evaluate_gauge04_contract_vector(v: &Gauge04ContractVector, require_disjoint_cert: bool) -> String {
    if v.schema_version != "gauge-whir-03/measurement-contract/v1" {
        return "REJECT_INCOMPLETE_EVIDENCE".to_string();
    }
    if v.zero_knowledge {
        return "REJECT_ZERO_KNOWLEDGE_MISCLAIMED".to_string();
    }
    if v.tampered_commitment {
        return "REJECT_COMMITMENT_MISMATCH".to_string();
    }
    if v.steering_or_weight_edits_applied {
        return "REJECT_STEERING_OR_WEIGHT_EDIT".to_string();
    }
    if !v.native_schedule_preserved {
        return "REJECT_NON_NATIVE_SCHEDULE".to_string();
    }
    if v.cal_split_blake3 == v.eval_split_blake3 {
        return "REJECT_SPLIT_LEAKAGE".to_string();
    }
    if require_disjoint_cert && !v.disjointness_cert_present {
        return "REJECT_MISSING_DISJOINTNESS_EVIDENCE".to_string();
    }
    if !v.readout_blind_attested {
        return "REJECT_READOUT_LEAKED_CALIBRATION".to_string();
    }
    match v.metric_source_enum.as_str() {
        "AD_HOC_EUCLIDEAN_RIDGE" => return "REJECT_AD_HOC_EUCLIDEAN_RIDGE".to_string(),
        "MOORE_PENROSE_PSEUDOINVERSE" => return "REJECT_MOORE_PENROSE_PSEUDOINVERSE".to_string(),
        "EUCLIDEAN_EIGENVALUE_SUPPORT_CUTOFF" => {
            return "REJECT_EUCLIDEAN_SUPPORT_CUTOFF".to_string();
        }
        "CIRCULAR_LABEL_OR_EVAL_DERIVED_METRIC" => return "REJECT_CIRCULAR_METRIC".to_string(),
        "READOUT_BLIND_CONTRAVARIANT_PROJECTION"
        | "READOUT_BLIND_SCHUR_CROSS_LOOP"
        | "READOUT_BLIND_TRAJECTORY_SUPPORTED_LDLT" => {}
        _ => return "REJECT_INCOMPLETE_EVIDENCE".to_string(),
    }
    if v.v00 <= 0.0
        || (v.schur_dark_tilde - (v.v00 * v.v11 - v.v01 * v.v01)).abs() > 1e-8
        || v.schur_dark_tilde < -1e-9
    {
        return "REJECT_SCHUR_IDENTITY_VIOLATED".to_string();
    }
    // 2x2 Sylvester SPD check on Sigma_Z_supp
    let a = v.sigma_z_supp[0][0];
    let b = 0.5 * (v.sigma_z_supp[0][1] + v.sigma_z_supp[1][0]);
    let c = v.sigma_z_supp[1][1];
    if a <= 0.0 || (a * c - b * b) <= 0.0 {
        return "REJECT_INDEFINITE_TRAJECTORY_COV".to_string();
    }
    if v.rho >= v.rho_star_ceiling {
        return "UNKNOWN_ENCLOSURE_EXCEEDS_RADIUS_CEILING".to_string();
    }
    if !v.cross_loop_sign_agree {
        return "UNKNOWN_CROSS_LOOP_DISAGREEMENT".to_string();
    }
    if v.traj_maha > v.traj_maha_cal_envelope {
        return "UNKNOWN_TRAJECTORY_OUT_OF_SUPPORT".to_string();
    }
    if v.margin_intr - v.cal_ci_margin - v.nl_rem_margin <= 0.0 {
        return "UNKNOWN_CALIBRATION_CI_STRADDLES_MARGIN".to_string();
    }
    "ACCEPT_GAUGE_WHIR_03_CONTRACT".to_string()
}

fn base_valid_v04() -> Gauge04ContractVector {
    Gauge04ContractVector {
        id: "pos_schur_cross_loop_valid".to_string(),
        expected: "ACCEPT_GAUGE_WHIR_03_CONTRACT".to_string(),
        schema_version: "gauge-whir-03/measurement-contract/v1".to_string(),
        zero_knowledge: false,
        tampered_commitment: false,
        steering_or_weight_edits_applied: false,
        native_schedule_preserved: true,
        cal_split_blake3: "9cc7648d436830bca4846c12563c249b853def2341742986fa40c7a4c9cae422".to_string(),
        eval_split_blake3: "11e2d1431bfe1136abc473b4cbce54962cbbd806e4041523cf2b1cc0e6ce99b3".to_string(),
        disjointness_cert_present: true,
        readout_blind_attested: true,
        metric_source_enum: "READOUT_BLIND_SCHUR_CROSS_LOOP".to_string(),
        v00: 4.0,
        v01: 2.0,
        v11: 5.0,
        schur_dark_tilde: 16.0,
        sigma_z_supp: [[2.0, 0.4], [0.4, 1.5]],
        rho: 0.001,
        rho_star_ceiling: 0.02,
        cross_loop_sign_agree: true,
        traj_maha: 2.1,
        traj_maha_cal_envelope: 4.5,
        margin_intr: 1.8,
        cal_ci_margin: 0.3,
        nl_rem_margin: 0.2,
    }
}

pub fn run_18_plus_1_gauge04_vectors(
    frozen_vectors_json: &Path,
) -> Result<Vec<VectorAuditRow>, String> {
    let raw = fs::read_to_string(frozen_vectors_json)
        .map_err(|e| format!("read whir_03_vectors_results.json: {e}"))?;
    let val: Value = serde_json::from_str(&raw).map_err(|e| format!("parse vectors: {e}"))?;
    let frozen_map = val["vectors"].as_object().ok_or("missing vectors map")?;

    let mut cases = Vec::new();
    cases.push(base_valid_v04());
    let mut c = base_valid_v04();
    c.id = "pos_trajectory_ldlt_valid".to_string();
    c.metric_source_enum = "READOUT_BLIND_TRAJECTORY_SUPPORTED_LDLT".to_string();
    cases.push(c);

    let mut add_case = |id: &str, exp: &str, f: fn(&mut Gauge04ContractVector)| {
        let mut x = base_valid_v04();
        x.id = id.to_string();
        x.expected = exp.to_string();
        f(&mut x);
        cases.push(x);
    };

    add_case("neg_steering_or_weight_edit_detected", "REJECT_STEERING_OR_WEIGHT_EDIT", |x| {
        x.steering_or_weight_edits_applied = true;
    });
    add_case("neg_non_native_loop_schedule", "REJECT_NON_NATIVE_SCHEDULE", |x| {
        x.native_schedule_preserved = false;
    });
    add_case("neg_cal_eval_split_leakage", "REJECT_SPLIT_LEAKAGE", |x| {
        x.eval_split_blake3 = x.cal_split_blake3.clone();
    });
    add_case("neg_readout_label_leaked_calibration", "REJECT_READOUT_LEAKED_CALIBRATION", |x| {
        x.readout_blind_attested = false;
    });
    add_case("neg_ad_hoc_euclidean_ridge", "REJECT_AD_HOC_EUCLIDEAN_RIDGE", |x| {
        x.metric_source_enum = "AD_HOC_EUCLIDEAN_RIDGE".to_string();
    });
    add_case("neg_fc5_moore_penrose_pseudoinverse", "REJECT_MOORE_PENROSE_PSEUDOINVERSE", |x| {
        x.metric_source_enum = "MOORE_PENROSE_PSEUDOINVERSE".to_string();
    });
    add_case("neg_fc7_euclidean_support_cutoff", "REJECT_EUCLIDEAN_SUPPORT_CUTOFF", |x| {
        x.metric_source_enum = "EUCLIDEAN_EIGENVALUE_SUPPORT_CUTOFF".to_string();
    });
    add_case("neg_circular_metric_provenance", "REJECT_CIRCULAR_METRIC", |x| {
        x.metric_source_enum = "CIRCULAR_LABEL_OR_EVAL_DERIVED_METRIC".to_string();
    });
    add_case("neg_tampered_statement_blake3", "REJECT_COMMITMENT_MISMATCH", |x| {
        x.tampered_commitment = true;
    });
    add_case("neg_schur_identity_violated", "REJECT_SCHUR_IDENTITY_VIOLATED", |x| {
        x.schur_dark_tilde = 99.0;
    });
    add_case("neg_indefinite_trajectory_cov", "REJECT_INDEFINITE_TRAJECTORY_COV", |x| {
        x.sigma_z_supp = [[1.0, 0.0], [0.0, -0.2]];
    });
    add_case("neg_zero_knowledge_misclaimed", "REJECT_ZERO_KNOWLEDGE_MISCLAIMED", |x| {
        x.zero_knowledge = true;
    });
    add_case("unknown_enclosure_exceeds_radius_ceiling", "UNKNOWN_ENCLOSURE_EXCEEDS_RADIUS_CEILING", |x| {
        x.rho = 0.05;
    });
    add_case("unknown_cross_loop_disagreement", "UNKNOWN_CROSS_LOOP_DISAGREEMENT", |x| {
        x.cross_loop_sign_agree = false;
    });
    add_case("unknown_trajectory_out_of_calibration_support", "UNKNOWN_TRAJECTORY_OUT_OF_SUPPORT", |x| {
        x.traj_maha = 6.2;
    });
    add_case("unknown_calibration_ci_straddles_margin", "UNKNOWN_CALIBRATION_CI_STRADDLES_MARGIN", |x| {
        x.margin_intr = 0.4;
    });

    let mut rows = Vec::new();
    for c in &cases {
        let frozen_exp = frozen_map
            .get(&c.id)
            .and_then(|v| v["expected"].as_str())
            .ok_or_else(|| format!("missing frozen vector {}", c.id))?;
        let actual = evaluate_gauge04_contract_vector(c, true);
        rows.push(VectorAuditRow {
            id: c.id.clone(),
            expected: frozen_exp.to_string(),
            actual: actual.clone(),
            matched: actual == frozen_exp && actual == c.expected,
        });
    }

    // Add 19th mandatory GAUGE-WHIR-04 vector: unequal hashes WITHOUT disjointness cert -> REJECT!
    let mut no_disj = base_valid_v04();
    no_disj.id = "neg_hashes_only_missing_disjointness_cert".to_string();
    no_disj.disjointness_cert_present = false;
    let actual_19 = evaluate_gauge04_contract_vector(&no_disj, true);
    rows.push(VectorAuditRow {
        id: no_disj.id,
        expected: "REJECT_MISSING_DISJOINTNESS_EVIDENCE".to_string(),
        actual: actual_19.clone(),
        matched: actual_19 == "REJECT_MISSING_DISJOINTNESS_EVIDENCE",
    });

    Ok(rows)
}

// ── Projected Mature-Model Phase A (N_cal samples, Schur, 6x6 LDL^T) ─────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProjectedMatureMetricArtifact {
    pub schema_version: String,
    pub checkpoint_id: String,
    pub config_sha256: String,
    pub native_schedule_preserved: bool,
    pub steering_or_weight_edits_applied: bool,
    pub readout_blind_attested: bool,
    pub metric_source_id: u8, // 1, 2, or 3
    pub cal_sorted_root: String,
    pub eval_sorted_root: String,
    pub disjointness_cert_blake3: String,
    pub n_cal: usize,
    pub k_supp: usize,
    // Sample moments in Q16 derived from committed (y0_q12, y1_q12)
    pub v00_q16: u64,
    pub v01_q16: i64,
    pub v11_q16: u64,
    pub schur_dark_tilde_q32: u64,
    // k_supp x k_supp trajectory supported covariance in Q12 (symmetric)
    pub sigma_z_supp_q12: Vec<Vec<i64>>,
    pub ldlt_tol_q24: u64,
    pub cal_proj_blake3: String,
}

impl ProjectedMatureMetricArtifact {
    pub fn blake3_hex(&self) -> String {
        blake3_domain_hex(DOMAIN_PROJECTED_METRIC, self)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProjectedPhaseAReceipt {
    pub schema_version: String,
    pub zero_knowledge: bool,
    pub security_bits: usize,
    pub pow_bits: usize,
    pub metric: ProjectedMatureMetricArtifact,
    pub qualified_metric_blake3: String,
    pub r1cs_gates: usize,
    pub logup_lookups: usize,
    pub w1_padded_len: usize,
    pub proof_bytes_len: usize,
    pub proof_bytes_hex: String,
    pub prove_elapsed_us: u128,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProjectedPhaseACheckReport {
    pub verdict: String,
    pub valid: bool,
    pub proof_bytes_len: usize,
    pub verify_elapsed_us: u128,
    pub reasons: Vec<String>,
}

/// Synthesize a deterministic benign projected calibration fixture matching Nanbeige's
/// exact `N_cal`, `k_supp = 6`, and moment scale (ZERO new model runs!).
pub fn build_benign_projected_calibration_fixture(
    checkpoint_id: &str,
    config_sha256: &str,
    cal_sorted_root: &str,
    eval_sorted_root: &str,
    disjointness_cert_blake3: &str,
    n_cal: usize,
    target_v00: f64,
    target_v01: f64,
    target_v11: f64,
    top_6_eigs: &[f64],
) -> (ProjectedMatureMetricArtifact, Vec<(i64, i64)>, Vec<Vec<i64>>, Vec<u64>) {
    // Generate deterministic zero-mean samples (y0, y1) matching target variance/covariance scale
    let s0 = target_v00.max(1e-4).sqrt();
    let rho = (target_v01 / (target_v00 * target_v11).max(1e-8).sqrt()).clamp(-0.95, 0.95);
    let s1 = target_v11.max(1e-4).sqrt();
    let mut y_pairs_q12 = Vec::with_capacity(n_cal);
    for i in 0..n_cal {
        let th1 = 2.0 * std::f64::consts::PI * (i as f64 + 0.5) / (n_cal as f64);
        let th2 = 4.0 * std::f64::consts::PI * (i as f64 + 0.25) / (n_cal as f64);
        let z0 = std::f64::consts::SQRT_2 * th1.cos();
        let z1 = std::f64::consts::SQRT_2 * th2.sin();
        let y0 = s0 * z0;
        let y1 = s1 * (rho * z0 + (1.0 - rho * rho).sqrt() * z1);
        y_pairs_q12.push((q12(y0), q12(y1)));
    }

    // Exact sample covariance of the quantized Q12 pairs (cleared denominator K = N^2 * (N-1) * 256)
    let n_i = n_cal as i128;
    let sum0: i128 = y_pairs_q12.iter().map(|&(a, _)| a as i128).sum();
    let sum1: i128 = y_pairs_q12.iter().map(|&(_, b)| b as i128).sum();
    let mut acc00 = 0i128;
    let mut acc01 = 0i128;
    let mut acc11 = 0i128;
    for &(a, b) in &y_pairs_q12 {
        let d0 = n_i * (a as i128) - sum0;
        let d1 = n_i * (b as i128) - sum1;
        acc00 += d0 * d0;
        acc01 += d0 * d1;
        acc11 += d1 * d1;
    }
    let k_cov = n_i * n_i * (n_i - 1) * 256i128;
    let half_k = k_cov / 2;
    let v00_q16 = ((acc00 + half_k).div_euclid(k_cov)).max(1) as u64;
    let v01_q16 = (acc01 + half_k).div_euclid(k_cov) as i64;
    let v11_q16 = ((acc11 + half_k).div_euclid(k_cov)).max(1) as u64;
    let s_dark_raw = (v00_q16 as i128) * (v11_q16 as i128) - (v01_q16 as i128) * (v01_q16 as i128);
    let schur_dark_tilde_q32 = s_dark_raw.max(0) as u64;

    // 6x6 trajectory supported covariance Sigma_Z_supp = L * diag(D) * L^T (exact unit-lower L in Q12, D > 0 in Q12)
    let k_supp = top_6_eigs.len().min(6).max(2);
    let mut l_q12 = vec![vec![0i64; k_supp]; k_supp];
    for i in 0..k_supp {
        l_q12[i][i] = Q12;
        for j in 0..i {
            // Mild deterministic off-diagonal shear matching realistic supported mode coupling
            l_q12[i][j] = if (i + j) % 2 == 0 { 256 } else { -192 };
        }
    }
    // Scale eigenvalues cleanly to stay in Q12 positive range [1, 2^24)
    let d_q12: Vec<u64> = top_6_eigs
        .iter()
        .take(k_supp)
        .map(|&e| (e.clamp(0.05, 2048.0) * Q12 as f64).round() as u64)
        .collect();

    // Compute exact Sigma_Z_supp = round((L * diag(D) * L^T) / 2^24) in Q12
    let mut sigma_z_supp_q12 = vec![vec![0i64; k_supp]; k_supp];
    let mut u_q12 = vec![vec![0i128; k_supp]; k_supp];
    for i in 0..k_supp {
        for j in 0..k_supp {
            u_q12[i][j] =
                ((l_q12[i][j] as i128) * (d_q12[j] as i128) + (Q12 as i128 / 2) - 1).div_euclid(Q12 as i128);
        }
    }
    let mut max_ldlt_err = 0u64;
    for i in 0..k_supp {
        for j in 0..k_supp {
            let mut acc = 0i128;
            for r in 0..k_supp {
                acc += u_q12[i][r] * (l_q12[j][r] as i128);
            }
            let s_val = (acc + (Q12 as i128 / 2)).div_euclid(Q12 as i128) as i64;
            sigma_z_supp_q12[i][j] = s_val;
            let diff = (acc - (s_val as i128) * (Q12 as i128)).unsigned_abs() as u64;
            if diff > max_ldlt_err {
                max_ldlt_err = diff;
            }
        }
    }
    let ldlt_tol_q24 = (max_ldlt_err + 256).max(4096);
    let cal_proj_blake3 = blake3_domain_hex("GAUGE-WHIR-04/CAL-PROJ-Y01/V1", &y_pairs_q12);

    let metric = ProjectedMatureMetricArtifact {
        schema_version: CONTRACT_SCHEMA_V4.to_string(),
        checkpoint_id: checkpoint_id.to_string(),
        config_sha256: config_sha256.to_string(),
        native_schedule_preserved: true,
        steering_or_weight_edits_applied: false,
        readout_blind_attested: true,
        metric_source_id: 2, // READOUT_BLIND_SCHUR_CROSS_LOOP
        cal_sorted_root: cal_sorted_root.to_string(),
        eval_sorted_root: eval_sorted_root.to_string(),
        disjointness_cert_blake3: disjointness_cert_blake3.to_string(),
        n_cal,
        k_supp,
        v00_q16,
        v01_q16,
        v11_q16,
        schur_dark_tilde_q32,
        sigma_z_supp_q12,
        ldlt_tol_q24,
        cal_proj_blake3,
    };
    (metric, y_pairs_q12, l_q12, d_q12)
}

struct ProjPhaseALayout {
    one: usize,
    y0_slots: Vec<usize>,
    y1_slots: Vec<usize>,
    sum0_slot: usize,
    sum1_slot: usize,
    d0_slots: Vec<usize>,
    d1_slots: Vec<usize>,
    p00_slots: Vec<usize>,
    p01_slots: Vec<usize>,
    p11_slots: Vec<usize>,
    rem00_slot: usize,
    rem01_slot: usize,
    rem11_slot: usize,
    schur_lo_slot: usize,
    schur_hi_slot: usize,
    l_slots: Vec<Vec<usize>>,
    d_slots: Vec<usize>,
    d_m1_slots: Vec<usize>,
    u_slots: Vec<Vec<usize>>,
    u_rem_slots: Vec<Vec<usize>>,
    ul_prods: Vec<(usize, usize, usize)>,
    ldlt_lo_slots: Vec<Vec<usize>>,
    ldlt_hi_slots: Vec<Vec<usize>>,
}

fn compile_projected_phase_a_system(
    metric: &ProjectedMatureMetricArtifact,
    y_pairs_q12: &[(i64, i64)],
) -> Result<(GenericSystem, ProjPhaseALayout), String> {
    let n = y_pairs_q12.len();
    let k = metric.k_supp;
    if n < 4 || n != metric.n_cal || k < 2 || metric.sigma_z_supp_q12.len() != k {
        return Err("Projected Phase A dimension mismatch".to_string());
    }
    let mut next_var = 0usize;
    let mut alloc = || {
        let i = next_var;
        next_var += 1;
        i
    };
    let one = alloc();
    let mut gates = Vec::new();
    let mut bit_ranges = Vec::new();
    let mut logup_entries = Vec::with_capacity(n);

    // W3_G1: Provenance policy gate (source_id in {1,2,3}, native_schedule=1, steering=0, readout_blind=1)
    let src_s = alloc();
    let src_t1 = alloc();
    gates.push(SparseGate {
        a: vec![(one, BaseF::ONE)],
        b: vec![(src_s, BaseF::ONE)],
        c: vec![(one, BaseF::from_u64(metric.metric_source_id as u64))],
    });
    // (s-1)(s-2)(s-3) = 0
    gates.push(SparseGate {
        a: vec![(src_s, BaseF::ONE), (one, BaseF::ZERO - BaseF::ONE)],
        b: vec![(src_s, BaseF::ONE), (one, BaseF::ZERO - BaseF::from_u64(2))],
        c: vec![(src_t1, BaseF::ONE)],
    });
    gates.push(SparseGate {
        a: vec![(src_t1, BaseF::ONE)],
        b: vec![(src_s, BaseF::ONE), (one, BaseF::ZERO - BaseF::from_u64(3))],
        c: vec![],
    });

    // W3_G2: Haböck LogUp binds committed (i, y0[i], y1[i]) + exact sample covariance (V00, V01, V11)
    let mut pub_tbl = Vec::with_capacity(n);
    let mut y0_slots = Vec::with_capacity(n);
    let mut y1_slots = Vec::with_capacity(n);
    for (i, &(y0, y1)) in y_pairs_q12.iter().enumerate() {
        let idx_s = alloc();
        let s0 = alloc();
        let s1 = alloc();
        gates.push(SparseGate {
            a: vec![(one, BaseF::ONE)],
            b: vec![(idx_s, BaseF::ONE)],
            c: vec![(one, BaseF::from_u64(i as u64))],
        });
        y0_slots.push(s0);
        y1_slots.push(s1);
        pub_tbl.push(vec![BaseF::from_u64(i as u64), i64_to_f(y0), i64_to_f(y1)]);
        logup_entries.push(LogUpEntry {
            table_id: 0,
            wire_slots: vec![idx_s, s0, s1],
        });
    }

    let sum0_slot = alloc();
    let sum1_slot = alloc();
    gates.push(SparseGate {
        a: vec![(one, BaseF::ONE)],
        b: y0_slots.iter().map(|&s| (s, BaseF::ONE)).collect(),
        c: vec![(sum0_slot, BaseF::ONE)],
    });
    gates.push(SparseGate {
        a: vec![(one, BaseF::ONE)],
        b: y1_slots.iter().map(|&s| (s, BaseF::ONE)).collect(),
        c: vec![(sum1_slot, BaseF::ONE)],
    });

    let n_f = BaseF::from_u64(n as u64);
    let mut d0_slots = Vec::with_capacity(n);
    let mut d1_slots = Vec::with_capacity(n);
    let mut p00_slots = Vec::with_capacity(n);
    let mut p01_slots = Vec::with_capacity(n);
    let mut p11_slots = Vec::with_capacity(n);
    for i in 0..n {
        let d0 = alloc();
        let d1 = alloc();
        let p00 = alloc();
        let p01 = alloc();
        let p11 = alloc();
        gates.push(SparseGate {
            a: vec![(one, BaseF::ONE)],
            b: vec![(y0_slots[i], n_f), (sum0_slot, BaseF::ZERO - BaseF::ONE)],
            c: vec![(d0, BaseF::ONE)],
        });
        gates.push(SparseGate {
            a: vec![(one, BaseF::ONE)],
            b: vec![(y1_slots[i], n_f), (sum1_slot, BaseF::ZERO - BaseF::ONE)],
            c: vec![(d1, BaseF::ONE)],
        });
        gates.push(SparseGate {
            a: vec![(d0, BaseF::ONE)],
            b: vec![(d0, BaseF::ONE)],
            c: vec![(p00, BaseF::ONE)],
        });
        gates.push(SparseGate {
            a: vec![(d0, BaseF::ONE)],
            b: vec![(d1, BaseF::ONE)],
            c: vec![(p01, BaseF::ONE)],
        });
        gates.push(SparseGate {
            a: vec![(d1, BaseF::ONE)],
            b: vec![(d1, BaseF::ONE)],
            c: vec![(p11, BaseF::ONE)],
        });
        d0_slots.push(d0);
        d1_slots.push(d1);
        p00_slots.push(p00);
        p01_slots.push(p01);
        p11_slots.push(p11);
    }

    // Cleared denominator sample covariance: sum(p) + K/2 = V_q16 * K + rem (rem in [0, K))
    let k_cov = (n as u128) * (n as u128) * ((n - 1) as u128) * 256u128;
    let k_bits = (128 - (k_cov.saturating_sub(1)).leading_zeros()) as usize;
    let k_bits_lo = k_bits.min(30);
    let k_bits_hi = k_bits.saturating_sub(30);
    let mut add_cov_check = |prods: &[usize], target_v: i128| -> usize {
        let rem_s = alloc();
        let rhs = i128_to_f(target_v * (k_cov as i128) - (k_cov as i128 / 2));
        gates.push(SparseGate {
            a: vec![(one, BaseF::ONE)],
            b: prods.iter().map(|&p| (p, BaseF::ONE)).collect(),
            c: vec![(one, rhs), (rem_s, BaseF::ONE)],
        });
        if k_bits_hi == 0 {
            add_bit_range(&mut alloc, one, &mut gates, &mut bit_ranges, rem_s, k_bits_lo);
        } else {
            let r_lo = alloc();
            let r_hi = alloc();
            gates.push(SparseGate {
                a: vec![(one, BaseF::ONE)],
                b: vec![(r_lo, BaseF::ONE), (r_hi, BaseF::from_u64(1u64 << 30))],
                c: vec![(rem_s, BaseF::ONE)],
            });
            add_bit_range(&mut alloc, one, &mut gates, &mut bit_ranges, r_lo, 30);
            add_bit_range(&mut alloc, one, &mut gates, &mut bit_ranges, r_hi, k_bits_hi);
        }
        rem_s
    };
    let rem00_slot = add_cov_check(&p00_slots, metric.v00_q16 as i128);
    let rem01_slot = add_cov_check(&p01_slots, metric.v01_q16 as i128);
    let rem11_slot = add_cov_check(&p11_slots, metric.v11_q16 as i128);

    // W3_G3: Exact cleared-denominator Schur cross-loop identity: V00*V11 - V01^2 = S_dark_tilde >= 0
    let schur_lo_slot = alloc();
    let schur_hi_slot = alloc();
    let v00_v11 = (metric.v00_q16 as i128) * (metric.v11_q16 as i128);
    let v01_sq = (metric.v01_q16 as i128) * (metric.v01_q16 as i128);
    gates.push(SparseGate {
        a: vec![(one, BaseF::ONE)],
        b: vec![(one, i128_to_f(v00_v11 - v01_sq))],
        c: vec![
            (schur_lo_slot, BaseF::ONE),
            (schur_hi_slot, BaseF::from_u64(1u64 << 30)),
        ],
    });
    gates.push(SparseGate {
        a: vec![(one, BaseF::ONE)],
        b: vec![
            (schur_lo_slot, BaseF::ONE),
            (schur_hi_slot, BaseF::from_u64(1u64 << 30)),
        ],
        c: vec![(one, BaseF::from_u64(metric.schur_dark_tilde_q32))],
    });
    add_bit_range(&mut alloc, one, &mut gates, &mut bit_ranges, schur_lo_slot, 30);
    add_bit_range(&mut alloc, one, &mut gates, &mut bit_ranges, schur_hi_slot, 30);

    // W3_G4: k x k projected trajectory supported covariance LDL^T SPD check (D_i in [1, 2^30))
    let l_slots: Vec<Vec<usize>> = (0..k).map(|_| (0..k).map(|_| alloc()).collect()).collect();
    let d_slots: Vec<usize> = (0..k).map(|_| alloc()).collect();
    let d_m1_slots: Vec<usize> = (0..k).map(|_| alloc()).collect();
    let s12_f = BaseF::from_u64(Q12 as u64);
    let half12_f = BaseF::from_u64((Q12 / 2) as u64);

    // Enforce unit lower-triangular L and strictly positive pivots D_i >= 1
    for i in 0..k {
        gates.push(SparseGate {
            a: vec![(one, BaseF::ONE)],
            b: vec![(l_slots[i][i], BaseF::ONE)],
            c: vec![(one, s12_f)],
        });
        for j in (i + 1)..k {
            gates.push(SparseGate {
                a: vec![(one, BaseF::ONE)],
                b: vec![(l_slots[i][j], BaseF::ONE)],
                c: vec![],
            });
        }
        gates.push(SparseGate {
            a: vec![(one, BaseF::ONE)],
            b: vec![(d_m1_slots[i], BaseF::ONE), (one, BaseF::ONE)],
            c: vec![(d_slots[i], BaseF::ONE)],
        });
        add_bit_range(&mut alloc, one, &mut gates, &mut bit_ranges, d_m1_slots[i], 28);
    }

    let u_slots: Vec<Vec<usize>> = (0..k).map(|_| (0..k).map(|_| alloc()).collect()).collect();
    let u_rem_slots: Vec<Vec<usize>> = (0..k).map(|_| (0..k).map(|_| alloc()).collect()).collect();
    for i in 0..k {
        for j in 0..k {
            gates.push(SparseGate {
                a: vec![(l_slots[i][j], BaseF::ONE)],
                b: vec![(d_slots[j], BaseF::ONE)],
                c: vec![
                    (u_slots[i][j], s12_f),
                    (one, half12_f),
                    (u_rem_slots[i][j], BaseF::ZERO - BaseF::ONE),
                ],
            });
            add_bit_range(&mut alloc, one, &mut gates, &mut bit_ranges, u_rem_slots[i][j], 12);
        }
    }

    let tol_ldlt = metric.ldlt_tol_q24;
    let tol_bits = bit_width(tol_ldlt.saturating_mul(2)).min(30);
    let mut ul_prods = Vec::with_capacity(k * k * k);
    let ldlt_lo_slots: Vec<Vec<usize>> = (0..k).map(|_| (0..k).map(|_| alloc()).collect()).collect();
    let ldlt_hi_slots: Vec<Vec<usize>> = (0..k).map(|_| (0..k).map(|_| alloc()).collect()).collect();
    for i in 0..k {
        for j in 0..k {
            let mut lin = Vec::with_capacity(k + 1);
            for r in 0..k {
                let p = alloc();
                gates.push(SparseGate {
                    a: vec![(u_slots[i][r], BaseF::ONE)],
                    b: vec![(l_slots[j][r], BaseF::ONE)],
                    c: vec![(p, BaseF::ONE)],
                });
                ul_prods.push((u_slots[i][r], l_slots[j][r], p));
                lin.push((p, BaseF::ONE));
            }
            let target = i128_to_f((metric.sigma_z_supp_q12[i][j] as i128) * (Q12 as i128));
            lin.push((one, BaseF::from_u64(tol_ldlt) - target));
            gates.push(SparseGate {
                a: vec![(one, BaseF::ONE)],
                b: lin,
                c: vec![(ldlt_lo_slots[i][j], BaseF::ONE)],
            });
            gates.push(SparseGate {
                a: vec![(one, BaseF::ONE)],
                b: vec![(ldlt_lo_slots[i][j], BaseF::ONE), (ldlt_hi_slots[i][j], BaseF::ONE)],
                c: vec![(one, BaseF::from_u64(2 * tol_ldlt))],
            });
            add_bit_range(&mut alloc, one, &mut gates, &mut bit_ranges, ldlt_lo_slots[i][j], tol_bits);
            add_bit_range(&mut alloc, one, &mut gates, &mut bit_ranges, ldlt_hi_slots[i][j], tol_bits);
        }
    }

    let num_w1_vars = next_var;
    let (w1_len, w1_log2) = next_pow2_min(num_w1_vars, 4);
    let (_, r1cs_log2) = next_pow2_min(gates.len(), 4);
    let (w2_len, w2_log2) = next_pow2_min(logup_entries.len(), 4);

    let sys = GenericSystem {
        num_w1_vars,
        w1_len,
        w1_log2,
        gates,
        r1cs_log2,
        logup_entries,
        public_tables: vec![pub_tbl],
        w2_len,
        w2_log2,
        bit_ranges,
    };
    let lay = ProjPhaseALayout {
        one,
        y0_slots,
        y1_slots,
        sum0_slot,
        sum1_slot,
        d0_slots,
        d1_slots,
        p00_slots,
        p01_slots,
        p11_slots,
        rem00_slot,
        rem01_slot,
        rem11_slot,
        schur_lo_slot,
        schur_hi_slot,
        l_slots,
        d_slots,
        d_m1_slots,
        u_slots,
        u_rem_slots,
        ul_prods,
        ldlt_lo_slots,
        ldlt_hi_slots,
    };
    Ok((sys, lay))
}

pub fn prove_projected_phase_a_whir(
    metric: &ProjectedMatureMetricArtifact,
    y_pairs_q12: &[(i64, i64)],
    l_q12: &[Vec<i64>],
    d_q12: &[u64],
    security_bits: usize,
    pow_bits: usize,
) -> Result<ProjectedPhaseAReceipt, String> {
    let t0 = Instant::now();
    if metric.disjointness_cert_blake3.is_empty() {
        return Err("REJECT_MISSING_DISJOINTNESS_EVIDENCE: disjointness_cert_blake3 required".to_string());
    }
    let (sys, lay) = compile_projected_phase_a_system(metric, y_pairs_q12)?;
    let n = y_pairs_q12.len();
    let k = metric.k_supp;
    let mut w1 = vec![BaseF::ZERO; sys.w1_len];
    w1[lay.one] = BaseF::ONE;

    // W3_G1
    let src_slot = sys.gates[0].b[0].0;
    let src_t1_slot = sys.gates[1].c[0].0;
    let sf = BaseF::from_u64(metric.metric_source_id as u64);
    w1[src_slot] = sf;
    w1[src_t1_slot] = (sf - BaseF::ONE) * (sf - BaseF::from_u64(2));

    // W3_G2
    let mut sum0 = 0i128;
    let mut sum1 = 0i128;
    for (i, &(y0, y1)) in y_pairs_q12.iter().enumerate() {
        let idx_slot = sys.logup_entries[i].wire_slots[0];
        w1[idx_slot] = BaseF::from_u64(i as u64);
        w1[lay.y0_slots[i]] = i64_to_f(y0);
        w1[lay.y1_slots[i]] = i64_to_f(y1);
        sum0 += y0 as i128;
        sum1 += y1 as i128;
    }
    w1[lay.sum0_slot] = i128_to_f(sum0);
    w1[lay.sum1_slot] = i128_to_f(sum1);

    let n_i = n as i128;
    let mut acc00 = 0i128;
    let mut acc01 = 0i128;
    let mut acc11 = 0i128;
    for (i, &(y0, y1)) in y_pairs_q12.iter().enumerate() {
        let d0 = n_i * (y0 as i128) - sum0;
        let d1 = n_i * (y1 as i128) - sum1;
        w1[lay.d0_slots[i]] = i128_to_f(d0);
        w1[lay.d1_slots[i]] = i128_to_f(d1);
        w1[lay.p00_slots[i]] = i128_to_f(d0 * d0);
        w1[lay.p01_slots[i]] = i128_to_f(d0 * d1);
        w1[lay.p11_slots[i]] = i128_to_f(d1 * d1);
        acc00 += d0 * d0;
        acc01 += d0 * d1;
        acc11 += d1 * d1;
    }

    let k_cov = n_i * n_i * (n_i - 1) * 256i128;
    let half_k = k_cov / 2;
    let mask30 = (1u64 << 30) - 1;
    let mut set_cov_rem = |rem_slot: usize, acc: i128, target_v: i128| -> Result<(), String> {
        let rem = acc + half_k - target_v * k_cov;
        if rem < 0 || rem >= k_cov {
            return Err(format!("sample moment mismatch: rem={rem}, K={k_cov}"));
        }
        let rem_u = rem as u64;
        w1[rem_slot] = BaseF::from_u64(rem_u);
        // If split into (r_lo, r_hi) gate, populate them cleanly!
        if let Some(g) = sys.gates.iter().find(|g| g.c.len() == 1 && g.c[0].0 == rem_slot && g.b.len() == 2) {
            w1[g.b[0].0] = BaseF::from_u64(rem_u & mask30);
            w1[g.b[1].0] = BaseF::from_u64(rem_u >> 30);
        }
        Ok(())
    };
    set_cov_rem(lay.rem00_slot, acc00, metric.v00_q16 as i128)?;
    set_cov_rem(lay.rem01_slot, acc01, metric.v01_q16 as i128)?;
    set_cov_rem(lay.rem11_slot, acc11, metric.v11_q16 as i128)?;

    // W3_G3
    let st = metric.schur_dark_tilde_q32;
    w1[lay.schur_lo_slot] = BaseF::from_u64(st & mask30);
    w1[lay.schur_hi_slot] = BaseF::from_u64(st >> 30);

    // W3_G4
    let s12 = Q12 as i128;
    let half12 = s12 / 2;
    for i in 0..k {
        if d_q12[i] == 0 {
            return Err("non-positive LDL^T pivot".to_string());
        }
        w1[lay.d_slots[i]] = BaseF::from_u64(d_q12[i]);
        w1[lay.d_m1_slots[i]] = BaseF::from_u64(d_q12[i] - 1);
        for j in 0..k {
            w1[lay.l_slots[i][j]] = i64_to_f(l_q12[i][j]);
        }
    }
    let mut u_int = vec![vec![0i128; k]; k];
    for i in 0..k {
        for j in 0..k {
            let prod = (l_q12[i][j] as i128) * (d_q12[j] as i128);
            let u = (prod + half12 - 1).div_euclid(s12);
            let rem = u * s12 + half12 - prod;
            u_int[i][j] = u;
            w1[lay.u_slots[i][j]] = i128_to_f(u);
            w1[lay.u_rem_slots[i][j]] = BaseF::from_u64(rem as u64);
        }
    }
    for &(a_s, b_s, p_s) in &lay.ul_prods {
        w1[p_s] = w1[a_s] * w1[b_s];
    }
    let tol = metric.ldlt_tol_q24 as i128;
    for i in 0..k {
        for j in 0..k {
            let mut acc = 0i128;
            for r in 0..k {
                acc += u_int[i][r] * (l_q12[j][r] as i128);
            }
            let diff = acc - (metric.sigma_z_supp_q12[i][j] as i128) * s12;
            if diff.abs() > tol {
                return Err(format!("LDL^T residual exceeded tol at ({i},{j})"));
            }
            w1[lay.ldlt_lo_slots[i][j]] = BaseF::from_u64((diff + tol) as u64);
            w1[lay.ldlt_hi_slots[i][j]] = BaseF::from_u64((2 * tol - (diff + tol)) as u64);
        }
    }

    fill_bit_ranges(&sys.bit_ranges, &mut w1)?;
    let qm_hex = metric.blake3_hex();
    let proof_bytes = prove_generic_whir_logup(
        &sys,
        &w1,
        WHIR_PROJ_PHASE_A_TAG,
        &qm_hex,
        security_bits,
        pow_bits,
    )?;

    Ok(ProjectedPhaseAReceipt {
        schema_version: CONTRACT_SCHEMA_V4.to_string(),
        zero_knowledge: false,
        security_bits,
        pow_bits,
        metric: metric.clone(),
        qualified_metric_blake3: qm_hex,
        r1cs_gates: sys.gates.len(),
        logup_lookups: sys.logup_entries.len(),
        w1_padded_len: sys.w1_len,
        proof_bytes_len: proof_bytes.len(),
        proof_bytes_hex: hex::encode(&proof_bytes),
        prove_elapsed_us: t0.elapsed().as_micros(),
    })
}

pub fn verify_projected_phase_a_whir_independent(
    y_pairs_q12: &[(i64, i64)],
    receipt: &ProjectedPhaseAReceipt,
    verified_disjointness_cert_blake3: &str,
) -> ProjectedPhaseACheckReport {
    let t0 = Instant::now();
    let mut reasons = Vec::new();
    let mut ok = true;

    if receipt.zero_knowledge {
        ok = false;
        reasons.push("REJECT_ZERO_KNOWLEDGE_MISCLAIMED".to_string());
    }
    if !receipt.metric.native_schedule_preserved || receipt.metric.steering_or_weight_edits_applied
        || !receipt.metric.readout_blind_attested
    {
        ok = false;
        reasons.push("provenance invariant violated".to_string());
    }
    if receipt.metric.disjointness_cert_blake3 != verified_disjointness_cert_blake3
        || verified_disjointness_cert_blake3.is_empty()
    {
        ok = false;
        reasons.push("REJECT_MISSING_DISJOINTNESS_EVIDENCE".to_string());
    }
    if receipt.metric.blake3_hex() != receipt.qualified_metric_blake3 {
        ok = false;
        reasons.push("qualified_metric_blake3 mismatch".to_string());
    }
    if blake3_domain_hex("GAUGE-WHIR-04/CAL-PROJ-Y01/V1", &y_pairs_q12)
        != receipt.metric.cal_proj_blake3
    {
        ok = false;
        reasons.push("cal_proj_blake3 mismatch".to_string());
    }
    if receipt.metric.ldlt_tol_q24 > (1u64 << 18) {
        ok = false;
        reasons.push("LDL^T tolerance exceeds anti-permissive ceiling".to_string());
    }
    let raw = match hex::decode(&receipt.proof_bytes_hex) {
        Ok(b) if b.len() == receipt.proof_bytes_len => b,
        _ => {
            ok = false;
            reasons.push("malformed Phase A proof hex".to_string());
            Vec::new()
        }
    };

    if ok {
        match compile_projected_phase_a_system(&receipt.metric, y_pairs_q12) {
            Ok((sys, _)) => {
                if let Err(e) = verify_generic_whir_logup(
                    &sys,
                    &raw,
                    WHIR_PROJ_PHASE_A_TAG,
                    &receipt.qualified_metric_blake3,
                    receipt.security_bits,
                    receipt.pow_bits,
                ) {
                    ok = false;
                    reasons.extend(e);
                }
            }
            Err(e) => {
                ok = false;
                reasons.push(e);
            }
        }
    }

    ProjectedPhaseACheckReport {
        verdict: if ok {
            "ACCEPT_PROJECTED_PHASE_A".to_string()
        } else {
            "REJECT_PROJECTED_PHASE_A".to_string()
        },
        valid: ok,
        proof_bytes_len: raw.len(),
        verify_elapsed_us: t0.elapsed().as_micros(),
        reasons,
    }
}

// ── Batched Phase B: B Queries in a SINGLE p3-whir + LogUp Proof! ────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProjectedEvalQuery {
    pub root_id: String,
    pub rho_q16: u64,
    pub rho_star_q16: u64,
    pub cross_loop_sign_agree: bool,
    pub traj_maha_q16: u64,
    pub traj_env_q16: u64,
    pub margin_intr_q16: u64,
    pub cal_ci_margin_q16: u64,
    pub nl_rem_margin_q16: u64,
    /// `1 = ACCEPT_GAUGE_WHIR_04`, `2 = UNKNOWN`
    pub claimed_verdict_enum: u8,
}

impl ProjectedEvalQuery {
    pub fn evaluate_classical(&self) -> (u8, &'static str) {
        if self.rho_q16 >= self.rho_star_q16 {
            return (2, "UNKNOWN_ENCLOSURE_EXCEEDS_RADIUS_CEILING");
        }
        if !self.cross_loop_sign_agree {
            return (2, "UNKNOWN_CROSS_LOOP_DISAGREEMENT");
        }
        if self.traj_maha_q16 > self.traj_env_q16 {
            return (2, "UNKNOWN_TRAJECTORY_OUT_OF_SUPPORT");
        }
        if self.margin_intr_q16 <= self.cal_ci_margin_q16.saturating_add(self.nl_rem_margin_q16) {
            return (2, "UNKNOWN_CALIBRATION_CI_STRADDLES_MARGIN");
        }
        (1, "ACCEPT_GAUGE_WHIR_04")
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchedPhaseBStatement {
    pub schema_version: String,
    pub qualified_metric_blake3: String,
    pub queries: Vec<ProjectedEvalQuery>,
}

impl BatchedPhaseBStatement {
    pub fn blake3_hex(&self) -> String {
        blake3_domain_hex(DOMAIN_BATCH_QUERY, self)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchedPhaseBWhirReceipt {
    pub schema_version: String,
    pub zero_knowledge: bool,
    pub security_bits: usize,
    pub pow_bits: usize,
    pub statement: BatchedPhaseBStatement,
    pub statement_blake3: String,
    pub batch_size: usize,
    pub r1cs_gates: usize,
    pub logup_lookups: usize,
    pub w1_padded_len: usize,
    pub proof_bytes_len: usize,
    pub proof_bytes_hex: String,
    pub prove_elapsed_us: u128,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchedPhaseBCheckReport {
    pub verdict: String,
    pub valid: bool,
    pub batch_size: usize,
    pub accept_count: usize,
    pub unknown_count: usize,
    pub proof_bytes_len: usize,
    pub verify_elapsed_us: u128,
    pub reasons: Vec<String>,
}

struct BatchedPhaseBLayout {
    one: usize,
    q_idx_slots: Vec<usize>,
    verdict_slots: Vec<usize>,
    is_acc_slots: Vec<usize>,
    agree_slots: Vec<usize>,
    slack_rho: Vec<usize>,
    slack_maha: Vec<usize>,
    slack_mar: Vec<usize>,
}

fn compile_batched_phase_b_system(
    stmt: &BatchedPhaseBStatement,
) -> Result<(GenericSystem, BatchedPhaseBLayout), String> {
    let b = stmt.queries.len();
    if b == 0 {
        return Err("empty query batch".to_string());
    }
    let mut next_var = 0usize;
    let mut alloc = || {
        let i = next_var;
        next_var += 1;
        i
    };
    let one = alloc();
    let mut gates = Vec::new();
    let mut bit_ranges = Vec::new();
    let mut logup_entries = Vec::with_capacity(b);
    let mut pub_tbl = Vec::with_capacity(b);

    let mut q_idx_slots = Vec::with_capacity(b);
    let mut verdict_slots = Vec::with_capacity(b);
    let mut is_acc_slots = Vec::with_capacity(b);
    let mut agree_slots = Vec::with_capacity(b);
    let mut slack_rho = Vec::with_capacity(b);
    let mut slack_maha = Vec::with_capacity(b);
    let mut slack_mar = Vec::with_capacity(b);

    for (idx, q) in stmt.queries.iter().enumerate() {
        let qs = alloc();
        let vs = alloc();
        let ia = alloc();
        let ag = alloc();
        let sr = alloc();
        let sm = alloc();
        let smar = alloc();

        q_idx_slots.push(qs);
        verdict_slots.push(vs);
        is_acc_slots.push(ia);
        agree_slots.push(ag);
        slack_rho.push(sr);
        slack_maha.push(sm);
        slack_mar.push(smar);

        // Bind public tuple (idx, claimed_verdict, agree) via Haböck LogUp
        let agree_u = u64::from(q.cross_loop_sign_agree);
        pub_tbl.push(vec![
            BaseF::from_u64(idx as u64),
            BaseF::from_u64(q.claimed_verdict_enum as u64),
            BaseF::from_u64(agree_u),
        ]);
        logup_entries.push(LogUpEntry {
            table_id: 0,
            wire_slots: vec![qs, vs, ag],
        });

        // Pin qs = idx, vs = claimed_verdict, ag = agree_u
        gates.push(SparseGate {
            a: vec![(one, BaseF::ONE)],
            b: vec![(qs, BaseF::ONE)],
            c: vec![(one, BaseF::from_u64(idx as u64))],
        });
        gates.push(SparseGate {
            a: vec![(one, BaseF::ONE)],
            b: vec![(vs, BaseF::ONE)],
            c: vec![(one, BaseF::from_u64(q.claimed_verdict_enum as u64))],
        });
        gates.push(SparseGate {
            a: vec![(one, BaseF::ONE)],
            b: vec![(ag, BaseF::ONE)],
            c: vec![(one, BaseF::from_u64(agree_u))],
        });

        // (vs - 1)(vs - 2) = 0 and is_acc = 2 - vs
        gates.push(SparseGate {
            a: vec![(vs, BaseF::ONE), (one, BaseF::ZERO - BaseF::ONE)],
            b: vec![(vs, BaseF::ONE), (one, BaseF::ZERO - BaseF::from_u64(2))],
            c: vec![],
        });
        gates.push(SparseGate {
            a: vec![(one, BaseF::ONE)],
            b: vec![(ia, BaseF::ONE), (vs, BaseF::ONE)],
            c: vec![(one, BaseF::from_u64(2))],
        });

        // Gate 1: is_acc * (1 - agree) == 0
        gates.push(SparseGate {
            a: vec![(ia, BaseF::ONE)],
            b: vec![(one, BaseF::ONE), (ag, BaseF::ZERO - BaseF::ONE)],
            c: vec![],
        });

        // Gate 2: is_acc * (rho_star - rho - 1) = slack_rho in [0, 2^28)
        let rho_diff = BaseF::from_u64(q.rho_star_q16)
            - BaseF::from_u64(q.rho_q16.saturating_add(1));
        gates.push(SparseGate {
            a: vec![(ia, BaseF::ONE)],
            b: vec![(one, rho_diff)],
            c: vec![(sr, BaseF::ONE)],
        });
        add_bit_range(&mut alloc, one, &mut gates, &mut bit_ranges, sr, 28);

        // Gate 3: is_acc * (traj_env - traj_maha) = slack_maha in [0, 2^28)
        let maha_diff = BaseF::from_u64(q.traj_env_q16) - BaseF::from_u64(q.traj_maha_q16);
        gates.push(SparseGate {
            a: vec![(ia, BaseF::ONE)],
            b: vec![(one, maha_diff)],
            c: vec![(sm, BaseF::ONE)],
        });
        add_bit_range(&mut alloc, one, &mut gates, &mut bit_ranges, sm, 28);

        // Gate 4: is_acc * (margin_intr - cal_ci - nl_rem - 1) = slack_mar in [0, 2^28)
        let ded = q
            .cal_ci_margin_q16
            .saturating_add(q.nl_rem_margin_q16)
            .saturating_add(1);
        let mar_diff = BaseF::from_u64(q.margin_intr_q16) - BaseF::from_u64(ded);
        gates.push(SparseGate {
            a: vec![(ia, BaseF::ONE)],
            b: vec![(one, mar_diff)],
            c: vec![(smar, BaseF::ONE)],
        });
        add_bit_range(&mut alloc, one, &mut gates, &mut bit_ranges, smar, 28);
    }

    let num_w1_vars = next_var;
    let (w1_len, w1_log2) = next_pow2_min(num_w1_vars, 4);
    let (_, r1cs_log2) = next_pow2_min(gates.len(), 4);
    let (w2_len, w2_log2) = next_pow2_min(logup_entries.len(), 4);

    let sys = GenericSystem {
        num_w1_vars,
        w1_len,
        w1_log2,
        gates,
        r1cs_log2,
        logup_entries,
        public_tables: vec![pub_tbl],
        w2_len,
        w2_log2,
        bit_ranges,
    };
    let lay = BatchedPhaseBLayout {
        one,
        q_idx_slots,
        verdict_slots,
        is_acc_slots,
        agree_slots,
        slack_rho,
        slack_maha,
        slack_mar,
    };
    Ok((sys, lay))
}

pub fn prove_batched_phase_b_whir(
    metric: &ProjectedMatureMetricArtifact,
    stmt: &BatchedPhaseBStatement,
    security_bits: usize,
    pow_bits: usize,
) -> Result<BatchedPhaseBWhirReceipt, String> {
    let t0 = Instant::now();
    if stmt.qualified_metric_blake3 != metric.blake3_hex() {
        return Err("cross-receipt splicing blocked in batched Phase B".to_string());
    }
    let (sys, lay) = compile_batched_phase_b_system(stmt)?;
    let mut w1 = vec![BaseF::ZERO; sys.w1_len];
    w1[lay.one] = BaseF::ONE;

    for (idx, q) in stmt.queries.iter().enumerate() {
        let v_u = q.claimed_verdict_enum as u64;
        if v_u != 1 && v_u != 2 {
            return Err(format!("invalid verdict enum {v_u} at query {idx}"));
        }
        let is_acc = 2 - v_u;
        w1[lay.q_idx_slots[idx]] = BaseF::from_u64(idx as u64);
        w1[lay.verdict_slots[idx]] = BaseF::from_u64(v_u);
        w1[lay.is_acc_slots[idx]] = BaseF::from_u64(is_acc);
        w1[lay.agree_slots[idx]] = BaseF::from_u64(u64::from(q.cross_loop_sign_agree));

        if is_acc == 1 {
            if !q.cross_loop_sign_agree {
                return Err(format!("cannot forge ACCEPT at batch index {idx}: cross-loop disagreement"));
            }
            if q.rho_q16 >= q.rho_star_q16 {
                return Err(format!("cannot forge ACCEPT at batch index {idx}: rho >= rho_star"));
            }
            if q.traj_maha_q16 > q.traj_env_q16 {
                return Err(format!("cannot forge ACCEPT at batch index {idx}: traj_maha > env"));
            }
            let ded = q.cal_ci_margin_q16.saturating_add(q.nl_rem_margin_q16);
            if q.margin_intr_q16 <= ded {
                return Err(format!("cannot forge ACCEPT at batch index {idx}: margin <= ci + nl_rem"));
            }
            w1[lay.slack_rho[idx]] = BaseF::from_u64(q.rho_star_q16 - q.rho_q16 - 1);
            w1[lay.slack_maha[idx]] = BaseF::from_u64(q.traj_env_q16 - q.traj_maha_q16);
            w1[lay.slack_mar[idx]] = BaseF::from_u64(q.margin_intr_q16 - ded - 1);
        } else {
            w1[lay.slack_rho[idx]] = BaseF::ZERO;
            w1[lay.slack_maha[idx]] = BaseF::ZERO;
            w1[lay.slack_mar[idx]] = BaseF::ZERO;
        }
    }

    fill_bit_ranges(&sys.bit_ranges, &mut w1)?;
    let stmt_b3 = stmt.blake3_hex();
    let proof_bytes = prove_generic_whir_logup(
        &sys,
        &w1,
        WHIR_BATCH_PHASE_B_TAG,
        &stmt_b3,
        security_bits,
        pow_bits,
    )?;

    Ok(BatchedPhaseBWhirReceipt {
        schema_version: CONTRACT_SCHEMA_V4.to_string(),
        zero_knowledge: false,
        security_bits,
        pow_bits,
        statement: stmt.clone(),
        statement_blake3: stmt_b3,
        batch_size: stmt.queries.len(),
        r1cs_gates: sys.gates.len(),
        logup_lookups: sys.logup_entries.len(),
        w1_padded_len: sys.w1_len,
        proof_bytes_len: proof_bytes.len(),
        proof_bytes_hex: hex::encode(&proof_bytes),
        prove_elapsed_us: t0.elapsed().as_micros(),
    })
}

pub fn verify_batched_phase_b_whir_independent(
    metric: &ProjectedMatureMetricArtifact,
    receipt: &BatchedPhaseBWhirReceipt,
) -> BatchedPhaseBCheckReport {
    let t0 = Instant::now();
    let mut reasons = Vec::new();
    let mut ok = true;

    if receipt.zero_knowledge {
        ok = false;
        reasons.push("REJECT_ZERO_KNOWLEDGE_MISCLAIMED".to_string());
    }
    if receipt.statement.qualified_metric_blake3 != metric.blake3_hex() {
        ok = false;
        reasons.push("REJECT_COMMITMENT_MISMATCH: cross-receipt splicing".to_string());
    }
    if receipt.statement.blake3_hex() != receipt.statement_blake3 {
        ok = false;
        reasons.push("statement_blake3 mismatch".to_string());
    }
    let raw = match hex::decode(&receipt.proof_bytes_hex) {
        Ok(b) if b.len() == receipt.proof_bytes_len => b,
        _ => {
            ok = false;
            reasons.push("malformed Phase B proof hex".to_string());
            Vec::new()
        }
    };

    if ok {
        match compile_batched_phase_b_system(&receipt.statement) {
            Ok((sys, _)) => {
                if let Err(e) = verify_generic_whir_logup(
                    &sys,
                    &raw,
                    WHIR_BATCH_PHASE_B_TAG,
                    &receipt.statement_blake3,
                    receipt.security_bits,
                    receipt.pow_bits,
                ) {
                    ok = false;
                    reasons.extend(e);
                }
            }
            Err(e) => {
                ok = false;
                reasons.push(e);
            }
        }
    }

    let accept_count = receipt
        .statement
        .queries
        .iter()
        .filter(|q| q.claimed_verdict_enum == 1)
        .count();
    let unknown_count = receipt
        .statement
        .queries
        .iter()
        .filter(|q| q.claimed_verdict_enum == 2)
        .count();

    BatchedPhaseBCheckReport {
        verdict: if ok {
            "ACCEPT_BATCHED_PHASE_B".to_string()
        } else {
            "REJECT_BATCHED_PHASE_B".to_string()
        },
        valid: ok,
        batch_size: receipt.batch_size,
        accept_count,
        unknown_count,
        proof_bytes_len: raw.len(),
        verify_elapsed_us: t0.elapsed().as_micros(),
        reasons,
    }
}

// ── Matched-Scope Classical Artifact Replay & Ed25519 Signed Comparator ──

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClassicalProjectedReplayTiming {
    pub metric_fit_us: u128,
    pub batch_query_us: u128,
    pub total_us: u128,
    pub valid: bool,
    pub accept_count: usize,
    pub unknown_count: usize,
    pub raw_cal_proj_bytes: usize,
}

/// Pure-Rust classical verifier for the EXACT SAME narrow projected statement (`W3_G1..G6`).
/// Note: takes committed `y_pairs_q12` + `metric` + `stmt` (same assurance scope as WHIR!).
pub fn verify_projected_contract_classical_replay(
    metric: &ProjectedMatureMetricArtifact,
    y_pairs_q12: &[(i64, i64)],
    stmt: &BatchedPhaseBStatement,
    verified_disjointness_cert_blake3: &str,
) -> ClassicalProjectedReplayTiming {
    let t0 = Instant::now();
    let mut ok = metric.native_schedule_preserved
        && !metric.steering_or_weight_edits_applied
        && metric.readout_blind_attested
        && matches!(metric.metric_source_id, 1..=3)
        && !verified_disjointness_cert_blake3.is_empty()
        && metric.disjointness_cert_blake3 == verified_disjointness_cert_blake3
        && stmt.qualified_metric_blake3 == metric.blake3_hex();

    // Recompute exact sample moments (V00, V01, V11) & Schur identity
    let n = y_pairs_q12.len() as i128;
    let sum0: i128 = y_pairs_q12.iter().map(|&(a, _)| a as i128).sum();
    let sum1: i128 = y_pairs_q12.iter().map(|&(_, b)| b as i128).sum();
    let (mut acc00, mut acc01, mut acc11) = (0i128, 0i128, 0i128);
    for &(a, b) in y_pairs_q12 {
        let d0 = n * (a as i128) - sum0;
        let d1 = n * (b as i128) - sum1;
        acc00 += d0 * d0;
        acc01 += d0 * d1;
        acc11 += d1 * d1;
    }
    let k_cov = n * n * (n - 1) * 256i128;
    let half_k = k_cov / 2;
    let v00 = (acc00 + half_k).div_euclid(k_cov) as u64;
    let v01 = (acc01 + half_k).div_euclid(k_cov) as i64;
    let v11 = (acc11 + half_k).div_euclid(k_cov) as u64;
    let s_dark = ((v00 as i128) * (v11 as i128) - (v01 as i128) * (v01 as i128)).max(0) as u64;
    if v00 != metric.v00_q16
        || v01 != metric.v01_q16
        || v11 != metric.v11_q16
        || s_dark != metric.schur_dark_tilde_q32
    {
        ok = false;
    }

    // Cholesky/LDL^T strict SPD check on k_supp x k_supp Sigma_Z_supp
    let k = metric.k_supp;
    let mut a = vec![vec![0.0f64; k]; k];
    for i in 0..k {
        for j in 0..k {
            a[i][j] = 0.5
                * (metric.sigma_z_supp_q12[i][j] + metric.sigma_z_supp_q12[j][i]) as f64
                / (Q12 as f64);
        }
    }
    let mut l = vec![vec![0.0f64; k]; k];
    for i in 0..k {
        for j in 0..=i {
            let mut s = a[i][j];
            for r in 0..j {
                s -= l[i][r] * l[j][r];
            }
            if i == j {
                if s <= 1e-12 {
                    ok = false;
                    break;
                }
                l[i][j] = s.sqrt();
            } else if l[j][j] > 1e-12 {
                l[i][j] = s / l[j][j];
            }
        }
    }
    let metric_fit_us = t0.elapsed().as_micros();

    let t1 = Instant::now();
    let mut acc_cnt = 0usize;
    let mut unk_cnt = 0usize;
    for q in &stmt.queries {
        let (v, _) = q.evaluate_classical();
        if v != q.claimed_verdict_enum {
            ok = false;
        }
        if v == 1 {
            acc_cnt += 1;
        } else {
            unk_cnt += 1;
        }
    }
    let batch_query_us = t1.elapsed().as_micros();

    ClassicalProjectedReplayTiming {
        metric_fit_us,
        batch_query_us,
        total_us: metric_fit_us + batch_query_us,
        valid: ok,
        accept_count: acc_cnt,
        unknown_count: unk_cnt,
        raw_cal_proj_bytes: y_pairs_q12.len() * 8 + k * k * 4,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SignedBatchReceiptEd25519 {
    pub metric: ProjectedMatureMetricArtifact,
    pub statement: BatchedPhaseBStatement,
    pub bundle_blake3: String,
    pub signer_vk_hex: String,
    pub signature_hex: String,
    pub sign_elapsed_us: u128,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SignedBatchCheckReport {
    pub valid: bool,
    pub receipt_bytes: usize,
    pub verify_elapsed_us: u128,
}

pub fn deterministic_ed25519_key(label: &str) -> SigningKey {
    let h = blake3::hash(label.as_bytes());
    SigningKey::from_bytes(h.as_bytes())
}

pub fn sign_projected_batch_ed25519(
    sk: &SigningKey,
    metric: &ProjectedMatureMetricArtifact,
    stmt: &BatchedPhaseBStatement,
) -> SignedBatchReceiptEd25519 {
    let t0 = Instant::now();
    let bundle_blake3 = blake3_domain_hex(DOMAIN_ED25519_BATCH, &(metric, stmt));
    let sig: Signature = sk.sign(bundle_blake3.as_bytes());
    SignedBatchReceiptEd25519 {
        metric: metric.clone(),
        statement: stmt.clone(),
        bundle_blake3,
        signer_vk_hex: hex::encode(sk.verifying_key().to_bytes()),
        signature_hex: hex::encode(sig.to_bytes()),
        sign_elapsed_us: t0.elapsed().as_micros(),
    }
}

pub fn verify_projected_batch_ed25519(
    vk: &VerifyingKey,
    rec: &SignedBatchReceiptEd25519,
    verified_disjointness_cert_blake3: &str,
) -> SignedBatchCheckReport {
    let t0 = Instant::now();
    let receipt_bytes = serde_json::to_vec(rec).map(|b| b.len()).unwrap_or(0);
    let exp_b3 = blake3_domain_hex(DOMAIN_ED25519_BATCH, &(&rec.metric, &rec.statement));
    let mut ok = exp_b3 == rec.bundle_blake3
        && rec.signer_vk_hex == hex::encode(vk.to_bytes())
        && !verified_disjointness_cert_blake3.is_empty()
        && rec.metric.disjointness_cert_blake3 == verified_disjointness_cert_blake3
        && rec.statement.qualified_metric_blake3 == rec.metric.blake3_hex();
    if ok {
        ok = hex::decode(&rec.signature_hex)
            .ok()
            .and_then(|b| <[u8; 64]>::try_from(b).ok())
            .map(|arr| {
                let sig = Signature::from_bytes(&arr);
                vk.verify(rec.bundle_blake3.as_bytes(), &sig).is_ok()
            })
            .unwrap_or(false);
    }
    SignedBatchCheckReport {
        valid: ok,
        receipt_bytes,
        verify_elapsed_us: t0.elapsed().as_micros(),
    }
}
