use std::time::Instant;

use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use serde::{Deserialize, Serialize};

use crate::learned::{
    calibrate_model_readout_blind, compute_contravariant_dark_observability_ci,
    delayed_obs_operator, estimate_local_intrinsic_lip_hess,
    intrinsic_supported_distance_and_leakage, mat_max_abs_diff, mat_mul, mat_t, mat_vec,
    propagate_nonlinear_rem_over_rho, CalItem, FrozenCell, MatF, VisitCalibrationFit,
};

// ── Domain Separators & Schema Versions ──────────────────────────────────

pub const PROVENANCE_SCHEMA_VERSION: &str = "gauge-whir-03/provenance/v1";
pub const SIGNED_METRIC_SCHEMA_VERSION: &str = "gauge-whir-03/signed-metric-receipt/v1";
pub const SIGNED_QUERY_SCHEMA_VERSION: &str = "gauge-whir-03/signed-query-receipt/v1";
pub const DOMAIN_QUALIFIED_METRIC: &str = "GAUGE-WHIR-03/QUALIFIED-METRIC/V1";
pub const DOMAIN_QUERY_STATEMENT: &str = "GAUGE-WHIR-03/QUERY-STATEMENT/V1";
pub const DOMAIN_CAL_STATES: &str = "GAUGE-WHIR-03/CAL-STATES-Q12/V1";
pub const DOMAIN_ED25519_METRIC: &str = "GAUGE-WHIR-03/ED25519-METRIC-SIG/V1";
pub const DOMAIN_ED25519_QUERY: &str = "GAUGE-WHIR-03/ED25519-QUERY-SIG/V1";

pub const BEHAVIORAL_RELEVANCE_DISCLOSURE: &str =
    "EXTERNAL_EMPIRICAL_ASSUMPTION_NOT_CERTIFIED_BY_PROOF";

// ── Fixed-Point Quantization Scales ──────────────────────────────────────

pub const Q12_SCALE: i64 = 1i64 << 12; // 4096 (states H_cal, gauges G, factors E/Lambda, operators O/C)
pub const Q16_SCALE: i64 = 1i64 << 16; // 65536 (covariances Sigma, uncertainty bounds, eigenvalues)

pub fn q12_round(v: f64) -> i64 {
    (v * Q12_SCALE as f64).round() as i64
}

pub fn q16_round(v: f64) -> i64 {
    (v * Q16_SCALE as f64).round() as i64
}

pub fn q16_ceil_u64(v: f64) -> u64 {
    if !v.is_finite() || v <= 0.0 {
        0
    } else {
        (v * Q16_SCALE as f64).ceil().min((1u64 << 30) as f64) as u64
    }
}

pub fn q16_floor_u64(v: f64) -> u64 {
    if !v.is_finite() || v <= 0.0 {
        0
    } else {
        (v * Q16_SCALE as f64).floor().min((1u64 << 30) as f64) as u64
    }
}

pub fn quantize_mat_q12(m: &MatF) -> Vec<Vec<i64>> {
    m.iter()
        .map(|row| row.iter().map(|&v| q12_round(v)).collect())
        .collect()
}

pub fn quantize_mat_q16(m: &MatF) -> Vec<Vec<i64>> {
    m.iter()
        .map(|row| row.iter().map(|&v| q16_round(v)).collect())
        .collect()
}

pub fn dequantize_mat_q12(m: &[Vec<i64>]) -> MatF {
    m.iter()
        .map(|row| row.iter().map(|&v| v as f64 / Q12_SCALE as f64).collect())
        .collect()
}

pub fn dequantize_mat_q16(m: &[Vec<i64>]) -> MatF {
    m.iter()
        .map(|row| row.iter().map(|&v| v as f64 / Q16_SCALE as f64).collect())
        .collect()
}

// ── Domain-Separated Canonical BLAKE3 ────────────────────────────────────

pub fn canonical_json_bytes<T: Serialize>(value: &T) -> Vec<u8> {
    let v = serde_json::to_value(value).expect("serializable");
    serde_json::to_vec(&v).expect("canonical json")
}

pub fn blake3_domain_hex<T: Serialize>(domain: &str, value: &T) -> String {
    let mut h = blake3::Hasher::new_derive_key(domain);
    h.update(&canonical_json_bytes(value));
    h.finalize().to_hex().to_string()
}

// ── Four-Axis Epistemic Taxonomy ─────────────────────────────────────────

/// Formalizes the 4-way distinction requested by GAUGE-WHIR-03:
/// 1. Proof validity (cryptographic soundness of arithmetized statement),
/// 2. Numerical validity (anti-wraparound, conditioning/quotient support, conservative rounding),
/// 3. Metric provenance (checkpoint, readout-blind calibration split, visit index, estimator, sample covariance derivation),
/// 4. Behavioral relevance (ALWAYS an external empirical assumption — NEVER certified by proof!).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FourPillarAssessment {
    pub verification_regime: String,
    pub proof_valid: Option<bool>,
    pub proof_trust_note: String,
    pub numerically_valid: bool,
    pub provenance_bound: bool,
    pub behavioral_relevance_status: String,
    pub behavioral_relevance_note: String,
}

// ── Estimator, Mode, and Tri-State Verdicts ──────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[allow(non_camel_case_types)]
pub enum MetricEstimatorKind {
    TASK_COVARIANCE_CONTRAVARIANT,
    REACHABILITY_CONTRAVARIANT,
    COVARIANT_BLEND_SIGMA_CTRL,
    INPUT_ANCHORED,
    // Prohibited estimators (must always reject fail-closed)
    AD_HOC_EUCLIDEAN_RIDGE,
    MOORE_PENROSE_PSEUDOINVERSE,
    CIRCULAR_READOUT_OR_GRAMIAN_DERIVED,
    EVAL_SPLIT_LEAKED_COVARIANCE,
}

impl MetricEstimatorKind {
    pub fn to_id(self) -> u8 {
        match self {
            Self::TASK_COVARIANCE_CONTRAVARIANT => 1,
            Self::REACHABILITY_CONTRAVARIANT => 2,
            Self::COVARIANT_BLEND_SIGMA_CTRL => 3,
            Self::INPUT_ANCHORED => 4,
            Self::AD_HOC_EUCLIDEAN_RIDGE => 101,
            Self::MOORE_PENROSE_PSEUDOINVERSE => 102,
            Self::CIRCULAR_READOUT_OR_GRAMIAN_DERIVED => 103,
            Self::EVAL_SPLIT_LEAKED_COVARIANCE => 104,
        }
    }

    pub fn is_allowed(self) -> bool {
        matches!(
            self,
            Self::TASK_COVARIANCE_CONTRAVARIANT
                | Self::REACHABILITY_CONTRAVARIANT
                | Self::COVARIANT_BLEND_SIGMA_CTRL
                | Self::INPUT_ANCHORED
        )
    }

    pub fn from_str_name(s: &str) -> Option<Self> {
        match s {
            "TASK_COVARIANCE_CONTRAVARIANT" => Some(Self::TASK_COVARIANCE_CONTRAVARIANT),
            "REACHABILITY_CONTRAVARIANT" => Some(Self::REACHABILITY_CONTRAVARIANT),
            "COVARIANT_BLEND_SIGMA_CTRL" => Some(Self::COVARIANT_BLEND_SIGMA_CTRL),
            "INPUT_ANCHORED" => Some(Self::INPUT_ANCHORED),
            "AD_HOC_EUCLIDEAN_RIDGE" => Some(Self::AD_HOC_EUCLIDEAN_RIDGE),
            "MOORE_PENROSE_PSEUDOINVERSE" => Some(Self::MOORE_PENROSE_PSEUDOINVERSE),
            "CIRCULAR_READOUT_OR_GRAMIAN_DERIVED" => {
                Some(Self::CIRCULAR_READOUT_OR_GRAMIAN_DERIVED)
            }
            "EVAL_SPLIT_LEAKED_COVARIANCE" => Some(Self::EVAL_SPLIT_LEAKED_COVARIANCE),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QualificationMode {
    ExactSupportedSubspace,
    StrictCalibratedFull,
    CovariantRegularized,
}

impl QualificationMode {
    pub fn to_id(self) -> u8 {
        match self {
            Self::ExactSupportedSubspace => 1,
            Self::StrictCalibratedFull => 2,
            Self::CovariantRegularized => 3,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[allow(non_camel_case_types)]
pub enum ProvenanceVerdict {
    ACCEPT_CERTIFIED_INTRINSIC,
    UNKNOWN_ILL_CONDITIONED_OR_RANK_DEFICIENT,
    UNKNOWN_UNSUPPORTED_SUBSPACE,
    UNKNOWN_CALIBRATION_OR_ENCLOSURE_AMBIGUOUS,
    UNKNOWN_MARGIN_UNRESOLVED,
    UNKNOWN_NON_IDENTIFIABLE_SUBSPACE,
    UNKNOWN_MISSING_CALIBRATION_METRIC_TENSOR,
    UNKNOWN_DEGENERATE_VISIBLE_COVARIANCE,
    REJECT_CIRCULAR_METRIC,
    REJECT_AD_HOC_EUCLIDEAN_RIDGE,
    REJECT_MOORE_PENROSE_PSEUDOINVERSE,
    REJECT_READOUT_LEAKED_CALIBRATION,
    REJECT_INCONSISTENT_METRIC_TRANSPORT,
    REJECT_DEGENERATE_METRIC_UNBOUNDED,
    REJECT_DIAGONAL_CONSISTENCY,
    REJECT_INDEFINITE_METRIC,
    REJECT_COMMITMENT_MISMATCH,
    REJECT_INCOMPLETE_EVIDENCE,
    REJECT_SIGNATURE_INVALID,
    REJECT_CRYPTO_PROOF_INVALID,
}

impl ProvenanceVerdict {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ACCEPT_CERTIFIED_INTRINSIC => "ACCEPT_CERTIFIED_INTRINSIC",
            Self::UNKNOWN_ILL_CONDITIONED_OR_RANK_DEFICIENT => {
                "UNKNOWN_ILL_CONDITIONED_OR_RANK_DEFICIENT"
            }
            Self::UNKNOWN_UNSUPPORTED_SUBSPACE => "UNKNOWN_UNSUPPORTED_SUBSPACE",
            Self::UNKNOWN_CALIBRATION_OR_ENCLOSURE_AMBIGUOUS => {
                "UNKNOWN_CALIBRATION_OR_ENCLOSURE_AMBIGUOUS"
            }
            Self::UNKNOWN_MARGIN_UNRESOLVED => "UNKNOWN_MARGIN_UNRESOLVED",
            Self::UNKNOWN_NON_IDENTIFIABLE_SUBSPACE => "UNKNOWN_NON_IDENTIFIABLE_SUBSPACE",
            Self::UNKNOWN_MISSING_CALIBRATION_METRIC_TENSOR => {
                "UNKNOWN_MISSING_CALIBRATION_METRIC_TENSOR"
            }
            Self::UNKNOWN_DEGENERATE_VISIBLE_COVARIANCE => {
                "UNKNOWN_DEGENERATE_VISIBLE_COVARIANCE"
            }
            Self::REJECT_CIRCULAR_METRIC => "REJECT_CIRCULAR_METRIC",
            Self::REJECT_AD_HOC_EUCLIDEAN_RIDGE => "REJECT_AD_HOC_EUCLIDEAN_RIDGE",
            Self::REJECT_MOORE_PENROSE_PSEUDOINVERSE => "REJECT_MOORE_PENROSE_PSEUDOINVERSE",
            Self::REJECT_READOUT_LEAKED_CALIBRATION => "REJECT_READOUT_LEAKED_CALIBRATION",
            Self::REJECT_INCONSISTENT_METRIC_TRANSPORT => "REJECT_INCONSISTENT_METRIC_TRANSPORT",
            Self::REJECT_DEGENERATE_METRIC_UNBOUNDED => "REJECT_DEGENERATE_METRIC_UNBOUNDED",
            Self::REJECT_DIAGONAL_CONSISTENCY => "REJECT_DIAGONAL_CONSISTENCY",
            Self::REJECT_INDEFINITE_METRIC => "REJECT_INDEFINITE_METRIC",
            Self::REJECT_COMMITMENT_MISMATCH => "REJECT_COMMITMENT_MISMATCH",
            Self::REJECT_INCOMPLETE_EVIDENCE => "REJECT_INCOMPLETE_EVIDENCE",
            Self::REJECT_SIGNATURE_INVALID => "REJECT_SIGNATURE_INVALID",
            Self::REJECT_CRYPTO_PROOF_INVALID => "REJECT_CRYPTO_PROOF_INVALID",
        }
    }

    pub fn is_accept(self) -> bool {
        matches!(self, Self::ACCEPT_CERTIFIED_INTRINSIC)
    }

    pub fn is_unknown(self) -> bool {
        matches!(
            self,
            Self::UNKNOWN_ILL_CONDITIONED_OR_RANK_DEFICIENT
                | Self::UNKNOWN_UNSUPPORTED_SUBSPACE
                | Self::UNKNOWN_CALIBRATION_OR_ENCLOSURE_AMBIGUOUS
                | Self::UNKNOWN_MARGIN_UNRESOLVED
                | Self::UNKNOWN_NON_IDENTIFIABLE_SUBSPACE
                | Self::UNKNOWN_MISSING_CALIBRATION_METRIC_TENSOR
                | Self::UNKNOWN_DEGENERATE_VISIBLE_COVARIANCE
        )
    }

    pub fn is_reject(self) -> bool {
        !self.is_accept() && !self.is_unknown()
    }

    /// Coarse tri-state enum for in-SNARK gate: `1 = ACCEPT`, `2 = UNKNOWN`.
    pub fn to_whir_enum(self) -> u8 {
        if self.is_accept() {
            1
        } else if self.is_unknown() {
            2
        } else {
            0
        }
    }
}

// ── Phase A (Qualified Metric) & Phase B (Amortized Query) Schemas ───────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibrationProvenanceSpec {
    pub schema_version: String,
    pub model_id: String,
    pub arch: String,
    pub checkpoint_blake3: String,
    pub calibration_split_blake3: String,
    pub eval_split_blake3: String,
    pub visit_index: usize,
    pub n_cal_roots: usize,
    pub readout_blind_attested: bool,
    pub estimator: MetricEstimatorKind,
    pub regularization_alpha_q16: u64,
    pub rel_support_tol_q16: u64,
    pub n_boot: usize,
    pub boot_seed: u64,
    pub ci_alpha_q16: u64,
    pub uncertainty_assumptions: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QualifiedMetricArtifact {
    pub provenance: CalibrationProvenanceSpec,
    pub state_dim: usize,
    pub numerical_rank: usize,
    pub supported_rank: usize,
    pub cond_full_q16: u64,
    pub cond_supp_q16: u64,
    pub sigma_1_q16: Vec<Vec<i64>>,
    pub sigma_2_q16: Vec<Vec<i64>>,
    pub sigma_supp_1_q16: Vec<Vec<i64>>,
    pub sigma_supp_2_q16: Vec<Vec<i64>>,
    pub c_reach_1_q16: Option<Vec<Vec<i64>>>,
    pub c_reach_2_q16: Option<Vec<Vec<i64>>>,
    pub supp_recon_tol_q24: u64,
    pub transport_tol_q28: u64,
    pub calibration_states_q12_blake3: String,
    pub behavioral_relevance_disclosure: String,
}

impl QualifiedMetricArtifact {
    pub fn blake3_hex(&self) -> String {
        blake3_domain_hex(DOMAIN_QUALIFIED_METRIC, self)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryUncertaintyEnvelope {
    pub cal_ci_radius_q16: u64,
    pub reg_bias_q16: u64,
    pub nonlinear_rem_over_rho_q16: u64,
    pub unsupported_leakage_q16: u64,
    pub leakage_tol_q16: u64,
    pub obs_threshold_q16: u64,
    pub decision_margin_q16: u64,
    pub readout_err_total_q16: u64,
    pub cond_strict_max_q16: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AmortizedQueryStatement {
    pub schema_version: String,
    pub query_id: String,
    pub qualified_metric_blake3: String,
    pub mode: QualificationMode,
    pub state_dim: usize,
    pub out_dim: usize,
    pub c_vis_1_q12: Vec<i64>,
    pub c_vis_2_q12: Vec<i64>,
    pub o_del_1_q12: Vec<Vec<i64>>,
    pub o_del_2_q12: Vec<Vec<i64>>,
    pub uncertainty: QueryUncertaintyEnvelope,
    /// `1 = ACCEPT_CERTIFIED_INTRINSIC`, `2 = UNKNOWN`
    pub claimed_verdict_enum: u8,
    pub behavioral_relevance_disclosure: String,
}

impl AmortizedQueryStatement {
    pub fn blake3_hex(&self) -> String {
        blake3_domain_hex(DOMAIN_QUERY_STATEMENT, self)
    }
}

// ── Provenance & Classical Policy Evaluator ──────────────────────────────

pub fn check_provenance_policy(spec: &CalibrationProvenanceSpec) -> Result<(), (ProvenanceVerdict, String)> {
    if spec.schema_version != PROVENANCE_SCHEMA_VERSION {
        return Err((
            ProvenanceVerdict::REJECT_INCOMPLETE_EVIDENCE,
            format!("invalid schema_version '{}'", spec.schema_version),
        ));
    }
    match spec.estimator {
        MetricEstimatorKind::CIRCULAR_READOUT_OR_GRAMIAN_DERIVED => {
            return Err((
                ProvenanceVerdict::REJECT_CIRCULAR_METRIC,
                "circular readout/Gramian metric prohibited".to_string(),
            ));
        }
        MetricEstimatorKind::AD_HOC_EUCLIDEAN_RIDGE => {
            return Err((
                ProvenanceVerdict::REJECT_AD_HOC_EUCLIDEAN_RIDGE,
                "ad hoc Euclidean ridge violates GL_d contravariant transport (FC-1)".to_string(),
            ));
        }
        MetricEstimatorKind::MOORE_PENROSE_PSEUDOINVERSE => {
            return Err((
                ProvenanceVerdict::REJECT_MOORE_PENROSE_PSEUDOINVERSE,
                "Moore-Penrose pseudoinverse violates GL_d covariance (FC-5)".to_string(),
            ));
        }
        MetricEstimatorKind::EVAL_SPLIT_LEAKED_COVARIANCE => {
            return Err((
                ProvenanceVerdict::REJECT_READOUT_LEAKED_CALIBRATION,
                "eval-split leaked covariance prohibited".to_string(),
            ));
        }
        _ => {}
    }
    if !spec.readout_blind_attested {
        return Err((
            ProvenanceVerdict::REJECT_READOUT_LEAKED_CALIBRATION,
            "calibration split is not attested readout-blind".to_string(),
        ));
    }
    if spec.calibration_split_blake3.is_empty()
        || spec.eval_split_blake3.is_empty()
        || spec.calibration_split_blake3 == spec.eval_split_blake3
    {
        return Err((
            ProvenanceVerdict::REJECT_READOUT_LEAKED_CALIBRATION,
            "calibration_split_blake3 must be non-empty and strictly disjoint from eval_split_blake3".to_string(),
        ));
    }
    if spec.n_cal_roots < 4 || spec.visit_index == 0 {
        return Err((
            ProvenanceVerdict::REJECT_INCOMPLETE_EVIDENCE,
            "invalid n_cal_roots or visit_index".to_string(),
        ));
    }
    Ok(())
}

/// Evaluate the deterministic tri-state decision rule for a query against a qualified metric.
pub fn evaluate_query_tristate_classical(
    metric: &QualifiedMetricArtifact,
    query: &AmortizedQueryStatement,
    lam_out_top_q16: u64,
    visible_var_pos: bool,
) -> (ProvenanceVerdict, Vec<String>) {
    let mut reasons = Vec::new();
    if let Err((v, msg)) = check_provenance_policy(&metric.provenance) {
        return (v, vec![msg]);
    }
    if query.qualified_metric_blake3 != metric.blake3_hex() {
        return (
            ProvenanceVerdict::REJECT_COMMITMENT_MISMATCH,
            vec!["query qualified_metric_blake3 does not match qualified metric artifact".to_string()],
        );
    }
    if !visible_var_pos {
        return (
            ProvenanceVerdict::UNKNOWN_DEGENERATE_VISIBLE_COVARIANCE,
            vec!["C Sigma C^T <= 0; Schur dark fiber undefined".to_string()],
        );
    }
    let u = &query.uncertainty;
    if query.mode == QualificationMode::StrictCalibratedFull
        && (metric.supported_rank < metric.state_dim || metric.cond_full_q16 > u.cond_strict_max_q16)
    {
        reasons.push(format!(
            "strict full-space mode abstains: supported_rank={}/{}, cond_full={:.2}",
            metric.supported_rank,
            metric.state_dim,
            metric.cond_full_q16 as f64 / Q16_SCALE as f64
        ));
        return (
            ProvenanceVerdict::UNKNOWN_ILL_CONDITIONED_OR_RANK_DEFICIENT,
            reasons,
        );
    }
    if u.unsupported_leakage_q16 > u.leakage_tol_q16 {
        reasons.push(format!(
            "unsupported leakage {:.4} > tol {:.4}",
            u.unsupported_leakage_q16 as f64 / Q16_SCALE as f64,
            u.leakage_tol_q16 as f64 / Q16_SCALE as f64
        ));
        return (ProvenanceVerdict::UNKNOWN_UNSUPPORTED_SUBSPACE, reasons);
    }
    let deduct = u.cal_ci_radius_q16.saturating_add(u.reg_bias_q16);
    let lam_lo_q16 = lam_out_top_q16.saturating_sub(deduct);
    // Conservative integer floor of sqrt(lam_lo_q16 * 2^16)
    let sqrt_lo_q16 = isqrt_floor_u128((lam_lo_q16 as u128) * (Q16_SCALE as u128)) as u64;
    if sqrt_lo_q16 <= u.nonlinear_rem_over_rho_q16.saturating_add(u.obs_threshold_q16) {
        reasons.push(format!(
            "certified lower gain {:.4} <= rem/rho ({:.4}) + obs_threshold ({:.4})",
            sqrt_lo_q16 as f64 / Q16_SCALE as f64,
            u.nonlinear_rem_over_rho_q16 as f64 / Q16_SCALE as f64,
            u.obs_threshold_q16 as f64 / Q16_SCALE as f64,
        ));
        return (
            ProvenanceVerdict::UNKNOWN_CALIBRATION_OR_ENCLOSURE_AMBIGUOUS,
            reasons,
        );
    }
    if u.decision_margin_q16 <= u.readout_err_total_q16 {
        reasons.push(format!(
            "decision margin {:.4} <= readout_err_total {:.4}",
            u.decision_margin_q16 as f64 / Q16_SCALE as f64,
            u.readout_err_total_q16 as f64 / Q16_SCALE as f64,
        ));
        return (ProvenanceVerdict::UNKNOWN_MARGIN_UNRESOLVED, reasons);
    }
    (ProvenanceVerdict::ACCEPT_CERTIFIED_INTRINSIC, reasons)
}

pub fn isqrt_floor_u128(n: u128) -> u128 {
    if n == 0 {
        return 0;
    }
    let mut x = (n as f64).sqrt() as u128;
    if x == 0 {
        x = 1;
    }
    while (x + 1).saturating_mul(x + 1) <= n {
        x += 1;
    }
    while x.saturating_mul(x) > n {
        x -= 1;
    }
    x
}

// ── Builder: Construct QualifiedMetricArtifact + Query From Real Learned Model ─

pub struct PreparedCalibrationBundle {
    pub metric: QualifiedMetricArtifact,
    pub cal_states_q12: Vec<Vec<i64>>,
    pub g_q12: Vec<Vec<i64>>,
    pub g_inv_q12: Vec<Vec<i64>>,
    pub e_q12: Vec<Vec<i64>>,
    pub lam_q12: Vec<i64>,
    pub fit_can: VisitCalibrationFit,
    pub fit_gauged: VisitCalibrationFit,
    pub g_f: MatF,
    pub g_inv_f: MatF,
}

pub fn prepare_learned_calibration_bundle(
    model_id: &str,
    checkpoint_blake3: &str,
    cal_split_blake3: &str,
    eval_split_blake3: &str,
    cell_can: &FrozenCell,
    cell_gauged: &FrozenCell,
    cal_items: &[CalItem],
    visit_index: usize,
    estimator: MetricEstimatorKind,
    regularization_alpha: f64,
    boot_seed_base: u64,
) -> PreparedCalibrationBundle {
    let fits_can = calibrate_model_readout_blind(cell_can, cal_items, boot_seed_base);
    let fits_g = calibrate_model_readout_blind(cell_gauged, cal_items, boot_seed_base);
    let fit_can = fits_can[&visit_index].clone();
    let fit_g = fits_g[&visit_index].clone();

    let cal_states_q12 = quantize_mat_q12(&fit_can.h_cal);
    let cal_states_blake3 = blake3_domain_hex(DOMAIN_CAL_STATES, &cal_states_q12);

    // Exact sample covariance of the quantized Q12 calibration states (so Phase A R1CS matches to 0.5 ULP!)
    let n = cal_states_q12.len();
    let d = fit_can.state_dim;
    let mut mu_sum = vec![0i128; d];
    for row in &cal_states_q12 {
        for c in 0..d {
            mu_sum[c] += row[c] as i128;
        }
    }
    let k_cov = (n as i128) * (n as i128) * ((n - 1) as i128) * 256i128; // S_h^2 / S_sig = 2^24 / 2^16 = 256
    let half_k = k_cov / 2;
    let mut sigma_1_q16 = vec![vec![0i64; d]; d];
    for a in 0..d {
        for b in a..d {
            let mut acc = 0i128;
            for i in 0..n {
                let da = (n as i128) * (cal_states_q12[i][a] as i128) - mu_sum[a];
                let db = (n as i128) * (cal_states_q12[i][b] as i128) - mu_sum[b];
                acc += da * db;
            }
            let q = (acc + half_k).div_euclid(k_cov) as i64;
            sigma_1_q16[a][b] = q;
            sigma_1_q16[b][a] = q;
        }
    }

    let g_q12 = quantize_mat_q12(&cell_gauged.g);
    let g_inv_q12 = quantize_mat_q12(&cell_gauged.g_inv);
    let s1_f = dequantize_mat_q16(&sigma_1_q16);
    let g_f = dequantize_mat_q12(&g_q12);
    let g_inv_f = dequantize_mat_q12(&g_inv_q12);
    let s2_f = mat_mul(&g_f, &mat_mul(&s1_f, &mat_t(&g_f)));
    let sigma_2_q16 = quantize_mat_q16(&s2_f);

    let sigma_supp_1_q16 = quantize_mat_q16(&fit_can.sigma_supp);
    let sigma_supp_2_q16 = quantize_mat_q16(&mat_mul(
        &g_f,
        &mat_mul(&dequantize_mat_q16(&sigma_supp_1_q16), &mat_t(&g_f)),
    ));

    let e_q12 = quantize_mat_q12(&fit_can.e_supp);
    let lam_q12: Vec<i64> = fit_can
        .lam_supp
        .iter()
        .map(|&l| q12_round(l).max(1))
        .collect();

    // Measure tight reconstruction residual |E_q12 diag(lam_q12) E_q12^T - Sigma_1_q16 * 2^8|
    let r = lam_q12.len();
    let mut max_supp_err = 0u64;
    let s_e = Q12_SCALE as i128;
    let half_e = s_e / 2;
    let mut u_q12 = vec![vec![0i128; r]; d];
    for i in 0..d {
        for k in 0..r {
            u_q12[i][k] = ((e_q12[i][k] as i128) * (lam_q12[k] as i128) + half_e).div_euclid(s_e);
        }
    }
    for i in 0..d {
        for j in 0..d {
            let mut acc = 0i128;
            for k in 0..r {
                acc += u_q12[i][k] * (e_q12[j][k] as i128);
            }
            let target = (sigma_1_q16[i][j] as i128) * 256i128;
            let err = (acc - target).unsigned_abs() as u64;
            if err > max_supp_err {
                max_supp_err = err;
            }
        }
    }
    // Add modest safety cushion (min 2^12 in Q24 = 2.4e-4)
    let supp_recon_tol_q24 = (max_supp_err + 256).max(4096);

    // Measure tight contravariant transport residual |Z_q16 G_q12^T - Sigma_2_q16 * 2^12|
    let mut z_q16 = vec![vec![0i128; d]; d];
    for i in 0..d {
        for j in 0..d {
            let mut acc = 0i128;
            for k in 0..d {
                acc += (g_q12[i][k] as i128) * (sigma_1_q16[k][j] as i128);
            }
            z_q16[i][j] = (acc + half_e).div_euclid(s_e);
        }
    }
    let mut max_tr_err = 0u64;
    for i in 0..d {
        for j in 0..d {
            let mut acc = 0i128;
            for k in 0..d {
                acc += z_q16[i][k] * (g_q12[j][k] as i128);
            }
            let target = (sigma_2_q16[i][j] as i128) * s_e;
            let err = (acc - target).unsigned_abs() as u64;
            if err > max_tr_err {
                max_tr_err = err;
            }
        }
    }
    let transport_tol_q28 = (max_tr_err + 512).max(4096);

    let (c_reach_1_q16, c_reach_2_q16) = if regularization_alpha > 0.0
        || estimator == MetricEstimatorKind::COVARIANT_BLEND_SIGMA_CTRL
    {
        let c1 = quantize_mat_q16(&fit_can.c_reach);
        let c2 = quantize_mat_q16(&mat_mul(&g_f, &mat_mul(&dequantize_mat_q16(&c1), &mat_t(&g_f))));
        (Some(c1), Some(c2))
    } else {
        (None, None)
    };

    let cond_full_q16 = if fit_can.cond_full.is_finite() {
        q16_ceil_u64(fit_can.cond_full)
    } else {
        u64::MAX / 4 // explicit sentinel for infinite condition number (rank-deficient!)
    };
    let cond_supp_q16 = if fit_can.cond_supp.is_finite() {
        q16_ceil_u64(fit_can.cond_supp)
    } else {
        u64::MAX / 4
    };

    let provenance = CalibrationProvenanceSpec {
        schema_version: PROVENANCE_SCHEMA_VERSION.to_string(),
        model_id: model_id.to_string(),
        arch: cell_can.arch.clone(),
        checkpoint_blake3: checkpoint_blake3.to_string(),
        calibration_split_blake3: cal_split_blake3.to_string(),
        eval_split_blake3: eval_split_blake3.to_string(),
        visit_index,
        n_cal_roots: fit_can.n_cal,
        readout_blind_attested: true,
        estimator,
        regularization_alpha_q16: q16_ceil_u64(regularization_alpha),
        rel_support_tol_q16: q16_ceil_u64(1e-4).max(1),
        n_boot: fit_can.boot_indices.len(),
        boot_seed: boot_seed_base + visit_index as u64,
        ci_alpha_q16: q16_ceil_u64(0.05),
        uncertainty_assumptions: "i.i.d. readout-blind calibration roots; finite-sample bootstrap/Weyl CI + local Taylor remainder; behavioral correctness is external".to_string(),
    };

    let metric = QualifiedMetricArtifact {
        provenance,
        state_dim: d,
        numerical_rank: fit_can.numerical_rank,
        supported_rank: fit_can.supported_rank,
        cond_full_q16,
        cond_supp_q16,
        sigma_1_q16,
        sigma_2_q16,
        sigma_supp_1_q16,
        sigma_supp_2_q16,
        c_reach_1_q16,
        c_reach_2_q16,
        supp_recon_tol_q24,
        transport_tol_q28,
        calibration_states_q12_blake3: cal_states_blake3,
        behavioral_relevance_disclosure: BEHAVIORAL_RELEVANCE_DISCLOSURE.to_string(),
    };

    PreparedCalibrationBundle {
        metric,
        cal_states_q12,
        g_q12,
        g_inv_q12,
        e_q12,
        lam_q12,
        fit_can,
        fit_gauged: fit_g,
        g_f,
        g_inv_f,
    }
}

pub fn build_query_from_eval_seq(
    query_id: &str,
    bundle: &PreparedCalibrationBundle,
    cell_can: &FrozenCell,
    seq: &[usize],
    cut_visit_1idx: usize,
    horizon_steps: usize,
    mode: QualificationMode,
    rho: f64,
    obs_threshold: f64,
    use_weyl_strict: bool,
    forced_delta_h: Option<&[f64]>,
) -> (AmortizedQueryStatement, f64, ProvenanceVerdict) {
    let ro = cell_can.rollout(seq);
    let end_idx = (cut_visit_1idx + horizon_steps).min(ro.jhs.len());
    let o_del_1 = delayed_obs_operator(cell_can, &ro.jhs[..end_idx], cut_visit_1idx, true);
    let o_del_2 = mat_mul(&o_del_1, &bundle.g_inv_f);
    let c_vis_1 = cell_can.w_vis.clone();
    let c_vis_2 = mat_vec(&mat_t(&bundle.g_inv_f), &c_vis_1);

    let blend_alpha = bundle.metric.provenance.regularization_alpha_q16 as f64 / Q16_SCALE as f64;
    let obs_ci =
        compute_contravariant_dark_observability_ci(&o_del_1, &c_vis_1, &bundle.fit_can, blend_alpha, 0.05);

    let h_cut = &ro.hs[cut_visit_1idx - 1];
    let delta_h: Vec<f64> = if let Some(dh) = forced_delta_h {
        dh.to_vec()
    } else {
        h_cut
            .iter()
            .zip(bundle.fit_can.mean_h.iter())
            .map(|(a, b)| a - b)
            .collect()
    };
    let (_maha, leak_rel) = intrinsic_supported_distance_and_leakage(&delta_h, &bundle.fit_can);

    let suffix_ops = &seq[cut_visit_1idx..end_idx];
    let (l_m, h_m, l_q) =
        estimate_local_intrinsic_lip_hess(cell_can, h_cut, suffix_ops, &bundle.fit_can, rho);
    let (rem_over_rho, max_readout_err) =
        propagate_nonlinear_rem_over_rho(l_m, h_m, l_q, rho, suffix_ops.len(), 0.0, 0.0);

    let cal_ci_radius = if use_weyl_strict {
        (obs_ci.lam_dark_top - obs_ci.combined_lam_ci[0]).max(0.0)
    } else {
        (obs_ci.lam_dark_top - obs_ci.boot_ci95[0]).max(0.0)
    };
    let observed_margin = ro.del_logit.abs();

    let unc = QueryUncertaintyEnvelope {
        cal_ci_radius_q16: q16_ceil_u64(cal_ci_radius),
        reg_bias_q16: q16_ceil_u64(obs_ci.reg_bias_bound),
        nonlinear_rem_over_rho_q16: q16_ceil_u64(rem_over_rho),
        unsupported_leakage_q16: q16_ceil_u64(leak_rel),
        leakage_tol_q16: q16_floor_u64(0.15),
        obs_threshold_q16: q16_ceil_u64(obs_threshold),
        decision_margin_q16: q16_floor_u64(observed_margin),
        readout_err_total_q16: q16_ceil_u64(max_readout_err),
        cond_strict_max_q16: q16_floor_u64(10_000.0),
    };

    let mut stmt = AmortizedQueryStatement {
        schema_version: PROVENANCE_SCHEMA_VERSION.to_string(),
        query_id: query_id.to_string(),
        qualified_metric_blake3: bundle.metric.blake3_hex(),
        mode,
        state_dim: bundle.metric.state_dim,
        out_dim: o_del_1.len(),
        c_vis_1_q12: c_vis_1.iter().map(|&v| q12_round(v)).collect(),
        c_vis_2_q12: c_vis_2.iter().map(|&v| q12_round(v)).collect(),
        o_del_1_q12: quantize_mat_q12(&o_del_1),
        o_del_2_q12: quantize_mat_q12(&o_del_2),
        uncertainty: unc,
        claimed_verdict_enum: 2,
        behavioral_relevance_disclosure: BEHAVIORAL_RELEVANCE_DISCLOSURE.to_string(),
    };

    let lam_top_q16 = q16_floor_u64(obs_ci.lam_dark_top);
    let (verdict, _) =
        evaluate_query_tristate_classical(&bundle.metric, &stmt, lam_top_q16, !obs_ci.degenerate_visible);
    stmt.claimed_verdict_enum = verdict.to_whir_enum();
    (stmt, obs_ci.lam_dark_top, verdict)
}

// ── Regime 1: Ordinary Independent Replay Verifier ───────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplayVerificationReport {
    pub verdict: ProvenanceVerdict,
    pub pillars: FourPillarAssessment,
    pub calibration_replay_us: u128,
    pub query_replay_us: u128,
    pub max_sigma_diff: f64,
    pub lam_dark_top: f64,
    pub reasons: Vec<String>,
}

pub fn verify_via_independent_replay(
    cell_can: &FrozenCell,
    cell_gauged: &FrozenCell,
    cal_items: &[CalItem],
    claimed_metric: &QualifiedMetricArtifact,
    query: &AmortizedQueryStatement,
    eval_seq: &[usize],
    cut_visit_1idx: usize,
    horizon_steps: usize,
    rho: f64,
) -> ReplayVerificationReport {
    let t0 = Instant::now();
    if let Err((v, msg)) = check_provenance_policy(&claimed_metric.provenance) {
        return ReplayVerificationReport {
            verdict: v,
            pillars: FourPillarAssessment {
                verification_regime: "REGIME_1_INDEPENDENT_REPLAY".to_string(),
                proof_valid: None,
                proof_trust_note: "No cryptographic proof; direct deterministic replay".to_string(),
                numerically_valid: false,
                provenance_bound: false,
                behavioral_relevance_status: BEHAVIORAL_RELEVANCE_DISCLOSURE.to_string(),
                behavioral_relevance_note: "Behavioral correctness is never implied by replay of calibration geometry".to_string(),
            },
            calibration_replay_us: t0.elapsed().as_micros(),
            query_replay_us: 0,
            max_sigma_diff: f64::INFINITY,
            lam_dark_top: 0.0,
            reasons: vec![msg],
        };
    }

    let fits_can = calibrate_model_readout_blind(
        cell_can,
        cal_items,
        claimed_metric
            .provenance
            .boot_seed
            .saturating_sub(claimed_metric.provenance.visit_index as u64),
    );
    let fit = &fits_can[&claimed_metric.provenance.visit_index];
    let claimed_s1 = dequantize_mat_q16(&claimed_metric.sigma_1_q16);
    let max_sigma_diff = mat_max_abs_diff(&fit.sigma, &claimed_s1);
    let cal_us = t0.elapsed().as_micros();

    let t1 = Instant::now();
    let ro_can = cell_can.rollout(eval_seq);
    let ro_g = cell_gauged.rollout(eval_seq);
    let end_idx = (cut_visit_1idx + horizon_steps).min(ro_can.jhs.len());
    let o1 = delayed_obs_operator(cell_can, &ro_can.jhs[..end_idx], cut_visit_1idx, true);
    let o2 = delayed_obs_operator(cell_gauged, &ro_g.jhs[..end_idx], cut_visit_1idx, true);
    let o_tr_err = mat_max_abs_diff(&mat_mul(&o1, &cell_gauged.g_inv), &o2);

    let blend_alpha = claimed_metric.provenance.regularization_alpha_q16 as f64 / Q16_SCALE as f64;
    let obs_ci = compute_contravariant_dark_observability_ci(&o1, &cell_can.w_vis, fit, blend_alpha, 0.05);
    let _ = rho;
    let lam_top_q16 = q16_floor_u64(obs_ci.lam_dark_top);
    let (mut verdict, mut reasons) = evaluate_query_tristate_classical(
        claimed_metric,
        query,
        lam_top_q16,
        !obs_ci.degenerate_visible,
    );
    let num_ok = max_sigma_diff < 5e-3 && o_tr_err < 1e-8;
    if !num_ok {
        verdict = ProvenanceVerdict::REJECT_INCONSISTENT_METRIC_TRANSPORT;
        reasons.push(format!(
            "replay mismatch: max_sigma_diff={max_sigma_diff:.3e}, o_tr_err={o_tr_err:.3e}"
        ));
    }
    let q_us = t1.elapsed().as_micros();

    ReplayVerificationReport {
        verdict,
        pillars: FourPillarAssessment {
            verification_regime: "REGIME_1_INDEPENDENT_REPLAY".to_string(),
            proof_valid: None,
            proof_trust_note: "No SNARK/WHIR proof; verifier re-executed full calibration & query rollouts directly".to_string(),
            numerically_valid: num_ok,
            provenance_bound: num_ok && !verdict.is_reject(),
            behavioral_relevance_status: BEHAVIORAL_RELEVANCE_DISCLOSURE.to_string(),
            behavioral_relevance_note: "Calibration geometry certifies local stability only, not task correctness".to_string(),
        },
        calibration_replay_us: cal_us,
        query_replay_us: q_us,
        max_sigma_diff,
        lam_dark_top: obs_ci.lam_dark_top,
        reasons,
    }
}

// ── Regime 2: Ed25519 Signed Measurement Receipts ────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SignedMetricReceipt {
    pub schema_version: String,
    pub signature_scheme: String,
    pub trust_model: String,
    pub signer_verifying_key_hex: String,
    pub metric: QualifiedMetricArtifact,
    pub metric_blake3: String,
    pub signature_hex: String,
    pub sign_elapsed_us: u128,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SignedQueryReceipt {
    pub schema_version: String,
    pub signature_scheme: String,
    pub trust_model: String,
    pub signer_verifying_key_hex: String,
    pub query: AmortizedQueryStatement,
    pub lam_out_top_q16: u64,
    pub visible_var_pos: bool,
    pub query_blake3: String,
    pub signature_hex: String,
    pub sign_elapsed_us: u128,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SignedCheckReport {
    pub verdict: ProvenanceVerdict,
    pub signature_valid: bool,
    pub pillars: FourPillarAssessment,
    pub receipt_bytes: usize,
    pub verify_elapsed_us: u128,
    pub reasons: Vec<String>,
}

pub fn deterministic_ed25519_signing_key(seed_label: &str) -> SigningKey {
    let h = blake3::hash(seed_label.as_bytes());
    SigningKey::from_bytes(h.as_bytes())
}

pub fn sign_qualified_metric_ed25519(
    signing_key: &SigningKey,
    metric: &QualifiedMetricArtifact,
) -> SignedMetricReceipt {
    let t0 = Instant::now();
    let metric_blake3 = metric.blake3_hex();
    let mut msg = Vec::new();
    msg.extend_from_slice(DOMAIN_ED25519_METRIC.as_bytes());
    msg.extend_from_slice(metric_blake3.as_bytes());
    let sig: Signature = signing_key.sign(&msg);
    SignedMetricReceipt {
        schema_version: SIGNED_METRIC_SCHEMA_VERSION.to_string(),
        signature_scheme: "RFC8032-Ed25519 (ed25519-dalek)".to_string(),
        trust_model: "TRUSTED_ATTESTER_SIGNATURE_ONLY_NO_MATH_PROOF".to_string(),
        signer_verifying_key_hex: hex::encode(signing_key.verifying_key().to_bytes()),
        metric: metric.clone(),
        metric_blake3,
        signature_hex: hex::encode(sig.to_bytes()),
        sign_elapsed_us: t0.elapsed().as_micros(),
    }
}

pub fn verify_signed_qualified_metric_ed25519(
    expected_vk: &VerifyingKey,
    receipt: &SignedMetricReceipt,
) -> SignedCheckReport {
    let t0 = Instant::now();
    let receipt_bytes = serde_json::to_vec(receipt).map(|b| b.len()).unwrap_or(0);
    let mut reasons = Vec::new();
    let mut sig_ok = true;

    if receipt.schema_version != SIGNED_METRIC_SCHEMA_VERSION {
        sig_ok = false;
        reasons.push("invalid signed metric receipt schema_version".to_string());
    }
    if receipt.signer_verifying_key_hex != hex::encode(expected_vk.to_bytes()) {
        sig_ok = false;
        reasons.push("signer verifying key mismatch".to_string());
    }
    let recomputed = receipt.metric.blake3_hex();
    if recomputed != receipt.metric_blake3 {
        sig_ok = false;
        reasons.push("metric BLAKE3 digest mismatch".to_string());
    }
    let sig_bytes = hex::decode(&receipt.signature_hex).unwrap_or_default();
    if sig_bytes.len() != 64 {
        sig_ok = false;
        reasons.push("malformed Ed25519 signature length".to_string());
    } else {
        let arr: [u8; 64] = sig_bytes.try_into().unwrap();
        let sig = Signature::from_bytes(&arr);
        let mut msg = Vec::new();
        msg.extend_from_slice(DOMAIN_ED25519_METRIC.as_bytes());
        msg.extend_from_slice(receipt.metric_blake3.as_bytes());
        if expected_vk.verify(&msg, &sig).is_err() {
            sig_ok = false;
            reasons.push("Ed25519 signature verification failed".to_string());
        }
    }

    let (verdict, prov_ok) = if !sig_ok {
        (ProvenanceVerdict::REJECT_SIGNATURE_INVALID, false)
    } else if let Err((v, msg)) = check_provenance_policy(&receipt.metric.provenance) {
        reasons.push(msg);
        (v, false)
    } else {
        (ProvenanceVerdict::ACCEPT_CERTIFIED_INTRINSIC, true)
    };

    SignedCheckReport {
        verdict,
        signature_valid: sig_ok,
        pillars: FourPillarAssessment {
            verification_regime: "REGIME_2_ED25519_SIGNED_RECEIPT".to_string(),
            proof_valid: None,
            proof_trust_note: "Ed25519 authenticates attester identity only; verifies ZERO covariance or gauge algebra".to_string(),
            numerically_valid: prov_ok,
            provenance_bound: sig_ok && prov_ok,
            behavioral_relevance_status: BEHAVIORAL_RELEVANCE_DISCLOSURE.to_string(),
            behavioral_relevance_note: "Signed attestation never certifies external behavioral correctness".to_string(),
        },
        receipt_bytes,
        verify_elapsed_us: t0.elapsed().as_micros(),
        reasons,
    }
}

pub fn sign_query_receipt_ed25519(
    signing_key: &SigningKey,
    query: &AmortizedQueryStatement,
    lam_out_top_q16: u64,
    visible_var_pos: bool,
) -> SignedQueryReceipt {
    let t0 = Instant::now();
    let query_blake3 = query.blake3_hex();
    let mut msg = Vec::new();
    msg.extend_from_slice(DOMAIN_ED25519_QUERY.as_bytes());
    msg.extend_from_slice(query_blake3.as_bytes());
    msg.extend_from_slice(&lam_out_top_q16.to_le_bytes());
    msg.push(u8::from(visible_var_pos));
    let sig: Signature = signing_key.sign(&msg);
    SignedQueryReceipt {
        schema_version: SIGNED_QUERY_SCHEMA_VERSION.to_string(),
        signature_scheme: "RFC8032-Ed25519 (ed25519-dalek)".to_string(),
        trust_model: "TRUSTED_ATTESTER_SIGNATURE_ONLY_NO_MATH_PROOF".to_string(),
        signer_verifying_key_hex: hex::encode(signing_key.verifying_key().to_bytes()),
        query: query.clone(),
        lam_out_top_q16,
        visible_var_pos,
        query_blake3,
        signature_hex: hex::encode(sig.to_bytes()),
        sign_elapsed_us: t0.elapsed().as_micros(),
    }
}

pub fn verify_signed_query_receipt_ed25519(
    expected_vk: &VerifyingKey,
    metric: &QualifiedMetricArtifact,
    receipt: &SignedQueryReceipt,
) -> SignedCheckReport {
    let t0 = Instant::now();
    let receipt_bytes = serde_json::to_vec(receipt).map(|b| b.len()).unwrap_or(0);
    let mut reasons = Vec::new();
    let mut sig_ok = true;

    if receipt.schema_version != SIGNED_QUERY_SCHEMA_VERSION {
        sig_ok = false;
        reasons.push("invalid signed query receipt schema_version".to_string());
    }
    if receipt.signer_verifying_key_hex != hex::encode(expected_vk.to_bytes()) {
        sig_ok = false;
        reasons.push("signer verifying key mismatch".to_string());
    }
    if receipt.query.blake3_hex() != receipt.query_blake3 {
        sig_ok = false;
        reasons.push("query BLAKE3 digest mismatch".to_string());
    }
    let sig_bytes = hex::decode(&receipt.signature_hex).unwrap_or_default();
    if sig_bytes.len() != 64 {
        sig_ok = false;
        reasons.push("malformed Ed25519 signature length".to_string());
    } else {
        let arr: [u8; 64] = sig_bytes.try_into().unwrap();
        let sig = Signature::from_bytes(&arr);
        let mut msg = Vec::new();
        msg.extend_from_slice(DOMAIN_ED25519_QUERY.as_bytes());
        msg.extend_from_slice(receipt.query_blake3.as_bytes());
        msg.extend_from_slice(&receipt.lam_out_top_q16.to_le_bytes());
        msg.push(u8::from(receipt.visible_var_pos));
        if expected_vk.verify(&msg, &sig).is_err() {
            sig_ok = false;
            reasons.push("Ed25519 query signature verification failed".to_string());
        }
    }

    let (verdict, extra_reasons) = if !sig_ok {
        (ProvenanceVerdict::REJECT_SIGNATURE_INVALID, Vec::new())
    } else {
        evaluate_query_tristate_classical(
            metric,
            &receipt.query,
            receipt.lam_out_top_q16,
            receipt.visible_var_pos,
        )
    };
    reasons.extend(extra_reasons);
    let prov_ok = sig_ok && !verdict.is_reject();

    SignedCheckReport {
        verdict,
        signature_valid: sig_ok,
        pillars: FourPillarAssessment {
            verification_regime: "REGIME_2_ED25519_SIGNED_RECEIPT".to_string(),
            proof_valid: None,
            proof_trust_note: "Ed25519 authenticates attester identity only; verifies ZERO Schur/output-space algebra".to_string(),
            numerically_valid: prov_ok,
            provenance_bound: prov_ok,
            behavioral_relevance_status: BEHAVIORAL_RELEVANCE_DISCLOSURE.to_string(),
            behavioral_relevance_note: "Signed attestation never certifies external behavioral correctness".to_string(),
        },
        receipt_bytes,
        verify_elapsed_us: t0.elapsed().as_micros(),
        reasons,
    }
}
