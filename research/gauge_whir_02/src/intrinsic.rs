use std::collections::BTreeMap;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::rat::{
    dot, eye, mat_det_and_inv, mat_mul, mat_shape, mat_transpose, mat_vec, MatQ, Rat, VecQ,
};

// ── Domain Separators & Schema Constants (matching BPD-PKNT-GAUGE-02) ───

pub const CERT_SCHEMA_VERSION: &str = "bpd-pknt-gauge-02-intrinsic/v1";
pub const DOMAIN_CERT_ROOT: &str = "BPD-PKNT-GAUGE-02/INTRINSIC-CERT/V1";
pub const DOMAIN_CIRCUIT: &str = "BPD-PKNT-GAUGE-02/CIRCUIT/V1";
pub const DOMAIN_METRIC: &str = "BPD-PKNT-GAUGE-02/METRIC/V1";
pub const DOMAIN_GRAMIAN: &str = "BPD-PKNT-GAUGE-02/GRAMIAN/V1";
pub const DOMAIN_WITNESS: &str = "BPD-PKNT-GAUGE-02/WITNESS/V1";

pub const ALLOWED_METRIC_SOURCES: [&str; 3] =
    ["input_anchored", "task_covariance", "controllability"];

pub fn metric_source_to_id(s: &str) -> u8 {
    match s {
        "input_anchored" => 1,
        "task_covariance" => 2,
        "controllability" => 3,
        _ => 0,
    }
}

pub fn metric_id_to_source(id: u8) -> Option<&'static str> {
    match id {
        1 => Some("input_anchored"),
        2 => Some("task_covariance"),
        3 => Some("controllability"),
        _ => None,
    }
}

// ── Domain-Separated BLAKE3 Canonical Hashing ────────────────────────────

/// Serialize any `Serialize` value into compact sorted-key UTF-8 JSON matching Python's
/// `json.dumps(..., sort_keys=True, separators=(",", ":"), ensure_ascii=True)`.
pub fn canonical_json_bytes<T: Serialize>(value: &T) -> Vec<u8> {
    let v = serde_json::to_value(value).expect("serializable to serde_json::Value");
    serde_json::to_vec(&v).expect("canonical JSON bytes")
}

/// Domain-separated BLAKE3 digest using `Hasher::new_derive_key(domain)`, matching
/// Python `blake3.blake3(derive_key_context=domain)` byte-for-byte.
pub fn blake3_derive_hex(domain: &str, bytes: &[u8]) -> String {
    let mut h = blake3::Hasher::new_derive_key(domain);
    h.update(bytes);
    h.finalize().to_hex().to_string()
}

pub fn blake3_json_hex<T: Serialize>(domain: &str, value: &T) -> String {
    blake3_derive_hex(domain, &canonical_json_bytes(value))
}

// ── Core Data Structures ─────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IntrinsicMode {
    LinearExact,
    NonlinearEnclosure,
}

impl IntrinsicMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            IntrinsicMode::LinearExact => "linear_exact",
            IntrinsicMode::NonlinearEnclosure => "nonlinear_enclosure",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IntrinsicActivation {
    Linear,
    OddCubic,
    Tanh,
}

impl IntrinsicActivation {
    pub fn as_str(&self) -> &'static str {
        match self {
            IntrinsicActivation::Linear => "linear",
            IntrinsicActivation::OddCubic => "odd_cubic",
            IntrinsicActivation::Tanh => "tanh",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IntrinsicBlock {
    #[serde(rename = "W_in")]
    pub w_in: MatQ,
    pub b_in: VecQ,
    #[serde(rename = "W_out")]
    pub w_out: MatQ,
    pub b_out: VecQ,
    #[serde(rename = "B_inp")]
    pub b_inp: MatQ,
    pub alpha_res: Rat,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IntrinsicCircuit {
    pub family: String,
    pub state_dim: usize,
    pub hidden_dim: usize,
    pub input_dim: usize,
    pub activation: IntrinsicActivation,
    pub schedule: Vec<String>,
    pub blocks: BTreeMap<String, IntrinsicBlock>,
    #[serde(rename = "E_in")]
    pub e_in: MatQ,
    pub r: VecQ,
    pub rb: Rat,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisitBlockGauge {
    pub block_id: String,
    pub perm: Vec<usize>,
    pub scales: VecQ,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IntrinsicWitness {
    #[serde(rename = "G")]
    pub g: MatQ,
    #[serde(rename = "G_inv")]
    pub g_inv: MatQ,
    pub visit_block_gauges: Vec<VisitBlockGauge>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NonlinearBounds {
    pub nominal_input: VecQ,
    pub ellipsoid_radius: Rat,
    pub domain_tube_radius: Rat,
    pub eps_quant: Rat,
    pub eps_q_quant: Rat,
    pub obs_threshold: Rat,
    pub decision_margin: Rat,
    #[serde(default = "default_eig_tol")]
    pub eig_tol: Rat,
}

fn default_eig_tol() -> Rat {
    Rat::new(1, 1_000_000)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CertificateCommitments {
    pub circuit_1_blake3: String,
    pub circuit_2_blake3: String,
    pub metric_1_blake3: String,
    pub metric_2_blake3: String,
    pub gramian_1_blake3: String,
    pub gramian_2_blake3: String,
    pub witness_blake3: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IntrinsicCertificate {
    pub schema_version: String,
    pub mode: IntrinsicMode,
    pub metric_source: String,
    pub circuit_1: IntrinsicCircuit,
    pub circuit_2: IntrinsicCircuit,
    pub metric_1: MatQ,
    pub metric_2: MatQ,
    pub gramian_1: MatQ,
    pub gramian_2: MatQ,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gramian_tol: Option<Rat>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nonlinear_bounds: Option<NonlinearBounds>,
    pub witness: IntrinsicWitness,
    pub commitments: CertificateCommitments,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[allow(non_camel_case_types)]
pub enum IntrinsicVerdict {
    ACCEPT_INTRINSIC_EXACT,
    ACCEPT_INTRINSIC_NONLINEAR,
    UNKNOWN_NON_IDENTIFIABLE_SUBSPACE,
    UNKNOWN_DOMAIN_EXITED,
    UNKNOWN_ENCLOSURE_AMBIGUOUS,
    UNKNOWN_MARGIN_UNRESOLVED,
    REJECT_INCOMPLETE_EVIDENCE,
    REJECT_CIRCULAR_METRIC,
    REJECT_INVALID_SYMMETRY,
    REJECT_DIAGONAL_CONSISTENCY,
    REJECT_RECONSTRUCTION_MISMATCH,
    REJECT_INDEFINITE_METRIC,
    REJECT_DEGENERATE_METRIC_UNBOUNDED,
    REJECT_INCONSISTENT_METRIC_TRANSPORT,
    REJECT_GRAMIAN_MISMATCH,
    REJECT_COMMITMENT_MISMATCH,
    REJECT_CRYPTO_PROOF_INVALID,
}

impl IntrinsicVerdict {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::ACCEPT_INTRINSIC_EXACT => "ACCEPT_INTRINSIC_EXACT",
            Self::ACCEPT_INTRINSIC_NONLINEAR => "ACCEPT_INTRINSIC_NONLINEAR",
            Self::UNKNOWN_NON_IDENTIFIABLE_SUBSPACE => "UNKNOWN_NON_IDENTIFIABLE_SUBSPACE",
            Self::UNKNOWN_DOMAIN_EXITED => "UNKNOWN_DOMAIN_EXITED",
            Self::UNKNOWN_ENCLOSURE_AMBIGUOUS => "UNKNOWN_ENCLOSURE_AMBIGUOUS",
            Self::UNKNOWN_MARGIN_UNRESOLVED => "UNKNOWN_MARGIN_UNRESOLVED",
            Self::REJECT_INCOMPLETE_EVIDENCE => "REJECT_INCOMPLETE_EVIDENCE",
            Self::REJECT_CIRCULAR_METRIC => "REJECT_CIRCULAR_METRIC",
            Self::REJECT_INVALID_SYMMETRY => "REJECT_INVALID_SYMMETRY",
            Self::REJECT_DIAGONAL_CONSISTENCY => "REJECT_DIAGONAL_CONSISTENCY",
            Self::REJECT_RECONSTRUCTION_MISMATCH => "REJECT_RECONSTRUCTION_MISMATCH",
            Self::REJECT_INDEFINITE_METRIC => "REJECT_INDEFINITE_METRIC",
            Self::REJECT_DEGENERATE_METRIC_UNBOUNDED => "REJECT_DEGENERATE_METRIC_UNBOUNDED",
            Self::REJECT_INCONSISTENT_METRIC_TRANSPORT => "REJECT_INCONSISTENT_METRIC_TRANSPORT",
            Self::REJECT_GRAMIAN_MISMATCH => "REJECT_GRAMIAN_MISMATCH",
            Self::REJECT_COMMITMENT_MISMATCH => "REJECT_COMMITMENT_MISMATCH",
            Self::REJECT_CRYPTO_PROOF_INVALID => "REJECT_CRYPTO_PROOF_INVALID",
        }
    }

    pub fn is_accept(&self) -> bool {
        matches!(
            self,
            Self::ACCEPT_INTRINSIC_EXACT | Self::ACCEPT_INTRINSIC_NONLINEAR
        )
    }

    pub fn is_unknown(&self) -> bool {
        matches!(
            self,
            Self::UNKNOWN_NON_IDENTIFIABLE_SUBSPACE
                | Self::UNKNOWN_DOMAIN_EXITED
                | Self::UNKNOWN_ENCLOSURE_AMBIGUOUS
                | Self::UNKNOWN_MARGIN_UNRESOLVED
        )
    }

    pub fn is_reject(&self) -> bool {
        !self.is_accept() && !self.is_unknown()
    }

    /// Coarse tri-state enum from `whir_interface_spec.json` (`1=ACCEPT_EXACT, 2=ACCEPT_NONLINEAR, 3=UNKNOWN`).
    pub fn to_whir_enum(&self) -> u8 {
        match self {
            Self::ACCEPT_INTRINSIC_EXACT => 1,
            Self::ACCEPT_INTRINSIC_NONLINEAR => 2,
            Self::UNKNOWN_NON_IDENTIFIABLE_SUBSPACE
            | Self::UNKNOWN_DOMAIN_EXITED
            | Self::UNKNOWN_ENCLOSURE_AMBIGUOUS
            | Self::UNKNOWN_MARGIN_UNRESOLVED => 3,
            _ => 0,
        }
    }
}

// ── Exact Rational Linear Algebra Extensions ─────────────────────────────

pub fn mat_add(a: &MatQ, b: &MatQ) -> MatQ {
    a.iter()
        .zip(b.iter())
        .map(|(ra, rb)| ra.iter().zip(rb.iter()).map(|(x, y)| x + y).collect())
        .collect()
}

/// Entrywise max absolute difference `max_{i,j} |A_{ij} - B_{ij}|` (matches Python `mat_linf_diff`).
pub fn mat_entry_max_diff(a: &MatQ, b: &MatQ) -> Rat {
    let mut best = Rat::zero();
    for (ra, rb) in a.iter().zip(b.iter()) {
        for (x, y) in ra.iter().zip(rb.iter()) {
            let d = (x - y).abs();
            if d > best {
                best = d;
            }
        }
    }
    best
}

pub fn mat_is_symmetric(m: &MatQ) -> bool {
    let Some((r, c)) = mat_shape(m) else {
        return false;
    };
    if r != c || r == 0 {
        return false;
    }
    for i in 0..r {
        for j in (i + 1)..r {
            if m[i][j] != m[j][i] {
                return false;
            }
        }
    }
    true
}

/// Exact rational nullspace basis for `ker(A)` via RREF (matches Python `exact_nullspace` order).
pub fn exact_nullspace(a: &MatQ) -> Vec<VecQ> {
    let Some((m, n)) = mat_shape(a) else {
        return Vec::new();
    };
    if m == 0 {
        return eye(n);
    }
    let mut mat = a.clone();
    let mut piv_cols = Vec::new();
    let mut row = 0usize;
    for col in 0..n {
        if row >= m {
            break;
        }
        let Some(piv) = (row..m).find(|&r| !mat[r][col].is_zero()) else {
            continue;
        };
        mat.swap(row, piv);
        let pv_inv = mat[row][col].inv().expect("nonzero pivot");
        for j in 0..n {
            mat[row][j] = &mat[row][j] * &pv_inv;
        }
        for r in 0..m {
            if r != row && !mat[r][col].is_zero() {
                let fac = mat[r][col].clone();
                for j in 0..n {
                    let sub = &fac * &mat[row][j];
                    mat[r][j] = &mat[r][j] - &sub;
                }
            }
        }
        piv_cols.push(col);
        row += 1;
    }
    let free_cols: Vec<usize> = (0..n).filter(|c| !piv_cols.contains(c)).collect();
    let mut basis = Vec::with_capacity(free_cols.len());
    for fc in free_cols {
        let mut vec = vec![Rat::zero(); n];
        vec[fc] = Rat::one();
        for (r_idx, &pc) in piv_cols.iter().enumerate() {
            vec[pc] = -&mat[r_idx][fc];
        }
        basis.push(vec);
    }
    basis
}

#[derive(Debug, Clone)]
pub enum SymmetricFormClass {
    NotSymmetric,
    Spd {
        rank: usize,
        l: MatQ,
        d: VecQ,
    },
    PsdDegenerate {
        rank: usize,
        kernel_basis: Vec<VecQ>,
    },
    Indefinite {
        rank: usize,
        kernel_basis: Vec<VecQ>,
    },
}

/// Exact rational classification of symmetric matrix `M` via unpivoted Sylvester `LDL^T` +
/// exact Lagrange congruence fallback (zero floating-point tolerance ambiguity).
pub fn exact_classify_symmetric_form(m: &MatQ) -> SymmetricFormClass {
    let Some((n, c)) = mat_shape(m) else {
        return SymmetricFormClass::NotSymmetric;
    };
    if n != c || n == 0 || !mat_is_symmetric(m) {
        return SymmetricFormClass::NotSymmetric;
    }

    // Sylvester's criterion: symmetric M is SPD iff unpivoted LDL^T succeeds with all D_i > 0.
    let mut l = eye(n);
    let mut d = vec![Rat::zero(); n];
    let mut spd_ok = true;
    for i in 0..n {
        let mut s = Rat::zero();
        for k in 0..i {
            let term = &(&l[i][k] * &l[i][k]) * &d[k];
            s = &s + &term;
        }
        d[i] = &m[i][i] - &s;
        if !d[i].is_pos() {
            spd_ok = false;
            break;
        }
        let d_inv = d[i].inv().expect("positive pivot");
        for j in (i + 1)..n {
            let mut s2 = Rat::zero();
            for k in 0..i {
                let term = &(&l[j][k] * &l[i][k]) * &d[k];
                s2 = &s2 + &term;
            }
            l[j][i] = &(&m[j][i] - &s2) * &d_inv;
        }
    }
    if spd_ok {
        return SymmetricFormClass::Spd { rank: n, l, d };
    }

    // Exact pivoted Lagrange congruence to distinguish PSD_DEGENERATE vs INDEFINITE.
    let mut a = m.clone();
    let mut neg = 0usize;
    let mut k = 0usize;
    while k < n {
        if let Some(diag_piv) = (k..n).find(|&i| !a[i][i].is_zero()) {
            if diag_piv != k {
                a.swap(k, diag_piv);
                for r in 0..n {
                    a[r].swap(k, diag_piv);
                }
            }
            let piv = a[k][k].clone();
            if piv.is_neg() {
                neg += 1;
            }
            let piv_inv = piv.inv().expect("nonzero pivot");
            for i in (k + 1)..n {
                let fac = &a[i][k] * &piv_inv;
                for j in (k + 1)..n {
                    let sub = &fac * &a[k][j];
                    a[i][j] = &a[i][j] - &sub;
                }
            }
            for i in (k + 1)..n {
                a[i][k] = Rat::zero();
                a[k][i] = Rat::zero();
            }
            k += 1;
        } else {
            // Remaining diagonal is all zero: any nonzero off-diagonal is a 2x2 hyperbolic block => indefinite.
            let mut has_off = false;
            for i in k..n {
                for j in (i + 1)..n {
                    if !a[i][j].is_zero() {
                        has_off = true;
                        break;
                    }
                }
                if has_off {
                    break;
                }
            }
            if has_off {
                neg += 1;
            }
            break;
        }
    }

    let ker = exact_nullspace(m);
    let rank = n - ker.len();
    if neg > 0 {
        SymmetricFormClass::Indefinite {
            rank,
            kernel_basis: ker,
        }
    } else {
        SymmetricFormClass::PsdDegenerate {
            rank,
            kernel_basis: ker,
        }
    }
}

pub fn transport_covariant_form(g_inv: &MatQ, b: &MatQ) -> MatQ {
    mat_mul(&mat_transpose(g_inv), &mat_mul(b, g_inv))
}

// ── Pure-Rust Deterministic Symmetric & Generalized Eigensolvers (f64) ───

pub fn mat_q_to_f64(m: &MatQ) -> Vec<Vec<f64>> {
    m.iter()
        .map(|row| row.iter().map(Rat::to_f64).collect())
        .collect()
}

pub fn mat_f64_mul(a: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let ra = a.len();
    if ra == 0 {
        return Vec::new();
    }
    let ca = a[0].len();
    let cb = b[0].len();
    let mut out = vec![vec![0.0f64; cb]; ra];
    for i in 0..ra {
        for j in 0..cb {
            let mut acc = 0.0;
            for k in 0..ca {
                acc += a[i][k] * b[k][j];
            }
            out[i][j] = acc;
        }
    }
    out
}

pub fn mat_f64_transpose(a: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let r = a.len();
    if r == 0 {
        return Vec::new();
    }
    let c = a[0].len();
    (0..c).map(|j| (0..r).map(|i| a[i][j]).collect()).collect()
}

pub fn mat_f64_vec(a: &[Vec<f64>], x: &[f64]) -> Vec<f64> {
    a.iter()
        .map(|row| row.iter().zip(x.iter()).map(|(u, v)| u * v).sum())
        .collect()
}

pub fn vec_f64_dot(u: &[f64], v: &[f64]) -> f64 {
    u.iter().zip(v.iter()).map(|(a, b)| a * b).sum()
}

pub fn vec_f64_norm(u: &[f64]) -> f64 {
    vec_f64_dot(u, u).sqrt()
}

/// Deterministic Jacobi eigensolver for a real symmetric matrix `a` (`n x n`).
/// Returns `(eigenvalues_descending, eigenvectors_columns_n_x_n)` where `A * V = V * diag(vals)`
/// and `V^T V = I_n`.
pub fn symmetric_jacobi_eigh(a_in: &[Vec<f64>]) -> (Vec<f64>, Vec<Vec<f64>>) {
    let n = a_in.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut a = vec![vec![0.0f64; n]; n];
    for i in 0..n {
        for j in 0..n {
            a[i][j] = 0.5 * (a_in[i][j] + a_in[j][i]);
        }
    }
    let mut v = vec![vec![0.0f64; n]; n];
    for i in 0..n {
        v[i][i] = 1.0;
    }

    let max_iters = 200 * n * n + 50;
    for _ in 0..max_iters {
        let mut p = 0usize;
        let mut q = 0usize;
        let mut max_off = 0.0f64;
        for i in 0..n {
            for j in (i + 1)..n {
                let av = a[i][j].abs();
                if av > max_off {
                    max_off = av;
                    p = i;
                    q = j;
                }
            }
        }
        if max_off <= 1e-15 {
            break;
        }
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;

        for r in 0..n {
            if r != p && r != q {
                let arp = a[r][p];
                let arq = a[r][q];
                let nrp = c * arp - s * arq;
                let nrq = s * arp + c * arq;
                a[r][p] = nrp;
                a[p][r] = nrp;
                a[r][q] = nrq;
                a[q][r] = nrq;
            }
        }
        for r in 0..n {
            let vrp = v[r][p];
            let vrq = v[r][q];
            v[r][p] = c * vrp - s * vrq;
            v[r][q] = s * vrp + c * vrq;
        }
    }

    let mut pairs: Vec<(usize, f64)> = (0..n).map(|i| (i, a[i][i])).collect();
    pairs.sort_by(|x, y| y.1.total_cmp(&x.1));
    let vals: Vec<f64> = pairs.iter().map(|&(_, val)| val).collect();
    let mut vecs = vec![vec![0.0f64; n]; n];
    for (new_col, &(old_col, _)) in pairs.iter().enumerate() {
        for r in 0..n {
            vecs[r][new_col] = v[r][old_col];
        }
    }
    (vals, vecs)
}

/// Lower-triangular Cholesky decomposition `M = L L^T` for symmetric positive definite `M`.
fn cholesky_lower(m: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, String> {
    let n = m.len();
    let mut l = vec![vec![0.0f64; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = 0.0;
            for k in 0..j {
                sum += l[i][k] * l[j][k];
            }
            if i == j {
                let diag = m[i][i] - sum;
                if diag <= 0.0 || !diag.is_finite() {
                    return Err(format!("Cholesky failed at pivot {i}: {diag}"));
                }
                l[i][j] = diag.sqrt();
            } else {
                l[i][j] = (m[i][j] - sum) / l[j][j];
            }
        }
    }
    Ok(l)
}

/// Invert a lower-triangular matrix `L` by forward substitution.
fn invert_lower_tri(l: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = l.len();
    let mut inv = vec![vec![0.0f64; n]; n];
    for i in 0..n {
        inv[i][i] = 1.0 / l[i][i];
        for j in 0..i {
            let mut sum = 0.0;
            for k in j..i {
                sum += l[i][k] * inv[k][j];
            }
            inv[i][j] = -sum / l[i][i];
        }
    }
    inv
}

/// Spectral 2-norm `||A||_2 = sqrt(lambda_max(A^T A))`.
pub fn mat_f64_spectral_norm(a: &[Vec<f64>]) -> f64 {
    if a.is_empty() || a[0].is_empty() {
        return 0.0;
    }
    let at = mat_f64_transpose(a);
    let gram = if a.len() <= a[0].len() {
        mat_f64_mul(a, &at)
    } else {
        mat_f64_mul(&at, a)
    };
    let (eigs, _) = symmetric_jacobi_eigh(&gram);
    eigs.first().copied().unwrap_or(0.0).max(0.0).sqrt()
}

/// Modified Gram-Schmidt column orthonormalization `Q` of matrix `B` (`d x r`).
fn orthonormalize_columns(b: &[Vec<f64>]) -> Vec<Vec<f64>> {
    if b.is_empty() || b[0].is_empty() {
        return Vec::new();
    }
    let d = b.len();
    let r = b[0].len();
    let mut cols: Vec<Vec<f64>> = (0..r).map(|c| (0..d).map(|i| b[i][c]).collect()).collect();
    for j in 0..r {
        for prev in 0..j {
            let proj = vec_f64_dot(&cols[prev], &cols[j]);
            for i in 0..d {
                cols[j][i] -= proj * cols[prev][i];
            }
        }
        let nrm = vec_f64_norm(&cols[j]);
        if nrm > 0.0 {
            for i in 0..d {
                cols[j][i] /= nrm;
            }
        }
    }
    (0..d)
        .map(|i| (0..r).map(|c| cols[c][i]).collect())
        .collect()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeneralizedSpectrumReport {
    pub eigenvalues: Vec<f64>,
    pub eigenvectors: Vec<Vec<f64>>,
    pub exact_trace: String,
    pub exact_trace_float: f64,
    pub exact_det: String,
    pub exact_det_float: f64,
    pub max_eig_residual: f64,
    pub max_m_orth_residual: f64,
}

/// Compute sorted descending generalized eigenvalues/eigenvectors of `(W, M)` for SPD `M`,
/// plus exact rational invariants `tr(M^{-1} W)` and `det(M^{-1} W)`.
pub fn generalized_spectrum(w: &MatQ, m: &MatQ) -> Result<GeneralizedSpectrumReport, String> {
    let n = m.len();
    let w_f = mat_q_to_f64(w);
    let m_f = mat_q_to_f64(m);
    let l = cholesky_lower(&m_f)?;
    let l_inv = invert_lower_tri(&l);
    let l_inv_t = mat_f64_transpose(&l_inv);
    let sym = mat_f64_mul(&l_inv, &mat_f64_mul(&w_f, &l_inv_t));
    let (raw_vals, q) = symmetric_jacobi_eigh(&sym);
    let vals: Vec<f64> = raw_vals
        .into_iter()
        .map(|v| if v.abs() < 1e-13 { v.max(0.0) } else { v })
        .collect();
    let v_mat = mat_f64_mul(&l_inv_t, &q);

    // Exact rational trace & det of M^{-1} W
    let (det_m, m_inv) = mat_det_and_inv(m).ok_or_else(|| "M singular".to_string())?;
    if !det_m.is_pos() {
        return Err("det(M) <= 0".to_string());
    }
    let t_mat = mat_mul(&m_inv, w);
    let mut exact_trace = Rat::zero();
    for i in 0..n {
        exact_trace = &exact_trace + &t_mat[i][i];
    }
    let exact_det = mat_det_and_inv(&t_mat)
        .map(|(det, _)| det)
        .unwrap_or_else(Rat::zero);

    // Compute residual ||W V - M V Lambda||_inf and ||V^T M V - I||_inf
    let wv = mat_f64_mul(&w_f, &v_mat);
    let mv = mat_f64_mul(&m_f, &v_mat);
    let mut eig_res = 0.0f64;
    for i in 0..n {
        for j in 0..n {
            let diff = (wv[i][j] - mv[i][j] * vals[j]).abs();
            if diff > eig_res {
                eig_res = diff;
            }
        }
    }
    let vt_mv = mat_f64_mul(&mat_f64_transpose(&v_mat), &mv);
    let mut orth_res = 0.0f64;
    for i in 0..n {
        for j in 0..n {
            let target = if i == j { 1.0 } else { 0.0 };
            let diff = (vt_mv[i][j] - target).abs();
            if diff > orth_res {
                orth_res = diff;
            }
        }
    }

    Ok(GeneralizedSpectrumReport {
        eigenvalues: vals,
        eigenvectors: v_mat,
        exact_trace: exact_trace.to_string(),
        exact_trace_float: exact_trace.to_f64(),
        exact_det: exact_det.to_string(),
        exact_det_float: exact_det.to_f64(),
        max_eig_residual: eig_res,
        max_m_orth_residual: orth_res,
    })
}

pub fn ordinary_euclidean_spectrum(w: &MatQ) -> Vec<f64> {
    let w_f = mat_q_to_f64(w);
    symmetric_jacobi_eigh(&w_f).0
}

#[derive(Debug, Clone)]
pub struct DarkFiberPencil {
    pub dark_dim: usize,
    pub basis: MatQ,
    pub w_dark: MatQ,
    pub m_dark: MatQ,
    pub generalized: Option<GeneralizedSpectrumReport>,
    pub euclidean_eigs: Vec<f64>,
}

/// Restrict `(W, M)` to dark fiber `K = ker(r^T)` using deterministic exact rational RREF basis `B`.
pub fn restrict_pencil_to_dark_fiber(
    w: &MatQ,
    m: &MatQ,
    r_readout: &[Rat],
) -> Result<DarkFiberPencil, String> {
    let ker_vecs = exact_nullspace(&vec![r_readout.to_vec()]);
    if ker_vecs.is_empty() {
        return Ok(DarkFiberPencil {
            dark_dim: 0,
            basis: Vec::new(),
            w_dark: Vec::new(),
            m_dark: Vec::new(),
            generalized: None,
            euclidean_eigs: Vec::new(),
        });
    }
    let b = mat_transpose(&ker_vecs);
    let bt = mat_transpose(&b);
    let w_dark = mat_mul(&bt, &mat_mul(w, &b));
    let m_dark = mat_mul(&bt, &mat_mul(m, &b));
    let gen_spec = generalized_spectrum(&w_dark, &m_dark)?;

    let b_f = mat_q_to_f64(&b);
    let q_orth = orthonormalize_columns(&b_f);
    let g_eucl = mat_f64_mul(
        &mat_f64_transpose(&q_orth),
        &mat_f64_mul(&mat_q_to_f64(w), &q_orth),
    );
    let eucl_eigs = symmetric_jacobi_eigh(&g_eucl).0;

    Ok(DarkFiberPencil {
        dark_dim: ker_vecs.len(),
        basis: b,
        w_dark,
        m_dark,
        generalized: Some(gen_spec),
        euclidean_eigs: eucl_eigs,
    })
}

// ── Circuit Transport, Exact Linear Gramian & Nonlinear M-Enclosure ─────

pub fn validate_circuit_shapes(c: &IntrinsicCircuit) -> Result<(), String> {
    if c.family != "intrinsic_recurrent_v1" {
        return Err(format!("unsupported family '{}'", c.family));
    }
    let d = c.state_dim;
    let m = c.hidden_dim;
    let din = c.input_dim;
    if d == 0 || m == 0 || din == 0 || c.schedule.is_empty() {
        return Err("circuit dimensions and schedule must be non-empty".to_string());
    }
    if mat_shape(&c.e_in) != Some((d, din)) || c.r.len() != d {
        return Err("interface E_in or r shape mismatch".to_string());
    }
    for bid in &c.schedule {
        if !c.blocks.contains_key(bid) {
            return Err(format!("schedule references missing block '{bid}'"));
        }
    }
    for (bid, blk) in &c.blocks {
        if mat_shape(&blk.w_in) != Some((m, d))
            || blk.b_in.len() != m
            || mat_shape(&blk.w_out) != Some((d, m))
            || blk.b_out.len() != d
            || mat_shape(&blk.b_inp) != Some((d, din))
        {
            return Err(format!("block '{bid}' shape mismatch"));
        }
    }
    Ok(())
}

pub fn apply_tied_gauge(
    circuit: &IntrinsicCircuit,
    g: &MatQ,
    block_monos: &BTreeMap<String, (Vec<usize>, VecQ)>,
) -> Result<IntrinsicCircuit, String> {
    let (_, g_inv) = mat_det_and_inv(g).ok_or_else(|| "G is singular".to_string())?;
    let d = circuit.state_dim;
    let m = circuit.hidden_dim;
    let mut new_blocks = BTreeMap::new();
    for (bid, blk) in &circuit.blocks {
        let (perm, signs) = block_monos
            .get(bid)
            .ok_or_else(|| format!("missing block gauge for '{bid}'"))?;
        let w_in_rot = mat_mul(&blk.w_in, &g_inv);
        let mut w_in_new = vec![vec![Rat::zero(); d]; m];
        let mut b_in_new = vec![Rat::zero(); m];
        for j in 0..m {
            for c in 0..d {
                w_in_new[j][c] = &signs[j] * &w_in_rot[perm[j]][c];
            }
            b_in_new[j] = &signs[j] * &blk.b_in[perm[j]];
        }
        let w_out_rot = mat_mul(g, &blk.w_out);
        let mut w_out_new = vec![vec![Rat::zero(); m]; d];
        for ri in 0..d {
            for j in 0..m {
                w_out_new[ri][j] = &w_out_rot[ri][perm[j]] / &signs[j];
            }
        }
        let b_out_new = mat_vec(g, &blk.b_out);
        let b_inp_new = mat_mul(g, &blk.b_inp);
        new_blocks.insert(
            bid.clone(),
            IntrinsicBlock {
                w_in: w_in_new,
                b_in: b_in_new,
                w_out: w_out_new,
                b_out: b_out_new,
                b_inp: b_inp_new,
                alpha_res: blk.alpha_res.clone(),
            },
        );
    }
    Ok(IntrinsicCircuit {
        family: circuit.family.clone(),
        state_dim: circuit.state_dim,
        hidden_dim: circuit.hidden_dim,
        input_dim: circuit.input_dim,
        activation: circuit.activation,
        schedule: circuit.schedule.clone(),
        blocks: new_blocks,
        e_in: mat_mul(g, &circuit.e_in),
        r: mat_vec(&mat_transpose(&g_inv), &circuit.r),
        rb: circuit.rb.clone(),
    })
}

pub fn compute_exact_linear_gramian(
    circuit: &IntrinsicCircuit,
    delayed_start: usize,
) -> Result<MatQ, String> {
    if circuit.activation != IntrinsicActivation::Linear {
        return Err("exact linear Gramian requires linear activation".to_string());
    }
    let d = circuit.state_dim;
    let r_row = vec![circuit.r.clone()];
    let mut phi = eye(d);
    let mut w = vec![vec![Rat::zero(); d]; d];
    if delayed_start == 0 {
        w = mat_add(&w, &mat_mul(&mat_transpose(&r_row), &r_row));
    }
    for (idx, bid) in circuit.schedule.iter().enumerate() {
        let step = idx + 1;
        let blk = &circuit.blocks[bid];
        let mut diag_a = vec![vec![Rat::zero(); d]; d];
        for i in 0..d {
            diag_a[i][i] = blk.alpha_res.clone();
        }
        let jac = mat_add(&diag_a, &mat_mul(&blk.w_out, &blk.w_in));
        phi = mat_mul(&jac, &phi);
        if step >= delayed_start {
            let aj = mat_mul(&r_row, &phi);
            w = mat_add(&w, &mat_mul(&mat_transpose(&aj), &aj));
        }
    }
    Ok(w)
}

fn act_val_and_deriv(act: IntrinsicActivation, z: f64) -> (f64, f64) {
    match act {
        IntrinsicActivation::Linear => (z, 1.0),
        IntrinsicActivation::OddCubic => (0.5 * z + 0.0625 * z * z * z, 0.5 + 0.1875 * z * z),
        IntrinsicActivation::Tanh => {
            let t = z.tanh();
            (t, 1.0 - t * t)
        }
    }
}

pub struct RolloutReport {
    pub states: Vec<Vec<f64>>,
    pub scores: Vec<f64>,
    pub w_mat: Vec<Vec<f64>>,
}

pub fn rollout_and_local_gramian_float(
    circuit: &IntrinsicCircuit,
    u_raw: &[Rat],
    delayed_start: usize,
    cut_visit: usize,
) -> RolloutReport {
    let d = circuit.state_dim;
    let m = circuit.hidden_dim;
    let u: Vec<f64> = u_raw.iter().map(Rat::to_f64).collect();
    let e_in = mat_q_to_f64(&circuit.e_in);
    let r: Vec<f64> = circuit.r.iter().map(Rat::to_f64).collect();
    let rb = circuit.rb.to_f64();

    let mut h = mat_f64_vec(&e_in, &u);
    let mut states = vec![h.clone()];
    let mut scores = vec![vec_f64_dot(&r, &h) + rb];
    let mut jacs = Vec::with_capacity(circuit.schedule.len());

    for bid in &circuit.schedule {
        let blk = &circuit.blocks[bid];
        let w_in = mat_q_to_f64(&blk.w_in);
        let b_in: Vec<f64> = blk.b_in.iter().map(Rat::to_f64).collect();
        let w_out = mat_q_to_f64(&blk.w_out);
        let b_out: Vec<f64> = blk.b_out.iter().map(Rat::to_f64).collect();
        let b_inp = mat_q_to_f64(&blk.b_inp);
        let a_res = blk.alpha_res.to_f64();

        let pre_lin = mat_f64_vec(&w_in, &h);
        let mut hid = vec![0.0f64; m];
        let mut dphi = vec![0.0f64; m];
        for j in 0..m {
            let (hv, dv) = act_val_and_deriv(circuit.activation, pre_lin[j] + b_in[j]);
            hid[j] = hv;
            dphi[j] = dv;
        }
        let mut dphi_win = vec![vec![0.0f64; d]; m];
        for j in 0..m {
            for c in 0..d {
                dphi_win[j][c] = dphi[j] * w_in[j][c];
            }
        }
        let mut jac = mat_f64_mul(&w_out, &dphi_win);
        for i in 0..d {
            jac[i][i] += a_res;
        }
        jacs.push(jac);

        let wh = mat_f64_vec(&w_out, &hid);
        let bu = mat_f64_vec(&b_inp, &u);
        for i in 0..d {
            h[i] = a_res * h[i] + wh[i] + b_out[i] + bu[i];
        }
        states.push(h.clone());
        scores.push(vec_f64_dot(&r, &h) + rb);
    }

    let mut phi = vec![vec![0.0f64; d]; d];
    for i in 0..d {
        phi[i][i] = 1.0;
    }
    let mut rows: Vec<Vec<f64>> = Vec::new();
    if delayed_start == 0 {
        rows.push(r.clone());
    }
    for (offset_idx, jac) in jacs[cut_visit..].iter().enumerate() {
        let step_offset = offset_idx + 1;
        phi = mat_f64_mul(jac, &phi);
        if step_offset >= delayed_start {
            // row = r^T @ phi
            let mut row = vec![0.0f64; d];
            for c in 0..d {
                let mut acc = 0.0;
                for i in 0..d {
                    acc += r[i] * phi[i][c];
                }
                row[c] = acc;
            }
            rows.push(row);
        }
    }
    let w_mat = if rows.is_empty() {
        vec![vec![0.0f64; d]; d]
    } else {
        mat_f64_mul(&mat_f64_transpose(&rows), &rows)
    };
    RolloutReport {
        states,
        scores,
        w_mat,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IntrinsicEnclosure {
    pub l_m: f64,
    pub h_m: f64,
    pub l_q: f64,
    pub domain_exited: bool,
    pub max_s_m: f64,
    pub s_seq: Vec<f64>,
    pub r_seq: Vec<f64>,
    pub step_readout_errs: Vec<f64>,
    pub r_k: f64,
    pub r_k_over_rho: f64,
    pub max_readout_err: f64,
}

/// Gauge-invariant `M`-whitened regularity & multi-visit enclosure matching Python `intrinsic_math.py`.
pub fn compute_intrinsic_regularity_and_enclosure(
    circuit: &IntrinsicCircuit,
    m_mat: &MatQ,
    h0: &[f64],
    rho: f64,
    eps_quant: f64,
    eps_q_quant: f64,
    horizon_k: usize,
    domain_tube_radius: f64,
) -> Result<IntrinsicEnclosure, String> {
    let m_f = mat_q_to_f64(m_mat);
    let n = m_f.len();
    let (eigvals, eigvecs) = symmetric_jacobi_eigh(&m_f);
    if eigvals.iter().any(|&v| v <= 0.0 || !v.is_finite()) {
        return Err("M must be strictly SPD for intrinsic enclosure".to_string());
    }
    let vt = mat_f64_transpose(&eigvecs);
    let mut m_half_left = vec![vec![0.0f64; n]; n];
    let mut m_inv_half_left = vec![vec![0.0f64; n]; n];
    for i in 0..n {
        for j in 0..n {
            let s = eigvals[j].sqrt();
            m_half_left[i][j] = eigvecs[i][j] * s;
            m_inv_half_left[i][j] = eigvecs[i][j] / s;
        }
    }
    let m_half = mat_f64_mul(&m_half_left, &vt);
    let m_inv_half = mat_f64_mul(&m_inv_half_left, &vt);

    let r_vec: Vec<f64> = circuit.r.iter().map(Rat::to_f64).collect();
    let l_q = vec_f64_norm(&mat_f64_vec(&m_inv_half, &r_vec));

    let mut l_m = 0.0f64;
    let mut h_m = 0.0f64;
    let mut seen_blocks: Vec<String> = circuit.schedule.clone();
    seen_blocks.sort();
    seen_blocks.dedup();

    for bid in seen_blocks {
        let blk = &circuit.blocks[&bid];
        let w_in = mat_q_to_f64(&blk.w_in);
        let b_in: Vec<f64> = blk.b_in.iter().map(Rat::to_f64).collect();
        let w_out = mat_q_to_f64(&blk.w_out);
        let a_res = blk.alpha_res.to_f64().abs();

        let w_in_tilde = mat_f64_mul(&w_in, &m_inv_half);
        let w_out_tilde = mat_f64_mul(&m_half, &w_out);

        let mut z_max = 0.0f64;
        let mut row_max_in = 0.0f64;
        for j in 0..circuit.hidden_dim {
            let w_row_dual = vec_f64_norm(&w_in_tilde[j]);
            if w_row_dual > row_max_in {
                row_max_in = w_row_dual;
            }
            let z_nom = (vec_f64_dot(&w_in[j], h0) + b_in[j]).abs();
            let cand = z_nom + w_row_dual * domain_tube_radius;
            if cand > z_max {
                z_max = cand;
            }
        }
        let (phi_d1, phi_d2) = match circuit.activation {
            IntrinsicActivation::Linear => (1.0, 0.0),
            IntrinsicActivation::Tanh => (1.0, 4.0 / (3.0 * 3.0f64.sqrt())),
            IntrinsicActivation::OddCubic => (0.5 + 0.1875 * z_max * z_max, 0.375 * z_max),
        };
        let op_in = mat_f64_spectral_norm(&w_in_tilde);
        let op_out = mat_f64_spectral_norm(&w_out_tilde);
        let l_b = a_res + op_out * phi_d1 * op_in;
        let h_b = op_out * phi_d2 * row_max_in * op_in;
        if l_b > l_m {
            l_m = l_b;
        }
        if h_b > h_m {
            h_m = h_b;
        }
    }

    let mut s_seq = vec![rho];
    let mut r_seq = vec![0.0f64];
    let mut domain_exited = rho > domain_tube_radius;
    for _ in 0..horizon_k {
        let s_prev = *s_seq.last().unwrap();
        let r_prev = *r_seq.last().unwrap();
        let r_next = l_m * r_prev + 0.5 * h_m * s_prev * s_prev + eps_quant;
        let s_next = l_m * s_prev + eps_quant;
        r_seq.push(r_next);
        s_seq.push(s_next);
        if s_next > domain_tube_radius {
            domain_exited = true;
        }
    }

    let step_readout_errs: Vec<f64> = (1..=horizon_k)
        .map(|j| l_q * r_seq[j] + eps_q_quant)
        .collect();
    let r_k = step_readout_errs.iter().map(|e| e * e).sum::<f64>().sqrt();
    let max_readout_err = step_readout_errs
        .iter()
        .copied()
        .fold(0.0f64, f64::max);
    let max_s_m = s_seq.iter().copied().fold(0.0f64, f64::max);

    Ok(IntrinsicEnclosure {
        l_m,
        h_m,
        l_q,
        domain_exited,
        max_s_m,
        s_seq,
        r_seq,
        step_readout_errs,
        r_k,
        r_k_over_rho: if rho > 0.0 { r_k / rho } else { f64::INFINITY },
        max_readout_err,
    })
}

// ── Independent Classical Verifier (14/14 GAUGE-02 Parity) ───────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClassicalIntrinsicReport {
    pub verdict: IntrinsicVerdict,
    pub commitment_all_ok: bool,
    pub reasons: Vec<String>,
    pub verify_elapsed_us: u128,
    pub metric_source: Option<String>,
    pub metric_1_ldlt_min_pivot: Option<String>,
    pub intrinsic_full_eigs_c1: Vec<f64>,
    pub intrinsic_full_eigs_c2: Vec<f64>,
    pub intrinsic_full_eig_max_diff: f64,
    pub euclidean_full_eigs_c1: Vec<f64>,
    pub euclidean_full_eigs_c2: Vec<f64>,
    pub euclidean_full_eig_max_diff: f64,
    pub dark_dim: usize,
    pub intrinsic_dark_eigs_c1: Vec<f64>,
    pub intrinsic_dark_eigs_c2: Vec<f64>,
    pub intrinsic_dark_eig_max_diff: f64,
    pub euclidean_dark_eigs_c1: Vec<f64>,
    pub euclidean_dark_eigs_c2: Vec<f64>,
    pub euclidean_dark_eig_max_diff: f64,
    pub nonlinear_certified_gain_lower: Option<f64>,
    pub nonlinear_certified_gain_upper: Option<f64>,
    pub nonlinear_max_readout_err: Option<f64>,
}

fn empty_report(
    verdict: IntrinsicVerdict,
    commitment_all_ok: bool,
    reasons: Vec<String>,
    t0: Instant,
) -> ClassicalIntrinsicReport {
    ClassicalIntrinsicReport {
        verdict,
        commitment_all_ok,
        reasons,
        verify_elapsed_us: t0.elapsed().as_micros(),
        metric_source: None,
        metric_1_ldlt_min_pivot: None,
        intrinsic_full_eigs_c1: Vec::new(),
        intrinsic_full_eigs_c2: Vec::new(),
        intrinsic_full_eig_max_diff: 0.0,
        euclidean_full_eigs_c1: Vec::new(),
        euclidean_full_eigs_c2: Vec::new(),
        euclidean_full_eig_max_diff: 0.0,
        dark_dim: 0,
        intrinsic_dark_eigs_c1: Vec::new(),
        intrinsic_dark_eigs_c2: Vec::new(),
        intrinsic_dark_eig_max_diff: 0.0,
        euclidean_dark_eigs_c1: Vec::new(),
        euclidean_dark_eigs_c2: Vec::new(),
        euclidean_dark_eig_max_diff: 0.0,
        nonlinear_certified_gain_lower: None,
        nonlinear_certified_gain_upper: None,
        nonlinear_max_readout_err: None,
    }
}

fn check_raw_commitments(raw: &Value) -> (bool, Vec<String>) {
    let Some(comm) = raw.get("commitments").and_then(Value::as_object) else {
        return (false, vec!["missing commitments block".to_string()]);
    };
    let pairs = [
        ("circuit_1", "circuit_1_blake3", DOMAIN_CIRCUIT),
        ("circuit_2", "circuit_2_blake3", DOMAIN_CIRCUIT),
        ("metric_1", "metric_1_blake3", DOMAIN_METRIC),
        ("metric_2", "metric_2_blake3", DOMAIN_METRIC),
        ("gramian_1", "gramian_1_blake3", DOMAIN_GRAMIAN),
        ("gramian_2", "gramian_2_blake3", DOMAIN_GRAMIAN),
        ("witness", "witness_blake3", DOMAIN_WITNESS),
    ];
    let mut all_ok = true;
    let mut reasons = Vec::new();
    for (field, key, dom) in pairs {
        let exp = comm.get(key).and_then(Value::as_str);
        let val = raw.get(field);
        match (exp, val) {
            (Some(e), Some(v)) => {
                let got = blake3_json_hex(dom, v);
                if got != e {
                    all_ok = false;
                    reasons.push(format!("{field} BLAKE3 commitment mismatch"));
                }
            }
            _ => {
                all_ok = false;
                reasons.push(format!("missing {field} or {key}"));
            }
        }
    }
    (all_ok, reasons)
}

fn is_valid_perm(perm: &[usize], m: usize) -> bool {
    if perm.len() != m {
        return false;
    }
    let mut seen = vec![false; m];
    for &p in perm {
        if p >= m || seen[p] {
            return false;
        }
        seen[p] = true;
    }
    true
}

/// Fail-closed classical verifier operating on raw JSON `certificate` values (so malformed or
/// incomplete fixtures like `neg_incomplete_evidence.json` are cleanly classified without panicking).
pub fn verify_intrinsic_certificate_json(raw: &Value) -> ClassicalIntrinsicReport {
    let t0 = Instant::now();
    let Some(obj) = raw.as_object() else {
        return empty_report(
            IntrinsicVerdict::REJECT_INCOMPLETE_EVIDENCE,
            false,
            vec!["certificate must be a JSON object".to_string()],
            t0,
        );
    };
    if obj.get("schema_version").and_then(Value::as_str) != Some(CERT_SCHEMA_VERSION) {
        return empty_report(
            IntrinsicVerdict::REJECT_INCOMPLETE_EVIDENCE,
            false,
            vec!["invalid or missing schema_version".to_string()],
            t0,
        );
    }

    let (comm_ok, comm_reasons) = check_raw_commitments(raw);

    let mode_str = obj.get("mode").and_then(Value::as_str).unwrap_or("");
    if mode_str != "linear_exact" && mode_str != "nonlinear_enclosure" {
        let mut r = comm_reasons;
        r.push("mode must be 'linear_exact' or 'nonlinear_enclosure'".to_string());
        return empty_report(IntrinsicVerdict::REJECT_INCOMPLETE_EVIDENCE, comm_ok, r, t0);
    }

    // 1. Metric provenance / non-circularity gate
    let Some(metric_source) = obj.get("metric_source").and_then(Value::as_str) else {
        let mut r = comm_reasons;
        r.push("missing metric_source".to_string());
        return empty_report(IntrinsicVerdict::REJECT_INCOMPLETE_EVIDENCE, comm_ok, r, t0);
    };
    if metric_source.trim().is_empty() {
        let mut r = comm_reasons;
        r.push("empty metric_source".to_string());
        return empty_report(IntrinsicVerdict::REJECT_INCOMPLETE_EVIDENCE, comm_ok, r, t0);
    }
    if !ALLOWED_METRIC_SOURCES.contains(&metric_source) {
        let mut r = comm_reasons;
        r.push(format!("prohibited or circular metric_source '{metric_source}'"));
        return empty_report(IntrinsicVerdict::REJECT_CIRCULAR_METRIC, comm_ok, r, t0);
    }

    // 2. Typed deserialization of complete certificate payload
    let cert: IntrinsicCertificate = match serde_json::from_value(raw.clone()) {
        Ok(c) => c,
        Err(e) => {
            let mut r = comm_reasons;
            r.push(format!("incomplete or malformed payload: {e}"));
            return empty_report(IntrinsicVerdict::REJECT_INCOMPLETE_EVIDENCE, comm_ok, r, t0);
        }
    };

    verify_intrinsic_certificate_typed(&cert, comm_ok, comm_reasons, t0)
}

pub fn verify_intrinsic_certificate(cert: &IntrinsicCertificate) -> ClassicalIntrinsicReport {
    let t0 = Instant::now();
    let raw = serde_json::to_value(cert).expect("serialize IntrinsicCertificate");
    let (comm_ok, comm_reasons) = check_raw_commitments(&raw);
    if cert.schema_version != CERT_SCHEMA_VERSION {
        return empty_report(
            IntrinsicVerdict::REJECT_INCOMPLETE_EVIDENCE,
            comm_ok,
            vec!["invalid schema_version".to_string()],
            t0,
        );
    }
    if !ALLOWED_METRIC_SOURCES.contains(&cert.metric_source.as_str()) {
        let mut r = comm_reasons;
        r.push(format!(
            "prohibited or circular metric_source '{}'",
            cert.metric_source
        ));
        return empty_report(IntrinsicVerdict::REJECT_CIRCULAR_METRIC, comm_ok, r, t0);
    }
    verify_intrinsic_certificate_typed(cert, comm_ok, comm_reasons, t0)
}

fn verify_intrinsic_certificate_typed(
    cert: &IntrinsicCertificate,
    comm_ok: bool,
    comm_reasons: Vec<String>,
    t0: Instant,
) -> ClassicalIntrinsicReport {
    if let Err(e) = validate_circuit_shapes(&cert.circuit_1)
        .and_then(|_| validate_circuit_shapes(&cert.circuit_2))
    {
        let mut r = comm_reasons;
        r.push(e);
        return empty_report(IntrinsicVerdict::REJECT_INCOMPLETE_EVIDENCE, comm_ok, r, t0);
    }

    let c1 = &cert.circuit_1;
    let c2 = &cert.circuit_2;
    let d = c1.state_dim;
    let m = c1.hidden_dim;
    let t_len = c1.schedule.len();
    if c2.state_dim != d
        || c2.hidden_dim != m
        || c2.input_dim != c1.input_dim
        || c2.activation != c1.activation
        || c2.schedule != c1.schedule
        || mat_shape(&cert.metric_1) != Some((d, d))
        || mat_shape(&cert.metric_2) != Some((d, d))
        || mat_shape(&cert.gramian_1) != Some((d, d))
        || mat_shape(&cert.gramian_2) != Some((d, d))
        || mat_shape(&cert.witness.g) != Some((d, d))
        || mat_shape(&cert.witness.g_inv) != Some((d, d))
        || cert.witness.visit_block_gauges.len() != t_len
    {
        let mut r = comm_reasons;
        r.push("dimension or horizon mismatch".to_string());
        return empty_report(IntrinsicVerdict::REJECT_INCOMPLETE_EVIDENCE, comm_ok, r, t0);
    }

    // 3. Legal symmetry membership + tied diagonal consistency
    let g = &cert.witness.g;
    let g_inv = &cert.witness.g_inv;
    let id = eye(d);
    if mat_det_and_inv(g).is_none() || mat_mul(g, g_inv) != id || mat_mul(g_inv, g) != id {
        let mut r = comm_reasons;
        r.push("G singular or G_inv does not invert G".to_string());
        return empty_report(IntrinsicVerdict::REJECT_INVALID_SYMMETRY, comm_ok, r, t0);
    }

    let mut first_seen: BTreeMap<String, (Vec<usize>, VecQ)> = BTreeMap::new();
    let one = Rat::one();
    let neg_one = -Rat::one();
    for (t_idx, vg) in cert.witness.visit_block_gauges.iter().enumerate() {
        if vg.block_id != c1.schedule[t_idx]
            || !is_valid_perm(&vg.perm, m)
            || vg.scales.len() != m
        {
            let mut r = comm_reasons;
            r.push(format!("visit {t_idx} illegal block_id/perm/scales"));
            return empty_report(IntrinsicVerdict::REJECT_INVALID_SYMMETRY, comm_ok, r, t0);
        }
        if vg.scales.iter().any(|s| s != &one && s != &neg_one) {
            let mut r = comm_reasons;
            r.push(format!("visit {t_idx} scales must be +/-1"));
            return empty_report(IntrinsicVerdict::REJECT_INVALID_SYMMETRY, comm_ok, r, t0);
        }
        if let Some(prev) = first_seen.get(&vg.block_id) {
            if prev.0 != vg.perm || prev.1 != vg.scales {
                let mut r = comm_reasons;
                r.push(format!("tied block '{}' inconsistent across visits", vg.block_id));
                return empty_report(
                    IntrinsicVerdict::REJECT_DIAGONAL_CONSISTENCY,
                    comm_ok,
                    r,
                    t0,
                );
            }
        } else {
            first_seen.insert(vg.block_id.clone(), (vg.perm.clone(), vg.scales.clone()));
        }
    }

    // Verify exact circuit parameter transport c2 == g . c1
    let c1_tr = match apply_tied_gauge(c1, g, &first_seen) {
        Ok(c) => c,
        Err(e) => {
            let mut r = comm_reasons;
            r.push(e);
            return empty_report(IntrinsicVerdict::REJECT_INVALID_SYMMETRY, comm_ok, r, t0);
        }
    };
    let mut max_param_diff = mat_entry_max_diff(&c1_tr.e_in, &c2.e_in);
    for (a, b) in c1_tr.r.iter().zip(c2.r.iter()) {
        max_param_diff = max_param_diff.max_val(&(a - b).abs());
    }
    max_param_diff = max_param_diff.max_val(&(&c1_tr.rb - &c2.rb).abs());
    for bid in first_seen.keys() {
        let b1 = &c1_tr.blocks[bid];
        let b2 = &c2.blocks[bid];
        max_param_diff = max_param_diff.max_val(&mat_entry_max_diff(&b1.w_in, &b2.w_in));
        for (a, b) in b1.b_in.iter().zip(b2.b_in.iter()) {
            max_param_diff = max_param_diff.max_val(&(a - b).abs());
        }
        max_param_diff = max_param_diff.max_val(&mat_entry_max_diff(&b1.w_out, &b2.w_out));
        for (a, b) in b1.b_out.iter().zip(b2.b_out.iter()) {
            max_param_diff = max_param_diff.max_val(&(a - b).abs());
        }
        max_param_diff = max_param_diff.max_val(&mat_entry_max_diff(&b1.b_inp, &b2.b_inp));
        max_param_diff = max_param_diff.max_val(&(&b1.alpha_res - &b2.alpha_res).abs());
    }
    if !max_param_diff.is_zero() {
        let mut r = comm_reasons;
        r.push(format!(
            "circuit parameter transport mismatch: max_diff={max_param_diff}"
        ));
        return empty_report(
            IntrinsicVerdict::REJECT_RECONSTRUCTION_MISMATCH,
            comm_ok,
            r,
            t0,
        );
    }

    // 4. Exact rational metric SPD / rank-deficiency classification
    let cls_m1 = exact_classify_symmetric_form(&cert.metric_1);
    let cls_m2 = exact_classify_symmetric_form(&cert.metric_2);
    match (&cls_m1, &cls_m2) {
        (SymmetricFormClass::NotSymmetric, _) | (_, SymmetricFormClass::NotSymmetric) => {
            let mut r = comm_reasons;
            r.push("metric matrix is not symmetric".to_string());
            return empty_report(IntrinsicVerdict::REJECT_INDEFINITE_METRIC, comm_ok, r, t0);
        }
        (SymmetricFormClass::Indefinite { .. }, _) | (_, SymmetricFormClass::Indefinite { .. }) => {
            let mut r = comm_reasons;
            r.push("metric matrix is indefinite (has negative eigenvalue)".to_string());
            return empty_report(IntrinsicVerdict::REJECT_INDEFINITE_METRIC, comm_ok, r, t0);
        }
        _ => {}
    }

    let ldlt_min_pivot = match &cls_m1 {
        SymmetricFormClass::Spd { d: pivots, .. } => {
            pivots.iter().min().cloned().unwrap_or_else(Rat::zero)
        }
        SymmetricFormClass::PsdDegenerate { rank, kernel_basis } => {
            let unbounded = kernel_basis
                .iter()
                .any(|v| dot(v, &mat_vec(&cert.gramian_1, v)).is_pos());
            if unbounded {
                let mut r = comm_reasons;
                r.push(format!(
                    "degenerate PSD metric M1 (rank {rank}/{d}) has nonzero observability on ker(M1)"
                ));
                return empty_report(
                    IntrinsicVerdict::REJECT_DEGENERATE_METRIC_UNBOUNDED,
                    comm_ok,
                    r,
                    t0,
                );
            } else {
                return empty_report(
                    IntrinsicVerdict::UNKNOWN_NON_IDENTIFIABLE_SUBSPACE,
                    comm_ok,
                    vec![format!(
                        "singular matrix pencil (W1, M1): dim(ker M1 cap ker W1) = {} > 0",
                        kernel_basis.len()
                    )],
                    t0,
                );
            }
        }
        _ => unreachable!(),
    };

    // 5. Consistent contragredient metric transport: G^T M2 G == M1
    let m1_from_m2 = mat_mul(&mat_transpose(g), &mat_mul(&cert.metric_2, g));
    let metric_transport_diff = mat_entry_max_diff(&m1_from_m2, &cert.metric_1);
    if !metric_transport_diff.is_zero() {
        let mut r = comm_reasons;
        r.push(format!(
            "inconsistent metric transport: ||G^T M2 G - M1||_inf = {metric_transport_diff} != 0"
        ));
        return empty_report(
            IntrinsicVerdict::REJECT_INCONSISTENT_METRIC_TRANSPORT,
            comm_ok,
            r,
            t0,
        );
    }

    // 6. Gramian verification and transport: G^T W2 G == W1
    let w1_from_w2 = mat_mul(&mat_transpose(g), &mat_mul(&cert.gramian_2, g));
    let gram_diff = mat_entry_max_diff(&w1_from_w2, &cert.gramian_1);
    let gram_tol = match cert.mode {
        IntrinsicMode::LinearExact => Rat::zero(),
        IntrinsicMode::NonlinearEnclosure => cert
            .gramian_tol
            .clone()
            .unwrap_or_else(|| Rat::new(1, 1_000_000)),
    };

    if cert.mode == IntrinsicMode::LinearExact {
        let w1_ex = match compute_exact_linear_gramian(c1, 1) {
            Ok(w) => w,
            Err(e) => {
                let mut r = comm_reasons;
                r.push(e);
                return empty_report(IntrinsicVerdict::REJECT_GRAMIAN_MISMATCH, comm_ok, r, t0);
            }
        };
        let w2_ex = match compute_exact_linear_gramian(c2, 1) {
            Ok(w) => w,
            Err(e) => {
                let mut r = comm_reasons;
                r.push(e);
                return empty_report(IntrinsicVerdict::REJECT_GRAMIAN_MISMATCH, comm_ok, r, t0);
            }
        };
        if !mat_entry_max_diff(&cert.gramian_1, &w1_ex).is_zero()
            || !mat_entry_max_diff(&cert.gramian_2, &w2_ex).is_zero()
        {
            let mut r = comm_reasons;
            r.push("supplied Gramians do not match exact linear observability Gramians".to_string());
            return empty_report(IntrinsicVerdict::REJECT_GRAMIAN_MISMATCH, comm_ok, r, t0);
        }
    }

    if gram_diff > gram_tol {
        let mut r = comm_reasons;
        r.push(format!(
            "Gramian transport mismatch: ||G^T W2 G - W1||_inf = {:.3e} > {:.3e}",
            gram_diff.to_f64(),
            gram_tol.to_f64()
        ));
        return empty_report(IntrinsicVerdict::REJECT_GRAMIAN_MISMATCH, comm_ok, r, t0);
    }

    // 7. Intrinsic generalized spectra (full + dark fiber K = ker r^T) & Euclidean contrast
    let (full_1, full_2, dark_1, dark_2) = match (
        generalized_spectrum(&cert.gramian_1, &cert.metric_1),
        generalized_spectrum(&cert.gramian_2, &cert.metric_2),
        restrict_pencil_to_dark_fiber(&cert.gramian_1, &cert.metric_1, &c1.r),
        restrict_pencil_to_dark_fiber(&cert.gramian_2, &cert.metric_2, &c2.r),
    ) {
        (Ok(f1), Ok(f2), Ok(d1), Ok(d2)) => (f1, f2, d1, d2),
        (Err(e), _, _, _) | (_, Err(e), _, _) | (_, _, Err(e), _) | (_, _, _, Err(e)) => {
            let mut r = comm_reasons;
            r.push(format!("generalized spectrum error: {e}"));
            return empty_report(IntrinsicVerdict::REJECT_INDEFINITE_METRIC, comm_ok, r, t0);
        }
    };
    let eucl_full_1 = ordinary_euclidean_spectrum(&cert.gramian_1);
    let eucl_full_2 = ordinary_euclidean_spectrum(&cert.gramian_2);

    let full_eig_diff = full_1
        .eigenvalues
        .iter()
        .zip(full_2.eigenvalues.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    let eucl_full_diff = eucl_full_1
        .iter()
        .zip(eucl_full_2.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);

    let (dark_eigs_1, dark_eigs_2, dark_eig_diff, dark_eucl_diff, dark_lam_max_1) =
        if dark_1.dark_dim > 0 && dark_2.dark_dim == dark_1.dark_dim {
            let g1 = dark_1.generalized.as_ref().unwrap();
            let g2 = dark_2.generalized.as_ref().unwrap();
            let ddiff = g1
                .eigenvalues
                .iter()
                .zip(g2.eigenvalues.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            let ediff = dark_1
                .euclidean_eigs
                .iter()
                .zip(dark_2.euclidean_eigs.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            (
                g1.eigenvalues.clone(),
                g2.eigenvalues.clone(),
                ddiff,
                ediff,
                g1.eigenvalues[0].max(0.0),
            )
        } else {
            (Vec::new(), Vec::new(), 0.0, 0.0, 0.0)
        };

    let mut report = ClassicalIntrinsicReport {
        verdict: IntrinsicVerdict::ACCEPT_INTRINSIC_EXACT,
        commitment_all_ok: comm_ok,
        reasons: Vec::new(),
        verify_elapsed_us: 0,
        metric_source: Some(cert.metric_source.clone()),
        metric_1_ldlt_min_pivot: Some(ldlt_min_pivot.to_string()),
        intrinsic_full_eigs_c1: full_1.eigenvalues.clone(),
        intrinsic_full_eigs_c2: full_2.eigenvalues.clone(),
        intrinsic_full_eig_max_diff: full_eig_diff,
        euclidean_full_eigs_c1: eucl_full_1,
        euclidean_full_eigs_c2: eucl_full_2,
        euclidean_full_eig_max_diff: eucl_full_diff,
        dark_dim: dark_1.dark_dim,
        intrinsic_dark_eigs_c1: dark_eigs_1,
        intrinsic_dark_eigs_c2: dark_eigs_2,
        intrinsic_dark_eig_max_diff: dark_eig_diff,
        euclidean_dark_eigs_c1: dark_1.euclidean_eigs,
        euclidean_dark_eigs_c2: dark_2.euclidean_eigs,
        euclidean_dark_eig_max_diff: dark_eucl_diff,
        nonlinear_certified_gain_lower: None,
        nonlinear_certified_gain_upper: None,
        nonlinear_max_readout_err: None,
    };

    if !comm_ok {
        report.verdict = IntrinsicVerdict::REJECT_COMMITMENT_MISMATCH;
        report.reasons = comm_reasons;
        report.verify_elapsed_us = t0.elapsed().as_micros();
        return report;
    }

    if cert.mode == IntrinsicMode::LinearExact {
        if full_1.exact_trace != full_2.exact_trace
            || full_1.exact_det != full_2.exact_det
            || full_eig_diff > 1e-9
        {
            report.verdict = IntrinsicVerdict::REJECT_GRAMIAN_MISMATCH;
            report
                .reasons
                .push("generalized spectrum discrepancy exceeds exact tolerance".to_string());
        } else {
            report.verdict = IntrinsicVerdict::ACCEPT_INTRINSIC_EXACT;
        }
        report.verify_elapsed_us = t0.elapsed().as_micros();
        return report;
    }

    // 8. Nonlinear local enclosure & margin certification
    let Some(nl) = &cert.nonlinear_bounds else {
        report.verdict = IntrinsicVerdict::REJECT_INCOMPLETE_EVIDENCE;
        report
            .reasons
            .push("nonlinear_enclosure mode requires nonlinear_bounds".to_string());
        report.verify_elapsed_us = t0.elapsed().as_micros();
        return report;
    };
    let rho = nl.ellipsoid_radius.to_f64();
    let tube = nl.domain_tube_radius.to_f64();
    let eps_q = nl.eps_quant.to_f64();
    let eps_qq = nl.eps_q_quant.to_f64();
    let obs_thr = nl.obs_threshold.to_f64();
    let margin = nl.decision_margin.to_f64();
    let eig_tol = nl.eig_tol.to_f64();
    if rho <= 0.0 || tube <= 0.0 || eps_q < 0.0 || eps_qq < 0.0 || obs_thr < 0.0 || margin < 0.0 {
        report.verdict = IntrinsicVerdict::REJECT_INCOMPLETE_EVIDENCE;
        report
            .reasons
            .push("invalid non-positive/negative nonlinear bound".to_string());
        report.verify_elapsed_us = t0.elapsed().as_micros();
        return report;
    }

    let roll1 = rollout_and_local_gramian_float(c1, &nl.nominal_input, 1, 0);
    let roll2 = rollout_and_local_gramian_float(c2, &nl.nominal_input, 1, 0);
    let (encl1, encl2) = match (
        compute_intrinsic_regularity_and_enclosure(
            c1,
            &cert.metric_1,
            &roll1.states[0],
            rho,
            eps_q,
            eps_qq,
            t_len,
            tube,
        ),
        compute_intrinsic_regularity_and_enclosure(
            c2,
            &cert.metric_2,
            &roll2.states[0],
            rho,
            eps_q,
            eps_qq,
            t_len,
            tube,
        ),
    ) {
        (Ok(e1), Ok(e2)) => (e1, e2),
        (Err(e), _) | (_, Err(e)) => {
            report.verdict = IntrinsicVerdict::REJECT_INDEFINITE_METRIC;
            report.reasons.push(e);
            report.verify_elapsed_us = t0.elapsed().as_micros();
            return report;
        }
    };

    let g_lin = dark_lam_max_1.max(0.0).sqrt();
    let rem_over_rho = encl1.r_k_over_rho.max(encl2.r_k_over_rho);
    let lower_gain = (g_lin - rem_over_rho - eig_tol).max(0.0);
    let upper_gain = g_lin + rem_over_rho + eig_tol;
    let max_readout_err = encl1.max_readout_err.max(encl2.max_readout_err);

    report.nonlinear_certified_gain_lower = Some(lower_gain);
    report.nonlinear_certified_gain_upper = Some(upper_gain);
    report.nonlinear_max_readout_err = Some(max_readout_err);

    if encl1.domain_exited || encl2.domain_exited {
        report.verdict = IntrinsicVerdict::UNKNOWN_DOMAIN_EXITED;
        report.reasons.push(format!(
            "propagated perturbation radius {:.6} exceeded certified tube {:.6}",
            encl1.max_s_m.max(encl2.max_s_m),
            tube
        ));
    } else if max_readout_err >= margin {
        report.verdict = IntrinsicVerdict::UNKNOWN_MARGIN_UNRESOLVED;
        report.reasons.push(format!(
            "propagated nonlinear+quantization readout error {:.6} >= decision margin {:.6}",
            max_readout_err, margin
        ));
    } else if lower_gain <= obs_thr {
        report.verdict = IntrinsicVerdict::UNKNOWN_ENCLOSURE_AMBIGUOUS;
        report.reasons.push(format!(
            "certified nonlinear gain lower bound {:.6} <= threshold {:.6} (upper {:.6})",
            lower_gain, obs_thr, upper_gain
        ));
    } else {
        report.verdict = IntrinsicVerdict::ACCEPT_INTRINSIC_NONLINEAR;
    }

    report.verify_elapsed_us = t0.elapsed().as_micros();
    report
}

/// Build a freshly committed `IntrinsicCertificate` from its components.
pub fn build_committed_certificate(
    mode: IntrinsicMode,
    metric_source: &str,
    circuit_1: IntrinsicCircuit,
    circuit_2: IntrinsicCircuit,
    metric_1: MatQ,
    metric_2: MatQ,
    gramian_1: MatQ,
    gramian_2: MatQ,
    gramian_tol: Option<Rat>,
    nonlinear_bounds: Option<NonlinearBounds>,
    witness: IntrinsicWitness,
) -> IntrinsicCertificate {
    let commitments = CertificateCommitments {
        circuit_1_blake3: blake3_json_hex(DOMAIN_CIRCUIT, &circuit_1),
        circuit_2_blake3: blake3_json_hex(DOMAIN_CIRCUIT, &circuit_2),
        metric_1_blake3: blake3_json_hex(DOMAIN_METRIC, &metric_1),
        metric_2_blake3: blake3_json_hex(DOMAIN_METRIC, &metric_2),
        gramian_1_blake3: blake3_json_hex(DOMAIN_GRAMIAN, &gramian_1),
        gramian_2_blake3: blake3_json_hex(DOMAIN_GRAMIAN, &gramian_2),
        witness_blake3: blake3_json_hex(DOMAIN_WITNESS, &witness),
    };
    IntrinsicCertificate {
        schema_version: CERT_SCHEMA_VERSION.to_string(),
        mode,
        metric_source: metric_source.to_string(),
        circuit_1,
        circuit_2,
        metric_1,
        metric_2,
        gramian_1,
        gramian_2,
        gramian_tol,
        nonlinear_bounds,
        witness,
        commitments,
    }
}
