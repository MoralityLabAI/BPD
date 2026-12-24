use std::collections::BTreeMap;
use std::time::Instant;

use num_bigint::{BigInt, Sign};
use p3_blake3::Blake3;
use p3_challenger::{CanObserve, FieldChallenger, HashChallenger, SerializingChallenger64};
use p3_commit::MultilinearPcs;
use p3_dft::Radix2DFTSmallBatch;
use p3_field::extension::BinomialExtensionField;
use p3_field::{BasedVectorSpace, Field, PrimeCharacteristicRing, PrimeField64};
use p3_goldilocks::Goldilocks;
use p3_matrix::dense::RowMajorMatrix;
use p3_merkle_tree::MerkleTreeMmcs;
use p3_multilinear_util::point::Point;
use p3_sumcheck::layout::{Layout, SuffixProver, Table};
use p3_sumcheck::{OpeningBatch, OpeningProtocol, PrescribedPointPcs, TableShape, TableSpec};
use p3_symmetric::{CompressionFunctionFromHasher, MerkleCap, SerializingHasher};
use p3_whir::{
    DomainSeparator, FoldingFactor, PcsProof, ProtocolParameters, SecurityAssumption, WhirConfig,
    WhirProver,
};
use serde::{Deserialize, Serialize};

use crate::intrinsic::{
    blake3_derive_hex, blake3_json_hex, canonical_json_bytes, compute_exact_linear_gramian,
    compute_intrinsic_regularity_and_enclosure, exact_classify_symmetric_form, mat_entry_max_diff,
    metric_id_to_source, metric_source_to_id, restrict_pencil_to_dark_fiber,
    rollout_and_local_gramian_float, validate_circuit_shapes, verify_intrinsic_certificate,
    ClassicalIntrinsicReport, IntrinsicCertificate, IntrinsicCircuit, IntrinsicMode,
    IntrinsicVerdict, IntrinsicWitness, NonlinearBounds, SymmetricFormClass,
    ALLOWED_METRIC_SOURCES, DOMAIN_CERT_ROOT, DOMAIN_CIRCUIT, DOMAIN_GRAMIAN, DOMAIN_METRIC,
};
use crate::rat::{mat_shape, MatQ, Rat};

// ── Cryptographic & Fixed-Point Constants ────────────────────────────────

pub const STATEMENT_SCHEMA_VERSION: &str = "gauge-whir-02/statement/v1";
pub const RECEIPT_SCHEMA_VERSION: &str = "gauge-whir-02/receipt/v1";
pub const WHIR_BACKEND_PIN: &str =
    "Client-Side-Proving/Plonky3@458ef546a251ab4d9d73c453d24a414334786ca0 (p3-whir + p3-blake3 + p3-goldilocks)";
pub const TRANSCRIPT_DOMAIN_TAG: &[u8] = b"GAUGE-WHIR-02/INTRINSIC-WHIR-LOGUP/V1";
pub const GOLDILOCKS_MODULUS: u64 = Goldilocks::ORDER_U64;
pub const DIGEST_BYTES: usize = 32;

/// Semantic anti-wraparound ceiling matching `whir_interface_spec.json` (`signed_magnitude_guard_bits: 48`).
pub const MAX_COMMON_DENOM: u128 = 1u128 << 40;
pub const MAX_ABS_SCALED_INT: u128 = 1u128 << 48;

/// Gadget 5 generalized eigenbasis fixed-point scale `Q20 = 2^20`.
pub const EIG_SCALE_BITS: u32 = 20;
pub const EIG_SCALE: u64 = 1u64 << EIG_SCALE_BITS;
/// Gadget 6 nonlinear enclosure fixed-point scale `Q22 = 2^22` (`1 ULP = 2.38e-7`).
pub const NL_SCALE_BITS: u32 = 22;
pub const NL_SCALE: u64 = 1u64 << NL_SCALE_BITS;

pub type BaseF = Goldilocks;
pub type ExtF = BinomialExtensionField<Goldilocks, 2>;
pub type Blake3LeafHash = SerializingHasher<Blake3>;
pub type Blake3Compress = CompressionFunctionFromHasher<Blake3, 2, DIGEST_BYTES>;
pub type Blake3Mmcs = MerkleTreeMmcs<BaseF, u8, Blake3LeafHash, Blake3Compress, 2, DIGEST_BYTES>;
pub type Blake3Challenger = SerializingChallenger64<BaseF, HashChallenger<u8, Blake3, DIGEST_BYTES>>;
pub type GaugeWhirPcs = WhirProver<
    ExtF,
    BaseF,
    Radix2DFTSmallBatch<BaseF>,
    Blake3Mmcs,
    Blake3Challenger,
    SuffixProver<BaseF, ExtF>,
>;
pub type WhirCommit = MerkleCap<BaseF, [u8; DIGEST_BYTES]>;
pub type WhirOpeningProof = PcsProof<BaseF, ExtF, Blake3Mmcs>;

// ── Field & Rational Embedding Helpers ───────────────────────────────────

fn bigint_to_base_f(v: &BigInt) -> BaseF {
    let p = BigInt::from(GOLDILOCKS_MODULUS);
    let mut rem = v % &p;
    if rem.sign() == Sign::Minus {
        rem += &p;
    }
    let u = u64::try_from(&rem).expect("reduced mod Goldilocks fits in u64");
    BaseF::from_u64(u)
}

fn i64_to_base_f(v: i64) -> BaseF {
    if v >= 0 {
        BaseF::from_u64(v as u64)
    } else {
        BaseF::ZERO - BaseF::from_u64(v.unsigned_abs())
    }
}

fn i128_to_base_f(v: i128) -> BaseF {
    if v >= 0 {
        BaseF::from_u64((v as u128 % GOLDILOCKS_MODULUS as u128) as u64)
    } else {
        let a = (v.unsigned_abs() % GOLDILOCKS_MODULUS as u128) as u64;
        BaseF::ZERO - BaseF::from_u64(a)
    }
}

pub fn rat_to_base_f(r: &Rat) -> Result<BaseF, String> {
    let num_f = bigint_to_base_f(r.num());
    let den_f = bigint_to_base_f(r.den());
    let den_inv = den_f
        .try_inverse()
        .ok_or_else(|| format!("denominator {} is zero mod Goldilocks", r.den()))?;
    Ok(num_f * den_inv)
}

fn ext_from_base(x: BaseF) -> ExtF {
    ExtF::from(x)
}

fn ext_to_pair(x: ExtF) -> [BaseF; 2] {
    let s = x.as_basis_coefficients_slice();
    [s[0], s[1]]
}

fn ext_from_pair(c0: BaseF, c1: BaseF) -> ExtF {
    ExtF::from_basis_coefficients_slice(&[c0, c1])
        .expect("BinomialExtensionField<Goldilocks, 2> has degree 2")
}

fn check_no_modular_wraparound<'a>(
    vals: impl IntoIterator<Item = &'a Rat>,
) -> Result<(u64, u64), String> {
    let collected: Vec<&Rat> = vals.into_iter().collect();
    let lcm = Rat::lcm_denoms(collected.iter().copied());
    let lcm_u128 =
        u128::try_from(&lcm).map_err(|_| "common denominator exceeds u128".to_string())?;
    if lcm_u128 == 0 || lcm_u128 > MAX_COMMON_DENOM {
        return Err(format!(
            "semantic overflow guard: common denominator {lcm_u128} exceeds safe ceiling {MAX_COMMON_DENOM}"
        ));
    }
    let mut max_abs = 0u128;
    for r in collected {
        let scaled = r
            .to_scaled_i128(&lcm)
            .ok_or_else(|| "scaled rational overflows i128".to_string())?;
        let a = scaled.unsigned_abs();
        if a > max_abs {
            max_abs = a;
        }
        if a > MAX_ABS_SCALED_INT {
            return Err(format!(
                "semantic overflow guard: scaled integer magnitude {a} exceeds safe ceiling {MAX_ABS_SCALED_INT}"
            ));
        }
    }
    Ok((lcm_u128 as u64, max_abs as u64))
}

fn collect_circuit_rationals(c: &IntrinsicCircuit, out: &mut Vec<Rat>) {
    for row in &c.e_in {
        out.extend(row.iter().cloned());
    }
    out.extend(c.r.iter().cloned());
    out.push(c.rb.clone());
    for blk in c.blocks.values() {
        for row in &blk.w_in {
            out.extend(row.iter().cloned());
        }
        out.extend(blk.b_in.iter().cloned());
        for row in &blk.w_out {
            out.extend(row.iter().cloned());
        }
        out.extend(blk.b_out.iter().cloned());
        for row in &blk.b_inp {
            out.extend(row.iter().cloned());
        }
        out.push(blk.alpha_res.clone());
    }
}

fn collect_mat_rationals(m: &MatQ, out: &mut Vec<Rat>) {
    for row in m {
        out.extend(row.iter().cloned());
    }
}

fn collect_witness_rationals(w: &IntrinsicWitness, out: &mut Vec<Rat>) {
    collect_mat_rationals(&w.g, out);
    collect_mat_rationals(&w.g_inv, out);
    for vg in &w.visit_block_gauges {
        out.extend(vg.scales.iter().cloned());
    }
}

// ── Public Statement, Metadata & Receipt Types ───────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HashBoundIntrinsicMetadata {
    pub protocol: String,
    pub metric_source: String,
    pub metric_justification: String,
    pub non_circularity_contract: String,
    pub zero_knowledge_disclosure: String,
}

impl HashBoundIntrinsicMetadata {
    pub fn default_for(metric_source: &str) -> Self {
        Self {
            protocol: "GAUGE-WHIR-02 / BPD-PKNT-GAUGE-02 intrinsic-metric contract".to_string(),
            metric_source: metric_source.to_string(),
            metric_justification: match metric_source {
                "input_anchored" => "M_in = (E_in E_in^T)^{-1} fixed strictly by input interface".to_string(),
                "task_covariance" => "M_cov = Cov(h_1)^{-1} fixed strictly by task input distribution".to_string(),
                "controllability" => "M_ctrl fixed strictly by controllability Gramian".to_string(),
                other => format!("NON-ALLOWED/PROHIBITED metric_source '{other}'"),
            },
            non_circularity_contract: "M must be strictly independent of readout r and observability Gramian W".to_string(),
            zero_knowledge_disclosure: "zero_knowledge=false (transparent p3-whir + unmasked sumcheck)".to_string(),
        }
    }

    pub fn blake3_hex(&self) -> String {
        blake3_json_hex(DOMAIN_CERT_ROOT, self)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NonlinearPublicParams {
    pub nl_scale: u64,
    pub l_m_q22: u64,
    pub h_m_q22: u64,
    pub l_q_q22: u64,
    pub rho_q22_ceil: u64,
    pub rho_q22_floor: u64,
    pub domain_tube_radius_q22: u64,
    pub eps_quant_q22: u64,
    pub eps_q_quant_q22: u64,
    pub obs_threshold_q22: u64,
    pub decision_margin_q22: u64,
    pub eig_tol_q22: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IntrinsicPublicStatement {
    pub schema_version: String,
    pub mode: IntrinsicMode,
    pub circuit_1_blake3: String,
    pub circuit_2_blake3: String,
    pub metric_1_blake3: String,
    pub metric_2_blake3: String,
    pub gramian_1_blake3: String,
    pub gramian_2_blake3: String,
    pub metric_source_id: u8,
    pub state_dim: usize,
    pub hidden_dim: usize,
    pub dark_dim: usize,
    pub horizon_t: usize,
    pub gram_slack_scale: u64,
    pub gram_slack_bound: u64,
    pub eig_scale: u64,
    pub eig_tol_cert_q20: u64,
    pub nonlinear_params: Option<NonlinearPublicParams>,
    /// Coarse verdict enum per `whir_interface_spec.json`: 1=ACCEPT_EXACT, 2=ACCEPT_NONLINEAR, 3=UNKNOWN.
    pub claimed_verdict_enum: u8,
    pub metadata_blake3: String,
    /// Diagnostic flag: ALWAYS `true` in production; `false` ONLY for the Layer-1 vs Layer-2 ablation test.
    pub enforce_metric_source_gate: bool,
}

impl IntrinsicPublicStatement {
    pub fn blake3_hex(&self) -> String {
        blake3_json_hex(DOMAIN_CERT_ROOT, self)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WhirParamsSummary {
    pub backend: String,
    pub field: String,
    pub hash: String,
    pub soundness_assumption: String,
    pub security_bits: usize,
    pub pow_bits: usize,
    pub starting_log_inv_rate: usize,
    pub w1_log2_size: usize,
    pub w2_log2_size: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GadgetGateBreakdown {
    pub metric_source_gate: usize,
    pub gadget_1_state_gauge_invertibility: usize,
    pub gadget_2_tied_diagonal_and_circuit: usize,
    pub gadget_3_metric_spd_ldlt: usize,
    pub gadget_4_metric_and_gramian_transport: usize,
    pub gadget_5_generalized_eigenbasis_cert: usize,
    pub gadget_6_nonlinear_enclosure_and_margin: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IntrinsicArithSummary {
    pub w1_active_vars: usize,
    pub w1_padded_len: usize,
    pub r1cs_gates: usize,
    pub logup_lookups: usize,
    pub w2_padded_len: usize,
    pub common_denom_checked: u64,
    pub max_abs_scaled_int: u64,
    pub overflow_guard_passed: bool,
    pub gadget_gates: GadgetGateBreakdown,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IntrinsicWhirReceipt {
    pub schema_version: String,
    pub zero_knowledge: bool,
    pub statement: IntrinsicPublicStatement,
    pub metadata: HashBoundIntrinsicMetadata,
    pub whir_params: WhirParamsSummary,
    pub arithmetization: IntrinsicArithSummary,
    pub proof_bytes_hex: String,
    pub proof_bytes_len: usize,
    pub prove_elapsed_us: u128,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndependentIntrinsicCheckReport {
    pub verdict: IntrinsicVerdict,
    pub layer1_crypto_accepted: bool,
    pub layer2_semantic_accepted: bool,
    pub schema_and_metadata_ok: bool,
    pub commitment_binding_ok: bool,
    pub r1cs_sumcheck_ok: bool,
    pub logup_sumcheck_ok: bool,
    pub whir_openings_ok: bool,
    pub semantic_overflow_guard_ok: bool,
    pub proof_bytes_len: usize,
    pub verify_elapsed_us: u128,
    pub reasons: Vec<String>,
}

// ── Multilinear & Sumcheck Primitives (Big-Endian matching p3-multilinear-util) ─

fn eval_eq_table(point: &[ExtF]) -> Vec<ExtF> {
    let mut tbl = vec![ExtF::ONE];
    for &r in point {
        let one_minus_r = ExtF::ONE - r;
        let mut next = Vec::with_capacity(tbl.len() * 2);
        for &v in &tbl {
            next.push(v * one_minus_r);
            next.push(v * r);
        }
        tbl = next;
    }
    tbl
}

fn eval_eq_points(a: &[ExtF], b: &[ExtF]) -> ExtF {
    assert_eq!(a.len(), b.len());
    let mut acc = ExtF::ONE;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc *= x * y + (ExtF::ONE - x) * (ExtF::ONE - y);
    }
    acc
}

fn eval_mle(vals: &[ExtF], point: &[ExtF]) -> ExtF {
    assert_eq!(vals.len(), 1 << point.len());
    let mut cur = vals.to_vec();
    for &r in point {
        let half = cur.len() / 2;
        let mut next = Vec::with_capacity(half);
        for j in 0..half {
            next.push(cur[j] + r * (cur[j + half] - cur[j]));
        }
        cur = next;
    }
    cur[0]
}

fn fold_vec(vals: &[ExtF], r: ExtF) -> Vec<ExtF> {
    let half = vals.len() / 2;
    let mut out = Vec::with_capacity(half);
    for j in 0..half {
        out.push(vals[j] + r * (vals[j + half] - vals[j]));
    }
    out
}

fn lagrange_deg2(evals: [ExtF; 3], r: ExtF) -> ExtF {
    let two_inv = ExtF::from_u64(2).inverse();
    let one = ExtF::ONE;
    let two = ExtF::from_u64(2);
    let l0 = (r - one) * (r - two) * two_inv;
    let l1 = -(r * (r - two));
    let l2 = r * (r - one) * two_inv;
    evals[0] * l0 + evals[1] * l1 + evals[2] * l2
}

fn lagrange_deg3(evals: [ExtF; 4], r: ExtF) -> ExtF {
    let two_inv = ExtF::from_u64(2).inverse();
    let six_inv = ExtF::from_u64(6).inverse();
    let one = ExtF::ONE;
    let two = ExtF::from_u64(2);
    let three = ExtF::from_u64(3);
    let l0 = -((r - one) * (r - two) * (r - three)) * six_inv;
    let l1 = (r * (r - two) * (r - three)) * two_inv;
    let l2 = -(r * (r - one) * (r - three)) * two_inv;
    let l3 = (r * (r - one) * (r - two)) * six_inv;
    evals[0] * l0 + evals[1] * l1 + evals[2] * l2 + evals[3] * l3
}

fn prove_sumcheck_deg2(
    mut p: Vec<ExtF>,
    mut q: Vec<ExtF>,
    num_vars: usize,
    ch: &mut Blake3Challenger,
) -> (Vec<[ExtF; 3]>, Point<ExtF>, ExtF, ExtF) {
    let mut rounds = Vec::with_capacity(num_vars);
    let mut challenges = Vec::with_capacity(num_vars);
    for _ in 0..num_vars {
        let half = p.len() / 2;
        let mut s0 = ExtF::ZERO;
        let mut s1 = ExtF::ZERO;
        let mut s2 = ExtF::ZERO;
        for j in 0..half {
            let p0 = p[j];
            let p1 = p[j + half];
            let q0 = q[j];
            let q1 = q[j + half];
            let p2 = p1 + p1 - p0;
            let q2 = q1 + q1 - q0;
            s0 += p0 * q0;
            s1 += p1 * q1;
            s2 += p2 * q2;
        }
        let evals = [s0, s1, s2];
        for &e in &evals {
            ch.observe_algebra_element(e);
        }
        let r: ExtF = ch.sample_algebra_element();
        rounds.push(evals);
        challenges.push(r);
        p = fold_vec(&p, r);
        q = fold_vec(&q, r);
    }
    (rounds, Point::new(challenges), p[0], q[0])
}

fn verify_sumcheck_deg2(
    rounds: &[[ExtF; 3]],
    mut claim: ExtF,
    num_vars: usize,
    ch: &mut Blake3Challenger,
) -> Result<(Point<ExtF>, ExtF), String> {
    if rounds.len() != num_vars {
        return Err(format!(
            "deg2 sumcheck round count mismatch: got {}, expected {num_vars}",
            rounds.len()
        ));
    }
    let mut challenges = Vec::with_capacity(num_vars);
    for (idx, &evals) in rounds.iter().enumerate() {
        if evals[0] + evals[1] != claim {
            return Err(format!("deg2 sumcheck failed consistency at round {idx}"));
        }
        for &e in &evals {
            ch.observe_algebra_element(e);
        }
        let r: ExtF = ch.sample_algebra_element();
        claim = lagrange_deg2(evals, r);
        challenges.push(r);
    }
    Ok((Point::new(challenges), claim))
}

fn prove_sumcheck_r1cs(
    mut e: Vec<ExtF>,
    mut a: Vec<ExtF>,
    mut b: Vec<ExtF>,
    mut c: Vec<ExtF>,
    num_vars: usize,
    ch: &mut Blake3Challenger,
) -> (Vec<[ExtF; 4]>, Point<ExtF>, [ExtF; 3]) {
    let mut rounds = Vec::with_capacity(num_vars);
    let mut challenges = Vec::with_capacity(num_vars);
    for _ in 0..num_vars {
        let half = e.len() / 2;
        let mut s = [ExtF::ZERO; 4];
        for j in 0..half {
            let e0 = e[j];
            let de = e[j + half] - e0;
            let a0 = a[j];
            let da = a[j + half] - a0;
            let b0 = b[j];
            let db = b[j + half] - b0;
            let c0 = c[j];
            let dc = c[j + half] - c0;

            let mut ev = e0;
            let mut av = a0;
            let mut bv = b0;
            let mut cv = c0;
            for k in 0..4 {
                s[k] += ev * (av * bv - cv);
                ev += de;
                av += da;
                bv += db;
                cv += dc;
            }
        }
        for &v in &s {
            ch.observe_algebra_element(v);
        }
        let r: ExtF = ch.sample_algebra_element();
        rounds.push(s);
        challenges.push(r);
        e = fold_vec(&e, r);
        a = fold_vec(&a, r);
        b = fold_vec(&b, r);
        c = fold_vec(&c, r);
    }
    (rounds, Point::new(challenges), [a[0], b[0], c[0]])
}

fn prove_sumcheck_logup_inv(
    mut e: Vec<ExtF>,
    mut w2: Vec<ExtF>,
    mut u: Vec<ExtF>,
    beta: ExtF,
    num_vars: usize,
    ch: &mut Blake3Challenger,
) -> (Vec<[ExtF; 4]>, Point<ExtF>, [ExtF; 2]) {
    let mut rounds = Vec::with_capacity(num_vars);
    let mut challenges = Vec::with_capacity(num_vars);
    for _ in 0..num_vars {
        let half = e.len() / 2;
        let mut s = [ExtF::ZERO; 4];
        for j in 0..half {
            let e0 = e[j];
            let de = e[j + half] - e0;
            let w0 = w2[j];
            let dw = w2[j + half] - w0;
            let u0 = u[j];
            let du = u[j + half] - u0;

            let mut ev = e0;
            let mut wv = w0;
            let mut uv = u0;
            for k in 0..4 {
                s[k] += ev * (wv * (beta - uv) - ExtF::ONE);
                ev += de;
                wv += dw;
                uv += du;
            }
        }
        for &v in &s {
            ch.observe_algebra_element(v);
        }
        let r: ExtF = ch.sample_algebra_element();
        rounds.push(s);
        challenges.push(r);
        e = fold_vec(&e, r);
        w2 = fold_vec(&w2, r);
        u = fold_vec(&u, r);
    }
    (rounds, Point::new(challenges), [w2[0], u[0]])
}

fn verify_sumcheck_deg3_zero(
    rounds: &[[ExtF; 4]],
    num_vars: usize,
    ch: &mut Blake3Challenger,
) -> Result<(Point<ExtF>, ExtF), String> {
    if rounds.len() != num_vars {
        return Err(format!(
            "deg3 sumcheck round count mismatch: got {}, expected {num_vars}",
            rounds.len()
        ));
    }
    let mut claim = ExtF::ZERO;
    let mut challenges = Vec::with_capacity(num_vars);
    for (idx, &evals) in rounds.iter().enumerate() {
        if evals[0] + evals[1] != claim {
            return Err(format!("deg3 sumcheck failed consistency at round {idx}"));
        }
        for &e in &evals {
            ch.observe_algebra_element(e);
        }
        let r: ExtF = ch.sample_algebra_element();
        claim = lagrange_deg3(evals, r);
        challenges.push(r);
    }
    Ok((Point::new(challenges), claim))
}

// ── Public 6-Gadget R1CS + Haböck LogUp Arithmetization Compiler ─────────

#[derive(Clone, Debug)]
struct SparseGate {
    a: Vec<(usize, BaseF)>,
    b: Vec<(usize, BaseF)>,
    c: Vec<(usize, BaseF)>,
}

#[derive(Clone, Debug)]
struct LogUpEntrySpec {
    visit: usize,
    wire_slots: Vec<usize>,
}

#[derive(Clone, Debug)]
struct BitRangeAlloc {
    value_slot: usize,
    bit_slots: Vec<usize>,
}

#[derive(Clone, Debug)]
struct IntrinsicLayout {
    one_slot: usize,
    metric_src_slot: usize,
    metric_src_tmp_slot: usize,
    // Gadget 1
    g_slots: Vec<Vec<usize>>,
    g_inv_slots: Vec<Vec<usize>>,
    gg_prod_slots: Vec<(usize, usize, usize)>,
    // Gadget 2
    perm_slots: Vec<Vec<usize>>,
    scale_slots: Vec<Vec<usize>>,
    scaled_in_slots: Vec<Vec<Vec<usize>>>,
    scaled_b_in_slots: Vec<Vec<usize>>,
    scaled_out_slots: Vec<Vec<Vec<usize>>>,
    // Gadget 3 (metric_spd_ldlt)
    ldlt_l_slots: Vec<Vec<Option<usize>>>,
    ldlt_d_slots: Vec<usize>,
    ldlt_y_slots: Vec<Vec<Option<usize>>>,
    ldlt_yl_prod_slots: Vec<(usize, usize, usize)>,
    ldlt_num_slots: Vec<usize>,
    ldlt_den_slots: Vec<usize>,
    ldlt_num_m1_slots: Vec<usize>,
    ldlt_den_m1_slots: Vec<usize>,
    // Gadget 4 (consistent_metric_and_gramian_transport)
    um_slots: Vec<Vec<usize>>,
    uw_slots: Vec<Vec<usize>>,
    gt_um_prods: Vec<(usize, usize, usize)>,
    gt_uw_prods: Vec<(usize, usize, usize)>,
    gram_shift_slots: Vec<Vec<usize>>,
    gram_rem_hi_slots: Vec<Vec<usize>>,
    // Gadget 5 (generalized_eigenbasis_cert)
    eig_v_slots: Vec<Vec<usize>>,
    eig_lam_slots: Vec<usize>,
    eig_mv_slots: Vec<Vec<usize>>,
    eig_v_shift_slots: Vec<Vec<usize>>,
    eig_lam_diff_slots: Vec<usize>,
    eig_rem_mv_slots: Vec<Vec<usize>>,
    eig_v_mv_prods: Vec<(usize, usize, usize)>,
    eig_orth_lo_slots: Vec<Vec<usize>>,
    eig_orth_hi_slots: Vec<Vec<usize>>,
    eig_mvl_prods: Vec<Vec<usize>>,
    eig_res_lo_slots: Vec<Vec<usize>>,
    eig_res_hi_slots: Vec<Vec<usize>>,
    // Gadget 6 (nonlinear_enclosure_and_margin_gate)
    nl_verdict_slot: Option<usize>,
    nl_is_accept_slot: Option<usize>,
    nl_s_slots: Vec<usize>,
    nl_s_sq_slots: Vec<usize>,
    nl_rem_sq_slots: Vec<usize>,
    nl_slack_s_slots: Vec<usize>,
    nl_r_slots: Vec<usize>,
    nl_slack_r_slots: Vec<usize>,
    nl_step_err_slots: Vec<usize>,
    nl_slack_e_slots: Vec<usize>,
    nl_step_err_sq_slots: Vec<usize>,
    nl_rk_slot: Option<usize>,
    nl_slack_rk_slot: Option<usize>,
    nl_rem_over_rho_slot: Option<usize>,
    nl_slack_div_slot: Option<usize>,
    nl_sqrt_lam_slot: Option<usize>,
    nl_slack_sqrt_slot: Option<usize>,
    nl_slack_dom_slots: Vec<usize>,
    nl_slack_mar_slots: Vec<usize>,
    nl_slack_obs_slot: Option<usize>,
    // All unsigned bit-range decompositions: prover fills bits directly from `w1[value_slot]`.
    bit_ranges: Vec<BitRangeAlloc>,
}

struct PublicIntrinsicSystem {
    num_w1_vars: usize,
    w1_len: usize,
    w1_num_vars_log2: usize,
    gates: Vec<SparseGate>,
    r1cs_num_vars_log2: usize,
    logup_entries: Vec<LogUpEntrySpec>,
    public_tables: Vec<Vec<Vec<BaseF>>>,
    w2_len: usize,
    w2_num_vars_log2: usize,
    dark_w_q20: Vec<Vec<i64>>,
    dark_m_q20: Vec<Vec<i64>>,
    eig_tol_sq: u64,
    layout: IntrinsicLayout,
    gadget_gates: GadgetGateBreakdown,
}

fn next_pow2_min(n: usize, min_log2: usize) -> (usize, usize) {
    let min_len = 1usize << min_log2;
    let len = n.max(min_len).next_power_of_two();
    let log2 = len.trailing_zeros() as usize;
    (len, log2)
}

fn bit_width_u64(max_inclusive: u64) -> usize {
    if max_inclusive == 0 {
        1
    } else {
        (64 - max_inclusive.leading_zeros()) as usize
    }
}

fn add_bit_range_check(
    alloc: &mut impl FnMut() -> usize,
    one: usize,
    gates: &mut Vec<SparseGate>,
    bit_ranges: &mut Vec<BitRangeAlloc>,
    value_slot: usize,
    num_bits: usize,
) {
    let mut bit_slots = Vec::with_capacity(num_bits);
    let mut lin = Vec::with_capacity(num_bits);
    for b in 0..num_bits {
        let s = alloc();
        bit_slots.push(s);
        // s * (s - 1) == 0  <=>  s * s == s
        gates.push(SparseGate {
            a: vec![(s, BaseF::ONE)],
            b: vec![(s, BaseF::ONE)],
            c: vec![(s, BaseF::ONE)],
        });
        lin.push((s, BaseF::from_u64(1u64 << b)));
    }
    gates.push(SparseGate {
        a: vec![(one, BaseF::ONE)],
        b: lin,
        c: vec![(value_slot, BaseF::ONE)],
    });
    bit_ranges.push(BitRangeAlloc {
        value_slot,
        bit_slots,
    });
}

fn eval_sparse_lin(terms: &[(usize, BaseF)], w1: &[BaseF]) -> BaseF {
    let mut acc = BaseF::ZERO;
    for &(idx, coeff) in terms {
        acc += coeff * w1[idx];
    }
    acc
}

fn q20_round(val: f64) -> Result<i64, String> {
    let scaled = (val * EIG_SCALE as f64).round();
    if !scaled.is_finite() || scaled.abs() >= (1u64 << 27) as f64 {
        return Err(format!("Q20 value out of guard range: {val}"));
    }
    Ok(scaled as i64)
}

fn q22_ceil_u64(val: f64) -> Result<u64, String> {
    if !val.is_finite() || val < 0.0 {
        return Err(format!("Q22 ceil expects non-negative finite float, got {val}"));
    }
    let scaled = (val * NL_SCALE as f64).ceil();
    if scaled >= (1u64 << 30) as f64 {
        return Err(format!("Q22 value exceeds 30-bit guard: {val}"));
    }
    Ok(scaled as u64)
}

fn q22_floor_u64(val: f64) -> Result<u64, String> {
    if !val.is_finite() || val < 0.0 {
        return Err(format!("Q22 floor expects non-negative finite float, got {val}"));
    }
    let scaled = (val * NL_SCALE as f64).floor();
    if scaled >= (1u64 << 30) as f64 {
        return Err(format!("Q22 value exceeds 30-bit guard: {val}"));
    }
    Ok(scaled as u64)
}

/// Deterministically compile ALL 6 `GAUGE-02` gadgets into degree-2 R1CS + Haböck LogUp purely
/// from public `(statement, c1, c2, m1, m2, w1, w2)`. NEVER touches any witness!
fn compile_public_intrinsic_system(
    statement: &IntrinsicPublicStatement,
    c1: &IntrinsicCircuit,
    c2: &IntrinsicCircuit,
    m1: &MatQ,
    m2: &MatQ,
    w1: &MatQ,
    w2: &MatQ,
) -> Result<PublicIntrinsicSystem, String> {
    validate_circuit_shapes(c1)?;
    validate_circuit_shapes(c2)?;
    let d = c1.state_dim;
    let m = c1.hidden_dim;
    let din = c1.input_dim;
    let t_len = c1.schedule.len();

    if c2.state_dim != d
        || c2.hidden_dim != m
        || c2.input_dim != din
        || c2.activation != c1.activation
        || c2.schedule != c1.schedule
        || statement.state_dim != d
        || statement.hidden_dim != m
        || statement.horizon_t != t_len
        || mat_shape(m1) != Some((d, d))
        || mat_shape(m2) != Some((d, d))
        || mat_shape(w1) != Some((d, d))
        || mat_shape(w2) != Some((d, d))
    {
        return Err("public dimension or schedule mismatch".to_string());
    }
    if c1.rb != c2.rb {
        return Err("readout bias rb_1 != rb_2".to_string());
    }
    for bid in c1.blocks.keys() {
        let Some(b2) = c2.blocks.get(bid) else {
            return Err(format!("c2 missing block '{bid}'"));
        };
        if c1.blocks[bid].alpha_res != b2.alpha_res {
            return Err(format!("block '{bid}' alpha_res mismatch"));
        }
    }
    // Symmetry of M_1 and M_2 checked on public inputs directly
    for i in 0..d {
        for j in (i + 1)..d {
            if m1[i][j] != m1[j][i] || m2[i][j] != m2[j][i] {
                return Err("metric matrix M_1 or M_2 is not symmetric".to_string());
            }
        }
    }

    // Deterministically derive dark fiber (W1_dark, M1_dark) from public (W1, M1, r1)
    let dark = restrict_pencil_to_dark_fiber(w1, m1, &c1.r)?;
    let r_dark = dark.dark_dim;
    if statement.dark_dim != r_dark {
        return Err(format!(
            "statement dark_dim {} disagrees with ker(r1^T) dim {r_dark}",
            statement.dark_dim
        ));
    }
    let mut dark_w_q20 = vec![vec![0i64; r_dark]; r_dark];
    let mut dark_m_q20 = vec![vec![0i64; r_dark]; r_dark];
    for i in 0..r_dark {
        for j in 0..r_dark {
            dark_w_q20[i][j] = q20_round(dark.w_dark[i][j].to_f64())?;
            dark_m_q20[i][j] = q20_round(dark.m_dark[i][j].to_f64())?;
        }
    }

    let mut next_var = 0usize;
    let mut alloc = || {
        let idx = next_var;
        next_var += 1;
        idx
    };
    let one_slot = alloc();
    let mut gates: Vec<SparseGate> = Vec::new();
    let mut bit_ranges: Vec<BitRangeAlloc> = Vec::new();

    // ── Metric Source Non-Circularity Gate IN-SNARK ──────────────────────
    let g_start_ms = gates.len();
    let metric_src_slot = alloc();
    let metric_src_tmp_slot = alloc();
    // Bind metric_src_slot == public statement.metric_source_id
    gates.push(SparseGate {
        a: vec![(one_slot, BaseF::ONE)],
        b: vec![(metric_src_slot, BaseF::ONE)],
        c: vec![(one_slot, BaseF::from_u64(statement.metric_source_id as u64))],
    });
    if statement.enforce_metric_source_gate {
        // (s - 1)(s - 2) = tmp,  tmp * (s - 3) = 0  ==> s in {1, 2, 3}
        gates.push(SparseGate {
            a: vec![(metric_src_slot, BaseF::ONE), (one_slot, BaseF::ZERO - BaseF::ONE)],
            b: vec![
                (metric_src_slot, BaseF::ONE),
                (one_slot, BaseF::ZERO - BaseF::from_u64(2)),
            ],
            c: vec![(metric_src_tmp_slot, BaseF::ONE)],
        });
        gates.push(SparseGate {
            a: vec![(metric_src_tmp_slot, BaseF::ONE)],
            b: vec![
                (metric_src_slot, BaseF::ONE),
                (one_slot, BaseF::ZERO - BaseF::from_u64(3)),
            ],
            c: vec![],
        });
    } else {
        // Ablation mode ONLY: tmp = 0
        gates.push(SparseGate {
            a: vec![(one_slot, BaseF::ONE)],
            b: vec![(metric_src_tmp_slot, BaseF::ONE)],
            c: vec![],
        });
    }
    let metric_source_gate_count = gates.len() - g_start_ms;

    // ── Gadget 1: state_gauge_invertibility (G * G_inv = I_d) ────────────
    let g_start_1 = gates.len();
    let g_slots: Vec<Vec<usize>> = (0..d).map(|_| (0..d).map(|_| alloc()).collect()).collect();
    let g_inv_slots: Vec<Vec<usize>> = (0..d).map(|_| (0..d).map(|_| alloc()).collect()).collect();
    let mut gg_prod_slots = Vec::with_capacity(d * d * d);
    for i in 0..d {
        for j in 0..d {
            let mut sum_terms = Vec::with_capacity(d);
            for k in 0..d {
                let p = alloc();
                gates.push(SparseGate {
                    a: vec![(g_slots[i][k], BaseF::ONE)],
                    b: vec![(g_inv_slots[k][j], BaseF::ONE)],
                    c: vec![(p, BaseF::ONE)],
                });
                gg_prod_slots.push((g_slots[i][k], g_inv_slots[k][j], p));
                sum_terms.push((p, BaseF::ONE));
            }
            let rhs = if i == j { BaseF::ONE } else { BaseF::ZERO };
            gates.push(SparseGate {
                a: vec![(one_slot, BaseF::ONE)],
                b: sum_terms,
                c: if rhs == BaseF::ZERO {
                    vec![]
                } else {
                    vec![(one_slot, rhs)]
                },
            });
        }
    }
    let gadget_1_gates = gates.len() - g_start_1;

    // ── Gadget 2: tied_diagonal_consistency + Circuit Transport LogUp ────
    let g_start_2 = gates.len();
    let perm_slots: Vec<Vec<usize>> = (0..t_len)
        .map(|_| (0..m).map(|_| alloc()).collect())
        .collect();
    let scale_slots: Vec<Vec<usize>> = (0..t_len)
        .map(|_| (0..m).map(|_| alloc()).collect())
        .collect();

    // Sign legality: s[t][i]^2 = 1  (valid for linear, odd_cubic, tanh)
    for t in 0..t_len {
        for i in 0..m {
            gates.push(SparseGate {
                a: vec![(scale_slots[t][i], BaseF::ONE)],
                b: vec![(scale_slots[t][i], BaseF::ONE)],
                c: vec![(one_slot, BaseF::ONE)],
            });
        }
    }

    // Tied diagonal consistency across visits sharing the same block_id
    let mut first_visit_of: BTreeMap<String, usize> = BTreeMap::new();
    for (t, bid) in c1.schedule.iter().enumerate() {
        if let Some(&t0) = first_visit_of.get(bid) {
            for i in 0..m {
                gates.push(SparseGate {
                    a: vec![(one_slot, BaseF::ONE)],
                    b: vec![(perm_slots[t][i], BaseF::ONE)],
                    c: vec![(perm_slots[t0][i], BaseF::ONE)],
                });
                gates.push(SparseGate {
                    a: vec![(one_slot, BaseF::ONE)],
                    b: vec![(scale_slots[t][i], BaseF::ONE)],
                    c: vec![(scale_slots[t0][i], BaseF::ONE)],
                });
            }
        } else {
            first_visit_of.insert(bid.clone(), t);
        }
    }

    // Exact linear interface transport: G * E_in_1 = E_in_2, G^T * r_2 = r_1
    for i in 0..d {
        for col in 0..din {
            let mut lin = Vec::with_capacity(d);
            for k in 0..d {
                let e1 = rat_to_base_f(&c1.e_in[k][col])?;
                if e1 != BaseF::ZERO {
                    lin.push((g_slots[i][k], e1));
                }
            }
            let e2 = rat_to_base_f(&c2.e_in[i][col])?;
            gates.push(SparseGate {
                a: vec![(one_slot, BaseF::ONE)],
                b: lin,
                c: if e2 == BaseF::ZERO {
                    vec![]
                } else {
                    vec![(one_slot, e2)]
                },
            });
        }
    }
    for col in 0..d {
        let mut lin = Vec::with_capacity(d);
        for k in 0..d {
            let r2k = rat_to_base_f(&c2.r[k])?;
            if r2k != BaseF::ZERO {
                lin.push((g_slots[k][col], r2k));
            }
        }
        let r1c = rat_to_base_f(&c1.r[col])?;
        gates.push(SparseGate {
            a: vec![(one_slot, BaseF::ONE)],
            b: lin,
            c: if r1c == BaseF::ZERO {
                vec![]
            } else {
                vec![(one_slot, r1c)]
            },
        });
    }

    // Exact block affine transport: G * b_out_1 = b_out_2, G * B_inp_1 = B_inp_2
    for bid in first_visit_of.keys() {
        let blk1 = &c1.blocks[bid];
        let blk2 = &c2.blocks[bid];
        for i in 0..d {
            let mut lin = Vec::with_capacity(d);
            for k in 0..d {
                let v = rat_to_base_f(&blk1.b_out[k])?;
                if v != BaseF::ZERO {
                    lin.push((g_slots[i][k], v));
                }
            }
            let rhs = rat_to_base_f(&blk2.b_out[i])?;
            gates.push(SparseGate {
                a: vec![(one_slot, BaseF::ONE)],
                b: lin,
                c: if rhs == BaseF::ZERO {
                    vec![]
                } else {
                    vec![(one_slot, rhs)]
                },
            });
            for col in 0..din {
                let mut lin_b = Vec::with_capacity(d);
                for k in 0..d {
                    let v = rat_to_base_f(&blk1.b_inp[k][col])?;
                    if v != BaseF::ZERO {
                        lin_b.push((g_slots[i][k], v));
                    }
                }
                let rhs_b = rat_to_base_f(&blk2.b_inp[i][col])?;
                gates.push(SparseGate {
                    a: vec![(one_slot, BaseF::ONE)],
                    b: lin_b,
                    c: if rhs_b == BaseF::ZERO {
                        vec![]
                    } else {
                        vec![(one_slot, rhs_b)]
                    },
                });
            }
        }
    }

    // Bilinear hidden-unit transport for Haböck LogUp multiset check
    let mut scaled_in_slots = vec![vec![vec![0usize; d]; m]; t_len];
    let mut scaled_b_in_slots = vec![vec![0usize; m]; t_len];
    let mut scaled_out_slots = vec![vec![vec![0usize; m]; d]; t_len];
    let mut logup_entries = Vec::with_capacity(t_len * m);
    let mut public_tables = Vec::with_capacity(t_len);

    for (t, bid) in c1.schedule.iter().enumerate() {
        let blk1 = &c1.blocks[bid];
        let blk2 = &c2.blocks[bid];
        let mut pub_tbl = Vec::with_capacity(m);
        for j in 0..m {
            let mut tup = Vec::with_capacity(1 + d + 1 + d);
            tup.push(BaseF::from_u64(j as u64));
            for c_idx in 0..d {
                tup.push(rat_to_base_f(&blk1.w_in[j][c_idx])?);
            }
            tup.push(rat_to_base_f(&blk1.b_in[j])?);
            for r_idx in 0..d {
                tup.push(rat_to_base_f(&blk1.w_out[r_idx][j])?);
            }
            pub_tbl.push(tup);
        }
        public_tables.push(pub_tbl);

        for i in 0..m {
            let mut wire_slots = Vec::with_capacity(1 + d + 1 + d);
            wire_slots.push(perm_slots[t][i]);
            for c_idx in 0..d {
                let s_slot = alloc();
                scaled_in_slots[t][i][c_idx] = s_slot;
                let mut lin = Vec::with_capacity(d);
                for k in 0..d {
                    let w2v = rat_to_base_f(&blk2.w_in[i][k])?;
                    if w2v != BaseF::ZERO {
                        lin.push((g_slots[k][c_idx], w2v));
                    }
                }
                gates.push(SparseGate {
                    a: vec![(scale_slots[t][i], BaseF::ONE)],
                    b: lin,
                    c: vec![(s_slot, BaseF::ONE)],
                });
                wire_slots.push(s_slot);
            }
            let sb_slot = alloc();
            scaled_b_in_slots[t][i] = sb_slot;
            let b2i = rat_to_base_f(&blk2.b_in[i])?;
            gates.push(SparseGate {
                a: vec![(one_slot, BaseF::ONE)],
                b: if b2i == BaseF::ZERO {
                    vec![]
                } else {
                    vec![(scale_slots[t][i], b2i)]
                },
                c: vec![(sb_slot, BaseF::ONE)],
            });
            wire_slots.push(sb_slot);

            for r_idx in 0..d {
                let so_slot = alloc();
                scaled_out_slots[t][r_idx][i] = so_slot;
                let mut lin = Vec::with_capacity(d);
                for k in 0..d {
                    let w2v = rat_to_base_f(&blk2.w_out[k][i])?;
                    if w2v != BaseF::ZERO {
                        lin.push((g_inv_slots[r_idx][k], w2v));
                    }
                }
                gates.push(SparseGate {
                    a: vec![(scale_slots[t][i], BaseF::ONE)],
                    b: lin,
                    c: vec![(so_slot, BaseF::ONE)],
                });
                wire_slots.push(so_slot);
            }
            logup_entries.push(LogUpEntrySpec {
                visit: t,
                wire_slots,
            });
        }
    }
    let gadget_2_gates = gates.len() - g_start_2;

    // ── Gadget 3: metric_spd_ldlt (Sylvester LDL^T + exact rational positivity) ─
    let g_start_3 = gates.len();
    let mut ldlt_l_slots: Vec<Vec<Option<usize>>> = vec![vec![None; d]; d];
    let ldlt_d_slots: Vec<usize> = (0..d).map(|_| alloc()).collect();
    let mut ldlt_y_slots: Vec<Vec<Option<usize>>> = vec![vec![None; d]; d];
    let mut ldlt_yl_prod_slots = Vec::new();
    for i in 0..d {
        ldlt_y_slots[i][i] = Some(ldlt_d_slots[i]);
        for j in 0..i {
            let ls = alloc();
            let ys = alloc();
            ldlt_l_slots[i][j] = Some(ls);
            ldlt_y_slots[i][j] = Some(ys);
            // Y[i][j] = L[i][j] * D[j]
            gates.push(SparseGate {
                a: vec![(ls, BaseF::ONE)],
                b: vec![(ldlt_d_slots[j], BaseF::ONE)],
                c: vec![(ys, BaseF::ONE)],
            });
        }
    }
    // Y * L^T == M_1 for lower triangle 0 <= j <= i < d (symmetry of M_1 already verified)
    for i in 0..d {
        for j in 0..=i {
            let mut sum_terms = Vec::with_capacity(j + 1);
            for k in 0..=j {
                let y_ik = ldlt_y_slots[i][k].unwrap();
                if k == j {
                    // L[j][j] == 1
                    sum_terms.push((y_ik, BaseF::ONE));
                } else {
                    let l_jk = ldlt_l_slots[j][k].unwrap();
                    let p = alloc();
                    gates.push(SparseGate {
                        a: vec![(y_ik, BaseF::ONE)],
                        b: vec![(l_jk, BaseF::ONE)],
                        c: vec![(p, BaseF::ONE)],
                    });
                    ldlt_yl_prod_slots.push((y_ik, l_jk, p));
                    sum_terms.push((p, BaseF::ONE));
                }
            }
            let rhs = rat_to_base_f(&m1[i][j])?;
            gates.push(SparseGate {
                a: vec![(one_slot, BaseF::ONE)],
                b: sum_terms,
                c: if rhs == BaseF::ZERO {
                    vec![]
                } else {
                    vec![(one_slot, rhs)]
                },
            });
        }
    }
    // Strict positivity of every rational pivot D[i] = num_i / den_i with num_i, den_i in [1, 2^30]
    let mut ldlt_num_slots = Vec::with_capacity(d);
    let mut ldlt_den_slots = Vec::with_capacity(d);
    let mut ldlt_num_m1_slots = Vec::with_capacity(d);
    let mut ldlt_den_m1_slots = Vec::with_capacity(d);
    for i in 0..d {
        let num_s = alloc();
        let den_s = alloc();
        let num_m1 = alloc();
        let den_m1 = alloc();
        ldlt_num_slots.push(num_s);
        ldlt_den_slots.push(den_s);
        ldlt_num_m1_slots.push(num_m1);
        ldlt_den_m1_slots.push(den_m1);
        // D[i] * den_i = num_i
        gates.push(SparseGate {
            a: vec![(ldlt_d_slots[i], BaseF::ONE)],
            b: vec![(den_s, BaseF::ONE)],
            c: vec![(num_s, BaseF::ONE)],
        });
        // num_m1 + 1 = num_i, den_m1 + 1 = den_i
        gates.push(SparseGate {
            a: vec![(one_slot, BaseF::ONE)],
            b: vec![(num_m1, BaseF::ONE), (one_slot, BaseF::ONE)],
            c: vec![(num_s, BaseF::ONE)],
        });
        gates.push(SparseGate {
            a: vec![(one_slot, BaseF::ONE)],
            b: vec![(den_m1, BaseF::ONE), (one_slot, BaseF::ONE)],
            c: vec![(den_s, BaseF::ONE)],
        });
        add_bit_range_check(&mut alloc, one_slot, &mut gates, &mut bit_ranges, num_m1, 30);
        add_bit_range_check(&mut alloc, one_slot, &mut gates, &mut bit_ranges, den_m1, 30);
    }
    let gadget_3_gates = gates.len() - g_start_3;

    // ── Gadget 4: consistent_metric_and_gramian_transport ────────────────
    let g_start_4 = gates.len();
    let um_slots: Vec<Vec<usize>> = (0..d).map(|_| (0..d).map(|_| alloc()).collect()).collect();
    let uw_slots: Vec<Vec<usize>> = (0..d).map(|_| (0..d).map(|_| alloc()).collect()).collect();
    let mut gt_um_prods = Vec::with_capacity(d * d * d);
    let mut gt_uw_prods = Vec::with_capacity(d * d * d);

    // U_M = M_2 * G,  U_W = W_2 * G  (linear in G)
    for i in 0..d {
        for j in 0..d {
            let mut lin_m = Vec::with_capacity(d);
            let mut lin_w = Vec::with_capacity(d);
            for k in 0..d {
                let m2ik = rat_to_base_f(&m2[i][k])?;
                if m2ik != BaseF::ZERO {
                    lin_m.push((g_slots[k][j], m2ik));
                }
                let w2ik = rat_to_base_f(&w2[i][k])?;
                if w2ik != BaseF::ZERO {
                    lin_w.push((g_slots[k][j], w2ik));
                }
            }
            gates.push(SparseGate {
                a: vec![(one_slot, BaseF::ONE)],
                b: lin_m,
                c: vec![(um_slots[i][j], BaseF::ONE)],
            });
            gates.push(SparseGate {
                a: vec![(one_slot, BaseF::ONE)],
                b: lin_w,
                c: vec![(uw_slots[i][j], BaseF::ONE)],
            });
        }
    }

    // Exact metric transport: G^T * U_M = M_1
    for i in 0..d {
        for j in 0..d {
            let mut sum_terms = Vec::with_capacity(d);
            for k in 0..d {
                let p = alloc();
                gates.push(SparseGate {
                    a: vec![(g_slots[k][i], BaseF::ONE)],
                    b: vec![(um_slots[k][j], BaseF::ONE)],
                    c: vec![(p, BaseF::ONE)],
                });
                gt_um_prods.push((g_slots[k][i], um_slots[k][j], p));
                sum_terms.push((p, BaseF::ONE));
            }
            let rhs = rat_to_base_f(&m1[i][j])?;
            gates.push(SparseGate {
                a: vec![(one_slot, BaseF::ONE)],
                b: sum_terms,
                c: if rhs == BaseF::ZERO {
                    vec![]
                } else {
                    vec![(one_slot, rhs)]
                },
            });
        }
    }

    // Gramian transport: exact in LinearExact; slack-bounded in NonlinearEnclosure
    let mut gram_shift_slots: Vec<Vec<usize>> = Vec::new();
    let mut gram_rem_hi_slots: Vec<Vec<usize>> = Vec::new();
    let s_g_f = BaseF::from_u64(statement.gram_slack_scale);
    let b_g = statement.gram_slack_bound;
    let gram_bits = bit_width_u64(b_g.saturating_mul(2)).min(32);

    if statement.mode == IntrinsicMode::NonlinearEnclosure {
        gram_shift_slots = (0..d).map(|_| (0..d).map(|_| alloc()).collect()).collect();
        gram_rem_hi_slots = (0..d).map(|_| (0..d).map(|_| alloc()).collect()).collect();
    }

    for i in 0..d {
        for j in 0..d {
            let mut sum_terms = Vec::with_capacity(d);
            for k in 0..d {
                let p = alloc();
                gates.push(SparseGate {
                    a: vec![(g_slots[k][i], BaseF::ONE)],
                    b: vec![(uw_slots[k][j], BaseF::ONE)],
                    c: vec![(p, BaseF::ONE)],
                });
                gt_uw_prods.push((g_slots[k][i], uw_slots[k][j], p));
                sum_terms.push((p, BaseF::ONE));
            }
            let w1_f = rat_to_base_f(&w1[i][j])?;
            if statement.mode == IntrinsicMode::LinearExact {
                gates.push(SparseGate {
                    a: vec![(one_slot, BaseF::ONE)],
                    b: sum_terms,
                    c: if w1_f == BaseF::ZERO {
                        vec![]
                    } else {
                        vec![(one_slot, w1_f)]
                    },
                });
            } else {
                // shifted = S_g * (sum_k p_k - W1[i][j]) + B_g
                let mut lin = Vec::with_capacity(d + 1);
                for (p_slot, _) in sum_terms {
                    lin.push((p_slot, s_g_f));
                }
                let offset = BaseF::from_u64(b_g) - s_g_f * w1_f;
                lin.push((one_slot, offset));
                let sh = gram_shift_slots[i][j];
                let hi = gram_rem_hi_slots[i][j];
                gates.push(SparseGate {
                    a: vec![(one_slot, BaseF::ONE)],
                    b: lin,
                    c: vec![(sh, BaseF::ONE)],
                });
                // sh + hi = 2 * B_g
                gates.push(SparseGate {
                    a: vec![(one_slot, BaseF::ONE)],
                    b: vec![(sh, BaseF::ONE), (hi, BaseF::ONE)],
                    c: vec![(one_slot, BaseF::from_u64(2 * b_g))],
                });
                add_bit_range_check(&mut alloc, one_slot, &mut gates, &mut bit_ranges, sh, gram_bits);
                add_bit_range_check(&mut alloc, one_slot, &mut gates, &mut bit_ranges, hi, gram_bits);
            }
        }
    }
    let gadget_4_gates = gates.len() - g_start_4;

    // ── Gadget 5: generalized_eigenbasis_cert on Dark Fiber (Q20) ────────
    let g_start_5 = gates.len();
    let eig_v_slots: Vec<Vec<usize>> = (0..r_dark)
        .map(|_| (0..r_dark).map(|_| alloc()).collect())
        .collect();
    let eig_lam_slots: Vec<usize> = (0..r_dark).map(|_| alloc()).collect();
    let eig_mv_slots: Vec<Vec<usize>> = (0..r_dark)
        .map(|_| (0..r_dark).map(|_| alloc()).collect())
        .collect();
    let eig_v_shift_slots: Vec<Vec<usize>> = (0..r_dark)
        .map(|_| (0..r_dark).map(|_| alloc()).collect())
        .collect();
    let eig_lam_diff_slots: Vec<usize> = (0..r_dark.saturating_sub(1)).map(|_| alloc()).collect();
    let eig_rem_mv_slots: Vec<Vec<usize>> = (0..r_dark)
        .map(|_| (0..r_dark).map(|_| alloc()).collect())
        .collect();
    let mut eig_v_mv_prods = Vec::new();
    let eig_orth_lo_slots: Vec<Vec<usize>> = (0..r_dark)
        .map(|_| (0..r_dark).map(|_| alloc()).collect())
        .collect();
    let eig_orth_hi_slots: Vec<Vec<usize>> = (0..r_dark)
        .map(|_| (0..r_dark).map(|_| alloc()).collect())
        .collect();
    let eig_mvl_prods: Vec<Vec<usize>> = (0..r_dark)
        .map(|_| (0..r_dark).map(|_| alloc()).collect())
        .collect();
    let eig_res_lo_slots: Vec<Vec<usize>> = (0..r_dark)
        .map(|_| (0..r_dark).map(|_| alloc()).collect())
        .collect();
    let eig_res_hi_slots: Vec<Vec<usize>> = (0..r_dark)
        .map(|_| (0..r_dark).map(|_| alloc()).collect())
        .collect();

    let s_e_f = BaseF::from_u64(EIG_SCALE);
    let s_e_half_f = BaseF::from_u64(EIG_SCALE / 2);
    let s_e_sq_f = BaseF::from_u64(EIG_SCALE * EIG_SCALE);
    let eig_tol_sq: u64 = statement
        .eig_tol_cert_q20
        .saturating_mul(EIG_SCALE);
    let eig_tol_bits = bit_width_u64(eig_tol_sq.saturating_mul(2)).min(32);

    if r_dark > 0 {
        // Lambda non-negative & descending
        add_bit_range_check(
            &mut alloc,
            one_slot,
            &mut gates,
            &mut bit_ranges,
            eig_lam_slots[r_dark - 1],
            28,
        );
        for j in 0..(r_dark - 1) {
            // Lambda[j] - Lambda[j+1] = diff >= 0 (28 bits)
            let ds = eig_lam_diff_slots[j];
            gates.push(SparseGate {
                a: vec![(one_slot, BaseF::ONE)],
                b: vec![
                    (eig_lam_slots[j], BaseF::ONE),
                    (eig_lam_slots[j + 1], BaseF::ZERO - BaseF::ONE),
                ],
                c: vec![(ds, BaseF::ONE)],
            });
            add_bit_range_check(&mut alloc, one_slot, &mut gates, &mut bit_ranges, ds, 28);
        }

        // Signed guard on V[i][j]: V[i][j] + 2^27 in [0, 2^28)
        let v_bias = BaseF::from_u64(1u64 << 27);
        for i in 0..r_dark {
            for j in 0..r_dark {
                gates.push(SparseGate {
                    a: vec![(one_slot, BaseF::ONE)],
                    b: vec![(eig_v_slots[i][j], BaseF::ONE), (one_slot, v_bias)],
                    c: vec![(eig_v_shift_slots[i][j], BaseF::ONE)],
                });
                add_bit_range_check(
                    &mut alloc,
                    one_slot,
                    &mut gates,
                    &mut bit_ranges,
                    eig_v_shift_slots[i][j],
                    28,
                );
            }
        }

        // MV_q[i][j] * S_e - sum_k M_q[i][k] * V[k][j] + S_e/2 = rem_mv in [0, S_e)
        for i in 0..r_dark {
            for j in 0..r_dark {
                let mut lin = Vec::with_capacity(r_dark + 2);
                lin.push((eig_mv_slots[i][j], s_e_f));
                for k in 0..r_dark {
                    let mq = i64_to_base_f(dark_m_q20[i][k]);
                    if mq != BaseF::ZERO {
                        lin.push((eig_v_slots[k][j], BaseF::ZERO - mq));
                    }
                }
                lin.push((one_slot, s_e_half_f));
                gates.push(SparseGate {
                    a: vec![(one_slot, BaseF::ONE)],
                    b: lin,
                    c: vec![(eig_rem_mv_slots[i][j], BaseF::ONE)],
                });
                add_bit_range_check(
                    &mut alloc,
                    one_slot,
                    &mut gates,
                    &mut bit_ranges,
                    eig_rem_mv_slots[i][j],
                    EIG_SCALE_BITS as usize,
                );
            }
        }

        // M-orthonormality: |sum_k V[k][i] * MV_q[k][j] - delta_{ij} * S_e^2| <= eig_tol_sq
        for i in 0..r_dark {
            for j in 0..r_dark {
                let mut lin = Vec::with_capacity(r_dark + 1);
                for k in 0..r_dark {
                    let p = alloc();
                    gates.push(SparseGate {
                        a: vec![(eig_v_slots[k][i], BaseF::ONE)],
                        b: vec![(eig_mv_slots[k][j], BaseF::ONE)],
                        c: vec![(p, BaseF::ONE)],
                    });
                    eig_v_mv_prods.push((eig_v_slots[k][i], eig_mv_slots[k][j], p));
                    lin.push((p, BaseF::ONE));
                }
                let target = if i == j { s_e_sq_f } else { BaseF::ZERO };
                lin.push((one_slot, BaseF::from_u64(eig_tol_sq) - target));
                let lo = eig_orth_lo_slots[i][j];
                let hi = eig_orth_hi_slots[i][j];
                gates.push(SparseGate {
                    a: vec![(one_slot, BaseF::ONE)],
                    b: lin,
                    c: vec![(lo, BaseF::ONE)],
                });
                gates.push(SparseGate {
                    a: vec![(one_slot, BaseF::ONE)],
                    b: vec![(lo, BaseF::ONE), (hi, BaseF::ONE)],
                    c: vec![(one_slot, BaseF::from_u64(2 * eig_tol_sq))],
                });
                add_bit_range_check(&mut alloc, one_slot, &mut gates, &mut bit_ranges, lo, eig_tol_bits);
                add_bit_range_check(&mut alloc, one_slot, &mut gates, &mut bit_ranges, hi, eig_tol_bits);
            }
        }

        // Eigenvalue residual: |sum_k W_q[i][k] * V[k][j] - MV_q[i][j] * Lambda[j]| <= eig_tol_sq
        for i in 0..r_dark {
            for j in 0..r_dark {
                let mvl = eig_mvl_prods[i][j];
                gates.push(SparseGate {
                    a: vec![(eig_mv_slots[i][j], BaseF::ONE)],
                    b: vec![(eig_lam_slots[j], BaseF::ONE)],
                    c: vec![(mvl, BaseF::ONE)],
                });
                let mut lin = Vec::with_capacity(r_dark + 2);
                for k in 0..r_dark {
                    let wq = i64_to_base_f(dark_w_q20[i][k]);
                    if wq != BaseF::ZERO {
                        lin.push((eig_v_slots[k][j], wq));
                    }
                }
                lin.push((mvl, BaseF::ZERO - BaseF::ONE));
                lin.push((one_slot, BaseF::from_u64(eig_tol_sq)));
                let lo = eig_res_lo_slots[i][j];
                let hi = eig_res_hi_slots[i][j];
                gates.push(SparseGate {
                    a: vec![(one_slot, BaseF::ONE)],
                    b: lin,
                    c: vec![(lo, BaseF::ONE)],
                });
                gates.push(SparseGate {
                    a: vec![(one_slot, BaseF::ONE)],
                    b: vec![(lo, BaseF::ONE), (hi, BaseF::ONE)],
                    c: vec![(one_slot, BaseF::from_u64(2 * eig_tol_sq))],
                });
                add_bit_range_check(&mut alloc, one_slot, &mut gates, &mut bit_ranges, lo, eig_tol_bits);
                add_bit_range_check(&mut alloc, one_slot, &mut gates, &mut bit_ranges, hi, eig_tol_bits);
            }
        }
    }
    let gadget_5_gates = gates.len() - g_start_5;

    // ── Gadget 6: nonlinear_enclosure_and_margin_gate (Q22) ──────────────
    let g_start_6 = gates.len();
    let nl_verdict_slot;
    let mut nl_is_accept_slot = None;
    let mut nl_s_slots = Vec::new();
    let mut nl_s_sq_slots = Vec::new();
    let mut nl_rem_sq_slots = Vec::new();
    let mut nl_slack_s_slots = Vec::new();
    let mut nl_r_slots = Vec::new();
    let mut nl_slack_r_slots = Vec::new();
    let mut nl_step_err_slots = Vec::new();
    let mut nl_slack_e_slots = Vec::new();
    let mut nl_step_err_sq_slots = Vec::new();
    let mut nl_rk_slot = None;
    let mut nl_slack_rk_slot = None;
    let mut nl_rem_over_rho_slot = None;
    let mut nl_slack_div_slot = None;
    let mut nl_sqrt_lam_slot = None;
    let mut nl_slack_sqrt_slot = None;
    let mut nl_slack_dom_slots = Vec::new();
    let mut nl_slack_mar_slots = Vec::new();
    let mut nl_slack_obs_slot = None;

    if statement.mode == IntrinsicMode::LinearExact {
        // Bind claimed_verdict_enum == 1 (ACCEPT_INTRINSIC_EXACT)
        let v_slot = alloc();
        nl_verdict_slot = Some(v_slot);
        gates.push(SparseGate {
            a: vec![(one_slot, BaseF::ONE)],
            b: vec![(v_slot, BaseF::ONE)],
            c: vec![(one_slot, BaseF::from_u64(statement.claimed_verdict_enum as u64))],
        });
        gates.push(SparseGate {
            a: vec![(one_slot, BaseF::ONE)],
            b: vec![(v_slot, BaseF::ONE)],
            c: vec![(one_slot, BaseF::ONE)],
        });
    } else {
        let nl = statement
            .nonlinear_params
            .as_ref()
            .ok_or_else(|| "nonlinear_enclosure mode requires nonlinear_params in statement".to_string())?;
        if nl.nl_scale != NL_SCALE || nl.rho_q22_floor == 0 || nl.rho_q22_ceil < nl.rho_q22_floor {
            return Err("invalid nonlinear_params scale or zero rho".to_string());
        }
        let s_nl = BaseF::from_u64(NL_SCALE);
        let two_s_nl = BaseF::from_u64(2 * NL_SCALE);

        // Bind claimed_verdict_enum in {2 (ACCEPT_NONLINEAR), 3 (UNKNOWN)} and is_accept = 3 - v
        let v_slot = alloc();
        let acc_slot = alloc();
        nl_verdict_slot = Some(v_slot);
        nl_is_accept_slot = Some(acc_slot);
        gates.push(SparseGate {
            a: vec![(one_slot, BaseF::ONE)],
            b: vec![(v_slot, BaseF::ONE)],
            c: vec![(one_slot, BaseF::from_u64(statement.claimed_verdict_enum as u64))],
        });
        // (v - 2)(v - 3) = 0
        gates.push(SparseGate {
            a: vec![(v_slot, BaseF::ONE), (one_slot, BaseF::ZERO - BaseF::from_u64(2))],
            b: vec![(v_slot, BaseF::ONE), (one_slot, BaseF::ZERO - BaseF::from_u64(3))],
            c: vec![],
        });
        // is_accept = 3 - v
        gates.push(SparseGate {
            a: vec![(one_slot, BaseF::ONE)],
            b: vec![(acc_slot, BaseF::ONE), (v_slot, BaseF::ONE)],
            c: vec![(one_slot, BaseF::from_u64(3))],
        });

        nl_s_slots = (0..=t_len).map(|_| alloc()).collect();
        nl_r_slots = (0..=t_len).map(|_| alloc()).collect();
        // s[0] = rho_q22_ceil (conservative upper bound), r[0] = 0
        gates.push(SparseGate {
            a: vec![(one_slot, BaseF::ONE)],
            b: vec![(nl_s_slots[0], BaseF::ONE)],
            c: vec![(one_slot, BaseF::from_u64(nl.rho_q22_ceil))],
        });
        gates.push(SparseGate {
            a: vec![(one_slot, BaseF::ONE)],
            b: vec![(nl_r_slots[0], BaseF::ONE)],
            c: vec![],
        });

        let lm_f = BaseF::from_u64(nl.l_m_q22);
        let two_lm_f = BaseF::from_u64(2 * nl.l_m_q22);
        let hm_f = BaseF::from_u64(nl.h_m_q22);
        let lq_f = BaseF::from_u64(nl.l_q_q22);
        let s_eps_f = BaseF::from_u64(NL_SCALE * nl.eps_quant_q22);
        let two_s_eps_f = BaseF::from_u64(2 * NL_SCALE * nl.eps_quant_q22);
        let s_epsq_f = BaseF::from_u64(NL_SCALE * nl.eps_q_quant_q22);

        for j in 0..t_len {
            let s_sq = alloc();
            let rem_sq = alloc();
            let slack_s = alloc();
            let slack_r = alloc();
            nl_s_sq_slots.push(s_sq);
            nl_rem_sq_slots.push(rem_sq);
            nl_slack_s_slots.push(slack_s);
            nl_slack_r_slots.push(slack_r);

            // s[j] * s[j] = s_sq * S - rem_sq  (rem_sq in [0, S))
            gates.push(SparseGate {
                a: vec![(nl_s_slots[j], BaseF::ONE)],
                b: vec![(nl_s_slots[j], BaseF::ONE)],
                c: vec![(s_sq, s_nl), (rem_sq, BaseF::ZERO - BaseF::ONE)],
            });
            add_bit_range_check(&mut alloc, one_slot, &mut gates, &mut bit_ranges, s_sq, 30);
            add_bit_range_check(
                &mut alloc,
                one_slot,
                &mut gates,
                &mut bit_ranges,
                rem_sq,
                NL_SCALE_BITS as usize,
            );

            // s[j+1] * S - L_M * s[j] - S * eps_quant = slack_s in [0, 2^24)
            gates.push(SparseGate {
                a: vec![(one_slot, BaseF::ONE)],
                b: vec![
                    (nl_s_slots[j + 1], s_nl),
                    (nl_s_slots[j], BaseF::ZERO - lm_f),
                    (one_slot, BaseF::ZERO - s_eps_f),
                ],
                c: vec![(slack_s, BaseF::ONE)],
            });
            add_bit_range_check(
                &mut alloc,
                one_slot,
                &mut gates,
                &mut bit_ranges,
                nl_s_slots[j + 1],
                30,
            );
            add_bit_range_check(&mut alloc, one_slot, &mut gates, &mut bit_ranges, slack_s, 24);

            // 2 * S * r[j+1] - 2 * L_M * r[j] - H_M * s_sq - 2 * S * eps_quant = slack_r in [0, 2^25)
            gates.push(SparseGate {
                a: vec![(one_slot, BaseF::ONE)],
                b: vec![
                    (nl_r_slots[j + 1], two_s_nl),
                    (nl_r_slots[j], BaseF::ZERO - two_lm_f),
                    (s_sq, BaseF::ZERO - hm_f),
                    (one_slot, BaseF::ZERO - two_s_eps_f),
                ],
                c: vec![(slack_r, BaseF::ONE)],
            });
            add_bit_range_check(
                &mut alloc,
                one_slot,
                &mut gates,
                &mut bit_ranges,
                nl_r_slots[j + 1],
                30,
            );
            add_bit_range_check(&mut alloc, one_slot, &mut gates, &mut bit_ranges, slack_r, 25);
        }

        // Step readout errors e[1..=T]: S * e[j] - L_q * r[j] - S * eps_q_quant = slack_e in [0, 2^24)
        let mut sum_e_sq_terms = Vec::with_capacity(t_len);
        for j in 1..=t_len {
            let e_slot = alloc();
            let slack_e = alloc();
            let e_sq = alloc();
            nl_step_err_slots.push(e_slot);
            nl_slack_e_slots.push(slack_e);
            nl_step_err_sq_slots.push(e_sq);

            gates.push(SparseGate {
                a: vec![(one_slot, BaseF::ONE)],
                b: vec![
                    (e_slot, s_nl),
                    (nl_r_slots[j], BaseF::ZERO - lq_f),
                    (one_slot, BaseF::ZERO - s_epsq_f),
                ],
                c: vec![(slack_e, BaseF::ONE)],
            });
            add_bit_range_check(&mut alloc, one_slot, &mut gates, &mut bit_ranges, e_slot, 30);
            add_bit_range_check(&mut alloc, one_slot, &mut gates, &mut bit_ranges, slack_e, 24);

            // e_sq = e[j] * e[j]
            gates.push(SparseGate {
                a: vec![(e_slot, BaseF::ONE)],
                b: vec![(e_slot, BaseF::ONE)],
                c: vec![(e_sq, BaseF::ONE)],
            });
            sum_e_sq_terms.push((e_sq, BaseF::ONE));
        }

        // R_k >= sqrt(sum e[j]^2): R_k * R_k = sum e_sq + slack_rk (slack_rk in [0, 2^31))
        let rk_s = alloc();
        let slack_rk_s = alloc();
        nl_rk_slot = Some(rk_s);
        nl_slack_rk_slot = Some(slack_rk_s);
        let mut rk_rhs = sum_e_sq_terms;
        rk_rhs.push((slack_rk_s, BaseF::ONE));
        gates.push(SparseGate {
            a: vec![(rk_s, BaseF::ONE)],
            b: vec![(rk_s, BaseF::ONE)],
            c: rk_rhs,
        });
        add_bit_range_check(&mut alloc, one_slot, &mut gates, &mut bit_ranges, rk_s, 30);
        add_bit_range_check(&mut alloc, one_slot, &mut gates, &mut bit_ranges, slack_rk_s, 31);

        // rem_over_rho >= R_k / rho: rem_over_rho * rho_q22_floor - R_k * S = slack_div in [0, 2^30)
        let ror_s = alloc();
        let slack_div_s = alloc();
        nl_rem_over_rho_slot = Some(ror_s);
        nl_slack_div_slot = Some(slack_div_s);
        gates.push(SparseGate {
            a: vec![(one_slot, BaseF::ONE)],
            b: vec![
                (ror_s, BaseF::from_u64(nl.rho_q22_floor)),
                (rk_s, BaseF::ZERO - s_nl),
            ],
            c: vec![(slack_div_s, BaseF::ONE)],
        });
        add_bit_range_check(&mut alloc, one_slot, &mut gates, &mut bit_ranges, ror_s, 30);
        add_bit_range_check(&mut alloc, one_slot, &mut gates, &mut bit_ranges, slack_div_s, 30);

        // Sound LOWER bound sqrt_lam <= sqrt(lam_dark_0):
        // Lambda[0] is Q20, so 4 * Lambda[0] is Q22; sqrt_lam^2 + slack_sqrt = 4 * Lambda[0] * S
        let sq_lam_s = alloc();
        let slack_sq_s = alloc();
        nl_sqrt_lam_slot = Some(sq_lam_s);
        nl_slack_sqrt_slot = Some(slack_sq_s);
        let lam_scale = BaseF::from_u64(4 * NL_SCALE);
        let lam0_rhs = if r_dark > 0 {
            vec![
                (eig_lam_slots[0], lam_scale),
                (slack_sq_s, BaseF::ZERO - BaseF::ONE),
            ]
        } else {
            vec![(slack_sq_s, BaseF::ZERO - BaseF::ONE)]
        };
        gates.push(SparseGate {
            a: vec![(sq_lam_s, BaseF::ONE)],
            b: vec![(sq_lam_s, BaseF::ONE)],
            c: lam0_rhs,
        });
        add_bit_range_check(&mut alloc, one_slot, &mut gates, &mut bit_ranges, sq_lam_s, 30);
        add_bit_range_check(&mut alloc, one_slot, &mut gates, &mut bit_ranges, slack_sq_s, 31);

        // Conditional ACCEPT gates (active iff is_accept == 1; trivially 0 when UNKNOWN):
        // (1) Domain containment: is_accept * (tube - s[j]) = slack_dom[j] >= 0
        for j in 0..=t_len {
            let sd = alloc();
            nl_slack_dom_slots.push(sd);
            gates.push(SparseGate {
                a: vec![(acc_slot, BaseF::ONE)],
                b: vec![
                    (one_slot, BaseF::from_u64(nl.domain_tube_radius_q22)),
                    (nl_s_slots[j], BaseF::ZERO - BaseF::ONE),
                ],
                c: vec![(sd, BaseF::ONE)],
            });
            add_bit_range_check(&mut alloc, one_slot, &mut gates, &mut bit_ranges, sd, 30);
        }
        // (2) Margin clearance (STRICT <): is_accept * (margin - step_err[j] - 1) = slack_mar[j] >= 0
        let margin_m1 = i64_to_base_f(nl.decision_margin_q22 as i64 - 1);
        for j in 0..t_len {
            let sm = alloc();
            nl_slack_mar_slots.push(sm);
            gates.push(SparseGate {
                a: vec![(acc_slot, BaseF::ONE)],
                b: vec![
                    (one_slot, margin_m1),
                    (nl_step_err_slots[j], BaseF::ZERO - BaseF::ONE),
                ],
                c: vec![(sm, BaseF::ONE)],
            });
            add_bit_range_check(&mut alloc, one_slot, &mut gates, &mut bit_ranges, sm, 30);
        }
        // (3) Observability threshold (STRICT >):
        //     is_accept * (sqrt_lam - rem_over_rho - eig_tol - obs_threshold - 1) = slack_obs >= 0
        let so = alloc();
        nl_slack_obs_slot = Some(so);
        let obs_deduct = BaseF::from_u64(nl.eig_tol_q22 + nl.obs_threshold_q22 + 1);
        gates.push(SparseGate {
            a: vec![(acc_slot, BaseF::ONE)],
            b: vec![
                (sq_lam_s, BaseF::ONE),
                (ror_s, BaseF::ZERO - BaseF::ONE),
                (one_slot, BaseF::ZERO - obs_deduct),
            ],
            c: vec![(so, BaseF::ONE)],
        });
        add_bit_range_check(&mut alloc, one_slot, &mut gates, &mut bit_ranges, so, 30);
    }
    let gadget_6_gates = gates.len() - g_start_6;

    let num_w1_vars = next_var;
    let (w1_len, w1_num_vars_log2) = next_pow2_min(num_w1_vars, 4);
    let (_, r1cs_num_vars_log2) = next_pow2_min(gates.len(), 4);
    let (w2_len, w2_num_vars_log2) = next_pow2_min(logup_entries.len(), 4);

    let gadget_gates = GadgetGateBreakdown {
        metric_source_gate: metric_source_gate_count,
        gadget_1_state_gauge_invertibility: gadget_1_gates,
        gadget_2_tied_diagonal_and_circuit: gadget_2_gates,
        gadget_3_metric_spd_ldlt: gadget_3_gates,
        gadget_4_metric_and_gramian_transport: gadget_4_gates,
        gadget_5_generalized_eigenbasis_cert: gadget_5_gates,
        gadget_6_nonlinear_enclosure_and_margin: gadget_6_gates,
    };

    Ok(PublicIntrinsicSystem {
        num_w1_vars,
        w1_len,
        w1_num_vars_log2,
        gates,
        r1cs_num_vars_log2,
        logup_entries,
        public_tables,
        w2_len,
        w2_num_vars_log2,
        dark_w_q20,
        dark_m_q20,
        eig_tol_sq,
        layout: IntrinsicLayout {
            one_slot,
            metric_src_slot,
            metric_src_tmp_slot,
            g_slots,
            g_inv_slots,
            gg_prod_slots,
            perm_slots,
            scale_slots,
            scaled_in_slots,
            scaled_b_in_slots,
            scaled_out_slots,
            ldlt_l_slots,
            ldlt_d_slots,
            ldlt_y_slots,
            ldlt_yl_prod_slots,
            ldlt_num_slots,
            ldlt_den_slots,
            ldlt_num_m1_slots,
            ldlt_den_m1_slots,
            um_slots,
            uw_slots,
            gt_um_prods,
            gt_uw_prods,
            gram_shift_slots,
            gram_rem_hi_slots,
            eig_v_slots,
            eig_lam_slots,
            eig_mv_slots,
            eig_v_shift_slots,
            eig_lam_diff_slots,
            eig_rem_mv_slots,
            eig_v_mv_prods,
            eig_orth_lo_slots,
            eig_orth_hi_slots,
            eig_mvl_prods,
            eig_res_lo_slots,
            eig_res_hi_slots,
            nl_verdict_slot,
            nl_is_accept_slot,
            nl_s_slots,
            nl_s_sq_slots,
            nl_rem_sq_slots,
            nl_slack_s_slots,
            nl_r_slots,
            nl_slack_r_slots,
            nl_step_err_slots,
            nl_slack_e_slots,
            nl_step_err_sq_slots,
            nl_rk_slot,
            nl_slack_rk_slot,
            nl_rem_over_rho_slot,
            nl_slack_div_slot,
            nl_sqrt_lam_slot,
            nl_slack_sqrt_slot,
            nl_slack_dom_slots,
            nl_slack_mar_slots,
            nl_slack_obs_slot,
            bit_ranges,
        },
        gadget_gates,
    })
}

fn populate_w1(
    sys: &PublicIntrinsicSystem,
    statement: &IntrinsicPublicStatement,
    c1: &IntrinsicCircuit,
    c2: &IntrinsicCircuit,
    m1: &MatQ,
    m2: &MatQ,
    w1_mat: &MatQ,
    w2_mat: &MatQ,
    witness: &IntrinsicWitness,
) -> Result<Vec<BaseF>, String> {
    let lay = &sys.layout;
    let d = c1.state_dim;
    let m = c1.hidden_dim;
    let t_len = c1.schedule.len();
    let r_dark = statement.dark_dim;
    let mut w1 = vec![BaseF::ZERO; sys.w1_len];
    w1[lay.one_slot] = BaseF::ONE;

    // Metric source slot
    let ms_f = BaseF::from_u64(statement.metric_source_id as u64);
    w1[lay.metric_src_slot] = ms_f;
    w1[lay.metric_src_tmp_slot] = if statement.enforce_metric_source_gate {
        (ms_f - BaseF::ONE) * (ms_f - BaseF::from_u64(2))
    } else {
        BaseF::ZERO
    };

    // Gadget 1: G and G_inv
    for i in 0..d {
        for j in 0..d {
            w1[lay.g_slots[i][j]] = rat_to_base_f(&witness.g[i][j])?;
            w1[lay.g_inv_slots[i][j]] = rat_to_base_f(&witness.g_inv[i][j])?;
        }
    }
    for &(a_s, b_s, p_s) in &lay.gg_prod_slots {
        w1[p_s] = w1[a_s] * w1[b_s];
    }

    // Gadget 2: perms, scales, scaled hidden parameters
    for (t, bid) in c1.schedule.iter().enumerate() {
        let vg = &witness.visit_block_gauges[t];
        let blk2 = &c2.blocks[bid];
        for i in 0..m {
            w1[lay.perm_slots[t][i]] = BaseF::from_u64(vg.perm[i] as u64);
            let s_f = rat_to_base_f(&vg.scales[i])?;
            w1[lay.scale_slots[t][i]] = s_f;
            for c_idx in 0..d {
                let mut lin = BaseF::ZERO;
                for k in 0..d {
                    lin += rat_to_base_f(&blk2.w_in[i][k])? * w1[lay.g_slots[k][c_idx]];
                }
                w1[lay.scaled_in_slots[t][i][c_idx]] = s_f * lin;
            }
            w1[lay.scaled_b_in_slots[t][i]] = s_f * rat_to_base_f(&blk2.b_in[i])?;
            for r_idx in 0..d {
                let mut lin = BaseF::ZERO;
                for k in 0..d {
                    lin += w1[lay.g_inv_slots[r_idx][k]] * rat_to_base_f(&blk2.w_out[k][i])?;
                }
                w1[lay.scaled_out_slots[t][r_idx][i]] = s_f * lin;
            }
        }
    }

    // Gadget 3: exact rational Sylvester LDL^T of M_1
    let (l_mat, d_vec) = match exact_classify_symmetric_form(m1) {
        SymmetricFormClass::Spd { l, d: pivots, .. } => (l, pivots),
        SymmetricFormClass::PsdDegenerate { .. } => {
            return Err("M_1 is rank-deficient PSD (not SPD): Gadget 3 unsatisfiable".to_string());
        }
        SymmetricFormClass::Indefinite { .. } => {
            return Err("M_1 is indefinite: Gadget 3 unsatisfiable".to_string());
        }
        SymmetricFormClass::NotSymmetric => {
            return Err("M_1 is not symmetric: Gadget 3 unsatisfiable".to_string());
        }
    };
    for i in 0..d {
        let piv = &d_vec[i];
        w1[lay.ldlt_d_slots[i]] = rat_to_base_f(piv)?;
        let num_u = u64::try_from(piv.num())
            .map_err(|_| format!("LDL^T pivot {i} numerator {} out of positive u64", piv.num()))?;
        let den_u = u64::try_from(piv.den())
            .map_err(|_| format!("LDL^T pivot {i} denominator {} out of u64", piv.den()))?;
        if num_u == 0 || num_u > (1u64 << 30) || den_u == 0 || den_u > (1u64 << 30) {
            return Err(format!(
                "LDL^T pivot {i} ({num_u}/{den_u}) outside 30-bit positive guard"
            ));
        }
        w1[lay.ldlt_num_slots[i]] = BaseF::from_u64(num_u);
        w1[lay.ldlt_den_slots[i]] = BaseF::from_u64(den_u);
        w1[lay.ldlt_num_m1_slots[i]] = BaseF::from_u64(num_u - 1);
        w1[lay.ldlt_den_m1_slots[i]] = BaseF::from_u64(den_u - 1);
        for j in 0..i {
            let l_f = rat_to_base_f(&l_mat[i][j])?;
            let ls = lay.ldlt_l_slots[i][j].unwrap();
            let ys = lay.ldlt_y_slots[i][j].unwrap();
            w1[ls] = l_f;
            w1[ys] = l_f * w1[lay.ldlt_d_slots[j]];
        }
    }
    for &(a_s, b_s, p_s) in &lay.ldlt_yl_prod_slots {
        w1[p_s] = w1[a_s] * w1[b_s];
    }

    // Gadget 4: U_M = M_2 * G, U_W = W_2 * G, G^T U_M, G^T U_W
    for i in 0..d {
        for j in 0..d {
            let mut sm = BaseF::ZERO;
            let mut sw = BaseF::ZERO;
            for k in 0..d {
                sm += rat_to_base_f(&m2[i][k])? * w1[lay.g_slots[k][j]];
                sw += rat_to_base_f(&w2_mat[i][k])? * w1[lay.g_slots[k][j]];
            }
            w1[lay.um_slots[i][j]] = sm;
            w1[lay.uw_slots[i][j]] = sw;
        }
    }
    for &(a_s, b_s, p_s) in &lay.gt_um_prods {
        w1[p_s] = w1[a_s] * w1[b_s];
    }
    for &(a_s, b_s, p_s) in &lay.gt_uw_prods {
        w1[p_s] = w1[a_s] * w1[b_s];
    }
    if statement.mode == IntrinsicMode::NonlinearEnclosure {
        let s_g_f = BaseF::from_u64(statement.gram_slack_scale);
        let b_g = statement.gram_slack_bound;
        let two_bg_f = BaseF::from_u64(2 * b_g);
        let mut p_idx = 0usize;
        for i in 0..d {
            for j in 0..d {
                let mut sum_p = BaseF::ZERO;
                for _ in 0..d {
                    sum_p += w1[lay.gt_uw_prods[p_idx].2];
                    p_idx += 1;
                }
                let diff = sum_p - rat_to_base_f(&w1_mat[i][j])?;
                let sh = s_g_f * diff + BaseF::from_u64(b_g);
                if sh.as_canonical_u64() > 2 * b_g {
                    return Err(format!(
                        "Gramian transport slack out of range at ({i},{j}): got {}",
                        sh.as_canonical_u64()
                    ));
                }
                w1[lay.gram_shift_slots[i][j]] = sh;
                w1[lay.gram_rem_hi_slots[i][j]] = two_bg_f - sh;
            }
        }
    }

    // Gadget 5: Generalized eigenbasis on dark fiber (Q20)
    let mut lam0_q20 = 0u64;
    if r_dark > 0 {
        let dark = restrict_pencil_to_dark_fiber(w1_mat, m1, &c1.r)?;
        let gen_spec = dark
            .generalized
            .as_ref()
            .ok_or_else(|| "missing dark generalized spectrum".to_string())?;
        let mut v_q = vec![vec![0i64; r_dark]; r_dark];
        let mut lam_q = vec![0u64; r_dark];
        for j in 0..r_dark {
            let lval = (gen_spec.eigenvalues[j].max(0.0) * EIG_SCALE as f64).round();
            if !lval.is_finite() || lval < 0.0 || lval >= (1u64 << 28) as f64 {
                return Err(format!(
                    "dark eigenvalue {j} out of Q20 guard: {}",
                    gen_spec.eigenvalues[j]
                ));
            }
            lam_q[j] = lval as u64;
            w1[lay.eig_lam_slots[j]] = BaseF::from_u64(lam_q[j]);
            for i in 0..r_dark {
                v_q[i][j] = q20_round(gen_spec.eigenvectors[i][j])?;
                w1[lay.eig_v_slots[i][j]] = i64_to_base_f(v_q[i][j]);
                let shifted = (v_q[i][j] as i128 + (1i128 << 27)) as u64;
                w1[lay.eig_v_shift_slots[i][j]] = BaseF::from_u64(shifted);
            }
        }
        lam0_q20 = lam_q[0];
        for j in 0..(r_dark - 1) {
            if lam_q[j] < lam_q[j + 1] {
                return Err("dark eigenvalues not sorted descending".to_string());
            }
            w1[lay.eig_lam_diff_slots[j]] = BaseF::from_u64(lam_q[j] - lam_q[j + 1]);
        }

        // MV_q = round(M_q * V / S_e)
        let mut mv_q = vec![vec![0i64; r_dark]; r_dark];
        let s_e_i = EIG_SCALE as i128;
        let half_i = (EIG_SCALE / 2) as i128;
        for i in 0..r_dark {
            for j in 0..r_dark {
                let mut acc = 0i128;
                for k in 0..r_dark {
                    acc += (sys.dark_m_q20[i][k] as i128) * (v_q[k][j] as i128);
                }
                // Find integer mv_q such that mv_q * S_e - acc + S_e/2 in [0, S_e)
                // i.e. mv_q = floor((acc + S_e/2 - 1) / S_e) + 0? Let's derive cleanly:
                // 0 <= mv_q * S_e - acc + half < S_e
                // <=> acc - half <= mv_q * S_e < acc + half
                // <=> mv_q = ceil((acc - half) / S_e) = floor((acc - half + S_e - 1) / S_e) = floor((acc + half - 1) / S_e)
                let mv = (acc + half_i - 1).div_euclid(s_e_i);
                let rem = mv * s_e_i - acc + half_i;
                if rem < 0 || rem >= s_e_i {
                    return Err(format!("internal MV rounding invariant failed: rem={rem}"));
                }
                mv_q[i][j] = mv as i64;
                w1[lay.eig_mv_slots[i][j]] = i64_to_base_f(mv_q[i][j]);
                w1[lay.eig_rem_mv_slots[i][j]] = BaseF::from_u64(rem as u64);
            }
        }
        for &(a_s, b_s, p_s) in &lay.eig_v_mv_prods {
            w1[p_s] = w1[a_s] * w1[b_s];
        }

        let s_e_sq_i = (EIG_SCALE as i128) * (EIG_SCALE as i128);
        let tol_i = sys.eig_tol_sq as i128;
        for i in 0..r_dark {
            for j in 0..r_dark {
                let mut vt_mv = 0i128;
                for k in 0..r_dark {
                    vt_mv += (v_q[k][i] as i128) * (mv_q[k][j] as i128);
                }
                let target = if i == j { s_e_sq_i } else { 0 };
                let diff = vt_mv - target;
                if diff.abs() > tol_i {
                    return Err(format!(
                        "Gadget 5 M-orthonormality residual exceeded tolerance at ({i},{j}): |{diff}| > {tol_i}"
                    ));
                }
                let lo = (diff + tol_i) as u64;
                let hi = (2 * tol_i - (diff + tol_i)) as u64;
                w1[lay.eig_orth_lo_slots[i][j]] = BaseF::from_u64(lo);
                w1[lay.eig_orth_hi_slots[i][j]] = BaseF::from_u64(hi);

                let mvl_val = (mv_q[i][j] as i128) * (lam_q[j] as i128);
                w1[lay.eig_mvl_prods[i][j]] = i128_to_base_f(mvl_val);
                let mut wv = 0i128;
                for k in 0..r_dark {
                    wv += (sys.dark_w_q20[i][k] as i128) * (v_q[k][j] as i128);
                }
                let ediff = wv - mvl_val;
                if ediff.abs() > tol_i {
                    return Err(format!(
                        "Gadget 5 generalized eigenpair residual exceeded tolerance at ({i},{j}): |{ediff}| > {tol_i}"
                    ));
                }
                let elo = (ediff + tol_i) as u64;
                let ehi = (2 * tol_i - (ediff + tol_i)) as u64;
                w1[lay.eig_res_lo_slots[i][j]] = BaseF::from_u64(elo);
                w1[lay.eig_res_hi_slots[i][j]] = BaseF::from_u64(ehi);
            }
        }
    }

    // Gadget 6: Verdict & Nonlinear M-Enclosure (Q22)
    if statement.mode == IntrinsicMode::LinearExact {
        if let Some(vs) = lay.nl_verdict_slot {
            w1[vs] = BaseF::from_u64(statement.claimed_verdict_enum as u64);
        }
    } else {
        let nl = statement.nonlinear_params.as_ref().unwrap();
        let v_u = statement.claimed_verdict_enum as u64;
        if v_u != 2 && v_u != 3 {
            return Err(format!("invalid nonlinear claimed_verdict_enum {v_u}"));
        }
        let is_acc = 3 - v_u;
        w1[lay.nl_verdict_slot.unwrap()] = BaseF::from_u64(v_u);
        w1[lay.nl_is_accept_slot.unwrap()] = BaseF::from_u64(is_acc);

        let s_u = NL_SCALE as u128;
        let two_s_u = 2 * s_u;
        let mut s_vals = vec![0u64; t_len + 1];
        let mut r_vals = vec![0u64; t_len + 1];
        s_vals[0] = nl.rho_q22_ceil;
        r_vals[0] = 0;
        w1[lay.nl_s_slots[0]] = BaseF::from_u64(s_vals[0]);
        w1[lay.nl_r_slots[0]] = BaseF::ZERO;

        for j in 0..t_len {
            let sj = s_vals[j] as u128;
            let s_sq = (sj * sj).div_ceil(s_u);
            let rem_sq = s_sq * s_u - sj * sj;
            w1[lay.nl_s_sq_slots[j]] = BaseF::from_u64(s_sq as u64);
            w1[lay.nl_rem_sq_slots[j]] = BaseF::from_u64(rem_sq as u64);

            let num_s = (nl.l_m_q22 as u128) * sj + s_u * (nl.eps_quant_q22 as u128);
            let s_next = num_s.div_ceil(s_u);
            let slack_s = s_next * s_u - num_s;
            if s_next >= (1u128 << 30) {
                return Err(format!("s[{j}+1] exceeds 30-bit Q22 guard: {s_next}"));
            }
            s_vals[j + 1] = s_next as u64;
            w1[lay.nl_s_slots[j + 1]] = BaseF::from_u64(s_vals[j + 1]);
            w1[lay.nl_slack_s_slots[j]] = BaseF::from_u64(slack_s as u64);

            let num_r = 2 * (nl.l_m_q22 as u128) * (r_vals[j] as u128)
                + (nl.h_m_q22 as u128) * s_sq
                + two_s_u * (nl.eps_quant_q22 as u128);
            let r_next = num_r.div_ceil(two_s_u);
            let slack_r = r_next * two_s_u - num_r;
            if r_next >= (1u128 << 30) {
                return Err(format!("r[{j}+1] exceeds 30-bit Q22 guard: {r_next}"));
            }
            r_vals[j + 1] = r_next as u64;
            w1[lay.nl_r_slots[j + 1]] = BaseF::from_u64(r_vals[j + 1]);
            w1[lay.nl_slack_r_slots[j]] = BaseF::from_u64(slack_r as u64);
        }

        let mut step_errs = Vec::with_capacity(t_len);
        let mut sum_e_sq = 0u128;
        for j in 0..t_len {
            let num_e = (nl.l_q_q22 as u128) * (r_vals[j + 1] as u128)
                + s_u * (nl.eps_q_quant_q22 as u128);
            let e_val = num_e.div_ceil(s_u);
            let slack_e = e_val * s_u - num_e;
            if e_val >= (1u128 << 30) {
                return Err(format!("step_err[{j}] exceeds 30-bit Q22 guard: {e_val}"));
            }
            step_errs.push(e_val as u64);
            let e_sq = e_val * e_val;
            sum_e_sq += e_sq;
            w1[lay.nl_step_err_slots[j]] = BaseF::from_u64(e_val as u64);
            w1[lay.nl_slack_e_slots[j]] = BaseF::from_u64(slack_e as u64);
            w1[lay.nl_step_err_sq_slots[j]] = BaseF::from_u64(e_sq as u64);
        }

        let rk = isqrt_ceil_u128(sum_e_sq);
        let slack_rk = rk * rk - sum_e_sq;
        if rk >= (1u128 << 30) || slack_rk >= (1u128 << 31) {
            return Err(format!("R_k out of Q22 guard: rk={rk}, slack={slack_rk}"));
        }
        w1[lay.nl_rk_slot.unwrap()] = BaseF::from_u64(rk as u64);
        w1[lay.nl_slack_rk_slot.unwrap()] = BaseF::from_u64(slack_rk as u64);

        let ror = (rk * s_u).div_ceil(nl.rho_q22_floor as u128);
        let slack_div = ror * (nl.rho_q22_floor as u128) - rk * s_u;
        if ror >= (1u128 << 30) || slack_div >= (1u128 << 30) {
            return Err(format!("R_k/rho out of Q22 guard: ror={ror}"));
        }
        w1[lay.nl_rem_over_rho_slot.unwrap()] = BaseF::from_u64(ror as u64);
        w1[lay.nl_slack_div_slot.unwrap()] = BaseF::from_u64(slack_div as u64);

        let lam_target = 4u128 * (lam0_q20 as u128) * s_u;
        let sq_lam = isqrt_floor_u128(lam_target);
        let slack_sq = lam_target - sq_lam * sq_lam;
        w1[lay.nl_sqrt_lam_slot.unwrap()] = BaseF::from_u64(sq_lam as u64);
        w1[lay.nl_slack_sqrt_slot.unwrap()] = BaseF::from_u64(slack_sq as u64);

        if is_acc == 1 {
            for j in 0..=t_len {
                if s_vals[j] > nl.domain_tube_radius_q22 {
                    return Err(format!(
                        "cannot forge ACCEPT_INTRINSIC_NONLINEAR: s[{j}]={} > tube={}",
                        s_vals[j], nl.domain_tube_radius_q22
                    ));
                }
                w1[lay.nl_slack_dom_slots[j]] =
                    BaseF::from_u64(nl.domain_tube_radius_q22 - s_vals[j]);
            }
            for j in 0..t_len {
                if step_errs[j] >= nl.decision_margin_q22 {
                    return Err(format!(
                        "cannot forge ACCEPT_INTRINSIC_NONLINEAR: step_err[{j}]={} >= margin={}",
                        step_errs[j], nl.decision_margin_q22
                    ));
                }
                w1[lay.nl_slack_mar_slots[j]] =
                    BaseF::from_u64(nl.decision_margin_q22 - step_errs[j] - 1);
            }
            let needed = ror as u64 + nl.eig_tol_q22 + nl.obs_threshold_q22;
            if (sq_lam as u64) <= needed {
                return Err(format!(
                    "cannot forge ACCEPT_INTRINSIC_NONLINEAR: sqrt_lam={} <= rem/rho+tol+thr={needed}",
                    sq_lam
                ));
            }
            w1[lay.nl_slack_obs_slot.unwrap()] = BaseF::from_u64(sq_lam as u64 - needed - 1);
        } else {
            for j in 0..=t_len {
                w1[lay.nl_slack_dom_slots[j]] = BaseF::ZERO;
            }
            for j in 0..t_len {
                w1[lay.nl_slack_mar_slots[j]] = BaseF::ZERO;
            }
            w1[lay.nl_slack_obs_slot.unwrap()] = BaseF::ZERO;
        }
    }

    // Populate all bit-range decomposition slots directly from their target slots
    for br in &lay.bit_ranges {
        let val = w1[br.value_slot].as_canonical_u64();
        let max_val = if br.bit_slots.len() >= 64 {
            u64::MAX
        } else {
            (1u64 << br.bit_slots.len()) - 1
        };
        if val > max_val {
            return Err(format!(
                "bit-range check failed on slot {}: value {val} exceeds {}-bit ceiling {max_val}",
                br.value_slot,
                br.bit_slots.len()
            ));
        }
        for (b, &bslot) in br.bit_slots.iter().enumerate() {
            w1[bslot] = BaseF::from_u64((val >> b) & 1);
        }
    }

    Ok(w1)
}

fn isqrt_floor_u128(n: u128) -> u128 {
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

fn isqrt_ceil_u128(n: u128) -> u128 {
    let f = isqrt_floor_u128(n);
    if f * f == n {
        f
    } else {
        f + 1
    }
}

// ── WHIR PCS Construction (BLAKE3 Merkle + JohnsonBound + 100-bit security) ─

fn build_pcs(
    num_vars: usize,
    security_bits: usize,
    pow_bits: usize,
) -> Result<GaugeWhirPcs, String> {
    let fold_first = if num_vars >= 4 { 2 } else { 1 };
    let folding = FoldingFactor::Constant(fold_first);
    let schedule = folding
        .compute_folding_schedule(num_vars)
        .map_err(|e| format!("folding schedule error: {e:?}"))?;
    let num_rounds = schedule.len().saturating_sub(1);
    let mut round_rates = Vec::with_capacity(num_rounds);
    let mut rate = 2usize;
    for &f in schedule.iter().take(num_rounds) {
        rate += f - 1;
        round_rates.push(rate);
    }
    let params = ProtocolParameters {
        security_level: security_bits,
        pow_bits,
        folding_factor: folding,
        soundness_type: SecurityAssumption::JohnsonBound,
        starting_log_inv_rate: 2,
        round_log_inv_rates: round_rates,
    };
    let config = WhirConfig::<ExtF, BaseF, Blake3Challenger>::new(num_vars, params)
        .map_err(|e| format!("WhirConfig error: {e:?}"))?;
    let dft = Radix2DFTSmallBatch::<BaseF>::new(1 << config.max_fft_size());
    let mmcs = Blake3Mmcs::new(
        Blake3LeafHash::new(Blake3),
        Blake3Compress::new(Blake3),
        0,
    );
    Ok(GaugeWhirPcs::new(config, dft, mmcs))
}

fn new_transcript_challenger(
    statement: &IntrinsicPublicStatement,
    metadata: &HashBoundIntrinsicMetadata,
) -> Blake3Challenger {
    let mut seed = Vec::new();
    seed.extend_from_slice(TRANSCRIPT_DOMAIN_TAG);
    seed.extend_from_slice(statement.blake3_hex().as_bytes());
    seed.extend_from_slice(metadata.blake3_hex().as_bytes());
    let init_digest = blake3::hash(&seed);
    SerializingChallenger64::from_hasher(init_digest.as_bytes().to_vec(), Blake3)
}

#[derive(Clone, Serialize, Deserialize)]
struct InnerCryptoPayload {
    comm_w1: WhirCommit,
    comm_w2: WhirCommit,
    sc1_r1cs_rounds: Vec<[ExtF; 4]>,
    sc1_claimed_abc: [ExtF; 3],
    sc2_r1cs_inner_rounds: Vec<[ExtF; 3]>,
    sc2_claimed_w1_eval: ExtF,
    sc3_logup_inv_rounds: Vec<[ExtF; 4]>,
    sc3_claimed_w2_u: [ExtF; 2],
    sc4_logup_wire_rounds: Vec<[ExtF; 3]>,
    sc4_claimed_w1_u_eval: ExtF,
    sc5_logup_sum_rounds: Vec<[ExtF; 3]>,
    sc5_claimed_w2_sum_eval: ExtF,
    whir_proof_w1: WhirOpeningProof,
    whir_proof_w2: WhirOpeningProof,
}

// ── Public Statement Builder (Deterministic from Public Objects ONLY) ────

/// Compute deterministic `NonlinearPublicParams` from public `(c1, c2, M1, M2, nl_bounds)` ONLY.
/// Both prover and independent witness-free checker call this exact function!
pub fn derive_nonlinear_public_params(
    c1: &IntrinsicCircuit,
    c2: &IntrinsicCircuit,
    m1: &MatQ,
    m2: &MatQ,
    nl: &NonlinearBounds,
    eig_tol_cert: f64,
) -> Result<NonlinearPublicParams, String> {
    let rho = nl.ellipsoid_radius.to_f64();
    let tube = nl.domain_tube_radius.to_f64();
    let eps_q = nl.eps_quant.to_f64();
    let eps_qq = nl.eps_q_quant.to_f64();
    let obs_thr = nl.obs_threshold.to_f64();
    let margin = nl.decision_margin.to_f64();
    let eig_tol = nl.eig_tol.to_f64().max(eig_tol_cert);

    let roll1 = rollout_and_local_gramian_float(c1, &nl.nominal_input, 1, 0);
    let roll2 = rollout_and_local_gramian_float(c2, &nl.nominal_input, 1, 0);
    let encl1 = compute_intrinsic_regularity_and_enclosure(
        c1,
        m1,
        &roll1.states[0],
        rho,
        eps_q,
        eps_qq,
        c1.schedule.len(),
        tube,
    )?;
    let encl2 = compute_intrinsic_regularity_and_enclosure(
        c2,
        m2,
        &roll2.states[0],
        rho,
        eps_q,
        eps_qq,
        c2.schedule.len(),
        tube,
    )?;

    // Conservative rounding: upper-bound L_M, H_M, L_q, eps_quant, eps_q_quant, eig_tol, obs_threshold;
    // lower-bound decision_margin, domain_tube_radius, and rho (wait: rho is denominator of R_k/rho AND initial s_0,
    // so verify exact rational rho fits cleanly or use exact ceil for s_0 and floor for rho_div — here rho_q22 = round
    // when exact dyadic/decimal and conservative floor for division / ceil for s_0; for simplicity and soundness,
    // note rho in fixtures is 1/100, 1/200, 1: ceil(rho * 2^22) vs floor(rho * 2^22) differ by < 2.4e-7!).
    Ok(NonlinearPublicParams {
        nl_scale: NL_SCALE,
        l_m_q22: q22_ceil_u64(encl1.l_m.max(encl2.l_m))?,
        h_m_q22: q22_ceil_u64(encl1.h_m.max(encl2.h_m))?,
        l_q_q22: q22_ceil_u64(encl1.l_q.max(encl2.l_q))?,
        rho_q22_ceil: q22_ceil_u64(rho)?.max(1),
        rho_q22_floor: q22_floor_u64(rho)?.max(1),
        domain_tube_radius_q22: q22_floor_u64(tube)?,
        eps_quant_q22: q22_ceil_u64(eps_q)?,
        eps_q_quant_q22: q22_ceil_u64(eps_qq)?,
        obs_threshold_q22: q22_ceil_u64(obs_thr)?,
        decision_margin_q22: q22_floor_u64(margin)?,
        eig_tol_q22: q22_ceil_u64(eig_tol)?,
    })
}

pub fn build_public_statement_from_cert(
    cert: &IntrinsicCertificate,
    claimed_verdict_enum: u8,
    enforce_metric_source_gate: bool,
) -> Result<(IntrinsicPublicStatement, HashBoundIntrinsicMetadata), String> {
    let dark = restrict_pencil_to_dark_fiber(&cert.gramian_1, &cert.metric_1, &cert.circuit_1.r)?;
    let metadata = HashBoundIntrinsicMetadata::default_for(&cert.metric_source);

    // Choose deterministic gram_slack_scale divisible by lcm_denoms(W1, W2, gramian_tol)
    let (gram_slack_scale, gram_slack_bound) = match cert.mode {
        IntrinsicMode::LinearExact => (1u64, 0u64),
        IntrinsicMode::NonlinearEnclosure => {
            let tol = cert
                .gramian_tol
                .clone()
                .unwrap_or_else(|| Rat::new(1, 1_000_000));
            let mut rats = Vec::new();
            collect_mat_rationals(&cert.gramian_1, &mut rats);
            collect_mat_rationals(&cert.gramian_2, &mut rats);
            rats.push(tol.clone());
            let base_lcm = Rat::lcm_denoms(rats.iter());
            // Multiply by 16 to absorb common dyadic gauge denominators (e.g., 1/4^2 = 1/16 in PKNT)
            let scale_big = &base_lcm * BigInt::from(16);
            let scale_u = u64::try_from(&scale_big)
                .map_err(|_| "gram_slack_scale exceeds u64".to_string())?;
            if scale_u == 0 || scale_u > (1u64 << 32) {
                return Err(format!("gram_slack_scale {scale_u} out of 32-bit guard"));
            }
            let bound = (tol.to_f64() * scale_u as f64).floor() as u64;
            (scale_u, bound)
        }
    };

    // Certified Q20 residual tolerance for Gadget 5 (32 ULPs ≈ 3.05e-5 covers Q20 quantization error cleanly)
    let eig_tol_cert_q20: u64 = 32;
    let eig_tol_cert_f = (eig_tol_cert_q20 as f64) / (EIG_SCALE as f64);

    let nonlinear_params = match cert.mode {
        IntrinsicMode::LinearExact => None,
        IntrinsicMode::NonlinearEnclosure => {
            let nl = cert
                .nonlinear_bounds
                .as_ref()
                .ok_or_else(|| "missing nonlinear_bounds".to_string())?;
            Some(derive_nonlinear_public_params(
                &cert.circuit_1,
                &cert.circuit_2,
                &cert.metric_1,
                &cert.metric_2,
                nl,
                eig_tol_cert_f,
            )?)
        }
    };

    let stmt = IntrinsicPublicStatement {
        schema_version: STATEMENT_SCHEMA_VERSION.to_string(),
        mode: cert.mode,
        circuit_1_blake3: blake3_json_hex(DOMAIN_CIRCUIT, &cert.circuit_1),
        circuit_2_blake3: blake3_json_hex(DOMAIN_CIRCUIT, &cert.circuit_2),
        metric_1_blake3: blake3_json_hex(DOMAIN_METRIC, &cert.metric_1),
        metric_2_blake3: blake3_json_hex(DOMAIN_METRIC, &cert.metric_2),
        gramian_1_blake3: blake3_json_hex(DOMAIN_GRAMIAN, &cert.gramian_1),
        gramian_2_blake3: blake3_json_hex(DOMAIN_GRAMIAN, &cert.gramian_2),
        metric_source_id: metric_source_to_id(&cert.metric_source),
        state_dim: cert.circuit_1.state_dim,
        hidden_dim: cert.circuit_1.hidden_dim,
        dark_dim: dark.dark_dim,
        horizon_t: cert.circuit_1.schedule.len(),
        gram_slack_scale,
        gram_slack_bound,
        eig_scale: EIG_SCALE,
        eig_tol_cert_q20,
        nonlinear_params,
        claimed_verdict_enum,
        metadata_blake3: metadata.blake3_hex(),
        enforce_metric_source_gate,
    };

    Ok((stmt, metadata))
}

// ── End-to-End Prover & Independent Witness-Free Verifier ────────────────

/// Generate a REAL `p3-whir` + Haböck LogUp + 5-sumcheck receipt for all 6 `GAUGE-02` gadgets.
///
/// NOTE: `zero_knowledge` is strictly `false` (transparent standard-mode WHIR + unmasked sumcheck).
pub fn prove_intrinsic_whir_logup(
    cert: &IntrinsicCertificate,
    claimed_verdict_enum: u8,
    security_bits: usize,
    pow_bits: usize,
) -> Result<IntrinsicWhirReceipt, String> {
    prove_intrinsic_whir_logup_with_gate(cert, claimed_verdict_enum, security_bits, pow_bits, true)
}

/// Diagnostic prover allowing `enforce_metric_source_gate = false` ONLY to demonstrate the
/// Layer-1 (algebraic proof) vs Layer-2 (non-circular metric provenance) boundary on
/// `neg_circular_metric_from_gramian.json`.
pub fn prove_intrinsic_whir_logup_with_gate(
    cert: &IntrinsicCertificate,
    claimed_verdict_enum: u8,
    security_bits: usize,
    pow_bits: usize,
    enforce_metric_source_gate: bool,
) -> Result<IntrinsicWhirReceipt, String> {
    let t0 = Instant::now();

    // Verify certificate commitments before proving
    if blake3_json_hex(DOMAIN_CIRCUIT, &cert.circuit_1) != cert.commitments.circuit_1_blake3
        || blake3_json_hex(DOMAIN_CIRCUIT, &cert.circuit_2) != cert.commitments.circuit_2_blake3
        || blake3_json_hex(DOMAIN_METRIC, &cert.metric_1) != cert.commitments.metric_1_blake3
        || blake3_json_hex(DOMAIN_METRIC, &cert.metric_2) != cert.commitments.metric_2_blake3
        || blake3_json_hex(DOMAIN_GRAMIAN, &cert.gramian_1) != cert.commitments.gramian_1_blake3
        || blake3_json_hex(DOMAIN_GRAMIAN, &cert.gramian_2) != cert.commitments.gramian_2_blake3
    {
        return Err("certificate BLAKE3 commitments do not match payload".to_string());
    }

    let (statement, metadata) =
        build_public_statement_from_cert(cert, claimed_verdict_enum, enforce_metric_source_gate)?;

    // Layer-2 anti-wraparound overflow guard
    let mut all_rats = Vec::new();
    collect_circuit_rationals(&cert.circuit_1, &mut all_rats);
    collect_circuit_rationals(&cert.circuit_2, &mut all_rats);
    collect_mat_rationals(&cert.metric_1, &mut all_rats);
    collect_mat_rationals(&cert.metric_2, &mut all_rats);
    collect_mat_rationals(&cert.gramian_1, &mut all_rats);
    collect_mat_rationals(&cert.gramian_2, &mut all_rats);
    collect_witness_rationals(&cert.witness, &mut all_rats);
    let (common_denom, max_abs) = check_no_modular_wraparound(all_rats.iter())?;

    // Compile all 6 gadgets into public R1CS + Haböck LogUp
    let sys = compile_public_intrinsic_system(
        &statement,
        &cert.circuit_1,
        &cert.circuit_2,
        &cert.metric_1,
        &cert.metric_2,
        &cert.gramian_1,
        &cert.gramian_2,
    )?;

    let w1 = populate_w1(
        &sys,
        &statement,
        &cert.circuit_1,
        &cert.circuit_2,
        &cert.metric_1,
        &cert.metric_2,
        &cert.gramian_1,
        &cert.gramian_2,
        &cert.witness,
    )?;

    // Verify all R1CS gates honestly before committing
    for (g_idx, gate) in sys.gates.iter().enumerate() {
        let av = eval_sparse_lin(&gate.a, &w1);
        let bv = eval_sparse_lin(&gate.b, &w1);
        let cv = eval_sparse_lin(&gate.c, &w1);
        if av * bv != cv {
            return Err(format!(
                "witness fails R1CS gate {g_idx} before proving (cannot forge honest proof)"
            ));
        }
    }

    // Build WHIR PCS instances
    let pcs1 = build_pcs(sys.w1_num_vars_log2, security_bits, pow_bits)?;
    let w2_table_vars = sys.w2_num_vars_log2;
    let fold2 = pcs1.folding_factor.at_round(0);
    let table1 = Table::new(RowMajorMatrix::new(w1.clone(), sys.w1_len));
    let wit1 = SuffixProver::<BaseF, ExtF>::new_witness(vec![table1], fold2);
    let pcs1_exact = build_pcs(wit1.num_variables(), security_bits, pow_bits)?;

    let mut ch = new_transcript_challenger(&statement, &metadata);

    // Stage 1: Commit W1 via WHIR
    let mut ds1 = DomainSeparator::new(vec![]);
    pcs1_exact.add_domain_separator::<DIGEST_BYTES>(&mut ds1);
    ds1.observe_domain_separator(&mut ch);
    let (comm_w1, pd1) =
        <GaugeWhirPcs as MultilinearPcs<ExtF, Blake3Challenger>>::commit(&pcs1_exact, wit1, &mut ch);

    // Sample post-commitment Haböck LogUp challenges (eta, beta) in ExtF (128-bit)
    let eta: ExtF = ch.sample_algebra_element();
    let beta: ExtF = ch.sample_algebra_element();

    let mut u_vec = vec![ExtF::ZERO; sys.w2_len];
    let mut w2_ext = vec![ExtF::ZERO; sys.w2_len];
    let mut w2_c0 = vec![BaseF::ZERO; sys.w2_len];
    let mut w2_c1 = vec![BaseF::ZERO; sys.w2_len];
    for (k, entry) in sys.logup_entries.iter().enumerate() {
        let mut acc = ExtF::ZERO;
        let mut eta_pow = ExtF::ONE;
        for &slot in &entry.wire_slots {
            acc += eta_pow * ext_from_base(w1[slot]);
            eta_pow *= eta;
        }
        u_vec[k] = acc;
        let inv = (beta - acc)
            .try_inverse()
            .ok_or_else(|| "LogUp pole hit".to_string())?;
        w2_ext[k] = inv;
        let [c0, c1_e] = ext_to_pair(inv);
        w2_c0[k] = c0;
        w2_c1[k] = c1_e;
    }

    // Verify per-visit Haböck LogUp rational-sum identities honestly before Stage 2
    for (visit_idx, tbl) in sys.public_tables.iter().enumerate() {
        let mut lhs_sum = ExtF::ZERO;
        for (k, entry) in sys.logup_entries.iter().enumerate() {
            if entry.visit == visit_idx {
                lhs_sum += w2_ext[k];
            }
        }
        let mut rhs_sum = ExtF::ZERO;
        for tup in tbl {
            let mut val = ExtF::ZERO;
            let mut eta_pow = ExtF::ONE;
            for &x in tup {
                val += eta_pow * ext_from_base(x);
                eta_pow *= eta;
            }
            rhs_sum += (beta - val)
                .try_inverse()
                .ok_or_else(|| "LogUp public table pole hit".to_string())?;
        }
        if lhs_sum != rhs_sum {
            return Err(format!(
                "witness fails Haböck LogUp multiset check at visit {visit_idx}"
            ));
        }
    }

    // Stage 2: Commit W2 ([c0, c1]) via WHIR
    let mut w2_rows = Vec::with_capacity(2 * sys.w2_len);
    w2_rows.extend_from_slice(&w2_c0);
    w2_rows.extend_from_slice(&w2_c1);
    let table2 = Table::new(RowMajorMatrix::new(w2_rows, sys.w2_len));
    let wit2 = SuffixProver::<BaseF, ExtF>::new_witness(vec![table2], fold2);
    let pcs2_exact = build_pcs(wit2.num_variables(), security_bits, pow_bits)?;

    let mut ds2 = DomainSeparator::new(vec![]);
    pcs2_exact.add_domain_separator::<DIGEST_BYTES>(&mut ds2);
    ds2.observe_domain_separator(&mut ch);
    let (comm_w2, pd2) =
        <GaugeWhirPcs as MultilinearPcs<ExtF, Blake3Challenger>>::commit(&pcs2_exact, wit2, &mut ch);

    // Sumcheck #1: R1CS outer (deg 3)
    let tau1: Vec<ExtF> = (0..sys.r1cs_num_vars_log2)
        .map(|_| ch.sample_algebra_element())
        .collect();
    let eq_tau1 = eval_eq_table(&tau1);
    let r1cs_len = 1usize << sys.r1cs_num_vars_log2;
    let mut a_evals = vec![ExtF::ZERO; r1cs_len];
    let mut b_evals = vec![ExtF::ZERO; r1cs_len];
    let mut c_evals = vec![ExtF::ZERO; r1cs_len];
    for (idx, gate) in sys.gates.iter().enumerate() {
        a_evals[idx] = ext_from_base(eval_sparse_lin(&gate.a, &w1));
        b_evals[idx] = ext_from_base(eval_sparse_lin(&gate.b, &w1));
        c_evals[idx] = ext_from_base(eval_sparse_lin(&gate.c, &w1));
    }
    let (sc1_r1cs_rounds, r1_pt, sc1_claimed_abc) = prove_sumcheck_r1cs(
        eq_tau1,
        a_evals,
        b_evals,
        c_evals,
        sys.r1cs_num_vars_log2,
        &mut ch,
    );
    for &v in &sc1_claimed_abc {
        ch.observe_algebra_element(v);
    }

    // Sumcheck #2: R1CS inner linear reduction (deg 2)
    let gamma1: ExtF = ch.sample_algebra_element();
    let gamma1_sq = gamma1 * gamma1;
    let eq_r1 = eval_eq_table(r1_pt.as_slice());
    let mut c_r1 = vec![ExtF::ZERO; sys.w1_len];
    for (idx, gate) in sys.gates.iter().enumerate() {
        let w = eq_r1[idx];
        for &(slot, coeff) in &gate.a {
            c_r1[slot] += w * ext_from_base(coeff);
        }
        let wg = w * gamma1;
        for &(slot, coeff) in &gate.b {
            c_r1[slot] += wg * ext_from_base(coeff);
        }
        let wg2 = w * gamma1_sq;
        for &(slot, coeff) in &gate.c {
            c_r1[slot] += wg2 * ext_from_base(coeff);
        }
    }
    let w1_ext: Vec<ExtF> = w1.iter().map(|&x| ext_from_base(x)).collect();
    let (sc2_r1cs_inner_rounds, r_in_pt, _, sc2_claimed_w1_eval) =
        prove_sumcheck_deg2(c_r1, w1_ext.clone(), sys.w1_num_vars_log2, &mut ch);
    ch.observe_algebra_element(sc2_claimed_w1_eval);

    // Sumcheck #3: LogUp inverse well-formedness (deg 3)
    let tau2: Vec<ExtF> = (0..w2_table_vars)
        .map(|_| ch.sample_algebra_element())
        .collect();
    let mut eq_tau2_sel = eval_eq_table(&tau2);
    for k in sys.logup_entries.len()..sys.w2_len {
        eq_tau2_sel[k] = ExtF::ZERO;
    }
    let (sc3_logup_inv_rounds, r2_pt, sc3_claimed_w2_u) = prove_sumcheck_logup_inv(
        eq_tau2_sel,
        w2_ext.clone(),
        u_vec,
        beta,
        w2_table_vars,
        &mut ch,
    );
    for &v in &sc3_claimed_w2_u {
        ch.observe_algebra_element(v);
    }

    // Sumcheck #4: LogUp wire binding (deg 2)
    let eq_r2 = eval_eq_table(r2_pt.as_slice());
    let mut c_u = vec![ExtF::ZERO; sys.w1_len];
    for (k, entry) in sys.logup_entries.iter().enumerate() {
        let wk = eq_r2[k];
        let mut eta_pow = ExtF::ONE;
        for &slot in &entry.wire_slots {
            c_u[slot] += wk * eta_pow;
            eta_pow *= eta;
        }
    }
    let (sc4_logup_wire_rounds, r_u_pt, _, sc4_claimed_w1_u_eval) =
        prove_sumcheck_deg2(c_u, w1_ext, sys.w1_num_vars_log2, &mut ch);
    ch.observe_algebra_element(sc4_claimed_w1_u_eval);

    // Sumcheck #5: Per-visit LogUp rational sum (deg 2)
    let nu: ExtF = ch.sample_algebra_element();
    let mut nu_pows = Vec::with_capacity(sys.public_tables.len());
    let mut cur_nu = ExtF::ONE;
    for _ in 0..sys.public_tables.len() {
        nu_pows.push(cur_nu);
        cur_nu *= nu;
    }
    let mut l_visit = vec![ExtF::ZERO; sys.w2_len];
    for (k, entry) in sys.logup_entries.iter().enumerate() {
        l_visit[k] = nu_pows[entry.visit];
    }
    let (sc5_logup_sum_rounds, r3_pt, _, sc5_claimed_w2_sum_eval) =
        prove_sumcheck_deg2(l_visit, w2_ext, w2_table_vars, &mut ch);
    ch.observe_algebra_element(sc5_claimed_w2_sum_eval);

    // WHIR Prescribed-Point Openings for W1 and W2
    let proto1 = OpeningProtocol::new(vec![TableSpec::new(
        TableShape::new(sys.w1_num_vars_log2, 1),
        vec![
            OpeningBatch::new(vec![0], vec![]),
            OpeningBatch::new(vec![0], vec![]),
            OpeningBatch::new(vec![0], vec![]),
        ],
    )])
    .pad_to_min_num_variables(pcs1_exact.folding_factor.at_round(0));
    let pts1 = vec![
        Point::hypercube(0, sys.w1_num_vars_log2),
        r_in_pt,
        r_u_pt,
    ];
    let whir_proof_w1 = pcs1_exact.open_at(pd1, &proto1, &pts1, &mut ch);

    let proto2 = OpeningProtocol::new(vec![TableSpec::new(
        TableShape::new(w2_table_vars, 2),
        vec![
            OpeningBatch::new(vec![0, 1], vec![]),
            OpeningBatch::new(vec![0, 1], vec![]),
        ],
    )])
    .pad_to_min_num_variables(pcs2_exact.folding_factor.at_round(0));
    let pts2 = vec![r2_pt, r3_pt];
    let whir_proof_w2 = pcs2_exact.open_at(pd2, &proto2, &pts2, &mut ch);

    let payload = InnerCryptoPayload {
        comm_w1,
        comm_w2,
        sc1_r1cs_rounds,
        sc1_claimed_abc,
        sc2_r1cs_inner_rounds,
        sc2_claimed_w1_eval,
        sc3_logup_inv_rounds,
        sc3_claimed_w2_u,
        sc4_logup_wire_rounds,
        sc4_claimed_w1_u_eval,
        sc5_logup_sum_rounds,
        sc5_claimed_w2_sum_eval,
        whir_proof_w1,
        whir_proof_w2,
    };
    let proof_bytes = bincode::serialize(&payload)
        .map_err(|e| format!("failed to serialize WHIR/LogUp payload: {e}"))?;
    let proof_bytes_len = proof_bytes.len();

    Ok(IntrinsicWhirReceipt {
        schema_version: RECEIPT_SCHEMA_VERSION.to_string(),
        zero_knowledge: false,
        statement,
        metadata,
        whir_params: WhirParamsSummary {
            backend: WHIR_BACKEND_PIN.to_string(),
            field: "Goldilocks F_p (p = 2^64 - 2^32 + 1) -> F_{p^2} (128-bit)".to_string(),
            hash: "BLAKE3 (32-byte Merkle & Fiat-Shamir)".to_string(),
            soundness_assumption: "JohnsonBound".to_string(),
            security_bits,
            pow_bits,
            starting_log_inv_rate: 2,
            w1_log2_size: sys.w1_num_vars_log2,
            w2_log2_size: w2_table_vars,
        },
        arithmetization: IntrinsicArithSummary {
            w1_active_vars: sys.num_w1_vars,
            w1_padded_len: sys.w1_len,
            r1cs_gates: sys.gates.len(),
            logup_lookups: sys.logup_entries.len(),
            w2_padded_len: sys.w2_len,
            common_denom_checked: common_denom,
            max_abs_scaled_int: max_abs,
            overflow_guard_passed: true,
            gadget_gates: sys.gadget_gates,
        },
        proof_bytes_hex: hex::encode(&proof_bytes),
        proof_bytes_len,
        prove_elapsed_us: t0.elapsed().as_micros(),
    })
}

/// Independent, WITNESS-FREE fail-closed verifier checking a serialized `IntrinsicWhirReceipt`
/// given ONLY public `(c1, c2, M1, M2, W1, W2, optional_nl_bounds, gramian_tol)`.
///
/// NEVER receives or reads `G`, `G_inv`, `perm`, `scales`, `L`, `D`, `V_1`, `Lambda`, or `s_seq`/`r_seq`!
pub fn verify_intrinsic_whir_logup_independent(
    c1: &IntrinsicCircuit,
    c2: &IntrinsicCircuit,
    m1: &MatQ,
    m2: &MatQ,
    w1: &MatQ,
    w2: &MatQ,
    nl_bounds: Option<&NonlinearBounds>,
    gramian_tol: Option<&Rat>,
    receipt: &IntrinsicWhirReceipt,
) -> IndependentIntrinsicCheckReport {
    let t0 = Instant::now();
    let mut reasons = Vec::new();
    let mut schema_and_metadata_ok = true;
    let mut commitment_binding_ok = true;
    let mut r1cs_sumcheck_ok = false;
    let mut logup_sumcheck_ok = false;
    let mut whir_openings_ok = false;
    let mut semantic_overflow_guard_ok = false;

    // 1. Fail-closed schema, non-ZK disclosure, and digest binding checks
    if receipt.schema_version != RECEIPT_SCHEMA_VERSION {
        schema_and_metadata_ok = false;
        reasons.push(format!("unsupported receipt schema_version '{}'", receipt.schema_version));
    }
    if receipt.statement.schema_version != STATEMENT_SCHEMA_VERSION {
        schema_and_metadata_ok = false;
        reasons.push(format!("unsupported statement schema_version '{}'", receipt.statement.schema_version));
    }
    if receipt.zero_knowledge {
        schema_and_metadata_ok = false;
        reasons.push("false zero-knowledge claim rejected: standard WHIR + unmasked sumcheck is NOT zero knowledge".to_string());
    }
    if receipt.whir_params.soundness_assumption != "JohnsonBound"
        || receipt.whir_params.security_bits < 80
    {
        schema_and_metadata_ok = false;
        reasons.push("receipt WHIR params violate required JohnsonBound >= 80-bit policy".to_string());
    }
    if receipt.metadata.blake3_hex() != receipt.statement.metadata_blake3 {
        schema_and_metadata_ok = false;
        commitment_binding_ok = false;
        reasons.push("hash-bound metadata BLAKE3 digest mismatch".to_string());
    }
    if blake3_json_hex(DOMAIN_CIRCUIT, c1) != receipt.statement.circuit_1_blake3 {
        commitment_binding_ok = false;
        reasons.push("public circuit_1 BLAKE3 digest mismatch".to_string());
    }
    if blake3_json_hex(DOMAIN_CIRCUIT, c2) != receipt.statement.circuit_2_blake3 {
        commitment_binding_ok = false;
        reasons.push("public circuit_2 BLAKE3 digest mismatch".to_string());
    }
    if blake3_json_hex(DOMAIN_METRIC, m1) != receipt.statement.metric_1_blake3 {
        commitment_binding_ok = false;
        reasons.push("public metric_1 BLAKE3 digest mismatch".to_string());
    }
    if blake3_json_hex(DOMAIN_METRIC, m2) != receipt.statement.metric_2_blake3 {
        commitment_binding_ok = false;
        reasons.push("public metric_2 BLAKE3 digest mismatch".to_string());
    }
    if blake3_json_hex(DOMAIN_GRAMIAN, w1) != receipt.statement.gramian_1_blake3 {
        commitment_binding_ok = false;
        reasons.push("public gramian_1 BLAKE3 digest mismatch".to_string());
    }
    if blake3_json_hex(DOMAIN_GRAMIAN, w2) != receipt.statement.gramian_2_blake3 {
        commitment_binding_ok = false;
        reasons.push("public gramian_2 BLAKE3 digest mismatch".to_string());
    }

    // 2. Semantic anti-wraparound overflow guard on public objects
    let mut pub_rats = Vec::new();
    collect_circuit_rationals(c1, &mut pub_rats);
    collect_circuit_rationals(c2, &mut pub_rats);
    collect_mat_rationals(m1, &mut pub_rats);
    collect_mat_rationals(m2, &mut pub_rats);
    collect_mat_rationals(w1, &mut pub_rats);
    collect_mat_rationals(w2, &mut pub_rats);
    match check_no_modular_wraparound(pub_rats.iter()) {
        Ok((pub_lcm, _)) => {
            if receipt.arithmetization.overflow_guard_passed
                && receipt.arithmetization.common_denom_checked as u128 <= MAX_COMMON_DENOM
                && receipt.arithmetization.max_abs_scaled_int as u128 <= MAX_ABS_SCALED_INT
                && receipt.arithmetization.common_denom_checked % pub_lcm == 0
            {
                semantic_overflow_guard_ok = true;
            } else {
                reasons.push("receipt overflow guard metadata failed ceiling/divisibility check".to_string());
            }
        }
        Err(e) => reasons.push(e),
    }

    // 3. Strict hex & bincode deserialization (reject truncated or trailing garbage bytes)
    let raw_bytes = match hex::decode(&receipt.proof_bytes_hex) {
        Ok(b) => b,
        Err(e) => {
            reasons.push(format!("malformed proof_bytes_hex: {e}"));
            return reject_check(
                schema_and_metadata_ok,
                commitment_binding_ok,
                r1cs_sumcheck_ok,
                logup_sumcheck_ok,
                whir_openings_ok,
                semantic_overflow_guard_ok,
                receipt.proof_bytes_len,
                t0,
                reasons,
            );
        }
    };
    if raw_bytes.len() != receipt.proof_bytes_len {
        schema_and_metadata_ok = false;
        reasons.push(format!(
            "proof_bytes_len mismatch: header {} != actual {}",
            receipt.proof_bytes_len,
            raw_bytes.len()
        ));
    }
    let payload: InnerCryptoPayload = match bincode::deserialize(&raw_bytes) {
        Ok(p) => {
            let expected_len = bincode::serialized_size(&p).unwrap_or(0) as usize;
            if expected_len != raw_bytes.len() {
                schema_and_metadata_ok = false;
                reasons.push(format!(
                    "trailing garbage bytes in proof payload: parsed {expected_len}, total {}",
                    raw_bytes.len()
                ));
            }
            p
        }
        Err(e) => {
            reasons.push(format!("bincode deserialization failed: {e}"));
            return reject_check(
                schema_and_metadata_ok,
                commitment_binding_ok,
                r1cs_sumcheck_ok,
                logup_sumcheck_ok,
                whir_openings_ok,
                semantic_overflow_guard_ok,
                raw_bytes.len(),
                t0,
                reasons,
            );
        }
    };

    // 4. Recompile ALL 6 gadgets deterministically from public inputs ONLY
    let sys = match compile_public_intrinsic_system(&receipt.statement, c1, c2, m1, m2, w1, w2) {
        Ok(s) => s,
        Err(e) => {
            reasons.push(format!("public system compilation failed: {e}"));
            return reject_check(
                schema_and_metadata_ok,
                commitment_binding_ok,
                r1cs_sumcheck_ok,
                logup_sumcheck_ok,
                whir_openings_ok,
                semantic_overflow_guard_ok,
                raw_bytes.len(),
                t0,
                reasons,
            );
        }
    };

    if sys.w1_num_vars_log2 != receipt.whir_params.w1_log2_size
        || sys.w2_num_vars_log2 != receipt.whir_params.w2_log2_size
        || sys.gates.len() != receipt.arithmetization.r1cs_gates
        || sys.logup_entries.len() != receipt.arithmetization.logup_lookups
    {
        reasons.push("arithmetization dimension summary disagrees with compiled public system".to_string());
    }

    // 5. Reconstruct independent WHIR verifiers & replay BLAKE3 Fiat-Shamir transcript
    let sec = receipt.whir_params.security_bits;
    let pow = receipt.whir_params.pow_bits;
    let base_pcs = match build_pcs(sys.w1_num_vars_log2, sec, pow) {
        Ok(p) => p,
        Err(e) => {
            reasons.push(e);
            return reject_check(
                schema_and_metadata_ok,
                commitment_binding_ok,
                r1cs_sumcheck_ok,
                logup_sumcheck_ok,
                whir_openings_ok,
                semantic_overflow_guard_ok,
                raw_bytes.len(),
                t0,
                reasons,
            );
        }
    };
    let fold0 = base_pcs.folding_factor.at_round(0);

    let proto1 = OpeningProtocol::new(vec![TableSpec::new(
        TableShape::new(sys.w1_num_vars_log2, 1),
        vec![
            OpeningBatch::new(vec![0], vec![]),
            OpeningBatch::new(vec![0], vec![]),
            OpeningBatch::new(vec![0], vec![]),
        ],
    )])
    .pad_to_min_num_variables(fold0);

    let proto2 = OpeningProtocol::new(vec![TableSpec::new(
        TableShape::new(sys.w2_num_vars_log2, 2),
        vec![
            OpeningBatch::new(vec![0, 1], vec![]),
            OpeningBatch::new(vec![0, 1], vec![]),
        ],
    )])
    .pad_to_min_num_variables(fold0);

    let w1_stacked_vars = SuffixProver::<BaseF, ExtF>::new_witness(
        vec![Table::zero(1, sys.w1_num_vars_log2)],
        fold0,
    )
    .num_variables();
    let w2_stacked_vars = SuffixProver::<BaseF, ExtF>::new_witness(
        vec![Table::zero(2, sys.w2_num_vars_log2)],
        fold0,
    )
    .num_variables();

    let (pcs1, pcs2) = match (
        build_pcs(w1_stacked_vars, sec, pow),
        build_pcs(w2_stacked_vars, sec, pow),
    ) {
        (Ok(p1), Ok(p2)) => (p1, p2),
        (Err(e), _) | (_, Err(e)) => {
            reasons.push(e);
            return reject_check(
                schema_and_metadata_ok,
                commitment_binding_ok,
                r1cs_sumcheck_ok,
                logup_sumcheck_ok,
                whir_openings_ok,
                semantic_overflow_guard_ok,
                raw_bytes.len(),
                t0,
                reasons,
            );
        }
    };

    let mut ch = new_transcript_challenger(&receipt.statement, &receipt.metadata);

    let mut ds1 = DomainSeparator::new(vec![]);
    pcs1.add_domain_separator::<DIGEST_BYTES>(&mut ds1);
    ds1.observe_domain_separator(&mut ch);
    ch.observe(payload.comm_w1.clone());

    let eta: ExtF = ch.sample_algebra_element();
    let beta: ExtF = ch.sample_algebra_element();

    let mut ds2 = DomainSeparator::new(vec![]);
    pcs2.add_domain_separator::<DIGEST_BYTES>(&mut ds2);
    ds2.observe_domain_separator(&mut ch);
    ch.observe(payload.comm_w2.clone());

    // Sumcheck #1 (R1CS outer)
    let tau1: Vec<ExtF> = (0..sys.r1cs_num_vars_log2)
        .map(|_| ch.sample_algebra_element())
        .collect();
    let (r1_pt, sc1_ok) = match verify_sumcheck_deg3_zero(
        &payload.sc1_r1cs_rounds,
        sys.r1cs_num_vars_log2,
        &mut ch,
    ) {
        Ok((pt, final_val)) => {
            for &v in &payload.sc1_claimed_abc {
                ch.observe_algebra_element(v);
            }
            let eq_val = eval_eq_points(&tau1, pt.as_slice());
            let [va, vb, vc] = payload.sc1_claimed_abc;
            if eq_val * (va * vb - vc) == final_val {
                (pt, true)
            } else {
                reasons.push("Sumcheck #1 (R1CS outer) terminal identity failed".to_string());
                (pt, false)
            }
        }
        Err(e) => {
            reasons.push(format!("Sumcheck #1 error: {e}"));
            (Point::new(vec![ExtF::ZERO; sys.r1cs_num_vars_log2]), false)
        }
    };

    // Sumcheck #2 (R1CS inner)
    let gamma1: ExtF = ch.sample_algebra_element();
    let gamma1_sq = gamma1 * gamma1;
    let [va, vb, vc] = payload.sc1_claimed_abc;
    let sc2_target = va + gamma1 * vb + gamma1_sq * vc;
    let (r_in_pt, sc2_ok) = match verify_sumcheck_deg2(
        &payload.sc2_r1cs_inner_rounds,
        sc2_target,
        sys.w1_num_vars_log2,
        &mut ch,
    ) {
        Ok((pt, final_val)) => {
            ch.observe_algebra_element(payload.sc2_claimed_w1_eval);
            let eq_r1 = eval_eq_table(r1_pt.as_slice());
            let mut c_r1 = vec![ExtF::ZERO; sys.w1_len];
            for (idx, gate) in sys.gates.iter().enumerate() {
                let w = eq_r1[idx];
                for &(slot, coeff) in &gate.a {
                    c_r1[slot] += w * ext_from_base(coeff);
                }
                let wg = w * gamma1;
                for &(slot, coeff) in &gate.b {
                    c_r1[slot] += wg * ext_from_base(coeff);
                }
                let wg2 = w * gamma1_sq;
                for &(slot, coeff) in &gate.c {
                    c_r1[slot] += wg2 * ext_from_base(coeff);
                }
            }
            let c_r1_at_rin = eval_mle(&c_r1, pt.as_slice());
            if c_r1_at_rin * payload.sc2_claimed_w1_eval == final_val {
                (pt, true)
            } else {
                reasons.push("Sumcheck #2 (R1CS inner) terminal identity failed".to_string());
                (pt, false)
            }
        }
        Err(e) => {
            reasons.push(format!("Sumcheck #2 error: {e}"));
            (Point::new(vec![ExtF::ZERO; sys.w1_num_vars_log2]), false)
        }
    };
    r1cs_sumcheck_ok = sc1_ok && sc2_ok;

    // Sumcheck #3 (LogUp inverse)
    let tau2: Vec<ExtF> = (0..sys.w2_num_vars_log2)
        .map(|_| ch.sample_algebra_element())
        .collect();
    let (r2_pt, sc3_ok) = match verify_sumcheck_deg3_zero(
        &payload.sc3_logup_inv_rounds,
        sys.w2_num_vars_log2,
        &mut ch,
    ) {
        Ok((pt, final_val)) => {
            for &v in &payload.sc3_claimed_w2_u {
                ch.observe_algebra_element(v);
            }
            let mut eq_tau2_sel = eval_eq_table(&tau2);
            for k in sys.logup_entries.len()..sys.w2_len {
                eq_tau2_sel[k] = ExtF::ZERO;
            }
            let e_at_r2 = eval_mle(&eq_tau2_sel, pt.as_slice());
            let [vw2, vu] = payload.sc3_claimed_w2_u;
            if e_at_r2 * (vw2 * (beta - vu) - ExtF::ONE) == final_val {
                (pt, true)
            } else {
                reasons.push("Sumcheck #3 (LogUp inverse) terminal identity failed".to_string());
                (pt, false)
            }
        }
        Err(e) => {
            reasons.push(format!("Sumcheck #3 error: {e}"));
            (Point::new(vec![ExtF::ZERO; sys.w2_num_vars_log2]), false)
        }
    };

    // Sumcheck #4 (LogUp wire binding)
    let (r_u_pt, sc4_ok) = match verify_sumcheck_deg2(
        &payload.sc4_logup_wire_rounds,
        payload.sc3_claimed_w2_u[1],
        sys.w1_num_vars_log2,
        &mut ch,
    ) {
        Ok((pt, final_val)) => {
            ch.observe_algebra_element(payload.sc4_claimed_w1_u_eval);
            let eq_r2 = eval_eq_table(r2_pt.as_slice());
            let mut c_u = vec![ExtF::ZERO; sys.w1_len];
            for (k, entry) in sys.logup_entries.iter().enumerate() {
                let wk = eq_r2[k];
                let mut eta_pow = ExtF::ONE;
                for &slot in &entry.wire_slots {
                    c_u[slot] += wk * eta_pow;
                    eta_pow *= eta;
                }
            }
            let cu_at_ru = eval_mle(&c_u, pt.as_slice());
            if cu_at_ru * payload.sc4_claimed_w1_u_eval == final_val {
                (pt, true)
            } else {
                reasons.push("Sumcheck #4 (LogUp wire binding) terminal identity failed".to_string());
                (pt, false)
            }
        }
        Err(e) => {
            reasons.push(format!("Sumcheck #4 error: {e}"));
            (Point::new(vec![ExtF::ZERO; sys.w1_num_vars_log2]), false)
        }
    };

    // Sumcheck #5 (Per-visit LogUp rational sum)
    let nu: ExtF = ch.sample_algebra_element();
    let mut nu_pows = Vec::with_capacity(sys.public_tables.len());
    let mut cur_nu = ExtF::ONE;
    let mut public_target_sum = ExtF::ZERO;
    let mut pole_err = false;
    for tbl in &sys.public_tables {
        nu_pows.push(cur_nu);
        let mut visit_rhs = ExtF::ZERO;
        for tup in tbl {
            let mut val = ExtF::ZERO;
            let mut eta_pow = ExtF::ONE;
            for &x in tup {
                val += eta_pow * ext_from_base(x);
                eta_pow *= eta;
            }
            if let Some(inv) = (beta - val).try_inverse() {
                visit_rhs += inv;
            } else {
                pole_err = true;
            }
        }
        public_target_sum += cur_nu * visit_rhs;
        cur_nu *= nu;
    }
    let (r3_pt, sc5_ok) = match verify_sumcheck_deg2(
        &payload.sc5_logup_sum_rounds,
        public_target_sum,
        sys.w2_num_vars_log2,
        &mut ch,
    ) {
        Ok((pt, final_val)) if !pole_err => {
            ch.observe_algebra_element(payload.sc5_claimed_w2_sum_eval);
            let mut l_visit = vec![ExtF::ZERO; sys.w2_len];
            for (k, entry) in sys.logup_entries.iter().enumerate() {
                l_visit[k] = nu_pows[entry.visit];
            }
            let l_at_r3 = eval_mle(&l_visit, pt.as_slice());
            if l_at_r3 * payload.sc5_claimed_w2_sum_eval == final_val {
                (pt, true)
            } else {
                reasons.push("Sumcheck #5 (LogUp rational sum) terminal identity failed".to_string());
                (pt, false)
            }
        }
        Ok((pt, _)) => {
            reasons.push("LogUp public table pole error".to_string());
            (pt, false)
        }
        Err(e) => {
            reasons.push(format!("Sumcheck #5 error: {e}"));
            (Point::new(vec![ExtF::ZERO; sys.w2_num_vars_log2]), false)
        }
    };
    logup_sumcheck_ok = sc3_ok && sc4_ok && sc5_ok;

    // 6. REAL `p3-whir` Prescribed-Point Verification for BOTH W1 and W2
    let pts1 = vec![
        Point::hypercube(0, sys.w1_num_vars_log2),
        r_in_pt,
        r_u_pt,
    ];
    let w1_open = pcs1.verify_at(&payload.comm_w1, &payload.whir_proof_w1, &proto1, &pts1, &mut ch);
    let pts2 = vec![r2_pt, r3_pt];
    let w2_open = pcs2.verify_at(&payload.comm_w2, &payload.whir_proof_w2, &proto2, &pts2, &mut ch);

    match (w1_open, w2_open) {
        (Ok(evals1), Ok(evals2)) => {
            let w1_zero = evals1[0].current()[0];
            let w1_rin = evals1[1].current()[0];
            let w1_ru = evals1[2].current()[0];
            let x_gen = ext_from_pair(BaseF::ZERO, BaseF::ONE);
            let w2_r2 = evals2[0].current()[0] + x_gen * evals2[0].current()[1];
            let w2_r3 = evals2[1].current()[0] + x_gen * evals2[1].current()[1];

            let mut all_match = true;
            if w1_zero != ExtF::ONE {
                all_match = false;
                reasons.push("WHIR opening W1(0) != 1".to_string());
            }
            if w1_rin != payload.sc2_claimed_w1_eval {
                all_match = false;
                reasons.push("WHIR opening W1(r_in) disagrees with Sumcheck #2".to_string());
            }
            if w1_ru != payload.sc4_claimed_w1_u_eval {
                all_match = false;
                reasons.push("WHIR opening W1(r_u) disagrees with Sumcheck #4".to_string());
            }
            if w2_r2 != payload.sc3_claimed_w2_u[0] {
                all_match = false;
                reasons.push("WHIR opening W2(r_2) disagrees with Sumcheck #3".to_string());
            }
            if w2_r3 != payload.sc5_claimed_w2_sum_eval {
                all_match = false;
                reasons.push("WHIR opening W2(r_3) disagrees with Sumcheck #5".to_string());
            }
            whir_openings_ok = all_match;
        }
        (Err(e), _) => reasons.push(format!("WHIR W1 verification rejected: {e:?}")),
        (_, Err(e)) => reasons.push(format!("WHIR W2 verification rejected: {e:?}")),
    }

    let layer1_crypto_accepted = schema_and_metadata_ok
        && commitment_binding_ok
        && r1cs_sumcheck_ok
        && logup_sumcheck_ok
        && whir_openings_ok
        && semantic_overflow_guard_ok
        && reasons.is_empty();

    // 7. Layer-2 Witness-Free Public Semantic Obligations!
    // Even if Layer-1 algebra passes, Layer-2 independently verifies:
    // (a) Metric provenance non-circularity (rejects circular/unknown metric_source or disabled gate),
    // (b) Exact linear Gramian match against public circuits in `linear_exact` mode,
    // (c) Public regularity bounds (L_M, H_M, L_q) and Gramian tolerance binding in `nonlinear_enclosure` mode.
    let mut layer2_ok = true;
    let mut layer2_reject_verdict = IntrinsicVerdict::REJECT_CRYPTO_PROOF_INVALID;

    if !receipt.statement.enforce_metric_source_gate
        || metric_id_to_source(receipt.statement.metric_source_id)
            != Some(receipt.metadata.metric_source.as_str())
        || !ALLOWED_METRIC_SOURCES.contains(&receipt.metadata.metric_source.as_str())
    {
        layer2_ok = false;
        layer2_reject_verdict = IntrinsicVerdict::REJECT_CIRCULAR_METRIC;
        reasons.push(format!(
            "Layer-2 non-circularity gate rejected metric_source '{}' (id={}, gate_enforced={})",
            receipt.metadata.metric_source,
            receipt.statement.metric_source_id,
            receipt.statement.enforce_metric_source_gate
        ));
    }

    if layer2_ok && receipt.statement.mode == IntrinsicMode::LinearExact {
        match (
            compute_exact_linear_gramian(c1, 1),
            compute_exact_linear_gramian(c2, 1),
        ) {
            (Ok(w1_ex), Ok(w2_ex)) => {
                if !mat_entry_max_diff(w1, &w1_ex).is_zero()
                    || !mat_entry_max_diff(w2, &w2_ex).is_zero()
                {
                    layer2_ok = false;
                    layer2_reject_verdict = IntrinsicVerdict::REJECT_GRAMIAN_MISMATCH;
                    reasons.push("Layer-2: public W1/W2 do not match exact linear Gramians of c1/c2".to_string());
                }
            }
            (Err(e), _) | (_, Err(e)) => {
                layer2_ok = false;
                layer2_reject_verdict = IntrinsicVerdict::REJECT_GRAMIAN_MISMATCH;
                reasons.push(format!("Layer-2 exact linear Gramian error: {e}"));
            }
        }
    }

    if layer2_ok && receipt.statement.mode == IntrinsicMode::NonlinearEnclosure {
        // Verify gram_slack_scale and gram_slack_bound match public gramian_tol
        let tol = gramian_tol
            .cloned()
            .unwrap_or_else(|| Rat::new(1, 1_000_000));
        let max_allowed_bound = (tol.to_f64() * receipt.statement.gram_slack_scale as f64).floor() as u64;
        if receipt.statement.gram_slack_bound > max_allowed_bound {
            layer2_ok = false;
            layer2_reject_verdict = IntrinsicVerdict::REJECT_GRAMIAN_MISMATCH;
            reasons.push("Layer-2: statement gram_slack_bound exceeds public gramian_tol".to_string());
        }
        // Independently recompute gauge-invariant regularity constants (L_M, H_M, L_q) from public inputs ONLY!
        if let (Some(nl), Some(stmt_nl)) = (nl_bounds, &receipt.statement.nonlinear_params) {
            let eig_tol_cert_f = (receipt.statement.eig_tol_cert_q20 as f64) / (EIG_SCALE as f64);
            match derive_nonlinear_public_params(c1, c2, m1, m2, nl, eig_tol_cert_f) {
                Ok(expected_nl) => {
                    if stmt_nl.l_m_q22 < expected_nl.l_m_q22
                        || stmt_nl.h_m_q22 < expected_nl.h_m_q22
                        || stmt_nl.l_q_q22 < expected_nl.l_q_q22
                        || stmt_nl.eps_quant_q22 < expected_nl.eps_quant_q22
                        || stmt_nl.eps_q_quant_q22 < expected_nl.eps_q_quant_q22
                        || stmt_nl.obs_threshold_q22 < expected_nl.obs_threshold_q22
                        || stmt_nl.decision_margin_q22 > expected_nl.decision_margin_q22
                        || stmt_nl.domain_tube_radius_q22 > expected_nl.domain_tube_radius_q22
                        || stmt_nl.rho_q22_ceil < expected_nl.rho_q22_ceil
                        || stmt_nl.rho_q22_floor > expected_nl.rho_q22_floor
                    {
                        layer2_ok = false;
                        layer2_reject_verdict = IntrinsicVerdict::REJECT_INCOMPLETE_EVIDENCE;
                        reasons.push("Layer-2: statement nonlinear regularity/margin params are weaker than public circuit bounds".to_string());
                    }
                }
                Err(e) => {
                    layer2_ok = false;
                    layer2_reject_verdict = IntrinsicVerdict::REJECT_INDEFINITE_METRIC;
                    reasons.push(format!("Layer-2 regularity derivation failed: {e}"));
                }
            }
        } else {
            layer2_ok = false;
            layer2_reject_verdict = IntrinsicVerdict::REJECT_INCOMPLETE_EVIDENCE;
            reasons.push("Layer-2: missing public nonlinear_bounds".to_string());
        }
    }

    let verdict = if !layer1_crypto_accepted {
        IntrinsicVerdict::REJECT_CRYPTO_PROOF_INVALID
    } else if !layer2_ok {
        layer2_reject_verdict
    } else {
        match receipt.statement.claimed_verdict_enum {
            1 => IntrinsicVerdict::ACCEPT_INTRINSIC_EXACT,
            2 => IntrinsicVerdict::ACCEPT_INTRINSIC_NONLINEAR,
            3 => IntrinsicVerdict::UNKNOWN_ENCLOSURE_AMBIGUOUS,
            _ => IntrinsicVerdict::REJECT_CRYPTO_PROOF_INVALID,
        }
    };

    IndependentIntrinsicCheckReport {
        verdict,
        layer1_crypto_accepted,
        layer2_semantic_accepted: layer1_crypto_accepted && layer2_ok,
        schema_and_metadata_ok,
        commitment_binding_ok,
        r1cs_sumcheck_ok,
        logup_sumcheck_ok,
        whir_openings_ok,
        semantic_overflow_guard_ok,
        proof_bytes_len: raw_bytes.len(),
        verify_elapsed_us: t0.elapsed().as_micros(),
        reasons,
    }
}

fn reject_check(
    schema_and_metadata_ok: bool,
    commitment_binding_ok: bool,
    r1cs_sumcheck_ok: bool,
    logup_sumcheck_ok: bool,
    whir_openings_ok: bool,
    semantic_overflow_guard_ok: bool,
    proof_bytes_len: usize,
    t0: Instant,
    reasons: Vec<String>,
) -> IndependentIntrinsicCheckReport {
    IndependentIntrinsicCheckReport {
        verdict: IntrinsicVerdict::REJECT_CRYPTO_PROOF_INVALID,
        layer1_crypto_accepted: false,
        layer2_semantic_accepted: false,
        schema_and_metadata_ok,
        commitment_binding_ok,
        r1cs_sumcheck_ok,
        logup_sumcheck_ok,
        whir_openings_ok,
        semantic_overflow_guard_ok,
        proof_bytes_len,
        verify_elapsed_us: t0.elapsed().as_micros(),
        reasons,
    }
}

pub fn blake3_receipt(receipt: &IntrinsicWhirReceipt) -> String {
    blake3_derive_hex("GAUGE-WHIR-02/RECEIPT/V1", &canonical_json_bytes(receipt))
}

// ── 6-Case Cryptographic Tamper Audit Helper ─────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TamperCaseResult {
    pub case_name: String,
    pub rejected_fail_closed: bool,
    pub verdict: IntrinsicVerdict,
    pub reasons: Vec<String>,
}

pub fn run_six_tamper_tests(
    cert: &IntrinsicCertificate,
    valid_receipt: &IntrinsicWhirReceipt,
) -> Vec<TamperCaseResult> {
    let mut results = Vec::new();
    let check = |name: &str, r: &IntrinsicWhirReceipt| -> TamperCaseResult {
        let rep = verify_intrinsic_whir_logup_independent(
            &cert.circuit_1,
            &cert.circuit_2,
            &cert.metric_1,
            &cert.metric_2,
            &cert.gramian_1,
            &cert.gramian_2,
            cert.nonlinear_bounds.as_ref(),
            cert.gramian_tol.as_ref(),
            r,
        );
        TamperCaseResult {
            case_name: name.to_string(),
            rejected_fail_closed: rep.verdict.is_reject() && !rep.layer2_semantic_accepted,
            verdict: rep.verdict,
            reasons: rep.reasons,
        }
    };

    // 1. Flip one byte in proof_bytes_hex (inside WHIR opening / sumcheck payload)
    {
        let mut r = valid_receipt.clone();
        let mut raw = hex::decode(&r.proof_bytes_hex).unwrap();
        let mid = raw.len() / 2;
        raw[mid] ^= 0x01;
        r.proof_bytes_hex = hex::encode(&raw);
        results.push(check("tamper_1_flip_proof_byte", &r));
    }

    // 2. Truncate proof payload by 16 bytes
    {
        let mut r = valid_receipt.clone();
        let mut raw = hex::decode(&r.proof_bytes_hex).unwrap();
        raw.truncate(raw.len().saturating_sub(16));
        r.proof_bytes_len = raw.len();
        r.proof_bytes_hex = hex::encode(&raw);
        results.push(check("tamper_2_truncate_proof", &r));
    }

    // 3. Append trailing garbage byte
    {
        let mut r = valid_receipt.clone();
        let mut raw = hex::decode(&r.proof_bytes_hex).unwrap();
        raw.push(0xAA);
        r.proof_bytes_len = raw.len();
        r.proof_bytes_hex = hex::encode(&raw);
        results.push(check("tamper_3_trailing_garbage", &r));
    }

    // 4. False zero_knowledge = true claim
    {
        let mut r = valid_receipt.clone();
        r.zero_knowledge = true;
        results.push(check("tamper_4_false_zero_knowledge_claim", &r));
    }

    // 5. Mutate metric_source_id in statement (breaks transcript + metadata + R1CS)
    {
        let mut r = valid_receipt.clone();
        r.statement.metric_source_id = if r.statement.metric_source_id == 1 { 2 } else { 1 };
        results.push(check("tamper_5_mutate_metric_source_id", &r));
    }

    // 6. Mutate hash-bound metadata string
    {
        let mut r = valid_receipt.clone();
        r.metadata.metric_justification.push_str(" [TAMPERED]");
        results.push(check("tamper_6_mutate_hash_bound_metadata", &r));
    }

    results
}

/// Convenience helper pairing classical + WHIR verification on a typed certificate.
pub fn audit_typed_certificate_both_layers(
    cert: &IntrinsicCertificate,
    security_bits: usize,
    pow_bits: usize,
) -> (
    ClassicalIntrinsicReport,
    Option<IntrinsicWhirReceipt>,
    Option<IndependentIntrinsicCheckReport>,
    Option<String>,
) {
    let classical = verify_intrinsic_certificate(cert);
    let target_enum = match classical.verdict {
        IntrinsicVerdict::ACCEPT_INTRINSIC_EXACT => 1,
        IntrinsicVerdict::ACCEPT_INTRINSIC_NONLINEAR => 2,
        IntrinsicVerdict::UNKNOWN_MARGIN_UNRESOLVED
        | IntrinsicVerdict::UNKNOWN_ENCLOSURE_AMBIGUOUS
        | IntrinsicVerdict::UNKNOWN_DOMAIN_EXITED => 3,
        _ => {
            // Try proving with claimed ACCEPT enum (1 or 2) to confirm prover CANNOT forge a proof!
            let forge_enum = if cert.mode == IntrinsicMode::LinearExact { 1 } else { 2 };
            return match prove_intrinsic_whir_logup(cert, forge_enum, security_bits, pow_bits) {
                Ok(r) => {
                    let chk = verify_intrinsic_whir_logup_independent(
                        &cert.circuit_1,
                        &cert.circuit_2,
                        &cert.metric_1,
                        &cert.metric_2,
                        &cert.gramian_1,
                        &cert.gramian_2,
                        cert.nonlinear_bounds.as_ref(),
                        cert.gramian_tol.as_ref(),
                        &r,
                    );
                    (classical, Some(r), Some(chk), None)
                }
                Err(e) => (classical, None, None, Some(e)),
            };
        }
    };

    match prove_intrinsic_whir_logup(cert, target_enum, security_bits, pow_bits) {
        Ok(receipt) => {
            let chk = verify_intrinsic_whir_logup_independent(
                &cert.circuit_1,
                &cert.circuit_2,
                &cert.metric_1,
                &cert.metric_2,
                &cert.gramian_1,
                &cert.gramian_2,
                cert.nonlinear_bounds.as_ref(),
                cert.gramian_tol.as_ref(),
                &receipt,
            );
            (classical, Some(receipt), Some(chk), None)
        }
        Err(e) => (classical, None, None, Some(e)),
    }
}
