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

use crate::circuit::{
    blake3_circuit, blake3_domain_hex, canonical_json_bytes, validate_mlp_shapes,
    validate_pknt_shapes, ActivationKind, CircuitSpec, PkntAttentionCircuit, RecurrentMlpCircuit,
    StateSubgroup,
};
use crate::rat::Rat;
use crate::verifier::{
    verify_classical, ClassicalVerificationReport, GaugeWitness, HashBoundMetadata, ProofMode,
    PublicStatement, Verdict, STATEMENT_SCHEMA_VERSION,
};

pub const RECEIPT_SCHEMA_VERSION: &str = "gauge-whir-01/receipt/v1";
pub const WHIR_BACKEND_PIN: &str =
    "Client-Side-Proving/Plonky3@458ef546a251ab4d9d73c453d24a414334786ca0 (p3-whir + p3-blake3 + p3-goldilocks)";
pub const TRANSCRIPT_DOMAIN_TAG: &[u8] = b"GAUGE-WHIR-01/WHIR-LOGUP-R1CS/V1";
pub const GOLDILOCKS_MODULUS: u64 = Goldilocks::ORDER_U64;
/// Anti-wraparound semantic bound: scaled rational numerators & denominators kept well below `p`.
pub const MAX_COMMON_DENOM: u128 = 1u128 << 24;
pub const MAX_ABS_SCALED_INT: u128 = 1u128 << 32;
pub const DIGEST_BYTES: usize = 32;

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

// ── Field Helpers & Exact Rational Embedding ─────────────────────────────

fn bigint_to_base_f(v: &BigInt) -> BaseF {
    let p = BigInt::from(GOLDILOCKS_MODULUS);
    let mut rem = v % &p;
    if rem.sign() == Sign::Minus {
        rem += &p;
    }
    let u = u64::try_from(&rem).expect("reduced mod Goldilocks fits in u64");
    BaseF::from_u64(u)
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

/// Check Layer-2 semantic anti-wraparound condition on all rationals in a slice.
fn check_no_modular_wraparound<'a>(vals: impl IntoIterator<Item = &'a Rat>) -> Result<(u64, u64), String> {
    let collected: Vec<&Rat> = vals.into_iter().collect();
    let lcm = Rat::lcm_denoms(collected.iter().copied());
    let lcm_u128 = u128::try_from(&lcm).map_err(|_| "common denominator exceeds u128".to_string())?;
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

// ── Multilinear & Sumcheck Primitives (Big-Endian matching p3-multilinear-util) ─

fn eval_eq_table(point: &[ExtF]) -> Vec<ExtF> {
    let mut tbl = vec![ExtF::ONE];
    for &r in point {
        let one_minus_r = ExtF::ONE - r;
        let mut next = Vec::with_capacity(tbl.len() * 2);
        // Big-endian: point[0] is MSB, point[n-1] is LSB; interleave (0, 1) as each bit is appended.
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

/// Degree-2 product sumcheck proving `sum_x p[x] * q[x] == claimed_sum`.
fn prove_sumcheck_deg2(
    mut p: Vec<ExtF>,
    mut q: Vec<ExtF>,
    num_vars: usize,
    ch: &mut Blake3Challenger,
) -> (Vec<[ExtF; 3]>, Point<ExtF>, ExtF, ExtF) {
    assert_eq!(p.len(), 1 << num_vars);
    assert_eq!(q.len(), 1 << num_vars);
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

/// Degree-3 sumcheck proving `sum_x e[x] * (a[x] * b[x] - c[x]) == 0`.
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

/// Degree-3 sumcheck proving `sum_k e[k] * (w2[k] * (beta - u[k]) - 1) == 0`.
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

// ── Public R1CS + Haböck LogUp Arithmetization Compiler ──────────────────

/// Sparse R1CS gate: `(sum_i a_i * W1[idx]) * (sum_j b_j * W1[idx]) == (sum_k c_k * W1[idx])`.
#[derive(Clone, Debug)]
struct SparseGate {
    a: Vec<(usize, BaseF)>,
    b: Vec<(usize, BaseF)>,
    c: Vec<(usize, BaseF)>,
}

/// One LogUp lookup tuple entry built linearly from `W1` slots using powers of Fiat-Shamir `eta`.
#[derive(Clone, Debug)]
struct LogUpEntrySpec {
    visit: usize,
    /// Ordered list of witness slot indices `(slot_0, slot_1, ...)` combined as `sum_p eta^p * W1[slot_p]`.
    wire_slots: Vec<usize>,
}

/// Public deterministic constraint & LogUp specification built purely from `(statement, c1, c2)`.
struct PublicArithSystem {
    num_w1_vars: usize,
    w1_len: usize,
    w1_num_vars_log2: usize,
    gates: Vec<SparseGate>,
    r1cs_num_vars_log2: usize,
    logup_entries: Vec<LogUpEntrySpec>,
    /// Per-visit public target table: `public_tables[visit][j]` holds `[j, c1_slice_j...]`.
    public_tables: Vec<Vec<Vec<BaseF>>>,
    w2_len: usize,
    w2_num_vars_log2: usize,
    /// Deterministic slot map so prover can populate `W1` cleanly.
    layout: WitnessSlotLayout,
}

#[derive(Clone, Debug)]
struct WitnessSlotLayout {
    one_slot: usize,
    g_slots: Vec<Vec<Vec<usize>>>,
    g_inv_slots: Vec<Vec<Vec<usize>>>,
    perm_slots: Vec<Vec<usize>>,
    scale_slots: Vec<Vec<usize>>,
    scale_inv_slots: Vec<Vec<usize>>,
    /// For ReLU positivity: 8 binary bits proving `8 * scale - 1 in [0, 255]`, i.e., `scale in [1/8, 32]`.
    relu_scale_bits: Vec<Vec<Vec<usize>>>,
    /// Intermediate products for `G_t * G_t_inv = I` and optional orthogonal `G_t^T * G_t = I`.
    mat_prod_slots: Vec<(usize, usize, usize)>, // (a_slot, b_slot, prod_slot)
    /// For MLP Exact: `scaled_in[t][i][c]`, `scaled_b_in[t][i]`, `scaled_out[t][r][i]`.
    mlp_scaled_in: Vec<Vec<Vec<usize>>>,
    mlp_scaled_b_in: Vec<Vec<usize>>,
    mlp_scaled_out: Vec<Vec<Vec<usize>>>,
    /// For PKNT Exact: `alpha[t]`, `alpha_inv[t]`, `beta[t]`, `beta_inv[t]`, plus scaled W, b, U.
    pknt_alpha: Vec<usize>,
    pknt_alpha_inv: Vec<usize>,
    pknt_beta: Vec<usize>,
    pknt_beta_inv: Vec<usize>,
    pknt_scaled_w: Vec<Vec<Vec<usize>>>, // [t][row 0..2][j 0..6]
    pknt_scaled_b: Vec<Vec<usize>>,      // [t][j 0..6]
    pknt_scaled_u: Vec<Vec<Vec<usize>>>, // [t][j 0..6][col 0..2]
    pknt_aux_quad: Vec<(Vec<(usize, BaseF)>, Vec<(usize, BaseF)>, usize)>,
}

fn next_pow2_min(n: usize, min_log2: usize) -> (usize, usize) {
    let min_len = 1usize << min_log2;
    let len = n.max(min_len).next_power_of_two();
    let log2 = len.trailing_zeros() as usize;
    (len, log2)
}

fn compile_public_system(
    statement: &PublicStatement,
    c1: &CircuitSpec,
    c2: &CircuitSpec,
) -> Result<PublicArithSystem, String> {
    match (c1, c2) {
        (CircuitSpec::RecurrentMlpV1(m1), CircuitSpec::RecurrentMlpV1(m2)) => {
            compile_mlp_system(statement, m1, m2)
        }
        (CircuitSpec::Pknt3AttentionV1(p1), CircuitSpec::Pknt3AttentionV1(p2)) => {
            compile_pknt_system(statement, p1, p2)
        }
        _ => Err("mismatched circuit families in public arithmetization compiler".to_string()),
    }
}

fn compile_mlp_system(
    statement: &PublicStatement,
    c1: &RecurrentMlpCircuit,
    c2: &RecurrentMlpCircuit,
) -> Result<PublicArithSystem, String> {
    validate_mlp_shapes(c1)?;
    validate_mlp_shapes(c2)?;
    if c1.state_dim != c2.state_dim
        || c1.hidden_dim != c2.hidden_dim
        || c1.input_dim != c2.input_dim
        || c1.activation != c2.activation
        || c1.schedule != c2.schedule
    {
        return Err("circuit architecture mismatch".to_string());
    }

    let d = c1.state_dim;
    let m = c1.hidden_dim;
    let d_in = c1.input_dim;
    let t_visits = c1.schedule.len();

    let mut next_slot = 0usize;
    let mut alloc = || {
        let s = next_slot;
        next_slot += 1;
        s
    };

    let one_slot = alloc();
    let mut g_slots: Vec<Vec<Vec<usize>>> = Vec::with_capacity(t_visits + 1);
    let mut g_inv_slots: Vec<Vec<Vec<usize>>> = Vec::with_capacity(t_visits + 1);
    for _ in 0..=t_visits {
        g_slots.push((0..d).map(|_| (0..d).map(|_| alloc()).collect()).collect());
        g_inv_slots.push((0..d).map(|_| (0..d).map(|_| alloc()).collect()).collect());
    }

    let mut perm_slots: Vec<Vec<usize>> = Vec::with_capacity(t_visits);
    let mut scale_slots: Vec<Vec<usize>> = Vec::with_capacity(t_visits);
    let mut scale_inv_slots: Vec<Vec<usize>> = Vec::with_capacity(t_visits);
    let mut relu_scale_bits: Vec<Vec<Vec<usize>>> = Vec::new();
    for _ in 0..t_visits {
        perm_slots.push((0..m).map(|_| alloc()).collect());
        scale_slots.push((0..m).map(|_| alloc()).collect());
        scale_inv_slots.push((0..m).map(|_| alloc()).collect());
        if c1.activation == ActivationKind::Relu {
            relu_scale_bits.push((0..m).map(|_| (0..8).map(|_| alloc()).collect()).collect());
        }
    }

    let mut gates: Vec<SparseGate> = Vec::new();
    let mut mat_prod_slots = Vec::new();

    // Gate 0: constant slot W1[0] == 1
    gates.push(SparseGate {
        a: vec![(one_slot, BaseF::ONE)],
        b: vec![(one_slot, BaseF::ONE)],
        c: vec![(one_slot, BaseF::ONE)],
    });

    // 1. State invertibility G_t * G_t_inv == I_d (for t = 0..=T)
    for t in 0..=t_visits {
        for i in 0..d {
            for j in 0..d {
                let mut sum_terms = Vec::with_capacity(d);
                for k in 0..d {
                    let p_slot = alloc();
                    let a_s = g_slots[t][i][k];
                    let b_s = g_inv_slots[t][k][j];
                    mat_prod_slots.push((a_s, b_s, p_slot));
                    gates.push(SparseGate {
                        a: vec![(a_s, BaseF::ONE)],
                        b: vec![(b_s, BaseF::ONE)],
                        c: vec![(p_slot, BaseF::ONE)],
                    });
                    sum_terms.push((p_slot, BaseF::ONE));
                }
                let target = if i == j { BaseF::ONE } else { BaseF::ZERO };
                gates.push(SparseGate {
                    a: sum_terms,
                    b: vec![(one_slot, BaseF::ONE)],
                    c: vec![(one_slot, target)],
                });
            }
        }
        // Optional subgroup constraints
        match statement.state_subgroup {
            StateSubgroup::Gl => {}
            StateSubgroup::Orthogonal => {
                for i in 0..d {
                    for j in 0..d {
                        let mut sum_terms = Vec::with_capacity(d);
                        for k in 0..d {
                            let p_slot = alloc();
                            let a_s = g_slots[t][k][i];
                            let b_s = g_slots[t][k][j];
                            mat_prod_slots.push((a_s, b_s, p_slot));
                            gates.push(SparseGate {
                                a: vec![(a_s, BaseF::ONE)],
                                b: vec![(b_s, BaseF::ONE)],
                                c: vec![(p_slot, BaseF::ONE)],
                            });
                            sum_terms.push((p_slot, BaseF::ONE));
                        }
                        let target = if i == j { BaseF::ONE } else { BaseF::ZERO };
                        gates.push(SparseGate {
                            a: sum_terms,
                            b: vec![(one_slot, BaseF::ONE)],
                            c: vec![(one_slot, target)],
                        });
                    }
                }
            }
            StateSubgroup::SignedPerm => {
                // Every entry g in {-1, 0, 1} (g * (g^2 - 1) = 0), and row/col sum of g^2 == 1.
                let mut sq_slots = vec![vec![0usize; d]; d];
                for i in 0..d {
                    for j in 0..d {
                        let sq = alloc();
                        let g_s = g_slots[t][i][j];
                        mat_prod_slots.push((g_s, g_s, sq));
                        gates.push(SparseGate {
                            a: vec![(g_s, BaseF::ONE)],
                            b: vec![(g_s, BaseF::ONE)],
                            c: vec![(sq, BaseF::ONE)],
                        });
                        // g * (sq - 1) == 0
                        gates.push(SparseGate {
                            a: vec![(g_s, BaseF::ONE)],
                            b: vec![(sq, BaseF::ONE), (one_slot, -BaseF::ONE)],
                            c: vec![],
                        });
                        sq_slots[i][j] = sq;
                    }
                }
                for i in 0..d {
                    gates.push(SparseGate {
                        a: (0..d).map(|j| (sq_slots[i][j], BaseF::ONE)).collect(),
                        b: vec![(one_slot, BaseF::ONE)],
                        c: vec![(one_slot, BaseF::ONE)],
                    });
                    gates.push(SparseGate {
                        a: (0..d).map(|r| (sq_slots[r][i], BaseF::ONE)).collect(),
                        b: vec![(one_slot, BaseF::ONE)],
                        c: vec![(one_slot, BaseF::ONE)],
                    });
                }
            }
        }
    }

    // 2. Scale/sign legality per visit
    for t in 0..t_visits {
        for i in 0..m {
            let s = scale_slots[t][i];
            let s_inv = scale_inv_slots[t][i];
            match c1.activation {
                ActivationKind::OddCubic => {
                    // s * s == 1 and s_inv == s
                    gates.push(SparseGate {
                        a: vec![(s, BaseF::ONE)],
                        b: vec![(s, BaseF::ONE)],
                        c: vec![(one_slot, BaseF::ONE)],
                    });
                    gates.push(SparseGate {
                        a: vec![(s_inv, BaseF::ONE), (s, -BaseF::ONE)],
                        b: vec![(one_slot, BaseF::ONE)],
                        c: vec![],
                    });
                }
                ActivationKind::Relu => {
                    // s * s_inv == 1 AND 8 * s == 1 + sum_{b=0}^7 2^b bit_b, bit_b * (bit_b - 1) == 0
                    gates.push(SparseGate {
                        a: vec![(s, BaseF::ONE)],
                        b: vec![(s_inv, BaseF::ONE)],
                        c: vec![(one_slot, BaseF::ONE)],
                    });
                    let mut lin = vec![(one_slot, BaseF::ONE)];
                    for b_idx in 0..8 {
                        let bit_slot = relu_scale_bits[t][i][b_idx];
                        gates.push(SparseGate {
                            a: vec![(bit_slot, BaseF::ONE)],
                            b: vec![(bit_slot, BaseF::ONE), (one_slot, -BaseF::ONE)],
                            c: vec![],
                        });
                        lin.push((bit_slot, BaseF::from_u64(1u64 << b_idx)));
                    }
                    gates.push(SparseGate {
                        a: vec![(s, BaseF::from_u64(8))],
                        b: vec![(one_slot, BaseF::ONE)],
                        c: lin,
                    });
                }
            }
        }
    }

    // 3. Tied diagonal consistency (ADS26 §5.3 ListIso diagonal subgroup)
    let mut first_visit: BTreeMap<&str, usize> = BTreeMap::new();
    for (t, bid) in c1.schedule.iter().enumerate() {
        if let Some(&t0) = first_visit.get(bid.as_str()) {
            for i in 0..m {
                gates.push(SparseGate {
                    a: vec![(perm_slots[t][i], BaseF::ONE), (perm_slots[t0][i], -BaseF::ONE)],
                    b: vec![(one_slot, BaseF::ONE)],
                    c: vec![],
                });
                gates.push(SparseGate {
                    a: vec![
                        (scale_slots[t][i], BaseF::ONE),
                        (scale_slots[t0][i], -BaseF::ONE),
                    ],
                    b: vec![(one_slot, BaseF::ONE)],
                    c: vec![],
                });
            }
            for r in 0..d {
                for c in 0..d {
                    gates.push(SparseGate {
                        a: vec![
                            (g_slots[t][r][c], BaseF::ONE),
                            (g_slots[t0][r][c], -BaseF::ONE),
                        ],
                        b: vec![(one_slot, BaseF::ONE)],
                        c: vec![],
                    });
                    gates.push(SparseGate {
                        a: vec![
                            (g_slots[t + 1][r][c], BaseF::ONE),
                            (g_slots[t0 + 1][r][c], -BaseF::ONE),
                        ],
                        b: vec![(one_slot, BaseF::ONE)],
                        c: vec![],
                    });
                }
            }
        } else {
            first_visit.insert(bid.as_str(), t);
        }
        // Residual skip commutation: alpha_res != 0 => G_{t+1} == G_t
        if !c1.blocks[bid].alpha_res.is_zero() {
            for r in 0..d {
                for c in 0..d {
                    gates.push(SparseGate {
                        a: vec![
                            (g_slots[t + 1][r][c], BaseF::ONE),
                            (g_slots[t][r][c], -BaseF::ONE),
                        ],
                        b: vec![(one_slot, BaseF::ONE)],
                        c: vec![],
                    });
                }
            }
        }
    }

    // 4. Exact parameter transport & LogUp tuple tables (Exact vs Approx)
    let mut mlp_scaled_in = Vec::new();
    let mut mlp_scaled_b_in = Vec::new();
    let mut mlp_scaled_out = Vec::new();
    let mut logup_entries = Vec::with_capacity(t_visits * m);
    let mut public_tables = Vec::with_capacity(t_visits);

    match statement.mode {
        ProofMode::Exact => {
            // Input anchoring: G_0 * E_in_1 == E_in_2
            for r in 0..d {
                for col in 0..d_in {
                    let mut lhs = Vec::with_capacity(d);
                    for k in 0..d {
                        lhs.push((g_slots[0][r][k], rat_to_base_f(&c1.e_in[k][col])?));
                    }
                    gates.push(SparseGate {
                        a: lhs,
                        b: vec![(one_slot, BaseF::ONE)],
                        c: vec![(one_slot, rat_to_base_f(&c2.e_in[r][col])?)],
                    });
                }
            }
            // Readout anchoring at every visit t = 0..=T: G_t^T * r_2 == r_1 and rb_2 == rb_1
            for t in 0..=t_visits {
                for col in 0..d {
                    let mut lhs = Vec::with_capacity(d);
                    for row in 0..d {
                        lhs.push((g_slots[t][row][col], rat_to_base_f(&c2.r[row])?));
                    }
                    gates.push(SparseGate {
                        a: lhs,
                        b: vec![(one_slot, BaseF::ONE)],
                        c: vec![(one_slot, rat_to_base_f(&c1.r[col])?)],
                    });
                }
            }
            let rb1_f = rat_to_base_f(&c1.rb)?;
            let rb2_f = rat_to_base_f(&c2.rb)?;
            gates.push(SparseGate {
                a: vec![(one_slot, rb2_f - rb1_f)],
                b: vec![(one_slot, BaseF::ONE)],
                c: vec![],
            });

            // Per-visit block transport + LogUp neuron-slice tuple lookups
            for (t, bid) in c1.schedule.iter().enumerate() {
                let blk1 = &c1.blocks[bid];
                let blk2 = &c2.blocks[bid];

                // Non-hidden block equalities: G_{t+1} * b_out_1 == b_out_2, G_{t+1} * B_inp_1 == B_inp_2, alpha_res, odd_cubic_coeff
                for r in 0..d {
                    let lhs: Vec<(usize, BaseF)> = (0..d)
                        .map(|k| Ok((g_slots[t + 1][r][k], rat_to_base_f(&blk1.b_out[k])?)))
                        .collect::<Result<_, String>>()?;
                    gates.push(SparseGate {
                        a: lhs,
                        b: vec![(one_slot, BaseF::ONE)],
                        c: vec![(one_slot, rat_to_base_f(&blk2.b_out[r])?)],
                    });
                    for col in 0..d_in {
                        let lhs_inp: Vec<(usize, BaseF)> = (0..d)
                            .map(|k| {
                                Ok((g_slots[t + 1][r][k], rat_to_base_f(&blk1.b_inp[k][col])?))
                            })
                            .collect::<Result<_, String>>()?;
                        gates.push(SparseGate {
                            a: lhs_inp,
                            b: vec![(one_slot, BaseF::ONE)],
                            c: vec![(one_slot, rat_to_base_f(&blk2.b_inp[r][col])?)],
                        });
                    }
                }
                let d_alpha = rat_to_base_f(&blk2.alpha_res)? - rat_to_base_f(&blk1.alpha_res)?;
                let d_cubic = rat_to_base_f(&blk2.odd_cubic_coeff)?
                    - rat_to_base_f(&blk1.odd_cubic_coeff)?;
                gates.push(SparseGate {
                    a: vec![(one_slot, d_alpha)],
                    b: vec![(one_slot, BaseF::ONE)],
                    c: vec![],
                });
                gates.push(SparseGate {
                    a: vec![(one_slot, d_cubic)],
                    b: vec![(one_slot, BaseF::ONE)],
                    c: vec![],
                });

                // Allocate gauge-transported neuron-slice slots for visit t:
                // scaled_in[i][c] = s_inv[i] * (W_in_2 * G_t)[i][c]
                // scaled_b_in[i]  = s_inv[i] * b_in_2[i]
                // scaled_out[r][i] = s[i] * (G_{t+1}^{-1} * W_out_2)[r][i]
                let mut t_sin = vec![vec![0usize; d]; m];
                let mut t_sb = vec![0usize; m];
                let mut t_sout = vec![vec![0usize; m]; d];

                for i in 0..m {
                    let s_i = scale_slots[t][i];
                    let s_inv_i = scale_inv_slots[t][i];
                    for c_idx in 0..d {
                        let slot = alloc();
                        t_sin[i][c_idx] = slot;
                        let rhs_lin: Vec<(usize, BaseF)> = (0..d)
                            .map(|k| {
                                Ok((g_slots[t][k][c_idx], rat_to_base_f(&blk2.w_in[i][k])?))
                            })
                            .collect::<Result<_, String>>()?;
                        gates.push(SparseGate {
                            a: vec![(s_inv_i, BaseF::ONE)],
                            b: rhs_lin,
                            c: vec![(slot, BaseF::ONE)],
                        });
                    }
                    let sb_slot = alloc();
                    t_sb[i] = sb_slot;
                    gates.push(SparseGate {
                        a: vec![(s_inv_i, BaseF::ONE)],
                        b: vec![(one_slot, rat_to_base_f(&blk2.b_in[i])?)],
                        c: vec![(sb_slot, BaseF::ONE)],
                    });
                    for r_idx in 0..d {
                        let slot = alloc();
                        t_sout[r_idx][i] = slot;
                        let rhs_lin: Vec<(usize, BaseF)> = (0..d)
                            .map(|k| {
                                Ok((
                                    g_inv_slots[t + 1][r_idx][k],
                                    rat_to_base_f(&blk2.w_out[k][i])?,
                                ))
                            })
                            .collect::<Result<_, String>>()?;
                        gates.push(SparseGate {
                            a: vec![(s_i, BaseF::ONE)],
                            b: rhs_lin,
                            c: vec![(slot, BaseF::ONE)],
                        });
                    }

                    // Wire into LogUp tuple entry `(P_t[i], scaled_b_in[i], scaled_in[i][0..d], scaled_out[0..d][i])`
                    let mut wires = Vec::with_capacity(2 + 2 * d);
                    wires.push(perm_slots[t][i]);
                    wires.push(sb_slot);
                    for c_idx in 0..d {
                        wires.push(t_sin[i][c_idx]);
                    }
                    for r_idx in 0..d {
                        wires.push(t_sout[r_idx][i]);
                    }
                    logup_entries.push(LogUpEntrySpec {
                        visit: t,
                        wire_slots: wires,
                    });
                }

                // Build matching public target table from C1 block `blk1`
                let mut tbl_t = Vec::with_capacity(m);
                for j in 0..m {
                    let mut tup = Vec::with_capacity(2 + 2 * d);
                    tup.push(BaseF::from_u64(j as u64));
                    tup.push(rat_to_base_f(&blk1.b_in[j])?);
                    for c_idx in 0..d {
                        tup.push(rat_to_base_f(&blk1.w_in[j][c_idx])?);
                    }
                    for r_idx in 0..d {
                        tup.push(rat_to_base_f(&blk1.w_out[r_idx][j])?);
                    }
                    tbl_t.push(tup);
                }
                public_tables.push(tbl_t);
                mlp_scaled_in.push(t_sin);
                mlp_scaled_b_in.push(t_sb);
                mlp_scaled_out.push(t_sout);
            }
        }
        ProofMode::Approx => {
            // In Approx mode, LogUp enforces strict per-visit permutation bijectivity `P_t in S_m`,
            // while R1CS enforces invertibility, subgroup, sign/scale legality, and tied diagonal consistency.
            // Parameter defects, Lipschitz constants, and margin clearance are certified in exact Q in Layer 2.
            for t in 0..t_visits {
                for i in 0..m {
                    logup_entries.push(LogUpEntrySpec {
                        visit: t,
                        wire_slots: vec![perm_slots[t][i]],
                    });
                }
                let tbl_t = (0..m).map(|j| vec![BaseF::from_u64(j as u64)]).collect();
                public_tables.push(tbl_t);
            }
        }
    }

    let (w1_len, w1_num_vars_log2) = next_pow2_min(next_slot, 5);
    let (_, r1cs_num_vars_log2) = next_pow2_min(gates.len(), 4);
    let (w2_len, w2_num_vars_log2) = next_pow2_min(logup_entries.len(), 5);

    Ok(PublicArithSystem {
        num_w1_vars: next_slot,
        w1_len,
        w1_num_vars_log2,
        gates,
        r1cs_num_vars_log2,
        logup_entries,
        public_tables,
        w2_len,
        w2_num_vars_log2,
        layout: WitnessSlotLayout {
            one_slot,
            g_slots,
            g_inv_slots,
            perm_slots,
            scale_slots,
            scale_inv_slots,
            relu_scale_bits,
            mat_prod_slots,
            mlp_scaled_in,
            mlp_scaled_b_in,
            mlp_scaled_out,
            pknt_alpha: Vec::new(),
            pknt_alpha_inv: Vec::new(),
            pknt_beta: Vec::new(),
            pknt_beta_inv: Vec::new(),
            pknt_scaled_w: Vec::new(),
            pknt_scaled_b: Vec::new(),
            pknt_scaled_u: Vec::new(),
            pknt_aux_quad: Vec::new(),
        },
    })
}

fn compile_pknt_system(
    statement: &PublicStatement,
    c1: &PkntAttentionCircuit,
    c2: &PkntAttentionCircuit,
) -> Result<PublicArithSystem, String> {
    validate_pknt_shapes(c1)?;
    validate_pknt_shapes(c2)?;
    if c1.horizon != c2.horizon {
        return Err("pknt horizon mismatch".to_string());
    }
    let t_visits = c1.horizon;
    let d = 2usize;
    let m = 6usize;

    let mut next_slot = 0usize;
    let mut alloc = || {
        let s = next_slot;
        next_slot += 1;
        s
    };

    let one_slot = alloc();
    let mut g_slots: Vec<Vec<Vec<usize>>> = Vec::with_capacity(t_visits + 1);
    let mut g_inv_slots: Vec<Vec<Vec<usize>>> = Vec::with_capacity(t_visits + 1);
    for _ in 0..=t_visits {
        g_slots.push((0..d).map(|_| (0..d).map(|_| alloc()).collect()).collect());
        g_inv_slots.push((0..d).map(|_| (0..d).map(|_| alloc()).collect()).collect());
    }

    let mut perm_slots: Vec<Vec<usize>> = Vec::with_capacity(t_visits);
    let mut scale_slots: Vec<Vec<usize>> = Vec::with_capacity(t_visits);
    let mut scale_inv_slots: Vec<Vec<usize>> = Vec::with_capacity(t_visits);
    let mut pknt_alpha = Vec::with_capacity(t_visits);
    let mut pknt_alpha_inv = Vec::with_capacity(t_visits);
    let mut pknt_beta = Vec::with_capacity(t_visits);
    let mut pknt_beta_inv = Vec::with_capacity(t_visits);
    for _ in 0..t_visits {
        perm_slots.push((0..m).map(|_| alloc()).collect());
        let sc: Vec<usize> = (0..m).map(|_| alloc()).collect();
        scale_inv_slots.push(sc.clone());
        scale_slots.push(sc);
        pknt_alpha.push(alloc());
        pknt_alpha_inv.push(alloc());
        pknt_beta.push(alloc());
        pknt_beta_inv.push(alloc());
    }

    let mut gates = Vec::new();
    let mut mat_prod_slots = Vec::new();
    let mut pknt_aux_quad = Vec::new();

    gates.push(SparseGate {
        a: vec![(one_slot, BaseF::ONE)],
        b: vec![(one_slot, BaseF::ONE)],
        c: vec![(one_slot, BaseF::ONE)],
    });

    // 1. G_t * G_t_inv = I_2 + subgroup
    for t in 0..=t_visits {
        for i in 0..d {
            for j in 0..d {
                let mut sum_terms = Vec::with_capacity(d);
                for k in 0..d {
                    let p_slot = alloc();
                    mat_prod_slots.push((g_slots[t][i][k], g_inv_slots[t][k][j], p_slot));
                    gates.push(SparseGate {
                        a: vec![(g_slots[t][i][k], BaseF::ONE)],
                        b: vec![(g_inv_slots[t][k][j], BaseF::ONE)],
                        c: vec![(p_slot, BaseF::ONE)],
                    });
                    sum_terms.push((p_slot, BaseF::ONE));
                }
                let target = if i == j { BaseF::ONE } else { BaseF::ZERO };
                gates.push(SparseGate {
                    a: sum_terms,
                    b: vec![(one_slot, BaseF::ONE)],
                    c: vec![(one_slot, target)],
                });
            }
        }
        if statement.state_subgroup == StateSubgroup::Orthogonal {
            for i in 0..d {
                for j in 0..d {
                    let mut sum_terms = Vec::with_capacity(d);
                    for k in 0..d {
                        let p_slot = alloc();
                        mat_prod_slots.push((g_slots[t][k][i], g_slots[t][k][j], p_slot));
                        gates.push(SparseGate {
                            a: vec![(g_slots[t][k][i], BaseF::ONE)],
                            b: vec![(g_slots[t][k][j], BaseF::ONE)],
                            c: vec![(p_slot, BaseF::ONE)],
                        });
                        sum_terms.push((p_slot, BaseF::ONE));
                    }
                    let target = if i == j { BaseF::ONE } else { BaseF::ZERO };
                    gates.push(SparseGate {
                        a: sum_terms,
                        b: vec![(one_slot, BaseF::ONE)],
                        c: vec![(one_slot, target)],
                    });
                }
            }
        }
    }

    // 2. Signs, alpha/beta invertibility, and tied diagonal consistency across all visits
    for t in 0..t_visits {
        for j in 0..m {
            gates.push(SparseGate {
                a: vec![(scale_slots[t][j], BaseF::ONE)],
                b: vec![(scale_slots[t][j], BaseF::ONE)],
                c: vec![(one_slot, BaseF::ONE)],
            });
        }
        gates.push(SparseGate {
            a: vec![(pknt_alpha[t], BaseF::ONE)],
            b: vec![(pknt_alpha_inv[t], BaseF::ONE)],
            c: vec![(one_slot, BaseF::ONE)],
        });
        gates.push(SparseGate {
            a: vec![(pknt_beta[t], BaseF::ONE)],
            b: vec![(pknt_beta_inv[t], BaseF::ONE)],
            c: vec![(one_slot, BaseF::ONE)],
        });
        // G_{t+1} == G_t (tied residual cell)
        for r in 0..d {
            for c in 0..d {
                gates.push(SparseGate {
                    a: vec![(g_slots[t + 1][r][c], BaseF::ONE), (g_slots[t][r][c], -BaseF::ONE)],
                    b: vec![(one_slot, BaseF::ONE)],
                    c: vec![],
                });
            }
        }
        if t > 0 {
            for j in 0..m {
                gates.push(SparseGate {
                    a: vec![(perm_slots[t][j], BaseF::ONE), (perm_slots[0][j], -BaseF::ONE)],
                    b: vec![(one_slot, BaseF::ONE)],
                    c: vec![],
                });
                gates.push(SparseGate {
                    a: vec![(scale_slots[t][j], BaseF::ONE), (scale_slots[0][j], -BaseF::ONE)],
                    b: vec![(one_slot, BaseF::ONE)],
                    c: vec![],
                });
            }
            gates.push(SparseGate {
                a: vec![(pknt_alpha[t], BaseF::ONE), (pknt_alpha[0], -BaseF::ONE)],
                b: vec![(one_slot, BaseF::ONE)],
                c: vec![],
            });
            gates.push(SparseGate {
                a: vec![(pknt_beta[t], BaseF::ONE), (pknt_beta[0], -BaseF::ONE)],
                b: vec![(one_slot, BaseF::ONE)],
                c: vec![],
            });
        }
    }

    // 3. PKNT attention & interface transport equations (using visit 0 since all visits tied)
    // E_in_2 = G_0 * E_in_1; d_2 = G_0 * d_1; G_0^T * r_2 = r_1; rb_2 = rb_1
    for r in 0..2 {
        for c in 0..2 {
            let lhs = vec![
                (g_slots[0][r][0], rat_to_base_f(&c1.e_in[0][c])?),
                (g_slots[0][r][1], rat_to_base_f(&c1.e_in[1][c])?),
            ];
            gates.push(SparseGate {
                a: lhs,
                b: vec![(one_slot, BaseF::ONE)],
                c: vec![(one_slot, rat_to_base_f(&c2.e_in[r][c])?)],
            });
        }
        let lhs_d = vec![
            (g_slots[0][r][0], rat_to_base_f(&c1.d[0])?),
            (g_slots[0][r][1], rat_to_base_f(&c1.d[1])?),
        ];
        gates.push(SparseGate {
            a: lhs_d,
            b: vec![(one_slot, BaseF::ONE)],
            c: vec![(one_slot, rat_to_base_f(&c2.d[r])?)],
        });
        let lhs_r = vec![
            (g_slots[0][0][r], rat_to_base_f(&c2.r[0])?),
            (g_slots[0][1][r], rat_to_base_f(&c2.r[1])?),
        ];
        gates.push(SparseGate {
            a: lhs_r,
            b: vec![(one_slot, BaseF::ONE)],
            c: vec![(one_slot, rat_to_base_f(&c1.r[r])?)],
        });
    }
    gates.push(SparseGate {
        a: vec![(one_slot, rat_to_base_f(&c2.rb)? - rat_to_base_f(&c1.rb)?)],
        b: vec![(one_slot, BaseF::ONE)],
        c: vec![],
    });
    // qb_2 == alpha * qb_1; alpha * k_ext_2 == k_ext_1; v_ext_2 == beta * v_ext_1
    gates.push(SparseGate {
        a: vec![(pknt_alpha[0], BaseF::ONE)],
        b: vec![(one_slot, rat_to_base_f(&c1.qb)?)],
        c: vec![(one_slot, rat_to_base_f(&c2.qb)?)],
    });
    for i in 0..2 {
        gates.push(SparseGate {
            a: vec![(pknt_alpha[0], BaseF::ONE)],
            b: vec![(one_slot, rat_to_base_f(&c2.k_ext[i])?)],
            c: vec![(one_slot, rat_to_base_f(&c1.k_ext[i])?)],
        });
        gates.push(SparseGate {
            a: vec![(pknt_beta[0], BaseF::ONE)],
            b: vec![(one_slot, rat_to_base_f(&c1.v_ext[i])?)],
            c: vec![(one_slot, rat_to_base_f(&c2.v_ext[i])?)],
        });
        // G_0^T q_2 == alpha * q_1
        let gt_q2 = vec![
            (g_slots[0][0][i], rat_to_base_f(&c2.q[0])?),
            (g_slots[0][1][i], rat_to_base_f(&c2.q[1])?),
        ];
        gates.push(SparseGate {
            a: gt_q2,
            b: vec![(one_slot, BaseF::ONE)],
            c: vec![(pknt_alpha[0], rat_to_base_f(&c1.q[i])?)],
        });
        // alpha * (G_0^T k_self_2)[i] == k_self_1[i]
        let gt_k2 = vec![
            (g_slots[0][0][i], rat_to_base_f(&c2.k_self[0])?),
            (g_slots[0][1][i], rat_to_base_f(&c2.k_self[1])?),
        ];
        let tmp_k = alloc();
        pknt_aux_quad.push((vec![(pknt_alpha[0], BaseF::ONE)], gt_k2.clone(), tmp_k));
        gates.push(SparseGate {
            a: vec![(pknt_alpha[0], BaseF::ONE)],
            b: gt_k2,
            c: vec![(tmp_k, BaseF::ONE)],
        });
        gates.push(SparseGate {
            a: vec![(tmp_k, BaseF::ONE)],
            b: vec![(one_slot, BaseF::ONE)],
            c: vec![(one_slot, rat_to_base_f(&c1.k_self[i])?)],
        });
        // (G_0^T v_self_2)[i] == beta * v_self_1[i]
        let gt_v2 = vec![
            (g_slots[0][0][i], rat_to_base_f(&c2.v_self[0])?),
            (g_slots[0][1][i], rat_to_base_f(&c2.v_self[1])?),
        ];
        gates.push(SparseGate {
            a: gt_v2,
            b: vec![(one_slot, BaseF::ONE)],
            c: vec![(pknt_beta[0], rat_to_base_f(&c1.v_self[i])?)],
        });
        // beta * o_2[i] == (G_0 * o_1)[i]
        let go1 = vec![
            (g_slots[0][i][0], rat_to_base_f(&c1.o[0])?),
            (g_slots[0][i][1], rat_to_base_f(&c1.o[1])?),
        ];
        gates.push(SparseGate {
            a: vec![(pknt_beta[0], BaseF::ONE)],
            b: vec![(one_slot, rat_to_base_f(&c2.o[i])?)],
            c: go1,
        });
    }

    // 4. 6-unit tanh MLP transport + Haböck LogUp tuple lookup per visit
    // W_2 = G^{-T} W_1 P^T D_s <=> (G^T W_2) D_s = W_1 P^T
    // b_2 = D_s P b_1          <=> D_s b_2 = P b_1
    // U_2 = D_s P U_1 G^T      <=> D_s (U_2 G^{-T}) = P U_1
    let mut pknt_scaled_w = Vec::with_capacity(t_visits);
    let mut pknt_scaled_b = Vec::with_capacity(t_visits);
    let mut pknt_scaled_u = Vec::with_capacity(t_visits);
    let mut logup_entries = Vec::with_capacity(t_visits * m);
    let mut public_tables = Vec::with_capacity(t_visits);

    for t in 0..t_visits {
        let mut t_sw = vec![vec![0usize; m]; 2];
        let mut t_sb = vec![0usize; m];
        let mut t_su = vec![vec![0usize; 2]; m];
        for j in 0..m {
            let s_j = scale_slots[t][j];
            for row in 0..2 {
                let sw_slot = alloc();
                t_sw[row][j] = sw_slot;
                let gt_w2 = vec![
                    (g_slots[t][0][row], rat_to_base_f(&c2.w[0][j])?),
                    (g_slots[t][1][row], rat_to_base_f(&c2.w[1][j])?),
                ];
                gates.push(SparseGate {
                    a: vec![(s_j, BaseF::ONE)],
                    b: gt_w2,
                    c: vec![(sw_slot, BaseF::ONE)],
                });
            }
            let sb_slot = alloc();
            t_sb[j] = sb_slot;
            gates.push(SparseGate {
                a: vec![(s_j, BaseF::ONE)],
                b: vec![(one_slot, rat_to_base_f(&c2.b[j])?)],
                c: vec![(sb_slot, BaseF::ONE)],
            });
            for col in 0..2 {
                let su_slot = alloc();
                t_su[j][col] = su_slot;
                // (U_2 * G^{-T})[j][col] = sum_k U_2[j][k] * G^{-1}[col][k]
                let u2_ginvt = vec![
                    (g_inv_slots[t][col][0], rat_to_base_f(&c2.u[j][0])?),
                    (g_inv_slots[t][col][1], rat_to_base_f(&c2.u[j][1])?),
                ];
                gates.push(SparseGate {
                    a: vec![(s_j, BaseF::ONE)],
                    b: u2_ginvt,
                    c: vec![(su_slot, BaseF::ONE)],
                });
            }
            logup_entries.push(LogUpEntrySpec {
                visit: t,
                wire_slots: vec![
                    perm_slots[t][j],
                    sb_slot,
                    t_sw[0][j],
                    t_sw[1][j],
                    t_su[j][0],
                    t_su[j][1],
                ],
            });
        }
        let mut tbl_t = Vec::with_capacity(m);
        for j in 0..m {
            tbl_t.push(vec![
                BaseF::from_u64(j as u64),
                rat_to_base_f(&c1.b[j])?,
                rat_to_base_f(&c1.w[0][j])?,
                rat_to_base_f(&c1.w[1][j])?,
                rat_to_base_f(&c1.u[j][0])?,
                rat_to_base_f(&c1.u[j][1])?,
            ]);
        }
        public_tables.push(tbl_t);
        pknt_scaled_w.push(t_sw);
        pknt_scaled_b.push(t_sb);
        pknt_scaled_u.push(t_su);
    }

    let (w1_len, w1_num_vars_log2) = next_pow2_min(next_slot, 5);
    let (_, r1cs_num_vars_log2) = next_pow2_min(gates.len(), 4);
    let (w2_len, w2_num_vars_log2) = next_pow2_min(logup_entries.len(), 5);

    Ok(PublicArithSystem {
        num_w1_vars: next_slot,
        w1_len,
        w1_num_vars_log2,
        gates,
        r1cs_num_vars_log2,
        logup_entries,
        public_tables,
        w2_len,
        w2_num_vars_log2,
        layout: WitnessSlotLayout {
            one_slot,
            g_slots,
            g_inv_slots,
            perm_slots,
            scale_slots,
            scale_inv_slots,
            relu_scale_bits: Vec::new(),
            mat_prod_slots,
            mlp_scaled_in: Vec::new(),
            mlp_scaled_b_in: Vec::new(),
            mlp_scaled_out: Vec::new(),
            pknt_alpha,
            pknt_alpha_inv,
            pknt_beta,
            pknt_beta_inv,
            pknt_scaled_w,
            pknt_scaled_b,
            pknt_scaled_u,
            pknt_aux_quad,
        },
    })
}

fn eval_sparse_lin(terms: &[(usize, BaseF)], w1: &[BaseF]) -> BaseF {
    let mut acc = BaseF::ZERO;
    for &(idx, coeff) in terms {
        acc += coeff * w1[idx];
    }
    acc
}

fn populate_w1(
    sys: &PublicArithSystem,
    statement: &PublicStatement,
    c1: &CircuitSpec,
    c2: &CircuitSpec,
    witness: &GaugeWitness,
) -> Result<Vec<BaseF>, String> {
    let mut w1 = vec![BaseF::ZERO; sys.w1_len];
    let lay = &sys.layout;
    w1[lay.one_slot] = BaseF::ONE;

    let t_plus_1 = lay.g_slots.len();
    let d = lay.g_slots[0].len();
    if witness.state_gauges.len() != t_plus_1 || witness.state_gauge_inverses.len() != t_plus_1 {
        return Err("witness state_gauges length mismatch".to_string());
    }
    for t in 0..t_plus_1 {
        for r in 0..d {
            for c in 0..d {
                w1[lay.g_slots[t][r][c]] = rat_to_base_f(&witness.state_gauges[t][r][c])?;
                w1[lay.g_inv_slots[t][r][c]] = rat_to_base_f(&witness.state_gauge_inverses[t][r][c])?;
            }
        }
    }

    let t_visits = lay.perm_slots.len();
    if witness.visit_block_gauges.len() != t_visits {
        return Err("witness visit_block_gauges length mismatch".to_string());
    }
    for t in 0..t_visits {
        let vg = &witness.visit_block_gauges[t];
        let m = lay.perm_slots[t].len();
        if vg.perm.len() != m || vg.scales.len() != m {
            return Err(format!("visit {t} perm/scales length mismatch"));
        }
        for i in 0..m {
            w1[lay.perm_slots[t][i]] = BaseF::from_u64(vg.perm[i] as u64);
            let s_f = rat_to_base_f(&vg.scales[i])?;
            w1[lay.scale_slots[t][i]] = s_f;
            if lay.scale_inv_slots[t][i] != lay.scale_slots[t][i] {
                let s_inv_f = s_f
                    .try_inverse()
                    .ok_or_else(|| format!("visit {t} scale[{i}] is zero"))?;
                w1[lay.scale_inv_slots[t][i]] = s_inv_f;
            }
        }
    }

    // ReLU positive-scale 8-bit binary decomposition: 8 * s - 1 in [0, 255]
    if !lay.relu_scale_bits.is_empty() {
        for t in 0..t_visits {
            let vg = &witness.visit_block_gauges[t];
            for i in 0..vg.scales.len() {
                let scaled = &vg.scales[i] * &Rat::from_i64(8);
                if scaled.den() != &BigInt::from(1) || !scaled.is_pos() {
                    return Err(format!(
                        "ReLU scale {} at visit {t}[{i}] is not a positive 1/8-grid rational in [1/8, 32]",
                        vg.scales[i]
                    ));
                }
                let k_u64 = u64::try_from(scaled.num())
                    .map_err(|_| "ReLU scale out of range".to_string())?;
                if k_u64 == 0 || k_u64 > 256 {
                    return Err(format!("ReLU scale {} out of [1/8, 32] range", vg.scales[i]));
                }
                let shifted = k_u64 - 1;
                for b_idx in 0..8 {
                    let bit = (shifted >> b_idx) & 1;
                    w1[lay.relu_scale_bits[t][i][b_idx]] = BaseF::from_u64(bit);
                }
            }
        }
    }

    for &(a_s, b_s, prod_s) in &lay.mat_prod_slots {
        w1[prod_s] = w1[a_s] * w1[b_s];
    }

    match (c1, c2) {
        (CircuitSpec::RecurrentMlpV1(_), CircuitSpec::RecurrentMlpV1(m2)) => {
            if statement.mode == ProofMode::Exact {
                for (t, bid) in m2.schedule.iter().enumerate() {
                    let blk2 = &m2.blocks[bid];
                    for i in 0..m2.hidden_dim {
                        let s_f = w1[lay.scale_slots[t][i]];
                        let s_inv_f = w1[lay.scale_inv_slots[t][i]];
                        for c_idx in 0..m2.state_dim {
                            let mut lin = BaseF::ZERO;
                            for k in 0..m2.state_dim {
                                lin += rat_to_base_f(&blk2.w_in[i][k])? * w1[lay.g_slots[t][k][c_idx]];
                            }
                            w1[lay.mlp_scaled_in[t][i][c_idx]] = s_inv_f * lin;
                        }
                        w1[lay.mlp_scaled_b_in[t][i]] = s_inv_f * rat_to_base_f(&blk2.b_in[i])?;
                        for r_idx in 0..m2.state_dim {
                            let mut lin = BaseF::ZERO;
                            for k in 0..m2.state_dim {
                                lin += w1[lay.g_inv_slots[t + 1][r_idx][k]]
                                    * rat_to_base_f(&blk2.w_out[k][i])?;
                            }
                            w1[lay.mlp_scaled_out[t][r_idx][i]] = s_f * lin;
                        }
                    }
                }
            }
        }
        (CircuitSpec::Pknt3AttentionV1(_), CircuitSpec::Pknt3AttentionV1(p2)) => {
            for t in 0..t_visits {
                let vg = &witness.visit_block_gauges[t];
                let a_q = vg
                    .alpha
                    .as_ref()
                    .ok_or_else(|| "missing PKNT alpha".to_string())?;
                let b_q = vg
                    .beta
                    .as_ref()
                    .ok_or_else(|| "missing PKNT beta".to_string())?;
                let a_f = rat_to_base_f(a_q)?;
                let b_f = rat_to_base_f(b_q)?;
                w1[lay.pknt_alpha[t]] = a_f;
                w1[lay.pknt_alpha_inv[t]] = a_f
                    .try_inverse()
                    .ok_or_else(|| "zero PKNT alpha".to_string())?;
                w1[lay.pknt_beta[t]] = b_f;
                w1[lay.pknt_beta_inv[t]] = b_f
                    .try_inverse()
                    .ok_or_else(|| "zero PKNT beta".to_string())?;
            }
            for (a_terms, b_terms, out_slot) in &lay.pknt_aux_quad {
                w1[*out_slot] = eval_sparse_lin(a_terms, &w1) * eval_sparse_lin(b_terms, &w1);
            }
            for t in 0..t_visits {
                for j in 0..6 {
                    let s_j = w1[lay.scale_slots[t][j]];
                    for row in 0..2 {
                        let gt_w2 = w1[lay.g_slots[t][0][row]] * rat_to_base_f(&p2.w[0][j])?
                            + w1[lay.g_slots[t][1][row]] * rat_to_base_f(&p2.w[1][j])?;
                        w1[lay.pknt_scaled_w[t][row][j]] = s_j * gt_w2;
                    }
                    w1[lay.pknt_scaled_b[t][j]] = s_j * rat_to_base_f(&p2.b[j])?;
                    for col in 0..2 {
                        let u2_ginvt = w1[lay.g_inv_slots[t][col][0]] * rat_to_base_f(&p2.u[j][0])?
                            + w1[lay.g_inv_slots[t][col][1]] * rat_to_base_f(&p2.u[j][1])?;
                        w1[lay.pknt_scaled_u[t][j][col]] = s_j * u2_ginvt;
                    }
                }
            }
        }
        _ => return Err("mismatched families".to_string()),
    }

    Ok(w1)
}

// ── WHIR PCS Construction (BLAKE3 Merkle + JohnsonBound + 100-bit security) ─

fn build_pcs(num_vars: usize, security_bits: usize, pow_bits: usize) -> Result<GaugeWhirPcs, String> {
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
    statement: &PublicStatement,
    metadata: &HashBoundMetadata,
) -> Blake3Challenger {
    let mut seed = Vec::new();
    seed.extend_from_slice(TRANSCRIPT_DOMAIN_TAG);
    seed.extend_from_slice(statement.blake3_hex().as_bytes());
    seed.extend_from_slice(metadata.blake3_hex().as_bytes());
    let init_digest = blake3::hash(&seed);
    SerializingChallenger64::from_hasher(init_digest.as_bytes().to_vec(), Blake3)
}

fn collect_circuit_rationals(c: &CircuitSpec, out: &mut Vec<Rat>) {
    match c {
        CircuitSpec::RecurrentMlpV1(m) => {
            for row in &m.e_in {
                out.extend(row.iter().cloned());
            }
            out.extend(m.r.iter().cloned());
            out.push(m.rb.clone());
            for blk in m.blocks.values() {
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
                out.push(blk.odd_cubic_coeff.clone());
            }
        }
        CircuitSpec::Pknt3AttentionV1(p) => {
            out.extend(p.q.iter().cloned());
            out.push(p.qb.clone());
            out.extend(p.k_self.iter().cloned());
            out.extend(p.k_ext.iter().cloned());
            out.extend(p.v_self.iter().cloned());
            out.extend(p.v_ext.iter().cloned());
            out.extend(p.o.iter().cloned());
            for row in &p.w {
                out.extend(row.iter().cloned());
            }
            out.extend(p.b.iter().cloned());
            for row in &p.u {
                out.extend(row.iter().cloned());
            }
            out.extend(p.d.iter().cloned());
            out.extend(p.r.iter().cloned());
            out.push(p.rb.clone());
            for row in &p.e_in {
                out.extend(row.iter().cloned());
            }
        }
    }
}

fn collect_witness_rationals(w: &GaugeWitness, out: &mut Vec<Rat>) {
    for mat in &w.state_gauges {
        for row in mat {
            out.extend(row.iter().cloned());
        }
    }
    for mat in &w.state_gauge_inverses {
        for row in mat {
            out.extend(row.iter().cloned());
        }
    }
    for vg in &w.visit_block_gauges {
        out.extend(vg.scales.iter().cloned());
        if let Some(a) = &vg.alpha {
            out.push(a.clone());
        }
        if let Some(b) = &vg.beta {
            out.push(b.clone());
        }
    }
}

// ── Serialized Proof Payload & Receipt ───────────────────────────────────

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
pub struct ArithmetizationSummary {
    pub w1_active_vars: usize,
    pub w1_padded_len: usize,
    pub r1cs_gates: usize,
    pub logup_lookups: usize,
    pub w2_padded_len: usize,
    pub common_denom_checked: u64,
    pub max_abs_scaled_int: u64,
    pub overflow_guard_passed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WhirLogUpReceipt {
    pub schema_version: String,
    pub zero_knowledge: bool,
    pub statement: PublicStatement,
    pub metadata: HashBoundMetadata,
    pub whir_params: WhirParamsSummary,
    pub arithmetization: ArithmetizationSummary,
    pub proof_bytes_hex: String,
    pub proof_bytes_len: usize,
    pub prove_elapsed_us: u128,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndependentCheckReport {
    pub verdict: Verdict,
    pub schema_and_metadata_ok: bool,
    pub commitment_binding_ok: bool,
    pub r1cs_sumcheck_ok: bool,
    pub logup_sumcheck_ok: bool,
    pub whir_openings_ok: bool,
    pub semantic_overflow_guard_ok: bool,
    pub classical_semantic_report: Option<ClassicalVerificationReport>,
    pub proof_bytes_len: usize,
    pub verify_elapsed_us: u128,
    pub reasons: Vec<String>,
}

/// Prove legal architectural symmetry + tied diagonal consistency via REAL `p3-whir` + Haböck LogUp + sumcheck.
///
/// NOTE: `zero_knowledge` is strictly `false` (transparent standard-mode WHIR + unmasked sumcheck).
pub fn prove_whir_logup(
    statement: &PublicStatement,
    metadata: &HashBoundMetadata,
    c1: &CircuitSpec,
    c2: &CircuitSpec,
    witness: &GaugeWitness,
    security_bits: usize,
    pow_bits: usize,
) -> Result<WhirLogUpReceipt, String> {
    let t0 = Instant::now();

    if statement.schema_version != STATEMENT_SCHEMA_VERSION {
        return Err("invalid statement schema version".to_string());
    }
    if blake3_circuit(c1) != statement.circuit_1_blake3
        || blake3_circuit(c2) != statement.circuit_2_blake3
        || metadata.blake3_hex() != statement.metadata_blake3
    {
        return Err("statement digest mismatch before proving".to_string());
    }

    // Layer-2 anti-wraparound overflow check
    let mut all_rats = Vec::new();
    collect_circuit_rationals(c1, &mut all_rats);
    collect_circuit_rationals(c2, &mut all_rats);
    collect_witness_rationals(witness, &mut all_rats);
    let (common_denom, max_abs) = check_no_modular_wraparound(all_rats.iter())?;

    // Compile public R1CS + LogUp system and populate Stage-1 witness W1
    let sys = compile_public_system(statement, c1, c2)?;
    let w1 = populate_w1(&sys, statement, c1, c2, witness)?;

    // Sanity check that honest R1CS gates are satisfied before generating proof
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

    // Build WHIR PCS instances for Stage 1 (W1: 1 col) and Stage 2 (W2: 2 cols for ExtF)
    let pcs1 = build_pcs(sys.w1_num_vars_log2, security_bits, pow_bits)?;
    let w2_table_vars = sys.w2_num_vars_log2;
    let fold2 = pcs1.folding_factor.at_round(0);
    let table1 = Table::new(RowMajorMatrix::new(w1.clone(), sys.w1_len));
    let wit1 = SuffixProver::<BaseF, ExtF>::new_witness(vec![table1], pcs1.folding_factor.at_round(0));
    let pcs1_exact = build_pcs(wit1.num_variables(), security_bits, pow_bits)?;

    // Initialize shared BLAKE3 Fiat-Shamir challenger bound to statement + metadata
    let mut ch = new_transcript_challenger(statement, metadata);

    // Stage 1: Commit W1 via WHIR (BLAKE3 Merkle + JohnsonBound)
    let mut ds1 = DomainSeparator::new(vec![]);
    pcs1_exact.add_domain_separator::<DIGEST_BYTES>(&mut ds1);
    ds1.observe_domain_separator(&mut ch);
    let (comm_w1, pd1) =
        <GaugeWhirPcs as MultilinearPcs<ExtF, Blake3Challenger>>::commit(&pcs1_exact, wit1, &mut ch);

    // Sample post-commitment Haböck LogUp challenges (eta, beta) in ExtF (128-bit field)
    let eta: ExtF = ch.sample_algebra_element();
    let beta: ExtF = ch.sample_algebra_element();

    // Compute U[k] and Stage-2 LogUp inverses W2[k] = (beta - U[k])^{-1}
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
        let denom = beta - acc;
        let inv = denom
            .try_inverse()
            .ok_or_else(|| "LogUp pole hit (beta == u_k)".to_string())?;
        w2_ext[k] = inv;
        let [c0, c1_e] = ext_to_pair(inv);
        w2_c0[k] = c0;
        w2_c1[k] = c1_e;
    }

    // Verify honest per-visit LogUp rational sums match public tables before committing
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
                "witness fails Haböck LogUp multiset check at visit {visit_idx} (permutation or weights invalid)"
            ));
        }
    }

    // Stage 2: Commit W2 as a 2-column base-field Table [w2_c0, w2_c1] via WHIR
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

    // ── Sumcheck #1: R1CS outer sumcheck (deg 3) ─────────────────────────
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

    // ── Sumcheck #2: R1CS inner linear reduction to W1(r_in) (deg 2) ─────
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

    // ── Sumcheck #3: Haböck LogUp inverse well-formedness (deg 3) ────────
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

    // ── Sumcheck #4: LogUp wire binding U(r_2) = <c_U, W1> (deg 2) ───────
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

    // ── Sumcheck #5: Per-visit Haböck LogUp rational-sum identity (deg 2) ─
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

    // ── WHIR Prescribed-Point Openings for W1 and W2 ─────────────────────
    // W1 opened at 3 points: hypercube(0) [checks W1[0] == 1], r_in, r_u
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

    // W2 ([c0, c1]) opened at 2 points: r_2, r_3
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

    Ok(WhirLogUpReceipt {
        schema_version: RECEIPT_SCHEMA_VERSION.to_string(),
        zero_knowledge: false,
        statement: statement.clone(),
        metadata: metadata.clone(),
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
        arithmetization: ArithmetizationSummary {
            w1_active_vars: sys.num_w1_vars,
            w1_padded_len: sys.w1_len,
            r1cs_gates: sys.gates.len(),
            logup_lookups: sys.logup_entries.len(),
            w2_padded_len: sys.w2_len,
            common_denom_checked: common_denom,
            max_abs_scaled_int: max_abs,
            overflow_guard_passed: true,
        },
        proof_bytes_hex: hex::encode(&proof_bytes),
        proof_bytes_len,
        prove_elapsed_us: t0.elapsed().as_micros(),
    })
}

/// Independent fail-closed checker verifying a serialized `WhirLogUpReceipt` given ONLY public `(c1, c2)`.
///
/// The checker NEVER reads any prover witness during cryptographic verification (`optional_witness_for_approx`
/// is used ONLY when `statement.mode == Approx` to run the Layer-2 exact rational Lipschitz/margin check).
pub fn verify_whir_logup_independent(
    c1: &CircuitSpec,
    c2: &CircuitSpec,
    receipt: &WhirLogUpReceipt,
    optional_witness_for_approx: Option<&GaugeWitness>,
) -> IndependentCheckReport {
    let t0 = Instant::now();
    let mut reasons = Vec::new();
    let mut schema_and_metadata_ok = true;
    let mut commitment_binding_ok = true;
    let mut r1cs_sumcheck_ok = false;
    let mut logup_sumcheck_ok = false;
    let mut whir_openings_ok = false;
    let mut semantic_overflow_guard_ok = false;

    // 1. Fail-closed schema, non-ZK disclosure, and digest checks
    if receipt.schema_version != RECEIPT_SCHEMA_VERSION {
        schema_and_metadata_ok = false;
        reasons.push(format!(
            "unsupported receipt schema_version '{}'",
            receipt.schema_version
        ));
    }
    if receipt.statement.schema_version != STATEMENT_SCHEMA_VERSION {
        schema_and_metadata_ok = false;
        reasons.push(format!(
            "unsupported statement schema_version '{}'",
            receipt.statement.schema_version
        ));
    }
    if receipt.zero_knowledge {
        schema_and_metadata_ok = false;
        reasons.push("false zero-knowledge claim rejected: Standard WHIR + unmasked sumcheck is NOT zero knowledge".to_string());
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
    if blake3_circuit(c1) != receipt.statement.circuit_1_blake3 {
        commitment_binding_ok = false;
        reasons.push("public circuit_1 BLAKE3 digest mismatch".to_string());
    }
    if blake3_circuit(c2) != receipt.statement.circuit_2_blake3 {
        commitment_binding_ok = false;
        reasons.push("public circuit_2 BLAKE3 digest mismatch".to_string());
    }

    // 2. Semantic anti-wraparound guard on public circuits & receipt summary
    let mut pub_rats = Vec::new();
    collect_circuit_rationals(c1, &mut pub_rats);
    collect_circuit_rationals(c2, &mut pub_rats);
    match check_no_modular_wraparound(pub_rats.iter()) {
        Ok((pub_lcm, _)) => {
            if receipt.arithmetization.overflow_guard_passed
                && receipt.arithmetization.common_denom_checked as u128 <= MAX_COMMON_DENOM
                && receipt.arithmetization.max_abs_scaled_int as u128 <= MAX_ABS_SCALED_INT
                && (receipt.arithmetization.common_denom_checked % pub_lcm == 0)
            {
                semantic_overflow_guard_ok = true;
            } else {
                reasons.push("receipt overflow guard metadata failed ceiling/divisibility check".to_string());
            }
        }
        Err(e) => reasons.push(e),
    }

    // 3. Strict hex & bincode deserialization (reject truncated or trailing garbage bytes!)
    let raw_bytes = match hex::decode(&receipt.proof_bytes_hex) {
        Ok(b) => b,
        Err(e) => {
            reasons.push(format!("malformed proof_bytes_hex: {e}"));
            return IndependentCheckReport {
                verdict: Verdict::Reject,
                schema_and_metadata_ok,
                commitment_binding_ok,
                r1cs_sumcheck_ok,
                logup_sumcheck_ok,
                whir_openings_ok,
                semantic_overflow_guard_ok,
                classical_semantic_report: None,
                proof_bytes_len: receipt.proof_bytes_len,
                verify_elapsed_us: t0.elapsed().as_micros(),
                reasons,
            };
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
            // Check exact byte length (no trailing garbage allowed!)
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
            return IndependentCheckReport {
                verdict: Verdict::Reject,
                schema_and_metadata_ok,
                commitment_binding_ok,
                r1cs_sumcheck_ok,
                logup_sumcheck_ok,
                whir_openings_ok,
                semantic_overflow_guard_ok,
                classical_semantic_report: None,
                proof_bytes_len: raw_bytes.len(),
                verify_elapsed_us: t0.elapsed().as_micros(),
                reasons,
            };
        }
    };

    // 4. Deterministically recompile public R1CS & LogUp system from (statement, c1, c2) ONLY
    let sys = match compile_public_system(&receipt.statement, c1, c2) {
        Ok(s) => s,
        Err(e) => {
            reasons.push(format!("public system compilation failed: {e}"));
            return IndependentCheckReport {
                verdict: Verdict::Reject,
                schema_and_metadata_ok,
                commitment_binding_ok,
                r1cs_sumcheck_ok,
                logup_sumcheck_ok,
                whir_openings_ok,
                semantic_overflow_guard_ok,
                classical_semantic_report: None,
                proof_bytes_len: raw_bytes.len(),
                verify_elapsed_us: t0.elapsed().as_micros(),
                reasons,
            };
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
            return IndependentCheckReport {
                verdict: Verdict::Reject,
                schema_and_metadata_ok,
                commitment_binding_ok,
                r1cs_sumcheck_ok,
                logup_sumcheck_ok,
                whir_openings_ok,
                semantic_overflow_guard_ok,
                classical_semantic_report: None,
                proof_bytes_len: raw_bytes.len(),
                verify_elapsed_us: t0.elapsed().as_micros(),
                reasons,
            };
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
            return IndependentCheckReport {
                verdict: Verdict::Reject,
                schema_and_metadata_ok,
                commitment_binding_ok,
                r1cs_sumcheck_ok,
                logup_sumcheck_ok,
                whir_openings_ok,
                semantic_overflow_guard_ok,
                classical_semantic_report: None,
                proof_bytes_len: raw_bytes.len(),
                verify_elapsed_us: t0.elapsed().as_micros(),
                reasons,
            };
        }
    };

    let mut ch = new_transcript_challenger(&receipt.statement, &receipt.metadata);

    // Absorb Stage-1 domain separator + commitment W1 (mirrors prover commit)
    let mut ds1 = DomainSeparator::new(vec![]);
    pcs1.add_domain_separator::<DIGEST_BYTES>(&mut ds1);
    ds1.observe_domain_separator(&mut ch);
    ch.observe(payload.comm_w1.clone());

    // Sample post-commitment Haböck LogUp challenges (eta, beta)
    let eta: ExtF = ch.sample_algebra_element();
    let beta: ExtF = ch.sample_algebra_element();

    // Absorb Stage-2 domain separator + commitment W2
    let mut ds2 = DomainSeparator::new(vec![]);
    pcs2.add_domain_separator::<DIGEST_BYTES>(&mut ds2);
    ds2.observe_domain_separator(&mut ch);
    ch.observe(payload.comm_w2.clone());

    // Verify Sumcheck #1 (R1CS outer)
    let tau1: Vec<ExtF> = (0..sys.r1cs_num_vars_log2)
        .map(|_| ch.sample_algebra_element())
        .collect();
    let sc1_res = verify_sumcheck_deg3_zero(&payload.sc1_r1cs_rounds, sys.r1cs_num_vars_log2, &mut ch);
    let (r1_pt, sc1_ok) = match sc1_res {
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

    // Verify Sumcheck #2 (R1CS inner linear reduction)
    let gamma1: ExtF = ch.sample_algebra_element();
    let gamma1_sq = gamma1 * gamma1;
    let [va, vb, vc] = payload.sc1_claimed_abc;
    let sc2_target = va + gamma1 * vb + gamma1_sq * vc;
    let sc2_res = verify_sumcheck_deg2(
        &payload.sc2_r1cs_inner_rounds,
        sc2_target,
        sys.w1_num_vars_log2,
        &mut ch,
    );
    let (r_in_pt, sc2_ok) = match sc2_res {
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

    // Verify Sumcheck #3 (Haböck LogUp inverse well-formedness)
    let tau2: Vec<ExtF> = (0..sys.w2_num_vars_log2)
        .map(|_| ch.sample_algebra_element())
        .collect();
    let sc3_res =
        verify_sumcheck_deg3_zero(&payload.sc3_logup_inv_rounds, sys.w2_num_vars_log2, &mut ch);
    let (r2_pt, sc3_ok) = match sc3_res {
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

    // Verify Sumcheck #4 (LogUp wire binding U(r_2) = <c_U, W1>)
    let sc4_res = verify_sumcheck_deg2(
        &payload.sc4_logup_wire_rounds,
        payload.sc3_claimed_w2_u[1],
        sys.w1_num_vars_log2,
        &mut ch,
    );
    let (r_u_pt, sc4_ok) = match sc4_res {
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

    // Verify Sumcheck #5 (Per-visit Haböck LogUp rational-sum identity)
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
    let sc5_res = verify_sumcheck_deg2(
        &payload.sc5_logup_sum_rounds,
        public_target_sum,
        sys.w2_num_vars_log2,
        &mut ch,
    );
    let (r3_pt, sc5_ok) = match sc5_res {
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

    // 6. REAL `p3-whir` Prescribed-Point Verification for BOTH W1 and W2!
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
            // Reconstruct ExtF evaluations of W2 = w2_c0 + w2_c1 * X_ext at r_2 and r_3:
            // Note: because eval_mle is F-linear, MLE(w2_c0)(r) + X_ext * MLE(w2_c1)(r) == MLE(W2)(r)!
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
        (Err(e), _) => {
            reasons.push(format!("WHIR W1 verification rejected: {e:?}"));
        }
        (_, Err(e)) => {
            reasons.push(format!("WHIR W2 verification rejected: {e:?}"));
        }
    }

    // 7. Layer-2 Semantic Obligations for Approx Mode (independent Lipschitz/margin check)
    let mut classical_semantic_report = None;
    let crypto_all_ok = schema_and_metadata_ok
        && commitment_binding_ok
        && r1cs_sumcheck_ok
        && logup_sumcheck_ok
        && whir_openings_ok
        && semantic_overflow_guard_ok
        && reasons.is_empty();

    let verdict = match receipt.statement.mode {
        ProofMode::Exact => {
            if crypto_all_ok {
                Verdict::AcceptExact
            } else {
                Verdict::Reject
            }
        }
        ProofMode::Approx => {
            if !crypto_all_ok {
                Verdict::Reject
            } else if let Some(wit) = optional_witness_for_approx {
                let sem = verify_classical(&receipt.statement, &receipt.metadata, c1, c2, wit);
                let v = sem.verdict;
                if v != Verdict::AcceptApproxMarginSafe {
                    reasons.extend(sem.reasons.clone());
                }
                classical_semantic_report = Some(sem);
                v
            } else {
                reasons.push("approx mode semantic obligation requires explicit witness/bounds audit; conservatively rejecting incomplete check".to_string());
                Verdict::Reject
            }
        }
    };

    IndependentCheckReport {
        verdict,
        schema_and_metadata_ok,
        commitment_binding_ok,
        r1cs_sumcheck_ok,
        logup_sumcheck_ok,
        whir_openings_ok,
        semantic_overflow_guard_ok,
        classical_semantic_report,
        proof_bytes_len: raw_bytes.len(),
        verify_elapsed_us: t0.elapsed().as_micros(),
        reasons,
    }
}

/// Helper for receipt BLAKE3 digest in reproduction manifests.
pub fn blake3_receipt(receipt: &WhirLogUpReceipt) -> String {
    blake3_domain_hex("GAUGE-WHIR-01/RECEIPT/V1", &canonical_json_bytes(receipt))
}
