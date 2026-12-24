use std::time::Instant;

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

use crate::learned::{
    compute_schur_dark_covariance, mat_mul, mat_t, symmetric_jacobi_eigh, symmetrize,
};
use crate::provenance::{
    blake3_domain_hex, check_provenance_policy, dequantize_mat_q12, dequantize_mat_q16,
    evaluate_query_tristate_classical, isqrt_floor_u128, q16_round, AmortizedQueryStatement,
    FourPillarAssessment, ProvenanceVerdict, QualificationMode, QualifiedMetricArtifact,
    BEHAVIORAL_RELEVANCE_DISCLOSURE, DOMAIN_CAL_STATES, Q12_SCALE, Q16_SCALE,
};

pub const PHASE_A_RECEIPT_SCHEMA: &str = "gauge-whir-03/phase-a-calibration-whir/v1";
pub const PHASE_B_RECEIPT_SCHEMA: &str = "gauge-whir-03/phase-b-query-whir/v1";
pub const WHIR_BACKEND_PIN: &str =
    "Client-Side-Proving/Plonky3@458ef546a251ab4d9d73c453d24a414334786ca0 (p3-whir + p3-blake3 + p3-goldilocks)";
pub const PHASE_A_TRANSCRIPT_TAG: &[u8] = b"GAUGE-WHIR-03/PHASE-A-CAL-PROVENANCE/V1";
pub const PHASE_B_TRANSCRIPT_TAG: &[u8] = b"GAUGE-WHIR-03/PHASE-B-AMORTIZED-QUERY/V1";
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

// ── Shared Generic R1CS + Haböck LogUp + 5-Sumcheck + 2-WHIR Core ────────

fn i64_to_f(v: i64) -> BaseF {
    if v >= 0 {
        BaseF::from_u64(v as u64)
    } else {
        BaseF::ZERO - BaseF::from_u64(v.unsigned_abs())
    }
}

fn i128_to_f(v: i128) -> BaseF {
    let p = Goldilocks::ORDER_U64 as u128;
    if v >= 0 {
        BaseF::from_u64((v as u128 % p) as u64)
    } else {
        BaseF::ZERO - BaseF::from_u64((v.unsigned_abs() % p) as u64)
    }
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

#[derive(Clone, Debug)]
struct SparseGate {
    a: Vec<(usize, BaseF)>,
    b: Vec<(usize, BaseF)>,
    c: Vec<(usize, BaseF)>,
}

#[derive(Clone, Debug)]
struct LogUpEntry {
    table_id: usize,
    wire_slots: Vec<usize>,
}

#[derive(Clone, Debug)]
struct BitRange {
    value_slot: usize,
    bit_slots: Vec<usize>,
}

struct GenericSystem {
    num_w1_vars: usize,
    w1_len: usize,
    w1_log2: usize,
    gates: Vec<SparseGate>,
    r1cs_log2: usize,
    logup_entries: Vec<LogUpEntry>,
    public_tables: Vec<Vec<Vec<BaseF>>>,
    w2_len: usize,
    w2_log2: usize,
    bit_ranges: Vec<BitRange>,
}

fn next_pow2_min(n: usize, min_log2: usize) -> (usize, usize) {
    let len = n.max(1usize << min_log2).next_power_of_two();
    (len, len.trailing_zeros() as usize)
}

fn bit_width(max_inclusive: u64) -> usize {
    if max_inclusive == 0 {
        1
    } else {
        (64 - max_inclusive.leading_zeros()) as usize
    }
}

fn add_bit_range(
    alloc: &mut impl FnMut() -> usize,
    one: usize,
    gates: &mut Vec<SparseGate>,
    bit_ranges: &mut Vec<BitRange>,
    value_slot: usize,
    num_bits: usize,
) {
    let mut bit_slots = Vec::with_capacity(num_bits);
    let mut lin = Vec::with_capacity(num_bits);
    for b in 0..num_bits {
        let s = alloc();
        bit_slots.push(s);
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
    bit_ranges.push(BitRange {
        value_slot,
        bit_slots,
    });
}

fn eval_lin(terms: &[(usize, BaseF)], w1: &[BaseF]) -> BaseF {
    let mut acc = BaseF::ZERO;
    for &(idx, coeff) in terms {
        acc += coeff * w1[idx];
    }
    acc
}

fn fill_bit_ranges(bit_ranges: &[BitRange], w1: &mut [BaseF]) -> Result<(), String> {
    for br in bit_ranges {
        let val = w1[br.value_slot].as_canonical_u64();
        let max_v = if br.bit_slots.len() >= 64 {
            u64::MAX
        } else {
            (1u64 << br.bit_slots.len()) - 1
        };
        if val > max_v {
            return Err(format!(
                "bit-range violation on slot {}: value {val} > {}-bit max {max_v}",
                br.value_slot,
                br.bit_slots.len()
            ));
        }
        for (b, &bs) in br.bit_slots.iter().enumerate() {
            w1[bs] = BaseF::from_u64((val >> b) & 1);
        }
    }
    Ok(())
}

// ── Sumcheck & WHIR PCS Primitives ───────────────────────────────────────

fn eval_eq_table(point: &[ExtF]) -> Vec<ExtF> {
    let mut tbl = vec![ExtF::ONE];
    for &r in point {
        let omr = ExtF::ONE - r;
        let mut next = Vec::with_capacity(tbl.len() * 2);
        for &v in &tbl {
            next.push(v * omr);
            next.push(v * r);
        }
        tbl = next;
    }
    tbl
}

fn eval_eq_points(a: &[ExtF], b: &[ExtF]) -> ExtF {
    let mut acc = ExtF::ONE;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc *= x * y + (ExtF::ONE - x) * (ExtF::ONE - y);
    }
    acc
}

fn eval_mle(vals: &[ExtF], point: &[ExtF]) -> ExtF {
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
    evals[0] * ((r - one) * (r - two) * two_inv)
        + evals[1] * (-(r * (r - two)))
        + evals[2] * (r * (r - one) * two_inv)
}

fn lagrange_deg3(evals: [ExtF; 4], r: ExtF) -> ExtF {
    let two_inv = ExtF::from_u64(2).inverse();
    let six_inv = ExtF::from_u64(6).inverse();
    let one = ExtF::ONE;
    let two = ExtF::from_u64(2);
    let three = ExtF::from_u64(3);
    evals[0] * (-((r - one) * (r - two) * (r - three)) * six_inv)
        + evals[1] * ((r * (r - two) * (r - three)) * two_inv)
        + evals[2] * (-(r * (r - one) * (r - three)) * two_inv)
        + evals[3] * ((r * (r - one) * (r - two)) * six_inv)
}

fn prove_sumcheck_deg2(
    mut p: Vec<ExtF>,
    mut q: Vec<ExtF>,
    num_vars: usize,
    ch: &mut Blake3Challenger,
) -> (Vec<[ExtF; 3]>, Point<ExtF>, ExtF) {
    let mut rounds = Vec::with_capacity(num_vars);
    let mut challenges = Vec::with_capacity(num_vars);
    for _ in 0..num_vars {
        let half = p.len() / 2;
        let (mut s0, mut s1, mut s2) = (ExtF::ZERO, ExtF::ZERO, ExtF::ZERO);
        for j in 0..half {
            let (p0, p1) = (p[j], p[j + half]);
            let (q0, q1) = (q[j], q[j + half]);
            s0 += p0 * q0;
            s1 += p1 * q1;
            s2 += (p1 + p1 - p0) * (q1 + q1 - q0);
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
    (rounds, Point::new(challenges), q[0])
}

fn verify_sumcheck_deg2(
    rounds: &[[ExtF; 3]],
    mut claim: ExtF,
    num_vars: usize,
    ch: &mut Blake3Challenger,
) -> Result<(Point<ExtF>, ExtF), String> {
    if rounds.len() != num_vars {
        return Err(format!("deg2 sumcheck rounds {} != {num_vars}", rounds.len()));
    }
    let mut challenges = Vec::with_capacity(num_vars);
    for (idx, &evals) in rounds.iter().enumerate() {
        if evals[0] + evals[1] != claim {
            return Err(format!("deg2 sumcheck failed at round {idx}"));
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
            let (e0, de) = (e[j], e[j + half] - e[j]);
            let (a0, da) = (a[j], a[j + half] - a[j]);
            let (b0, db) = (b[j], b[j + half] - b[j]);
            let (c0, dc) = (c[j], c[j + half] - c[j]);
            let (mut ev, mut av, mut bv, mut cv) = (e0, a0, b0, c0);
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
            let (e0, de) = (e[j], e[j + half] - e[j]);
            let (w0, dw) = (w2[j], w2[j + half] - w2[j]);
            let (u0, du) = (u[j], u[j + half] - u[j]);
            let (mut ev, mut wv, mut uv) = (e0, w0, u0);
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
        return Err(format!("deg3 sumcheck rounds {} != {num_vars}", rounds.len()));
    }
    let mut claim = ExtF::ZERO;
    let mut challenges = Vec::with_capacity(num_vars);
    for (idx, &evals) in rounds.iter().enumerate() {
        if evals[0] + evals[1] != claim {
            return Err(format!("deg3 sumcheck failed at round {idx}"));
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

fn prove_generic_whir_logup(
    sys: &GenericSystem,
    w1: &[BaseF],
    transcript_domain: &[u8],
    statement_digest_hex: &str,
    security_bits: usize,
    pow_bits: usize,
) -> Result<Vec<u8>, String> {
    for (g_idx, gate) in sys.gates.iter().enumerate() {
        let av = eval_lin(&gate.a, w1);
        let bv = eval_lin(&gate.b, w1);
        let cv = eval_lin(&gate.c, w1);
        if av * bv != cv {
            return Err(format!(
                "witness fails R1CS gate {g_idx} before proving (cannot forge honest proof)"
            ));
        }
    }

    let pcs1 = build_pcs(sys.w1_log2, security_bits, pow_bits)?;
    let fold2 = pcs1.folding_factor.at_round(0);
    let table1 = Table::new(RowMajorMatrix::new(w1.to_vec(), sys.w1_len));
    let wit1 = SuffixProver::<BaseF, ExtF>::new_witness(vec![table1], fold2);
    let pcs1_exact = build_pcs(wit1.num_variables(), security_bits, pow_bits)?;

    let mut seed = Vec::new();
    seed.extend_from_slice(transcript_domain);
    seed.extend_from_slice(statement_digest_hex.as_bytes());
    let init_digest = blake3::hash(&seed);
    let mut ch: Blake3Challenger =
        SerializingChallenger64::from_hasher(init_digest.as_bytes().to_vec(), Blake3);

    // Stage 1 commit W1
    let mut ds1 = DomainSeparator::new(vec![]);
    pcs1_exact.add_domain_separator::<DIGEST_BYTES>(&mut ds1);
    ds1.observe_domain_separator(&mut ch);
    let (comm_w1, pd1) =
        <GaugeWhirPcs as MultilinearPcs<ExtF, Blake3Challenger>>::commit(&pcs1_exact, wit1, &mut ch);

    let eta: ExtF = ch.sample_algebra_element();
    let beta: ExtF = ch.sample_algebra_element();

    let mut u_vec = vec![ExtF::ZERO; sys.w2_len];
    let mut w2_ext = vec![ExtF::ZERO; sys.w2_len];
    let mut w2_c0 = vec![BaseF::ZERO; sys.w2_len];
    let mut w2_c1 = vec![BaseF::ZERO; sys.w2_len];
    for (k, entry) in sys.logup_entries.iter().enumerate() {
        let mut acc = ExtF::ZERO;
        let mut ep = ExtF::ONE;
        for &slot in &entry.wire_slots {
            acc += ep * ext_from_base(w1[slot]);
            ep *= eta;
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

    for (tid, tbl) in sys.public_tables.iter().enumerate() {
        let mut lhs = ExtF::ZERO;
        for (k, e) in sys.logup_entries.iter().enumerate() {
            if e.table_id == tid {
                lhs += w2_ext[k];
            }
        }
        let mut rhs = ExtF::ZERO;
        for tup in tbl {
            let mut val = ExtF::ZERO;
            let mut ep = ExtF::ONE;
            for &x in tup {
                val += ep * ext_from_base(x);
                ep *= eta;
            }
            rhs += (beta - val)
                .try_inverse()
                .ok_or_else(|| "LogUp public table pole hit".to_string())?;
        }
        if lhs != rhs {
            return Err(format!("witness fails Haböck LogUp check on table {tid}"));
        }
    }

    // Stage 2 commit W2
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

    // Sumcheck #1
    let tau1: Vec<ExtF> = (0..sys.r1cs_log2).map(|_| ch.sample_algebra_element()).collect();
    let eq_tau1 = eval_eq_table(&tau1);
    let r1cs_len = 1usize << sys.r1cs_log2;
    let mut a_ev = vec![ExtF::ZERO; r1cs_len];
    let mut b_ev = vec![ExtF::ZERO; r1cs_len];
    let mut c_ev = vec![ExtF::ZERO; r1cs_len];
    for (idx, g) in sys.gates.iter().enumerate() {
        a_ev[idx] = ext_from_base(eval_lin(&g.a, w1));
        b_ev[idx] = ext_from_base(eval_lin(&g.b, w1));
        c_ev[idx] = ext_from_base(eval_lin(&g.c, w1));
    }
    let (sc1_rounds, r1_pt, sc1_abc) =
        prove_sumcheck_r1cs(eq_tau1, a_ev, b_ev, c_ev, sys.r1cs_log2, &mut ch);
    for &v in &sc1_abc {
        ch.observe_algebra_element(v);
    }

    // Sumcheck #2
    let gamma1: ExtF = ch.sample_algebra_element();
    let gamma1_sq = gamma1 * gamma1;
    let eq_r1 = eval_eq_table(r1_pt.as_slice());
    let mut c_r1 = vec![ExtF::ZERO; sys.w1_len];
    for (idx, g) in sys.gates.iter().enumerate() {
        let w = eq_r1[idx];
        for &(s, c) in &g.a {
            c_r1[s] += w * ext_from_base(c);
        }
        let wg = w * gamma1;
        for &(s, c) in &g.b {
            c_r1[s] += wg * ext_from_base(c);
        }
        let wg2 = w * gamma1_sq;
        for &(s, c) in &g.c {
            c_r1[s] += wg2 * ext_from_base(c);
        }
    }
    let w1_ext: Vec<ExtF> = w1.iter().map(|&x| ext_from_base(x)).collect();
    let (sc2_rounds, r_in_pt, sc2_w1) =
        prove_sumcheck_deg2(c_r1, w1_ext.clone(), sys.w1_log2, &mut ch);
    ch.observe_algebra_element(sc2_w1);

    // Sumcheck #3
    let tau2: Vec<ExtF> = (0..sys.w2_log2).map(|_| ch.sample_algebra_element()).collect();
    let mut eq_tau2 = eval_eq_table(&tau2);
    for k in sys.logup_entries.len()..sys.w2_len {
        eq_tau2[k] = ExtF::ZERO;
    }
    let (sc3_rounds, r2_pt, sc3_w2u) =
        prove_sumcheck_logup_inv(eq_tau2, w2_ext.clone(), u_vec, beta, sys.w2_log2, &mut ch);
    for &v in &sc3_w2u {
        ch.observe_algebra_element(v);
    }

    // Sumcheck #4
    let eq_r2 = eval_eq_table(r2_pt.as_slice());
    let mut c_u = vec![ExtF::ZERO; sys.w1_len];
    for (k, e) in sys.logup_entries.iter().enumerate() {
        let wk = eq_r2[k];
        let mut ep = ExtF::ONE;
        for &slot in &e.wire_slots {
            c_u[slot] += wk * ep;
            ep *= eta;
        }
    }
    let (sc4_rounds, r_u_pt, sc4_w1u) = prove_sumcheck_deg2(c_u, w1_ext, sys.w1_log2, &mut ch);
    ch.observe_algebra_element(sc4_w1u);

    // Sumcheck #5
    let nu: ExtF = ch.sample_algebra_element();
    let mut nu_pows = Vec::with_capacity(sys.public_tables.len());
    let mut cur_nu = ExtF::ONE;
    for _ in 0..sys.public_tables.len() {
        nu_pows.push(cur_nu);
        cur_nu *= nu;
    }
    let mut l_tbl = vec![ExtF::ZERO; sys.w2_len];
    for (k, e) in sys.logup_entries.iter().enumerate() {
        l_tbl[k] = nu_pows[e.table_id];
    }
    let (sc5_rounds, r3_pt, sc5_w2s) = prove_sumcheck_deg2(l_tbl, w2_ext, sys.w2_log2, &mut ch);
    ch.observe_algebra_element(sc5_w2s);

    // WHIR Openings
    let proto1 = OpeningProtocol::new(vec![TableSpec::new(
        TableShape::new(sys.w1_log2, 1),
        vec![
            OpeningBatch::new(vec![0], vec![]),
            OpeningBatch::new(vec![0], vec![]),
            OpeningBatch::new(vec![0], vec![]),
        ],
    )])
    .pad_to_min_num_variables(pcs1_exact.folding_factor.at_round(0));
    let pts1 = vec![Point::hypercube(0, sys.w1_log2), r_in_pt, r_u_pt];
    let whir_proof_w1 = pcs1_exact.open_at(pd1, &proto1, &pts1, &mut ch);

    let proto2 = OpeningProtocol::new(vec![TableSpec::new(
        TableShape::new(sys.w2_log2, 2),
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
        sc1_r1cs_rounds: sc1_rounds,
        sc1_claimed_abc: sc1_abc,
        sc2_r1cs_inner_rounds: sc2_rounds,
        sc2_claimed_w1_eval: sc2_w1,
        sc3_logup_inv_rounds: sc3_rounds,
        sc3_claimed_w2_u: sc3_w2u,
        sc4_logup_wire_rounds: sc4_rounds,
        sc4_claimed_w1_u_eval: sc4_w1u,
        sc5_logup_sum_rounds: sc5_rounds,
        sc5_claimed_w2_sum_eval: sc5_w2s,
        whir_proof_w1,
        whir_proof_w2,
    };
    bincode::serialize(&payload).map_err(|e| format!("bincode serialize failed: {e}"))
}

fn verify_generic_whir_logup(
    sys: &GenericSystem,
    proof_bytes: &[u8],
    transcript_domain: &[u8],
    statement_digest_hex: &str,
    security_bits: usize,
    pow_bits: usize,
) -> Result<(), Vec<String>> {
    let mut errs = Vec::new();
    let payload: InnerCryptoPayload = match bincode::deserialize(proof_bytes) {
        Ok(p) => {
            let expected = bincode::serialized_size(&p).unwrap_or(0) as usize;
            if expected != proof_bytes.len() {
                errs.push(format!(
                    "trailing garbage bytes: parsed {expected}, got {}",
                    proof_bytes.len()
                ));
            }
            p
        }
        Err(e) => return Err(vec![format!("bincode deserialize failed: {e}")]),
    };

    let base_pcs = build_pcs(sys.w1_log2, security_bits, pow_bits).map_err(|e| vec![e])?;
    let fold0 = base_pcs.folding_factor.at_round(0);
    let proto1 = OpeningProtocol::new(vec![TableSpec::new(
        TableShape::new(sys.w1_log2, 1),
        vec![
            OpeningBatch::new(vec![0], vec![]),
            OpeningBatch::new(vec![0], vec![]),
            OpeningBatch::new(vec![0], vec![]),
        ],
    )])
    .pad_to_min_num_variables(fold0);
    let proto2 = OpeningProtocol::new(vec![TableSpec::new(
        TableShape::new(sys.w2_log2, 2),
        vec![
            OpeningBatch::new(vec![0, 1], vec![]),
            OpeningBatch::new(vec![0, 1], vec![]),
        ],
    )])
    .pad_to_min_num_variables(fold0);

    let w1_sv = SuffixProver::<BaseF, ExtF>::new_witness(vec![Table::zero(1, sys.w1_log2)], fold0)
        .num_variables();
    let w2_sv = SuffixProver::<BaseF, ExtF>::new_witness(vec![Table::zero(2, sys.w2_log2)], fold0)
        .num_variables();
    let pcs1 = build_pcs(w1_sv, security_bits, pow_bits).map_err(|e| vec![e])?;
    let pcs2 = build_pcs(w2_sv, security_bits, pow_bits).map_err(|e| vec![e])?;

    let mut seed = Vec::new();
    seed.extend_from_slice(transcript_domain);
    seed.extend_from_slice(statement_digest_hex.as_bytes());
    let init_digest = blake3::hash(&seed);
    let mut ch: Blake3Challenger =
        SerializingChallenger64::from_hasher(init_digest.as_bytes().to_vec(), Blake3);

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

    // SC1
    let tau1: Vec<ExtF> = (0..sys.r1cs_log2).map(|_| ch.sample_algebra_element()).collect();
    let r1_pt = match verify_sumcheck_deg3_zero(&payload.sc1_r1cs_rounds, sys.r1cs_log2, &mut ch) {
        Ok((pt, fv)) => {
            for &v in &payload.sc1_claimed_abc {
                ch.observe_algebra_element(v);
            }
            let [va, vb, vc] = payload.sc1_claimed_abc;
            if eval_eq_points(&tau1, pt.as_slice()) * (va * vb - vc) != fv {
                errs.push("SC1 terminal identity failed".to_string());
            }
            pt
        }
        Err(e) => {
            errs.push(e);
            Point::new(vec![ExtF::ZERO; sys.r1cs_log2])
        }
    };

    // SC2
    let gamma1: ExtF = ch.sample_algebra_element();
    let gamma1_sq = gamma1 * gamma1;
    let [va, vb, vc] = payload.sc1_claimed_abc;
    let r_in_pt = match verify_sumcheck_deg2(
        &payload.sc2_r1cs_inner_rounds,
        va + gamma1 * vb + gamma1_sq * vc,
        sys.w1_log2,
        &mut ch,
    ) {
        Ok((pt, fv)) => {
            ch.observe_algebra_element(payload.sc2_claimed_w1_eval);
            let eq_r1 = eval_eq_table(r1_pt.as_slice());
            let mut c_r1 = vec![ExtF::ZERO; sys.w1_len];
            for (idx, g) in sys.gates.iter().enumerate() {
                let w = eq_r1[idx];
                for &(s, c) in &g.a {
                    c_r1[s] += w * ext_from_base(c);
                }
                let wg = w * gamma1;
                for &(s, c) in &g.b {
                    c_r1[s] += wg * ext_from_base(c);
                }
                let wg2 = w * gamma1_sq;
                for &(s, c) in &g.c {
                    c_r1[s] += wg2 * ext_from_base(c);
                }
            }
            if eval_mle(&c_r1, pt.as_slice()) * payload.sc2_claimed_w1_eval != fv {
                errs.push("SC2 terminal identity failed".to_string());
            }
            pt
        }
        Err(e) => {
            errs.push(e);
            Point::new(vec![ExtF::ZERO; sys.w1_log2])
        }
    };

    // SC3
    let tau2: Vec<ExtF> = (0..sys.w2_log2).map(|_| ch.sample_algebra_element()).collect();
    let r2_pt = match verify_sumcheck_deg3_zero(&payload.sc3_logup_inv_rounds, sys.w2_log2, &mut ch)
    {
        Ok((pt, fv)) => {
            for &v in &payload.sc3_claimed_w2_u {
                ch.observe_algebra_element(v);
            }
            let mut eq_tau2 = eval_eq_table(&tau2);
            for k in sys.logup_entries.len()..sys.w2_len {
                eq_tau2[k] = ExtF::ZERO;
            }
            let [vw2, vu] = payload.sc3_claimed_w2_u;
            if eval_mle(&eq_tau2, pt.as_slice()) * (vw2 * (beta - vu) - ExtF::ONE) != fv {
                errs.push("SC3 terminal identity failed".to_string());
            }
            pt
        }
        Err(e) => {
            errs.push(e);
            Point::new(vec![ExtF::ZERO; sys.w2_log2])
        }
    };

    // SC4
    let r_u_pt = match verify_sumcheck_deg2(
        &payload.sc4_logup_wire_rounds,
        payload.sc3_claimed_w2_u[1],
        sys.w1_log2,
        &mut ch,
    ) {
        Ok((pt, fv)) => {
            ch.observe_algebra_element(payload.sc4_claimed_w1_u_eval);
            let eq_r2 = eval_eq_table(r2_pt.as_slice());
            let mut c_u = vec![ExtF::ZERO; sys.w1_len];
            for (k, e) in sys.logup_entries.iter().enumerate() {
                let wk = eq_r2[k];
                let mut ep = ExtF::ONE;
                for &slot in &e.wire_slots {
                    c_u[slot] += wk * ep;
                    ep *= eta;
                }
            }
            if eval_mle(&c_u, pt.as_slice()) * payload.sc4_claimed_w1_u_eval != fv {
                errs.push("SC4 terminal identity failed".to_string());
            }
            pt
        }
        Err(e) => {
            errs.push(e);
            Point::new(vec![ExtF::ZERO; sys.w1_log2])
        }
    };

    // SC5
    let nu: ExtF = ch.sample_algebra_element();
    let mut nu_pows = Vec::with_capacity(sys.public_tables.len());
    let mut cur_nu = ExtF::ONE;
    let mut target_sum = ExtF::ZERO;
    for tbl in &sys.public_tables {
        nu_pows.push(cur_nu);
        let mut rhs = ExtF::ZERO;
        for tup in tbl {
            let mut val = ExtF::ZERO;
            let mut ep = ExtF::ONE;
            for &x in tup {
                val += ep * ext_from_base(x);
                ep *= eta;
            }
            if let Some(inv) = (beta - val).try_inverse() {
                rhs += inv;
            } else {
                errs.push("LogUp public table pole".to_string());
            }
        }
        target_sum += cur_nu * rhs;
        cur_nu *= nu;
    }
    let r3_pt = match verify_sumcheck_deg2(
        &payload.sc5_logup_sum_rounds,
        target_sum,
        sys.w2_log2,
        &mut ch,
    ) {
        Ok((pt, fv)) => {
            ch.observe_algebra_element(payload.sc5_claimed_w2_sum_eval);
            let mut l_tbl = vec![ExtF::ZERO; sys.w2_len];
            for (k, e) in sys.logup_entries.iter().enumerate() {
                l_tbl[k] = nu_pows[e.table_id];
            }
            if eval_mle(&l_tbl, pt.as_slice()) * payload.sc5_claimed_w2_sum_eval != fv {
                errs.push("SC5 terminal identity failed".to_string());
            }
            pt
        }
        Err(e) => {
            errs.push(e);
            Point::new(vec![ExtF::ZERO; sys.w2_log2])
        }
    };

    // WHIR prescribed-point verification
    let pts1 = vec![Point::hypercube(0, sys.w1_log2), r_in_pt, r_u_pt];
    let pts2 = vec![r2_pt, r3_pt];
    match (
        pcs1.verify_at(&payload.comm_w1, &payload.whir_proof_w1, &proto1, &pts1, &mut ch),
        pcs2.verify_at(&payload.comm_w2, &payload.whir_proof_w2, &proto2, &pts2, &mut ch),
    ) {
        (Ok(ev1), Ok(ev2)) => {
            let x_gen = ext_from_pair(BaseF::ZERO, BaseF::ONE);
            let w2_r2 = ev2[0].current()[0] + x_gen * ev2[0].current()[1];
            let w2_r3 = ev2[1].current()[0] + x_gen * ev2[1].current()[1];
            if ev1[0].current()[0] != ExtF::ONE {
                errs.push("WHIR W1(0) != 1".to_string());
            }
            if ev1[1].current()[0] != payload.sc2_claimed_w1_eval {
                errs.push("WHIR W1(r_in) mismatch".to_string());
            }
            if ev1[2].current()[0] != payload.sc4_claimed_w1_u_eval {
                errs.push("WHIR W1(r_u) mismatch".to_string());
            }
            if w2_r2 != payload.sc3_claimed_w2_u[0] {
                errs.push("WHIR W2(r2) mismatch".to_string());
            }
            if w2_r3 != payload.sc5_claimed_w2_sum_eval {
                errs.push("WHIR W2(r3) mismatch".to_string());
            }
        }
        (Err(e), _) => errs.push(format!("WHIR W1 verify rejected: {e:?}")),
        (_, Err(e)) => errs.push(format!("WHIR W2 verify rejected: {e:?}")),
    }

    if errs.is_empty() {
        Ok(())
    } else {
        Err(errs)
    }
}

// ── PHASE A: Certified Calibration Metric Provenance (Sample Covariance + Support Factor + Transport) ─

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhaseACalibrationWhirReceipt {
    pub schema_version: String,
    pub zero_knowledge: bool,
    pub security_bits: usize,
    pub pow_bits: usize,
    pub metric: QualifiedMetricArtifact,
    pub qualified_metric_blake3: String,
    pub r1cs_gates: usize,
    pub logup_lookups: usize,
    pub w1_active_vars: usize,
    pub w1_padded_len: usize,
    pub proof_bytes_hex: String,
    pub proof_bytes_len: usize,
    pub prove_elapsed_us: u128,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WhirProvenanceCheckReport {
    pub verdict: ProvenanceVerdict,
    pub pillars: FourPillarAssessment,
    pub proof_bytes_len: usize,
    pub verify_elapsed_us: u128,
    pub reasons: Vec<String>,
}

struct PhaseALayout {
    one: usize,
    est_slot: usize,
    est_t1: usize,
    est_t2: usize,
    h_slots: Vec<Vec<usize>>,
    mu_slots: Vec<usize>,
    d_slots: Vec<Vec<usize>>,
    cov_prods: Vec<(usize, usize, usize)>,
    cov_rem_slots: Vec<Vec<Option<usize>>>,
    g_slots: Vec<Vec<usize>>,
    g_inv_slots: Vec<Vec<usize>>,
    gg_prods: Vec<(usize, usize, usize)>,
    z_slots: Vec<Vec<usize>>,
    z_rem_slots: Vec<Vec<usize>>,
    zg_prods: Vec<(usize, usize, usize)>,
    tr_lo_slots: Vec<Vec<usize>>,
    tr_hi_slots: Vec<Vec<usize>>,
    e_slots: Vec<Vec<usize>>,
    lam_slots: Vec<usize>,
    lam_m1_slots: Vec<usize>,
    lam_diff_slots: Vec<usize>,
    u_slots: Vec<Vec<usize>>,
    u_rem_slots: Vec<Vec<usize>>,
    ue_prods: Vec<(usize, usize, usize)>,
    supp_lo_slots: Vec<Vec<usize>>,
    supp_hi_slots: Vec<Vec<usize>>,
}

fn compile_phase_a_system(
    metric: &QualifiedMetricArtifact,
    cal_states_q12: &[Vec<i64>],
    enforce_provenance_gate: bool,
) -> Result<(GenericSystem, PhaseALayout), String> {
    let d = metric.state_dim;
    let r = metric.supported_rank;
    let n_cal = cal_states_q12.len();
    if n_cal < 4 || n_cal != metric.provenance.n_cal_roots || d == 0 || r == 0 || r > d {
        return Err("Phase A dimension/n_cal mismatch".to_string());
    }
    if cal_states_q12.iter().any(|row| row.len() != d) {
        return Err("ragged calibration_states_q12".to_string());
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
    let mut logup_entries = Vec::new();

    // 1. Provenance estimator policy gate: estimator_id in {1, 2, 3, 4}
    let est_slot = alloc();
    let est_t1 = alloc();
    let est_t2 = alloc();
    let est_id = metric.provenance.estimator.to_id() as u64;
    gates.push(SparseGate {
        a: vec![(one, BaseF::ONE)],
        b: vec![(est_slot, BaseF::ONE)],
        c: vec![(one, BaseF::from_u64(est_id))],
    });
    if enforce_provenance_gate {
        // t1 = (e-1)(e-2), t2 = (e-3)(e-4), t1 * t2 = 0
        gates.push(SparseGate {
            a: vec![(est_slot, BaseF::ONE), (one, BaseF::ZERO - BaseF::ONE)],
            b: vec![(est_slot, BaseF::ONE), (one, BaseF::ZERO - BaseF::from_u64(2))],
            c: vec![(est_t1, BaseF::ONE)],
        });
        gates.push(SparseGate {
            a: vec![(est_slot, BaseF::ONE), (one, BaseF::ZERO - BaseF::from_u64(3))],
            b: vec![(est_slot, BaseF::ONE), (one, BaseF::ZERO - BaseF::from_u64(4))],
            c: vec![(est_t2, BaseF::ONE)],
        });
        gates.push(SparseGate {
            a: vec![(est_t1, BaseF::ONE)],
            b: vec![(est_t2, BaseF::ONE)],
            c: vec![],
        });
    } else {
        gates.push(SparseGate {
            a: vec![(one, BaseF::ONE)],
            b: vec![(est_t1, BaseF::ONE)],
            c: vec![],
        });
        gates.push(SparseGate {
            a: vec![(one, BaseF::ONE)],
            b: vec![(est_t2, BaseF::ONE)],
            c: vec![],
        });
    }

    // 2. Sample-to-covariance provenance: Haböck LogUp binds H_w[i] to committed calibration_states_q12
    let mut pub_cal_tbl = Vec::with_capacity(n_cal);
    let mut h_slots = vec![vec![0usize; d]; n_cal];
    for i in 0..n_cal {
        let idx_slot = alloc();
        gates.push(SparseGate {
            a: vec![(one, BaseF::ONE)],
            b: vec![(idx_slot, BaseF::ONE)],
            c: vec![(one, BaseF::from_u64(i as u64))],
        });
        let mut wire = Vec::with_capacity(d + 1);
        let mut tup = Vec::with_capacity(d + 1);
        wire.push(idx_slot);
        tup.push(BaseF::from_u64(i as u64));
        for c in 0..d {
            let hs = alloc();
            h_slots[i][c] = hs;
            wire.push(hs);
            tup.push(i64_to_f(cal_states_q12[i][c]));
        }
        pub_cal_tbl.push(tup);
        logup_entries.push(LogUpEntry {
            table_id: 0,
            wire_slots: wire,
        });
    }

    // mu_sum[c] = sum_i H[i][c]; D[i][c] = N * H[i][c] - mu_sum[c]
    let mu_slots: Vec<usize> = (0..d).map(|_| alloc()).collect();
    for c in 0..d {
        let lin: Vec<(usize, BaseF)> = (0..n_cal).map(|i| (h_slots[i][c], BaseF::ONE)).collect();
        gates.push(SparseGate {
            a: vec![(one, BaseF::ONE)],
            b: lin,
            c: vec![(mu_slots[c], BaseF::ONE)],
        });
    }
    let n_f = BaseF::from_u64(n_cal as u64);
    let mut d_slots = vec![vec![0usize; d]; n_cal];
    for i in 0..n_cal {
        for c in 0..d {
            let ds = alloc();
            d_slots[i][c] = ds;
            gates.push(SparseGate {
                a: vec![(one, BaseF::ONE)],
                b: vec![(h_slots[i][c], n_f), (mu_slots[c], BaseF::ZERO - BaseF::ONE)],
                c: vec![(ds, BaseF::ONE)],
            });
        }
    }

    // Upper-triangle exact sample covariance: sum_i D[i][a]*D[i][b] + K/2 = Sigma_1_q16[a][b]*K + rem_cov
    let k_cov = (n_cal as u64) * (n_cal as u64) * ((n_cal - 1) as u64) * 256u64;
    let k_bits = bit_width(k_cov.saturating_sub(1)).min(32);
    let mut cov_prods = Vec::with_capacity(n_cal * d * (d + 1) / 2);
    let mut cov_rem_slots = vec![vec![None; d]; d];
    for a in 0..d {
        for b in a..d {
            let mut sum_terms = Vec::with_capacity(n_cal + 1);
            for i in 0..n_cal {
                let p = alloc();
                gates.push(SparseGate {
                    a: vec![(d_slots[i][a], BaseF::ONE)],
                    b: vec![(d_slots[i][b], BaseF::ONE)],
                    c: vec![(p, BaseF::ONE)],
                });
                cov_prods.push((d_slots[i][a], d_slots[i][b], p));
                sum_terms.push((p, BaseF::ONE));
            }
            let rem_s = alloc();
            cov_rem_slots[a][b] = Some(rem_s);
            let rhs_const = i128_to_f(
                (metric.sigma_1_q16[a][b] as i128) * (k_cov as i128) - (k_cov as i128 / 2),
            );
            gates.push(SparseGate {
                a: vec![(one, BaseF::ONE)],
                b: sum_terms,
                c: vec![(one, rhs_const), (rem_s, BaseF::ONE)],
            });
            add_bit_range(&mut alloc, one, &mut gates, &mut bit_ranges, rem_s, k_bits);
        }
    }

    // 3. Contravariant transport: G * G_inv = I_d (exact in Q12 -> 2^24) & G * Sigma_1 * G^T ≈ Sigma_2
    let g_slots: Vec<Vec<usize>> = (0..d).map(|_| (0..d).map(|_| alloc()).collect()).collect();
    let g_inv_slots: Vec<Vec<usize>> = (0..d).map(|_| (0..d).map(|_| alloc()).collect()).collect();
    let mut gg_prods = Vec::with_capacity(d * d * d);
    let s_g_sq_f = BaseF::from_u64((Q12_SCALE * Q12_SCALE) as u64);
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
                gg_prods.push((g_slots[i][k], g_inv_slots[k][j], p));
                sum_terms.push((p, BaseF::ONE));
            }
            gates.push(SparseGate {
                a: vec![(one, BaseF::ONE)],
                b: sum_terms,
                c: if i == j {
                    vec![(one, s_g_sq_f)]
                } else {
                    vec![]
                },
            });
        }
    }

    // Z = round(G * Sigma_1 / 2^12), then |Z * G^T - Sigma_2 * 2^12| <= transport_tol_q28
    let s12_f = BaseF::from_u64(Q12_SCALE as u64);
    let half12_f = BaseF::from_u64((Q12_SCALE / 2) as u64);
    let z_slots: Vec<Vec<usize>> = (0..d).map(|_| (0..d).map(|_| alloc()).collect()).collect();
    let z_rem_slots: Vec<Vec<usize>> = (0..d).map(|_| (0..d).map(|_| alloc()).collect()).collect();
    for i in 0..d {
        for j in 0..d {
            let mut lin = Vec::with_capacity(d + 2);
            lin.push((z_slots[i][j], s12_f));
            for k in 0..d {
                let sv = i64_to_f(metric.sigma_1_q16[k][j]);
                if sv != BaseF::ZERO {
                    lin.push((g_slots[i][k], BaseF::ZERO - sv));
                }
            }
            lin.push((one, half12_f));
            gates.push(SparseGate {
                a: vec![(one, BaseF::ONE)],
                b: lin,
                c: vec![(z_rem_slots[i][j], BaseF::ONE)],
            });
            add_bit_range(&mut alloc, one, &mut gates, &mut bit_ranges, z_rem_slots[i][j], 12);
        }
    }

    let tol_tr = metric.transport_tol_q28;
    let tol_tr_bits = bit_width(tol_tr.saturating_mul(2)).min(32);
    let mut zg_prods = Vec::with_capacity(d * d * d);
    let tr_lo_slots: Vec<Vec<usize>> = (0..d).map(|_| (0..d).map(|_| alloc()).collect()).collect();
    let tr_hi_slots: Vec<Vec<usize>> = (0..d).map(|_| (0..d).map(|_| alloc()).collect()).collect();
    for i in 0..d {
        for j in 0..d {
            let mut lin = Vec::with_capacity(d + 1);
            for k in 0..d {
                let p = alloc();
                gates.push(SparseGate {
                    a: vec![(z_slots[i][k], BaseF::ONE)],
                    b: vec![(g_slots[j][k], BaseF::ONE)],
                    c: vec![(p, BaseF::ONE)],
                });
                zg_prods.push((z_slots[i][k], g_slots[j][k], p));
                lin.push((p, BaseF::ONE));
            }
            let target = i128_to_f((metric.sigma_2_q16[i][j] as i128) * (Q12_SCALE as i128));
            lin.push((one, BaseF::from_u64(tol_tr) - target));
            gates.push(SparseGate {
                a: vec![(one, BaseF::ONE)],
                b: lin,
                c: vec![(tr_lo_slots[i][j], BaseF::ONE)],
            });
            gates.push(SparseGate {
                a: vec![(one, BaseF::ONE)],
                b: vec![(tr_lo_slots[i][j], BaseF::ONE), (tr_hi_slots[i][j], BaseF::ONE)],
                c: vec![(one, BaseF::from_u64(2 * tol_tr))],
            });
            add_bit_range(&mut alloc, one, &mut gates, &mut bit_ranges, tr_lo_slots[i][j], tol_tr_bits);
            add_bit_range(&mut alloc, one, &mut gates, &mut bit_ranges, tr_hi_slots[i][j], tol_tr_bits);
        }
    }

    // 4. Quotient / Supported-Subspace PSD Factorization: E * diag(Lambda) * E^T ≈ Sigma_1 (r <= d!)
    let e_slots: Vec<Vec<usize>> = (0..d).map(|_| (0..r).map(|_| alloc()).collect()).collect();
    let lam_slots: Vec<usize> = (0..r).map(|_| alloc()).collect();
    let lam_m1_slots: Vec<usize> = (0..r).map(|_| alloc()).collect();
    let lam_diff_slots: Vec<usize> = (0..r.saturating_sub(1)).map(|_| alloc()).collect();
    for k in 0..r {
        gates.push(SparseGate {
            a: vec![(one, BaseF::ONE)],
            b: vec![(lam_m1_slots[k], BaseF::ONE), (one, BaseF::ONE)],
            c: vec![(lam_slots[k], BaseF::ONE)],
        });
        add_bit_range(&mut alloc, one, &mut gates, &mut bit_ranges, lam_m1_slots[k], 24);
    }
    for k in 0..(r - 1) {
        gates.push(SparseGate {
            a: vec![(one, BaseF::ONE)],
            b: vec![
                (lam_slots[k], BaseF::ONE),
                (lam_slots[k + 1], BaseF::ZERO - BaseF::ONE),
            ],
            c: vec![(lam_diff_slots[k], BaseF::ONE)],
        });
        add_bit_range(&mut alloc, one, &mut gates, &mut bit_ranges, lam_diff_slots[k], 24);
    }

    let u_slots: Vec<Vec<usize>> = (0..d).map(|_| (0..r).map(|_| alloc()).collect()).collect();
    let u_rem_slots: Vec<Vec<usize>> = (0..d).map(|_| (0..r).map(|_| alloc()).collect()).collect();
    for i in 0..d {
        for k in 0..r {
            // E[i][k] * Lambda[k] = U[i][k] * 2^12 + 2^11 - rem_u  <=> E*Lam + rem_u = U*2^12 + 2^11
            gates.push(SparseGate {
                a: vec![(e_slots[i][k], BaseF::ONE)],
                b: vec![(lam_slots[k], BaseF::ONE)],
                c: vec![
                    (u_slots[i][k], s12_f),
                    (one, half12_f),
                    (u_rem_slots[i][k], BaseF::ZERO - BaseF::ONE),
                ],
            });
            add_bit_range(&mut alloc, one, &mut gates, &mut bit_ranges, u_rem_slots[i][k], 12);
        }
    }

    let tol_supp = metric.supp_recon_tol_q24;
    let tol_supp_bits = bit_width(tol_supp.saturating_mul(2)).min(32);
    let mut ue_prods = Vec::with_capacity(d * d * r);
    let supp_lo_slots: Vec<Vec<usize>> = (0..d).map(|_| (0..d).map(|_| alloc()).collect()).collect();
    let supp_hi_slots: Vec<Vec<usize>> = (0..d).map(|_| (0..d).map(|_| alloc()).collect()).collect();
    for i in 0..d {
        for j in 0..d {
            let mut lin = Vec::with_capacity(r + 1);
            for k in 0..r {
                let p = alloc();
                gates.push(SparseGate {
                    a: vec![(u_slots[i][k], BaseF::ONE)],
                    b: vec![(e_slots[j][k], BaseF::ONE)],
                    c: vec![(p, BaseF::ONE)],
                });
                ue_prods.push((u_slots[i][k], e_slots[j][k], p));
                lin.push((p, BaseF::ONE));
            }
            let target = i128_to_f((metric.sigma_1_q16[i][j] as i128) * 256i128);
            lin.push((one, BaseF::from_u64(tol_supp) - target));
            gates.push(SparseGate {
                a: vec![(one, BaseF::ONE)],
                b: lin,
                c: vec![(supp_lo_slots[i][j], BaseF::ONE)],
            });
            gates.push(SparseGate {
                a: vec![(one, BaseF::ONE)],
                b: vec![(supp_lo_slots[i][j], BaseF::ONE), (supp_hi_slots[i][j], BaseF::ONE)],
                c: vec![(one, BaseF::from_u64(2 * tol_supp))],
            });
            add_bit_range(&mut alloc, one, &mut gates, &mut bit_ranges, supp_lo_slots[i][j], tol_supp_bits);
            add_bit_range(&mut alloc, one, &mut gates, &mut bit_ranges, supp_hi_slots[i][j], tol_supp_bits);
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
        public_tables: vec![pub_cal_tbl],
        w2_len,
        w2_log2,
        bit_ranges,
    };
    let lay = PhaseALayout {
        one,
        est_slot,
        est_t1,
        est_t2,
        h_slots,
        mu_slots,
        d_slots,
        cov_prods,
        cov_rem_slots,
        g_slots,
        g_inv_slots,
        gg_prods,
        z_slots,
        z_rem_slots,
        zg_prods,
        tr_lo_slots,
        tr_hi_slots,
        e_slots,
        lam_slots,
        lam_m1_slots,
        lam_diff_slots,
        u_slots,
        u_rem_slots,
        ue_prods,
        supp_lo_slots,
        supp_hi_slots,
    };
    Ok((sys, lay))
}

pub fn prove_calibration_provenance_whir(
    metric: &QualifiedMetricArtifact,
    cal_states_q12: &[Vec<i64>],
    g_q12: &[Vec<i64>],
    g_inv_q12: &[Vec<i64>],
    e_q12: &[Vec<i64>],
    lam_q12: &[i64],
    security_bits: usize,
    pow_bits: usize,
) -> Result<PhaseACalibrationWhirReceipt, String> {
    prove_calibration_provenance_whir_with_gate(
        metric,
        cal_states_q12,
        g_q12,
        g_inv_q12,
        e_q12,
        lam_q12,
        security_bits,
        pow_bits,
        true,
    )
}

pub fn prove_calibration_provenance_whir_with_gate(
    metric: &QualifiedMetricArtifact,
    cal_states_q12: &[Vec<i64>],
    g_q12: &[Vec<i64>],
    g_inv_q12: &[Vec<i64>],
    e_q12: &[Vec<i64>],
    lam_q12: &[i64],
    security_bits: usize,
    pow_bits: usize,
    enforce_provenance_gate: bool,
) -> Result<PhaseACalibrationWhirReceipt, String> {
    let t0 = Instant::now();
    if blake3_domain_hex(DOMAIN_CAL_STATES, &cal_states_q12) != metric.calibration_states_q12_blake3
    {
        return Err("calibration_states_q12 BLAKE3 digest mismatch".to_string());
    }
    let (sys, lay) = compile_phase_a_system(metric, cal_states_q12, enforce_provenance_gate)?;
    let d = metric.state_dim;
    let r = metric.supported_rank;
    let n_cal = cal_states_q12.len();
    let mut w1 = vec![BaseF::ZERO; sys.w1_len];
    w1[lay.one] = BaseF::ONE;

    // Provenance estimator slots
    let e_f = BaseF::from_u64(metric.provenance.estimator.to_id() as u64);
    w1[lay.est_slot] = e_f;
    if enforce_provenance_gate {
        w1[lay.est_t1] = (e_f - BaseF::ONE) * (e_f - BaseF::from_u64(2));
        w1[lay.est_t2] = (e_f - BaseF::from_u64(3)) * (e_f - BaseF::from_u64(4));
    }

    // Calibration states + exact centered deviations
    let mut mu_sum = vec![0i128; d];
    for i in 0..n_cal {
        // Fill idx_slot bound by LogUp entry
        let idx_slot = sys.logup_entries[i].wire_slots[0];
        w1[idx_slot] = BaseF::from_u64(i as u64);
        for c in 0..d {
            w1[lay.h_slots[i][c]] = i64_to_f(cal_states_q12[i][c]);
            mu_sum[c] += cal_states_q12[i][c] as i128;
        }
    }
    for c in 0..d {
        w1[lay.mu_slots[c]] = i128_to_f(mu_sum[c]);
    }
    let mut d_int = vec![vec![0i128; d]; n_cal];
    for i in 0..n_cal {
        for c in 0..d {
            d_int[i][c] = (n_cal as i128) * (cal_states_q12[i][c] as i128) - mu_sum[c];
            w1[lay.d_slots[i][c]] = i128_to_f(d_int[i][c]);
        }
    }
    for &(a_s, b_s, p_s) in &lay.cov_prods {
        w1[p_s] = w1[a_s] * w1[b_s];
    }
    let k_cov = (n_cal as i128) * (n_cal as i128) * ((n_cal - 1) as i128) * 256i128;
    let half_k = k_cov / 2;
    for a in 0..d {
        for b in a..d {
            let mut acc = 0i128;
            for i in 0..n_cal {
                acc += d_int[i][a] * d_int[i][b];
            }
            let rem = acc + half_k - (metric.sigma_1_q16[a][b] as i128) * k_cov;
            if rem < 0 || rem >= k_cov {
                return Err(format!(
                    "Sigma_1_q16[{a}][{b}] disagrees with sample covariance of calibration_states_q12 (rem={rem}, K={k_cov})"
                ));
            }
            w1[lay.cov_rem_slots[a][b].unwrap()] = BaseF::from_u64(rem as u64);
        }
    }

    // Gauge G, G_inv & contravariant transport
    for i in 0..d {
        for j in 0..d {
            w1[lay.g_slots[i][j]] = i64_to_f(g_q12[i][j]);
            w1[lay.g_inv_slots[i][j]] = i64_to_f(g_inv_q12[i][j]);
        }
    }
    for &(a_s, b_s, p_s) in &lay.gg_prods {
        w1[p_s] = w1[a_s] * w1[b_s];
    }

    let s12 = Q12_SCALE as i128;
    let half12 = s12 / 2;
    let mut z_int = vec![vec![0i128; d]; d];
    for i in 0..d {
        for j in 0..d {
            let mut acc = 0i128;
            for k in 0..d {
                acc += (g_q12[i][k] as i128) * (metric.sigma_1_q16[k][j] as i128);
            }
            // Find z such that z * s12 - acc + half12 in [0, s12)
            let z = (acc + half12 - 1).div_euclid(s12);
            let rem = z * s12 - acc + half12;
            z_int[i][j] = z;
            w1[lay.z_slots[i][j]] = i128_to_f(z);
            w1[lay.z_rem_slots[i][j]] = BaseF::from_u64(rem as u64);
        }
    }
    for &(a_s, b_s, p_s) in &lay.zg_prods {
        w1[p_s] = w1[a_s] * w1[b_s];
    }
    let tol_tr = metric.transport_tol_q28 as i128;
    for i in 0..d {
        for j in 0..d {
            let mut acc = 0i128;
            for k in 0..d {
                acc += z_int[i][k] * (g_q12[j][k] as i128);
            }
            let diff = acc - (metric.sigma_2_q16[i][j] as i128) * s12;
            if diff.abs() > tol_tr {
                return Err(format!(
                    "contravariant metric transport failed at ({i},{j}): |{diff}| > {tol_tr}"
                ));
            }
            let lo = (diff + tol_tr) as u64;
            let hi = (2 * tol_tr - (diff + tol_tr)) as u64;
            w1[lay.tr_lo_slots[i][j]] = BaseF::from_u64(lo);
            w1[lay.tr_hi_slots[i][j]] = BaseF::from_u64(hi);
        }
    }

    // Quotient / Supported-Subspace PSD Factorization
    for k in 0..r {
        if lam_q12[k] <= 0 {
            return Err(format!("non-positive support eigenvalue Lambda[{k}] = {}", lam_q12[k]));
        }
        w1[lay.lam_slots[k]] = BaseF::from_u64(lam_q12[k] as u64);
        w1[lay.lam_m1_slots[k]] = BaseF::from_u64((lam_q12[k] - 1) as u64);
    }
    for k in 0..(r - 1) {
        if lam_q12[k] < lam_q12[k + 1] {
            return Err("support eigenvalues not sorted descending".to_string());
        }
        w1[lay.lam_diff_slots[k]] = BaseF::from_u64((lam_q12[k] - lam_q12[k + 1]) as u64);
    }
    let mut u_int = vec![vec![0i128; r]; d];
    for i in 0..d {
        for k in 0..r {
            w1[lay.e_slots[i][k]] = i64_to_f(e_q12[i][k]);
            let prod = (e_q12[i][k] as i128) * (lam_q12[k] as i128);
            // prod + rem_u = u * s12 + half12, rem_u in [0, s12)
            let u = (prod + half12 - 1).div_euclid(s12);
            let rem = u * s12 + half12 - prod;
            u_int[i][k] = u;
            w1[lay.u_slots[i][k]] = i128_to_f(u);
            w1[lay.u_rem_slots[i][k]] = BaseF::from_u64(rem as u64);
        }
    }
    for &(a_s, b_s, p_s) in &lay.ue_prods {
        w1[p_s] = w1[a_s] * w1[b_s];
    }
    let tol_supp = metric.supp_recon_tol_q24 as i128;
    for i in 0..d {
        for j in 0..d {
            let mut acc = 0i128;
            for k in 0..r {
                acc += u_int[i][k] * (e_q12[j][k] as i128);
            }
            let diff = acc - (metric.sigma_1_q16[i][j] as i128) * 256i128;
            if diff.abs() > tol_supp {
                return Err(format!(
                    "supported-subspace factorization residual failed at ({i},{j}): |{diff}| > {tol_supp}"
                ));
            }
            let lo = (diff + tol_supp) as u64;
            let hi = (2 * tol_supp - (diff + tol_supp)) as u64;
            w1[lay.supp_lo_slots[i][j]] = BaseF::from_u64(lo);
            w1[lay.supp_hi_slots[i][j]] = BaseF::from_u64(hi);
        }
    }

    fill_bit_ranges(&sys.bit_ranges, &mut w1)?;

    let qm_hex = metric.blake3_hex();
    let proof_bytes = prove_generic_whir_logup(
        &sys,
        &w1,
        PHASE_A_TRANSCRIPT_TAG,
        &qm_hex,
        security_bits,
        pow_bits,
    )?;

    Ok(PhaseACalibrationWhirReceipt {
        schema_version: PHASE_A_RECEIPT_SCHEMA.to_string(),
        zero_knowledge: false,
        security_bits,
        pow_bits,
        metric: metric.clone(),
        qualified_metric_blake3: qm_hex,
        r1cs_gates: sys.gates.len(),
        logup_lookups: sys.logup_entries.len(),
        w1_active_vars: sys.num_w1_vars,
        w1_padded_len: sys.w1_len,
        proof_bytes_len: proof_bytes.len(),
        proof_bytes_hex: hex::encode(&proof_bytes),
        prove_elapsed_us: t0.elapsed().as_micros(),
    })
}

/// Independent witness-free checker for Phase A calibration provenance proof.
/// NEVER receives `(G, G_inv, E, Lambda)`!
pub fn verify_calibration_provenance_whir_independent(
    cal_states_q12: &[Vec<i64>],
    receipt: &PhaseACalibrationWhirReceipt,
) -> WhirProvenanceCheckReport {
    verify_calibration_provenance_whir_with_gate(cal_states_q12, receipt, true)
}

pub fn verify_calibration_provenance_whir_with_gate(
    cal_states_q12: &[Vec<i64>],
    receipt: &PhaseACalibrationWhirReceipt,
    enforce_provenance_gate: bool,
) -> WhirProvenanceCheckReport {
    let t0 = Instant::now();
    let mut reasons = Vec::new();
    let mut crypto_ok = true;
    let mut prov_ok = true;

    if receipt.schema_version != PHASE_A_RECEIPT_SCHEMA {
        crypto_ok = false;
        reasons.push("invalid Phase A schema_version".to_string());
    }
    if receipt.zero_knowledge {
        crypto_ok = false;
        reasons.push("false zero_knowledge=true claim rejected fail-closed".to_string());
    }
    if receipt.metric.blake3_hex() != receipt.qualified_metric_blake3 {
        crypto_ok = false;
        reasons.push("qualified_metric_blake3 mismatch".to_string());
    }
    if blake3_domain_hex(DOMAIN_CAL_STATES, &cal_states_q12)
        != receipt.metric.calibration_states_q12_blake3
    {
        crypto_ok = false;
        prov_ok = false;
        reasons.push("calibration_states_q12 BLAKE3 digest mismatch".to_string());
    }

    let raw_bytes = match hex::decode(&receipt.proof_bytes_hex) {
        Ok(b) => {
            if b.len() != receipt.proof_bytes_len {
                crypto_ok = false;
                reasons.push("proof_bytes_len header mismatch".to_string());
            }
            b
        }
        Err(e) => {
            crypto_ok = false;
            reasons.push(format!("malformed proof hex: {e}"));
            Vec::new()
        }
    };

    if receipt.metric.supp_recon_tol_q24 > (1u64 << 18)
        || receipt.metric.transport_tol_q28 > (1u64 << 20)
    {
        crypto_ok = false;
        reasons.push("tolerance bound exceeds anti-trivially-permissive ceiling".to_string());
    }
    if crypto_ok {
        match compile_phase_a_system(&receipt.metric, cal_states_q12, enforce_provenance_gate) {
            Ok((sys, _)) => {
                if let Err(e) = verify_generic_whir_logup(
                    &sys,
                    &raw_bytes,
                    PHASE_A_TRANSCRIPT_TAG,
                    &receipt.qualified_metric_blake3,
                    receipt.security_bits,
                    receipt.pow_bits,
                ) {
                    crypto_ok = false;
                    reasons.extend(e);
                }
            }
            Err(e) => {
                crypto_ok = false;
                reasons.push(e);
            }
        }
    }

    // Layer-2 provenance policy check ALWAYS runs even if gate was ablated at Layer 1!
    let mut policy_verdict = ProvenanceVerdict::ACCEPT_CERTIFIED_INTRINSIC;
    if let Err((v, msg)) = check_provenance_policy(&receipt.metric.provenance) {
        prov_ok = false;
        policy_verdict = v;
        reasons.push(msg);
    }

    let verdict = if !crypto_ok {
        ProvenanceVerdict::REJECT_CRYPTO_PROOF_INVALID
    } else if !prov_ok {
        policy_verdict
    } else {
        ProvenanceVerdict::ACCEPT_CERTIFIED_INTRINSIC
    };

    WhirProvenanceCheckReport {
        verdict,
        pillars: FourPillarAssessment {
            verification_regime: "REGIME_3_WHIR_PHASE_A_CALIBRATION".to_string(),
            proof_valid: Some(crypto_ok),
            proof_trust_note: "p3-whir (100-bit JohnsonBound, zero_knowledge=false) verifies sample covariance, quotient PSD factor, and contravariant transport without witness".to_string(),
            numerically_valid: crypto_ok && prov_ok,
            provenance_bound: crypto_ok && prov_ok,
            behavioral_relevance_status: BEHAVIORAL_RELEVANCE_DISCLOSURE.to_string(),
            behavioral_relevance_note: "Proof certifies calibration derivation & gauge transport only, NOT external behavioral correctness".to_string(),
        },
        proof_bytes_len: raw_bytes.len(),
        verify_elapsed_us: t0.elapsed().as_micros(),
        reasons,
    }
}

// ── PHASE B: Amortized Downstream Query Proof (Reuses QualifiedMetricArtifact!) ─

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhaseBQueryWhirReceipt {
    pub schema_version: String,
    pub zero_knowledge: bool,
    pub security_bits: usize,
    pub pow_bits: usize,
    pub query: AmortizedQueryStatement,
    pub query_blake3: String,
    pub lam_out_top_q16: u64,
    pub op_tol_q24: u64,
    pub schur_tol_q28: u64,
    pub out_tol_q28: u64,
    pub r1cs_gates: usize,
    pub logup_lookups: usize,
    pub w1_active_vars: usize,
    pub w1_padded_len: usize,
    pub proof_bytes_hex: String,
    pub proof_bytes_len: usize,
    pub prove_elapsed_us: u128,
}

struct PhaseBLayout {
    one: usize,
    tag_mode: usize,
    tag_est: usize,
    tag_rank: usize,
    tag_dim: usize,
    g_slots: Vec<Vec<usize>>,
    g_inv_slots: Vec<Vec<usize>>,
    gg_prods: Vec<(usize, usize, usize)>,
    z_slots: Vec<Vec<usize>>,
    z_rem_slots: Vec<Vec<usize>>,
    zg_prods: Vec<(usize, usize, usize)>,
    tr_lo_slots: Vec<Vec<usize>>,
    tr_hi_slots: Vec<Vec<usize>>,
    c_tr_lo: Vec<usize>,
    c_tr_hi: Vec<usize>,
    o_tr_lo: Vec<Vec<usize>>,
    o_tr_hi: Vec<Vec<usize>>,
    // G5 + G6 Schur dark-fiber & output-space invariance
    vis_var_slot: usize,
    vis_inv_slot: usize,
    vis_inv_rem: usize,
    sdark1_slots: Vec<Vec<usize>>,
    sdark_rem: Vec<Vec<usize>>,
    v_out_slots: Vec<usize>,
    lam_top_slot: usize,
    v_norm_prods: Vec<usize>,
    v_norm_lo: usize,
    v_norm_hi: usize,
    sout_v_slots: Vec<usize>,
    eig_lo: Vec<usize>,
    eig_hi: Vec<usize>,
    // G7 tri-state uncertainty gate
    verdict_slot: usize,
    is_acc_slot: usize,
    sqrt_lo_slot: usize,
    sqrt_slack_slot: usize,
    slack_leak: usize,
    slack_obs: usize,
    slack_mar: usize,
    slack_cond: Option<usize>,
}

fn compile_phase_b_system(
    metric: &QualifiedMetricArtifact,
    query: &AmortizedQueryStatement,
    lam_out_top_q16: u64,
    op_tol_q24: u64,
    schur_tol_q28: u64,
    out_tol_q28: u64,
    s_out_1_q16: &[Vec<i64>],
) -> Result<(GenericSystem, PhaseBLayout), String> {
    let d = metric.state_dim;
    let m_out = query.out_dim;
    if query.state_dim != d || query.c_vis_1_q12.len() != d || query.o_del_1_q12.len() != m_out {
        return Err("Phase B dimension mismatch".to_string());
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

    // Bind public metadata tuple via Haböck LogUp
    let tag_mode = alloc();
    let tag_est = alloc();
    let tag_rank = alloc();
    let tag_dim = alloc();
    let pub_meta = vec![vec![
        BaseF::from_u64(query.mode.to_id() as u64),
        BaseF::from_u64(metric.provenance.estimator.to_id() as u64),
        BaseF::from_u64(metric.supported_rank as u64),
        BaseF::from_u64(d as u64),
    ]];
    let logup_entries = vec![LogUpEntry {
        table_id: 0,
        wire_slots: vec![tag_mode, tag_est, tag_rank, tag_dim],
    }];

    // 1. Gauge G * G_inv = I_d and contravariant metric transport G * Sigma_1 * G^T ≈ Sigma_2
    let g_slots: Vec<Vec<usize>> = (0..d).map(|_| (0..d).map(|_| alloc()).collect()).collect();
    let g_inv_slots: Vec<Vec<usize>> = (0..d).map(|_| (0..d).map(|_| alloc()).collect()).collect();
    let mut gg_prods = Vec::with_capacity(d * d * d);
    let s12_f = BaseF::from_u64(Q12_SCALE as u64);
    let half12_f = BaseF::from_u64((Q12_SCALE / 2) as u64);
    let s12_sq_f = BaseF::from_u64((Q12_SCALE * Q12_SCALE) as u64);
    for i in 0..d {
        for j in 0..d {
            let mut sum = Vec::with_capacity(d);
            for k in 0..d {
                let p = alloc();
                gates.push(SparseGate {
                    a: vec![(g_slots[i][k], BaseF::ONE)],
                    b: vec![(g_inv_slots[k][j], BaseF::ONE)],
                    c: vec![(p, BaseF::ONE)],
                });
                gg_prods.push((g_slots[i][k], g_inv_slots[k][j], p));
                sum.push((p, BaseF::ONE));
            }
            gates.push(SparseGate {
                a: vec![(one, BaseF::ONE)],
                b: sum,
                c: if i == j { vec![(one, s12_sq_f)] } else { vec![] },
            });
        }
    }

    let z_slots: Vec<Vec<usize>> = (0..d).map(|_| (0..d).map(|_| alloc()).collect()).collect();
    let z_rem_slots: Vec<Vec<usize>> = (0..d).map(|_| (0..d).map(|_| alloc()).collect()).collect();
    for i in 0..d {
        for j in 0..d {
            let mut lin = Vec::with_capacity(d + 2);
            lin.push((z_slots[i][j], s12_f));
            for k in 0..d {
                let sv = i64_to_f(metric.sigma_1_q16[k][j]);
                if sv != BaseF::ZERO {
                    lin.push((g_slots[i][k], BaseF::ZERO - sv));
                }
            }
            lin.push((one, half12_f));
            gates.push(SparseGate {
                a: vec![(one, BaseF::ONE)],
                b: lin,
                c: vec![(z_rem_slots[i][j], BaseF::ONE)],
            });
            add_bit_range(&mut alloc, one, &mut gates, &mut bit_ranges, z_rem_slots[i][j], 12);
        }
    }

    let tol_tr = metric.transport_tol_q28;
    let tol_tr_bits = bit_width(tol_tr.saturating_mul(2)).min(32);
    let mut zg_prods = Vec::with_capacity(d * d * d);
    let tr_lo_slots: Vec<Vec<usize>> = (0..d).map(|_| (0..d).map(|_| alloc()).collect()).collect();
    let tr_hi_slots: Vec<Vec<usize>> = (0..d).map(|_| (0..d).map(|_| alloc()).collect()).collect();
    for i in 0..d {
        for j in 0..d {
            let mut lin = Vec::with_capacity(d + 1);
            for k in 0..d {
                let p = alloc();
                gates.push(SparseGate {
                    a: vec![(z_slots[i][k], BaseF::ONE)],
                    b: vec![(g_slots[j][k], BaseF::ONE)],
                    c: vec![(p, BaseF::ONE)],
                });
                zg_prods.push((z_slots[i][k], g_slots[j][k], p));
                lin.push((p, BaseF::ONE));
            }
            let target = i128_to_f((metric.sigma_2_q16[i][j] as i128) * (Q12_SCALE as i128));
            lin.push((one, BaseF::from_u64(tol_tr) - target));
            gates.push(SparseGate {
                a: vec![(one, BaseF::ONE)],
                b: lin,
                c: vec![(tr_lo_slots[i][j], BaseF::ONE)],
            });
            gates.push(SparseGate {
                a: vec![(one, BaseF::ONE)],
                b: vec![(tr_lo_slots[i][j], BaseF::ONE), (tr_hi_slots[i][j], BaseF::ONE)],
                c: vec![(one, BaseF::from_u64(2 * tol_tr))],
            });
            add_bit_range(&mut alloc, one, &mut gates, &mut bit_ranges, tr_lo_slots[i][j], tol_tr_bits);
            add_bit_range(&mut alloc, one, &mut gates, &mut bit_ranges, tr_hi_slots[i][j], tol_tr_bits);
        }
    }

    // 2. Covariant readout & operator transport: |C_2 * G - C_1 * 2^12| <= op_tol_q24, |O_2 * G - O_1 * 2^12| <= op_tol_q24
    let op_tol: u64 = op_tol_q24;
    let op_tol_bits = bit_width(op_tol.saturating_mul(2)).min(32);
    let c_tr_lo: Vec<usize> = (0..d).map(|_| alloc()).collect();
    let c_tr_hi: Vec<usize> = (0..d).map(|_| alloc()).collect();
    for j in 0..d {
        let mut lin = Vec::with_capacity(d + 1);
        for k in 0..d {
            let ck = i64_to_f(query.c_vis_2_q12[k]);
            if ck != BaseF::ZERO {
                lin.push((g_slots[k][j], ck));
            }
        }
        let target = i128_to_f((query.c_vis_1_q12[j] as i128) * (Q12_SCALE as i128));
        lin.push((one, BaseF::from_u64(op_tol) - target));
        gates.push(SparseGate {
            a: vec![(one, BaseF::ONE)],
            b: lin,
            c: vec![(c_tr_lo[j], BaseF::ONE)],
        });
        gates.push(SparseGate {
            a: vec![(one, BaseF::ONE)],
            b: vec![(c_tr_lo[j], BaseF::ONE), (c_tr_hi[j], BaseF::ONE)],
            c: vec![(one, BaseF::from_u64(2 * op_tol))],
        });
        add_bit_range(&mut alloc, one, &mut gates, &mut bit_ranges, c_tr_lo[j], op_tol_bits);
        add_bit_range(&mut alloc, one, &mut gates, &mut bit_ranges, c_tr_hi[j], op_tol_bits);
    }

    let o_tr_lo: Vec<Vec<usize>> = (0..m_out).map(|_| (0..d).map(|_| alloc()).collect()).collect();
    let o_tr_hi: Vec<Vec<usize>> = (0..m_out).map(|_| (0..d).map(|_| alloc()).collect()).collect();
    for r_idx in 0..m_out {
        for j in 0..d {
            let mut lin = Vec::with_capacity(d + 1);
            for k in 0..d {
                let ok = i64_to_f(query.o_del_2_q12[r_idx][k]);
                if ok != BaseF::ZERO {
                    lin.push((g_slots[k][j], ok));
                }
            }
            let target = i128_to_f((query.o_del_1_q12[r_idx][j] as i128) * (Q12_SCALE as i128));
            lin.push((one, BaseF::from_u64(op_tol) - target));
            gates.push(SparseGate {
                a: vec![(one, BaseF::ONE)],
                b: lin,
                c: vec![(o_tr_lo[r_idx][j], BaseF::ONE)],
            });
            gates.push(SparseGate {
                a: vec![(one, BaseF::ONE)],
                b: vec![(o_tr_lo[r_idx][j], BaseF::ONE), (o_tr_hi[r_idx][j], BaseF::ONE)],
                c: vec![(one, BaseF::from_u64(2 * op_tol))],
            });
            add_bit_range(&mut alloc, one, &mut gates, &mut bit_ranges, o_tr_lo[r_idx][j], op_tol_bits);
            add_bit_range(&mut alloc, one, &mut gates, &mut bit_ranges, o_tr_hi[r_idx][j], op_tol_bits);
        }
    }

    // 3. G5 Schur-complement dark-fiber covariance: V = C_1 Sigma_1 C_1^T > 0, V * V_inv ≈ 2^32,
    //    and S_dark = Sigma_1 - (Sigma_1 C_1^T)(Sigma_1 C_1^T)^T / V
    let mut sc_q16 = vec![0i128; d];
    for i in 0..d {
        let mut acc = 0i128;
        for j in 0..d {
            acc += (metric.sigma_supp_1_q16[i][j] as i128) * (query.c_vis_1_q12[j] as i128);
        }
        sc_q16[i] = acc / (Q12_SCALE as i128);
    }
    let mut vis_var_acc = 0i128;
    for i in 0..d {
        vis_var_acc += (query.c_vis_1_q12[i] as i128) * sc_q16[i];
    }
    let vis_var_pub = (vis_var_acc / (Q12_SCALE as i128)).max(1) as u64;

    let vis_var_slot = alloc();
    let vis_inv_slot = alloc();
    let vis_inv_rem = alloc();
    gates.push(SparseGate {
        a: vec![(one, BaseF::ONE)],
        b: vec![(vis_var_slot, BaseF::ONE)],
        c: vec![(one, BaseF::from_u64(vis_var_pub))],
    });
    // vis_var * vis_inv + vis_inv_rem = 2^32 (rem in [0, vis_var_pub))
    gates.push(SparseGate {
        a: vec![(vis_var_slot, BaseF::ONE)],
        b: vec![(vis_inv_slot, BaseF::ONE)],
        c: vec![
            (one, BaseF::from_u64(1u64 << 32)),
            (vis_inv_rem, BaseF::ZERO - BaseF::ONE),
        ],
    });
    add_bit_range(&mut alloc, one, &mut gates, &mut bit_ranges, vis_inv_slot, 33);
    add_bit_range(&mut alloc, one, &mut gates, &mut bit_ranges, vis_inv_rem, 30);

    let sdark1_slots: Vec<Vec<usize>> = (0..d).map(|_| (0..d).map(|_| alloc()).collect()).collect();
    let sdark_rem: Vec<Vec<usize>> = (0..d).map(|_| (0..d).map(|_| alloc()).collect()).collect();
    let schur_bits = bit_width(schur_tol_q28.saturating_mul(2)).min(32);
    for i in 0..d {
        for j in 0..d {
            // vis_var * S_dark[i][j] - (vis_var * Sigma_supp[i][j] - sc[i]*sc[j]) + tol = rem in [0, 2*tol]
            let cleared_rhs = (vis_var_pub as i128) * (metric.sigma_supp_1_q16[i][j] as i128)
                - sc_q16[i] * sc_q16[j];
            gates.push(SparseGate {
                a: vec![(one, BaseF::ONE)],
                b: vec![
                    (sdark1_slots[i][j], BaseF::from_u64(vis_var_pub)),
                    (one, BaseF::from_u64(schur_tol_q28) - i128_to_f(cleared_rhs)),
                ],
                c: vec![(sdark_rem[i][j], BaseF::ONE)],
            });
            add_bit_range(&mut alloc, one, &mut gates, &mut bit_ranges, sdark_rem[i][j], schur_bits);
        }
    }

    // 4. G6 Certified top eigenvalue (v_out, lam_out_top) of S_out_1 = O_1 S_dark_1 O_1^T
    let v_out_slots: Vec<usize> = (0..m_out).map(|_| alloc()).collect();
    let lam_top_slot = alloc();
    gates.push(SparseGate {
        a: vec![(one, BaseF::ONE)],
        b: vec![(lam_top_slot, BaseF::ONE)],
        c: vec![(one, BaseF::from_u64(lam_out_top_q16))],
    });
    let mut v_norm_prods = Vec::with_capacity(m_out);
    let mut norm_lin = Vec::with_capacity(m_out + 1);
    for i in 0..m_out {
        let p = alloc();
        gates.push(SparseGate {
            a: vec![(v_out_slots[i], BaseF::ONE)],
            b: vec![(v_out_slots[i], BaseF::ONE)],
            c: vec![(p, BaseF::ONE)],
        });
        v_norm_prods.push(p);
        norm_lin.push((p, BaseF::ONE));
    }
    let norm_tol: u64 = 1u64 << 20; // ~2.4e-4 in Q32
    let norm_bits = bit_width(norm_tol * 2);
    let v_norm_lo = alloc();
    let v_norm_hi = alloc();
    norm_lin.push((one, BaseF::from_u64(norm_tol) - BaseF::from_u64(1u64 << 32)));
    gates.push(SparseGate {
        a: vec![(one, BaseF::ONE)],
        b: norm_lin,
        c: vec![(v_norm_lo, BaseF::ONE)],
    });
    gates.push(SparseGate {
        a: vec![(one, BaseF::ONE)],
        b: vec![(v_norm_lo, BaseF::ONE), (v_norm_hi, BaseF::ONE)],
        c: vec![(one, BaseF::from_u64(2 * norm_tol))],
    });
    add_bit_range(&mut alloc, one, &mut gates, &mut bit_ranges, v_norm_lo, norm_bits);
    add_bit_range(&mut alloc, one, &mut gates, &mut bit_ranges, v_norm_hi, norm_bits);

    let eig_bits = bit_width(out_tol_q28.saturating_mul(2)).min(32);
    let mut sout_v_slots = Vec::with_capacity(m_out);
    let mut eig_lo = Vec::with_capacity(m_out);
    let mut eig_hi = Vec::with_capacity(m_out);
    for i in 0..m_out {
        let lv = alloc();
        let lo = alloc();
        let hi = alloc();
        sout_v_slots.push(lv);
        eig_lo.push(lo);
        eig_hi.push(hi);
        // lv = lam_top * v_out[i]
        gates.push(SparseGate {
            a: vec![(lam_top_slot, BaseF::ONE)],
            b: vec![(v_out_slots[i], BaseF::ONE)],
            c: vec![(lv, BaseF::ONE)],
        });
        // sum_j S_out_1[i][j] * v_out[j] - lv + out_tol = lo
        let mut lin = Vec::with_capacity(m_out + 2);
        for j in 0..m_out {
            let sv = i64_to_f(s_out_1_q16[i][j]);
            if sv != BaseF::ZERO {
                lin.push((v_out_slots[j], sv));
            }
        }
        lin.push((lv, BaseF::ZERO - BaseF::ONE));
        lin.push((one, BaseF::from_u64(out_tol_q28)));
        gates.push(SparseGate {
            a: vec![(one, BaseF::ONE)],
            b: lin,
            c: vec![(lo, BaseF::ONE)],
        });
        gates.push(SparseGate {
            a: vec![(one, BaseF::ONE)],
            b: vec![(lo, BaseF::ONE), (hi, BaseF::ONE)],
            c: vec![(one, BaseF::from_u64(2 * out_tol_q28))],
        });
        add_bit_range(&mut alloc, one, &mut gates, &mut bit_ranges, lo, eig_bits);
        add_bit_range(&mut alloc, one, &mut gates, &mut bit_ranges, hi, eig_bits);
    }

    // 5. G7 Tri-state uncertainty & non-coercion gate: claimed_verdict_enum in {1=ACCEPT, 2=UNKNOWN}
    let verdict_slot = alloc();
    let is_acc_slot = alloc();
    gates.push(SparseGate {
        a: vec![(one, BaseF::ONE)],
        b: vec![(verdict_slot, BaseF::ONE)],
        c: vec![(one, BaseF::from_u64(query.claimed_verdict_enum as u64))],
    });
    // (v - 1)(v - 2) = 0
    gates.push(SparseGate {
        a: vec![(verdict_slot, BaseF::ONE), (one, BaseF::ZERO - BaseF::ONE)],
        b: vec![(verdict_slot, BaseF::ONE), (one, BaseF::ZERO - BaseF::from_u64(2))],
        c: vec![],
    });
    // is_acc = 2 - v
    gates.push(SparseGate {
        a: vec![(one, BaseF::ONE)],
        b: vec![(is_acc_slot, BaseF::ONE), (verdict_slot, BaseF::ONE)],
        c: vec![(one, BaseF::from_u64(2))],
    });

    let u = &query.uncertainty;
    let deduct = u.cal_ci_radius_q16.saturating_add(u.reg_bias_q16);
    let sqrt_lo_slot = alloc();
    let sqrt_slack_slot = alloc();
    // Sound lower bound: is_acc * (lam_top - deduct) * 2^16 = sqrt_lo^2 + sqrt_slack
    // Simplify via: sqrt_lo^2 + sqrt_slack = lam_lo_eff * 2^16 where lam_lo_eff = lam_top.saturating_sub(deduct)
    // Wait: if lam_top < deduct, is_acc == 1 MUST fail! So bind:
    // is_acc * ((lam_top - deduct) * 2^16 - sqrt_lo^2) = sqrt_slack >= 0?
    // Even cleaner: enforce sqrt_lo^2 + sqrt_slack = lam_lo_target, where if lam_top < deduct then
    // is_acc * (lam_top - deduct) fails a direct 30-bit non-negativity gate!
    let lam_lo_diff_s = alloc();
    gates.push(SparseGate {
        a: vec![(is_acc_slot, BaseF::ONE)],
        b: vec![
            (lam_top_slot, BaseF::ONE),
            (one, BaseF::ZERO - BaseF::from_u64(deduct)),
        ],
        c: vec![(lam_lo_diff_s, BaseF::ONE)],
    });
    add_bit_range(&mut alloc, one, &mut gates, &mut bit_ranges, lam_lo_diff_s, 30);

    // sqrt_lo^2 + sqrt_slack = lam_lo_diff_s * 2^16
    gates.push(SparseGate {
        a: vec![(sqrt_lo_slot, BaseF::ONE)],
        b: vec![(sqrt_lo_slot, BaseF::ONE)],
        c: vec![
            (lam_lo_diff_s, BaseF::from_u64(Q16_SCALE as u64)),
            (sqrt_slack_slot, BaseF::ZERO - BaseF::ONE),
        ],
    });
    add_bit_range(&mut alloc, one, &mut gates, &mut bit_ranges, sqrt_lo_slot, 30);
    add_bit_range(&mut alloc, one, &mut gates, &mut bit_ranges, sqrt_slack_slot, 31);

    // Leakage gate: is_acc * (leakage_tol - unsupported_leakage) = slack_leak >= 0
    let slack_leak = alloc();
    gates.push(SparseGate {
        a: vec![(is_acc_slot, BaseF::ONE)],
        b: vec![(
            one,
            BaseF::from_u64(u.leakage_tol_q16) - BaseF::from_u64(u.unsupported_leakage_q16),
        )],
        c: vec![(slack_leak, BaseF::ONE)],
    });
    add_bit_range(&mut alloc, one, &mut gates, &mut bit_ranges, slack_leak, 30);

    // Observability threshold gate: is_acc * (sqrt_lo - nl_rem - obs_thr - 1) = slack_obs >= 0
    let slack_obs = alloc();
    let obs_ded = BaseF::from_u64(
        u.nonlinear_rem_over_rho_q16
            .saturating_add(u.obs_threshold_q16)
            .saturating_add(1),
    );
    gates.push(SparseGate {
        a: vec![(is_acc_slot, BaseF::ONE)],
        b: vec![(sqrt_lo_slot, BaseF::ONE), (one, BaseF::ZERO - obs_ded)],
        c: vec![(slack_obs, BaseF::ONE)],
    });
    add_bit_range(&mut alloc, one, &mut gates, &mut bit_ranges, slack_obs, 30);

    // Margin clearance gate: is_acc * (decision_margin - readout_err_total - 1) = slack_mar >= 0
    let slack_mar = alloc();
    let mar_diff = BaseF::from_u64(u.decision_margin_q16)
        - BaseF::from_u64(u.readout_err_total_q16.saturating_add(1));
    gates.push(SparseGate {
        a: vec![(is_acc_slot, BaseF::ONE)],
        b: vec![(one, mar_diff)],
        c: vec![(slack_mar, BaseF::ONE)],
    });
    add_bit_range(&mut alloc, one, &mut gates, &mut bit_ranges, slack_mar, 30);

    // Strict full-space conditioning & rank gate (active ONLY in StrictCalibratedFull mode!)
    let mut slack_cond = None;
    if query.mode == QualificationMode::StrictCalibratedFull {
        // is_acc * (state_dim - supported_rank) == 0
        gates.push(SparseGate {
            a: vec![(is_acc_slot, BaseF::ONE)],
            b: vec![(one, BaseF::from_u64((d - metric.supported_rank) as u64))],
            c: vec![],
        });
        let sc = alloc();
        slack_cond = Some(sc);
        gates.push(SparseGate {
            a: vec![(is_acc_slot, BaseF::ONE)],
            b: vec![(
                one,
                BaseF::from_u64(u.cond_strict_max_q16) - BaseF::from_u64(metric.cond_full_q16),
            )],
            c: vec![(sc, BaseF::ONE)],
        });
        add_bit_range(&mut alloc, one, &mut gates, &mut bit_ranges, sc, 30);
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
        public_tables: vec![pub_meta],
        w2_len,
        w2_log2,
        bit_ranges,
    };
    let lay = PhaseBLayout {
        one,
        tag_mode,
        tag_est,
        tag_rank,
        tag_dim,
        g_slots,
        g_inv_slots,
        gg_prods,
        z_slots,
        z_rem_slots,
        zg_prods,
        tr_lo_slots,
        tr_hi_slots,
        c_tr_lo,
        c_tr_hi,
        o_tr_lo,
        o_tr_hi,
        vis_var_slot,
        vis_inv_slot,
        vis_inv_rem,
        sdark1_slots,
        sdark_rem,
        v_out_slots,
        lam_top_slot,
        v_norm_prods,
        v_norm_lo,
        v_norm_hi,
        sout_v_slots,
        eig_lo,
        eig_hi,
        verdict_slot,
        is_acc_slot,
        sqrt_lo_slot,
        sqrt_slack_slot,
        slack_leak,
        slack_obs,
        slack_mar,
        slack_cond,
    };
    Ok((sys, lay))
}

fn derive_public_s_out_1_q16(
    metric: &QualifiedMetricArtifact,
    query: &AmortizedQueryStatement,
) -> Result<(Vec<Vec<i64>>, Vec<Vec<i64>>, u64, Vec<i64>), String> {
    let s1 = dequantize_mat_q16(&metric.sigma_supp_1_q16);
    let c1: Vec<f64> = query
        .c_vis_1_q12
        .iter()
        .map(|&v| v as f64 / Q12_SCALE as f64)
        .collect();
    let o1 = dequantize_mat_q12(&query.o_del_1_q12);
    let schur = compute_schur_dark_covariance(&s1, &c1);
    if schur.degenerate_visible {
        return Err("degenerate visible covariance C Sigma C^T <= 0".to_string());
    }
    let s_dark_q16: Vec<Vec<i64>> = schur
        .sigma_dark
        .iter()
        .map(|row| row.iter().map(|&v| q16_round(v)).collect())
        .collect();
    let s_out = symmetrize(&mat_mul(&o1, &mat_mul(&schur.sigma_dark, &mat_t(&o1))));
    let s_out_q16: Vec<Vec<i64>> = s_out
        .iter()
        .map(|row| row.iter().map(|&v| q16_round(v)).collect())
        .collect();
    let (eigs, vecs) = symmetric_jacobi_eigh(&s_out);
    let lam_top = eigs.first().copied().unwrap_or(0.0).max(0.0);
    let lam_top_q16 = (lam_top * Q16_SCALE as f64).floor().max(0.0) as u64;
    let v_out_q16: Vec<i64> = (0..s_out.len()).map(|i| q16_round(vecs[i][0])).collect();
    Ok((s_dark_q16, s_out_q16, lam_top_q16, v_out_q16))
}

/// Prove Phase B amortized query against an ALREADY-QUALIFIED metric (reuses `qualified_metric_blake3`!).
pub fn prove_amortized_query_whir(
    metric: &QualifiedMetricArtifact,
    query: &AmortizedQueryStatement,
    g_q12: &[Vec<i64>],
    g_inv_q12: &[Vec<i64>],
    security_bits: usize,
    pow_bits: usize,
) -> Result<PhaseBQueryWhirReceipt, String> {
    let t0 = Instant::now();
    if query.qualified_metric_blake3 != metric.blake3_hex() {
        return Err("query qualified_metric_blake3 does not match metric artifact".to_string());
    }
    let (s_dark_q16, s_out_1_q16, lam_out_top_q16, v_out_q16) =
        derive_public_s_out_1_q16(metric, query)?;
    let d = metric.state_dim;
    let m_out = query.out_dim;

    // Tight tolerances for Schur and output eigenpair in Q28/Q32
    let mut sc_q16 = vec![0i128; d];
    for i in 0..d {
        let mut acc = 0i128;
        for j in 0..d {
            acc += (metric.sigma_supp_1_q16[i][j] as i128) * (query.c_vis_1_q12[j] as i128);
        }
        sc_q16[i] = acc / (Q12_SCALE as i128);
    }
    let mut vis_var_acc = 0i128;
    for i in 0..d {
        vis_var_acc += (query.c_vis_1_q12[i] as i128) * sc_q16[i];
    }
    let vis_var_pub = (vis_var_acc / (Q12_SCALE as i128)).max(1) as u64;
    let mut max_schur_err = 0u64;
    for i in 0..d {
        for j in 0..d {
            let lhs = (vis_var_pub as i128) * (s_dark_q16[i][j] as i128);
            let rhs = (vis_var_pub as i128) * (metric.sigma_supp_1_q16[i][j] as i128)
                - sc_q16[i] * sc_q16[j];
            let err = (lhs - rhs).unsigned_abs() as u64;
            if err > max_schur_err {
                max_schur_err = err;
            }
        }
    }
    let schur_tol_q28 = (max_schur_err + 1024).max(16384);

    let mut max_out_err = 0u64;
    for i in 0..m_out {
        let mut acc = 0i128;
        for j in 0..m_out {
            acc += (s_out_1_q16[i][j] as i128) * (v_out_q16[j] as i128);
        }
        let lv = (lam_out_top_q16 as i128) * (v_out_q16[i] as i128);
        let err = (acc - lv).unsigned_abs() as u64;
        if err > max_out_err {
            max_out_err = err;
        }
    }
    let out_tol_q28 = (max_out_err + 1024).max(65536);

    let s12 = Q12_SCALE as i128;
    let mut max_op_err = 0u64;
    for j in 0..d {
        let mut acc = 0i128;
        for k in 0..d {
            acc += (query.c_vis_2_q12[k] as i128) * (g_q12[k][j] as i128);
        }
        let err = (acc - (query.c_vis_1_q12[j] as i128) * s12).unsigned_abs() as u64;
        if err > max_op_err {
            max_op_err = err;
        }
    }
    for r_idx in 0..m_out {
        for j in 0..d {
            let mut acc = 0i128;
            for k in 0..d {
                acc += (query.o_del_2_q12[r_idx][k] as i128) * (g_q12[k][j] as i128);
            }
            let err = (acc - (query.o_del_1_q12[r_idx][j] as i128) * s12).unsigned_abs() as u64;
            if err > max_op_err {
                max_op_err = err;
            }
        }
    }
    let op_tol_q24 = (max_op_err + 512).max(16384);

    let (sys, lay) = compile_phase_b_system(
        metric,
        query,
        lam_out_top_q16,
        op_tol_q24,
        schur_tol_q28,
        out_tol_q28,
        &s_out_1_q16,
    )?;

    let mut w1 = vec![BaseF::ZERO; sys.w1_len];
    w1[lay.one] = BaseF::ONE;
    w1[lay.tag_mode] = BaseF::from_u64(query.mode.to_id() as u64);
    w1[lay.tag_est] = BaseF::from_u64(metric.provenance.estimator.to_id() as u64);
    w1[lay.tag_rank] = BaseF::from_u64(metric.supported_rank as u64);
    w1[lay.tag_dim] = BaseF::from_u64(d as u64);

    for i in 0..d {
        for j in 0..d {
            w1[lay.g_slots[i][j]] = i64_to_f(g_q12[i][j]);
            w1[lay.g_inv_slots[i][j]] = i64_to_f(g_inv_q12[i][j]);
        }
    }
    for &(a_s, b_s, p_s) in &lay.gg_prods {
        w1[p_s] = w1[a_s] * w1[b_s];
    }

    let s12 = Q12_SCALE as i128;
    let half12 = s12 / 2;
    let mut z_int = vec![vec![0i128; d]; d];
    for i in 0..d {
        for j in 0..d {
            let mut acc = 0i128;
            for k in 0..d {
                acc += (g_q12[i][k] as i128) * (metric.sigma_1_q16[k][j] as i128);
            }
            let z = (acc + half12 - 1).div_euclid(s12);
            let rem = z * s12 - acc + half12;
            z_int[i][j] = z;
            w1[lay.z_slots[i][j]] = i128_to_f(z);
            w1[lay.z_rem_slots[i][j]] = BaseF::from_u64(rem as u64);
        }
    }
    for &(a_s, b_s, p_s) in &lay.zg_prods {
        w1[p_s] = w1[a_s] * w1[b_s];
    }
    let tol_tr = metric.transport_tol_q28 as i128;
    for i in 0..d {
        for j in 0..d {
            let mut acc = 0i128;
            for k in 0..d {
                acc += z_int[i][k] * (g_q12[j][k] as i128);
            }
            let diff = acc - (metric.sigma_2_q16[i][j] as i128) * s12;
            if diff.abs() > tol_tr {
                return Err(format!("Phase B metric transport failed at ({i},{j})"));
            }
            w1[lay.tr_lo_slots[i][j]] = BaseF::from_u64((diff + tol_tr) as u64);
            w1[lay.tr_hi_slots[i][j]] = BaseF::from_u64((2 * tol_tr - (diff + tol_tr)) as u64);
        }
    }

    let op_tol = op_tol_q24 as i128;
    for j in 0..d {
        let mut acc = 0i128;
        for k in 0..d {
            acc += (query.c_vis_2_q12[k] as i128) * (g_q12[k][j] as i128);
        }
        let diff = acc - (query.c_vis_1_q12[j] as i128) * s12;
        if diff.abs() > op_tol {
            return Err(format!("Phase B C_vis transport failed at {j}: |{diff}| > {op_tol}"));
        }
        w1[lay.c_tr_lo[j]] = BaseF::from_u64((diff + op_tol) as u64);
        w1[lay.c_tr_hi[j]] = BaseF::from_u64((2 * op_tol - (diff + op_tol)) as u64);
    }
    for r_idx in 0..m_out {
        for j in 0..d {
            let mut acc = 0i128;
            for k in 0..d {
                acc += (query.o_del_2_q12[r_idx][k] as i128) * (g_q12[k][j] as i128);
            }
            let diff = acc - (query.o_del_1_q12[r_idx][j] as i128) * s12;
            if diff.abs() > op_tol {
                return Err(format!("Phase B O_del transport failed at ({r_idx},{j})"));
            }
            w1[lay.o_tr_lo[r_idx][j]] = BaseF::from_u64((diff + op_tol) as u64);
            w1[lay.o_tr_hi[r_idx][j]] = BaseF::from_u64((2 * op_tol - (diff + op_tol)) as u64);
        }
    }

    // Schur slots
    w1[lay.vis_var_slot] = BaseF::from_u64(vis_var_pub);
    let vis_inv = (1u64 << 32) / vis_var_pub;
    let vis_rem = (1u64 << 32) % vis_var_pub;
    w1[lay.vis_inv_slot] = BaseF::from_u64(vis_inv);
    w1[lay.vis_inv_rem] = BaseF::from_u64(vis_rem);
    for i in 0..d {
        for j in 0..d {
            w1[lay.sdark1_slots[i][j]] = i64_to_f(s_dark_q16[i][j]);
            let cleared_rhs = (vis_var_pub as i128) * (metric.sigma_supp_1_q16[i][j] as i128)
                - sc_q16[i] * sc_q16[j];
            let rem = (vis_var_pub as i128) * (s_dark_q16[i][j] as i128) - cleared_rhs
                + (schur_tol_q28 as i128);
            w1[lay.sdark_rem[i][j]] = BaseF::from_u64(rem as u64);
        }
    }

    // Eigenpair slots
    w1[lay.lam_top_slot] = BaseF::from_u64(lam_out_top_q16);
    let mut norm_sq = 0i128;
    for i in 0..m_out {
        w1[lay.v_out_slots[i]] = i64_to_f(v_out_q16[i]);
        let sq = (v_out_q16[i] as i128) * (v_out_q16[i] as i128);
        w1[lay.v_norm_prods[i]] = i128_to_f(sq);
        norm_sq += sq;
    }
    let norm_tol = (1i128) << 20;
    let ndiff = norm_sq - (1i128 << 32);
    if ndiff.abs() > norm_tol {
        return Err(format!("v_out norm residual exceeded tolerance: {ndiff}"));
    }
    w1[lay.v_norm_lo] = BaseF::from_u64((ndiff + norm_tol) as u64);
    w1[lay.v_norm_hi] = BaseF::from_u64((2 * norm_tol - (ndiff + norm_tol)) as u64);

    let ot = out_tol_q28 as i128;
    for i in 0..m_out {
        let lv = (lam_out_top_q16 as i128) * (v_out_q16[i] as i128);
        w1[lay.sout_v_slots[i]] = i128_to_f(lv);
        let mut acc = 0i128;
        for j in 0..m_out {
            acc += (s_out_1_q16[i][j] as i128) * (v_out_q16[j] as i128);
        }
        let ediff = acc - lv;
        w1[lay.eig_lo[i]] = BaseF::from_u64((ediff + ot) as u64);
        w1[lay.eig_hi[i]] = BaseF::from_u64((2 * ot - (ediff + ot)) as u64);
    }

    // G7 tri-state uncertainty slots
    let v_u = query.claimed_verdict_enum as u64;
    if v_u != 1 && v_u != 2 {
        return Err(format!("invalid claimed_verdict_enum {v_u}"));
    }
    let is_acc = 2 - v_u;
    w1[lay.verdict_slot] = BaseF::from_u64(v_u);
    w1[lay.is_acc_slot] = BaseF::from_u64(is_acc);

    let u = &query.uncertainty;
    let deduct = u.cal_ci_radius_q16.saturating_add(u.reg_bias_q16);
    // Find lam_lo_diff_s (allocated just before sqrt_lo_slot)
    let lam_lo_diff_s = lay.sqrt_lo_slot + 2; // Wait: don't guess indices! Read directly from gates or compute!
    let _ = lam_lo_diff_s;

    // Better: compute lam_lo_diff_s directly from the gate where is_acc_slot multiplies (lam_top - deduct)!
    // Look at compile_phase_b_system: the gate immediately preceding sqrt_lo_slot*sqrt_lo_slot has c = [(lam_lo_diff_s, 1)]!
    let lam_lo_gate = sys
        .gates
        .iter()
        .find(|g| {
            g.a.len() == 1
                && g.a[0].0 == lay.is_acc_slot
                && g.b.len() == 2
                && g.b[0].0 == lay.lam_top_slot
        })
        .expect("lam_lo_diff gate exists");
    let lam_lo_diff_slot = lam_lo_gate.c[0].0;

    if is_acc == 1 {
        if lam_out_top_q16 < deduct {
            return Err("cannot forge ACCEPT: lam_out_top < cal_ci_radius + reg_bias".to_string());
        }
        let lam_lo = lam_out_top_q16 - deduct;
        w1[lam_lo_diff_slot] = BaseF::from_u64(lam_lo);
        let target_sq = (lam_lo as u128) * (Q16_SCALE as u128);
        let sq = isqrt_floor_u128(target_sq);
        let sl_sq = target_sq - sq * sq;
        w1[lay.sqrt_lo_slot] = BaseF::from_u64(sq as u64);
        w1[lay.sqrt_slack_slot] = BaseF::from_u64(sl_sq as u64);

        if u.unsupported_leakage_q16 > u.leakage_tol_q16 {
            return Err("cannot forge ACCEPT: unsupported leakage > tol".to_string());
        }
        w1[lay.slack_leak] = BaseF::from_u64(u.leakage_tol_q16 - u.unsupported_leakage_q16);

        let obs_need = u
            .nonlinear_rem_over_rho_q16
            .saturating_add(u.obs_threshold_q16);
        if (sq as u64) <= obs_need {
            return Err("cannot forge ACCEPT: sqrt_lam_lo <= rem/rho + obs_threshold".to_string());
        }
        w1[lay.slack_obs] = BaseF::from_u64(sq as u64 - obs_need - 1);

        if u.decision_margin_q16 <= u.readout_err_total_q16 {
            return Err("cannot forge ACCEPT: decision_margin <= readout_err_total".to_string());
        }
        w1[lay.slack_mar] = BaseF::from_u64(u.decision_margin_q16 - u.readout_err_total_q16 - 1);

        if let Some(sc) = lay.slack_cond {
            if metric.supported_rank < d || metric.cond_full_q16 > u.cond_strict_max_q16 {
                return Err("cannot forge ACCEPT in StrictCalibratedFull: rank-deficient or ill-conditioned".to_string());
            }
            w1[sc] = BaseF::from_u64(u.cond_strict_max_q16 - metric.cond_full_q16);
        }
    } else {
        w1[lam_lo_diff_slot] = BaseF::ZERO;
        w1[lay.sqrt_lo_slot] = BaseF::ZERO;
        w1[lay.sqrt_slack_slot] = BaseF::ZERO;
        w1[lay.slack_leak] = BaseF::ZERO;
        w1[lay.slack_obs] = BaseF::ZERO;
        w1[lay.slack_mar] = BaseF::ZERO;
        if let Some(sc) = lay.slack_cond {
            w1[sc] = BaseF::ZERO;
        }
    }

    fill_bit_ranges(&sys.bit_ranges, &mut w1)?;

    let q_hex = query.blake3_hex();
    let proof_bytes = prove_generic_whir_logup(
        &sys,
        &w1,
        PHASE_B_TRANSCRIPT_TAG,
        &q_hex,
        security_bits,
        pow_bits,
    )?;

    Ok(PhaseBQueryWhirReceipt {
        schema_version: PHASE_B_RECEIPT_SCHEMA.to_string(),
        zero_knowledge: false,
        security_bits,
        pow_bits,
        query: query.clone(),
        query_blake3: q_hex,
        lam_out_top_q16,
        op_tol_q24,
        schur_tol_q28,
        out_tol_q28,
        r1cs_gates: sys.gates.len(),
        logup_lookups: sys.logup_entries.len(),
        w1_active_vars: sys.num_w1_vars,
        w1_padded_len: sys.w1_len,
        proof_bytes_len: proof_bytes.len(),
        proof_bytes_hex: hex::encode(&proof_bytes),
        prove_elapsed_us: t0.elapsed().as_micros(),
    })
}

/// Independent witness-free checker for Phase B amortized query proof.
/// Uses ONLY the already-qualified `QualifiedMetricArtifact` and `PhaseBQueryWhirReceipt`!
/// NEVER touches `cal_states_q12`, `checkpoint`, `cal_split`, or `(G, G_inv)`!
pub fn verify_amortized_query_whir_independent(
    metric: &QualifiedMetricArtifact,
    receipt: &PhaseBQueryWhirReceipt,
) -> WhirProvenanceCheckReport {
    let t0 = Instant::now();
    let mut reasons = Vec::new();
    let mut crypto_ok = true;
    let mut prov_ok = true;

    if receipt.schema_version != PHASE_B_RECEIPT_SCHEMA {
        crypto_ok = false;
        reasons.push("invalid Phase B schema_version".to_string());
    }
    if receipt.zero_knowledge {
        crypto_ok = false;
        reasons.push("false zero_knowledge=true claim rejected fail-closed".to_string());
    }
    if receipt.query.blake3_hex() != receipt.query_blake3 {
        crypto_ok = false;
        reasons.push("query BLAKE3 digest mismatch".to_string());
    }
    if receipt.query.qualified_metric_blake3 != metric.blake3_hex() {
        crypto_ok = false;
        prov_ok = false;
        reasons.push("cross-receipt splicing blocked: query qualified_metric_blake3 != metric digest".to_string());
    }

    let raw_bytes = match hex::decode(&receipt.proof_bytes_hex) {
        Ok(b) => {
            if b.len() != receipt.proof_bytes_len {
                crypto_ok = false;
                reasons.push("proof_bytes_len header mismatch".to_string());
            }
            b
        }
        Err(e) => {
            crypto_ok = false;
            reasons.push(format!("malformed proof hex: {e}"));
            Vec::new()
        }
    };

    // Anti-permissive ceilings: op_tol is in Q24 (2^24=1.0), schur_tol & out_tol are in Q32 (2^32=1.0)!
    if receipt.op_tol_q24 > (1u64 << 20)
        || receipt.schur_tol_q28 > (1u64 << 27)
        || receipt.out_tol_q28 > (1u64 << 27)
    {
        crypto_ok = false;
        reasons.push(format!(
            "Phase B tolerance bound exceeds anti-trivially-permissive ceiling (op={}, schur={}, out={})",
            receipt.op_tol_q24, receipt.schur_tol_q28, receipt.out_tol_q28
        ));
    }
    if crypto_ok {
        match derive_public_s_out_1_q16(metric, &receipt.query) {
            Ok((_, s_out_1_q16, expected_lam, _)) => {
                if receipt.lam_out_top_q16 > expected_lam + 2 {
                    crypto_ok = false;
                    reasons.push("claimed lam_out_top_q16 exceeds public S_out_1 eigenvalue".to_string());
                } else {
                    match compile_phase_b_system(
                        metric,
                        &receipt.query,
                        receipt.lam_out_top_q16,
                        receipt.op_tol_q24,
                        receipt.schur_tol_q28,
                        receipt.out_tol_q28,
                        &s_out_1_q16,
                    ) {
                        Ok((sys, _)) => {
                            if let Err(e) = verify_generic_whir_logup(
                                &sys,
                                &raw_bytes,
                                PHASE_B_TRANSCRIPT_TAG,
                                &receipt.query_blake3,
                                receipt.security_bits,
                                receipt.pow_bits,
                            ) {
                                crypto_ok = false;
                                reasons.extend(e);
                            }
                        }
                        Err(e) => {
                            crypto_ok = false;
                            reasons.push(e);
                        }
                    }
                }
            }
            Err(e) => {
                crypto_ok = false;
                reasons.push(e);
            }
        }
    }

    let mut policy_verdict = ProvenanceVerdict::ACCEPT_CERTIFIED_INTRINSIC;
    if let Err((v, msg)) = check_provenance_policy(&metric.provenance) {
        prov_ok = false;
        policy_verdict = v;
        reasons.push(msg);
    }

    let verdict = if !crypto_ok {
        if !prov_ok {
            ProvenanceVerdict::REJECT_COMMITMENT_MISMATCH
        } else {
            ProvenanceVerdict::REJECT_CRYPTO_PROOF_INVALID
        }
    } else if !prov_ok {
        policy_verdict
    } else if receipt.query.claimed_verdict_enum == 1 {
        ProvenanceVerdict::ACCEPT_CERTIFIED_INTRINSIC
    } else {
        let (v_fine, r_fine) = evaluate_query_tristate_classical(
            metric,
            &receipt.query,
            receipt.lam_out_top_q16,
            true,
        );
        reasons.extend(r_fine);
        if v_fine.is_unknown() {
            v_fine
        } else {
            ProvenanceVerdict::UNKNOWN_CALIBRATION_OR_ENCLOSURE_AMBIGUOUS
        }
    };

    WhirProvenanceCheckReport {
        verdict,
        pillars: FourPillarAssessment {
            verification_regime: "REGIME_3_WHIR_PHASE_B_AMORTIZED_QUERY".to_string(),
            proof_valid: Some(crypto_ok),
            proof_trust_note: "p3-whir (100-bit JohnsonBound, zero_knowledge=false) verifies Schur dark fiber, output invariance & tri-state gate against qualified_metric_blake3 without witness".to_string(),
            numerically_valid: crypto_ok && prov_ok,
            provenance_bound: crypto_ok && prov_ok,
            behavioral_relevance_status: BEHAVIORAL_RELEVANCE_DISCLOSURE.to_string(),
            behavioral_relevance_note: "Proof certifies relation against qualified metric only; behavioral correctness remains an external empirical assumption".to_string(),
        },
        proof_bytes_len: raw_bytes.len(),
        verify_elapsed_us: t0.elapsed().as_micros(),
        reasons,
    }
}
