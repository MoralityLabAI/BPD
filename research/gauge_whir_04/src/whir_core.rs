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

pub const WHIR_BACKEND_PIN: &str =
    "Client-Side-Proving/Plonky3@458ef546a251ab4d9d73c453d24a414334786ca0 (p3-whir + p3-blake3 + p3-goldilocks)";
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

pub fn blake3_domain_hex<T: Serialize>(domain: &str, value: &T) -> String {
    let v = serde_json::to_value(value).expect("serializable");
    let bytes = serde_json::to_vec(&v).expect("canonical json");
    let mut h = blake3::Hasher::new_derive_key(domain);
    h.update(&bytes);
    h.finalize().to_hex().to_string()
}

pub fn i64_to_f(v: i64) -> BaseF {
    if v >= 0 {
        BaseF::from_u64(v as u64)
    } else {
        BaseF::ZERO - BaseF::from_u64(v.unsigned_abs())
    }
}

pub fn i128_to_f(v: i128) -> BaseF {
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
pub struct SparseGate {
    pub a: Vec<(usize, BaseF)>,
    pub b: Vec<(usize, BaseF)>,
    pub c: Vec<(usize, BaseF)>,
}

#[derive(Clone, Debug)]
pub struct LogUpEntry {
    pub table_id: usize,
    pub wire_slots: Vec<usize>,
}

#[derive(Clone, Debug)]
pub struct BitRange {
    pub value_slot: usize,
    pub bit_slots: Vec<usize>,
}

pub struct GenericSystem {
    pub num_w1_vars: usize,
    pub w1_len: usize,
    pub w1_log2: usize,
    pub gates: Vec<SparseGate>,
    pub r1cs_log2: usize,
    pub logup_entries: Vec<LogUpEntry>,
    pub public_tables: Vec<Vec<Vec<BaseF>>>,
    pub w2_len: usize,
    pub w2_log2: usize,
    pub bit_ranges: Vec<BitRange>,
}

pub fn next_pow2_min(n: usize, min_log2: usize) -> (usize, usize) {
    let len = n.max(1usize << min_log2).next_power_of_two();
    (len, len.trailing_zeros() as usize)
}

pub fn bit_width(max_inclusive: u64) -> usize {
    if max_inclusive == 0 {
        1
    } else {
        (64 - max_inclusive.leading_zeros()) as usize
    }
}

pub fn add_bit_range(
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

pub fn eval_lin(terms: &[(usize, BaseF)], w1: &[BaseF]) -> BaseF {
    let mut acc = BaseF::ZERO;
    for &(idx, coeff) in terms {
        acc += coeff * w1[idx];
    }
    acc
}

pub fn fill_bit_ranges(bit_ranges: &[BitRange], w1: &mut [BaseF]) -> Result<(), String> {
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

pub fn prove_generic_whir_logup(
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

    // SC1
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

    // SC2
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

    // SC3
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

    // SC4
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

    // SC5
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

pub fn verify_generic_whir_logup(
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
