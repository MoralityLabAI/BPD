use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::intrinsic::{
    apply_tied_gauge, build_committed_certificate, mat_f64_mul, mat_f64_transpose, mat_f64_vec,
    symmetric_jacobi_eigh, transport_covariant_form, vec_f64_dot, vec_f64_norm,
    verify_intrinsic_certificate, IntrinsicActivation, IntrinsicBlock, IntrinsicCircuit,
    IntrinsicMode, IntrinsicVerdict, IntrinsicWitness, NonlinearBounds, VisitBlockGauge,
};
use crate::rat::{mat_det_and_inv, MatQ, Rat, VecQ};
use crate::whir_intrinsic::{
    prove_intrinsic_whir_logup, verify_intrinsic_whir_logup_independent, IntrinsicWhirReceipt,
};

#[derive(Debug, Deserialize)]
struct PinnedBank {
    denominator: i64,
    models: Vec<RawPkntModel>,
}

#[derive(Debug, Deserialize)]
struct RawPkntModel {
    q: [i64; 2],
    qb: [i64; 1],
    k: [i64; 2],
    v: [i64; 2],
    o: [i64; 2],
    w: [[i64; 6]; 2],
    b: [i64; 6],
    u: [[i64; 2]; 6],
    d: [i64; 2],
    r: [i64; 2],
    rb: [i64; 1],
}

#[derive(Clone)]
struct PkntModelQ {
    q: [Rat; 2],
    qb: Rat,
    k: [Rat; 2],
    v: [Rat; 2],
    k_ext: [Rat; 2],
    v_ext: [Rat; 2],
    o: [Rat; 2],
    w: [[Rat; 6]; 2],
    b: [Rat; 6],
    u: [[Rat; 2]; 6],
    d: [Rat; 2],
    r: [Rat; 2],
    rb: Rat,
    e_in: [[Rat; 2]; 2],
}

struct PkntModelF {
    q: [f64; 2],
    qb: f64,
    k: [f64; 2],
    v: [f64; 2],
    k_ext: [f64; 2],
    v_ext: [f64; 2],
    o: [f64; 2],
    w: [[f64; 6]; 2],
    b: [f64; 6],
    u: [[f64; 2]; 6],
    d: [f64; 2],
    r: [f64; 2],
    rb: f64,
    e_in: [[f64; 2]; 2],
}

impl PkntModelQ {
    fn from_raw(raw: &RawPkntModel, den: i64) -> Self {
        let q = |x: i64| Rat::new(x, den);
        let k_arr = [q(raw.k[0]), q(raw.k[1])];
        let v_arr = [q(raw.v[0]), q(raw.v[1])];
        let mut w_arr = [[Rat::zero(), Rat::zero(), Rat::zero(), Rat::zero(), Rat::zero(), Rat::zero()],
                         [Rat::zero(), Rat::zero(), Rat::zero(), Rat::zero(), Rat::zero(), Rat::zero()]];
        for r in 0..2 {
            for j in 0..6 {
                w_arr[r][j] = q(raw.w[r][j]);
            }
        }
        let mut b_arr = [Rat::zero(), Rat::zero(), Rat::zero(), Rat::zero(), Rat::zero(), Rat::zero()];
        let mut u_arr = [
            [Rat::zero(), Rat::zero()],
            [Rat::zero(), Rat::zero()],
            [Rat::zero(), Rat::zero()],
            [Rat::zero(), Rat::zero()],
            [Rat::zero(), Rat::zero()],
            [Rat::zero(), Rat::zero()],
        ];
        for j in 0..6 {
            b_arr[j] = q(raw.b[j]);
            u_arr[j][0] = q(raw.u[j][0]);
            u_arr[j][1] = q(raw.u[j][1]);
        }
        Self {
            q: [q(raw.q[0]), q(raw.q[1])],
            qb: q(raw.qb[0]),
            k: k_arr.clone(),
            v: v_arr.clone(),
            k_ext: k_arr,
            v_ext: v_arr,
            o: [q(raw.o[0]), q(raw.o[1])],
            w: w_arr,
            b: b_arr,
            u: u_arr,
            d: [q(raw.d[0]), q(raw.d[1])],
            r: [q(raw.r[0]), q(raw.r[1])],
            rb: q(raw.rb[0]),
            e_in: [[Rat::one(), Rat::zero()], [Rat::zero(), Rat::one()]],
        }
    }

    fn to_f64(&self) -> PkntModelF {
        let mut w = [[0.0f64; 6]; 2];
        let mut b = [0.0f64; 6];
        let mut u = [[0.0f64; 2]; 6];
        for j in 0..6 {
            w[0][j] = self.w[0][j].to_f64();
            w[1][j] = self.w[1][j].to_f64();
            b[j] = self.b[j].to_f64();
            u[j][0] = self.u[j][0].to_f64();
            u[j][1] = self.u[j][1].to_f64();
        }
        PkntModelF {
            q: [self.q[0].to_f64(), self.q[1].to_f64()],
            qb: self.qb.to_f64(),
            k: [self.k[0].to_f64(), self.k[1].to_f64()],
            v: [self.v[0].to_f64(), self.v[1].to_f64()],
            k_ext: [self.k_ext[0].to_f64(), self.k_ext[1].to_f64()],
            v_ext: [self.v_ext[0].to_f64(), self.v_ext[1].to_f64()],
            o: [self.o[0].to_f64(), self.o[1].to_f64()],
            w,
            b,
            u,
            d: [self.d[0].to_f64(), self.d[1].to_f64()],
            r: [self.r[0].to_f64(), self.r[1].to_f64()],
            rb: self.rb.to_f64(),
            e_in: [
                [self.e_in[0][0].to_f64(), self.e_in[0][1].to_f64()],
                [self.e_in[1][0].to_f64(), self.e_in[1][1].to_f64()],
            ],
        }
    }
}

fn mat2_inv(g: &[[Rat; 2]; 2]) -> [[Rat; 2]; 2] {
    let det = &(&g[0][0] * &g[1][1]) - &(&g[0][1] * &g[1][0]);
    let inv_det = det.inv().expect("invertible 2x2 G");
    [
        [&g[1][1] * &inv_det, &(-&g[0][1]) * &inv_det],
        [&(-&g[1][0]) * &inv_det, &g[0][0] * &inv_det],
    ]
}

fn mat2_t(m: &[[Rat; 2]; 2]) -> [[Rat; 2]; 2] {
    [[m[0][0].clone(), m[1][0].clone()], [m[0][1].clone(), m[1][1].clone()]]
}

fn mat2_vec(m: &[[Rat; 2]; 2], v: &[Rat; 2]) -> [Rat; 2] {
    [
        &(&m[0][0] * &v[0]) + &(&m[0][1] * &v[1]),
        &(&m[1][0] * &v[0]) + &(&m[1][1] * &v[1]),
    ]
}

fn transform_pknt(
    base: &PkntModelQ,
    perm: &[usize; 6],
    signs: &[i64; 6],
    alpha: &Rat,
    beta: &Rat,
    g: &[[Rat; 2]; 2],
) -> PkntModelQ {
    let g_inv = mat2_inv(g);
    let g_inv_t = mat2_t(&g_inv);
    let q_rot = mat2_vec(&g_inv_t, &base.q);
    let k_rot = mat2_vec(&g_inv_t, &base.k);
    let v_rot = mat2_vec(&g_inv_t, &base.v);
    let o_rot = mat2_vec(g, &base.o);
    let mut w_rot0 = [Rat::zero(), Rat::zero(), Rat::zero(), Rat::zero(), Rat::zero(), Rat::zero()];
    let mut w_rot1 = [Rat::zero(), Rat::zero(), Rat::zero(), Rat::zero(), Rat::zero(), Rat::zero()];
    for j in 0..6 {
        w_rot0[j] = &(&g_inv_t[0][0] * &base.w[0][j]) + &(&g_inv_t[0][1] * &base.w[1][j]);
        w_rot1[j] = &(&g_inv_t[1][0] * &base.w[0][j]) + &(&g_inv_t[1][1] * &base.w[1][j]);
    }
    let mut w_new = [[Rat::zero(), Rat::zero(), Rat::zero(), Rat::zero(), Rat::zero(), Rat::zero()],
                     [Rat::zero(), Rat::zero(), Rat::zero(), Rat::zero(), Rat::zero(), Rat::zero()]];
    let mut b_new = [Rat::zero(), Rat::zero(), Rat::zero(), Rat::zero(), Rat::zero(), Rat::zero()];
    let mut u_new = [
        [Rat::zero(), Rat::zero()],
        [Rat::zero(), Rat::zero()],
        [Rat::zero(), Rat::zero()],
        [Rat::zero(), Rat::zero()],
        [Rat::zero(), Rat::zero()],
        [Rat::zero(), Rat::zero()],
    ];
    for j in 0..6 {
        let s = Rat::from_i64(signs[j]);
        w_new[0][j] = &s * &w_rot0[perm[j]];
        w_new[1][j] = &s * &w_rot1[perm[j]];
        b_new[j] = &s * &base.b[perm[j]];
        let gu = mat2_vec(g, &base.u[perm[j]]);
        u_new[j] = [&s * &gu[0], &s * &gu[1]];
    }
    PkntModelQ {
        q: [alpha * &q_rot[0], alpha * &q_rot[1]],
        qb: alpha * &base.qb,
        k: [&k_rot[0] / alpha, &k_rot[1] / alpha],
        v: [beta * &v_rot[0], beta * &v_rot[1]],
        k_ext: [&base.k_ext[0] / alpha, &base.k_ext[1] / alpha],
        v_ext: [beta * &base.v_ext[0], beta * &base.v_ext[1]],
        o: [&o_rot[0] / beta, &o_rot[1] / beta],
        w: w_new,
        b: b_new,
        u: u_new,
        d: mat2_vec(g, &base.d),
        r: mat2_vec(&g_inv_t, &base.r),
        rb: base.rb.clone(),
        e_in: g.clone(),
    }
}

fn step_and_jac(
    tf: &PkntModelF,
    h: [f64; 2],
    k_c: Option<f64>,
    v_c: Option<f64>,
    p: Option<i64>,
    arm: &str,
) -> ([f64; 2], [[f64; 2]; 2]) {
    let q_val = tf.q[0] * h[0] + tf.q[1] * h[1] + tf.qb;
    let dq_dh = tf.q;
    let mut keys = vec![tf.k[0] * h[0] + tf.k[1] * h[1]];
    let mut vals = vec![tf.v[0] * h[0] + tf.v[1] * h[1]];
    let mut dk_dh = vec![tf.k];
    let mut dv_dh = vec![tf.v];

    if arm == "cache" || arm == "both" {
        keys.push(k_c.unwrap());
        vals.push(v_c.unwrap());
        dk_dh.push([0.0, 0.0]);
        dv_dh.push([0.0, 0.0]);
    }
    if arm == "prompt" || arm == "both" {
        let pf = p.unwrap() as f64;
        keys.push(pf * tf.k_ext[0]);
        vals.push(pf * tf.v_ext[0]);
        dk_dh.push([0.0, 0.0]);
        dv_dh.push([0.0, 0.0]);
    }

    let logits: Vec<f64> = keys.iter().map(|&ks| q_val * ks).collect();
    let max_l = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = logits.iter().map(|&l| (l - max_l).exp()).collect();
    let sum_e: f64 = exps.iter().sum();
    let probs: Vec<f64> = exps.iter().map(|&e| e / sum_e).collect();
    let ctx: f64 = probs.iter().zip(vals.iter()).map(|(p, v)| p * v).sum();

    let mut dctx_dh = [0.0f64; 2];
    for i in 0..keys.len() {
        let dl0 = dq_dh[0] * keys[i] + q_val * dk_dh[i][0];
        let dl1 = dq_dh[1] * keys[i] + q_val * dk_dh[i][1];
        dctx_dh[0] += probs[i] * (dv_dh[i][0] + (vals[i] - ctx) * dl0);
        dctx_dh[1] += probs[i] * (dv_dh[i][1] + (vals[i] - ctx) * dl1);
    }

    let s = [h[0] + ctx * tf.o[0], h[1] + ctx * tf.o[1]];
    let ds_dh = [
        [1.0 + tf.o[0] * dctx_dh[0], tf.o[0] * dctx_dh[1]],
        [tf.o[1] * dctx_dh[0], 1.0 + tf.o[1] * dctx_dh[1]],
    ];

    let mut hid = [0.0f64; 6];
    let mut dphi = [0.0f64; 6];
    for j in 0..6 {
        let pre = tf.w[0][j] * s[0] + tf.w[1][j] * s[1] + tf.b[j];
        let t = pre.tanh();
        hid[j] = t;
        dphi[j] = 1.0 - t * t;
    }
    let mut h_next = [s[0] + tf.d[0], s[1] + tf.d[1]];
    let mut dh_ds = [[1.0, 0.0], [0.0, 1.0]];
    for j in 0..6 {
        h_next[0] += tf.u[j][0] * hid[j];
        h_next[1] += tf.u[j][1] * hid[j];
        dh_ds[0][0] += tf.u[j][0] * dphi[j] * tf.w[0][j];
        dh_ds[0][1] += tf.u[j][0] * dphi[j] * tf.w[1][j];
        dh_ds[1][0] += tf.u[j][1] * dphi[j] * tf.w[0][j];
        dh_ds[1][1] += tf.u[j][1] * dphi[j] * tf.w[1][j];
    }

    let jac = [
        [
            dh_ds[0][0] * ds_dh[0][0] + dh_ds[0][1] * ds_dh[1][0],
            dh_ds[0][0] * ds_dh[0][1] + dh_ds[0][1] * ds_dh[1][1],
        ],
        [
            dh_ds[1][0] * ds_dh[0][0] + dh_ds[1][1] * ds_dh[1][0],
            dh_ds[1][0] * ds_dh[0][1] + dh_ds[1][1] * ds_dh[1][1],
        ],
    ];
    (h_next, jac)
}

fn rollout_pknt(
    tf: &PkntModelF,
    case: (i64, i64, i64, i64),
    arm: &str,
) -> (Vec<[f64; 2]>, Vec<f64>, Vec<[[f64; 2]; 2]>) {
    let (a, b, c, d) = case;
    let mut h = [
        tf.e_in[0][0] * a as f64 + tf.e_in[0][1] * b as f64,
        tf.e_in[1][0] * a as f64 + tf.e_in[1][1] * b as f64,
    ];
    let k_c = c as f64 * tf.k_ext[0] + d as f64 * tf.k_ext[1];
    let v_c = c as f64 * tf.v_ext[0] + d as f64 * tf.v_ext[1];
    let mut hs = vec![h];
    let mut scores = vec![tf.r[0] * h[0] + tf.r[1] * h[1] + tf.rb];
    let mut jacs = Vec::with_capacity(4);
    for _ in 0..4 {
        let p_opt = if arm == "cache" { None } else { Some(c) };
        let (hn, jac) = step_and_jac(tf, h, Some(k_c), Some(v_c), p_opt, arm);
        h = hn;
        hs.push(h);
        scores.push(tf.r[0] * h[0] + tf.r[1] * h[1] + tf.rb);
        jacs.push(jac);
    }
    (hs, scores, jacs)
}

fn mat2_f64_inv(m: [[f64; 2]; 2]) -> [[f64; 2]; 2] {
    let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    assert!(det.abs() > 1e-12, "singular 2x2 matrix");
    [[m[1][1] / det, -m[0][1] / det], [-m[1][0] / det, m[0][0] / det]]
}

fn dark_gen_eig_2d(w: [[f64; 2]; 2], m: [[f64; 2]; 2], r: [f64; 2]) -> (f64, f64) {
    let nrm = (r[0] * r[0] + r[1] * r[1]).sqrt();
    let u = [-r[1] / nrm, r[0] / nrm];
    let num = u[0] * (w[0][0] * u[0] + w[0][1] * u[1]) + u[1] * (w[1][0] * u[0] + w[1][1] * u[1]);
    let den = u[0] * (m[0][0] * u[0] + m[0][1] * u[1]) + u[1] * (m[1][0] * u[0] + m[1][1] * u[1]);
    (num / den, num)
}

fn quantize_sym_2x2_rat(m: [[f64; 2]; 2], den: i64) -> MatQ {
    let q00 = Rat::new((m[0][0] * den as f64).round() as i64, den);
    let q01 = Rat::new((0.5 * (m[0][1] + m[1][0]) * den as f64).round() as i64, den);
    let q11 = Rat::new((m[1][1] * den as f64).round() as i64, den);
    vec![vec![q00, q01.clone()], vec![q01, q11]]
}

fn pknt_mlp_subblock_circuit(base: &PkntModelQ, horizon_t: usize) -> IntrinsicCircuit {
    let mut w_in = vec![vec![Rat::zero(); 2]; 6];
    let mut w_out = vec![vec![Rat::zero(); 6]; 2];
    for j in 0..6 {
        w_in[j][0] = base.w[0][j].clone();
        w_in[j][1] = base.w[1][j].clone();
        w_out[0][j] = base.u[j][0].clone();
        w_out[1][j] = base.u[j][1].clone();
    }
    let blk = IntrinsicBlock {
        w_in,
        b_in: base.b.to_vec(),
        w_out,
        b_out: base.d.to_vec(),
        b_inp: vec![vec![Rat::zero(); 2]; 2],
        alpha_res: Rat::one(),
    };
    let mut blocks = BTreeMap::new();
    blocks.insert("R".to_string(), blk);
    IntrinsicCircuit {
        family: "intrinsic_recurrent_v1".to_string(),
        state_dim: 2,
        hidden_dim: 6,
        input_dim: 2,
        activation: IntrinsicActivation::Tanh,
        schedule: vec!["R".to_string(); horizon_t],
        blocks,
        e_in: vec![
            vec![base.e_in[0][0].clone(), base.e_in[0][1].clone()],
            vec![base.e_in[1][0].clone(), base.e_in[1][1].clone()],
        ],
        r: base.r.to_vec(),
        rb: base.rb.clone(),
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PkntWhirCaseResult {
    pub case_id: String,
    pub seed: usize,
    pub gauge_name: String,
    pub metric_source: String,
    pub lam_dark_intrinsic_c1: f64,
    pub lam_dark_intrinsic_c2: f64,
    pub lam_dark_intrinsic_rel_err: f64,
    pub lam_dark_euclidean_c1: f64,
    pub lam_dark_euclidean_c2: f64,
    pub lam_dark_euclidean_ratio: f64,
    pub fc1_naive_ridge_ratio: f64,
    pub classical_verdict: IntrinsicVerdict,
    pub classical_verify_us: u128,
    pub whir_verdict: IntrinsicVerdict,
    pub whir_layer1_ok: bool,
    pub whir_layer2_ok: bool,
    pub whir_proof_bytes: usize,
    pub whir_prove_ms: f64,
    pub whir_verify_ms: f64,
    pub r1cs_gates: usize,
    pub logup_lookups: usize,
    pub w1_active_vars: usize,
    pub witness_json_bytes: usize,
    pub zero_knowledge: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PkntIntrinsicQualificationReport {
    pub schema_version: String,
    pub pknt3_models_blake3: String,
    pub all_seeds_x_gauges_max_rel_err_m_in: f64,
    pub all_seeds_x_gauges_max_rel_err_m_cov: f64,
    pub all_seeds_x_gauges_max_rel_err_euclidean: f64,
    pub all_seeds_x_gauges_max_rel_err_fc1_ridge: f64,
    pub whir_proved_cases: Vec<PkntWhirCaseResult>,
    pub sample_pknt_receipt: Option<IntrinsicWhirReceipt>,
}

struct GaugeSpec {
    name: &'static str,
    perm: [usize; 6],
    signs: [i64; 6],
    alpha: Rat,
    beta: Rat,
    g: [[Rat; 2]; 2],
}

fn pknt_gauges() -> Vec<GaugeSpec> {
    vec![
        GaugeSpec {
            name: "identity_ref",
            perm: [0, 1, 2, 3, 4, 5],
            signs: [1, 1, 1, 1, 1, 1],
            alpha: Rat::one(),
            beta: Rat::one(),
            g: [[Rat::one(), Rat::zero()], [Rat::zero(), Rat::one()]],
        },
        GaugeSpec {
            name: "b6_signed_perm",
            perm: [3, 5, 0, 4, 1, 2],
            signs: [-1, 1, -1, 1, 1, -1],
            alpha: Rat::one(),
            beta: Rat::one(),
            g: [[Rat::one(), Rat::zero()], [Rat::zero(), Rat::one()]],
        },
        GaugeSpec {
            name: "attn_dyadic_scale",
            perm: [0, 1, 2, 3, 4, 5],
            signs: [1, 1, 1, 1, 1, 1],
            alpha: Rat::from_i64(4),
            beta: Rat::new(1, 4),
            g: [[Rat::one(), Rat::zero()], [Rat::zero(), Rat::one()]],
        },
        GaugeSpec {
            name: "o2_rotation_90",
            perm: [5, 4, 3, 2, 1, 0],
            signs: [1, -1, 1, -1, 1, -1],
            alpha: Rat::one(),
            beta: Rat::one(),
            g: [[Rat::zero(), Rat::from_i64(-1)], [Rat::one(), Rat::zero()]],
        },
        GaugeSpec {
            name: "gl2_unimodular_shear",
            perm: [3, 5, 0, 4, 1, 2],
            signs: [-1, 1, -1, 1, 1, -1],
            alpha: Rat::from_i64(2),
            beta: Rat::new(1, 2),
            g: [[Rat::one(), Rat::from_i64(2)], [Rat::zero(), Rat::one()]],
        },
        GaugeSpec {
            name: "gl2_anisotropic_4x",
            perm: [1, 0, 3, 2, 5, 4],
            signs: [-1, -1, 1, 1, -1, 1],
            alpha: Rat::from_i64(2),
            beta: Rat::new(1, 2),
            g: [[Rat::from_i64(4), Rat::zero()], [Rat::zero(), Rat::new(1, 4)]],
        },
    ]
}

fn compute_pknt_state_cov_and_gramians(
    tf: &PkntModelF,
) -> ([[f64; 2]; 2], [[f64; 2]; 2], [[f64; 2]; 2], [[f64; 2]; 2]) {
    let mut h1s = Vec::with_capacity(16);
    for a in [-1, 1] {
        for b in [-1, 1] {
            for c in [-1, 1] {
                for d in [-1, 1] {
                    let (hs, _, _) = rollout_pknt(tf, (a, b, c, d), "cache");
                    h1s.push(hs[1]);
                }
            }
        }
    }
    let n = h1s.len() as f64;
    let m0 = h1s.iter().map(|h| h[0]).sum::<f64>() / n;
    let m1 = h1s.iter().map(|h| h[1]).sum::<f64>() / n;
    let mut c00 = 0.0;
    let mut c01 = 0.0;
    let mut c11 = 0.0;
    for h in &h1s {
        let d0 = h[0] - m0;
        let d1 = h[1] - m1;
        c00 += d0 * d0;
        c01 += d0 * d1;
        c11 += d1 * d1;
    }
    let sigma = [[c00 / n, c01 / n], [c01 / n, c11 / n]];
    let m_cov = mat2_f64_inv(sigma);

    // Observability Gramians on ref_case (1, 1, -1, 1):
    // W_{1,4} (3-step, cut 1->4), W_{1,2} (1-step, cut 1->2), W_{3,4} (1-step, cut 3->4)
    let (_, _, jacs) = rollout_pknt(tf, (1, 1, -1, 1), "cache");
    let mut phi = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
    let mut rows = Vec::with_capacity(3);
    for jac in &jacs[1..] {
        let jv = vec![vec![jac[0][0], jac[0][1]], vec![jac[1][0], jac[1][1]]];
        phi = mat_f64_mul(&jv, &phi);
        let row = vec![
            tf.r[0] * phi[0][0] + tf.r[1] * phi[1][0],
            tf.r[0] * phi[0][1] + tf.r[1] * phi[1][1],
        ];
        rows.push(row);
    }
    let w_vec = mat_f64_mul(&mat_f64_transpose(&rows), &rows);
    let w_14 = [[w_vec[0][0], w_vec[0][1]], [w_vec[1][0], w_vec[1][1]]];

    let row12 = [
        tf.r[0] * jacs[1][0][0] + tf.r[1] * jacs[1][1][0],
        tf.r[0] * jacs[1][0][1] + tf.r[1] * jacs[1][1][1],
    ];
    let w_12 = [
        [row12[0] * row12[0], row12[0] * row12[1]],
        [row12[1] * row12[0], row12[1] * row12[1]],
    ];
    let row34 = [
        tf.r[0] * jacs[3][0][0] + tf.r[1] * jacs[3][1][0],
        tf.r[0] * jacs[3][0][1] + tf.r[1] * jacs[3][1][1],
    ];
    let w_34 = [
        [row34[0] * row34[0], row34[0] * row34[1]],
        [row34[1] * row34[0], row34[1] * row34[1]],
    ];
    let _ = (mat_f64_vec, symmetric_jacobi_eigh, vec_f64_dot, vec_f64_norm);
    (m_cov, w_14, w_12, w_34)
}

/// Qualify pinned PKNT III checkpoints under `GAUGE-02`'s intrinsic metric contract with
/// BOTH 4-seed × 6-gauge full replay AND real end-to-end `p3-whir` + Haböck LogUp proofs!
pub fn run_pknt_intrinsic_whir_qualification(
    models_path: &Path,
    security_bits: usize,
    pow_bits: usize,
) -> Result<PkntIntrinsicQualificationReport, String> {
    let raw_bytes =
        std::fs::read(models_path).map_err(|e| format!("failed reading {}: {e}", models_path.display()))?;
    let pknt3_models_blake3 = blake3::hash(&raw_bytes).to_hex().to_string();
    let bank: PinnedBank =
        serde_json::from_slice(&raw_bytes).map_err(|e| format!("failed parsing pinned PKNT3: {e}"))?;
    let base_models: Vec<PkntModelQ> = bank
        .models
        .iter()
        .map(|m| PkntModelQ::from_raw(m, bank.denominator))
        .collect();

    let gauges = pknt_gauges();
    let mut base_refs = Vec::with_capacity(base_models.len());
    let mut max_rel_in = 0.0f64;
    let mut max_rel_cov = 0.0f64;
    let mut max_rel_eucl = 0.0f64;
    let mut max_rel_fc1 = 0.0f64;

    // 1. Full 4-seed x 6-gauge intrinsic observability replay
    for (g_idx, spec) in gauges.iter().enumerate() {
        for (seed, base) in base_models.iter().enumerate() {
            let gt = transform_pknt(base, &spec.perm, &spec.signs, &spec.alpha, &spec.beta, &spec.g);
            let tf = gt.to_f64();
            let e = tf.e_in;
            let ee_t = [
                [e[0][0] * e[0][0] + e[0][1] * e[0][1], e[0][0] * e[1][0] + e[0][1] * e[1][1]],
                [e[1][0] * e[0][0] + e[1][1] * e[0][1], e[1][0] * e[1][0] + e[1][1] * e[1][1]],
            ];
            let m_in = mat2_f64_inv(ee_t);
            let (m_cov, w_14, _, _) = compute_pknt_state_cov_and_gramians(&tf);
            let (lam_in, lam_eucl) = dark_gen_eig_2d(w_14, m_in, tf.r);
            let (lam_cov, _) = dark_gen_eig_2d(w_14, m_cov, tf.r);
            let m_fc1 = [[m_cov[0][0] + 0.25, m_cov[0][1]], [m_cov[1][0], m_cov[1][1] + 0.25]];
            let (lam_fc1, _) = dark_gen_eig_2d(w_14, m_fc1, tf.r);

            if g_idx == 0 {
                base_refs.push((lam_in, lam_cov, lam_eucl, lam_fc1));
            } else {
                let (b_in, b_cov, b_eucl, b_fc1) = base_refs[seed];
                max_rel_in = max_rel_in.max((lam_in / b_in - 1.0).abs());
                max_rel_cov = max_rel_cov.max((lam_cov / b_cov - 1.0).abs());
                max_rel_eucl = max_rel_eucl.max((lam_eucl / b_eucl - 1.0).abs());
                max_rel_fc1 = max_rel_fc1.max((lam_fc1 / b_fc1 - 1.0).abs());
            }
        }
    }

    // 2. Real end-to-end p3-whir + Haböck LogUp intrinsic proofs on PKNT III:
    //    5 horizon-matched T=1 local curvature certifications (ACCEPT_INTRINSIC_NONLINEAR) across
    //    Seed 0/2/3, M_in & M_cov, shear & 4x anisotropic scaling, PLUS 1 honest T=3 expansive-regime
    //    case (Seed 0, L_M=6.04 -> UNKNOWN_ENCLOSURE_AMBIGUOUS, ACCEPT forge blocked!).
    //    Tuple: (seed, gauge_idx, metric_source, gram_kind: "W12"|"W34"|"W14", horizon_t, rho_den)
    let target_specs: Vec<(usize, usize, &str, &str, usize, i64)> = vec![
        (0, 4, "input_anchored", "W12", 1, 4096),  // Seed 0, shear, M_in, T=1
        (0, 4, "task_covariance", "W12", 1, 4096), // Seed 0, shear, M_cov, T=1
        (0, 5, "input_anchored", "W12", 1, 4096),  // Seed 0, anisotropic 4x, M_in, T=1
        (2, 4, "task_covariance", "W34", 1, 4096), // Seed 2, shear, M_cov, T=1 (cut 3->4)
        (3, 5, "input_anchored", "W12", 1, 4096),  // Seed 3, anisotropic 4x, M_in, T=1
        (0, 4, "input_anchored", "W14", 3, 2048),  // Seed 0, shear, M_in, T=3 expansive -> UNKNOWN
    ];

    let mut whir_cases = Vec::new();
    let mut sample_pknt_receipt = None;

    for (seed, gauge_idx, metric_source, gram_kind, horizon_t, rho_den) in target_specs {
        let spec = &gauges[gauge_idx];
        let base = &base_models[seed];
        let tf1 = base.to_f64();
        let (m_cov_1_f, w14_f, w12_f, w34_f) = compute_pknt_state_cov_and_gramians(&tf1);
        let w1_f = match gram_kind {
            "W12" => w12_f,
            "W34" => w34_f,
            _ => w14_f,
        };

        let g_mat: MatQ = vec![
            vec![spec.g[0][0].clone(), spec.g[0][1].clone()],
            vec![spec.g[1][0].clone(), spec.g[1][1].clone()],
        ];
        let (_, g_inv_mat) = mat_det_and_inv(&g_mat).unwrap();

        let c1 = pknt_mlp_subblock_circuit(base, horizon_t);
        let mut block_monos = BTreeMap::new();
        let signs_q: VecQ = spec.signs.iter().map(|&s| Rat::from_i64(s)).collect();
        block_monos.insert("R".to_string(), (spec.perm.to_vec(), signs_q.clone()));
        let c2 = apply_tied_gauge(&c1, &g_mat, &block_monos)?;

        let m1_q: MatQ = if metric_source == "input_anchored" {
            vec![
                vec![Rat::one(), Rat::zero()],
                vec![Rat::zero(), Rat::one()],
            ]
        } else {
            quantize_sym_2x2_rat(m_cov_1_f, 4096)
        };
        let m2_q = transport_covariant_form(&g_inv_mat, &m1_q);

        // Quantize actual PKNT III local Gramian to 1/65536 and transport contragrediently
        let w1_q = quantize_sym_2x2_rat(w1_f, 65536);
        let w2_q = transport_covariant_form(&g_inv_mat, &w1_q);

        let witness = IntrinsicWitness {
            g: g_mat.clone(),
            g_inv: g_inv_mat.clone(),
            visit_block_gauges: (0..horizon_t)
                .map(|_| VisitBlockGauge {
                    block_id: "R".to_string(),
                    perm: spec.perm.to_vec(),
                    scales: signs_q.clone(),
                })
                .collect(),
        };
        let witness_json_bytes = serde_json::to_vec(&witness).unwrap().len();

        // Exact rational PKNT III checkpoints (k/4096 -> eps_quant = 0, eps_q_quant = 0).
        let nl_bounds = NonlinearBounds {
            nominal_input: vec![Rat::one(), Rat::one()],
            ellipsoid_radius: Rat::new(1, rho_den),
            domain_tube_radius: Rat::new(1, 2),
            eps_quant: Rat::zero(),
            eps_q_quant: Rat::zero(),
            obs_threshold: Rat::new(1, 20),
            decision_margin: Rat::new(1, 4),
            eig_tol: Rat::new(1, 100_000),
        };

        let cert = build_committed_certificate(
            IntrinsicMode::NonlinearEnclosure,
            metric_source,
            c1,
            c2,
            m1_q,
            m2_q,
            w1_q,
            w2_q,
            Some(Rat::new(1, 65536)),
            Some(nl_bounds),
            witness,
        );

        let classical = verify_intrinsic_certificate(&cert);
        let target_enum = classical.verdict.to_whir_enum();
        let receipt = prove_intrinsic_whir_logup(&cert, target_enum, security_bits, pow_bits)?;
        let indep = verify_intrinsic_whir_logup_independent(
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
        if classical.verdict.is_unknown() {
            // Confirm forging ACCEPT (enum=2) on the expansive T=3 PKNT III case is cryptographically blocked!
            let forge = prove_intrinsic_whir_logup(&cert, 2, security_bits, pow_bits);
            if forge.is_ok() {
                return Err("expansive T=3 PKNT III case allowed forging ACCEPT!".to_string());
            }
        }

        // Also compute FC-1 naive Euclidean ridge contrast for this (seed, gauge)
        let gt = transform_pknt(base, &spec.perm, &spec.signs, &spec.alpha, &spec.beta, &spec.g);
        let tf2 = gt.to_f64();
        let (m_cov_2_f, w2_14_f, w2_12_f, w2_34_f) = compute_pknt_state_cov_and_gramians(&tf2);
        let w2_f = match gram_kind {
            "W12" => w2_12_f,
            "W34" => w2_34_f,
            _ => w2_14_f,
        };
        let m_fc1_1 = [[m_cov_1_f[0][0] + 0.25, m_cov_1_f[0][1]], [m_cov_1_f[1][0], m_cov_1_f[1][1] + 0.25]];
        let m_fc1_2 = [[m_cov_2_f[0][0] + 0.25, m_cov_2_f[0][1]], [m_cov_2_f[1][0], m_cov_2_f[1][1] + 0.25]];
        let (lam_fc1_1, _) = dark_gen_eig_2d(w1_f, m_fc1_1, tf1.r);
        let (lam_fc1_2, _) = dark_gen_eig_2d(w2_f, m_fc1_2, tf2.r);
        let fc1_ratio = if lam_fc1_1 > 0.0 { lam_fc1_2 / lam_fc1_1 } else { 0.0 };

        let l1 = classical.intrinsic_dark_eigs_c1.first().copied().unwrap_or(0.0);
        let l2 = classical.intrinsic_dark_eigs_c2.first().copied().unwrap_or(0.0);
        let e1 = classical.euclidean_dark_eigs_c1.first().copied().unwrap_or(0.0);
        let e2 = classical.euclidean_dark_eigs_c2.first().copied().unwrap_or(0.0);

        let case_id = format!("pknt3_s{seed}_{}_{metric_source}_{gram_kind}_T{horizon_t}", spec.name);
        if sample_pknt_receipt.is_none() {
            sample_pknt_receipt = Some(receipt.clone());
        }

        whir_cases.push(PkntWhirCaseResult {
            case_id,
            seed,
            gauge_name: spec.name.to_string(),
            metric_source: metric_source.to_string(),
            lam_dark_intrinsic_c1: l1,
            lam_dark_intrinsic_c2: l2,
            lam_dark_intrinsic_rel_err: if l1 > 0.0 { (l2 - l1).abs() / l1 } else { 0.0 },
            lam_dark_euclidean_c1: e1,
            lam_dark_euclidean_c2: e2,
            lam_dark_euclidean_ratio: if e1 > 0.0 { e2 / e1 } else { 0.0 },
            fc1_naive_ridge_ratio: fc1_ratio,
            classical_verdict: classical.verdict,
            classical_verify_us: classical.verify_elapsed_us,
            whir_verdict: indep.verdict,
            whir_layer1_ok: indep.layer1_crypto_accepted,
            whir_layer2_ok: indep.layer2_semantic_accepted,
            whir_proof_bytes: receipt.proof_bytes_len,
            whir_prove_ms: receipt.prove_elapsed_us as f64 / 1000.0,
            whir_verify_ms: indep.verify_elapsed_us as f64 / 1000.0,
            r1cs_gates: receipt.arithmetization.r1cs_gates,
            logup_lookups: receipt.arithmetization.logup_lookups,
            w1_active_vars: receipt.arithmetization.w1_active_vars,
            witness_json_bytes,
            zero_knowledge: receipt.zero_knowledge,
        });
    }

    Ok(PkntIntrinsicQualificationReport {
        schema_version: "gauge-whir-02/pknt3-intrinsic-report/v1".to_string(),
        pknt3_models_blake3,
        all_seeds_x_gauges_max_rel_err_m_in: max_rel_in,
        all_seeds_x_gauges_max_rel_err_m_cov: max_rel_cov,
        all_seeds_x_gauges_max_rel_err_euclidean: max_rel_eucl,
        all_seeds_x_gauges_max_rel_err_fc1_ridge: max_rel_fc1,
        whir_proved_cases: whir_cases,
        sample_pknt_receipt,
    })
}
