use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::rat::{
    dot, eye, mat_det_and_inv, mat_inf_op_norm, mat_linf_diff, mat_mul, mat_shape, mat_transpose,
    mat_vec, vec_add, vec_linf, vec_sub, MatQ, Rat, VecQ,
};

pub const DOMAIN_CIRCUIT: &str = "GAUGE-WHIR-01/CIRCUIT/V1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActivationKind {
    OddCubic,
    Relu,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StateSubgroup {
    Gl,
    Orthogonal,
    SignedPerm,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MlpBlock {
    pub w_in: MatQ,
    pub b_in: VecQ,
    pub w_out: MatQ,
    pub b_out: VecQ,
    pub b_inp: MatQ,
    pub alpha_res: Rat,
    pub odd_cubic_coeff: Rat,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecurrentMlpCircuit {
    pub state_dim: usize,
    pub hidden_dim: usize,
    pub input_dim: usize,
    pub activation: ActivationKind,
    pub schedule: Vec<String>,
    pub blocks: BTreeMap<String, MlpBlock>,
    pub e_in: MatQ,
    pub r: VecQ,
    pub rb: Rat,
}

/// 44-parameter tied PKNT III attention+MLP cell with explicit external interface `(e_in, k_ext, v_ext)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PkntAttentionCircuit {
    pub q: VecQ,
    pub qb: Rat,
    pub k_self: VecQ,
    pub k_ext: VecQ,
    pub v_self: VecQ,
    pub v_ext: VecQ,
    pub o: VecQ,
    /// Shape 2 x 6 (`w[state_coord][hidden_idx]`), matching frozen `gain/models.json`.
    pub w: MatQ,
    pub b: VecQ,
    /// Shape 6 x 2 (`u[hidden_idx][state_coord]`), matching frozen `gain/models.json`.
    pub u: MatQ,
    pub d: VecQ,
    pub r: VecQ,
    pub rb: Rat,
    pub e_in: MatQ,
    pub horizon: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "family", rename_all = "snake_case")]
pub enum CircuitSpec {
    RecurrentMlpV1(RecurrentMlpCircuit),
    Pknt3AttentionV1(PkntAttentionCircuit),
}

pub fn blake3_domain_hex(domain: &str, payload: &[u8]) -> String {
    let mut hasher = blake3::Hasher::new_derive_key(domain);
    hasher.update(payload);
    hasher.finalize().to_hex().to_string()
}

pub fn canonical_json_bytes<T: Serialize>(value: &T) -> Vec<u8> {
    serde_json::to_vec(value).expect("deterministic canonical JSON serialization")
}

pub fn blake3_circuit(circuit: &CircuitSpec) -> String {
    blake3_domain_hex(DOMAIN_CIRCUIT, &canonical_json_bytes(circuit))
}

pub fn eval_activation_exact(kind: ActivationKind, coeff: &Rat, x: &Rat) -> Rat {
    match kind {
        ActivationKind::OddCubic => {
            let x3 = x.pow_u32(3);
            x + &(coeff * &x3)
        }
        ActivationKind::Relu => {
            if x.is_pos() {
                x.clone()
            } else {
                Rat::zero()
            }
        }
    }
}

pub fn validate_mlp_shapes(c: &RecurrentMlpCircuit) -> Result<(), String> {
    if c.state_dim == 0 || c.hidden_dim == 0 || c.input_dim == 0 || c.schedule.is_empty() {
        return Err("zero dimension or empty schedule".to_string());
    }
    if mat_shape(&c.e_in) != Some((c.state_dim, c.input_dim)) {
        return Err("e_in shape mismatch".to_string());
    }
    if c.r.len() != c.state_dim {
        return Err("readout r length mismatch".to_string());
    }
    for bid in &c.schedule {
        if !c.blocks.contains_key(bid) {
            return Err(format!("schedule references unknown block '{bid}'"));
        }
    }
    for (bid, blk) in &c.blocks {
        if mat_shape(&blk.w_in) != Some((c.hidden_dim, c.state_dim)) {
            return Err(format!("block '{bid}' w_in shape mismatch"));
        }
        if blk.b_in.len() != c.hidden_dim {
            return Err(format!("block '{bid}' b_in length mismatch"));
        }
        if mat_shape(&blk.w_out) != Some((c.state_dim, c.hidden_dim)) {
            return Err(format!("block '{bid}' w_out shape mismatch"));
        }
        if blk.b_out.len() != c.state_dim {
            return Err(format!("block '{bid}' b_out length mismatch"));
        }
        if mat_shape(&blk.b_inp) != Some((c.state_dim, c.input_dim)) {
            return Err(format!("block '{bid}' b_inp shape mismatch"));
        }
    }
    Ok(())
}

pub fn validate_pknt_shapes(c: &PkntAttentionCircuit) -> Result<(), String> {
    if c.q.len() != 2
        || c.k_self.len() != 2
        || c.k_ext.len() != 2
        || c.v_self.len() != 2
        || c.v_ext.len() != 2
        || c.o.len() != 2
        || mat_shape(&c.w) != Some((2, 6))
        || c.b.len() != 6
        || mat_shape(&c.u) != Some((6, 2))
        || c.d.len() != 2
        || c.r.len() != 2
        || mat_shape(&c.e_in) != Some((2, 2))
        || c.horizon == 0
    {
        return Err("pknt3_attention_v1 shape mismatch".to_string());
    }
    Ok(())
}

/// Apply `(G_in, G_out, perm, scales)` to a single MLP block.
/// Convention: row `i` of transported `W_in'` is `scales[i] * W_in[perm[i], :] * G_in^{-1}`.
/// For `OddCubic`, `scales[i] in {-1, +1}` so `scales[i]^{-1} == scales[i]`.
/// For `Relu`, `scales[i] > 0` so `W_out'` column `i` uses `scales[i]^{-1}`.
pub fn apply_gauge_to_mlp_block(
    blk: &MlpBlock,
    activation: ActivationKind,
    g_in_inv: &MatQ,
    g_out: &MatQ,
    perm: &[usize],
    scales: &[Rat],
) -> Result<MlpBlock, String> {
    let m = blk.b_in.len();
    let d = blk.b_out.len();
    if perm.len() != m || scales.len() != m {
        return Err("perm/scales length mismatch".to_string());
    }
    let w_in_g = mat_mul(&blk.w_in, g_in_inv);
    let mut w_in_p = vec![vec![Rat::zero(); d]; m];
    let mut b_in_p = vec![Rat::zero(); m];
    for i in 0..m {
        let src = perm[i];
        if src >= m {
            return Err("perm index out of bounds".to_string());
        }
        for col in 0..d {
            w_in_p[i][col] = &scales[i] * &w_in_g[src][col];
        }
        b_in_p[i] = &scales[i] * &blk.b_in[src];
    }

    let g_w_out = mat_mul(g_out, &blk.w_out);
    let mut w_out_p = vec![vec![Rat::zero(); m]; d];
    for i in 0..m {
        let src = perm[i];
        let out_scale = match activation {
            ActivationKind::OddCubic => scales[i].clone(),
            ActivationKind::Relu => scales[i]
                .inv()
                .ok_or_else(|| "zero scale in ReLU gauge".to_string())?,
        };
        for row in 0..d {
            w_out_p[row][i] = &g_w_out[row][src] * &out_scale;
        }
    }

    let b_out_p = mat_vec(g_out, &blk.b_out);
    let b_inp_p = mat_mul(g_out, &blk.b_inp);

    Ok(MlpBlock {
        w_in: w_in_p,
        b_in: b_in_p,
        w_out: w_out_p,
        b_out: b_out_p,
        b_inp: b_inp_p,
        alpha_res: blk.alpha_res.clone(),
        odd_cubic_coeff: blk.odd_cubic_coeff.clone(),
    })
}

/// Apply a tied time-invariant state gauge `G` + per-block internal gauges `(perm, scales)` to a circuit.
pub fn apply_tied_mlp_gauge(
    c: &RecurrentMlpCircuit,
    g: &MatQ,
    block_gauges: &BTreeMap<String, (Vec<usize>, VecQ)>,
) -> Result<RecurrentMlpCircuit, String> {
    let (_, g_inv) = mat_det_and_inv(g).ok_or_else(|| "singular state gauge G".to_string())?;
    let g_inv_t = mat_transpose(&g_inv);
    let mut new_blocks = BTreeMap::new();
    for (bid, blk) in &c.blocks {
        let (perm, scales) = block_gauges
            .get(bid)
            .ok_or_else(|| format!("missing gauge for block '{bid}'"))?;
        let nb = apply_gauge_to_mlp_block(blk, c.activation, &g_inv, g, perm, scales)?;
        new_blocks.insert(bid.clone(), nb);
    }
    Ok(RecurrentMlpCircuit {
        state_dim: c.state_dim,
        hidden_dim: c.hidden_dim,
        input_dim: c.input_dim,
        activation: c.activation,
        schedule: c.schedule.clone(),
        blocks: new_blocks,
        e_in: mat_mul(g, &c.e_in),
        r: mat_vec(&g_inv_t, &c.r),
        rb: c.rb.clone(),
    })
}

/// Apply a tied PKNT III symmetry `((perm, signs), (alpha, beta), G)` to a PKNT cell.
pub fn apply_pknt_gauge(
    c: &PkntAttentionCircuit,
    perm: &[usize],
    signs: &[Rat],
    alpha: &Rat,
    beta: &Rat,
    g: &MatQ,
) -> Result<PkntAttentionCircuit, String> {
    if perm.len() != 6 || signs.len() != 6 {
        return Err("PKNT perm/signs must have length 6".to_string());
    }
    let alpha_inv = alpha
        .inv()
        .ok_or_else(|| "alpha must be nonzero".to_string())?;
    let beta_inv = beta
        .inv()
        .ok_or_else(|| "beta must be nonzero".to_string())?;
    let (_, g_inv) = mat_det_and_inv(g).ok_or_else(|| "singular G in PKNT gauge".to_string())?;
    let g_inv_t = mat_transpose(&g_inv);

    let q_t = mat_vec(&g_inv_t, &c.q)
        .into_iter()
        .map(|x| alpha * &x)
        .collect();
    let qb_t = alpha * &c.qb;
    let k_self_t = mat_vec(&g_inv_t, &c.k_self)
        .into_iter()
        .map(|x| &alpha_inv * &x)
        .collect();
    let k_ext_t = c.k_ext.iter().map(|x| &alpha_inv * x).collect();
    let v_self_t = mat_vec(&g_inv_t, &c.v_self)
        .into_iter()
        .map(|x| beta * &x)
        .collect();
    let v_ext_t = c.v_ext.iter().map(|x| beta * x).collect();
    let o_t = mat_vec(g, &c.o)
        .into_iter()
        .map(|x| &beta_inv * &x)
        .collect();

    // W' = G^{-T} W P^T D_s (shape 2 x 6)
    let gw = mat_mul(&g_inv_t, &c.w);
    let mut w_t = vec![vec![Rat::zero(); 6]; 2];
    let mut b_t = vec![Rat::zero(); 6];
    for j in 0..6 {
        let src = perm[j];
        if src >= 6 {
            return Err("PKNT perm out of bounds".to_string());
        }
        for row in 0..2 {
            w_t[row][j] = &signs[j] * &gw[row][src];
        }
        b_t[j] = &signs[j] * &c.b[src];
    }

    // U' = D_s P U G^T (shape 6 x 2)
    let ug_t = mat_mul(&c.u, &mat_transpose(g));
    let mut u_t = vec![vec![Rat::zero(); 2]; 6];
    for j in 0..6 {
        let src = perm[j];
        for col in 0..2 {
            u_t[j][col] = &signs[j] * &ug_t[src][col];
        }
    }

    let d_t = mat_vec(g, &c.d);
    let r_t = mat_vec(&g_inv_t, &c.r);
    let e_in_t = mat_mul(g, &c.e_in);

    Ok(PkntAttentionCircuit {
        q: q_t,
        qb: qb_t,
        k_self: k_self_t,
        k_ext: k_ext_t,
        v_self: v_self_t,
        v_ext: v_ext_t,
        o: o_t,
        w: w_t,
        b: b_t,
        u: u_t,
        d: d_t,
        r: r_t,
        rb: c.rb.clone(),
        e_in: e_in_t,
        horizon: c.horizon,
    })
}

/// Exact rational replay of `RecurrentMlpCircuit` on input `u`, returning `(states, readouts)`.
pub fn replay_mlp_exact(c: &RecurrentMlpCircuit, u: &[Rat]) -> (Vec<VecQ>, Vec<Rat>) {
    let mut states = Vec::with_capacity(c.schedule.len() + 1);
    let mut readouts = Vec::with_capacity(c.schedule.len() + 1);
    let mut h = mat_vec(&c.e_in, u);
    readouts.push(&dot(&c.r, &h) + &c.rb);
    states.push(h.clone());

    for bid in &c.schedule {
        let blk = &c.blocks[bid];
        let pre = vec_add(&mat_vec(&blk.w_in, &h), &blk.b_in);
        let act: VecQ = pre
            .iter()
            .map(|x| eval_activation_exact(c.activation, &blk.odd_cubic_coeff, x))
            .collect();
        let mlp_out = vec_add(&mat_vec(&blk.w_out, &act), &blk.b_out);
        let inp_term = mat_vec(&blk.b_inp, u);
        let res_term: VecQ = h.iter().map(|x| &blk.alpha_res * x).collect();
        h = vec_add(&vec_add(&res_term, &mlp_out), &inp_term);
        readouts.push(&dot(&c.r, &h) + &c.rb);
        states.push(h.clone());
    }
    (states, readouts)
}

/// Independently certify an exact `ell_infinity` Lipschitz upper bound for `blk` on `||h||_inf <= R`.
pub fn certify_mlp_lipschitz_inf(
    blk: &MlpBlock,
    activation: ActivationKind,
    domain_bound_linf: &Rat,
) -> Rat {
    let w_in_norm = mat_inf_op_norm(&blk.w_in);
    let w_out_norm = mat_inf_op_norm(&blk.w_out);
    let b_in_norm = vec_linf(&blk.b_in);
    let max_pre = &(&w_in_norm * domain_bound_linf) + &b_in_norm;
    let act_slope = match activation {
        ActivationKind::Relu => Rat::one(),
        ActivationKind::OddCubic => {
            &Rat::one() + &(&(&Rat::from_i64(3) * &blk.odd_cubic_coeff.abs()) * &max_pre.pow_u32(2))
        }
    };
    &blk.alpha_res.abs() + &(&(&w_out_norm * &act_slope) * &w_in_norm)
}

/// Independently certify an exact `ell_infinity` one-step transport defect between `b1_transported` and `b2`.
pub fn certify_mlp_step_defect_inf(
    b1_t: &MlpBlock,
    b2: &MlpBlock,
    activation: ActivationKind,
    domain_bound_linf: &Rat,
    input_bound_linf: &Rat,
) -> Rat {
    let d_alpha = (&b1_t.alpha_res - &b2.alpha_res).abs();
    let d_w_in = mat_linf_diff(&b1_t.w_in, &b2.w_in);
    let d_b_in = vec_linf(&vec_sub(&b1_t.b_in, &b2.b_in));
    let d_w_out = mat_linf_diff(&b1_t.w_out, &b2.w_out);
    let d_b_out = vec_linf(&vec_sub(&b1_t.b_out, &b2.b_out));
    let d_b_inp = mat_linf_diff(&b1_t.b_inp, &b2.b_inp);

    let pre1 = &(&mat_inf_op_norm(&b1_t.w_in) * domain_bound_linf) + &vec_linf(&b1_t.b_in);
    let pre2 = &(&mat_inf_op_norm(&b2.w_in) * domain_bound_linf) + &vec_linf(&b2.b_in);
    let m_pre = pre1.max_val(&pre2);
    let c_max = b1_t
        .odd_cubic_coeff
        .abs()
        .max_val(&b2.odd_cubic_coeff.abs());
    let (s_max, l_sigma) = match activation {
        ActivationKind::Relu => (m_pre.clone(), Rat::one()),
        ActivationKind::OddCubic => (
            &m_pre + &(&c_max * &m_pre.pow_u32(3)),
            &Rat::one() + &(&(&Rat::from_i64(3) * &c_max) * &m_pre.pow_u32(2)),
        ),
    };
    let d_c = (&b1_t.odd_cubic_coeff - &b2.odd_cubic_coeff).abs();
    let c_term = match activation {
        ActivationKind::Relu => Rat::zero(),
        ActivationKind::OddCubic => {
            &mat_inf_op_norm(&b1_t.w_out) * &(&d_c * &m_pre.pow_u32(3))
        }
    };

    let t1 = &d_alpha * domain_bound_linf;
    let t2 = &d_w_out * &s_max;
    let t3 = &(&mat_inf_op_norm(&b2.w_out) * &l_sigma)
        * &(&(&d_w_in * domain_bound_linf) + &d_b_in);
    let t4 = &d_b_out + &(&d_b_inp * input_bound_linf);
    &(&(&(&t1 + &t2) + &t3) + &t4) + &c_term
}

/// Exact geometric sum `sum_{j=0}^{t-1} L^j`.
pub fn geometric_error_sum(l: &Rat, t: usize) -> Rat {
    let mut acc = Rat::zero();
    let mut pow = Rat::one();
    for _ in 0..t {
        acc = &acc + &pow;
        pow = &pow * l;
    }
    acc
}

/// Deterministic PRNG (xorshift64*) for reproducible public synthetic circuit fixtures.
pub struct SplitMix64(u64);

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    pub fn next_nonzero_small(&mut self, max_abs: i64) -> i64 {
        let span = (2 * max_abs) as u64;
        let v = (self.next_u64() % span) as i64 - max_abs;
        if v >= 0 {
            v + 1
        } else {
            v
        }
    }
}

/// Deterministically generate a small public synthetic `RecurrentMlpCircuit` with exact dyadic weights.
pub fn generate_synthetic_mlp(
    seed: u64,
    state_dim: usize,
    hidden_dim: usize,
    input_dim: usize,
    schedule: Vec<String>,
    activation: ActivationKind,
    alpha_res: Rat,
    weight_denom: i64,
) -> RecurrentMlpCircuit {
    let mut rng = SplitMix64::new(seed);
    let mut blocks = BTreeMap::new();
    let unique_ids: Vec<String> = {
        let mut seen = Vec::new();
        for s in &schedule {
            if !seen.contains(s) {
                seen.push(s.clone());
            }
        }
        seen
    };
    for bid in unique_ids {
        let mut w_in = vec![vec![Rat::zero(); state_dim]; hidden_dim];
        let mut b_in = vec![Rat::zero(); hidden_dim];
        let mut w_out = vec![vec![Rat::zero(); hidden_dim]; state_dim];
        let mut b_out = vec![Rat::zero(); state_dim];
        let mut b_inp = vec![vec![Rat::zero(); input_dim]; state_dim];
        for i in 0..hidden_dim {
            for j in 0..state_dim {
                // Distinct biased offsets guarantee trivial automorphism stabilizers on generic circuits.
                let num = rng.next_nonzero_small(5) + (if j == 0 { (i as i64 + 1) * 2 } else { 0 });
                w_in[i][j] = Rat::new(num, weight_denom);
            }
            b_in[i] = Rat::new(rng.next_nonzero_small(4) + (i as i64 + 1), weight_denom);
        }
        for r in 0..state_dim {
            for i in 0..hidden_dim {
                w_out[r][i] = Rat::new(rng.next_nonzero_small(4), weight_denom);
            }
            b_out[r] = Rat::new(rng.next_nonzero_small(3), weight_denom);
            for k in 0..input_dim {
                b_inp[r][k] = if r == k {
                    Rat::new(1, 4)
                } else {
                    Rat::new(0, 1)
                };
            }
        }
        blocks.insert(
            bid,
            MlpBlock {
                w_in,
                b_in,
                w_out,
                b_out,
                b_inp,
                alpha_res: alpha_res.clone(),
                odd_cubic_coeff: match activation {
                    ActivationKind::OddCubic => Rat::new(1, 8),
                    ActivationKind::Relu => Rat::zero(),
                },
            },
        );
    }

    let mut e_in = eye(state_dim);
    if input_dim != state_dim {
        e_in = (0..state_dim)
            .map(|r| {
                (0..input_dim)
                    .map(|c| if r == c { Rat::one() } else { Rat::zero() })
                    .collect()
            })
            .collect();
    }
    let r = (0..state_dim)
        .map(|i| Rat::new((i as i64) + 2, 2))
        .collect();

    RecurrentMlpCircuit {
        state_dim,
        hidden_dim,
        input_dim,
        activation,
        schedule,
        blocks,
        e_in,
        r,
        rb: Rat::new(1, 4),
    }
}
