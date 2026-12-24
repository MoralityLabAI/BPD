use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const NUM_OPCODES: usize = 5;

// ── Frozen GAUGE-03 Checkpoint & Sealed Split Data Structures ────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointManifestEntry {
    pub arch: String,
    pub file: String,
    pub init_seed: u64,
    pub model_id: String,
    pub sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointManifest {
    pub models: Vec<CheckpointManifestEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrozenCheckpoint {
    pub model_id: String,
    pub schema: String,
    pub init_seed: u64,
    pub training_split_only: bool,
    pub weights: CheckpointWeights,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointWeights {
    pub arch: String,
    pub state_dim: usize,
    pub input_dim: usize,
    #[serde(rename = "W_ih")]
    pub w_ih: Vec<Vec<f64>>,
    #[serde(rename = "W_hh")]
    pub w_hh: Vec<Vec<f64>>,
    pub b_h: Option<Vec<f64>>,
    pub b_ih: Option<Vec<f64>>,
    pub b_hh: Option<Vec<f64>>,
    pub w_vis: Vec<f64>,
    pub b_vis: f64,
    pub w_del: Vec<f64>,
    pub b_del: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalItem {
    pub root_id: String,
    pub horizon: usize,
    pub seq: Vec<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalHorizonItem {
    pub seq: Vec<usize>,
    pub a_seq: Vec<i64>,
    pub b_seq: Vec<i64>,
    pub b_final: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DarkCounterfactual {
    pub cut_visit: usize,
    pub prefix_a: Vec<usize>,
    pub prefix_b: Vec<usize>,
    pub suffix_short: Vec<usize>,
    pub suffix_long: Vec<usize>,
    pub short_final_a_bits: [i64; 2],
    pub long_final_b_bits: [i64; 2],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalRoot {
    pub root_id: String,
    pub horizons: BTreeMap<String, EvalHorizonItem>,
    pub dark_counterfactual: DarkCounterfactual,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainItem {
    pub root_id: String,
    pub horizon: usize,
    pub seq: Vec<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SealedSplitsBundle {
    pub schema: String,
    pub task: String,
    pub opcodes: Vec<String>,
    pub calibration_split_readout_blind: Vec<CalItem>,
    pub eval_split_fresh_roots: Vec<EvalRoot>,
    pub train_split: Vec<TrainItem>,
}

/// Verify that `calibration_split_readout_blind` in raw JSON has ONLY keys `{"root_id", "horizon", "seq"}`
/// and zero sequence overlap with `train_split` or `eval_split_fresh_roots`.
pub fn load_and_verify_sealed_splits(
    path: &Path,
) -> Result<(SealedSplitsBundle, String, String), String> {
    let raw_bytes = fs::read(path).map_err(|e| format!("read splits failed: {e}"))?;
    let val: Value =
        serde_json::from_slice(&raw_bytes).map_err(|e| format!("parse splits json: {e}"))?;

    // Strict readout-blind schema audit on raw JSON items
    let cal_arr = val["calibration_split_readout_blind"]
        .as_array()
        .ok_or_else(|| "missing calibration_split_readout_blind array".to_string())?;
    let allowed: BTreeSet<&str> = ["root_id", "horizon", "seq"].into_iter().collect();
    for (idx, item) in cal_arr.iter().enumerate() {
        let obj = item
            .as_object()
            .ok_or_else(|| format!("cal item {idx} is not object"))?;
        let keys: BTreeSet<&str> = obj.keys().map(String::as_str).collect();
        if keys != allowed {
            return Err(format!(
                "cal item {idx} violates readout-blind schema: keys={keys:?}"
            ));
        }
    }

    let cal_bytes = serde_json::to_vec(&val["calibration_split_readout_blind"])
        .map_err(|e| e.to_string())?;
    let eval_bytes =
        serde_json::to_vec(&val["eval_split_fresh_roots"]).map_err(|e| e.to_string())?;
    let cal_blake3 = blake3::hash(&cal_bytes).to_hex().to_string();
    let eval_blake3 = blake3::hash(&eval_bytes).to_hex().to_string();
    if cal_blake3 == eval_blake3 {
        return Err("calibration and eval split digests coincide!".to_string());
    }

    let bundle: SealedSplitsBundle =
        serde_json::from_value(val).map_err(|e| format!("typed splits parse: {e}"))?;

    // Disjointness verification on actual sequences
    let cal_seqs: BTreeSet<&Vec<usize>> = bundle
        .calibration_split_readout_blind
        .iter()
        .map(|c| &c.seq)
        .collect();
    for tr in &bundle.train_split {
        if cal_seqs.contains(&tr.seq) {
            return Err("train/cal sequence overlap detected".to_string());
        }
    }
    for ev in &bundle.eval_split_fresh_roots {
        for h in ev.horizons.values() {
            if cal_seqs.contains(&h.seq) {
                return Err("cal/eval sequence overlap detected".to_string());
            }
        }
    }

    Ok((bundle, cal_blake3, eval_blake3))
}

// ── Dense f64 Linear Algebra & Deterministic Jacobi Eigensolver ──────────

pub type MatF = Vec<Vec<f64>>;

pub fn eye_f(n: usize) -> MatF {
    (0..n)
        .map(|i| (0..n).map(|j| if i == j { 1.0 } else { 0.0 }).collect())
        .collect()
}

pub fn symmetrize(m: &MatF) -> MatF {
    let n = m.len();
    let mut out = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            out[i][j] = 0.5 * (m[i][j] + m[j][i]);
        }
    }
    out
}

pub fn mat_t(m: &MatF) -> MatF {
    let r = m.len();
    if r == 0 {
        return Vec::new();
    }
    let c = m[0].len();
    (0..c).map(|j| (0..r).map(|i| m[i][j]).collect()).collect()
}

pub fn mat_mul(a: &MatF, b: &MatF) -> MatF {
    let ra = a.len();
    if ra == 0 {
        return Vec::new();
    }
    let ca = a[0].len();
    let cb = b[0].len();
    let mut out = vec![vec![0.0; cb]; ra];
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

pub fn mat_vec(a: &MatF, x: &[f64]) -> Vec<f64> {
    a.iter()
        .map(|row| row.iter().zip(x.iter()).map(|(u, v)| u * v).sum())
        .collect()
}

pub fn vec_dot(u: &[f64], v: &[f64]) -> f64 {
    u.iter().zip(v.iter()).map(|(a, b)| a * b).sum()
}

pub fn vec_norm(u: &[f64]) -> f64 {
    vec_dot(u, u).sqrt()
}

pub fn mat_max_abs_diff(a: &MatF, b: &MatF) -> f64 {
    let mut best = 0.0f64;
    for (ra, rb) in a.iter().zip(b.iter()) {
        for (&x, &y) in ra.iter().zip(rb.iter()) {
            let d = (x - y).abs();
            if d > best {
                best = d;
            }
        }
    }
    best
}

pub fn mat_inv_f64(m: &MatF) -> Result<MatF, String> {
    let n = m.len();
    let mut aug = vec![vec![0.0; 2 * n]; n];
    for i in 0..n {
        for j in 0..n {
            aug[i][j] = m[i][j];
        }
        aug[i][n + i] = 1.0;
    }
    for col in 0..n {
        let mut piv_row = col;
        let mut best = aug[col][col].abs();
        for r in (col + 1)..n {
            if aug[r][col].abs() > best {
                best = aug[r][col].abs();
                piv_row = r;
            }
        }
        if best <= 1e-15 {
            return Err("singular matrix in mat_inv_f64".to_string());
        }
        if piv_row != col {
            aug.swap(col, piv_row);
        }
        let piv = aug[col][col];
        for j in 0..(2 * n) {
            aug[col][j] /= piv;
        }
        for r in 0..n {
            if r != col {
                let f = aug[r][col];
                if f != 0.0 {
                    for j in 0..(2 * n) {
                        aug[r][j] -= f * aug[col][j];
                    }
                }
            }
        }
    }
    Ok(aug.into_iter().map(|row| row[n..].to_vec()).collect())
}

/// Deterministic Jacobi eigensolver returning `(eigenvalues_descending, eigenvectors_columns)`.
pub fn symmetric_jacobi_eigh(a_in: &MatF) -> (Vec<f64>, MatF) {
    let n = a_in.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut a = symmetrize(a_in);
    let mut v = eye_f(n);
    let max_iters = 250 * n * n + 80;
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
    let mut vecs = vec![vec![0.0; n]; n];
    for (new_c, &(old_c, _)) in pairs.iter().enumerate() {
        for r in 0..n {
            vecs[r][new_c] = v[r][old_c];
        }
    }
    (vals, vecs)
}

pub fn mat_spectral_norm(a: &MatF) -> f64 {
    if a.is_empty() || a[0].is_empty() {
        return 0.0;
    }
    let at = mat_t(a);
    let gram = if a.len() <= a[0].len() {
        mat_mul(a, &at)
    } else {
        mat_mul(&at, a)
    };
    let (eigs, _) = symmetric_jacobi_eigh(&gram);
    eigs.first().copied().unwrap_or(0.0).max(0.0).sqrt()
}

pub fn participation_ratio(eigs: &[f64]) -> f64 {
    let s1: f64 = eigs.iter().map(|&x| x.max(0.0)).sum();
    let s2: f64 = eigs.iter().map(|&x| x.max(0.0).powi(2)).sum();
    if s2 <= 1e-30 {
        0.0
    } else {
        (s1 * s1) / s2
    }
}

/// Deterministic, well-conditioned non-orthogonal exact-dyadic `GL_d` gauge `(G, G_inv)`
/// (shear + anisotropic dyadic scaling) so exact rational & Q16/f64 checks stay crystal clean!
pub fn make_deterministic_nonorthogonal_gauge(d: usize, seed: u64) -> (MatF, MatF) {
    // Upper-triangular shear U with entries in {-1/2, +1/2} on superdiagonal + dyadic diagonal scales D
    // G = D * U, G_inv = U^{-1} * D^{-1}, exact dyadic entries with det != 0 and non-orthogonal!
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15u64;
    let mut next_u64 = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        state
    };
    let mut g = eye_f(d);
    let scales = [2.0, 0.5, 1.0, 2.0, 0.5, 1.0, 2.0, 0.5];
    for i in 0..d {
        let sc = scales[(i + (next_u64() as usize)) % scales.len()];
        g[i][i] = sc;
        if i + 1 < d {
            let sign = if (next_u64() & 1) == 0 { 1.0 } else { -1.0 };
            g[i][i + 1] = sign * 0.5 * sc;
        }
    }
    let g_inv = mat_inv_f64(&g).expect("upper-triangular dyadic gauge is invertible");
    (g, g_inv)
}

// ── FrozenCell: Exact TanhRNN & PyTorch GRUCell Evaluator + Analytical Jacobians ─

#[derive(Clone)]
pub struct FrozenCell {
    pub arch: String,
    pub d: usize,
    pub g: MatF,
    pub g_inv: MatF,
    pub w_vis: Vec<f64>,
    pub b_vis: f64,
    pub w_del: Vec<f64>,
    pub b_del: f64,
    // Base-coordinate weights
    w_ih: MatF,
    w_hh: MatF,
    b_h: Vec<f64>,
    b_ih: Vec<f64>,
    b_hh: Vec<f64>,
}

fn sigmoid(x: f64) -> f64 {
    let xc = x.clamp(-40.0, 40.0);
    1.0 / (1.0 + (-xc).exp())
}

impl FrozenCell {
    pub fn new(weights: &CheckpointWeights, g_opt: Option<(MatF, MatF)>) -> Self {
        let d = weights.state_dim;
        let (g, g_inv) = g_opt.unwrap_or_else(|| (eye_f(d), eye_f(d)));
        let g_inv_t = mat_t(&g_inv);
        let w_vis = mat_vec(&g_inv_t, &weights.w_vis);
        let w_del = mat_vec(&g_inv_t, &weights.w_del);
        Self {
            arch: weights.arch.clone(),
            d,
            g,
            g_inv,
            w_vis,
            b_vis: weights.b_vis,
            w_del,
            b_del: weights.b_del,
            w_ih: weights.w_ih.clone(),
            w_hh: weights.w_hh.clone(),
            b_h: weights.b_h.clone().unwrap_or_default(),
            b_ih: weights.b_ih.clone().unwrap_or_default(),
            b_hh: weights.b_hh.clone().unwrap_or_default(),
        }
    }

    fn base_step_and_jacs(&self, h_base: &[f64], op: usize) -> (Vec<f64>, MatF, MatF) {
        let d = self.d;
        if self.arch == "tanh_rnn" {
            let mut h_next = vec![0.0; d];
            let mut dphi = vec![0.0; d];
            for i in 0..d {
                let pre = vec_dot(&self.w_hh[i], h_base) + self.w_ih[i][op] + self.b_h[i];
                let hn = pre.tanh();
                h_next[i] = hn;
                dphi[i] = 1.0 - hn * hn;
            }
            let mut jh = vec![vec![0.0; d]; d];
            let mut jx = vec![vec![0.0; NUM_OPCODES]; d];
            for i in 0..d {
                for j in 0..d {
                    jh[i][j] = dphi[i] * self.w_hh[i][j];
                }
                for c in 0..NUM_OPCODES {
                    jx[i][c] = dphi[i] * self.w_ih[i][c];
                }
            }
            return (h_next, jh, jx);
        }

        // Exact PyTorch GRUCell step + analytical Jacobians (matches cohort_b_eval.py line-for-line)
        let mut r = vec![0.0; d];
        let mut z = vec![0.0; d];
        let mut u_h = vec![0.0; d];
        let mut n = vec![0.0; d];
        let mut h_next = vec![0.0; d];
        for i in 0..d {
            let gr = self.w_ih[i][op]
                + self.b_ih[i]
                + vec_dot(&self.w_hh[i], h_base)
                + self.b_hh[i];
            let gz = self.w_ih[d + i][op]
                + self.b_ih[d + i]
                + vec_dot(&self.w_hh[d + i], h_base)
                + self.b_hh[d + i];
            r[i] = sigmoid(gr);
            z[i] = sigmoid(gz);
            u_h[i] = vec_dot(&self.w_hh[2 * d + i], h_base) + self.b_hh[2 * d + i];
            let gn = self.w_ih[2 * d + i][op] + self.b_ih[2 * d + i] + r[i] * u_h[i];
            n[i] = gn.tanh();
            h_next[i] = (1.0 - z[i]) * n[i] + z[i] * h_base[i];
        }

        let mut jh = vec![vec![0.0; d]; d];
        let mut jx = vec![vec![0.0; NUM_OPCODES]; d];
        for i in 0..d {
            let dr = r[i] * (1.0 - r[i]);
            let dz = z[i] * (1.0 - z[i]);
            let dn = 1.0 - n[i] * n[i];
            for j in 0..d {
                let dr_dh = dr * self.w_hh[i][j];
                let dz_dh = dz * self.w_hh[d + i][j];
                let dn_dh = dn * (u_h[i] * dr_dh + r[i] * self.w_hh[2 * d + i][j]);
                let diag = if i == j { z[i] } else { 0.0 };
                jh[i][j] = diag + (h_base[i] - n[i]) * dz_dh + (1.0 - z[i]) * dn_dh;
            }
            for c in 0..NUM_OPCODES {
                let dr_dx = dr * self.w_ih[i][c];
                let dz_dx = dz * self.w_ih[d + i][c];
                let dn_dx = dn * (self.w_ih[2 * d + i][c] + u_h[i] * dr_dx);
                jx[i][c] = (h_base[i] - n[i]) * dz_dx + (1.0 - z[i]) * dn_dx;
            }
        }
        (h_next, jh, jx)
    }

    pub fn step(&self, h: &[f64], op: usize) -> (Vec<f64>, MatF, MatF) {
        let h_base = mat_vec(&self.g_inv, h);
        let (hn_base, jh_base, jx_base) = self.base_step_and_jacs(&h_base, op);
        let hn = mat_vec(&self.g, &hn_base);
        let jh = mat_mul(&self.g, &mat_mul(&jh_base, &self.g_inv));
        let jx = mat_mul(&self.g, &jx_base);
        (hn, jh, jx)
    }

    pub fn rollout(&self, seq: &[usize]) -> CellRollout {
        let mut h = vec![0.0; self.d];
        let mut hs = Vec::with_capacity(seq.len());
        let mut jhs = Vec::with_capacity(seq.len());
        let mut jxs = Vec::with_capacity(seq.len());
        let mut vis_logits = Vec::with_capacity(seq.len());
        for &op in seq {
            let (hn, jh, jx) = self.step(&h, op);
            h = hn;
            vis_logits.push(vec_dot(&self.w_vis, &h) + self.b_vis);
            hs.push(h.clone());
            jhs.push(jh);
            jxs.push(jx);
        }
        let del_logit = vec_dot(&self.w_del, hs.last().unwrap()) + self.b_del;
        CellRollout {
            hs,
            jhs,
            jxs,
            vis_logits,
            del_logit,
        }
    }
}

pub struct CellRollout {
    pub hs: Vec<Vec<f64>>,
    pub jhs: Vec<MatF>,
    pub jxs: Vec<MatF>,
    pub vis_logits: Vec<f64>,
    pub del_logit: f64,
}

/// Build delayed observability operator `O_{cut, T}` from 1-indexed `cut_visit` to horizon `T`.
pub fn delayed_obs_operator(
    cell: &FrozenCell,
    jhs: &[MatF],
    cut_visit_1idx: usize,
    include_final_del: bool,
) -> MatF {
    let t_len = jhs.len();
    let mut phi = eye_f(cell.d);
    let mut rows = Vec::new();
    for step_idx in cut_visit_1idx..t_len {
        phi = mat_mul(&jhs[step_idx], &phi);
        let mut row = vec![0.0; cell.d];
        for c in 0..cell.d {
            let mut acc = 0.0;
            for i in 0..cell.d {
                acc += cell.w_vis[i] * phi[i][c];
            }
            row[c] = acc;
        }
        rows.push(row);
    }
    if include_final_del {
        let mut row = vec![0.0; cell.d];
        for c in 0..cell.d {
            let mut acc = 0.0;
            for i in 0..cell.d {
                acc += cell.w_del[i] * phi[i][c];
            }
            row[c] = acc;
        }
        rows.push(row);
    }
    rows
}

// ── Readout-Blind Visit Calibration, Quotient/Support Factor, & Schur Dark Fiber ─

#[derive(Debug, Clone)]
pub struct VisitCalibrationFit {
    pub visit_index: usize,
    pub n_cal: usize,
    pub state_dim: usize,
    pub h_cal: MatF,
    pub mean_h: Vec<f64>,
    pub xc: MatF,
    pub sigma: MatF,
    pub c_reach: MatF,
    pub sigma_supp: MatF,
    pub e_supp: MatF,         // (d, r)
    pub lam_supp: Vec<f64>,   // (r,)
    pub q_cov: Option<MatF>,  // (d, r)
    pub cr_inv_sqrt: Option<MatF>,
    pub eigenspectrum: Vec<f64>,
    pub numerical_rank: usize,
    pub supported_rank: usize,
    pub cond_full: f64,
    pub cond_supp: f64,
    pub effective_dim_pr: f64,
    pub effective_dim_gl_inv: Option<f64>,
    pub maha_cal_q95: f64,
    pub boot_indices: Vec<Vec<usize>>,
}

fn deterministic_boot_indices(n_cal: usize, n_boot: usize, seed: u64) -> Vec<Vec<usize>> {
    let mut st = seed ^ 0xA076_1D64_78BD_642Fu64;
    let mut out = Vec::with_capacity(n_boot);
    for _ in 0..n_boot {
        let mut row = Vec::with_capacity(n_cal);
        for _ in 0..n_cal {
            st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            row.push(((st >> 16) as usize) % n_cal);
        }
        out.push(row);
    }
    out
}

pub fn quantile_sorted(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let pos = q.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

pub fn fit_visit_metric_from_states(
    visit_index: usize,
    h_cal: &MatF,
    c_reach: &MatF,
    rel_support_tol: f64,
    num_rank_tol: f64,
    n_boot: usize,
    boot_seed: u64,
) -> VisitCalibrationFit {
    let n_cal = h_cal.len();
    let d = h_cal[0].len();
    let mut mean_h = vec![0.0; d];
    for row in h_cal {
        for c in 0..d {
            mean_h[c] += row[c];
        }
    }
    for v in &mut mean_h {
        *v /= n_cal as f64;
    }
    let xc: MatF = h_cal
        .iter()
        .map(|row| (0..d).map(|c| row[c] - mean_h[c]).collect())
        .collect();
    let mut sigma = vec![vec![0.0; d]; d];
    let denom = (n_cal - 1) as f64;
    for row in &xc {
        for i in 0..d {
            for j in i..d {
                sigma[i][j] += row[i] * row[j];
            }
        }
    }
    for i in 0..d {
        for j in i..d {
            sigma[i][j] /= denom;
            sigma[j][i] = sigma[i][j];
        }
    }

    let (raw_evals, evecs) = symmetric_jacobi_eigh(&sigma);
    let evals: Vec<f64> = raw_evals.into_iter().map(|x| x.max(0.0)).collect();
    let lam_max = evals[0];
    let lam_min = *evals.last().unwrap();
    let numerical_rank = evals
        .iter()
        .filter(|&&e| e > num_rank_tol * lam_max.max(1e-30))
        .count();
    let cond_full = if numerical_rank == d && lam_min > 1e-30 {
        lam_max / lam_min
    } else {
        f64::INFINITY
    };
    let effective_dim_pr = participation_ratio(&evals);

    // Default Euclidean support fallback
    let mut supp_idx: Vec<usize> = (0..d)
        .filter(|&i| evals[i] > rel_support_tol * lam_max.max(1e-30))
        .collect();
    if supp_idx.is_empty() && lam_max > 0.0 {
        supp_idx.push(0);
    }
    let mut e_cov: MatF = (0..d)
        .map(|r| supp_idx.iter().map(|&c| evecs[r][c]).collect())
        .collect();
    let mut gamma_cov: Vec<f64> = supp_idx.iter().map(|&c| evals[c]).collect();
    let mut sigma_supp_cov = build_e_lam_et(&e_cov, &gamma_cov);
    let mut cov_supp_rank = supp_idx.len();
    let mut cov_cond_supp = if *gamma_cov.last().unwrap_or(&0.0) > 1e-30 {
        gamma_cov[0] / *gamma_cov.last().unwrap()
    } else {
        f64::INFINITY
    };
    let mut q_cov_opt = None;
    let mut cr_inv_sqrt_opt = None;
    let mut d_eff_gl_inv = None;

    // GL_d-invariant reachability-whitened generalized support truncation (matches learned_metric_core.py!)
    let cr_sym = symmetrize(c_reach);
    let (cr_eigs, cr_vecs) = symmetric_jacobi_eigh(&cr_sym);
    let cr_max = cr_eigs.first().copied().unwrap_or(0.0);
    let cr_keep: Vec<usize> = (0..d)
        .filter(|&i| cr_eigs[i] > 1e-10 * cr_max.max(1e-30))
        .collect();
    if cr_keep.len() == d {
        let cr_vt = mat_t(&cr_vecs);
        let mut left_inv = vec![vec![0.0; d]; d];
        let mut left_sq = vec![vec![0.0; d]; d];
        for i in 0..d {
            for j in 0..d {
                let s = cr_eigs[j].sqrt();
                left_inv[i][j] = cr_vecs[i][j] / s;
                left_sq[i][j] = cr_vecs[i][j] * s;
            }
        }
        let cr_inv_sqrt = mat_mul(&left_inv, &cr_vt);
        let cr_sqrt = mat_mul(&left_sq, &cr_vt);
        let w_rel = symmetrize(&mat_mul(&cr_inv_sqrt, &mat_mul(&sigma, &cr_inv_sqrt)));
        let (g_raw, q_vecs) = symmetric_jacobi_eigh(&w_rel);
        let g_vals: Vec<f64> = g_raw.into_iter().map(|x| x.max(0.0)).collect();
        d_eff_gl_inv = Some(participation_ratio(&g_vals));
        let g_max = g_vals[0];
        let mut g_idx: Vec<usize> = (0..d)
            .filter(|&i| g_vals[i] > rel_support_tol * g_max.max(1e-30))
            .collect();
        if g_idx.is_empty() && g_max > 0.0 {
            g_idx.push(0);
        }
        cov_supp_rank = g_idx.len();
        let q_sub: MatF = (0..d)
            .map(|r| g_idx.iter().map(|&c| q_vecs[r][c]).collect())
            .collect();
        gamma_cov = g_idx.iter().map(|&c| g_vals[c]).collect();
        e_cov = mat_mul(&cr_sqrt, &q_sub);
        sigma_supp_cov = build_e_lam_et(&e_cov, &gamma_cov);
        cov_cond_supp = if *gamma_cov.last().unwrap_or(&0.0) > 1e-30 {
            gamma_cov[0] / *gamma_cov.last().unwrap()
        } else {
            f64::INFINITY
        };
        q_cov_opt = Some(q_sub);
        cr_inv_sqrt_opt = Some(cr_inv_sqrt);
    }

    // Calibrated 95% Mahalanobis radius on covariant supported subspace
    let mut maha_vals = Vec::with_capacity(n_cal);
    for row in &xc {
        let coords: Vec<f64> = if let (Some(qc), Some(cis)) = (&q_cov_opt, &cr_inv_sqrt_opt) {
            let z = mat_vec(cis, row);
            let qct = mat_t(qc);
            mat_vec(&qct, &z)
        } else {
            let et = mat_t(&e_cov);
            mat_vec(&et, row)
        };
        let sq: f64 = coords
            .iter()
            .zip(gamma_cov.iter())
            .map(|(&c, &l)| (c * c) / l.max(1e-30))
            .sum();
        maha_vals.push(sq.sqrt());
    }
    maha_vals.sort_by(f64::total_cmp);
    let maha_cal_q95 = quantile_sorted(&maha_vals, 0.95);

    let boot_indices = deterministic_boot_indices(n_cal, n_boot, boot_seed);

    VisitCalibrationFit {
        visit_index,
        n_cal,
        state_dim: d,
        h_cal: h_cal.clone(),
        mean_h,
        xc,
        sigma,
        c_reach: cr_sym,
        sigma_supp: sigma_supp_cov,
        e_supp: e_cov,
        lam_supp: gamma_cov,
        q_cov: q_cov_opt,
        cr_inv_sqrt: cr_inv_sqrt_opt,
        eigenspectrum: evals,
        numerical_rank,
        supported_rank: cov_supp_rank,
        cond_full,
        cond_supp: cov_cond_supp,
        effective_dim_pr,
        effective_dim_gl_inv: d_eff_gl_inv,
        maha_cal_q95,
        boot_indices,
    }
}

pub fn build_e_lam_et(e: &MatF, lam: &[f64]) -> MatF {
    let d = e.len();
    let r = lam.len();
    let mut out = vec![vec![0.0; d]; d];
    for i in 0..d {
        for j in i..d {
            let mut acc = 0.0;
            for k in 0..r {
                acc += e[i][k] * lam[k] * e[j][k];
            }
            out[i][j] = acc;
            out[j][i] = acc;
        }
    }
    out
}

pub fn calibrate_model_readout_blind(
    cell: &FrozenCell,
    cal_items: &[CalItem],
    boot_seed_base: u64,
) -> BTreeMap<usize, VisitCalibrationFit> {
    let mut states_by_v: BTreeMap<usize, Vec<Vec<f64>>> = BTreeMap::new();
    let mut reach_by_v: BTreeMap<usize, Vec<MatF>> = BTreeMap::new();
    for v in 1..=6 {
        states_by_v.insert(v, Vec::new());
        reach_by_v.insert(v, Vec::new());
    }
    for item in cal_items {
        let ro = cell.rollout(&item.seq);
        let mut c_cur = vec![vec![0.0; cell.d]; cell.d];
        for (idx, ((h_t, jh), jx)) in ro
            .hs
            .iter()
            .zip(ro.jhs.iter())
            .zip(ro.jxs.iter())
            .enumerate()
        {
            let v = idx + 1;
            states_by_v.get_mut(&v).unwrap().push(h_t.clone());
            let jh_c_jht = mat_mul(jh, &mat_mul(&c_cur, &mat_t(jh)));
            let jx_jxt = mat_mul(jx, &mat_t(jx));
            let mut next_c = vec![vec![0.0; cell.d]; cell.d];
            for i in 0..cell.d {
                for j in 0..cell.d {
                    next_c[i][j] = 0.5 * (jh_c_jht[i][j] + jh_c_jht[j][i] + jx_jxt[i][j] + jx_jxt[j][i]);
                }
            }
            c_cur = next_c;
            reach_by_v.get_mut(&v).unwrap().push(c_cur.clone());
        }
    }

    let mut fits = BTreeMap::new();
    for v in 1..=6 {
        let hv = &states_by_v[&v];
        let rv = &reach_by_v[&v];
        let mut c_mean = vec![vec![0.0; cell.d]; cell.d];
        let n_r = rv.len() as f64;
        for cm in rv {
            for i in 0..cell.d {
                for j in 0..cell.d {
                    c_mean[i][j] += cm[i][j] / n_r;
                }
            }
        }
        let fit = fit_visit_metric_from_states(
            v,
            hv,
            &c_mean,
            1e-4,
            1e-12,
            200,
            boot_seed_base + v as u64,
        );
        fits.insert(v, fit);
    }
    fits
}

pub struct SchurDarkCov {
    pub degenerate_visible: bool,
    pub visible_var: f64,
    pub sigma_dark: MatF,
    pub annihilation_err: f64,
}

pub fn compute_schur_dark_covariance(sigma: &MatF, c_vis: &[f64]) -> SchurDarkCov {
    let s = symmetrize(sigma);
    let d = s.len();
    let sc = mat_vec(&s, c_vis);
    let vis_var = vec_dot(c_vis, &sc);
    if vis_var <= 1e-12 {
        return SchurDarkCov {
            degenerate_visible: true,
            visible_var: vis_var,
            sigma_dark: vec![vec![0.0; d]; d],
            annihilation_err: 0.0,
        };
    }
    let mut s_dark = vec![vec![0.0; d]; d];
    for i in 0..d {
        for j in 0..d {
            s_dark[i][j] = s[i][j] - (sc[i] * sc[j]) / vis_var;
        }
    }
    let s_dark = symmetrize(&s_dark);
    let c_sdark = mat_vec(&s_dark, c_vis);
    let ann_err = vec_norm(&c_sdark);
    SchurDarkCov {
        degenerate_visible: false,
        visible_var: vis_var,
        sigma_dark: s_dark,
        annihilation_err: ann_err,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContravariantObsCi {
    pub degenerate_visible: bool,
    pub lam_dark_top: f64,
    pub lam_dark_trace: f64,
    pub boot_ci95: [f64; 2],
    pub weyl_radius: f64,
    pub weyl_ci95: [f64; 2],
    pub combined_lam_ci: [f64; 2],
    pub reg_bias_bound: f64,
    pub annihilation_err: f64,
}

pub fn compute_contravariant_dark_observability_ci(
    o_del: &MatF,
    c_vis: &[f64],
    fit: &VisitCalibrationFit,
    blend_alpha: f64,
    alpha: f64,
) -> ContravariantObsCi {
    let d = fit.state_dim;
    let m_out = o_del.len();
    let n_cal = fit.n_cal;

    let mut s_eff = fit.sigma_supp.clone();
    let mut reg_bias_bound = 0.0f64;
    if blend_alpha > 0.0 {
        for i in 0..d {
            for j in 0..d {
                s_eff[i][j] = (1.0 - blend_alpha) * fit.sigma_supp[i][j] + blend_alpha * fit.c_reach[i][j];
            }
        }
        let mut diff = vec![vec![0.0; d]; d];
        for i in 0..d {
            for j in 0..d {
                diff[i][j] = blend_alpha * (fit.c_reach[i][j] - fit.sigma_supp[i][j]);
            }
        }
        let bias_mat = symmetrize(&mat_mul(o_del, &mat_mul(&diff, &mat_t(o_del))));
        let (be, _) = symmetric_jacobi_eigh(&bias_mat);
        reg_bias_bound = be.iter().map(|x| x.abs()).fold(0.0f64, f64::max);
    }

    let schur = compute_schur_dark_covariance(&s_eff, c_vis);
    if schur.degenerate_visible {
        return ContravariantObsCi {
            degenerate_visible: true,
            lam_dark_top: 0.0,
            lam_dark_trace: 0.0,
            boot_ci95: [0.0, 0.0],
            weyl_radius: f64::INFINITY,
            weyl_ci95: [0.0, f64::INFINITY],
            combined_lam_ci: [0.0, f64::INFINITY],
            reg_bias_bound,
            annihilation_err: 0.0,
        };
    }

    let s_out = symmetrize(&mat_mul(o_del, &mat_mul(&schur.sigma_dark, &mat_t(o_del))));
    let (eigs, _) = symmetric_jacobi_eigh(&s_out);
    let lam_top = eigs.first().copied().unwrap_or(0.0).max(0.0);
    let lam_trace: f64 = eigs.iter().map(|&x| x.max(0.0)).sum();

    // GL_d-invariant output-space calibration projections Y_cal = Xc @ O^T, U_cal = Xc @ C^T
    let y_cal: Vec<Vec<f64>> = fit.xc.iter().map(|x| mat_vec(o_del, x)).collect();
    let u_cal: Vec<f64> = fit.xc.iter().map(|x| vec_dot(c_vis, x)).collect();
    let denom = (n_cal - 1) as f64;
    let suu: f64 = u_cal.iter().map(|&u| u * u).sum::<f64>() / denom;
    let mut syu = vec![0.0; m_out];
    for (y, &u) in y_cal.iter().zip(u_cal.iter()) {
        for r in 0..m_out {
            syu[r] += y[r] * u / denom;
        }
    }
    let mut max_res_norm = 0.0f64;
    for (y, &u) in y_cal.iter().zip(u_cal.iter()) {
        let mut sq = 0.0;
        for r in 0..m_out {
            let res = if suu > 1e-12 {
                y[r] - (syu[r] / suu) * u
            } else {
                y[r]
            };
            sq += res * res;
        }
        max_res_norm = max_res_norm.max(sq.sqrt());
    }
    let weyl_radius = (max_res_norm * max_res_norm)
        * (2.0 * ((2.0 * (m_out.max(1) as f64)) / alpha).ln() / (n_cal as f64)).sqrt();

    // Root-level nonparametric bootstrap in invariant output space
    let ctrl_out_opt = if blend_alpha > 0.0 {
        let sc_ctrl = compute_schur_dark_covariance(&fit.c_reach, c_vis);
        Some(symmetrize(&mat_mul(
            o_del,
            &mat_mul(&sc_ctrl.sigma_dark, &mat_t(o_del)),
        )))
    } else {
        None
    };

    let mut boot_lams = Vec::with_capacity(fit.boot_indices.len());
    for idxs in &fit.boot_indices {
        let mut ym = vec![0.0; m_out];
        let mut um = 0.0;
        for &k in idxs {
            for r in 0..m_out {
                ym[r] += y_cal[k][r];
            }
            um += u_cal[k];
        }
        for r in 0..m_out {
            ym[r] /= n_cal as f64;
        }
        um /= n_cal as f64;

        let mut syy_b = vec![vec![0.0; m_out]; m_out];
        let mut syu_b = vec![0.0; m_out];
        let mut suu_b = 0.0;
        for &k in idxs {
            let uc = u_cal[k] - um;
            suu_b += uc * uc;
            for r in 0..m_out {
                let yr = y_cal[k][r] - ym[r];
                syu_b[r] += yr * uc;
                for c in r..m_out {
                    syy_b[r][c] += yr * (y_cal[k][c] - ym[c]);
                }
            }
        }
        suu_b /= denom;
        let inv_u = if suu_b > 1e-12 { 1.0 / suu_b } else { 0.0 };
        let mut sb = vec![vec![0.0; m_out]; m_out];
        for r in 0..m_out {
            for c in r..m_out {
                let mut v = syy_b[r][c] / denom - (syu_b[r] / denom) * (syu_b[c] / denom) * inv_u;
                if let Some(co) = &ctrl_out_opt {
                    v = (1.0 - blend_alpha) * v + blend_alpha * co[r][c];
                }
                sb[r][c] = v;
                sb[c][r] = v;
            }
        }
        let (eb, _) = symmetric_jacobi_eigh(&sb);
        boot_lams.push(eb.first().copied().unwrap_or(0.0).max(0.0));
    }
    boot_lams.sort_by(f64::total_cmp);
    let boot_lo = quantile_sorted(&boot_lams, alpha / 2.0);
    let boot_hi = quantile_sorted(&boot_lams, 1.0 - alpha / 2.0);
    let weyl_lo = (lam_top - weyl_radius).max(0.0);
    let weyl_hi = lam_top + weyl_radius;
    let comb_lo = (boot_lo.min(weyl_lo) - reg_bias_bound).max(0.0);
    let comb_hi = boot_hi.max(weyl_hi) + reg_bias_bound;

    ContravariantObsCi {
        degenerate_visible: false,
        lam_dark_top: lam_top,
        lam_dark_trace: lam_trace,
        boot_ci95: [boot_lo, boot_hi],
        weyl_radius,
        weyl_ci95: [weyl_lo, weyl_hi],
        combined_lam_ci: [comb_lo, comb_hi],
        reg_bias_bound,
        annihilation_err: schur.annihilation_err,
    }
}

pub fn intrinsic_supported_distance_and_leakage(
    delta_h: &[f64],
    fit: &VisitCalibrationFit,
) -> (f64, f64) {
    if let (Some(qc), Some(cis)) = (&fit.q_cov, &fit.cr_inv_sqrt) {
        let z = mat_vec(cis, delta_h);
        let qct = mat_t(qc);
        let c_proj = mat_vec(&qct, &z);
        let z_supp = mat_vec(qc, &c_proj);
        let z_perp: Vec<f64> = z.iter().zip(z_supp.iter()).map(|(a, b)| a - b).collect();
        let maha_sq: f64 = c_proj
            .iter()
            .zip(fit.lam_supp.iter())
            .map(|(&c, &l)| (c * c) / l.max(1e-30))
            .sum();
        let leak_rel = vec_norm(&z_perp) / vec_norm(&z).max(1e-30);
        return (maha_sq.max(0.0).sqrt(), leak_rel);
    }
    let et = mat_t(&fit.e_supp);
    let c_euc = mat_vec(&et, delta_h);
    let dh_supp = mat_vec(&fit.e_supp, &c_euc);
    let dh_perp: Vec<f64> = delta_h
        .iter()
        .zip(dh_supp.iter())
        .map(|(a, b)| a - b)
        .collect();
    let maha_sq: f64 = c_euc
        .iter()
        .zip(fit.lam_supp.iter())
        .map(|(&c, &l)| (c * c) / l.max(1e-30))
        .sum();
    let leak_rel = vec_norm(&dh_perp) / vec_norm(delta_h).max(1e-30);
    (maha_sq.max(0.0).sqrt(), leak_rel)
}

/// Estimate GL_d-invariant local `(L_Sigma, H_Sigma, L_q)` on supported subspace along `suffix_ops`.
pub fn estimate_local_intrinsic_lip_hess(
    cell: &FrozenCell,
    h_start: &[f64],
    suffix_ops: &[usize],
    fit: &VisitCalibrationFit,
    rho: f64,
) -> (f64, f64, f64) {
    let d = fit.state_dim;
    let r = fit.lam_supp.len();
    let mut s_sqrt = vec![vec![0.0; r]; d];
    for i in 0..d {
        for j in 0..r {
            s_sqrt[i][j] = fit.e_supp[i][j] * fit.lam_supp[j].max(1e-30).sqrt();
        }
    }
    let s_pinv_sqrt: MatF = if let (Some(qc), Some(cis)) = (&fit.q_cov, &fit.cr_inv_sqrt) {
        let qct_cis = mat_mul(&mat_t(qc), cis);
        (0..r)
            .map(|j| {
                let inv_s = 1.0 / fit.lam_supp[j].max(1e-30).sqrt();
                (0..d).map(|c| qct_cis[j][c] * inv_s).collect()
            })
            .collect()
    } else {
        (0..r)
            .map(|j| {
                let inv_s = 1.0 / fit.lam_supp[j].max(1e-30).sqrt();
                (0..d).map(|c| fit.e_supp[c][j] * inv_s).collect()
            })
            .collect()
    };

    let mut h_cur = h_start.to_vec();
    let mut l_max = 0.0f64;
    let mut h_max = 0.0f64;
    for &op in suffix_ops {
        let (h_next, j0, _) = cell.step(&h_cur, op);
        let j_int = mat_mul(&s_pinv_sqrt, &mat_mul(&j0, &s_sqrt));
        l_max = l_max.max(mat_spectral_norm(&j_int));
        for j in 0..r.min(4) {
            let hp: Vec<f64> = (0..d).map(|i| h_cur[i] + rho * s_sqrt[i][j]).collect();
            let hm: Vec<f64> = (0..d).map(|i| h_cur[i] - rho * s_sqrt[i][j]).collect();
            let (_, jp, _) = cell.step(&hp, op);
            let (_, jm, _) = cell.step(&hm, op);
            let dp: MatF = (0..d)
                .map(|a| (0..d).map(|b| jp[a][b] - j0[a][b]).collect())
                .collect();
            let dm: MatF = (0..d)
                .map(|a| (0..d).map(|b| jm[a][b] - j0[a][b]).collect())
                .collect();
            let dj_p = mat_spectral_norm(&mat_mul(&s_pinv_sqrt, &mat_mul(&dp, &s_sqrt))) / rho;
            let dj_m = mat_spectral_norm(&mat_mul(&s_pinv_sqrt, &mat_mul(&dm, &s_sqrt))) / rho;
            h_max = h_max.max(dj_p).max(dj_m);
        }
        h_cur = h_next;
    }
    let s_sqrt_t = mat_t(&s_sqrt);
    let l_q = vec_norm(&mat_vec(&s_sqrt_t, &cell.w_vis))
        .max(vec_norm(&mat_vec(&s_sqrt_t, &cell.w_del)));
    (l_max, h_max, l_q)
}

pub fn propagate_nonlinear_rem_over_rho(
    l_m: f64,
    h_m: f64,
    l_q: f64,
    rho: f64,
    steps: usize,
    eps_quant: f64,
    eps_q_quant: f64,
) -> (f64, f64) {
    let mut s = rho;
    let mut r = 0.0;
    let mut sum_sq = 0.0;
    let mut max_step_err = 0.0f64;
    for _ in 0..steps {
        r = l_m * r + 0.5 * h_m * s * s + eps_quant;
        s = l_m * s + eps_quant;
        let step_err = l_q * r + eps_q_quant;
        max_step_err = max_step_err.max(step_err);
        sum_sq += step_err * step_err;
    }
    let r_k = sum_sq.sqrt();
    (r_k / rho.max(1e-30), max_step_err)
}
