use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::circuit::{apply_gauge_to_mlp_block, ActivationKind, MlpBlock};
use crate::rat::{eye, MatQ, Rat};

/// Check that `perm` is a bijection on `0..m`.
pub fn is_valid_permutation(perm: &[usize], m: usize) -> bool {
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

/// Composition `(p o q)(i) = p[q[i]]`.
pub fn compose_perm(p: &[usize], q: &[usize]) -> Vec<usize> {
    assert_eq!(p.len(), q.len());
    (0..q.len()).map(|i| p[q[i]]).collect()
}

pub fn invert_perm(p: &[usize]) -> Vec<usize> {
    let mut inv = vec![0usize; p.len()];
    for (i, &v) in p.iter().enumerate() {
        inv[v] = i;
    }
    inv
}

/// Schreier-Sims stabilizer-chain factored permutation witness (ADS26 Theorem 2.3(3), Eq. 6).
///
/// For `S_m` with base `(0, 1, ..., m-1)` and stabilizer chain
/// `S_m = G^(0) >= G^(1) >= ... >= G^(m) = {id}`, each transversal `T_i` consists of
/// transpositions `swap(i, j)` for `j in i..m`. Every `pi in S_m` factors uniquely as
/// `pi = tau_0 o tau_1 o ... o tau_{m-1}` where `tau_i = swap(i, targets[i])` (`targets[i] >= i`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FactoredPermWitness {
    pub degree: usize,
    /// `targets[i] in i..degree` specifies the unique transversal representative `tau_i = swap(i, targets[i])`.
    pub targets: Vec<usize>,
}

impl FactoredPermWitness {
    /// Sifting procedure (ADS26 Theorem 2.3(3)): factor `perm in S_m` into unique transversal choices.
    pub fn factor(perm: &[usize]) -> Result<Self, String> {
        let m = perm.len();
        if !is_valid_permutation(perm, m) {
            return Err("cannot factor non-bijective permutation".to_string());
        }
        // Start with sigma = perm; at step i, find j >= i with sigma(i) == target, apply tau_i^{-1} on left:
        // Since tau_i = swap(i, k) is an involution, we want (tau_0 o tau_1 o ... o tau_{m-1})(x) == perm(x).
        // Let sigma_0 = perm. For i = 0..m: k = sigma(i) (must be >= i because sigma fixes 0..i),
        // then tau_i = swap(i, k), and replace sigma <- tau_i o sigma so sigma now fixes 0..=i.
        let mut sigma = perm.to_vec();
        let mut targets = Vec::with_capacity(m);
        for i in 0..m {
            let k = sigma[i];
            if k < i || k >= m {
                return Err(format!("sifting invariant violated at step {i}: k={k}"));
            }
            targets.push(k);
            // Apply swap(i, k) on the LEFT of sigma: any x with sigma[x] == i becomes k, and == k becomes i.
            if k != i {
                for val in &mut sigma {
                    if *val == i {
                        *val = k;
                    } else if *val == k {
                        *val = i;
                    }
                }
            }
        }
        Ok(Self { degree: m, targets })
    }

    /// Independently verify transversal membership `i <= targets[i] < degree` and reconstruct `pi`.
    pub fn verify_and_reconstruct(&self) -> Result<Vec<usize>, String> {
        if self.targets.len() != self.degree {
            return Err("factored witness length != degree".to_string());
        }
        for (i, &t) in self.targets.iter().enumerate() {
            if t < i || t >= self.degree {
                return Err(format!(
                    "illegal transversal index at base {i}: target {t} not in [{i}, {})",
                    self.degree
                ));
            }
        }
        // Reconstruct pi = tau_0 o tau_1 o ... o tau_{m-1} starting from identity and applying right-to-left
        // (left multiplication by tau_i swaps values i and targets[i]).
        let mut pi: Vec<usize> = (0..self.degree).collect();
        for i in (0..self.degree).rev() {
            let k = self.targets[i];
            if k != i {
                for val in &mut pi {
                    if *val == i {
                        *val = k;
                    } else if *val == k {
                        *val = i;
                    }
                }
            }
        }
        Ok(pi)
    }
}

/// Factored witness for hyperoctahedral group `B_m = {+/-1}^m rtimes S_m`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FactoredBmWitness {
    pub perm_factor: FactoredPermWitness,
    /// `sign_bits[i] = false` -> `+1`, `true` -> `-1`.
    pub sign_bits: Vec<bool>,
}

impl FactoredBmWitness {
    pub fn factor(perm: &[usize], signs: &[Rat]) -> Result<Self, String> {
        let perm_factor = FactoredPermWitness::factor(perm)?;
        if signs.len() != perm.len() {
            return Err("sign vector length mismatch".to_string());
        }
        let mut sign_bits = Vec::with_capacity(signs.len());
        for s in signs {
            if *s == Rat::one() {
                sign_bits.push(false);
            } else if *s == -Rat::one() {
                sign_bits.push(true);
            } else {
                return Err(format!("non-unit sign '{s}' not in {{-1, +1}}"));
            }
        }
        Ok(Self {
            perm_factor,
            sign_bits,
        })
    }

    pub fn verify_and_reconstruct(&self) -> Result<(Vec<usize>, Vec<Rat>), String> {
        let perm = self.perm_factor.verify_and_reconstruct()?;
        if self.sign_bits.len() != perm.len() {
            return Err("sign_bits length mismatch".to_string());
        }
        let signs = self
            .sign_bits
            .iter()
            .map(|&neg| if neg { -Rat::one() } else { Rat::one() })
            .collect();
        Ok((perm, signs))
    }
}

/// Exact exhaustive finite-group orbit search result over `B_m` (or `S_m` for ReLU unit scales).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExhaustiveOrbitResult {
    pub group_name: String,
    pub group_order: usize,
    pub candidates_checked: usize,
    pub transporter_size: usize,
    pub stabilizer_size: usize,
    pub least_witness: Option<(Vec<usize>, Vec<i8>)>,
    pub elapsed_us: u128,
}

fn next_permutation(a: &mut [usize]) -> bool {
    let n = a.len();
    if n < 2 {
        return false;
    }
    let mut i = n - 2;
    while a[i] >= a[i + 1] {
        if i == 0 {
            return false;
        }
        i -= 1;
    }
    let mut j = n - 1;
    while a[j] <= a[i] {
        j -= 1;
    }
    a.swap(i, j);
    a[i + 1..].reverse();
    true
}

/// Exhaustively enumerate EVERY element of `B_m` (for `OddCubic`) or `S_m` (for `Relu` unit scales)
/// at fixed state gauge `G` (default `I_d`) to compute exact ground-truth transporter & stabilizer sizes.
/// Safe for small `m <= 5` (`|B_4| = 384`, `|B_5| = 3840`).
pub fn exhaustive_search_block_orbit(
    b1: &MlpBlock,
    b2: &MlpBlock,
    activation: ActivationKind,
    g_opt: Option<(&MatQ, &MatQ)>,
) -> ExhaustiveOrbitResult {
    let t0 = std::time::Instant::now();
    let m = b1.b_in.len();
    let d = b1.b_out.len();
    let id = eye(d);
    let (g, g_inv) = g_opt.unwrap_or((&id, &id));

    let sign_masks: usize = match activation {
        ActivationKind::OddCubic => 1usize << m,
        ActivationKind::Relu => 1usize,
    };
    let group_name = match activation {
        ActivationKind::OddCubic => format!("B_{m}"),
        ActivationKind::Relu => format!("S_{m}"),
    };

    let mut perm: Vec<usize> = (0..m).collect();
    let mut candidates_checked = 0usize;
    let mut transporter_size = 0usize;
    let mut stabilizer_size = 0usize;
    let mut least_witness: Option<(Vec<usize>, Vec<i8>)> = None;

    loop {
        for mask in 0..sign_masks {
            candidates_checked += 1;
            let signs_i8: Vec<i8> = (0..m)
                .map(|i| if (mask >> i) & 1 == 1 { -1 } else { 1 })
                .collect();
            let signs_q: Vec<Rat> = signs_i8.iter().map(|&s| Rat::from_i64(s as i64)).collect();

            if let Ok(cand) = apply_gauge_to_mlp_block(b1, activation, g_inv, g, &perm, &signs_q) {
                if cand == *b2 {
                    transporter_size += 1;
                    if least_witness.is_none() {
                        least_witness = Some((perm.clone(), signs_i8.clone()));
                    }
                }
            }
            if let Ok(stab_cand) =
                apply_gauge_to_mlp_block(b1, activation, &id, &id, &perm, &signs_q)
            {
                if stab_cand == *b1 {
                    stabilizer_size += 1;
                }
            }
        }
        if !next_permutation(&mut perm) {
            break;
        }
    }

    ExhaustiveOrbitResult {
        group_name,
        group_order: candidates_checked,
        candidates_checked,
        transporter_size,
        stabilizer_size,
        least_witness,
        elapsed_us: t0.elapsed().as_micros(),
    }
}

/// ADS26 §5.4 Abelian sign-flip consistency cocycle witness in `F_2^m`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AbelianSignCocycle {
    pub width: usize,
    pub local_visit_signs: Vec<Vec<i8>>,
    pub global_sign: Vec<i8>,
    pub tied_pairs: Vec<(usize, usize)>,
}

pub fn verify_abelian_sign_cocycle(cocycle: &AbelianSignCocycle) -> Result<(), Vec<String>> {
    let mut errs = Vec::new();
    if cocycle.width == 0 || cocycle.global_sign.len() != cocycle.width {
        return Err(vec!["abelian_cocycle: invalid width or global_sign".to_string()]);
    }
    if !cocycle.global_sign.iter().all(|&s| s == -1 || s == 1) {
        return Err(vec!["abelian_cocycle: global_sign contains non-unit entry".to_string()]);
    }
    if cocycle.local_visit_signs.is_empty() {
        return Err(vec!["abelian_cocycle: missing local_visit_signs".to_string()]);
    }
    for (t, v) in cocycle.local_visit_signs.iter().enumerate() {
        if v.len() != cocycle.width || !v.iter().all(|&s| s == -1 || s == 1) {
            return Err(vec![format!("abelian_cocycle: invalid local sign vector at visit {t}")]);
        }
    }
    for &(i, j) in &cocycle.tied_pairs {
        if i >= cocycle.local_visit_signs.len() || j >= cocycle.local_visit_signs.len() {
            return Err(vec![format!("abelian_cocycle: tied pair ({i},{j}) out of range")]);
        }
        if cocycle.local_visit_signs[i] != cocycle.local_visit_signs[j] {
            errs.push(format!(
                "abelian_cocycle: F_2^m holonomy mismatch between tied visits {i} and {j}"
            ));
        }
        if cocycle.local_visit_signs[i] != cocycle.global_sign {
            errs.push(format!(
                "abelian_cocycle: visit {i} sign vector disagrees with global diagonal sign"
            ));
        }
    }
    if errs.is_empty() {
        Ok(())
    } else {
        Err(errs)
    }
}

/// ADS26 §5.5 Lemma 5.15 (Eq. 12) Nonabelian Scott factor-isomorphism graph edge.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScottEdge {
    pub src: String,
    pub dst: String,
    pub theta_x: Vec<usize>,
    pub theta_y: Vec<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScottFactorGraph {
    pub degree: usize,
    pub factor_assignments: BTreeMap<String, Vec<usize>>,
    pub edges: Vec<ScottEdge>,
}

pub fn verify_scott_factor_graph(graph: &ScottFactorGraph) -> Result<(), Vec<String>> {
    if graph.degree < 2 {
        return Err(vec!["scott_graph: degree must be >= 2".to_string()]);
    }
    for (fid, perm) in &graph.factor_assignments {
        if !is_valid_permutation(perm, graph.degree) {
            return Err(vec![format!(
                "scott_graph: factor '{fid}' assignment is not a valid permutation in S_{}",
                graph.degree
            )]);
        }
    }
    let mut errs = Vec::new();
    for (idx, edge) in graph.edges.iter().enumerate() {
        let Some(g_src) = graph.factor_assignments.get(&edge.src) else {
            errs.push(format!("scott_graph: edge {idx} unknown src '{}'", edge.src));
            continue;
        };
        let Some(g_dst) = graph.factor_assignments.get(&edge.dst) else {
            errs.push(format!("scott_graph: edge {idx} unknown dst '{}'", edge.dst));
            continue;
        };
        if !is_valid_permutation(&edge.theta_x, graph.degree)
            || !is_valid_permutation(&edge.theta_y, graph.degree)
        {
            errs.push(format!("scott_graph: edge {idx} has non-bijective isomorphism"));
            continue;
        }
        let lhs = compose_perm(g_dst, &edge.theta_x);
        let rhs = compose_perm(&edge.theta_y, g_src);
        if lhs != rhs {
            errs.push(format!(
                "scott_graph: nonabelian cycle inconsistency on edge {idx} ({}->{}): g_dst o theta_x = {:?} != {:?} = theta_y o g_src",
                edge.src, edge.dst, lhs, rhs
            ));
        }
    }
    if errs.is_empty() {
        Ok(())
    } else {
        Err(errs)
    }
}
