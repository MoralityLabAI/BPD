use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::circuit::{
    apply_gauge_to_mlp_block, apply_pknt_gauge, blake3_circuit, blake3_domain_hex,
    canonical_json_bytes, certify_mlp_lipschitz_inf, certify_mlp_step_defect_inf,
    geometric_error_sum, validate_mlp_shapes, validate_pknt_shapes, ActivationKind, CircuitSpec,
    PkntAttentionCircuit, RecurrentMlpCircuit, StateSubgroup,
};
use crate::group::{
    is_valid_permutation, verify_abelian_sign_cocycle, verify_scott_factor_graph,
    AbelianSignCocycle, FactoredPermWitness, ScottFactorGraph,
};
use crate::rat::{
    eye, mat_linf_diff, mat_mul, mat_shape, mat_transpose, mat_vec, vec_l1, vec_sub, MatQ, Rat,
    VecQ,
};

pub const STATEMENT_SCHEMA_VERSION: &str = "gauge-whir-01/statement-contract/v1";
pub const DOMAIN_STATEMENT: &str = "GAUGE-WHIR-01/STATEMENT/V1";
pub const DOMAIN_METADATA: &str = "GAUGE-WHIR-01/METADATA/V1";
pub const DOMAIN_WITNESS: &str = "GAUGE-WHIR-01/WITNESS/V1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum Verdict {
    AcceptExact,
    AcceptApproxMarginSafe,
    UnknownMarginUnresolved,
    Reject,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProofMode {
    Exact,
    Approx,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApproxSpec {
    pub claimed_eps_0: Rat,
    pub claimed_eps_step: Rat,
    pub claimed_eps_readout: Rat,
    pub claimed_lipschitz: Rat,
    pub domain_bound_linf: Rat,
    pub input_bound_linf: Rat,
    pub decision_margin: Rat,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HashBoundMetadata {
    pub fixture_id: String,
    pub description: String,
    pub provenance: String,
    pub non_claim_tag: String,
}

impl HashBoundMetadata {
    pub fn blake3_hex(&self) -> String {
        blake3_domain_hex(DOMAIN_METADATA, &canonical_json_bytes(self))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PublicStatement {
    pub schema_version: String,
    pub fixture_id: String,
    pub mode: ProofMode,
    pub state_subgroup: StateSubgroup,
    pub circuit_1_blake3: String,
    pub circuit_2_blake3: String,
    pub approx_spec: Option<ApproxSpec>,
    pub metadata_blake3: String,
}

impl PublicStatement {
    pub fn blake3_hex(&self) -> String {
        blake3_domain_hex(DOMAIN_STATEMENT, &canonical_json_bytes(self))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisitBlockGauge {
    pub perm: Vec<usize>,
    /// Optional Schreier-Sims stabilizer-chain factored representation (ADS26 Theorem 2.3(3)).
    pub factored_perm: Option<FactoredPermWitness>,
    pub scales: VecQ,
    /// Optional PKNT attention rescalings `(alpha, beta)`.
    pub alpha: Option<Rat>,
    pub beta: Option<Rat>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GaugeWitness {
    pub state_gauges: Vec<MatQ>,
    pub state_gauge_inverses: Vec<MatQ>,
    pub visit_block_gauges: Vec<VisitBlockGauge>,
    pub abelian_cocycle: Option<AbelianSignCocycle>,
    pub scott_factor_graph: Option<ScottFactorGraph>,
}

impl GaugeWitness {
    pub fn blake3_hex(&self) -> String {
        blake3_domain_hex(DOMAIN_WITNESS, &canonical_json_bytes(self))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CertifiedApproxBounds {
    pub certified_lipschitz: Rat,
    pub certified_eps_0: Rat,
    pub certified_eps_step: Rat,
    pub certified_eps_readout: Rat,
    pub certified_final_state_error: Rat,
    pub certified_final_readout_error: Rat,
    pub decision_margin: Rat,
    pub margin_cleared: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClassicalVerificationReport {
    pub verdict: Verdict,
    pub commitment_integrity_ok: bool,
    pub structural_orbit_ok: bool,
    pub tied_visit_consistency_ok: bool,
    pub factored_witness_checked: bool,
    pub approx_bounds: Option<CertifiedApproxBounds>,
    pub reasons: Vec<String>,
    pub verify_elapsed_us: u128,
}

fn check_matrix_inverse(g: &MatQ, g_inv: &MatQ, d: usize) -> bool {
    if mat_shape(g) != Some((d, d)) || mat_shape(g_inv) != Some((d, d)) {
        return false;
    }
    let id = eye(d);
    mat_mul(g, g_inv) == id && mat_mul(g_inv, g) == id
}

fn check_state_subgroup(g: &MatQ, subgroup: StateSubgroup, d: usize) -> bool {
    match subgroup {
        StateSubgroup::Gl => true,
        StateSubgroup::Orthogonal => mat_mul(&mat_transpose(g), g) == eye(d),
        StateSubgroup::SignedPerm => {
            for row in g {
                let nz: Vec<&Rat> = row.iter().filter(|x| !x.is_zero()).collect();
                if nz.len() != 1 || nz[0].abs() != Rat::one() {
                    return false;
                }
            }
            for col in 0..d {
                let nz: Vec<&Rat> = (0..d)
                    .map(|r| &g[r][col])
                    .filter(|x| !x.is_zero())
                    .collect();
                if nz.len() != 1 || nz[0].abs() != Rat::one() {
                    return false;
                }
            }
            true
        }
    }
}

fn check_scales_legal(scales: &[Rat], m: usize, activation: ActivationKind) -> Result<(), String> {
    if scales.len() != m {
        return Err(format!("scales length {} != {m}", scales.len()));
    }
    for (j, s) in scales.iter().enumerate() {
        match activation {
            ActivationKind::OddCubic => {
                if *s != Rat::one() && *s != -Rat::one() {
                    return Err(format!("illegal odd-activation sign at unit {j}: {s}"));
                }
            }
            ActivationKind::Relu => {
                if !s.is_pos() {
                    return Err(format!("illegal non-positive ReLU scale at unit {j}: {s}"));
                }
            }
        }
    }
    Ok(())
}

/// Independent, fail-closed classical CPU reference verifier (Phase 2).
pub fn verify_classical(
    statement: &PublicStatement,
    metadata: &HashBoundMetadata,
    c1: &CircuitSpec,
    c2: &CircuitSpec,
    witness: &GaugeWitness,
) -> ClassicalVerificationReport {
    let t0 = std::time::Instant::now();
    let mut reasons = Vec::new();

    if statement.schema_version != STATEMENT_SCHEMA_VERSION {
        reasons.push(format!(
            "unsupported statement schema_version '{}'",
            statement.schema_version
        ));
    }

    // Layer 1: Commitment integrity checks (strictly separated from semantic validity)
    let c1_digest = blake3_circuit(c1);
    let c2_digest = blake3_circuit(c2);
    let meta_digest = metadata.blake3_hex();
    let commitment_integrity_ok = c1_digest == statement.circuit_1_blake3
        && c2_digest == statement.circuit_2_blake3
        && meta_digest == statement.metadata_blake3;
    if c1_digest != statement.circuit_1_blake3 {
        reasons.push("circuit_1 BLAKE3 digest mismatch".to_string());
    }
    if c2_digest != statement.circuit_2_blake3 {
        reasons.push("circuit_2 BLAKE3 digest mismatch".to_string());
    }
    if meta_digest != statement.metadata_blake3 {
        reasons.push("metadata BLAKE3 digest mismatch".to_string());
    }

    // Optional ADS26 §5.4 Abelian cocycle & §5.5 Scott factor graph checks
    let mut cocycle_ok = true;
    if let Some(coc) = &witness.abelian_cocycle {
        if let Err(mut errs) = verify_abelian_sign_cocycle(coc) {
            cocycle_ok = false;
            reasons.append(&mut errs);
        }
    }
    if let Some(sg) = &witness.scott_factor_graph {
        if let Err(mut errs) = verify_scott_factor_graph(sg) {
            cocycle_ok = false;
            reasons.append(&mut errs);
        }
    }

    match (c1, c2) {
        (CircuitSpec::RecurrentMlpV1(m1), CircuitSpec::RecurrentMlpV1(m2)) => {
            verify_mlp_pair(
                statement,
                m1,
                m2,
                witness,
                commitment_integrity_ok,
                cocycle_ok,
                reasons,
                t0,
            )
        }
        (CircuitSpec::Pknt3AttentionV1(p1), CircuitSpec::Pknt3AttentionV1(p2)) => {
            verify_pknt_pair(
                statement,
                p1,
                p2,
                witness,
                commitment_integrity_ok,
                cocycle_ok,
                reasons,
                t0,
            )
        }
        _ => {
            reasons.push("circuit_1 and circuit_2 have mismatched families".to_string());
            ClassicalVerificationReport {
                verdict: Verdict::Reject,
                commitment_integrity_ok,
                structural_orbit_ok: false,
                tied_visit_consistency_ok: false,
                factored_witness_checked: false,
                approx_bounds: None,
                reasons,
                verify_elapsed_us: t0.elapsed().as_micros(),
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_mlp_pair(
    statement: &PublicStatement,
    c1: &RecurrentMlpCircuit,
    c2: &RecurrentMlpCircuit,
    witness: &GaugeWitness,
    commitment_integrity_ok: bool,
    cocycle_ok: bool,
    mut reasons: Vec<String>,
    t0: std::time::Instant,
) -> ClassicalVerificationReport {
    if let Err(e) = validate_mlp_shapes(c1) {
        reasons.push(format!("circuit_1 invalid: {e}"));
    }
    if let Err(e) = validate_mlp_shapes(c2) {
        reasons.push(format!("circuit_2 invalid: {e}"));
    }
    if c1.state_dim != c2.state_dim
        || c1.hidden_dim != c2.hidden_dim
        || c1.input_dim != c2.input_dim
        || c1.activation != c2.activation
        || c1.schedule != c2.schedule
    {
        reasons.push("architecture shape/activation/schedule mismatch".to_string());
    }

    let t_visits = c1.schedule.len();
    let d = c1.state_dim;
    let m = c1.hidden_dim;

    if witness.state_gauges.len() != t_visits + 1
        || witness.state_gauge_inverses.len() != t_visits + 1
    {
        reasons.push(format!(
            "expected {} state gauges/inverses, got {}/{}",
            t_visits + 1,
            witness.state_gauges.len(),
            witness.state_gauge_inverses.len()
        ));
    }
    if witness.visit_block_gauges.len() != t_visits {
        reasons.push(format!(
            "expected {t_visits} visit block gauges, got {}",
            witness.visit_block_gauges.len()
        ));
    }

    if !reasons.is_empty() && witness.state_gauges.len() != t_visits + 1 {
        return ClassicalVerificationReport {
            verdict: Verdict::Reject,
            commitment_integrity_ok,
            structural_orbit_ok: false,
            tied_visit_consistency_ok: false,
            factored_witness_checked: false,
            approx_bounds: None,
            reasons,
            verify_elapsed_us: t0.elapsed().as_micros(),
        };
    }

    // 1. State gauge membership (invertibility + declared subgroup)
    let mut group_legal = true;
    for t in 0..=t_visits {
        if !check_matrix_inverse(&witness.state_gauges[t], &witness.state_gauge_inverses[t], d) {
            group_legal = false;
            reasons.push(format!("state gauge G_{t} is not invertible against G_{t}_inv"));
        } else if !check_state_subgroup(&witness.state_gauges[t], statement.state_subgroup, d) {
            group_legal = false;
            reasons.push(format!(
                "state gauge G_{t} violates declared subgroup {:?}",
                statement.state_subgroup
            ));
        }
    }

    // 2. Per-visit internal symmetry legality (and optional Schreier-Sims factored witness check)
    let mut factored_checked = false;
    for t in 0..t_visits {
        let vg = &witness.visit_block_gauges[t];
        if !is_valid_permutation(&vg.perm, m) {
            group_legal = false;
            reasons.push(format!("visit {t} permutation is not a bijection on 0..{m}"));
        }
        if let Some(fw) = &vg.factored_perm {
            factored_checked = true;
            match fw.verify_and_reconstruct() {
                Ok(reconstructed) => {
                    if reconstructed != vg.perm {
                        group_legal = false;
                        reasons.push(format!(
                            "visit {t} factored transversal witness reconstructs {:?} != {:?}",
                            reconstructed, vg.perm
                        ));
                    }
                }
                Err(e) => {
                    group_legal = false;
                    reasons.push(format!("visit {t} invalid factored transversal witness: {e}"));
                }
            }
        }
        if let Err(e) = check_scales_legal(&vg.scales, m, c1.activation) {
            group_legal = false;
            reasons.push(format!("visit {t}: {e}"));
        }
    }

    // 3. Tied-visit diagonal consistency (ADS26 §5.3 ListIso diagonal subgroup)
    let mut tied_consistent = cocycle_ok;
    let mut first_visit_for_block: BTreeMap<&str, usize> = BTreeMap::new();
    for (t, bid) in c1.schedule.iter().enumerate() {
        if let Some(&t0_idx) = first_visit_for_block.get(bid.as_str()) {
            let vg0 = &witness.visit_block_gauges[t0_idx];
            let vgt = &witness.visit_block_gauges[t];
            if vg0.perm != vgt.perm || vg0.scales != vgt.scales {
                tied_consistent = false;
                reasons.push(format!(
                    "diagonal consistency violation on shared block '{bid}': visit {t} internal gauge != visit {t0_idx}"
                ));
            }
            if witness.state_gauges[t] != witness.state_gauges[t0_idx]
                || witness.state_gauges[t + 1] != witness.state_gauges[t0_idx + 1]
            {
                tied_consistent = false;
                reasons.push(format!(
                    "diagonal consistency violation on shared block '{bid}': visit {t} state boundary gauges != visit {t0_idx}"
                ));
            }
        } else {
            first_visit_for_block.insert(bid.as_str(), t);
        }
        // Residual skip commutation check: if alpha_res != 0, G_{t+1} == G_t required for exact scalar skip
        if let Some(blk) = c1.blocks.get(bid) {
            if !blk.alpha_res.is_zero() && witness.state_gauges[t] != witness.state_gauges[t + 1] {
                tied_consistent = false;
                reasons.push(format!(
                    "visit {t} residual skip alpha_res != 0 requires G_{t} == G_{}",
                    t + 1
                ));
            }
        }
    }

    if !group_legal {
        return ClassicalVerificationReport {
            verdict: Verdict::Reject,
            commitment_integrity_ok,
            structural_orbit_ok: false,
            tied_visit_consistency_ok: tied_consistent,
            factored_witness_checked: factored_checked,
            approx_bounds: None,
            reasons,
            verify_elapsed_us: t0.elapsed().as_micros(),
        };
    }

    // 4. Local per-visit transport & interface anchoring
    match statement.mode {
        ProofMode::Exact => {
            let mut local_transport_ok = true;
            // Input anchoring: E_in_2 == G_0 E_in_1
            let g0_e1 = mat_mul(&witness.state_gauges[0], &c1.e_in);
            if g0_e1 != c2.e_in {
                local_transport_ok = false;
                reasons.push("exact input anchoring failed: G_0 * E_in_1 != E_in_2".to_string());
            }
            // Readout anchoring at every visit t = 0..=T: G_t^T * r_2 == r_1 and rb_2 == rb_1
            for t in 0..=t_visits {
                let gt_t_r2 = mat_vec(&mat_transpose(&witness.state_gauges[t]), &c2.r);
                if gt_t_r2 != c1.r {
                    local_transport_ok = false;
                    reasons.push(format!(
                        "exact readout anchoring failed at visit {t}: G_{t}^T r_2 != r_1"
                    ));
                }
            }
            if c1.rb != c2.rb {
                local_transport_ok = false;
                reasons.push("exact readout bias rb_1 != rb_2".to_string());
            }
            // Per-visit block parameter transport
            for t in 0..t_visits {
                let bid = &c1.schedule[t];
                let vg = &witness.visit_block_gauges[t];
                match apply_gauge_to_mlp_block(
                    &c1.blocks[bid],
                    c1.activation,
                    &witness.state_gauge_inverses[t],
                    &witness.state_gauges[t + 1],
                    &vg.perm,
                    &vg.scales,
                ) {
                    Ok(transported) => {
                        if transported != c2.blocks[bid] {
                            local_transport_ok = false;
                            reasons.push(format!(
                                "exact parameter transport mismatch on visit {t} (block '{bid}')"
                            ));
                        }
                    }
                    Err(e) => {
                        local_transport_ok = false;
                        reasons.push(format!("visit {t} transport error: {e}"));
                    }
                }
            }

            let verdict = if commitment_integrity_ok
                && group_legal
                && local_transport_ok
                && tied_consistent
                && reasons.is_empty()
            {
                Verdict::AcceptExact
            } else {
                Verdict::Reject
            };
            ClassicalVerificationReport {
                verdict,
                commitment_integrity_ok,
                structural_orbit_ok: group_legal && local_transport_ok,
                tied_visit_consistency_ok: tied_consistent,
                factored_witness_checked: factored_checked,
                approx_bounds: None,
                reasons,
                verify_elapsed_us: t0.elapsed().as_micros(),
            }
        }
        ProofMode::Approx => {
            let Some(spec) = &statement.approx_spec else {
                reasons.push("approx mode requires approx_spec".to_string());
                return ClassicalVerificationReport {
                    verdict: Verdict::Reject,
                    commitment_integrity_ok,
                    structural_orbit_ok: false,
                    tied_visit_consistency_ok: tied_consistent,
                    factored_witness_checked: factored_checked,
                    approx_bounds: None,
                    reasons,
                    verify_elapsed_us: t0.elapsed().as_micros(),
                };
            };
            if spec.domain_bound_linf.is_neg()
                || spec.input_bound_linf.is_neg()
                || !spec.decision_margin.is_pos()
            {
                reasons.push("invalid approx_spec bounds/margin".to_string());
                return ClassicalVerificationReport {
                    verdict: Verdict::Reject,
                    commitment_integrity_ok,
                    structural_orbit_ok: false,
                    tied_visit_consistency_ok: tied_consistent,
                    factored_witness_checked: factored_checked,
                    approx_bounds: None,
                    reasons,
                    verify_elapsed_us: t0.elapsed().as_micros(),
                };
            }

            // Independently certify initial, step, readout defects and Lipschitz constant
            let g0_e1 = mat_mul(&witness.state_gauges[0], &c1.e_in);
            let cert_eps_0 = &mat_linf_diff(&g0_e1, &c2.e_in) * &spec.input_bound_linf;

            let mut cert_l = Rat::zero();
            let mut cert_eps_step = Rat::zero();
            for t in 0..t_visits {
                let bid = &c1.schedule[t];
                let vg = &witness.visit_block_gauges[t];
                let b1_t = match apply_gauge_to_mlp_block(
                    &c1.blocks[bid],
                    c1.activation,
                    &witness.state_gauge_inverses[t],
                    &witness.state_gauges[t + 1],
                    &vg.perm,
                    &vg.scales,
                ) {
                    Ok(b) => b,
                    Err(e) => {
                        reasons.push(format!("approx transport error at visit {t}: {e}"));
                        return ClassicalVerificationReport {
                            verdict: Verdict::Reject,
                            commitment_integrity_ok,
                            structural_orbit_ok: false,
                            tied_visit_consistency_ok: tied_consistent,
                            factored_witness_checked: factored_checked,
                            approx_bounds: None,
                            reasons,
                            verify_elapsed_us: t0.elapsed().as_micros(),
                        };
                    }
                };
                let l_t = certify_mlp_lipschitz_inf(
                    &c2.blocks[bid],
                    c2.activation,
                    &spec.domain_bound_linf,
                );
                let eps_t = certify_mlp_step_defect_inf(
                    &b1_t,
                    &c2.blocks[bid],
                    c2.activation,
                    &spec.domain_bound_linf,
                    &spec.input_bound_linf,
                );
                cert_l = cert_l.max_val(&l_t);
                cert_eps_step = cert_eps_step.max_val(&eps_t);
            }

            let mut cert_eps_q = (&c1.rb - &c2.rb).abs();
            for t in 0..=t_visits {
                let gt_t_r2 = mat_vec(&mat_transpose(&witness.state_gauges[t]), &c2.r);
                let dr = vec_l1(&vec_sub(&gt_t_r2, &c1.r));
                let q_err = &(&dr * &spec.domain_bound_linf) + &(&c1.rb - &c2.rb).abs();
                cert_eps_q = cert_eps_q.max_val(&q_err);
            }

            // Never trust prover-claimed bounds if understated!
            let mut claims_honest = true;
            if spec.claimed_lipschitz < cert_l {
                claims_honest = false;
                reasons.push(format!(
                    "prover understated Lipschitz constant: claimed {} < certified {}",
                    spec.claimed_lipschitz, cert_l
                ));
            }
            if spec.claimed_eps_0 < cert_eps_0 {
                claims_honest = false;
                reasons.push(format!(
                    "prover understated eps_0: claimed {} < certified {}",
                    spec.claimed_eps_0, cert_eps_0
                ));
            }
            if spec.claimed_eps_step < cert_eps_step {
                claims_honest = false;
                reasons.push(format!(
                    "prover understated eps_step: claimed {} < certified {}",
                    spec.claimed_eps_step, cert_eps_step
                ));
            }
            if spec.claimed_eps_readout < cert_eps_q {
                claims_honest = false;
                reasons.push(format!(
                    "prover understated eps_readout: claimed {} < certified {}",
                    spec.claimed_eps_readout, cert_eps_q
                ));
            }

            let l_pow_t = cert_l.pow_u32(t_visits as u32);
            let geom = geometric_error_sum(&cert_l, t_visits);
            let final_state_err = &(&l_pow_t * &cert_eps_0) + &(&cert_eps_step * &geom);
            let r2_dual_norm = vec_l1(&c2.r);
            let final_readout_err = &(&r2_dual_norm * &final_state_err) + &cert_eps_q;
            let margin_cleared = final_readout_err < spec.decision_margin;

            let approx_bounds = CertifiedApproxBounds {
                certified_lipschitz: cert_l,
                certified_eps_0: cert_eps_0,
                certified_eps_step: cert_eps_step,
                certified_eps_readout: cert_eps_q,
                certified_final_state_error: final_state_err,
                certified_final_readout_error: final_readout_err.clone(),
                decision_margin: spec.decision_margin.clone(),
                margin_cleared,
            };

            let verdict = if !commitment_integrity_ok || !tied_consistent || !claims_honest {
                Verdict::Reject
            } else if margin_cleared {
                Verdict::AcceptApproxMarginSafe
            } else {
                reasons.push(format!(
                    "certified readout bound {} >= decision margin {}: conservatively abstaining (UNKNOWN)",
                    final_readout_err, spec.decision_margin
                ));
                Verdict::UnknownMarginUnresolved
            };

            ClassicalVerificationReport {
                verdict,
                commitment_integrity_ok,
                structural_orbit_ok: group_legal && claims_honest,
                tied_visit_consistency_ok: tied_consistent,
                factored_witness_checked: factored_checked,
                approx_bounds: Some(approx_bounds),
                reasons,
                verify_elapsed_us: t0.elapsed().as_micros(),
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_pknt_pair(
    statement: &PublicStatement,
    c1: &PkntAttentionCircuit,
    c2: &PkntAttentionCircuit,
    witness: &GaugeWitness,
    commitment_integrity_ok: bool,
    cocycle_ok: bool,
    mut reasons: Vec<String>,
    t0: std::time::Instant,
) -> ClassicalVerificationReport {
    if let Err(e) = validate_pknt_shapes(c1) {
        reasons.push(format!("pknt c1 invalid: {e}"));
    }
    if let Err(e) = validate_pknt_shapes(c2) {
        reasons.push(format!("pknt c2 invalid: {e}"));
    }
    if c1.horizon != c2.horizon {
        reasons.push("pknt horizon mismatch".to_string());
    }
    let t_visits = c1.horizon;
    if witness.state_gauges.len() != t_visits + 1
        || witness.state_gauge_inverses.len() != t_visits + 1
        || witness.visit_block_gauges.len() != t_visits
    {
        reasons.push("pknt witness length mismatch for horizon".to_string());
        return ClassicalVerificationReport {
            verdict: Verdict::Reject,
            commitment_integrity_ok,
            structural_orbit_ok: false,
            tied_visit_consistency_ok: false,
            factored_witness_checked: false,
            approx_bounds: None,
            reasons,
            verify_elapsed_us: t0.elapsed().as_micros(),
        };
    }

    let mut group_legal = true;
    let mut factored_checked = false;
    for t in 0..=t_visits {
        if !check_matrix_inverse(&witness.state_gauges[t], &witness.state_gauge_inverses[t], 2) {
            group_legal = false;
            reasons.push(format!("pknt G_{t} not invertible"));
        } else if !check_state_subgroup(&witness.state_gauges[t], statement.state_subgroup, 2) {
            group_legal = false;
            reasons.push(format!(
                "pknt G_{t} violates subgroup {:?}",
                statement.state_subgroup
            ));
        }
    }

    let mut tied_consistent = cocycle_ok;
    for t in 0..t_visits {
        let vg = &witness.visit_block_gauges[t];
        if !is_valid_permutation(&vg.perm, 6) {
            group_legal = false;
            reasons.push(format!("pknt visit {t} perm not in S_6"));
        }
        if let Some(fw) = &vg.factored_perm {
            factored_checked = true;
            match fw.verify_and_reconstruct() {
                Ok(rec) if rec == vg.perm => {}
                Ok(_) => {
                    group_legal = false;
                    reasons.push(format!("pknt visit {t} factored perm mismatch"));
                }
                Err(e) => {
                    group_legal = false;
                    reasons.push(format!("pknt visit {t} invalid factored perm: {e}"));
                }
            }
        }
        if let Err(e) = check_scales_legal(&vg.scales, 6, ActivationKind::OddCubic) {
            group_legal = false;
            reasons.push(format!("pknt visit {t}: {e}"));
        }
        if vg.alpha.as_ref().map_or(true, Rat::is_zero)
            || vg.beta.as_ref().map_or(true, Rat::is_zero)
        {
            group_legal = false;
            reasons.push(format!("pknt visit {t} requires nonzero alpha and beta"));
        }
        if t > 0 {
            let v0 = &witness.visit_block_gauges[0];
            if vg.perm != v0.perm
                || vg.scales != v0.scales
                || vg.alpha != v0.alpha
                || vg.beta != v0.beta
                || witness.state_gauges[t] != witness.state_gauges[0]
            {
                tied_consistent = false;
                reasons.push(format!(
                    "pknt diagonal consistency violation at visit {t} != visit 0"
                ));
            }
        }
        if witness.state_gauges[t + 1] != witness.state_gauges[t] {
            tied_consistent = false;
            reasons.push(format!(
                "pknt tied residual requires G_{} == G_{t}",
                t + 1
            ));
        }
    }

    let mut transport_ok = false;
    if group_legal {
        let v0 = &witness.visit_block_gauges[0];
        if let (Some(alpha), Some(beta)) = (&v0.alpha, &v0.beta) {
            match apply_pknt_gauge(c1, &v0.perm, &v0.scales, alpha, beta, &witness.state_gauges[0])
            {
                Ok(transformed) => {
                    if transformed == *c2 {
                        transport_ok = true;
                    } else {
                        reasons.push("pknt exact gauge parameter transport mismatch".to_string());
                    }
                }
                Err(e) => reasons.push(format!("pknt gauge transport error: {e}")),
            }
        }
    }

    let verdict = if commitment_integrity_ok
        && group_legal
        && transport_ok
        && tied_consistent
        && reasons.is_empty()
    {
        Verdict::AcceptExact
    } else {
        Verdict::Reject
    };

    ClassicalVerificationReport {
        verdict,
        commitment_integrity_ok,
        structural_orbit_ok: group_legal && transport_ok,
        tied_visit_consistency_ok: tied_consistent,
        factored_witness_checked: factored_checked,
        approx_bounds: None,
        reasons,
        verify_elapsed_us: t0.elapsed().as_micros(),
    }
}
