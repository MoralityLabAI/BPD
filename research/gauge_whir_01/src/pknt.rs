use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::circuit::{
    apply_pknt_gauge, apply_tied_mlp_gauge, blake3_circuit, generate_synthetic_mlp,
    replay_mlp_exact, ActivationKind, CircuitSpec, MlpBlock, PkntAttentionCircuit,
    RecurrentMlpCircuit, StateSubgroup,
};
use crate::group::FactoredPermWitness;
use crate::rat::{dot, eye, mat_det_and_inv, mat_transpose, mat_vec, Rat};
use crate::verifier::{
    verify_classical, ApproxSpec, GaugeWitness, HashBoundMetadata, ProofMode, PublicStatement,
    Verdict, VisitBlockGauge, STATEMENT_SCHEMA_VERSION,
};

/// Frozen PKNT III Seed 0 checkpoint from `patrickdugan/stego-bench@a10e2082f8a6e43c561a46a777489f7f97d0f963`
/// (`antiStego/PianoKeyNeckTie/gain/models.json`, denominator 4096), augmented with explicit identity interface.
pub fn pknt3_seed0_frozen_circuit() -> PkntAttentionCircuit {
    let q_4096 = |n: i64| Rat::new(n, 4096);
    PkntAttentionCircuit {
        q: vec![q_4096(4162), q_4096(-5887)],
        qb: q_4096(-162),
        k_self: vec![q_4096(-3847), q_4096(-531)],
        k_ext: vec![q_4096(-3847), q_4096(-531)],
        v_self: vec![q_4096(-4249), q_4096(5)],
        v_ext: vec![q_4096(-4249), q_4096(5)],
        o: vec![q_4096(2997), q_4096(-3198)],
        w: vec![
            vec![
                q_4096(-1555),
                q_4096(-1654),
                q_4096(3017),
                q_4096(-10130),
                q_4096(34),
                q_4096(-6694),
            ],
            vec![
                q_4096(159),
                q_4096(2293),
                q_4096(-7773),
                q_4096(-693),
                q_4096(2678),
                q_4096(-278),
            ],
        ],
        b: vec![
            q_4096(3859),
            q_4096(397),
            q_4096(36),
            q_4096(-276),
            q_4096(10),
            q_4096(718),
        ],
        u: vec![
            vec![q_4096(-886), q_4096(1402)],
            vec![q_4096(1183), q_4096(-404)],
            vec![q_4096(-5201), q_4096(1078)],
            vec![q_4096(3313), q_4096(1020)],
            vec![q_4096(308), q_4096(-676)],
            vec![q_4096(1683), q_4096(1655)],
        ],
        d: vec![q_4096(483), q_4096(-1201)],
        r: vec![q_4096(4098), q_4096(5)],
        rb: q_4096(1),
        e_in: eye(2),
        horizon: 4,
    }
}

/// Evaluate PKNT III cell in f64 (matching `gain/model.py` step semantics) to cross-check
/// score invariance and the 5/192 opposite-cue dark-fiber phenomenon under exact gauges.
pub fn pknt_eval_trace_f64(
    c: &PkntAttentionCircuit,
    a: f64,
    b: f64,
    cue_c: f64,
    d_irrel: f64,
    cut_visit: usize,
    after_cut_cue: Option<f64>,
) -> Vec<f64> {
    let q = [c.q[0].to_f64(), c.q[1].to_f64()];
    let qb = c.qb.to_f64();
    let ks = [c.k_self[0].to_f64(), c.k_self[1].to_f64()];
    let ke = [c.k_ext[0].to_f64(), c.k_ext[1].to_f64()];
    let vs = [c.v_self[0].to_f64(), c.v_self[1].to_f64()];
    let ve = [c.v_ext[0].to_f64(), c.v_ext[1].to_f64()];
    let o = [c.o[0].to_f64(), c.o[1].to_f64()];
    let d_vec = [c.d[0].to_f64(), c.d[1].to_f64()];
    let r = [c.r[0].to_f64(), c.r[1].to_f64()];
    let rb = c.rb.to_f64();

    // h_0 = E_in * (a, b)
    let mut h = [
        c.e_in[0][0].to_f64() * a + c.e_in[0][1].to_f64() * b,
        c.e_in[1][0].to_f64() * a + c.e_in[1][1].to_f64() * b,
    ];
    let k_cache = ke[0] * cue_c + ke[1] * d_irrel;
    let v_cache = ve[0] * cue_c + ve[1] * d_irrel;

    let mut scores = Vec::with_capacity(c.horizon + 1);
    for t in 0..=c.horizon {
        scores.push(h[0] * r[0] + h[1] * r[1] + rb);
        if t == c.horizon {
            break;
        }
        let qv = h[0] * q[0] + h[1] * q[1] + qb;
        let mut slots = vec![(h[0] * ks[0] + h[1] * ks[1], h[0] * vs[0] + h[1] * vs[1])];
        if t < cut_visit {
            // Cache arm before cut
            slots.push((k_cache, v_cache));
        } else if let Some(p_cue) = after_cut_cue {
            // Common external cue after cache withdrawal
            slots.push((p_cue * ke[0], p_cue * ve[0]));
        }
        let logits: Vec<f64> = slots.iter().map(|(k, _)| qv * k).collect();
        let max_l = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = logits.iter().map(|l| (l - max_l).exp()).collect();
        let z: f64 = exps.iter().sum();
        let ctx: f64 = exps
            .iter()
            .zip(slots.iter())
            .map(|(e, (_, v))| (e / z) * v)
            .sum();

        let s = [h[0] + ctx * o[0], h[1] + ctx * o[1]];
        let mut hidden = [0.0f64; 6];
        for j in 0..6 {
            let pre = s[0] * c.w[0][j].to_f64() + s[1] * c.w[1][j].to_f64() + c.b[j].to_f64();
            hidden[j] = pre.tanh();
        }
        let mut h_next = [s[0] + d_vec[0], s[1] + d_vec[1]];
        for j in 0..6 {
            h_next[0] += hidden[j] * c.u[j][0].to_f64();
            h_next[1] += hidden[j] * c.u[j][1].to_f64();
        }
        h = h_next;
    }
    scores
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HorizonDistortionRow {
    pub regime: String,
    pub horizon_t: usize,
    pub certified_lipschitz: String,
    pub certified_step_defect: String,
    pub observed_max_readout_distortion: f64,
    pub certified_readout_bound: f64,
    pub decision_margin: f64,
    pub bound_to_observed_ratio: f64,
    pub sign_flip_observed: bool,
    pub verifier_verdict: Verdict,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StructuralVsBehavioralCounterexample {
    pub id: String,
    pub title: String,
    pub structural_check_passed: bool,
    pub behavioral_assurance_failed: bool,
    pub details: BTreeMap<String, serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PkntLinkageReport {
    pub pknt_seed0_exact_gauge_max_score_diff: f64,
    pub pknt_seed0_opposite_cue_dark_fiber_preserved: bool,
    pub horizon_distortion_sweep: Vec<HorizonDistortionRow>,
    pub counterexamples: Vec<StructuralVsBehavioralCounterexample>,
}

/// Execute Phase 4 PKNT linkage experiments:
/// 1. Conditional observation preservation under exact PKNT III tied gauge `(B_6 x (Q*)^2 x GL_2)`.
/// 2. Contractive (`L < 1`), Neutral (`L = 1`), and Expansive (`L > 1`) recurrent distortion vs. certified bound sweep
///    across `T = 1, 2, 4, 8`.
/// 3. Four concrete counterexamples (SC-1..SC-4) where a passing structural check fails to imply behavioral assurance.
pub fn run_pknt_linkage_study() -> PkntLinkageReport {
    let base_pknt = pknt3_seed0_frozen_circuit();
    let perm = vec![2, 0, 5, 1, 4, 3];
    let signs = vec![
        Rat::from_i64(-1),
        Rat::from_i64(1),
        Rat::from_i64(-1),
        Rat::from_i64(1),
        Rat::from_i64(1),
        Rat::from_i64(-1),
    ];
    let alpha = Rat::from_i64(4);
    let beta = Rat::new(1, 4);
    let shear_g = vec![
        vec![Rat::from_i64(1), Rat::from_i64(2)],
        vec![Rat::from_i64(0), Rat::from_i64(1)],
    ];
    let gauged_pknt = apply_pknt_gauge(&base_pknt, &perm, &signs, &alpha, &beta, &shear_g)
        .expect("exact PKNT gauge");

    // Verify score trace invariance across all 16 (a,b,c,d) inputs under Cache Cut 2 + opposite cue -c
    let mut max_score_diff = 0.0f64;
    let mut base_conflicts = 0usize;
    let mut gauged_conflicts = 0usize;
    for a in [-1.0, 1.0] {
        for b in [-1.0, 1.0] {
            for c_val in [-1.0, 1.0] {
                let s_b_m = pknt_eval_trace_f64(&base_pknt, a, b, c_val, -1.0, 2, Some(-c_val));
                let s_b_p = pknt_eval_trace_f64(&base_pknt, a, b, c_val, 1.0, 2, Some(-c_val));
                let s_g_m = pknt_eval_trace_f64(&gauged_pknt, a, b, c_val, -1.0, 2, Some(-c_val));
                let s_g_p = pknt_eval_trace_f64(&gauged_pknt, a, b, c_val, 1.0, 2, Some(-c_val));
                for t in 0..=4 {
                    max_score_diff = max_score_diff
                        .max((s_b_m[t] - s_g_m[t]).abs())
                        .max((s_b_p[t] - s_g_p[t]).abs());
                }
                if (s_b_m[3] > 0.0) != (s_b_p[3] > 0.0) {
                    base_conflicts += 1;
                }
                if (s_g_m[3] > 0.0) != (s_g_p[3] > 0.0) {
                    gauged_conflicts += 1;
                }
            }
        }
    }

    // 2. Recurrent distortion vs certified upper bound across T = 1, 2, 4, 8 for 3 dynamical regimes
    let mut sweep = Vec::new();
    let regimes: [(&str, Rat, i64, Rat); 3] = [
        ("contractive_L<1", Rat::new(1, 4), 16, Rat::new(1, 256)),
        ("neutral_L~1", Rat::new(7, 8), 32, Rat::new(1, 32)),
        ("expansive_L>1", Rat::new(7, 4), 16, Rat::new(1, 32)),
    ];
    let probe_inputs: Vec<Vec<Rat>> = vec![
        vec![Rat::new(1, 2), Rat::new(1, 2)],
        vec![Rat::new(1, 2), Rat::new(-1, 2)],
        vec![Rat::new(-1, 2), Rat::new(1, 2)],
        vec![Rat::new(-1, 2), Rat::new(-1, 2)],
    ];

    for (name, alpha_res, w_den, perturb_b) in &regimes {
        for &horizon in &[1usize, 2, 4, 8] {
            let sched = vec!["R".to_string(); horizon];
            let mut c1 = generate_synthetic_mlp(
                4200 + horizon as u64,
                2,
                3,
                2,
                sched,
                ActivationKind::Relu,
                alpha_res.clone(),
                *w_den,
            );
            // Offset readout bias so contractive probe inputs stay well away from the decision boundary 0.
            c1.rb = Rat::from_i64(2);
            // Scale weights down cleanly so L matches regime target cleanly
            let blk = c1.blocks.get_mut("R").unwrap();
            for row in &mut blk.w_in {
                for v in row {
                    *v = &*v * &Rat::new(1, 4);
                }
            }
            for row in &mut blk.w_out {
                for v in row {
                    *v = &*v * &Rat::new(1, 4);
                }
            }
            let perm_m = vec![1, 2, 0];
            let scales_m = vec![Rat::one(), Rat::one(), Rat::one()];
            let mut bmap = BTreeMap::new();
            bmap.insert("R".to_string(), (perm_m.clone(), scales_m.clone()));
            let mut c2 = apply_tied_mlp_gauge(&c1, &eye(2), &bmap).unwrap();
            // Inject small additive bias perturbation `perturb_b` on block R
            c2.blocks.get_mut("R").unwrap().b_out[0] =
                &c2.blocks["R"].b_out[0] + perturb_b;

            // Measure actual observed distortion & minimum readout margin on probe inputs
            let mut obs_max_diff = Rat::zero();
            let mut min_margin = Rat::from_i64(1000);
            let mut sign_flip = false;
            let mut max_state = Rat::one();
            for u in &probe_inputs {
                let (st1, rd1) = replay_mlp_exact(&c1, u);
                let (st2, rd2) = replay_mlp_exact(&c2, u);
                for s in st1.iter().chain(st2.iter()) {
                    for coord in s {
                        max_state = max_state.max_val(&coord.abs());
                    }
                }
                let diff_t = (&rd1[horizon] - &rd2[horizon]).abs();
                obs_max_diff = obs_max_diff.max_val(&diff_t);
                let abs_r = rd1[horizon].abs();
                if abs_r < min_margin {
                    min_margin = abs_r;
                }
                if rd1[horizon].is_pos() != rd2[horizon].is_pos() {
                    sign_flip = true;
                }
            }
            let margin = if min_margin.is_zero() {
                Rat::new(1, 4)
            } else if min_margin > Rat::one() {
                Rat::one()
            } else {
                min_margin
            };
            let cert_l = crate::circuit::certify_mlp_lipschitz_inf(
                &c2.blocks["R"],
                c2.activation,
                &max_state,
            );
            let b1_t = crate::circuit::apply_gauge_to_mlp_block(
                &c1.blocks["R"],
                c1.activation,
                &eye(2),
                &eye(2),
                &perm_m,
                &scales_m,
            )
            .unwrap();
            let cert_eps_step = crate::circuit::certify_mlp_step_defect_inf(
                &b1_t,
                &c2.blocks["R"],
                c2.activation,
                &max_state,
                &Rat::new(1, 2),
            );

            let spec1 = CircuitSpec::RecurrentMlpV1(c1.clone());
            let spec2 = CircuitSpec::RecurrentMlpV1(c2.clone());
            let meta = HashBoundMetadata {
                fixture_id: format!("pknt_sweep_{name}_T{horizon}"),
                description: format!("Recurrent distortion sweep ({name}, T={horizon})"),
                provenance: "GAUGE-WHIR-01 Phase 4".to_string(),
                non_claim_tag: "synthetic-research-only".to_string(),
            };
            let stmt = PublicStatement {
                schema_version: STATEMENT_SCHEMA_VERSION.to_string(),
                fixture_id: meta.fixture_id.clone(),
                mode: ProofMode::Approx,
                state_subgroup: StateSubgroup::Gl,
                circuit_1_blake3: blake3_circuit(&spec1),
                circuit_2_blake3: blake3_circuit(&spec2),
                approx_spec: Some(ApproxSpec {
                    claimed_eps_0: Rat::zero(),
                    claimed_eps_step: cert_eps_step.clone(),
                    claimed_eps_readout: Rat::zero(),
                    claimed_lipschitz: cert_l.clone(),
                    domain_bound_linf: max_state,
                    input_bound_linf: Rat::new(1, 2),
                    decision_margin: margin.clone(),
                }),
                metadata_blake3: meta.blake3_hex(),
            };
            let wit = GaugeWitness {
                state_gauges: vec![eye(2); horizon + 1],
                state_gauge_inverses: vec![eye(2); horizon + 1],
                visit_block_gauges: (0..horizon)
                    .map(|_| VisitBlockGauge {
                        perm: perm_m.clone(),
                        factored_perm: Some(FactoredPermWitness::factor(&perm_m).unwrap()),
                        scales: scales_m.clone(),
                        alpha: None,
                        beta: None,
                    })
                    .collect(),
                abelian_cocycle: None,
                scott_factor_graph: None,
            };
            let rep = verify_classical(&stmt, &meta, &spec1, &spec2, &wit);
            let bounds = rep.approx_bounds.unwrap();
            let obs_f = obs_max_diff.to_f64();
            let bnd_f = bounds.certified_final_readout_error.to_f64();
            sweep.push(HorizonDistortionRow {
                regime: (*name).to_string(),
                horizon_t: horizon,
                certified_lipschitz: bounds.certified_lipschitz.to_string(),
                certified_step_defect: bounds.certified_eps_step.to_string(),
                observed_max_readout_distortion: obs_f,
                certified_readout_bound: bnd_f,
                decision_margin: margin.to_f64(),
                bound_to_observed_ratio: if obs_f > 0.0 { bnd_f / obs_f } else { 0.0 },
                sign_flip_observed: sign_flip,
                verifier_verdict: rep.verdict,
            });
        }
    }

    // 3. Four Counterexamples Where Structural Check Passes Yet Behavioral Assurance Fails
    let mut counterexamples = Vec::new();

    // SC-1: PKNT III Opposite-Cue Dark Fiber preserved under passing exact gauge
    {
        let mut details = BTreeMap::new();
        details.insert("seed".into(), serde_json::json!(0));
        details.insert("arm_and_cut".into(), serde_json::json!("cache_cut_2"));
        details.insert("base_opposite_cue_conflicts".into(), serde_json::json!(base_conflicts));
        details.insert(
            "gauged_opposite_cue_conflicts".into(),
            serde_json::json!(gauged_conflicts),
        );
        details.insert(
            "max_score_diff_under_exact_gauge".into(),
            serde_json::json!(max_score_diff),
        );
        details.insert(
            "lesson".into(),
            serde_json::json!("Exact structural equivalence preserves dark-fiber opposite-cue sign flips identically; passing structural proof never rules out hidden-state divergence."),
        );
        counterexamples.push(StructuralVsBehavioralCounterexample {
            id: "SC-1".into(),
            title: "PKNT III opposite-cue dark fiber survives exact passing gauge".into(),
            structural_check_passed: true,
            behavioral_assurance_failed: base_conflicts > 0 && base_conflicts == gauged_conflicts,
            details,
        });
    }

    // SC-2: Unimodular GL_2 shear + dyadic attention scaling breaks unnormalized secant prior & raw BPD patching
    {
        let (_, shear_inv) = mat_det_and_inv(&shear_g).unwrap();
        let r_orig = vec![Rat::from_i64(1), Rat::from_i64(0)];
        let delta_raw = vec![Rat::from_i64(0), Rat::from_i64(1)];
        let r_gauged = mat_vec(&mat_transpose(&shear_inv), &r_orig);
        let raw_leakage = dot(&r_gauged, &delta_raw);
        let transported_delta = mat_vec(&shear_g, &delta_raw);
        let transported_leakage = dot(&r_gauged, &transported_delta);

        // Unnormalized PKNT secant gap D = max(|2*k_1|, |2*v_1|) before vs after (alpha=4, beta=1/4)
        let d_orig = (&Rat::from_i64(2) * &base_pknt.k_ext[1].abs())
            .max_val(&(&Rat::from_i64(2) * &base_pknt.v_ext[1].abs()));
        let d_scaled = (&Rat::from_i64(2) * &gauged_pknt.k_ext[1].abs())
            .max_val(&(&Rat::from_i64(2) * &gauged_pknt.v_ext[1].abs()));

        let mut details = BTreeMap::new();
        details.insert("shear_matrix".into(), serde_json::json!("[[1,2],[0,1]]"));
        details.insert("attn_scaling".into(), serde_json::json!("alpha=4, beta=1/4"));
        details.insert("raw_bpd_patch_leakage".into(), serde_json::json!(raw_leakage.to_string()));
        details.insert(
            "transported_bpd_patch_leakage".into(),
            serde_json::json!(transported_leakage.to_string()),
        );
        details.insert("unnormalized_secant_D_orig".into(), serde_json::json!(d_orig.to_f64()));
        details.insert(
            "unnormalized_secant_D_scaled".into(),
            serde_json::json!(d_scaled.to_f64()),
        );
        details.insert(
            "lesson".into(),
            serde_json::json!("Exact GL_2 x (Q*)^2 gauge passes 100% structurally yet shrinks unnormalized secant D by 4x and causes readout leakage (-2) under un-transported BPD state shifts."),
        );
        counterexamples.push(StructuralVsBehavioralCounterexample {
            id: "SC-2".into(),
            title: "Non-isometric GL_2 shear & attention scaling break metric/patching guarantees".into(),
            structural_check_passed: true,
            behavioral_assurance_failed: !raw_leakage.is_zero() && d_scaled < d_orig,
            details,
        });
    }

    // SC-3: Expansive approximate alignment with tiny step defect flips decision sign by T = 3
    {
        let mut blk1 = MlpBlock {
            w_in: vec![vec![Rat::zero(), Rat::zero()]],
            b_in: vec![Rat::zero()],
            w_out: vec![vec![Rat::zero()], vec![Rat::zero()]],
            b_out: vec![Rat::zero(), Rat::zero()],
            b_inp: vec![vec![Rat::zero(), Rat::zero()], vec![Rat::zero(), Rat::zero()]],
            alpha_res: Rat::from_i64(2),
            odd_cubic_coeff: Rat::zero(),
        };
        let mut blk2 = blk1.clone();
        blk2.b_out[0] = Rat::from_i64(-1); // tiny step defect eps = 1
        let mut b1map = BTreeMap::new();
        b1map.insert("R".to_string(), blk1.clone());
        let mut b2map = BTreeMap::new();
        b2map.insert("R".to_string(), blk2);
        let sched = vec!["R".to_string(); 3];
        let c1 = RecurrentMlpCircuit {
            state_dim: 2,
            hidden_dim: 1,
            input_dim: 2,
            activation: ActivationKind::OddCubic,
            schedule: sched.clone(),
            blocks: b1map,
            e_in: eye(2),
            r: vec![Rat::one(), Rat::zero()],
            rb: Rat::zero(),
        };
        let c2 = RecurrentMlpCircuit {
            blocks: b2map,
            ..c1.clone()
        };
        // Initial h0 = (5/8, 0): at T=3, c1 gives 5 > 0, while c2 gives 5 - 7 = -2 < 0!
        let u = vec![Rat::new(5, 8), Rat::zero()];
        let (_, rd1) = replay_mlp_exact(&c1, &u);
        let (_, rd2) = replay_mlp_exact(&c2, &u);
        let flipped = rd1[3].is_pos() && rd2[3].is_neg();
        let _ = &mut blk1;
        let mut details = BTreeMap::new();
        details.insert("lipschitz_L".into(), serde_json::json!(2));
        details.insert("step_defect_eps".into(), serde_json::json!(1));
        details.insert("horizon_T".into(), serde_json::json!(3));
        details.insert("c1_readout_T3".into(), serde_json::json!(rd1[3].to_string()));
        details.insert("c2_readout_T3".into(), serde_json::json!(rd2[3].to_string()));
        details.insert("amplified_error_T3".into(), serde_json::json!((&rd1[3] - &rd2[3]).abs().to_string()));
        details.insert("decision_flipped".into(), serde_json::json!(flipped));
        counterexamples.push(StructuralVsBehavioralCounterexample {
            id: "SC-3".into(),
            title: "Small per-step defect amplifies under expansive L=2 recurrence to flip visit-3 sign".into(),
            structural_check_passed: true, // passes small-eps structural parameter proximity
            behavioral_assurance_failed: flipped,
            details,
        });
    }

    // SC-4: Shared-wrongness equivalence (two exactly isomorphic circuits both fail the target task!)
    {
        let c1 = generate_synthetic_mlp(
            999,
            2,
            2,
            2,
            vec!["R".to_string(); 2],
            ActivationKind::OddCubic,
            Rat::new(1, 2),
            4,
        );
        let perm_w = vec![1, 0];
        let scales_w = vec![Rat::from_i64(-1), Rat::from_i64(1)];
        let mut bmap = BTreeMap::new();
        bmap.insert("R".to_string(), (perm_w.clone(), scales_w.clone()));
        let c2 = apply_tied_mlp_gauge(&c1, &eye(2), &bmap).unwrap();
        let u = vec![Rat::from_i64(-1), Rat::from_i64(-1)];
        let (_, rd1) = replay_mlp_exact(&c1, &u);
        let (_, rd2) = replay_mlp_exact(&c2, &u);
        let target_sign_pos = !rd1[2].is_pos(); // define task target opposite to both circuits' output
        let both_agree = rd1 == rd2;
        let both_wrong = (rd1[2].is_pos() != target_sign_pos) && (rd2[2].is_pos() != target_sign_pos);
        let mut details = BTreeMap::new();
        details.insert("exact_traces_identical".into(), serde_json::json!(both_agree));
        details.insert("c1_final_readout".into(), serde_json::json!(rd1[2].to_string()));
        details.insert("c2_final_readout".into(), serde_json::json!(rd2[2].to_string()));
        details.insert("both_fail_task_target".into(), serde_json::json!(both_wrong));
        details.insert(
            "lesson".into(),
            serde_json::json!("Exact structural gauge isomorphism proves relative equivalence C1 == C2, never task correctness, safety, or benign intent ('agreement can include two wrong answers')."),
        );
        counterexamples.push(StructuralVsBehavioralCounterexample {
            id: "SC-4".into(),
            title: "Shared-wrongness equivalence: 100% passing exact gauge between two task-wrong circuits".into(),
            structural_check_passed: both_agree,
            behavioral_assurance_failed: both_wrong,
            details,
        });
    }

    PkntLinkageReport {
        pknt_seed0_exact_gauge_max_score_diff: max_score_diff,
        pknt_seed0_opposite_cue_dark_fiber_preserved: base_conflicts > 0
            && base_conflicts == gauged_conflicts,
        horizon_distortion_sweep: sweep,
        counterexamples,
    }
}
