use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::circuit::{
    apply_gauge_to_mlp_block, apply_pknt_gauge, apply_tied_mlp_gauge, blake3_circuit,
    certify_mlp_lipschitz_inf, certify_mlp_step_defect_inf, generate_synthetic_mlp,
    ActivationKind, CircuitSpec, MlpBlock, RecurrentMlpCircuit, StateSubgroup,
};
use crate::group::{AbelianSignCocycle, FactoredPermWitness, ScottEdge, ScottFactorGraph};
use crate::pknt::pknt3_seed0_frozen_circuit;
use crate::rat::{eye, mat_det_and_inv, Rat};
use crate::verifier::{
    ApproxSpec, GaugeWitness, HashBoundMetadata, ProofMode, PublicStatement, Verdict,
    VisitBlockGauge, STATEMENT_SCHEMA_VERSION,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrozenFixture {
    pub fixture_id: String,
    pub category: String,
    pub expected_classical_verdict: Verdict,
    pub expect_whir_prove_succeeds: bool,
    pub expected_whir_verdict: Verdict,
    pub statement: PublicStatement,
    pub metadata: HashBoundMetadata,
    pub circuit_1: CircuitSpec,
    pub circuit_2: CircuitSpec,
    pub witness: GaugeWitness,
}

fn make_meta(id: &str, desc: &str) -> HashBoundMetadata {
    HashBoundMetadata {
        fixture_id: id.to_string(),
        description: desc.to_string(),
        provenance: "GAUGE-WHIR-01 frozen public synthetic fixture suite v1".to_string(),
        non_claim_tag: "public-synthetic-non-zk-research-prototype".to_string(),
    }
}

fn make_stmt(
    id: &str,
    mode: ProofMode,
    subgroup: StateSubgroup,
    c1: &CircuitSpec,
    c2: &CircuitSpec,
    meta: &HashBoundMetadata,
    approx_spec: Option<ApproxSpec>,
) -> PublicStatement {
    PublicStatement {
        schema_version: STATEMENT_SCHEMA_VERSION.to_string(),
        fixture_id: id.to_string(),
        mode,
        state_subgroup: subgroup,
        circuit_1_blake3: blake3_circuit(c1),
        circuit_2_blake3: blake3_circuit(c2),
        approx_spec,
        metadata_blake3: meta.blake3_hex(),
    }
}

fn make_tied_witness(
    t_visits: usize,
    g: Vec<Vec<Rat>>,
    g_inv: Vec<Vec<Rat>>,
    per_visit: Vec<(Vec<usize>, Vec<Rat>, Option<Rat>, Option<Rat>)>,
    include_factored: bool,
) -> GaugeWitness {
    GaugeWitness {
        state_gauges: vec![g; t_visits + 1],
        state_gauge_inverses: vec![g_inv; t_visits + 1],
        visit_block_gauges: per_visit
            .into_iter()
            .map(|(perm, scales, alpha, beta)| {
                let factored_perm = if include_factored {
                    FactoredPermWitness::factor(&perm).ok()
                } else {
                    None
                };
                VisitBlockGauge {
                    perm,
                    factored_perm,
                    scales,
                    alpha,
                    beta,
                }
            })
            .collect(),
        abelian_cocycle: None,
        scott_factor_graph: None,
    }
}

/// Build the complete frozen public synthetic fixture suite (Phases 2, 3, 4, 5).
/// Frozen deterministically from fixed integer seeds before any benchmark or test runs.
pub fn build_frozen_fixtures() -> Vec<FrozenFixture> {
    let mut out = Vec::new();

    // 1. Positive Exact: OddCubic B_3 x GL_2 shear, T=2 tied (exhaustive control |B_3| = 48)
    {
        let id = "pos_exact_odd_b3_gl2_T2";
        let c1_raw = generate_synthetic_mlp(
            1001,
            2,
            3,
            2,
            vec!["R".into(), "R".into()],
            ActivationKind::OddCubic,
            Rat::new(1, 2),
            8,
        );
        let g = vec![
            vec![Rat::from_i64(1), Rat::from_i64(2)],
            vec![Rat::from_i64(0), Rat::from_i64(1)],
        ];
        let (_, g_inv) = mat_det_and_inv(&g).unwrap();
        let perm = vec![2, 0, 1];
        let signs = vec![Rat::from_i64(-1), Rat::from_i64(1), Rat::from_i64(-1)];
        let mut bmap = BTreeMap::new();
        bmap.insert("R".into(), (perm.clone(), signs.clone()));
        let c2_raw = apply_tied_mlp_gauge(&c1_raw, &g, &bmap).unwrap();
        let c1 = CircuitSpec::RecurrentMlpV1(c1_raw);
        let c2 = CircuitSpec::RecurrentMlpV1(c2_raw);
        let meta = make_meta(id, "Exact tied 2-visit OddCubic MLP under B_3 x GL_2 shear");
        let stmt = make_stmt(id, ProofMode::Exact, StateSubgroup::Gl, &c1, &c2, &meta, None);
        let wit = make_tied_witness(
            2,
            g,
            g_inv,
            vec![
                (perm.clone(), signs.clone(), None, None),
                (perm, signs, None, None),
            ],
            true,
        );
        out.push(FrozenFixture {
            fixture_id: id.into(),
            category: "positive_exact".into(),
            expected_classical_verdict: Verdict::AcceptExact,
            expect_whir_prove_succeeds: true,
            expected_whir_verdict: Verdict::AcceptExact,
            statement: stmt,
            metadata: meta,
            circuit_1: c1,
            circuit_2: c2,
            witness: wit,
        });
    }

    // 2. Positive Exact: OddCubic B_4 x O_2 orthogonal reflection, T=4 tied (exhaustive control |B_4| = 384)
    {
        let id = "pos_exact_odd_b4_orth_T4";
        let c1_raw = generate_synthetic_mlp(
            1002,
            2,
            4,
            2,
            vec!["R".into(); 4],
            ActivationKind::OddCubic,
            Rat::new(3, 8),
            8,
        );
        // Signed permutation / orthogonal matrix [[0, -1], [1, 0]] (90-deg rotation in O_2 and B_2)
        let g = vec![
            vec![Rat::from_i64(0), Rat::from_i64(-1)],
            vec![Rat::from_i64(1), Rat::from_i64(0)],
        ];
        let (_, g_inv) = mat_det_and_inv(&g).unwrap();
        let perm = vec![3, 1, 0, 2];
        let signs = vec![
            Rat::from_i64(1),
            Rat::from_i64(-1),
            Rat::from_i64(-1),
            Rat::from_i64(1),
        ];
        let mut bmap = BTreeMap::new();
        bmap.insert("R".into(), (perm.clone(), signs.clone()));
        let c2_raw = apply_tied_mlp_gauge(&c1_raw, &g, &bmap).unwrap();
        let c1 = CircuitSpec::RecurrentMlpV1(c1_raw);
        let c2 = CircuitSpec::RecurrentMlpV1(c2_raw);
        let meta = make_meta(id, "Exact tied 4-visit OddCubic MLP under B_4 x O_2 rotation");
        let stmt = make_stmt(
            id,
            ProofMode::Exact,
            StateSubgroup::Orthogonal,
            &c1,
            &c2,
            &meta,
            None,
        );
        let wit = make_tied_witness(
            4,
            g,
            g_inv,
            vec![(perm, signs, None, None); 4],
            true,
        );
        out.push(FrozenFixture {
            fixture_id: id.into(),
            category: "positive_exact".into(),
            expected_classical_verdict: Verdict::AcceptExact,
            expect_whir_prove_succeeds: true,
            expected_whir_verdict: Verdict::AcceptExact,
            statement: stmt,
            metadata: meta,
            circuit_1: c1,
            circuit_2: c2,
            witness: wit,
        });
    }

    // 3. Positive Exact: ReLU positive monomial (Q_{>0}^4 rtimes S_4) with dyadic scales, T=3
    {
        let id = "pos_exact_relu_pos_monomial_T3";
        let c1_raw = generate_synthetic_mlp(
            1003,
            2,
            4,
            2,
            vec!["R".into(); 3],
            ActivationKind::Relu,
            Rat::new(1, 2),
            8,
        );
        let g = eye(2);
        let perm = vec![1, 3, 0, 2];
        let scales = vec![
            Rat::new(1, 2),
            Rat::from_i64(2),
            Rat::new(3, 2),
            Rat::one(),
        ];
        let mut bmap = BTreeMap::new();
        bmap.insert("R".into(), (perm.clone(), scales.clone()));
        let c2_raw = apply_tied_mlp_gauge(&c1_raw, &g, &bmap).unwrap();
        let c1 = CircuitSpec::RecurrentMlpV1(c1_raw);
        let c2 = CircuitSpec::RecurrentMlpV1(c2_raw);
        let meta = make_meta(id, "Exact tied 3-visit ReLU MLP under positive monomial symmetry");
        let stmt = make_stmt(id, ProofMode::Exact, StateSubgroup::Gl, &c1, &c2, &meta, None);
        let wit = make_tied_witness(
            3,
            g.clone(),
            g,
            vec![(perm, scales, None, None); 3],
            true,
        );
        out.push(FrozenFixture {
            fixture_id: id.into(),
            category: "positive_exact".into(),
            expected_classical_verdict: Verdict::AcceptExact,
            expect_whir_prove_succeeds: true,
            expected_whir_verdict: Verdict::AcceptExact,
            statement: stmt,
            metadata: meta,
            circuit_1: c1,
            circuit_2: c2,
            witness: wit,
        });
    }

    // 4. Positive Exact: Partially tied LSA-02 schedule ["A", "B", "A", "B"], T=4
    {
        let id = "pos_exact_partial_tie_ABAB_T4";
        let sched = vec!["A".into(), "B".into(), "A".into(), "B".into()];
        let c1_raw = generate_synthetic_mlp(
            1004,
            2,
            4,
            2,
            sched,
            ActivationKind::OddCubic,
            Rat::new(1, 4),
            8,
        );
        let g = vec![
            vec![Rat::from_i64(1), Rat::from_i64(-1)],
            vec![Rat::from_i64(0), Rat::from_i64(1)],
        ];
        let (_, g_inv) = mat_det_and_inv(&g).unwrap();
        let p_a = vec![1, 0, 3, 2];
        let s_a = vec![
            Rat::from_i64(-1),
            Rat::from_i64(1),
            Rat::from_i64(1),
            Rat::from_i64(-1),
        ];
        let p_b = vec![2, 3, 0, 1];
        let s_b = vec![
            Rat::from_i64(1),
            Rat::from_i64(-1),
            Rat::from_i64(1),
            Rat::from_i64(-1),
        ];
        let mut bmap = BTreeMap::new();
        bmap.insert("A".into(), (p_a.clone(), s_a.clone()));
        bmap.insert("B".into(), (p_b.clone(), s_b.clone()));
        let c2_raw = apply_tied_mlp_gauge(&c1_raw, &g, &bmap).unwrap();
        let c1 = CircuitSpec::RecurrentMlpV1(c1_raw);
        let c2 = CircuitSpec::RecurrentMlpV1(c2_raw);
        let meta = make_meta(id, "Exact partially-tied ABAB 4-visit LSA-02 schedule");
        let stmt = make_stmt(id, ProofMode::Exact, StateSubgroup::Gl, &c1, &c2, &meta, None);
        let wit = make_tied_witness(
            4,
            g,
            g_inv,
            vec![
                (p_a.clone(), s_a.clone(), None, None),
                (p_b.clone(), s_b.clone(), None, None),
                (p_a, s_a, None, None),
                (p_b, s_b, None, None),
            ],
            true,
        );
        out.push(FrozenFixture {
            fixture_id: id.into(),
            category: "positive_exact".into(),
            expected_classical_verdict: Verdict::AcceptExact,
            expect_whir_prove_succeeds: true,
            expected_whir_verdict: Verdict::AcceptExact,
            statement: stmt,
            metadata: meta,
            circuit_1: c1,
            circuit_2: c2,
            witness: wit,
        });
    }

    // 5. Positive Exact: Frozen PKNT III Seed 0 under full B_6 x (Q*)^2 x GL_2 gauge
    {
        let id = "pos_exact_pknt3_seed0_full_gauge";
        let c1_raw = pknt3_seed0_frozen_circuit();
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
        let g = vec![
            vec![Rat::from_i64(1), Rat::from_i64(2)],
            vec![Rat::from_i64(0), Rat::from_i64(1)],
        ];
        let (_, g_inv) = mat_det_and_inv(&g).unwrap();
        let c2_raw = apply_pknt_gauge(&c1_raw, &perm, &signs, &alpha, &beta, &g).unwrap();
        let c1 = CircuitSpec::Pknt3AttentionV1(c1_raw);
        let c2 = CircuitSpec::Pknt3AttentionV1(c2_raw);
        let meta = make_meta(
            id,
            "Frozen PKNT III Seed 0 (44 params) under exact B_6 x (Q*)^2 x GL_2 tied gauge",
        );
        let stmt = make_stmt(id, ProofMode::Exact, StateSubgroup::Gl, &c1, &c2, &meta, None);
        let wit = make_tied_witness(
            4,
            g,
            g_inv,
            vec![(perm, signs, Some(alpha), Some(beta)); 4],
            true,
        );
        out.push(FrozenFixture {
            fixture_id: id.into(),
            category: "positive_exact".into(),
            expected_classical_verdict: Verdict::AcceptExact,
            expect_whir_prove_succeeds: true,
            expected_whir_verdict: Verdict::AcceptExact,
            statement: stmt,
            metadata: meta,
            circuit_1: c1,
            circuit_2: c2,
            witness: wit,
        });
    }

    // 6. Positive Approx (Margin Safe): Contractive L < 1, small defect clears margin
    {
        let id = "pos_approx_contractive_safe_T4";
        let mut c1_raw = generate_synthetic_mlp(
            1006,
            2,
            3,
            2,
            vec!["R".into(); 4],
            ActivationKind::Relu,
            Rat::new(1, 4),
            16,
        );
        let blk = c1_raw.blocks.get_mut("R").unwrap();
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
        let perm = vec![1, 2, 0];
        let scales = vec![Rat::one(); 3];
        let mut bmap = BTreeMap::new();
        bmap.insert("R".into(), (perm.clone(), scales.clone()));
        let mut c2_raw = apply_tied_mlp_gauge(&c1_raw, &eye(2), &bmap).unwrap();
        c2_raw.blocks.get_mut("R").unwrap().b_out[0] =
            &c2_raw.blocks["R"].b_out[0] + &Rat::new(1, 128);

        let b1_t = apply_gauge_to_mlp_block(
            &c1_raw.blocks["R"],
            c1_raw.activation,
            &eye(2),
            &eye(2),
            &perm,
            &scales,
        )
        .unwrap();
        let cert_l = certify_mlp_lipschitz_inf(&c2_raw.blocks["R"], c2_raw.activation, &Rat::from_i64(2));
        let cert_eps = certify_mlp_step_defect_inf(
            &b1_t,
            &c2_raw.blocks["R"],
            c2_raw.activation,
            &Rat::from_i64(2),
            &Rat::one(),
        );

        let c1 = CircuitSpec::RecurrentMlpV1(c1_raw);
        let c2 = CircuitSpec::RecurrentMlpV1(c2_raw);
        let meta = make_meta(id, "Approximate contractive tied 4-visit circuit clearing margin");
        let stmt = make_stmt(
            id,
            ProofMode::Approx,
            StateSubgroup::Gl,
            &c1,
            &c2,
            &meta,
            Some(ApproxSpec {
                claimed_eps_0: Rat::zero(),
                claimed_eps_step: cert_eps,
                claimed_eps_readout: Rat::zero(),
                claimed_lipschitz: cert_l,
                domain_bound_linf: Rat::from_i64(2),
                input_bound_linf: Rat::one(),
                decision_margin: Rat::new(1, 2),
            }),
        );
        let wit = make_tied_witness(
            4,
            eye(2),
            eye(2),
            vec![(perm, scales, None, None); 4],
            true,
        );
        out.push(FrozenFixture {
            fixture_id: id.into(),
            category: "positive_approx".into(),
            expected_classical_verdict: Verdict::AcceptApproxMarginSafe,
            expect_whir_prove_succeeds: true,
            expected_whir_verdict: Verdict::AcceptApproxMarginSafe,
            statement: stmt,
            metadata: meta,
            circuit_1: c1,
            circuit_2: c2,
            witness: wit,
        });
    }

    // 7. Conservative UNKNOWN: Expansive approx where bounds are honest yet cross decision margin
    {
        let id = "unknown_approx_margin_crossing_T4";
        let c1_raw = generate_synthetic_mlp(
            1007,
            2,
            3,
            2,
            vec!["R".into(); 4],
            ActivationKind::Relu,
            Rat::new(3, 2),
            8,
        );
        let perm = vec![2, 0, 1];
        let scales = vec![Rat::one(); 3];
        let mut bmap = BTreeMap::new();
        bmap.insert("R".into(), (perm.clone(), scales.clone()));
        let mut c2_raw = apply_tied_mlp_gauge(&c1_raw, &eye(2), &bmap).unwrap();
        c2_raw.blocks.get_mut("R").unwrap().b_out[0] =
            &c2_raw.blocks["R"].b_out[0] + &Rat::new(1, 16);

        let b1_t = apply_gauge_to_mlp_block(
            &c1_raw.blocks["R"],
            c1_raw.activation,
            &eye(2),
            &eye(2),
            &perm,
            &scales,
        )
        .unwrap();
        let cert_l = certify_mlp_lipschitz_inf(&c2_raw.blocks["R"], c2_raw.activation, &Rat::from_i64(2));
        let cert_eps = certify_mlp_step_defect_inf(
            &b1_t,
            &c2_raw.blocks["R"],
            c2_raw.activation,
            &Rat::from_i64(2),
            &Rat::one(),
        );

        let c1 = CircuitSpec::RecurrentMlpV1(c1_raw);
        let c2 = CircuitSpec::RecurrentMlpV1(c2_raw);
        let meta = make_meta(
            id,
            "Honest approx bounds on expansive 4-visit circuit crossing margin -> UNKNOWN",
        );
        let stmt = make_stmt(
            id,
            ProofMode::Approx,
            StateSubgroup::Gl,
            &c1,
            &c2,
            &meta,
            Some(ApproxSpec {
                claimed_eps_0: Rat::zero(),
                claimed_eps_step: cert_eps,
                claimed_eps_readout: Rat::zero(),
                claimed_lipschitz: cert_l,
                domain_bound_linf: Rat::from_i64(2),
                input_bound_linf: Rat::one(),
                decision_margin: Rat::new(1, 4),
            }),
        );
        let wit = make_tied_witness(
            4,
            eye(2),
            eye(2),
            vec![(perm, scales, None, None); 4],
            true,
        );
        out.push(FrozenFixture {
            fixture_id: id.into(),
            category: "unknown_conservative".into(),
            expected_classical_verdict: Verdict::UnknownMarginUnresolved,
            expect_whir_prove_succeeds: true, // structural WHIR proof succeeds; Layer-2 emits UNKNOWN!
            expected_whir_verdict: Verdict::UnknownMarginUnresolved,
            statement: stmt,
            metadata: meta,
            circuit_1: c1,
            circuit_2: c2,
            witness: wit,
        });
    }

    // 8. Negative: Duplicate / non-bijective permutation (rejected by classical + LogUp!)
    {
        let id = "neg_duplicate_permutation";
        let c1_raw = generate_synthetic_mlp(
            2001,
            2,
            4,
            2,
            vec!["R".into(); 2],
            ActivationKind::OddCubic,
            Rat::new(1, 2),
            8,
        );
        let c1 = CircuitSpec::RecurrentMlpV1(c1_raw.clone());
        let c2 = CircuitSpec::RecurrentMlpV1(c1_raw);
        let meta = make_meta(id, "Non-bijective permutation [0, 0, 2, 3] with duplicate index");
        let stmt = make_stmt(id, ProofMode::Exact, StateSubgroup::Gl, &c1, &c2, &meta, None);
        let wit = make_tied_witness(
            2,
            eye(2),
            eye(2),
            vec![(vec![0, 0, 2, 3], vec![Rat::one(); 4], None, None); 2],
            false,
        );
        out.push(FrozenFixture {
            fixture_id: id.into(),
            category: "negative_incompatible_perm".into(),
            expected_classical_verdict: Verdict::Reject,
            expect_whir_prove_succeeds: false,
            expected_whir_verdict: Verdict::Reject,
            statement: stmt,
            metadata: meta,
            circuit_1: c1,
            circuit_2: c2,
            witness: wit,
        });
    }

    // 9. Negative: Illegal negative sign flip on ReLU activation
    {
        let id = "neg_illegal_relu_negative_sign";
        let c1_raw = generate_synthetic_mlp(
            2002,
            2,
            4,
            2,
            vec!["R".into(); 2],
            ActivationKind::Relu,
            Rat::new(1, 2),
            8,
        );
        let perm = vec![0, 1, 2, 3];
        let bad_scales = vec![Rat::from_i64(-1), Rat::one(), Rat::one(), Rat::one()];
        let mut bmap = BTreeMap::new();
        bmap.insert("R".into(), (perm.clone(), bad_scales.clone()));
        let c2_raw = apply_tied_mlp_gauge(&c1_raw, &eye(2), &bmap).unwrap();
        let c1 = CircuitSpec::RecurrentMlpV1(c1_raw);
        let c2 = CircuitSpec::RecurrentMlpV1(c2_raw);
        let meta = make_meta(id, "Illegal negative sign flip s_0 = -1 on ReLU network");
        let stmt = make_stmt(id, ProofMode::Exact, StateSubgroup::Gl, &c1, &c2, &meta, None);
        let wit = make_tied_witness(
            2,
            eye(2),
            eye(2),
            vec![(perm, bad_scales, None, None); 2],
            true,
        );
        out.push(FrozenFixture {
            fixture_id: id.into(),
            category: "negative_illegal_symmetry".into(),
            expected_classical_verdict: Verdict::Reject,
            expect_whir_prove_succeeds: false,
            expected_whir_verdict: Verdict::Reject,
            statement: stmt,
            metadata: meta,
            circuit_1: c1,
            circuit_2: c2,
            witness: wit,
        });
    }

    // 10. Negative: Singular state gauge det(G) == 0
    {
        let id = "neg_singular_state_gauge";
        let c1_raw = generate_synthetic_mlp(
            2003,
            2,
            3,
            2,
            vec!["R".into(); 2],
            ActivationKind::OddCubic,
            Rat::new(1, 2),
            8,
        );
        let c1 = CircuitSpec::RecurrentMlpV1(c1_raw.clone());
        let c2 = CircuitSpec::RecurrentMlpV1(c1_raw);
        let meta = make_meta(id, "Singular state gauge [[1, 1], [1, 1]] with det = 0");
        let stmt = make_stmt(id, ProofMode::Exact, StateSubgroup::Gl, &c1, &c2, &meta, None);
        let sing = vec![
            vec![Rat::one(), Rat::one()],
            vec![Rat::one(), Rat::one()],
        ];
        let wit = make_tied_witness(
            2,
            sing,
            eye(2),
            vec![(vec![0, 1, 2], vec![Rat::one(); 3], None, None); 2],
            true,
        );
        out.push(FrozenFixture {
            fixture_id: id.into(),
            category: "negative_illegal_symmetry".into(),
            expected_classical_verdict: Verdict::Reject,
            expect_whir_prove_succeeds: false,
            expected_whir_verdict: Verdict::Reject,
            statement: stmt,
            metadata: meta,
            circuit_1: c1,
            circuit_2: c2,
            witness: wit,
        });
    }

    // 11. Negative: Unimodular shear under Orthogonal subgroup contract
    {
        let id = "neg_shear_violates_orthogonal_contract";
        let c1_raw = generate_synthetic_mlp(
            2004,
            2,
            3,
            2,
            vec!["R".into(); 2],
            ActivationKind::OddCubic,
            Rat::new(1, 2),
            8,
        );
        let g = vec![
            vec![Rat::from_i64(1), Rat::from_i64(2)],
            vec![Rat::from_i64(0), Rat::from_i64(1)],
        ];
        let (_, g_inv) = mat_det_and_inv(&g).unwrap();
        let perm = vec![1, 2, 0];
        let signs = vec![Rat::one(); 3];
        let mut bmap = BTreeMap::new();
        bmap.insert("R".into(), (perm.clone(), signs.clone()));
        let c2_raw = apply_tied_mlp_gauge(&c1_raw, &g, &bmap).unwrap();
        let c1 = CircuitSpec::RecurrentMlpV1(c1_raw);
        let c2 = CircuitSpec::RecurrentMlpV1(c2_raw);
        let meta = make_meta(id, "Valid GL_2 shear rejected under stricter O_2 isometry contract");
        let stmt = make_stmt(
            id,
            ProofMode::Exact,
            StateSubgroup::Orthogonal,
            &c1,
            &c2,
            &meta,
            None,
        );
        let wit = make_tied_witness(2, g, g_inv, vec![(perm, signs, None, None); 2], true);
        out.push(FrozenFixture {
            fixture_id: id.into(),
            category: "negative_illegal_symmetry".into(),
            expected_classical_verdict: Verdict::Reject,
            expect_whir_prove_succeeds: false,
            expected_whir_verdict: Verdict::Reject,
            statement: stmt,
            metadata: meta,
            circuit_1: c1,
            circuit_2: c2,
            witness: wit,
        });
    }

    // 12. Negative: Inconsistent shared-weight visit assignment (C_local \ Delta_H)
    {
        let id = "neg_inconsistent_tied_visit";
        let c1_raw = generate_synthetic_mlp(
            2005,
            2,
            4,
            2,
            vec!["R".into(); 2],
            ActivationKind::OddCubic,
            Rat::new(1, 2),
            8,
        );
        let p0 = vec![1, 0, 2, 3];
        let s0 = vec![Rat::from_i64(-1), Rat::one(), Rat::one(), Rat::one()];
        let p1 = vec![0, 1, 3, 2]; // different gauge at visit 1 for the SAME physical block "R"!
        let s1 = vec![Rat::one(), Rat::one(), Rat::from_i64(-1), Rat::one()];
        let mut bmap = BTreeMap::new();
        bmap.insert("R".into(), (p0.clone(), s0.clone()));
        let c2_raw = apply_tied_mlp_gauge(&c1_raw, &eye(2), &bmap).unwrap();
        let c1 = CircuitSpec::RecurrentMlpV1(c1_raw);
        let c2 = CircuitSpec::RecurrentMlpV1(c2_raw);
        let meta = make_meta(
            id,
            "Inconsistent visit-0 vs visit-1 gauge on tied block R (diagonal consistency failure)",
        );
        let stmt = make_stmt(id, ProofMode::Exact, StateSubgroup::Gl, &c1, &c2, &meta, None);
        let wit = make_tied_witness(
            2,
            eye(2),
            eye(2),
            vec![(p0, s0, None, None), (p1, s1, None, None)],
            true,
        );
        out.push(FrozenFixture {
            fixture_id: id.into(),
            category: "negative_inconsistent_visit".into(),
            expected_classical_verdict: Verdict::Reject,
            expect_whir_prove_succeeds: false,
            expected_whir_verdict: Verdict::Reject,
            statement: stmt,
            metadata: meta,
            circuit_1: c1,
            circuit_2: c2,
            witness: wit,
        });
    }

    // 13. Negative: ADS26 §5.4 Abelian F_2^m sign-flip cocycle obstruction
    {
        let id = "neg_abelian_sign_cocycle";
        let c1_raw = generate_synthetic_mlp(
            2006,
            2,
            4,
            2,
            vec!["R".into(); 2],
            ActivationKind::OddCubic,
            Rat::new(1, 2),
            8,
        );
        let c1 = CircuitSpec::RecurrentMlpV1(c1_raw.clone());
        let c2 = CircuitSpec::RecurrentMlpV1(c1_raw);
        let meta = make_meta(id, "ADS26 Sec. 5.4 F_2^4 sign-flip holonomy obstruction on tied visits");
        let stmt = make_stmt(id, ProofMode::Exact, StateSubgroup::Gl, &c1, &c2, &meta, None);
        let mut wit = make_tied_witness(
            2,
            eye(2),
            eye(2),
            vec![(vec![0, 1, 2, 3], vec![Rat::one(); 4], None, None); 2],
            true,
        );
        wit.abelian_cocycle = Some(AbelianSignCocycle {
            width: 4,
            local_visit_signs: vec![vec![-1, 1, 1, 1], vec![1, 1, 1, 1]],
            global_sign: vec![1, 1, 1, 1],
            tied_pairs: vec![(0, 1)],
        });
        out.push(FrozenFixture {
            fixture_id: id.into(),
            category: "negative_inconsistent_visit".into(),
            expected_classical_verdict: Verdict::Reject,
            expect_whir_prove_succeeds: true, // Note: classical cocycle check catches it; Layer-2/semantic boundary!
            expected_whir_verdict: Verdict::AcceptExact, // demonstrates exact boundary: cocycle attachment is outside W1 R1CS unless arithmetized!
            statement: stmt,
            metadata: meta,
            circuit_1: c1,
            circuit_2: c2,
            witness: wit,
        });
    }

    // 14. Negative: ADS26 §5.5 Lemma 5.15 Nonabelian Scott factor-graph cycle obstruction (S_6)
    {
        let id = "neg_nonabelian_scott_cycle";
        let c1_raw = generate_synthetic_mlp(
            2007,
            2,
            3,
            2,
            vec!["R".into(); 2],
            ActivationKind::OddCubic,
            Rat::new(1, 2),
            8,
        );
        let c1 = CircuitSpec::RecurrentMlpV1(c1_raw.clone());
        let c2 = CircuitSpec::RecurrentMlpV1(c1_raw);
        let meta = make_meta(
            id,
            "ADS26 Lemma 5.15 nonabelian S_6 factor-graph cycle obstruction (holonomy swap01)",
        );
        let stmt = make_stmt(id, ProofMode::Exact, StateSubgroup::Gl, &c1, &c2, &meta, None);
        let mut wit = make_tied_witness(
            2,
            eye(2),
            eye(2),
            vec![(vec![0, 1, 2], vec![Rat::one(); 3], None, None); 2],
            true,
        );
        let id6 = vec![0, 1, 2, 3, 4, 5];
        let swap01 = vec![1, 0, 2, 3, 4, 5];
        let mut assigns = BTreeMap::new();
        assigns.insert("D0".into(), id6.clone());
        assigns.insert("D1".into(), id6.clone());
        assigns.insert("D2".into(), id6.clone());
        wit.scott_factor_graph = Some(ScottFactorGraph {
            degree: 6,
            factor_assignments: assigns,
            edges: vec![
                ScottEdge {
                    src: "D0".into(),
                    dst: "D1".into(),
                    theta_x: id6.clone(),
                    theta_y: id6.clone(),
                },
                ScottEdge {
                    src: "D1".into(),
                    dst: "D2".into(),
                    theta_x: id6.clone(),
                    theta_y: id6.clone(),
                },
                ScottEdge {
                    src: "D2".into(),
                    dst: "D0".into(),
                    theta_x: swap01,
                    theta_y: id6,
                },
            ],
        });
        out.push(FrozenFixture {
            fixture_id: id.into(),
            category: "negative_inconsistent_visit".into(),
            expected_classical_verdict: Verdict::Reject,
            expect_whir_prove_succeeds: true, // classical Scott graph check rejects; documents boundary
            expected_whir_verdict: Verdict::AcceptExact,
            statement: stmt,
            metadata: meta,
            circuit_1: c1,
            circuit_2: c2,
            witness: wit,
        });
    }

    // 15. Negative: Structurally close, behaviorally different (expansive sign-flip + understated Lipschitz)
    {
        let id = "neg_structurally_close_beh_different_understated_L";
        let c1_raw = generate_synthetic_mlp(
            2008,
            2,
            3,
            2,
            vec!["R".into(); 3],
            ActivationKind::Relu,
            Rat::from_i64(2),
            8,
        );
        let mut c2_raw = c1_raw.clone();
        c2_raw.blocks.get_mut("R").unwrap().b_out[0] =
            &c2_raw.blocks["R"].b_out[0] + &Rat::new(1, 8);
        let c1 = CircuitSpec::RecurrentMlpV1(c1_raw);
        let c2 = CircuitSpec::RecurrentMlpV1(c2_raw);
        let meta = make_meta(
            id,
            "Structurally close expansive circuit with prover-understated Lipschitz L = 1/2",
        );
        let stmt = make_stmt(
            id,
            ProofMode::Approx,
            StateSubgroup::Gl,
            &c1,
            &c2,
            &meta,
            Some(ApproxSpec {
                claimed_eps_0: Rat::zero(),
                claimed_eps_step: Rat::new(1, 8),
                claimed_eps_readout: Rat::zero(),
                claimed_lipschitz: Rat::new(1, 2), // FALSELY understated! True L > 2
                domain_bound_linf: Rat::from_i64(2),
                input_bound_linf: Rat::one(),
                decision_margin: Rat::one(),
            }),
        );
        let wit = make_tied_witness(
            3,
            eye(2),
            eye(2),
            vec![(vec![0, 1, 2], vec![Rat::one(); 3], None, None); 3],
            true,
        );
        out.push(FrozenFixture {
            fixture_id: id.into(),
            category: "negative_structurally_close_beh_diff".into(),
            expected_classical_verdict: Verdict::Reject,
            expect_whir_prove_succeeds: true, // structural group check passes, Layer-2 Lipschitz check REJECTS!
            expected_whir_verdict: Verdict::Reject,
            statement: stmt,
            metadata: meta,
            circuit_1: c1,
            circuit_2: c2,
            witness: wit,
        });
    }

    // 16. Negative: Behaviorally identical (cancelled pair of neurons) yet NOT structurally isomorphic
    {
        let id = "neg_behaviorally_equal_not_isomorphic";
        let blk1 = MlpBlock {
            w_in: vec![
                vec![Rat::zero(), Rat::zero()],
                vec![Rat::zero(), Rat::zero()],
            ],
            b_in: vec![Rat::zero(), Rat::zero()],
            w_out: vec![
                vec![Rat::zero(), Rat::zero()],
                vec![Rat::zero(), Rat::zero()],
            ],
            b_out: vec![Rat::zero(), Rat::zero()],
            b_inp: eye(2),
            alpha_res: Rat::new(1, 2),
            odd_cubic_coeff: Rat::new(1, 8),
        };
        // Cancelled hidden units: +u*phi(w*h) - u*phi(w*h) == 0 identically for all h!
        let blk2 = MlpBlock {
            w_in: vec![
                vec![Rat::one(), Rat::zero()],
                vec![Rat::one(), Rat::zero()],
            ],
            b_in: vec![Rat::zero(), Rat::zero()],
            w_out: vec![
                vec![Rat::one(), Rat::from_i64(-1)],
                vec![Rat::zero(), Rat::zero()],
            ],
            b_out: vec![Rat::zero(), Rat::zero()],
            b_inp: eye(2),
            alpha_res: Rat::new(1, 2),
            odd_cubic_coeff: Rat::new(1, 8),
        };
        let mut bm1 = BTreeMap::new();
        bm1.insert("R".into(), blk1);
        let mut bm2 = BTreeMap::new();
        bm2.insert("R".into(), blk2);
        let c1_raw = RecurrentMlpCircuit {
            state_dim: 2,
            hidden_dim: 2,
            input_dim: 2,
            activation: ActivationKind::OddCubic,
            schedule: vec!["R".into(); 2],
            blocks: bm1,
            e_in: eye(2),
            r: vec![Rat::one(), Rat::zero()],
            rb: Rat::zero(),
        };
        let c2_raw = RecurrentMlpCircuit {
            blocks: bm2,
            ..c1_raw.clone()
        };
        let c1 = CircuitSpec::RecurrentMlpV1(c1_raw);
        let c2 = CircuitSpec::RecurrentMlpV1(c2_raw);
        let meta = make_meta(
            id,
            "Behaviorally identical cancelled-neuron pair not in B_2 x GL_2 orbit of zero block",
        );
        let stmt = make_stmt(id, ProofMode::Exact, StateSubgroup::Gl, &c1, &c2, &meta, None);
        let wit = make_tied_witness(
            2,
            eye(2),
            eye(2),
            vec![(vec![0, 1], vec![Rat::one(), Rat::one()], None, None); 2],
            true,
        );
        out.push(FrozenFixture {
            fixture_id: id.into(),
            category: "negative_beh_equal_not_iso".into(),
            expected_classical_verdict: Verdict::Reject,
            expect_whir_prove_succeeds: false,
            expected_whir_verdict: Verdict::Reject,
            statement: stmt,
            metadata: meta,
            circuit_1: c1,
            circuit_2: c2,
            witness: wit,
        });
    }

    // 17. Negative: Incompatible tensor shapes (hidden_dim 3 vs 4)
    {
        let id = "neg_incompatible_tensor_shape";
        let c1_raw = generate_synthetic_mlp(
            2009,
            2,
            3,
            2,
            vec!["R".into(); 2],
            ActivationKind::OddCubic,
            Rat::new(1, 2),
            8,
        );
        let c2_raw = generate_synthetic_mlp(
            2009,
            2,
            4,
            2,
            vec!["R".into(); 2],
            ActivationKind::OddCubic,
            Rat::new(1, 2),
            8,
        );
        let c1 = CircuitSpec::RecurrentMlpV1(c1_raw);
        let c2 = CircuitSpec::RecurrentMlpV1(c2_raw);
        let meta = make_meta(id, "Incompatible hidden width (m=3 vs m=4) fails closed");
        let stmt = make_stmt(id, ProofMode::Exact, StateSubgroup::Gl, &c1, &c2, &meta, None);
        let wit = make_tied_witness(
            2,
            eye(2),
            eye(2),
            vec![(vec![0, 1, 2], vec![Rat::one(); 3], None, None); 2],
            true,
        );
        out.push(FrozenFixture {
            fixture_id: id.into(),
            category: "negative_incompatible_perm".into(),
            expected_classical_verdict: Verdict::Reject,
            expect_whir_prove_succeeds: false,
            expected_whir_verdict: Verdict::Reject,
            statement: stmt,
            metadata: meta,
            circuit_1: c1,
            circuit_2: c2,
            witness: wit,
        });
    }

    out
}
