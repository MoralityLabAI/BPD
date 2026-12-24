#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::time::Instant;

use gauge_whir_01::circuit::{
    apply_tied_mlp_gauge, blake3_circuit, canonical_json_bytes, generate_synthetic_mlp,
    ActivationKind, CircuitSpec, StateSubgroup,
};
use gauge_whir_01::fixtures::build_frozen_fixtures;
use gauge_whir_01::group::{exhaustive_search_block_orbit, FactoredPermWitness};
use gauge_whir_01::pknt::run_pknt_linkage_study;
use gauge_whir_01::rat::{eye, mat_det_and_inv, Rat};
use gauge_whir_01::verifier::{
    verify_classical, GaugeWitness, HashBoundMetadata, ProofMode, PublicStatement, Verdict,
    VisitBlockGauge, STATEMENT_SCHEMA_VERSION,
};
use gauge_whir_01::whir_logup::{
    blake3_receipt, prove_whir_logup, verify_whir_logup_independent, WhirLogUpReceipt,
    WHIR_BACKEND_PIN,
};
use serde::Serialize;

#[derive(Debug, Serialize)]
struct FixtureAuditEntry {
    fixture_id: String,
    category: String,
    expected_classical: Verdict,
    actual_classical: Verdict,
    classical_match: bool,
    classical_verify_us: u128,
    expected_whir: Verdict,
    whir_prove_ok: bool,
    whir_prove_us: Option<u128>,
    whir_verify_us: Option<u128>,
    whir_proof_bytes: Option<usize>,
    actual_whir: Verdict,
    whir_match: bool,
    classical_reasons: Vec<String>,
    whir_reasons: Vec<String>,
}

#[derive(Debug, Serialize)]
struct TamperTestEntry {
    tamper_id: String,
    description: String,
    rejected_fail_closed: bool,
    actual_verdict: Verdict,
    reasons: Vec<String>,
}

#[derive(Debug, Serialize)]
struct ScalingBenchmarkRow {
    config_id: String,
    state_dim_d: usize,
    hidden_dim_m: usize,
    visits_t: usize,
    schedule_kind: String,
    group_order_bm: String,
    exhaustive_status: String,
    exhaustive_us: Option<u128>,
    exhaustive_transporter_size: Option<usize>,
    exhaustive_stabilizer_size: Option<usize>,
    factored_factor_us: u128,
    factored_witness_bytes: usize,
    classical_explicit_verify_us: u128,
    classical_factored_verify_us: u128,
    classical_witness_json_bytes: usize,
    whir_security_bits: usize,
    whir_r1cs_gates: usize,
    whir_logup_lookups: usize,
    whir_w1_padded_len: usize,
    whir_w2_padded_len: usize,
    whir_prove_us: u128,
    whir_verify_us: u128,
    whir_proof_bytes: usize,
    prover_working_mem_bytes: usize,
    verifier_working_mem_bytes: usize,
    whir_verdict: Verdict,
}

#[derive(Debug, Serialize)]
struct NegativeCasesReport {
    total_fixtures: usize,
    classical_false_accepts: usize,
    classical_false_rejects: usize,
    classical_unknowns: usize,
    whir_false_accepts: usize,
    whir_false_rejects: usize,
    whir_unknowns: usize,
    tamper_tests_passed: usize,
    tamper_tests_total: usize,
    fixtures: Vec<FixtureAuditEntry>,
    tamper_tests: Vec<TamperTestEntry>,
}

#[derive(Debug, Serialize)]
struct BenchmarkSuiteReport {
    whir_backend_pin: String,
    zero_knowledge: bool,
    security_bits: usize,
    pow_bits: usize,
    rows: Vec<ScalingBenchmarkRow>,
}

fn bm_order_string(m: usize) -> String {
    let mut f = 1u128;
    for k in 2..=m as u128 {
        f = f.saturating_mul(k);
    }
    let two_m = 1u128 << m;
    f.saturating_mul(two_m).to_string()
}

fn write_json_pretty<T: Serialize>(path: &Path, val: &T) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create dir");
    }
    let s = serde_json::to_string_pretty(val).expect("serialize JSON");
    fs::write(path, format!("{s}\n")).expect("write JSON");
}

fn main() {
    let base_dir = Path::new(".");
    let fixtures_dir = base_dir.join("fixtures");
    let results_dir = base_dir.join("results");
    fs::create_dir_all(&fixtures_dir).expect("create fixtures dir");
    fs::create_dir_all(&results_dir).expect("create results dir");

    // 1. Freeze public synthetic fixtures BEFORE running any evaluation
    let fixtures = build_frozen_fixtures();
    let mut manifest_entries: BTreeMap<String, serde_json::Value> = BTreeMap::new();
    for fx in &fixtures {
        let fpath = fixtures_dir.join(format!("{}.json", fx.fixture_id));
        write_json_pretty(&fpath, fx);
        let bytes = fs::read(&fpath).expect("read written fixture");
        let digest = blake3::hash(&bytes).to_hex().to_string();
        manifest_entries.insert(
            fx.fixture_id.clone(),
            serde_json::json!({
                "file": format!("{}.json", fx.fixture_id),
                "category": fx.category,
                "blake3": digest,
                "bytes": bytes.len(),
                "expected_classical_verdict": fx.expected_classical_verdict,
                "expected_whir_verdict": fx.expected_whir_verdict,
            }),
        );
    }
    let manifest_path = fixtures_dir.join("FROZEN_FIXTURES_MANIFEST.json");
    write_json_pretty(
        &manifest_path,
        &serde_json::json!({
            "schema_version": "gauge-whir-01/frozen-fixtures-manifest/v1",
            "fixture_count": fixtures.len(),
            "whir_backend_pin": WHIR_BACKEND_PIN,
            "fixtures": manifest_entries,
        }),
    );

    // 2. Evaluate ALL frozen fixtures (classical + real 100-bit WHIR/LogUp) + receipt tamper tests
    let sec_bits = 100usize;
    let pow_bits = 12usize;
    let mut audit_entries = Vec::new();
    let mut classical_fa = 0usize;
    let mut classical_fr = 0usize;
    let mut classical_unk = 0usize;
    let mut whir_fa = 0usize;
    let mut whir_fr = 0usize;
    let mut whir_unk = 0usize;
    let mut sample_valid_receipt: Option<(CircuitSpec, CircuitSpec, WhirLogUpReceipt)> = None;

    for fx in &fixtures {
        let c_rep = verify_classical(
            &fx.statement,
            &fx.metadata,
            &fx.circuit_1,
            &fx.circuit_2,
            &fx.witness,
        );
        let is_c_accept = matches!(
            c_rep.verdict,
            Verdict::AcceptExact | Verdict::AcceptApproxMarginSafe
        );
        let exp_c_accept = matches!(
            fx.expected_classical_verdict,
            Verdict::AcceptExact | Verdict::AcceptApproxMarginSafe
        );
        if is_c_accept && !exp_c_accept {
            classical_fa += 1;
        }
        if !is_c_accept && exp_c_accept {
            classical_fr += 1;
        }
        if c_rep.verdict == Verdict::UnknownMarginUnresolved {
            classical_unk += 1;
        }

        let (whir_prove_ok, prove_us, verify_us, proof_bytes, actual_whir, whir_reasons) =
            match prove_whir_logup(
                &fx.statement,
                &fx.metadata,
                &fx.circuit_1,
                &fx.circuit_2,
                &fx.witness,
                sec_bits,
                pow_bits,
            ) {
                Ok(receipt) => {
                    let approx_wit = if fx.statement.mode == ProofMode::Approx {
                        Some(&fx.witness)
                    } else {
                        None
                    };
                    let chk = verify_whir_logup_independent(
                        &fx.circuit_1,
                        &fx.circuit_2,
                        &receipt,
                        approx_wit,
                    );
                    if sample_valid_receipt.is_none()
                        && fx.fixture_id == "pos_exact_odd_b3_gl2_T2"
                        && chk.verdict == Verdict::AcceptExact
                    {
                        sample_valid_receipt =
                            Some((fx.circuit_1.clone(), fx.circuit_2.clone(), receipt.clone()));
                    }
                    (
                        true,
                        Some(receipt.prove_elapsed_us),
                        Some(chk.verify_elapsed_us),
                        Some(chk.proof_bytes_len),
                        chk.verdict,
                        chk.reasons,
                    )
                }
                Err(e) => (false, None, None, None, Verdict::Reject, vec![e]),
            };

        let is_w_accept = matches!(
            actual_whir,
            Verdict::AcceptExact | Verdict::AcceptApproxMarginSafe
        );
        let exp_w_accept = matches!(
            fx.expected_whir_verdict,
            Verdict::AcceptExact | Verdict::AcceptApproxMarginSafe
        );
        if is_w_accept && !exp_w_accept {
            whir_fa += 1;
        }
        if !is_w_accept && exp_w_accept {
            whir_fr += 1;
        }
        if actual_whir == Verdict::UnknownMarginUnresolved {
            whir_unk += 1;
        }

        audit_entries.push(FixtureAuditEntry {
            fixture_id: fx.fixture_id.clone(),
            category: fx.category.clone(),
            expected_classical: fx.expected_classical_verdict,
            actual_classical: c_rep.verdict,
            classical_match: c_rep.verdict == fx.expected_classical_verdict,
            classical_verify_us: c_rep.verify_elapsed_us,
            expected_whir: fx.expected_whir_verdict,
            whir_prove_ok,
            whir_prove_us: prove_us,
            whir_verify_us: verify_us,
            whir_proof_bytes: proof_bytes,
            actual_whir,
            whir_match: actual_whir == fx.expected_whir_verdict,
            classical_reasons: c_rep.reasons,
            whir_reasons,
        });
    }

    // 2b. Independent checker fail-closed receipt tamper tests (6 distinct corruptions)
    let (base_c1, base_c2, base_receipt) =
        sample_valid_receipt.expect("sample valid receipt must exist");
    let mut tamper_tests = Vec::new();

    // T1: Flip 1 bit in WHIR proof payload
    {
        let mut r = base_receipt.clone();
        let mut bytes = hex::decode(&r.proof_bytes_hex).unwrap();
        let mid = bytes.len() / 2;
        bytes[mid] ^= 0x01;
        r.proof_bytes_hex = hex::encode(&bytes);
        let chk = verify_whir_logup_independent(&base_c1, &base_c2, &r, None);
        tamper_tests.push(TamperTestEntry {
            tamper_id: "tamper_flip_proof_bit".into(),
            description: "Flip 1 bit in serialized WHIR/LogUp proof payload".into(),
            rejected_fail_closed: chk.verdict == Verdict::Reject,
            actual_verdict: chk.verdict,
            reasons: chk.reasons,
        });
    }
    // T2: Tamper hash-bound metadata description
    {
        let mut r = base_receipt.clone();
        r.metadata.description.push_str(" [tampered]");
        let chk = verify_whir_logup_independent(&base_c1, &base_c2, &r, None);
        tamper_tests.push(TamperTestEntry {
            tamper_id: "tamper_metadata_description".into(),
            description: "Modify hash-bound metadata after proving".into(),
            rejected_fail_closed: chk.verdict == Verdict::Reject,
            actual_verdict: chk.verdict,
            reasons: chk.reasons,
        });
    }
    // T3: Swap circuit_2 with circuit_1 (digest mismatch)
    {
        let chk = verify_whir_logup_independent(&base_c1, &base_c1, &base_receipt, None);
        tamper_tests.push(TamperTestEntry {
            tamper_id: "tamper_swap_public_circuit".into(),
            description: "Verify valid receipt against mismatched public circuit_2".into(),
            rejected_fail_closed: chk.verdict == Verdict::Reject,
            actual_verdict: chk.verdict,
            reasons: chk.reasons,
        });
    }
    // T4: False zero-knowledge claim
    {
        let mut r = base_receipt.clone();
        r.zero_knowledge = true;
        let chk = verify_whir_logup_independent(&base_c1, &base_c2, &r, None);
        tamper_tests.push(TamperTestEntry {
            tamper_id: "tamper_false_zk_claim".into(),
            description: "Set zero_knowledge=true on Standard non-ZK WHIR receipt".into(),
            rejected_fail_closed: chk.verdict == Verdict::Reject,
            actual_verdict: chk.verdict,
            reasons: chk.reasons,
        });
    }
    // T5: Append 1 trailing garbage byte
    {
        let mut r = base_receipt.clone();
        r.proof_bytes_hex.push_str("00");
        r.proof_bytes_len += 1;
        let chk = verify_whir_logup_independent(&base_c1, &base_c2, &r, None);
        tamper_tests.push(TamperTestEntry {
            tamper_id: "tamper_trailing_garbage_byte".into(),
            description: "Append trailing garbage byte to proof payload".into(),
            rejected_fail_closed: chk.verdict == Verdict::Reject,
            actual_verdict: chk.verdict,
            reasons: chk.reasons,
        });
    }
    // T6: Wrong schema version
    {
        let mut r = base_receipt.clone();
        r.schema_version = "gauge-whir-01/receipt/v0-legacy".into();
        let chk = verify_whir_logup_independent(&base_c1, &base_c2, &r, None);
        tamper_tests.push(TamperTestEntry {
            tamper_id: "tamper_wrong_schema_version".into(),
            description: "Supply unknown receipt schema version".into(),
            rejected_fail_closed: chk.verdict == Verdict::Reject,
            actual_verdict: chk.verdict,
            reasons: chk.reasons,
        });
    }

    let tamper_passed = tamper_tests.iter().filter(|t| t.rejected_fail_closed).count();
    let neg_report = NegativeCasesReport {
        total_fixtures: fixtures.len(),
        classical_false_accepts: classical_fa,
        classical_false_rejects: classical_fr,
        classical_unknowns: classical_unk,
        whir_false_accepts: whir_fa,
        whir_false_rejects: whir_fr,
        whir_unknowns: whir_unk,
        tamper_tests_passed: tamper_passed,
        tamper_tests_total: tamper_tests.len(),
        fixtures: audit_entries,
        tamper_tests,
    };
    write_json_pretty(&results_dir.join("negative_cases_report.json"), &neg_report);

    // Save canonical sample receipt
    write_json_pretty(
        &results_dir.join("sample_whir_logup_receipt.json"),
        &base_receipt,
    );

    // 3. Phase 5 Scaling Benchmark Grid across sizes m in {2,3,4,6,8}, d in {2,4}, visits T in {1,2,4,8,16}
    let grid: Vec<(usize, usize, usize, &str)> = vec![
        (2, 2, 1, "tied_R"),
        (2, 2, 4, "tied_R"),
        (2, 3, 2, "tied_R"),
        (2, 3, 4, "tied_R"),
        (2, 4, 1, "tied_R"),
        (2, 4, 2, "tied_R"),
        (2, 4, 4, "tied_R"),
        (2, 4, 8, "tied_R"),
        (2, 4, 16, "tied_R"),
        (2, 6, 4, "tied_R"),
        (2, 8, 4, "tied_R"),
        (4, 4, 4, "tied_R"),
        (4, 8, 8, "tied_R"),
    ];

    let mut bench_rows = Vec::new();
    for (idx, &(d, m, t_visits, sched_kind)) in grid.iter().enumerate() {
        let cfg_id = format!("d{d}_m{m}_T{t_visits}");
        let sched = vec!["R".to_string(); t_visits];
        let c1_raw = generate_synthetic_mlp(
            5000 + idx as u64,
            d,
            m,
            d,
            sched,
            ActivationKind::OddCubic,
            Rat::new(1, 2),
            8,
        );
        // Non-trivial unimodular state gauge G (shear on first two coords)
        let mut g = eye(d);
        g[0][1] = Rat::from_i64(2);
        let (_, g_inv) = mat_det_and_inv(&g).unwrap();

        // Non-trivial cyclic-reversed permutation & alternating signs
        let perm: Vec<usize> = (0..m).map(|i| (i + 1) % m).rev().collect();
        let signs: Vec<Rat> = (0..m)
            .map(|i| if i % 2 == 0 { -Rat::one() } else { Rat::one() })
            .collect();
        let mut bmap = BTreeMap::new();
        bmap.insert("R".to_string(), (perm.clone(), signs.clone()));
        let c2_raw = apply_tied_mlp_gauge(&c1_raw, &g, &bmap).unwrap();

        // Exhaustive finite orbit control for m <= 4 (|B_2|=8, |B_3|=48, |B_4|=384)
        let (exh_status, exh_us, exh_trans, exh_stab) = if m <= 4 {
            let res = exhaustive_search_block_orbit(
                &c1_raw.blocks["R"],
                &c2_raw.blocks["R"],
                c1_raw.activation,
                Some((&g, &g_inv)),
            );
            (
                format!("exact_exhaustive_B_{m}"),
                Some(res.elapsed_us),
                Some(res.transporter_size),
                Some(res.stabilizer_size),
            )
        } else {
            (
                format!("skipped_combinatorial_explosion_|B_{m}|={}", bm_order_string(m)),
                None,
                None,
                None,
            )
        };

        let c1 = CircuitSpec::RecurrentMlpV1(c1_raw);
        let c2 = CircuitSpec::RecurrentMlpV1(c2_raw);
        let meta = HashBoundMetadata {
            fixture_id: cfg_id.clone(),
            description: format!("Scaling grid benchmark d={d}, m={m}, T={t_visits}"),
            provenance: "GAUGE-WHIR-01 Phase 5 benchmark".into(),
            non_claim_tag: "public-synthetic-cpu-only".into(),
        };
        let stmt = PublicStatement {
            schema_version: STATEMENT_SCHEMA_VERSION.to_string(),
            fixture_id: cfg_id.clone(),
            mode: ProofMode::Exact,
            state_subgroup: StateSubgroup::Gl,
            circuit_1_blake3: blake3_circuit(&c1),
            circuit_2_blake3: blake3_circuit(&c2),
            approx_spec: None,
            metadata_blake3: meta.blake3_hex(),
        };

        // Measure Schreier-Sims factoring overhead
        let tf0 = Instant::now();
        let fw = FactoredPermWitness::factor(&perm).unwrap();
        let factored_factor_us = tf0.elapsed().as_micros();
        let factored_bytes = canonical_json_bytes(&fw).len();

        let wit_explicit = GaugeWitness {
            state_gauges: vec![g.clone(); t_visits + 1],
            state_gauge_inverses: vec![g_inv.clone(); t_visits + 1],
            visit_block_gauges: (0..t_visits)
                .map(|_| VisitBlockGauge {
                    perm: perm.clone(),
                    factored_perm: None,
                    scales: signs.clone(),
                    alpha: None,
                    beta: None,
                })
                .collect(),
            abelian_cocycle: None,
            scott_factor_graph: None,
        };
        let wit_factored = GaugeWitness {
            state_gauges: vec![g; t_visits + 1],
            state_gauge_inverses: vec![g_inv; t_visits + 1],
            visit_block_gauges: (0..t_visits)
                .map(|_| VisitBlockGauge {
                    perm: perm.clone(),
                    factored_perm: Some(fw.clone()),
                    scales: signs.clone(),
                    alpha: None,
                    beta: None,
                })
                .collect(),
            abelian_cocycle: None,
            scott_factor_graph: None,
        };

        let wit_json_bytes = canonical_json_bytes(&wit_factored).len();
        let rep_exp = verify_classical(&stmt, &meta, &c1, &c2, &wit_explicit);
        let rep_fac = verify_classical(&stmt, &meta, &c1, &c2, &wit_factored);
        assert_eq!(rep_exp.verdict, Verdict::AcceptExact);
        assert_eq!(rep_fac.verdict, Verdict::AcceptExact);

        // Real 100-bit JohnsonBound WHIR + Haböck LogUp prove & independent verify!
        let receipt = prove_whir_logup(&stmt, &meta, &c1, &c2, &wit_factored, sec_bits, pow_bits)
            .expect("WHIR/LogUp proof must succeed on exact scaling grid");
        let chk = verify_whir_logup_independent(&c1, &c2, &receipt, None);
        assert_eq!(chk.verdict, Verdict::AcceptExact);

        // Analytical working-memory footprint for prover (DFT codewords at rate 1/4 + Merkle trees + sumcheck buffers)
        // vs verifier (sparse public R1CS + received proof + eq evaluation vectors).
        let w1_pad = receipt.arithmetization.w1_padded_len;
        let w2_pad = receipt.arithmetization.w2_padded_len;
        let r1cs_pad = receipt.arithmetization.r1cs_gates.max(16).next_power_of_two();
        // Prover: 4x blowup codewords (8B/elem) + BLAKE3 Merkle trees (2 * 4 * len * 32B) + ExtF sumcheck vectors (16B/elem)
        let prover_working_mem_bytes = (w1_pad * 4 * 8 + w1_pad * 8 * 32)
            + (w2_pad * 2 * 4 * 8 + w2_pad * 8 * 32)
            + (r1cs_pad * 4 * 16)
            + (w1_pad * 2 * 16)
            + (w2_pad * 3 * 16);
        // Verifier: proof bytes + public eq vectors (w1_pad + w2_pad + r1cs_pad) * 16B + sparse gates (~64B/gate)
        let verifier_working_mem_bytes = chk.proof_bytes_len
            + (w1_pad + w2_pad + r1cs_pad) * 16
            + receipt.arithmetization.r1cs_gates * 64;

        bench_rows.push(ScalingBenchmarkRow {
            config_id: cfg_id,
            state_dim_d: d,
            hidden_dim_m: m,
            visits_t: t_visits,
            schedule_kind: sched_kind.to_string(),
            group_order_bm: bm_order_string(m),
            exhaustive_status: exh_status,
            exhaustive_us: exh_us,
            exhaustive_transporter_size: exh_trans,
            exhaustive_stabilizer_size: exh_stab,
            factored_factor_us,
            factored_witness_bytes: factored_bytes,
            classical_explicit_verify_us: rep_exp.verify_elapsed_us,
            classical_factored_verify_us: rep_fac.verify_elapsed_us,
            classical_witness_json_bytes: wit_json_bytes,
            whir_security_bits: sec_bits,
            whir_r1cs_gates: receipt.arithmetization.r1cs_gates,
            whir_logup_lookups: receipt.arithmetization.logup_lookups,
            whir_w1_padded_len: w1_pad,
            whir_w2_padded_len: w2_pad,
            whir_prove_us: receipt.prove_elapsed_us,
            whir_verify_us: chk.verify_elapsed_us,
            whir_proof_bytes: chk.proof_bytes_len,
            prover_working_mem_bytes,
            verifier_working_mem_bytes,
            whir_verdict: chk.verdict,
        });
    }

    let bench_report = BenchmarkSuiteReport {
        whir_backend_pin: WHIR_BACKEND_PIN.to_string(),
        zero_knowledge: false,
        security_bits: sec_bits,
        pow_bits,
        rows: bench_rows,
    };
    write_json_pretty(&results_dir.join("benchmark_results.json"), &bench_report);

    // Render human-readable BENCHMARK_COMPARISON.md
    let mut md = String::new();
    md.push_str("# GAUGE-WHIR-01: Measured Scaling Comparison Table & Audit Summary\n\n");
    md.push_str(&format!(
        "- **Proof Backend:** `{}`\n- **Security:** `100`-bit provable `JohnsonBound` (`pow_bits = {}`, `starting_log_inv_rate = 2`, Goldilocks $\\mathbb{{F}}_p \\hookrightarrow \\mathbb{{F}}_{{p^2}}$, BLAKE3 Merkle & Fiat–Shamir)\n- **Zero Knowledge:** `false` (transparent standard-mode WHIR + unmasked sumchecks)\n- **Hardware:** CPU-only (zero GPU/QPU spend)\n\n",
        WHIR_BACKEND_PIN, pow_bits
    ));
    md.push_str("## 1. Scaling Comparison: Exhaustive Orbit vs. Factored Classical Witness vs. WHIR + LogUp\n\n");
    md.push_str("| Config | $|B_m|$ | Exhaustive Orbit (us) | Classical Explicit Verify (us) | Classical Factored Verify (us) | Witness JSON (B) | R1CS Gates | LogUp Lookups | WHIR+LogUp Prove (ms) | WHIR+LogUp Verify (ms) | WHIR+LogUp Proof (B) | Prover / Verifier Working Mem (KiB) | Verdict |\n");
    md.push_str("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|\n");
    for r in &bench_report.rows {
        let exh_str = match r.exhaustive_us {
            Some(u) => format!("{u} (|Iso|={}, |Aut|={})", r.exhaustive_transporter_size.unwrap_or(0), r.exhaustive_stabilizer_size.unwrap_or(0)),
            None => "infeasible".to_string(),
        };
        md.push_str(&format!(
            "| `{}` | {} | {} | {} | {} | {} | {} | {} | {:.2} | {:.2} | {} | {:.1} / {:.1} | `{:?}` |\n",
            r.config_id,
            r.group_order_bm,
            exh_str,
            r.classical_explicit_verify_us,
            r.classical_factored_verify_us,
            r.classical_witness_json_bytes,
            r.whir_r1cs_gates,
            r.whir_logup_lookups,
            r.whir_prove_us as f64 / 1000.0,
            r.whir_verify_us as f64 / 1000.0,
            r.whir_proof_bytes,
            r.prover_working_mem_bytes as f64 / 1024.0,
            r.verifier_working_mem_bytes as f64 / 1024.0,
            r.whir_verdict,
        ));
    }

    md.push_str("\n## 2. Frozen Fixture Suite & Fail-Closed Negative Audit\n\n");
    md.push_str(&format!(
        "- **Total frozen fixtures:** {}\n- **Classical verifier:** False Accepts = `{}`, False Rejects = `{}`, Conservative `UNKNOWN` = `{}`\n- **WHIR+LogUp independent checker:** False Accepts = `{}`, False Rejects = `{}`, Conservative `UNKNOWN` = `{}`\n- **Cryptographic receipt tamper tests rejected fail-closed:** `{}/{}`\n\n",
        neg_report.total_fixtures,
        neg_report.classical_false_accepts,
        neg_report.classical_false_rejects,
        neg_report.classical_unknowns,
        neg_report.whir_false_accepts,
        neg_report.whir_false_rejects,
        neg_report.whir_unknowns,
        neg_report.tamper_tests_passed,
        neg_report.tamper_tests_total,
    ));
    md.push_str("| Fixture ID | Category | Expected Classical | Actual Classical | Expected WHIR | Actual WHIR | WHIR Proof (B) | WHIR Verify (ms) |\n");
    md.push_str("|---|---|---|---|---|---|---:|---:|\n");
    for e in &neg_report.fixtures {
        md.push_str(&format!(
            "| `{}` | `{}` | `{:?}` | `{:?}` | `{:?}` | `{:?}` | {} | {} |\n",
            e.fixture_id,
            e.category,
            e.expected_classical,
            e.actual_classical,
            e.expected_whir,
            e.actual_whir,
            e.whir_proof_bytes
                .map(|b| b.to_string())
                .unwrap_or_else(|| "—".into()),
            e.whir_verify_us
                .map(|u| format!("{:.2}", u as f64 / 1000.0))
                .unwrap_or_else(|| "—".into()),
        ));
    }

    md.push_str("\n> **Proof-Engine Boundary Note (`neg_abelian_sign_cocycle`, `neg_nonabelian_scott_cycle`):** In these two intentional boundary fixtures, the core circuit witness (`C1 == C2`, `g = id`) satisfies all arithmetized Layer-1 R1CS + LogUp equations (`AcceptExact` in WHIR+LogUp), while the attached quotient-lift cocycle / Scott factor-graph obstruction fails at Layer 2 (`Reject` in the classical semantic verifier). This demonstrates concretely that WHIR+LogUp certifies **only** what is explicitly arithmetized in the constraint system, never un-arithmetized side-car claims.\n");

    // 4. Phase 4 PKNT Linkage Study
    let pknt_rep = run_pknt_linkage_study();
    write_json_pretty(&results_dir.join("pknt_linkage_report.json"), &pknt_rep);

    md.push_str("\n## 3. Phase 4: PKNT III Linkage — Observed Behavioral Distortion vs. Certified Bounds\n\n");
    md.push_str(&format!(
        "- **Frozen PKNT III Seed 0 (`stego-bench@a10e2082`) under exact $B_6 \\times (\\mathbb{{Q}}^\\times)^2 \\times \\mathrm{{GL}}_2$ shear gauge:** max score difference across all 16 inputs = `{:.3e}`, opposite-cue dark-fiber conflicts preserved = `{}`.\n\n",
        pknt_rep.pknt_seed0_exact_gauge_max_score_diff,
        pknt_rep.pknt_seed0_opposite_cue_dark_fiber_preserved,
    ));
    md.push_str("| Regime | Horizon $T$ | Certified $L$ | Step Defect $\\varepsilon_{\\text{step}}$ | Observed Max Distortion | Certified Readout Bound | Margin $\\gamma$ | Sign Flip Observed | Verdict |\n");
    md.push_str("|---|---:|---|---|---:|---:|---:|---|---|\n");
    for row in &pknt_rep.horizon_distortion_sweep {
        md.push_str(&format!(
            "| `{}` | {} | `{}` | `{}` | {:.6} | {:.6} | {:.6} | `{}` | `{:?}` |\n",
            row.regime,
            row.horizon_t,
            row.certified_lipschitz,
            row.certified_step_defect,
            row.observed_max_readout_distortion,
            row.certified_readout_bound,
            row.decision_margin,
            row.sign_flip_observed,
            row.verifier_verdict,
        ));
    }
    md.push_str("\n### Structural-Check-Passes / Behavioral-Assurance-Fails Counterexamples\n\n");
    for cx in &pknt_rep.counterexamples {
        md.push_str(&format!(
            "- **{} — {}:** `structural_check_passed = {}`, `behavioral_assurance_failed = {}`\n",
            cx.id, cx.title, cx.structural_check_passed, cx.behavioral_assurance_failed
        ));
    }

    fs::write(results_dir.join("BENCHMARK_COMPARISON.md"), &md)
        .expect("write BENCHMARK_COMPARISON.md");

    // 5. Reproduction Receipt & BLAKE3SUMS
    let artifact_files = [
        "fixtures/FROZEN_FIXTURES_MANIFEST.json",
        "results/negative_cases_report.json",
        "results/benchmark_results.json",
        "results/BENCHMARK_COMPARISON.md",
        "results/pknt_linkage_report.json",
        "results/sample_whir_logup_receipt.json",
    ];
    let mut blake3_map = BTreeMap::new();
    let mut sums_txt = String::new();
    for rel in &artifact_files {
        let p = base_dir.join(rel);
        let bytes = fs::read(&p).expect("read artifact for blake3");
        let h = blake3::hash(&bytes).to_hex().to_string();
        blake3_map.insert((*rel).to_string(), h.clone());
        sums_txt.push_str(&format!("{h}  {rel}\n"));
    }
    fs::write(results_dir.join("BLAKE3SUMS"), &sums_txt).expect("write BLAKE3SUMS");
    write_json_pretty(
        &results_dir.join("REPRODUCTION_RECEIPT.json"),
        &serde_json::json!({
            "schema_version": "gauge-whir-01/reproduction-receipt/v1",
            "whir_backend_pin": WHIR_BACKEND_PIN,
            "zero_knowledge": false,
            "security_bits": sec_bits,
            "pow_bits": pow_bits,
            "sample_valid_whir_receipt_blake3": blake3_receipt(&base_receipt),
            "classical_false_accepts": classical_fa,
            "classical_false_rejects": classical_fr,
            "whir_false_accepts": whir_fa,
            "whir_false_rejects": whir_fr,
            "tamper_tests_passed": format!("{}/{}", tamper_passed, neg_report.tamper_tests_total),
            "artifact_blake3": blake3_map,
        }),
    );

    println!(
        "GAUGE-WHIR-01 complete: {} frozen fixtures, {}/{} tamper rejections, {} scaling configs, {} PKNT counterexamples.",
        fixtures.len(),
        tamper_passed,
        neg_report.tamper_tests_total,
        bench_report.rows.len(),
        pknt_rep.counterexamples.len(),
    );
}
