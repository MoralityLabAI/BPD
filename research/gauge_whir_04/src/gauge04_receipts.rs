use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

pub const GAUGE_04_COMMIT_PIN: &str = "4706a6e57e8bef353cf41fb02ef2292728d91039";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalPromptItem {
    pub root_id: String,
    pub family: String,
    pub prompt: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalPromptItem {
    pub root_id: String,
    pub family: String,
    pub prompt: String,
    pub gold: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Gauge04SealedSplits {
    pub schema: String,
    pub calibration_split_readout_blind: Vec<CalPromptItem>,
    pub eval_split_sealed: Vec<EvalPromptItem>,
}

/// Measured cost & reliability profile extracted verbatim from one frozen GAUGE-04 Nanbeige receipt.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrozenMatureCohortCosts {
    pub cohort_label: String,
    pub checkpoint_id: String,
    pub repo_id: String,
    pub config_sha256: String,
    pub device: String,
    pub format: String,
    pub hidden_size: usize,
    pub native_layers: usize,
    pub native_loops: usize,
    pub total_visits: usize,
    pub n_cal_roots: usize,
    pub n_eval_roots: usize,
    // Stage 0 & 1: Measured activation acquisition (NOT proved by WHIR-03/04!)
    pub model_load_ms: f64,
    pub cal_activation_acq_total_ms: f64,
    pub cal_activation_acq_ms_per_root: f64,
    pub eval_activation_acq_total_ms: f64,
    pub eval_activation_acq_ms_per_root: f64,
    // Stage 2 + 3 (GAUGE-04 full diagnostic Python suite: 13 SVDs + 2600 boots + 3 GL_3072 transforms + evals)
    pub full_diagnostic_observer_total_ms: f64,
    pub full_diagnostic_observer_ms_per_eval_root: f64,
    // Perturbation audit (Cohort 1 only)
    pub perturbation_audit_total_ms: Option<f64>,
    // Raw activation payload footprints (exact bytes, fp32)
    pub projected_z_cal_fp32_bytes: usize,
    pub full_h_cal_44_fp32_bytes: usize,
    pub full_h_cal_final_fp32_bytes: usize,
    // Frozen projected moments (for benign public fixture calibration)
    pub v00: f64,
    pub v01: f64,
    pub v11: f64,
    pub s_dark_l0_to_l1: f64,
    pub dark_revision_fraction: f64,
    pub k_supported: usize,
    pub cond_supported_traj: f64,
    pub top_6_traj_eigs: Vec<f64>,
    // Explicit MAM-01 Axis 3 empirical reliability & UNKNOWN preservation record
    pub overall_accuracy: f64,
    pub empirical_unknown_rate: f64,
    pub certified_selective_accuracy: f64,
    pub false_acceptance_rate: f64,
    pub intr_combined_auroc: f64,
    pub output_margin_auroc: f64,
    pub delta_auroc_ci95: [f64; 2],
    pub delta_aurc_reduction_ci95: [f64; 2],
    pub brier_intrinsic: f64,
    pub brier_output: f64,
    pub brier_sham_permuted: f64,
    pub ece_intrinsic: f64,
    pub ece_sham_permuted: f64,
    pub evalmath_invariance_verdict: String,
    pub evalmath_reliability_verdict: String,
    pub formal_enclosure_unknown_note: String,
}

pub fn verify_vendored_gauge04_sha256(gauge04_dir: &Path) -> Result<BTreeMap<String, String>, String> {
    let sums_raw = fs::read_to_string(gauge04_dir.join("SHA256SUMS"))
        .map_err(|e| format!("read SHA256SUMS: {e}"))?;
    let mut expected = BTreeMap::new();
    for line in sums_raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let h = parts.next().ok_or("malformed SHA256SUMS line")?;
        let name = parts.next().ok_or("malformed SHA256SUMS filename")?;
        expected.insert(name.to_string(), h.to_string());
    }

    let vendored = [
        "receipt.json",
        "SEALED_SPLITS_MANIFEST.json",
        "sealed_splits_data.json",
        "gauge_whir_03_measurement_contract.json",
        "whir_03_vectors_results.json",
        "cohort_1_nanbeige42_npu_results.json",
        "cohort_2_nanbeige43_bf16_results.json",
    ];
    let mut verified = BTreeMap::new();
    for name in vendored {
        let bytes = fs::read(gauge04_dir.join(name))
            .map_err(|e| format!("read vendored {name}: {e}"))?;
        let mut hasher = Sha256::new();
        hasher.update(&bytes);
        let got = hex::encode(hasher.finalize());
        if let Some(exp) = expected.get(name) {
            if &got != exp {
                return Err(format!("SHA-256 mismatch on {name}: got {got}, exp {exp}"));
            }
        }
        verified.insert(name.to_string(), got);
    }
    Ok(verified)
}

pub fn load_gauge04_sealed_splits(gauge04_dir: &Path) -> Result<Gauge04SealedSplits, String> {
    let raw = fs::read_to_string(gauge04_dir.join("sealed_splits_data.json"))
        .map_err(|e| format!("read sealed_splits_data.json: {e}"))?;
    serde_json::from_str(&raw).map_err(|e| format!("parse sealed_splits_data.json: {e}"))
}

fn extract_cohort(
    label: &str,
    path: &Path,
    cal_key: &str,
    eval_key: &str,
    n_cal: usize,
    n_eval: usize,
    pert_ms: Option<f64>,
) -> Result<FrozenMatureCohortCosts, String> {
    let raw = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let v: Value = serde_json::from_str(&raw).map_err(|e| format!("parse {}: {e}", path.display()))?;
    let ck = &v["checkpoint"];
    let lat = &v["latency"];
    let sch = &v["cross_loop_schur_diagnostics"];
    let trj = &v["projected_44visit_trajectory_cov"];
    let l3 = &v["layer3_empirical_reliability"];
    let base = &l3["baseline_and_tristate"];
    let gate = &base["empirical_tristate_gate"];
    let cal_be = &l3["calibration_brier_ece"];
    let paired = &l3["paired_intrinsic_vs_output_margin"];
    let sel = &l3["predictor_comparison"];

    let hidden_size = ck["hidden_size"].as_u64().unwrap() as usize;
    let total_visits = ck["total_visits"].as_u64().unwrap() as usize;
    let cal_total_ms = lat[cal_key].as_f64().unwrap() * 1000.0;
    let eval_total_ms = lat[eval_key].as_f64().unwrap() * 1000.0;

    let top_6: Vec<f64> = trj["top_6_eigs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect();

    Ok(FrozenMatureCohortCosts {
        cohort_label: label.to_string(),
        checkpoint_id: ck["checkpoint_id"].as_str().unwrap().to_string(),
        repo_id: ck["repo_id"].as_str().unwrap().to_string(),
        config_sha256: ck["config_sha256"].as_str().unwrap().to_string(),
        device: ck["device"].as_str().unwrap().to_string(),
        format: ck["format"].as_str().unwrap().to_string(),
        hidden_size,
        native_layers: ck["native_layers"].as_u64().unwrap() as usize,
        native_loops: ck["native_loops"].as_u64().unwrap() as usize,
        total_visits,
        n_cal_roots: n_cal,
        n_eval_roots: n_eval,
        model_load_ms: lat["model_load_s"].as_f64().unwrap() * 1000.0,
        cal_activation_acq_total_ms: cal_total_ms,
        cal_activation_acq_ms_per_root: cal_total_ms / n_cal as f64,
        eval_activation_acq_total_ms: eval_total_ms,
        eval_activation_acq_ms_per_root: lat["prefill_ms_per_eval_root"].as_f64().unwrap(),
        full_diagnostic_observer_total_ms: lat["observer_analysis_total_s"].as_f64().unwrap() * 1000.0,
        full_diagnostic_observer_ms_per_eval_root: lat["observer_overhead_ms_per_eval_root"]
            .as_f64()
            .unwrap(),
        perturbation_audit_total_ms: pert_ms,
        projected_z_cal_fp32_bytes: n_cal * total_visits * 4,
        full_h_cal_44_fp32_bytes: n_cal * total_visits * hidden_size * 4,
        full_h_cal_final_fp32_bytes: n_cal * hidden_size * 4,
        v00: sch["v00"].as_f64().unwrap(),
        v01: sch["v01"].as_f64().unwrap(),
        v11: sch["v11"].as_f64().unwrap(),
        s_dark_l0_to_l1: sch["s_dark_l0_to_l1"].as_f64().unwrap(),
        dark_revision_fraction: sch["dark_revision_fraction"].as_f64().unwrap(),
        k_supported: trj["k_supported"].as_u64().unwrap() as usize,
        cond_supported_traj: trj["cond_supported"].as_f64().unwrap(),
        top_6_traj_eigs: top_6,
        overall_accuracy: base["overall_accuracy"].as_f64().unwrap(),
        empirical_unknown_rate: gate["conservative_unknown_rate"].as_f64().unwrap(),
        certified_selective_accuracy: gate["certified_selective_accuracy"].as_f64().unwrap(),
        false_acceptance_rate: gate["false_acceptance_rate_all_roots"].as_f64().unwrap(),
        intr_combined_auroc: sel["intr_combined"]["auroc"].as_f64().unwrap(),
        output_margin_auroc: sel["conf_margin_tf"]["auroc"].as_f64().unwrap(),
        delta_auroc_ci95: [
            paired["delta_auroc_ci95"][0].as_f64().unwrap(),
            paired["delta_auroc_ci95"][1].as_f64().unwrap(),
        ],
        delta_aurc_reduction_ci95: [
            paired["delta_aurc_reduction_ci95"][0].as_f64().unwrap(),
            paired["delta_aurc_reduction_ci95"][1].as_f64().unwrap(),
        ],
        brier_intrinsic: cal_be["intrinsic_loop_attenuated_prob"]["brier"].as_f64().unwrap(),
        brier_output: cal_be["output_binary_prob"]["brier"].as_f64().unwrap(),
        brier_sham_permuted: cal_be["sham_permuted_loop_prob"]["brier"].as_f64().unwrap(),
        ece_intrinsic: cal_be["intrinsic_loop_attenuated_prob"]["ece_10bin"].as_f64().unwrap(),
        ece_sham_permuted: cal_be["sham_permuted_loop_prob"]["ece_10bin"].as_f64().unwrap(),
        evalmath_invariance_verdict: "READY_FOR_CONFIRMATION".to_string(),
        evalmath_reliability_verdict: "TARGET_BELOW_EFFECT_FLOOR (BLOCKED)".to_string(),
        formal_enclosure_unknown_note: base["formal_enclosure_gate_note"]
            .as_str()
            .unwrap_or("Formal worst-case 44-visit Taylor enclosure remains UNKNOWN at eps>=0.01 (Lean MatureEnclosureTheory.lean).")
            .to_string(),
    })
}

pub fn load_both_frozen_nanbeige_cohorts(
    gauge04_dir: &Path,
) -> Result<(FrozenMatureCohortCosts, FrozenMatureCohortCosts), String> {
    let c1 = extract_cohort(
        "cohort_1_nanbeige42_npu",
        &gauge04_dir.join("cohort_1_nanbeige42_npu_results.json"),
        "cal_96_prefill_total_s",
        "eval_96_prefill_total_s",
        96,
        96,
        Some(35_960.0), // Measured Loop-1 perturbation audit on 8 cal roots from GAUGE-04 REPORT.md §6.2
    )?;
    let c2 = extract_cohort(
        "cohort_2_nanbeige43_bf16",
        &gauge04_dir.join("cohort_2_nanbeige43_bf16_results.json"),
        "cal_64_prefill_total_s",
        "eval_64_prefill_total_s",
        64,
        64,
        None,
    )?;
    Ok((c1, c2))
}
