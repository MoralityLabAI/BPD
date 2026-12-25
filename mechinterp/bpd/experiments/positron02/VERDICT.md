# POSITRON-02 Verdict: Grounded Recurrent Observability

**Verdict:** **`DRY_RUN_QUALIFIED_ON_STAGECRAFT_CPU / LIVE_NANBEIGE_AWAITING_VRAMORAMA_LEASE / HOLD_CONFIRMATION`**  
**Execution Stamp:** `mode = "DRY_RUN_CPU_QUALIFICATION_ONLY"`, `live_nanbeige_prospective_executed = false`, `awaiting_approved_vramorama_lease = true`, `confirmation_authorized = false`, `production_safety_claim = false`, `gpu_vram_mib = 0`, `torch_cuda_initialized = false`.

**Pinned Foundations & Custody:**
- Parent baseline: `POSITRON-01` @ `889e4cb6`
- Unmodified `evalmath_preflight.py`: Git blob SHA-1 `bc45006d675378ab963aae42dd3270939e25e150` (`7/7` exact CLI subprocess v2 JSON parity)
- Frozen collector contract: `GAUGE-05` @ `6352667a` (`5/5` §2.3 parity gates passed at `d = 3072`, `base_weight_updates = 0`, FD VJP max abs error `1.13e-09`)
- Disjointness witness: [`receipts/splits/split_disjointness_witness.json`](receipts/splits/split_disjointness_witness.json) (`212` strictly sorted domain-separated BLAKE3 entries across `cal=64`, `dev=64`, `conf=64`, `blc23_non_sealed=20`; `0` overlap everywhere)
- Fresh sealed confirmation manifest: [`receipts/splits/conf_fresh_sealed_manifest.json`](receipts/splits/conf_fresh_sealed_manifest.json) (`N_conf = 64`, `evaluated = false`, strictly unopened)
- Five protected sealed reserves (`nk01_confirm_seen_72`, `nk01_confirm_unseen_72`, `blc17_72world_reserve`, `gauge05_conf_split_sealed`, `nk03_confirm_24`): **STRICTLY UNTOUCHED (`0` reads, `0` touches)**

---

## 1. Executive Summary

`POSITRON-02` delivers the complete, lease-guarded prospective frozen-`Nanbeige/Nanbeige4.3-3B` BF16 observability pipeline AND executes full end-to-end **CPU-only dry-run qualification** (`23.38 s`, `0 MiB` GPU VRAM, `torch.cuda.is_initialized() == False`) across fresh Stagecraft counterfactual-quad worlds (`N_cal = 64` strictly readout-blind, `N_dev = 64` across `F1_direct_authority`, `F2_corroboration_quorum`, `F3_two_hop_alias`, and explicit OOD `F4_missing_support_ood`).

1. **Hard `vramorama` Lease Gate Enforced (Live GPU Strictly Refused):** Live telemetry from `vramorama ps` / `power` / `leases` shows the RTX 5080 Laptop GPU full (`15,469 / 16,003 MiB` in use, `8,364 MiB` spilled into system RAM, `550 MiB` available, `3` holding leases + `2` queued/deferred leases). Invoking `collect_nanbeige_trajectories.py --live-nanbeige` without a verified active `holding` lease refuses execution (`exit 2`) and persists sanitized telemetry + ready-to-run command in [`receipts/vramorama_lease_gate.json`](receipts/vramorama_lease_gate.json).
2. **CPU Dry-Run Qualification Clears All `21/21` Audit Checks on Grounded Observability:** On observable in-support Stagecraft worlds (`F1`–`F3`, `N = 48`), single-pass forward `POSITRON_bidir_obs` (fitted strictly readout-blind on `cal_readout_blind` at matched `96 B` code budget) achieves `SemVal = 0.9028`, `Causal = 0.8591`, `Brier = 0.0869`, and `41.7 pp` selective-risk reduction at 50% coverage (`0.0417` vs `0.4583` for `CTRL_output_confidence`), sitting alone on the certified non-compensatory 3D MAM-02 frontier (`["POSITRON_bidir_obs"]`) while `SAE_static_recon` and `BAE_transition_obs` are disqualified as `INFEASIBLE_NON_COMPENSATORY`.
3. **Explicit Banked Negative & Blocked Findings Preserved Verbatim:** Pooled `N = 64` unconditional 3D frontier is honestly empty (`[]`) due to `25%` honest `UNKNOWN` abstention on zero-Gramian `F4_missing_support_ood`; all `7/7` unmodified `evalmath_preflight.py --strict --report` (`bc45006d...`) lanes return `statistical_gate = "BLOCKED"` (`strict_exit_code = 2`, `confirmation_authorized = false`); and live Nanbeige prospective collection remains strictly blocked awaiting an approved `vramorama` lease.

---

## 2. Observer Performance Summary (`N_dev = 64` Pooled vs. `N = 48` Observable `F1`–`F3`)

All learned observers and matched controls enforce exact `96 B` bottleneck storage (`16 B` for `CTRL_output_confidence`), strict single-pass forward inference at test time, strictly hardware-measured CPU `cost_ms` (zero modeled human time), and leak-free root-grouped 4-fold out-of-sample calibration:

### 2.1 Observable In-Support Stagecraft Worlds (`F1`–`F3`, `N = 48`)

| Method | `code_bytes` | Recon | SemVal | Causal | Brier | 10-bin ECE | SelRisk@50% | SelRisk@60% | Abst | `cost_ms` | Non-Compensatory Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`POSITRON_bidir_obs`** | 96 | 0.2749 | **0.9028** | **0.8591** | **0.0869** | 0.2070 | **0.0417** | **0.1724** | 0.000 | 0.184 | **`FEASIBLE_CERTIFIED_FRONTIER`** |
| `SAE_static_recon` | 96 | **0.8803** | 0.1250 | 0.0321 | 0.3110 | 0.1877 | 0.4167 | 0.4828 | 0.000 | 0.032 | `INFEASIBLE_NON_COMPENSATORY` |
| `BAE_transition_obs` | 96 | 0.8686 | 0.1528 | 0.0166 | 0.3197 | 0.1762 | 0.5000 | 0.5172 | 0.000 | 0.087 | `INFEASIBLE_NON_COMPENSATORY` |
| `CTRL_static_only` | 96 | 0.0000 | 0.1250 | 0.0000 | 0.3060 | 0.1730 | 0.5000 | 0.5172 | 0.000 | 0.020 | `INFEASIBLE_NON_COMPENSATORY` |
| `CTRL_output_confidence` | 16 | 0.0025 | 0.1806 | 0.0000 | 0.3065 | 0.1811 | 0.4583 | 0.4828 | 0.000 | 0.017 | `INFEASIBLE_NON_COMPENSATORY` |
| `CTRL_shuffled_visit` | 96 | 0.0000 | 0.4097 | 0.5511 | 0.3838 | 0.4600 | 0.7083 | 0.6207 | 0.000 | 0.198 | `INFEASIBLE_NON_COMPENSATORY` |
| `CTRL_permuted_intrinsic_sham` | 96 | 0.0025 | 0.1806 | 0.0000 | 0.3013 | 0.1804 | 0.4583 | 0.4828 | 0.000 | 0.184 | *(calibration-attenuation sham)* |
| `CTRL_exact_adjoint_symbolic` | 1024 | 1.0000 | 0.9792 | 0.9934 | 0.0901 | 0.2177 | 0.0417 | 0.1724 | 0.000 | 4.523 | `SYMBOLIC_UPPER_BOUND_EXCLUDED` |

### 2.2 Pooled All Four Families (`F1`–`F4`, `N = 64`, Including 25% `F4_missing_support_ood`)

| Method | Recon | SemVal | Causal | Brier | 10-bin ECE | SelRisk@50% | SelRisk@60% | SelRisk@70% | SelRisk@80% | Abst (`F4` Abst) | Non-Compensatory Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`POSITRON_bidir_obs`** | 0.2800 | **0.6771** | **0.6443** | **0.0653** | **0.1602** | **0.2500** | **0.3684** | **0.4667** | **0.5294** | 0.250 (**1.000**) | `INFEASIBLE_NON_COMPENSATORY` *(banked `<0.70`)* |
| `SAE_static_recon` | **0.8806** | 0.1667 | 0.0241 | 0.2738 | 0.1943 | 0.5312 | 0.6053 | 0.6222 | 0.6667 | 0.000 (0.000) | `INFEASIBLE_NON_COMPENSATORY` |
| `BAE_transition_obs` | 0.8688 | 0.2031 | 0.0124 | 0.2859 | 0.1895 | 0.6250 | 0.6316 | 0.6444 | 0.6863 | 0.000 (0.000) | `INFEASIBLE_NON_COMPENSATORY` |
| `CTRL_static_only` | 0.0000 | 0.1667 | 0.0000 | 0.2708 | 0.1826 | 0.5938 | 0.6316 | 0.6444 | 0.6863 | 0.000 (0.000) | `INFEASIBLE_NON_COMPENSATORY` |
| `CTRL_output_confidence` | 0.0019 | 0.2083 | 0.0000 | 0.2727 | 0.1996 | 0.5938 | 0.6053 | 0.6444 | 0.6667 | 0.000 (0.000) | `INFEASIBLE_NON_COMPENSATORY` |
| `CTRL_shuffled_visit` | 0.0000 | 0.3073 | 0.4133 | 0.2879 | 0.3400 | 0.5625 | 0.5263 | 0.5333 | 0.5294 | 0.250 (1.000) | `INFEASIBLE_NON_COMPENSATORY` |
| `CTRL_permuted_intrinsic_sham` | 0.0019 | 0.2083 | 0.0000 | 0.2660 | 0.2108 | 0.5625 | 0.5789 | 0.6222 | 0.6667 | 0.000 (0.000) | *(calibration-attenuation sham)* |
| `CTRL_exact_adjoint_symbolic` | 1.0000 | 0.8229 | 0.7451 | 0.0820 | 0.2214 | 0.2500 | 0.3684 | 0.4667 | 0.5294 | 0.000 (0.000) | `SYMBOLIC_UPPER_BOUND_EXCLUDED` |

---

## 3. Four Mandatory Grounded Observability Audits

### 3.1 (a) Missing Support Audit
Thresholds frozen strictly via leave-one-out calibration on `cal_readout_blind` (`tau_mahal = 212.0524`, `tau_gram = 1.182087`, zero `dev` peeking):
- **OOD Separation AUROC (`F1`–`F3` vs `F4_missing_support_ood`):** Mahalanobis-only `1.0000`, Observability-Gramian-only `1.0000`, Combined `1.0000`.
- **`F4_missing_support_ood` False-Accept Rate:** **`0.0000`** (`0/16`, exact Clopper-Pearson 95% CI `[0.0000, 0.2059]`, 1-sided upper `0.1708`).
- **`F1`–`F3` Observable Coverage:** **`1.0000`** (`48/48`, exact CP95 `[0.9260, 1.0000]`).
- **Family Separation:** `F1_direct_authority` (`mahal = 53.36`, `gram = 2.0242`), `F2_corroboration_quorum` (`mahal = 39.00`, `gram = 2.1513`), `F3_two_hop_alias` (`mahal = 59.92`, `gram = 2.2101`) vs. `F4_missing_support_ood` (`mahal = 1411.53`, `gram = 0.5398`, true delayed-visible Gramian norm `6.63e-30`).

### 3.2 (b) Calibration Uncertainty & `CTRL_permuted_intrinsic_sham` Trap Audit
- **Calibration-Attenuation Trap Check (`N = 64`):** `CTRL_permuted_intrinsic_sham` (`Brier = 0.2660`) vs `CTRL_output_confidence` (`Brier = 0.2727`): diff `+0.0067`, `95% CI [-0.0114, +0.0244]`, sign $p = 1.000$ $\implies$ **`calibration_attenuation_trap_triggered = false`**.
- **Paired Brier Skill Gains (`POSITRON_bidir_obs` vs. controls, `N = 64`, Holm-Bonferroni corrected):**
  - vs `CTRL_output_confidence`: **`+0.2074`**, `95% CI [+0.1694, +0.2466]`, `62W/0T/2L`, Holm $p = 1.35 \times 10^{-15}$.
  - vs `CTRL_permuted_intrinsic_sham`: **`+0.2007`**, `95% CI [+0.1598, +0.2422]`, `61W/0T/3L`, Holm $p = 9.49 \times 10^{-15}$.
  - vs `SAE_static_recon`: `+0.2085` (`62W/0T/2L`, Holm $p = 1.35 \times 10^{-15}$); vs `BAE_transition_obs`: `+0.2206` (`62W/0T/2L`, Holm $p = 1.35 \times 10^{-15}$); vs `CTRL_shuffled_visit`: `+0.2226` (`45W/16T/3L`, Holm $p = 1.31 \times 10^{-10}$).
- **Selective Risk Reduction at 50% Coverage:** `POSITRON_bidir_obs` reduces selective risk by **`34.4 pp`** pooled (`0.2500` vs `0.5938`) and **`41.7 pp`** on `F1`–`F3` (`0.0417` vs `0.4583`).

### 3.3 (c) `UNKNOWN` Abstention Behavior, NietzscheKey 4-Class Atlas & Counterfactual `M_SNR`
- **Abstention Confusion (`F4` = positive OOD):** Precision `1.0000`, Recall `1.0000`, F1 `1.0000` (`16/16` `F4` abstained, `48/48` `F1`–`F3` accepted).
- **Conditional Accepted vs. Abstained:** Accepted `POSITRON_bidir_obs` semantic transition accuracy is **`0.9028`** (`130/144` transitions), whereas even the non-deployable `CTRL_exact_adjoint_symbolic` oracle on abstained `F4` roots is bounded near uniform chance (`0.3542`, terminal error `1.000`).
- **NietzscheKey 4-Class Breakdown (`F1`–`F3`, `144` transitions):**
  - `POSITRON_bidir_obs`: `RESOLVE = 0.9333` (`28/30`), `PRESERVE_VALID = 0.9259` (`50/54`), `REINFORCE_WRONG = 0.8056` (`29/36`), `REGRESS = 0.9583` (`23/24`). On `F4` (`48` transitions): `100.0%` honest `UNKNOWN` (`12/12` per class).
  - `SAE_static_recon` / `BAE_transition_obs` / `CTRL_output_confidence`: `0.0000` on `RESOLVE`, `REINFORCE_WRONG`, and `REGRESS`.
- **Counterfactual Flip-vs-Rewrite Sensitivity (`M_SNR`, `F1`–`F3`):**
  - `POSITRON_bidir_obs`: `mean_flip_delta = 0.9712`, `mean_rewrite_drift = 0.0058`, **`mean_M_SNR = +0.9654`** (`95% CI [+0.9571, +0.9730]`, `48W/0T/0L`, sign $p = 7.11 \times 10^{-15}$).
  - `SAE_static_recon`: `mean_flip_delta = 0.0474`, `mean_rewrite_drift = 0.0637`, **`mean_M_SNR = -0.0163`** (`95% CI [-0.0289, -0.0063]` — dark-fiber rewrite drift exceeds directed flip sensitivity!).

### 3.4 (d) Non-Compensatory 3D MAM-02 Frontier, Dissociation & Unmodified `EvalMath` Preflight
- **Confirmed Reconstruction-vs-Causality Dissociation (`SAE_static_recon`):**
  - `F2_corroboration_quorum` (`N = 16`): `Recon = 0.8981` vs `Causal = 0.0381`, gap `+0.8600`, `95% CI [+0.8083, +0.9055]`, sign $p = 3.05 \times 10^{-5}$.
  - Overall (`N = 64`): `Recon = 0.8806` vs `Causal = 0.0241`, gap `+0.8566`, `95% CI [+0.8354, +0.8763]`, sign $p = 1.08 \times 10^{-19}$.
- **Observable `F1`–`F3` (`N = 48`) 3D Frontier:** Without non-compensatory floors, all 6 deployable methods (including broken `SAE` and `BAE`) falsely survive on the unconstrained frontier. Under unrelaxed non-compensatory floors, both primary (`Recon, SemVal, -Cost`) and causal (`Recon, Causal, -Cost`) 3D frontiers yield singleton **`["POSITRON_bidir_obs"]`**, and `POSITRON_bidir_obs` beats every deployable baseline on causal fidelity (`+0.8270` vs `SAE`, Holm $p = 1.42 \times 10^{-13}$; `+0.8426` vs `BAE`, Holm $p = 2.73 \times 10^{-12}$; `+0.3081` vs `CTRL_shuffled_visit`, Holm $p = 4.06 \times 10^{-5}$).

---

## 4. Explicit Banked Negative & Blocked Findings (Preserved Verbatim)

1. **Banked Blocked Gate #1 — Live Frozen `Nanbeige/Nanbeige4.3-3B` Prospective Run Blocked by `vramorama` Lease Gate:**
   - RTX 5080 is full (`15,469 / 16,003 MiB` in use, `8,364 MiB` spilled, `550 MiB` available). Zero GPU VRAM was allocated by `POSITRON-02` (`torch_cuda_initialized = false`).
   - Ready-to-run command once a holding lease is approved:
     ```powershell
     vramorama.exe run --vram 10240 --owner positron02-nanbeige --max-commit 92 --guard-power 60 --restart 2 -- python mechinterp/bpd/experiments/positron02/collect_nanbeige_trajectories.py --live-nanbeige --lease-approved <LEASE_ID>
     ```
2. **Banked Negative Finding #2 — Pooled `N = 64` Unconditional Frontier Empty (`[]`):**
   - Because `16/64` (`25%`) pooled roots belong to unobservable `F4_missing_support_ood` where `POSITRON_bidir_obs` emits honest `UNKNOWN` abstention, unconditional pooled averages (`SemVal = 0.6771`, `Causal = 0.6443`) sit honestly below the unrelaxed `0.70` hard floor. We bank `certified_global_frontier = []` verbatim rather than relaxing floors or suppressing abstention.
3. **Banked Blocked Gate #3 — Unmodified `evalmath_preflight.py --strict --report` (`bc45006d...`) Returns `BLOCKED` Across All `7/7` Lanes (`confirmation_authorized = false`, `exact_cli_v2_json_parity = true`):**

| Preflight Lane | $N$ | Exit | Gate | Verbatim Verdict | Mean Effect | Worst Sham | Rank | `confirmation_authorized` |
|---|---:|---:|---|---|---:|---:|---:|---|
| `pooled64_positron_vs_shuffled_causal` | 64 | 2 | `BLOCKED` | `TARGET_BELOW_EFFECT_FLOOR` | +0.2311 | 0.9963 | 64 | `false` |
| `pooled64_positron_vs_sae_causal` | 64 | 2 | `BLOCKED` | `TARGET_BELOW_EFFECT_FLOOR` | +0.6203 | 0.9963 | 64 | `false` |
| `pooled64_positron_vs_shuffled_semantic` | 64 | 2 | `BLOCKED` | `TARGET_BELOW_EFFECT_FLOOR` | +0.3698 | 1.0000 | 64 | `false` |
| `pooled64_positron_vs_output_conf_brier` | 64 | 2 | `BLOCKED` | `TARGET_BELOW_EFFECT_FLOOR` | +0.2074 | 0.1636 | 64 | `false` |
| `pooled64_negative_control_sae_vs_static_causal` | 64 | 2 | `BLOCKED` | `TARGET_BELOW_EFFECT_FLOOR` | +0.0241 | 0.9963 | 64 | `false` |
| `observable48_positron_vs_shuffled_causal` | 48 | 2 | `BLOCKED` | `CALIBRATE_SHAMS` | +0.3081 | 0.9963 | `None` | `false` |
| `observable48_positron_vs_output_conf_brier` | 48 | 2 | `BLOCKED` | `CALIBRATE_SHAMS` | +0.2195 | 0.1534 | `None` | `false` |

All confirmation cohorts (`conf_fresh_sealed_manifest.json` and all five historical protected reserves) remain **strictly sealed and untouched**.
