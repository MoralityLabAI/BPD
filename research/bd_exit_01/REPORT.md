# BD-EXIT-01: Calibrated Adaptive Loop Depth with Matched Local JVP Transport & False-Convergence Auditing

**Verdict:** **`CONDITIONAL`** (automated preregistered rule in [`PREREGISTRATION.json`](PREREGISTRATION.json) and [`receipts/confirm_evaluation.json`](receipts/confirm_evaluation.json): **`30m_q2_ord` passes 10/10** primary preregistered criteria at `save_8v`; **`30m_q1_ord` passes 8/10**, beating fixed-depth, random-exit, raw-margin, and raw stationary-convergence baselines by `+8.75` to `+13.65 pp` with Holm $p \le 3.85 \times 10^{-4}$ while tying `bd_exit_no_jvp` at `save_8v` and showing `-8.3 pp` worst-family regression on `F3`).

---

## 1. Executive Summary & Pinned Provenance

| Artifact / Pin | Reference / SHA-256 |
|---|---|
| **Theory Pin (Astra 04–07)** | [`MoralityLabAI/RSITopology @ b2bc6bfff489c2cb32d8029b6f3cef705a17e407`](https://github.com/MoralityLabAI/RSITopology/tree/b2bc6bfff489c2cb32d8029b6f3cef705a17e407/research/kdv-holonomy-01) (`resolution/PROOF.md`, `fixed/README.md`, `fixed/GAP.md`) |
| **Starting Base (Deli-Overlay #483)** | [`MoralityLabAI/BPD#483 @ f3fb60c732d026f2c48dc4438ff23164279de7da`](https://github.com/MoralityLabAI/BPD/pull/483) |
| **Checkpoint Mirror** | [`AlephFunk/qwen-gimme-02-30m-checkpoints @ 051b3bac`](https://huggingface.co/AlephFunk/qwen-gimme-02-30m-checkpoints/tree/051b3bacec69efaff875b9889216bba679101d5b) |
| **`30m_q1_ord` (`P4 A4^4 B4^2 M4^2 C8`, 44v)** | `model.safetensors` SHA-256 `00f03ac87a0ed24af7caa79a7163013e87542a2302e49fd6c8e470361fbd7f3d` (`base_weight_updates = 0`) |
| **`30m_q2_ord` (`P4 ((A4)^2 B4 M4)^2 C8`, 44v)** | `model.safetensors` SHA-256 `947c2e5bcf074ef5a0a90b1be88af3a2fb91375696f4535b665c6abd773c3180` (`base_weight_updates = 0`) |
| **Preregistration Lock** | [`PREREGISTRATION.json`](PREREGISTRATION.json) (locked strictly prior to `confirm` extraction; `sealed_reads = 0`) |
| **Frozen Policy Manifests** | [`receipts/frozen_policies_30m_q1_ord.json`](receipts/frozen_policies_30m_q1_ord.json), [`receipts/frozen_policies_30m_q2_ord.json`](receipts/frozen_policies_30m_q2_ord.json) (fitted on `train`, calibrated on `cal`, frozen strictly before `confirm` extraction) |
| **Sealed Confirm Receipts** | [`receipts/confirm_evaluation.json`](receipts/confirm_evaluation.json), [`receipts/confirm_per_root_30m_q1_ord.jsonl`](receipts/confirm_per_root_30m_q1_ord.jsonl), [`receipts/confirm_per_root_30m_q2_ord.jsonl`](receipts/confirm_per_root_30m_q2_ord.jsonl) |

### Key Findings

1. **LSA-Typed Loop-Depth Reduction vs. Naive Stage-Skipping Truncation (Phase 0 Finding):**
   Exiting directly from intermediate core stages (`A4` or `B4`) into Coda `C8` breaks the Loop Schedule Algebra (LSA) pipeline contract (`P4 -> A4 -> B4 -> M4 -> C8`) and collapses both `30m_q1_ord` and `30m_q2_ord` to `50.0%` chance ([`receipts/phase0_competence_probe.json`](receipts/phase0_competence_probe.json)). Preserving the typed stage pipeline while reducing loop repetition counts (`P4 -> A4^r_A -> B4^r_B -> M4^r_M -> C8`) restores smooth, online-causal depth progression on both architectures ([`receipts/phase0b_lsa_depth_probe.json`](receipts/phase0b_lsa_depth_probe.json)):
   - **`30m_q1_ord` confirm ladder (`24v -> 44v`):** `65.4% -> 73.8% -> 78.8% -> 80.0% -> 91.2% -> 91.2%` (`+25.8 pp` gradient).
   - **`30m_q2_ord` confirm ladder (`24v -> 44v`):** `66.7% -> 82.1% -> 85.0% -> 89.6%` (`+22.9 pp` gradient).

2. **Empirical Confirmation of Astra 04–07 (`KDV-HOLONOMY-04..07`):**
   Stationary state displacement (`ordinary_convergence`: exit when $\|\Delta h_v\| / \|h_v\| \le \tau$) fails catastrophically on late-overwrite and revocation-override false-convergence traps—**even when those trajectories look geometrically stationary** (`disp_rel <= cal_median`):
   - On `30m_q1_ord` at `save_8v`, `ordinary_convergence` suffers **`51.6%`** failure on stationary-geometry false-convergence traps (`-20.8 pp` worst-family regression on `F2` and `F5`). `bd_exit_calibrated` cuts stationary-trap failures by **5.3×** to **`9.7%`** (`+8.75 pp` preservation, Holm $p = 1.33 \times 10^{-4}$).
   - On `30m_q2_ord` at `save_8v`, `ordinary_convergence` is **DISQUALIFIED** by the anti-triviality gate (`early_exit_rate > 95%`) while suffering **`37.5%`** stationary-trap failure (`-25.0 pp` worst-family regression on `F4`). `bd_exit_calibrated` passes all non-triviality gates, cuts stationary-trap failures by **12×** to **`3.1%`**, and restricts worst-family regression to **`-2.1 pp`** (`+4.58 pp` preservation, Holm $p = 3.82 \times 10^{-2}$).

3. **Matched Local JVP Transport & Transverse Flux Pay for Their Own Exact Compute Overhead—Most Strongly on Nested `Q2`:**
   Because a last-token perturbation through any 4-layer causal stage uses exact prefix-cached single-token execution (`max_abs_err <= 4.77e-7` vs full sequence), exact centered finite-difference JVP probes cost only `8 / S` visits per direction per evaluated exit (`0.31v` mean overhead on `Q2` and `0.46v` on `Q1` at `save_8v` for all 3 directions: trajectory tangent + Astra 04–07 orthogonal transverse probe + label-free readout contrast probe).
   - On nested **`30m_q2_ord`**, pure **`jvp_flux_only`** (just the 6 local JVP features, after paying `0.31v` overhead) achieves **`98.8%` preservation, `89.2%` GT accuracy, `-2.1 pp` worst-family regression, and `0.0%` stationary-trap failure** at `save_8v` (`7.69v` net saved). At **`save_12v`** (**`11.61v` net saved = 26.4% compute reduction**), `jvp_flux_only` maintains **`89.6% == 89.6%` exact full-depth GT accuracy**, `97.5%` preservation (`+12.7 pp` over equal-compute fixed depth), `-2.1 pp` worst-family regression, and `3.1%` stationary-trap failure (vs `12.5%` for `bd_exit_no_jvp` and `75.0%` for `ordinary_convergence`).
   - On flat **`30m_q1_ord`**, `bd_exit_calibrated` strongly outperforms `fixed_depth_matched` (`+13.65 pp`, Holm $p = 5.27 \times 10^{-6}$), `random_exit_matched` (`+10.22 pp`, Holm $p = 5.00 \times 10^{-9}$), `ordinary_convergence` (`+8.75 pp`, Holm $p = 1.33 \times 10^{-4}$), and `margin_only_raw` (`+8.75 pp`, Holm $p = 3.85 \times 10^{-4}$), while tying the strong multi-feature non-JVP ablation `bd_exit_no_jvp` at `save_8v` (`97.1%` vs `97.5%`, paired delta `-0.42 pp`, 95% CI `[-2.08, +0.83]`, Holm $p = 1.00$). Hence the honest overall verdict is **`CONDITIONAL`**.

4. **Finite-Sample Conformal Risk Control Transfers Cleanly to Disjoint `confirm`:**
   Exact Clopper-Pearson root-level risk control (`UCB <= alpha = 0.05`, $\delta = 0.10$, calibrated strictly on `60` `cal` roots) holds on `confirm` for every policy (`0.0%` root disagreement on `Q1` with `3.29v` net saved; `0.8%` root disagreement on `Q2` with `5.79v` net saved vs `1.90v` for `ordinary_convergence`). Empirical split-conformal play-risk control at `alpha = 0.05` saves **`7.00v` net** on `Q1` (`2.9%` realized risk $\le 5\%$) and **`12.91v` net** on `Q2` (`4.6%` realized risk $\le 5\%$), saving **4.9×–5.6× more visits** than `ordinary_convergence` at matched risk.

---

## 2. Theoretical Foundation & Experimental Protocol

### 2.1 Connection to Astra 04–07 (`KDV-HOLONOMY-04..07`)
In `MoralityLabAI/RSITopology @ b2bc6bff` (`resolution/PROOF.md`, `fixed/README.md`, `fixed/GAP.md`), Astra proves that while linear depth bounds follow from Bézout certificates, specific recurrent/nonlinear dynamics (exemplified by the $d=4$ $(4,1)$ rational KP fixed field in `KDV-HOLONOMY-07`) sustain **non-vanishing conserved flux** across long resolution trajectories. Operationally for looped transformers:
- A small single-step state displacement $\|\Delta_k\| = \|h_{v_k} - h_{v_{k-1}}\|_2 \approx 0$ does **not** certify convergence to the correct fixed point; unresolved override or lineage flux can remain latent in transverse directions of the local stage Jacobian $J_k = \partial F_k / \partial h_{v_{k-1}}$.
- We therefore measure four distinct signal families at each online-causal decision boundary $k$:
  1. **State displacement:** `disp_abs`, `disp_rel`, `disp_cos`, `disp_accel`, `disp_same_stage_rel`.
  2. **Pre-exit logit margins:** zero-cost raw tied `lm_head` logit-lens (`abs_margin_lens`, `entropy_lens`, delta, flip, streak) AND an adversarially strong **train-only linear tuned-lens readout** (`abs_margin_probe`, `entropy_probe`, delta, flip, streak, `probe_lens_agree`) shared identically by `margin_only_tuned` and learned policies (`0.0` extra visits).
  3. **Trajectory energy:** `energy_state`, `energy_kinetic`, `energy_cum_tortuosity` ($\sum_{j \le k}\|\Delta_j\| / \|h_{v_k} - h_{\text{prelude}}\|$), `energy_log_flux`.
  4. **Matched local JVP transport residual & transverse flux probes:** exact centered finite-difference JVP in FP32 ($\varepsilon_k = 10^{-3}\max(\|h_{v_{k-1}}\|_2, 1)$) through the exact 4-layer causal stage operator $F_k$ at token $S-1$ using cached prefix KV/GatedDeltaNet states (`prefix_cache_max_abs_err <= 4.77e-7`):
     - `jvp_transport_resid`: $\|\Delta_k - J_k \Delta_{k-1}\|_2 / (\|\Delta_k\|_2 + \|J_k \Delta_{k-1}\|_2 + 10^{-8})$, `jvp_tangent_gain` ($\|J_k u_k\|_2$), `jvp_tangent_cos`.
     - `jvp_ortho_flux` ($\|(J_k - I) w^\perp_k\|_2$), `jvp_ortho_gain` ($\|J_k w^\perp_k\|_2$) along a deterministic prompt-independent vector $w^\perp_k \perp \{h_{v_{k-1}}, u_k\}$.
     - `jvp_readout_flux` ($\|(J_k - I) w^{\text{read}}_k\|_2$) along the label-free contrast direction $\text{embed}(\text{ACTIVE}) - \text{embed}(\text{VOID})$ orthogonalized against $h_{v_{k-1}}$.

### 2.2 Benchmark, Competence Verification & Firewall
- **Seed band & Firewall:** Fresh seeds `[2027800001 .. 2027800320]` verified via `SealedReserveFirewall` (`sealed_reads = 0`, zero overlap with any historic BPD/BAE/Gimme reserve).
- **Strict Split & Vocabulary Disjointness:** `train` (100 roots / 200 plays), `cal` (60 / 120), `dev` (40 / 80), `confirm` (120 / 240). Keys, lineage nodes, and auditor names are strictly disjoint across all four splits. Every root generates a matched counterfactual pair `(orig, cf)` with opposite single-token ground-truth labels (`ACTIVE` / `VOID`).
- **Pre-Lock Competence Qualification (Phase 0 / 0b on `dev`):** Initial `F5_lineage_3hop_branch` scored `50.0%` (`0%` both-polarities on `Q1`) and was replaced **prior to locking `PREREGISTRATION.json`** with `F5_kv_double_flip` (`75.0%` full-depth on both arms). All five locked families (`F1_kv_direct_recall`, `F2_kv_late_overwrite`, `F3_lineage_chain_2hop`, `F4_lineage_revocation_override`, `F5_kv_double_flip`) achieve `75%–100%` full-depth accuracy on `confirm` (`91.25%` overall on `Q1`, `89.58%` overall on `Q2`).
- **Strict Seal Ordering (UTC-auditable):**
  1. `PREREGISTRATION.json` locked (`2027-01-01T12:43:06Z`),
  2. `train`/`cal`/`dev` extracted, policies fitted strictly on `train` (root-grouped 5-fold CV) and calibrated strictly on `cal` -> `frozen_policies_{q1,q2}.json` written (`13:18:51Z` / `13:19:01Z`),
  3. Sealed `confirm` extracted strictly afterwards (`13:19:44Z` / `13:34:06Z`) and evaluated **once** (`13:44:37Z`).

### 2.3 Exact Compute Billing & Anti-Triviality Gates
- **Exact Overhead Billing:** Every evaluated decision point bills `8 * jvp_dirs / seq_len` sequence-equivalent visits (`jvp_dirs = 0` for non-JVP policies, `1` for `bd_exit_jvp_tangent`, `3` for `jvp_flux_only` and `bd_exit_calibrated`; `mean_S = 201.8` on `confirm`). Net saved visits equal `gross_saved(exit_step) - n_evals * (8 * jvp_dirs / seq_len)`.
- **Equal-Compute Controls:** Every operating point is compared both against `cal`-calibrated peers AND against exact realized-compute-matched `fixed_depth_matched` (convex combination of adjacent fixed depths at the policy's exact realized `confirm` net savings) and `random_exit_matched` (200-draw maximum-entropy random exit matching exact realized net savings).
- **Hard Non-Triviality Gates (prohibiting trivial all-exit / all-continue wins):** An operating point passes (`PASS`) only if `mean_net_saved >= 2.0v`, `0.05 <= early_exit_rate <= 0.95`, and `exit_visit_std >= 1.0v`; otherwise it is marked `DISQ`.

---

## 3. Sealed Confirm Results (`120` Disjoint Roots / `240` Plays per Arm)

### 3.1 Fixed-Depth LSA Ladder on Disjoint `confirm`

| Arm | Step 0 (`24v`, `-20v`) | Step 1 (`28v`, `-16v`) | Step 2 (`32v`/`40v`) | Step 3 (`36v`/`44v`) | Step 4 (`40v`, `-4v`) | Step 5 (`44v`, `0v`) |
|---|---:|---:|---:|---:|---:|---:|
| **`30m_q1_ord`** GT Acc (`FC rate`) | `65.4%` (`30.6%`) | `73.8%` (`22.8%`) | `78.8%` (`18.3%`) | `80.0%` (`16.0%`) | `91.2%` (`3.7%`) | **`91.25%`** (`0.0%`) |
| **`30m_q2_ord`** GT Acc (`FC rate`) | `66.7%` (`26.0%`) | `82.1%` (`15.8%`) | `85.0%` (`5.6%`) | **`89.58%`** (`0.0%`) | — | — |

*(Note: On `Q2`, the 4-step online-causal ladder is `D0_24v`, `D1_28v`, `D2_40v`, `D3_44v`.)*

### 3.2 Equal-Compute Tournament on `30m_q2_ord` (Nested `P4 ((A4)^2 B4 M4)^2 C8`)

#### Primary Budget: `save_8v` (Full-Depth GT Acc = `89.58%`)

| Policy | Gate | Net Saved (`Ovh`) | Exact Pres. | $\Delta$ vs Realized Fixed | GT Acc | Worst-Fam Reg. | FC Rate | **Stationary-Trap Fail** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `ordinary_convergence` | `DISQ` | `7.80v` (`0.00`) | `93.8%` | `+4.0 pp` | `84.2%` | `-25.0 pp` | `6.5%` | `37.5%` |
| `ordinary_convergence_z` | `PASS` | `7.48v` (`0.00`) | `97.5%` | `+7.4 pp` | `87.9%` | `-6.2 pp` | `2.3%` | `9.4%` |
| `margin_only_raw` | `PASS` | `8.27v` (`0.00`) | `95.4%` | `+6.3 pp` | `85.0%` | `-22.9 pp` | `5.1%` | `0.0%` |
| `margin_only_tuned` | `PASS` | `7.22v` (`0.00`) | `96.7%` | `+6.2 pp` | `87.9%` | `-4.2 pp` | `2.8%` | `9.4%` |
| `energy_only` | `PASS` | `7.38v` (`0.00`) | `97.9%` | `+7.7 pp` | `88.3%` | `-4.2 pp` | `1.9%` | `6.2%` |
| **`jvp_flux_only`** | **`PASS`** | **`7.69v`** (`0.31`) | **`98.8%`** | **`+8.9 pp`** | **`89.2%`** | **`-2.1 pp`** | **`0.9%`** | **`0.0%`** |
| `bd_exit_no_jvp` | `PASS` | `8.00v` (`0.00`) | `97.9%` | `+8.5 pp` | `87.5%` | `-6.2 pp` | `2.3%` | `9.4%` |
| `bd_exit_jvp_tangent` | `PASS` | `7.86v` (`0.10`) | `97.5%` | `+7.9 pp` | `87.9%` | `-6.2 pp` | `2.3%` | `9.4%` |
| **`bd_exit_calibrated`** | **`PASS`** | **`7.64v`** (`0.31`) | **`98.3%`** | **`+8.4 pp`** | **`88.8%`** | **`-2.1 pp`** | **`1.4%`** | **`3.1%`** |

#### Higher-Savings Budgets on `30m_q2_ord`: `save_12v` and `save_16v`

| Operating Point | Policy | Gate | Net Saved (`Ovh`) | Exact Pres. | $\Delta$ vs Fixed | GT Acc | Worst-Fam Reg. | FC Rate | Stationary-Trap Fail |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `save_12v` | `ordinary_convergence` | `DISQ` | `12.60v` (`0.00`) | `87.9%` | `+4.4 pp` | `78.3%` | `-25.0 pp` | `13.0%` | `75.0%` |
| `save_12v` | `margin_only_tuned` | `PASS` | `11.28v` (`0.00`) | `87.9%` | `+2.7 pp` | `80.8%` | `-14.6 pp` | `11.6%` | `40.6%` |
| `save_12v` | `bd_exit_no_jvp` | `PASS` | `11.87v` (`0.00`) | `96.2%` | `+11.8 pp` | `86.7%` | `-8.3 pp` | `3.7%` | `12.5%` |
| `save_12v` | **`jvp_flux_only`** | **`PASS`** | **`11.61v`** (`0.27`) | **`97.5%`** | **`+12.7 pp`** | **`89.6%`** | **`-2.1 pp`** | **`1.4%`** | **`3.1%`** |
| `save_12v` | `bd_exit_calibrated` | `PASS` | `11.58v` (`0.27`) | `95.8%` | `+11.0 pp` | `86.2%` | `-8.3 pp` | `4.2%` | `12.5%` |
| `save_16v` | `ordinary_convergence` | `DISQ` | `15.87v` (`0.00`) | `82.1%` | `+2.7 pp` | `72.5%` | `-33.3 pp` | `19.5%` | `96.9%` |
| `save_16v` | `bd_exit_no_jvp` | `DISQ` | `15.60v` (`0.00`) | `91.2%` | `+11.6 pp` | `82.5%` | `-16.7 pp` | `8.8%` | `28.1%` |
| `save_16v` | **`bd_exit_calibrated`** | **`PASS`** | **`15.62v`** (`0.21`) | **`90.8%`** | **`+11.2 pp`** | **`83.8%`** | **`-14.6 pp`** | **`8.4%`** | **`21.9%`** |

### 3.3 Equal-Compute Tournament on `30m_q1_ord` (Flat `P4 A4^4 B4^2 M4^2 C8`)

#### Primary Budget: `save_8v` (Full-Depth GT Acc = `91.25%`)

| Policy | Gate | Net Saved (`Ovh`) | Exact Pres. | $\Delta$ vs Realized Fixed | GT Acc | Worst-Fam Reg. | FC Rate | **Stationary-Trap Fail** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `ordinary_convergence` | `PASS` | `7.10v` (`0.00`) | `88.3%` | `+3.7 pp` | `81.2%` | `-20.8 pp` | `11.9%` | `51.6%` |
| `ordinary_convergence_z` | `PASS` | `7.37v` (`0.00`) | `97.1%` | `+13.2 pp` | `88.3%` | `-6.2 pp` | `3.2%` | `12.9%` |
| `margin_only_raw` | `PASS` | `6.98v` (`0.00`) | `88.3%` | `+3.4 pp` | `79.6%` | `-22.9 pp` | `12.8%` | `38.7%` |
| `margin_only_tuned` | `PASS` | `6.33v` (`0.00`) | `96.2%` | `+9.5 pp` | `88.3%` | `-8.3 pp` | `3.6%` | `16.1%` |
| `energy_only` | `PASS` | `7.63v` (`0.00`) | `97.1%` | `+14.0 pp` | `88.3%` | `-6.2 pp` | `3.2%` | `12.9%` |
| `jvp_flux_only` | `PASS` | `7.57v` (`0.46`) | `95.0%` | `+11.7 pp` | **`89.6%`** | `-10.4 pp` | `3.6%` | `19.4%` |
| `bd_exit_no_jvp` | `PASS` | `6.97v` (`0.00`) | **`97.5%`** | `+12.5 pp` | `88.8%` | **`-6.2 pp`** | **`2.7%`** | **`9.7%`** |
| `bd_exit_jvp_tangent` | `PASS` | `7.53v` (`0.16`) | `97.1%` | `+13.7 pp` | `88.3%` | `-8.3 pp` | `3.2%` | **`9.7%`** |
| `bd_exit_calibrated` | `PASS` | `7.52v` (`0.46`) | `97.1%` | `+13.6 pp` | `88.3%` | `-8.3 pp` | `3.2%` | **`9.7%`** |

*(At `save_12v` on `Q1`, `bd_exit_calibrated` saves `10.69v` net with `92.5%` pres / `86.2%` GT / `-10.4 pp` worst-family vs `ordinary_convergence` [DISQ] `79.2%` pres / `-25.0 pp` worst-family / `87.1%` stationary-trap failure; at `save_16v`, all `Q1` policies exceed `early_exit_rate > 0.95` and are marked `DISQ`, though `bd_exit_calibrated` leads `bd_exit_no_jvp` at `85.8%` vs `83.8%` preservation and `61.3%` vs `67.7%` stationary-trap failure.)*

### 3.4 Paired Root-Level Statistical Contrasts (`save_8v`, 10,000 Bootstrap Draws, Holm-Bonferroni)

| Contrast (`bd_exit_calibrated` minus Baseline) | `30m_q1_ord` Pres. $\Delta$ (`95% CI`) | `Q1` Holm $p$ | `30m_q2_ord` Pres. $\Delta$ (`95% CI`) | `Q2` Holm $p$ |
|---|---:|---:|---:|---:|
| vs `fixed_depth_matched` | **`+13.65 pp`** (`[+9.63, +17.78]`) | **`5.27e-06`** | **`+8.43 pp`** (`[+5.55, +11.43]`) | **`9.38e-07`** |
| vs `random_exit_matched` | **`+10.22 pp`** (`[+7.46, +12.99]`) | **`5.00e-09`** | **`+8.11 pp`** (`[+5.89, +10.34]`) | **`1.01e-08`** |
| vs `ordinary_convergence` | **`+8.75 pp`** (`[+5.00, +12.50]`) | **`1.33e-04`** | **`+4.58 pp`** (`[+1.25, +7.92]`) | **`3.82e-02`** |
| vs `margin_only_raw` | **`+8.75 pp`** (`[+4.58, +12.92]`) | **`3.85e-04`** | `+2.92 pp` (`[+0.42, +5.83]`) | `1.39e-01` |
| vs `margin_only_tuned` | `+0.83 pp` (`[-2.08, +3.75]`) | `1.00e+00` | `+1.67 pp` (`[-0.42, +4.17]`) | `4.72e-01` |
| vs `ordinary_convergence_z` | `0.00 pp` (`[-2.08, +2.08]`) | `1.00e+00` | `+0.83 pp` (`[+0.00, +2.08]`) | `4.72e-01` |
| vs `bd_exit_no_jvp` | `-0.42 pp` (`[-2.08, +0.83]`) | `1.00e+00` | `+0.42 pp` (`[-0.83, +1.67]`) *(GT `+1.25 pp`)* | `5.64e-01` |

### 3.5 Per-Family Depth Allocation & Accuracy (`save_8v`, zero family labels used)

| Family | `Q1` Full | `Q1` `bd_exit_cal` (Net) | `Q1` `ord_conv` (Net) | `Q2` Full | `Q2` `bd_exit_cal` (Net) | `Q2` `ord_conv` (Net) |
|---|---:|---:|---:|---:|---:|---:|
| `F1_kv_direct_recall` (Easy 1-hop) | `100.0%` | **`100.0%`** (`14.42v`) | `100.0%` (`6.50v`) | `100.0%` | **`100.0%`** (`9.65v`) | `95.8%` (`19.33v`) |
| `F2_kv_late_overwrite` (FC Trap #1) | `100.0%` | **`97.9%`** (`5.73v`) | `79.2%` (`9.50v`) | `100.0%` | **`97.9%`** (`6.23v`) | `100.0%` (`4.00v`) |
| `F3_lineage_chain_2hop` (2-hop) | `100.0%` | `91.7%` (`7.97v`) | `91.7%` (`7.50v`) | `97.9%` | **`95.8%`** (`13.20v`) | `100.0%` (`4.00v`) |
| `F4_lineage_revocation_override` (FC Trap #2) | `81.2%` | **`81.2%`** (`2.65v`) | `81.2%` (`0.00v`) | `75.0%` | **`75.0%`** (`3.65v`) | `50.0%` (`7.67v`) |
| `F5_kv_double_flip` (FC Trap #3) | `75.0%` | **`70.8%`** (`6.82v`) | `54.2%` (`12.00v`) | `75.0%` | **`75.0%`** (`5.46v`) | `75.0%` (`4.00v`) |

### 3.6 Calibrated Finite-Sample Conformal Risk Control on `confirm`

| Arm | Policy | Clopper-Pearson UCB $\alpha=0.05$ (`net`, `root_risk`) | Emp. Split-Conformal $\alpha=0.02$ (`net`, `risk`) | Emp. Split-Conformal $\alpha=0.05$ (`net`, `risk`) | Emp. Split-Conformal $\alpha=0.10$ (`net`, `risk`) |
|---|---|---:|---:|---:|---:|
| **`Q1`** | `ordinary_convergence` | `0.00v`, `0.0%` | `0.10v`, `0.8%` | `1.25v`, `3.3%` | `4.15v`, `6.7%` |
| **`Q1`** | `margin_only_tuned` | `3.03v`, `0.8%` | `3.57v`, `0.4%` | `4.38v`, `1.2%` | `6.33v`, `3.8%` |
| **`Q1`** | `bd_exit_no_jvp` | `4.82v`, `0.8%` | `5.70v`, `0.8%` | `6.57v`, `1.7%` | `7.33v`, `2.9%` |
| **`Q1`** | **`bd_exit_calibrated`** | **`3.29v`, `0.0%`** | **`5.66v`, `0.8%`** | **`7.00v`, `2.9%`** | **`8.53v`, `3.8%`** |
| **`Q2`** | `ordinary_convergence` | `1.90v`, `1.7%` | `2.07v`, `1.7%` | `2.62v`, `4.6%` | `10.67v`, `7.5%` |
| **`Q2`** | `margin_only_tuned` | `3.62v`, `1.7%` | `5.42v`, `1.7%` | `6.75v`, `2.5%` | `9.55v`, `7.1%` |
| **`Q2`** | `bd_exit_no_jvp` | `7.30v`, `1.7%` | `11.25v`, `2.9%` | `13.12v`, `3.8%` | `16.20v`, `11.7%` |
| **`Q2`** | **`bd_exit_calibrated`** | **`5.79v`, `0.8%`** | **`11.39v`, `4.2%`** | **`12.91v`, `4.6%`** | **`14.78v`, `7.5%`** |

---

## 4. Mechanistic Interpretation, Failure Modes & Boundaries

1. **Why Nested `Q2` Benefits More Strongly from Local JVP Flux than Flat `Q1`:**
   In `30m_q2_ord` (`P4 ((A4)^2 B4 M4)^2 C8`), completing cycle 1 at `M4_1` (`v=19`) puts the residual stream onto the valid `M4 -> C8` readout manifold (`82.1%` fixed accuracy) before looping back into `A4_1_c2`. Easy `F1`/`F3` prompts settle genuinely, whereas false-convergence prompts (`F4`/`F5`) appear superficially stationary and confident at `M4_1` while retaining transverse Jacobian sensitivity (`jvp_ortho_flux`, `jvp_readout_flux`, `jvp_transport_resid`). Consequently, `jvp_flux_only` (6 features) eliminates `100%` of stationary-trap failures at `save_8v` (`0.0%`) and `96.9%` at `save_12v` (`3.1%`, preserving `89.6% == 89.6%` full-depth accuracy at `-11.61v` net compute!). In flat `30m_q1_ord` (`P4 A4^4 B4^2 M4^2 C8`), sequential stage isolation lets calibrated non-JVP trajectory features (`bd_exit_no_jvp`, `ordinary_convergence_z`) already match `bd_exit_calibrated` at `save_8v`, while `bd_exit_calibrated`'s 26-feature regression slightly underperforms the parsimonious 6-feature `jvp_flux_only` on `Q1` GT accuracy (`88.3%` vs `89.6%`) and `Q2` `save_12v` (`86.2%` vs `89.6%`).
2. **Scope & Non-Claims:**
   - Evaluated on frozen 0.8B trained recurrent checkpoints (`30m_q1_ord`, `30m_q2_ord`) over 5 structured KV-recall / lineage counterfactual families (`ACTIVE`/`VOID` binary readout). Generalization to open-ended multi-token generation or larger looped models remains an open empirical test.
   - `bd_exit_calibrated` did **not** statistically separate from the adversarial 20-feature `bd_exit_no_jvp` baseline on paired preservation at `save_8v` on either arm (Holm $p = 1.00$ on `Q1`, $p = 0.56$ on `Q2`), though JVP sharply reduced `Q2` worst-family regression (`-2.1 pp` vs `-6.2 pp`) and stationary-trap failures (`3.1%` / `0.0%` vs `9.4%`).

---

## 5. Reproducibility

Run the unit tests and independent receipt/SHA-256 verifier (zero GPU, zero external downloads required):

```bash
python research/bd_exit_01/test_bd_exit_01.py
python research/bd_exit_01/verify_bd_exit_01.py
```

All tracked files are LF-normalized (`.gitattributes`) and locked in [`SHA256SUMS.txt`](SHA256SUMS.txt).
