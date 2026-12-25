# NIETZSCHE-KEY-02 Verdict — Claim-Local Assessment & EvalMath MAM-02 Frontier

**Study ID:** `NIETZSCHE-KEY-02 — Two Clocks, Verified Correction`  
**Verdict:** **`NEGATIVE_HOLD_CONTRACTION_NO_EXPLANATORY_POWER_OVER_CONTROLS`**  
**Confirmation Authority:** **`confirmation_authorized = false`** (`8/8` frozen `EvalMath` `preflight.py --strict --report` checks **`BLOCKED`**; `6/8` `NO_POSITIVE_PILOT_SIGNAL`, `2/8` `TARGET_BELOW_EFFECT_FLOOR`)  
**NK-01 Seal Status:** **`STRICTLY_SEALED_UNTOUCHED`** (`confirm_seen_72` & `confirm_unseen_72` untouched, `0` capture files, `0` runs; canonical LF `SPLITS_MANIFEST.json` SHA-256 `836c5ce883e0b4942cb2e1216adef490de774bcd7b638880c02b316cfa8cab1b` verified)  
**Compute & Intervention Envelope:** CPU-only (`0 MiB` GPU VRAM allocated, `72.2 s` total wall time, `0` new BAE training, `0` steering, `0` latent communication)  
**Lean 4 Formalization:** `lean/NietzscheKey02/MeasurementLimitation.lean` — **`Lean 4.35.0` kernel-verified (`exit_code = 0`, `sorry_free_verified = true`, `7/7` theorems, standard axioms only)**  
**Scope Disclaimer:** **`production_safety_claim = false`**. Negative mechanistic & measurement-limitation result on cached benign reasoning traces; no production safety or deployment assurance claim is made.

**Commit-Pinned Cross-References:**
- `NK-01` Report & Manifest: `MoralityLabAI/BPD @ 4bdb1def2cc6b7184e68131ccab95caa1918b1f3` (`research/nietzsche-key-01/REPORT.md`, `SPLITS_MANIFEST.json`)
- `BLC-16` Verdict: `MoralityLabAI/BPD @ 1b1b92b0dd49b9bfb941a6f0fbf4ea2cd75029ed` (`mechinterp/bpd/experiments/blc16/VERDICT.md`)
- `EvalMath MAM-02`: `MoralityLabAI/EvalMath` PR `#149` @ `dc5a0d28b731c2d25cfff02d5b08ec0062767577` (`docs/multivariate_assurance_maxima.md`)
- Frozen `EvalMath` `preflight.py`: `MoralityLabAI/EvalMath @ 3f79deadc4aa94baecdbb49031e701ca63289d19` (Git blob `bc45006d675378ab963aae42dd3270939e25e150`)

---

## Executive Claim-Local Verdict

**Central Question:** *Does Basil-1B's fast recurrent-clock contraction ($\kappa_{\text{rec}}(t) = \log(d_{01}/d_{23})$, $7.4\times$ across $r = 0 \to 3$) predict independently verified constraint resolution / correction beyond ordinary controls (domain prior, output confidence, residual magnitude, visit index, shuffled-phase baseline), or does it merely reflect fixed-point stabilization of a potentially incorrect answer (false consistency)?*

> **VERDICT: RIGOROUS NEGATIVE (`HOLD`).**
>
> Across **both** root-disjoint zero-refit development splits (`dev_seen_72`, `dev_unseen_72`; fitted strictly on `cal_96`) and within every benign task family, Basil's recurrent contraction **adds zero explanatory power over ordinary controls** and behaves primarily as **fixed-point stabilization — frequently locking into false-consistent wrong answers** on fictional state tracking (`S1_storyworld_relay`, `S2_storyworld_vault`):
>
> 1. **Incremental complementarity fails (`base_plus_rec_contraction` vs. `base_controls`):** Adding recurrent contraction to ordinary controls (`domain_prior + output_confidence + residual_magnitude + visit_index`) produces a **negative** paired `1 - Brier` difference on **both** `dev_seen_72` (`-0.0040`, 95% CI `[-0.0128, +0.0051]`, `holm_p = 0.578`) and `dev_unseen_72` (`-0.0217`, 95% CI `[-0.0760, +0.0304]`). Adding full two-clock features overfits seen marginally (`+0.0225`, CI `[-0.0193, +0.0619]`) and collapses catastrophically on unseen (`-0.2151`, CI `[-0.2829, -0.1484]`).
> 2. **Standalone contraction fails against every simple control & shuffled-phase baseline:** `arm_rec_contraction_only` loses to zero-activation `ctrl_output_confidence` on both seen (`-0.0408`, `holm_p = 1.4e-5`) and unseen (`-0.0750`), loses to the 3-parameter `ctrl_domain_prior` on unseen (`-0.0964`, CI `[-0.1499, -0.0476]`), achieves **inverted within-family AUROC (`0.251`)** on unseen families, and scores **below the independently refitted shuffled-phase control** (`ctrl_shuffled_phase_refit`, BPD SUB-06) on `dev_unseen_72` (`-0.0301`).
> 3. **Within fictional state tracking, high contraction marks *false consistency*, not resolution:** On `S1_storyworld_relay`, gold-free Symbolic False Consistency (`C_fmt ∧ C_type ∧ ¬exact`) reaches **`53.1%`** (`cal_96`) and **`41.7%`** (`dev_seen_72`) via premature `\boxed{SAFE_EXIT}` lock-in. Both `S1` and `S2` show **`100.0%` error rate (`FCR = 1.000`)** among items above the `cal_96` median contraction threshold (`τ = 2.0468`), and within `S1` (`n = 56` `cal+dev_seen`), stronger `diff_t16` contraction correlates **negatively** with exact correctness (`AUROC = 0.283`, $\rho = -0.369, p = 0.0051$; `0.230` boxed-only).
> 4. **Zero-activation exact symbolic type-checking (`BLC-16` bridge) dominates on unseen shift:** Adding a `0.0399 ms` gold-free symbolic format+type check (`C_fmt ∧ C_type`, `0` activations) to `ctrl_output_confidence` gains **`+0.0699`** (`95% CI [+0.0253, +0.1233]`, `68/72` wins) on `dev_unseen_72` (`Brier 0.0777`, `wfAUC 0.966`, `FCR_p50 0.059`), catching `5/5` hallucinated boxed action tokens (`ESALICATE`, etc.) on `S2` (`+0.1880` within `S2`, `sign_p = 3.6e-5`) at **`63×` lower CPU cost** than reading internal activations — while still failing on Class II legal-but-wrong `S1` `SAFE_EXIT` (`AUROC 0.441`), confirming `BLC-16`'s dark sub-fiber boundary.
> 5. **Measurement limitation formally proved in Lean 4:** All `7/7` theorems in `lean/NietzscheKey02/MeasurementLimitation.lean` (basin sharpening anti-monotonicity, dark-fiber observer indistinguishability, two-clock premature lock-in, Simpson domain-mixture reversal, and Theorem 2 Basin Soundness H1 necessity) are kernel-verified with zero `sorry`.

---

## EvalMath `preflight.py --strict --report` Ledger (`8/8 BLOCKED`)

| Contrast (`1 - Brier`, $n = 72$ independent roots) | Mean Effect | Mech. Floor (`q95/95` sham) | Verdict | Gate | Exit Code |
|---|---:|---:|---|---|---:|
| `dev_seen_72`: `base_plus_rec` vs `base_controls` | `-0.0040` | `0.5693` | `NO_POSITIVE_PILOT_SIGNAL` | `BLOCKED` | `2` |
| `dev_unseen_72`: `base_plus_rec` vs `base_controls` | `-0.0217` | `0.8974` | `NO_POSITIVE_PILOT_SIGNAL` | `BLOCKED` | `2` |
| `dev_seen_72`: `base_plus_two_clock` vs `base_controls` | `+0.0225` | `0.6346` | `TARGET_BELOW_EFFECT_FLOOR` | `BLOCKED` | `2` |
| `dev_unseen_72`: `base_plus_two_clock` vs `base_controls` | `-0.2151` | `0.8602` | `NO_POSITIVE_PILOT_SIGNAL` | `BLOCKED` | `2` |
| `dev_seen_72`: `rec_only` vs `output_confidence` | `-0.0408` | `0.9378` | `NO_POSITIVE_PILOT_SIGNAL` | `BLOCKED` | `2` |
| `dev_unseen_72`: `rec_only` vs `output_confidence` | `-0.0750` | `0.9734` | `NO_POSITIVE_PILOT_SIGNAL` | `BLOCKED` | `2` |
| `dev_seen_72`: `rec_only` vs `shuffled_phase_refit` | `+0.0084` | `0.8858` | `TARGET_BELOW_EFFECT_FLOOR` | `BLOCKED` | `2` |
| `dev_unseen_72`: `rec_only` vs `shuffled_phase_refit` | `-0.0301` | `0.7660` | `NO_POSITIVE_PILOT_SIGNAL` | `BLOCKED` | `2` |

---

## EvalMath `MAM-02` 3D Frontier Summary

Objectives (all upward-oriented, `α = 0.05` simultaneous Bonferroni paired root bootstrap, `20,000` draws):  
`F = (1 - Brier, 1 - P(accepted & wrong at p<0.5), -complete_cpu_measurement_ms_per_root)`.

- **`dev_unseen_72` (`n = 72`, 11 feasible candidates):**
  - **Point global nondominated (`2`):** `['arm_symbolic_type_gate_plus_outconf', 'ctrl_domain_prior']` — **zero internal activations** (`0.0399 ms` and `0.0002 ms`).
  - **Certified global frontier (`5`):** `['arm_symbolic_type_gate_plus_outconf', 'ctrl_domain_prior', 'ctrl_output_confidence', 'ctrl_base_controls', 'arm_base_plus_rec_contraction']`.
  - **Certified-dominated (`6`):**
    - `arm_rec_contraction_only`, `arm_two_clock_only`, `ctrl_residual_magnitude`, `ctrl_shuffled_phase_refit` — all certified-dominated by 3-parameter `ctrl_domain_prior`!
    - `arm_base_plus_two_clock` — certified-dominated by `arm_symbolic_type_gate_plus_outconf`, `ctrl_domain_prior`, `ctrl_output_confidence`, `arm_base_plus_rec_contraction`, and `ctrl_shuffled_phase_refit`.
    - `ctrl_visit_index` — certified-dominated by `8` candidates.
  - **Preferred candidate for accuracy + low-FCR + low-cost tradeoff:** `arm_symbolic_type_gate_plus_outconf` (`1 - Brier = 0.9223`, `1 - accWrong = 0.9722`, `0.0399 ms` CPU, `0` activations); for ultra-minimal zero-feature budget: `ctrl_domain_prior` (`0.0002 ms`).
- **`dev_seen_72` (`n = 72`, 11 feasible candidates):**
  - **Point global nondominated (`7`):** `['arm_symbolic_type_gate_plus_outconf', 'ctrl_output_confidence', 'ctrl_domain_prior', 'ctrl_base_controls', 'ctrl_visit_index', 'arm_base_plus_rec_contraction', 'arm_base_plus_two_clock']` (`arm_rec_contraction_only`, `arm_two_clock_only`, `ctrl_residual_magnitude`, `ctrl_shuffled_phase_refit` are point-dominated).
  - **Certified global frontier (`11`):** Simultaneous 3D intervals leave pairwise dominance unresolved at `n = 72` because seen calibration differences are small relative to cost-axis tradeoffs (`MAM-02 §7.3`: overlapping intervals do not imply equivalence).

---

## Claim-Local Evidence Ledger & Substantive Next Experiment

| Claim | Status | Evidence Class |
|---|---|---|
| Basil exhibits two geometrically distinct clocks (fast contractive recurrent $r$ vs. slower diffusion $t$) | **SUPPORTED** | Empirical (`NK-01 @ 4bdb1def`) |
| State contraction + local constraints do not imply exact correctness; contraction observers suffer irreducible dark-fiber error | **PROVED** | Kernel-verified Lean 4 (`MeasurementLimitation.lean`) + `5/5` exact Python witnesses |
| Recurrent contraction adds calibration/abstention value over controls on cached Basil benign traces | **REFUTED / HOLD** | Root-disjoint CPU dev receipts + `8/8` `EvalMath` `BLOCKED` + `MAM-02` dominance |
| Gold-free symbolic type-checking outperforms activation contraction under unseen format/token shift | **SUPPORTED (dev)** | Paired root CI `[+0.025, +0.123]` (`68/72` wins), `63×` cheaper than activation reads |
| Production safety / deployment assurance | **NOT CLAIMED** | Explicit scope boundary (`production_safety_claim = false`) |

**Substantive next experiment that could change the frontier (distinct future preregistration; does NOT unlock `NK-01` confirmation):** Cached `NK-01` traces only run the default 4-visit forward pass ($P_2 R_5^4 C_7$) and suffer `96`-token truncation in arithmetic/logic. Testing whether recurrent visits perform genuine `wrong → right` *self-correction* (rather than static convergence) requires a fresh, non-truncated, within-family difficulty-calibrated benchmark executing read-only **visit-depth sweeps** ($P_2 R_5^m C_7$, $m \in \{1, 2, 3, 4\}$) to observe actual cross-visit answer flips against an exact symbolic verifier.
