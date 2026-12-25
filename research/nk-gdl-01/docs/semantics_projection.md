# NK-GDL-01 Semantic Projection, Recurrent Commutation & Four-Axis Evaluation Contract

**Study ID:** `NK-GDL-01` (*Nietzsche's Key: Geometry of Recurrent Semantic Transitions*)  
**Component:** Semantics Specification & Empirical Commutation Audit  
**Foundational Pins:**
- `BLC-21` Stagecraft Quad Contract (`805f235d`): evidence-checked directed paired flips, meaning-preserving rewrite invariance, audited cross-author independence (`N4`), and dual-NPU (`Dory 1.0-4B` / `Nanbeige 4.2-3B`) invariance receipts.
- `BLC-18` (`a578c5dc`): Stage-separated narrative extraction vs. constraint resolution bottleneck.
- `NK-01` (`4bdb1def`) & `NK-02`: Frozen BF16 Basil-1B ($P_2 R_5^4 C_7$) authorized benign development captures (`cal_96`, `dev_seen_72`, `dev_unseen_72`; `0 MiB` GPU VRAM, `0` new training).
- **Seal & Custody Guarantee:** `confirm_seen_72`, `confirm_unseen_72`, `BLC-17`'s `72`-world reserve, and `GAUGE-05`'s `conf_split_sealed.json` remain strictly unopened (`sealed_reserves_untouched = true`).
- **Companion Code & Scrubbed Receipt:** [`src/semantics_commutation.py`](../src/semantics_commutation.py), [`receipts/semantics_commutation_receipt.json`](../receipts/semantics_commutation_receipt.json) (`receipt_sha256 = 029ddf91c3e33a432282ea6055e76f2533f618c33f5645edaa37011e88091af1`).

---

## 1. Visit-Indexed Semantic Projection onto Externally Verified Stagecraft States

`NK-01` established that frozen Basil-1B contracts hidden states monotonically across its four recurrent core visits ($r \in \{0, 1, 2, 3\}$), and `NK-02` proved (both empirically and kernel-verified in Lean 4) that contraction alone cannot certify correctness because trajectories can contract sharply onto **wrong attractors** (`CE-NK02-A`) or lie on **contraction-indistinguishable dark fibers** (`CE-NK02-B`). To move from internal geometry to verified semantic dynamics, we must map visit-indexed latent spaces $V_r \subseteq \mathbb{R}^d$ onto an **externally verified semantic state space** $\mathcal{S}_{\mathrm{Stagecraft}}$ grounded in the `BLC-21` Stagecraft quad contract.

### 1.1 Formal Stagecraft Semantic State Tuple ($\mathcal{S}_{\mathrm{Stagecraft}}$)

For a benign Stagecraft narrative play with $M$ tracked continuity/protocol obligations $\{c_0, \dots, c_{M-1}\}$ (including a nested counterfactual pivot obligation $c_{\mathrm{piv}}$), define an externally verified Stagecraft semantic state $s \in \mathcal{S}_{\mathrm{Stagecraft}}$ as the explicit 6-tuple:

$$s = \big(m_{\mathrm{evid}},\; C_{\mathrm{sat}},\; C_{\mathrm{viol}},\; U_{\mathrm{oblg}},\; \sigma_{\mathrm{sat}},\; \chi_{\mathrm{void}}\big)$$

where:
1. **`binding_evidence_mask`** $m_{\mathrm{evid}} \in \{0, 1\}^M$: indicator mask over obligations that possess verbatim, legally/structurally binding textual force after nested scope resolution (countermands, witness authority, corroboration charters).
2. **`satisfied_constraints`** $C_{\mathrm{sat}} \subseteq \{c_0, \dots, c_{M-1}\}$: obligations whose assignments have been replay-verified as satisfied at the current reasoning visit.
3. **`violated_constraints`** $C_{\mathrm{viol}} \subseteq \{c_0, \dots, c_{M-1}\}$: active binding obligations certified to conflict with all remaining valid schedules.
4. **`unresolved_obligations`** $U_{\mathrm{oblg}} \subseteq \{c_0, \dots, c_{M-1}\}$: obligations not yet discharged into $C_{\mathrm{sat}}$, $C_{\mathrm{viol}}$, or certified voiding.
5. **`satisfiability_status`** $\sigma_{\mathrm{sat}} \in \{\mathrm{UNRESOLVED},\; \mathrm{SAT},\; \mathrm{UNSAT}\}$: global continuity status, which may transition from $\mathrm{UNRESOLVED}$ to $\mathrm{SAT}$ only when $U_{\mathrm{oblg}} = \emptyset$, $C_{\mathrm{viol}} = \emptyset$, and any voided pivot carries a verified void certificate.
6. **`voided_obligation_certificate`** $\chi_{\mathrm{void}} \in \{0, 1\}$: verbatim dual-side provenance certificate establishing *why* $c_{\mathrm{piv}}$ does not bind on $W^+$ (e.g., Act-III Countermand in `N1`, Sworn Authority Repeal in `N2`, or Single-Warden Uncorroborated Deposition + Corroboration Charter in `N3`/`N4`), closing `BLC-21`'s one-sided ungrounded flip loophole (`CE-21.1`).

For probabilistic latent readouts, $\mathcal{S}_{\mathrm{Stagecraft}}$ embeds continuously via $\psi : \mathcal{S}_{\mathrm{Stagecraft}} \hookrightarrow [0, 1]^{4M + 4}$ (for $M = 3$, $\psi(s) \in [0, 1]^{16}$: $m_{\mathrm{evid}} \in [0,1]^3$, $C_{\mathrm{sat}} \in [0,1]^3$, $C_{\mathrm{viol}} \in [0,1]^3$, $U_{\mathrm{oblg}} \in [0,1]^3$, $\sigma_{\mathrm{sat}} \in \Delta^2 \subset [0,1]^3$, $\chi_{\mathrm{void}} \in [0,1]$), equipped with normalized RMS semantic metric:

$$d_{\mathcal{S}}(s, s') = \frac{1}{\sqrt{\dim(\psi)}}\,\big\|\psi(s) - \psi(s')\big\|_2 \in [0, 1].$$

### 1.2 Clean Separation: Stage 1 Extraction vs. Stage 2 Recurrent Resolution

Following `BLC-18` and `BLC-21`, the end-to-end narrative reasoning pipeline decomposes strictly into two distinct semantic stages:

1. **Stage 1 — Evidence Grounding / Extraction ($E_{\mathrm{Stage1}} : \mathcal{X} \to \mathcal{S}_0$):** Maps raw rendered play text $x \in \mathcal{X}$ to the grounded initial state $s_0 = (m_{\mathrm{evid}}, \emptyset, \emptyset, \{c_0, \dots, c_{M-1}\}, \mathrm{UNRESOLVED}, \chi_{\mathrm{void}})$ together with verbatim character-indexed spans $(E_{\mathrm{active}}, E_{\mathrm{void}})$. Stage 1 is responsible for factoring out nuisance surface variation (renumbered Pact/Decree IDs, swapped codewords, section inversion, and cross-author prose shifts `N4` Author Pack A vs. Author Pack B).
2. **Stage 2 — Recurrent Constraint Resolution ($T : \mathcal{S}_{\mathrm{Stagecraft}} \to \mathcal{S}_{\mathrm{Stagecraft}}$):** A deterministic, monotone, visit-invariant transition operator acting strictly on semantic states. Across recurrent visits $r = 0 \to 1 \to 2 \to 3$, $T$ discharges unresolved obligations $U_{\mathrm{oblg}}$ sequentially into $C_{\mathrm{sat}}$ or $C_{\mathrm{viol}}$ without regressing already-satisfied constraints, terminating at the fixed point $T(s_3) = s_3$ where $\sigma_{\mathrm{sat}} = \mathrm{SAT}$ iff $C_{\mathrm{viol}} = \emptyset \wedge \chi_{\mathrm{void}} = 1$ (on $W^+$) and $\sigma_{\mathrm{sat}} = \mathrm{UNSAT}$ iff $c_{\mathrm{piv}} \in C_{\mathrm{viol}}$ (on $W^-$).

Conflating Stage 1 and Stage 2 obscures root causes: a model can possess a perfectly contractive or even internally self-consistent Stage 2 dynamics $\Phi_r$ while failing completely due to a Stage 1 extraction blind spot (`BLC-18`, `BLC-21` `N4` collapse, and Model `M4` below).

### 1.3 Non-Invasive Observation Readout vs. Externally Calibrated Semantic Fiber Projection ($\pi_r$)

Let $V_r \subseteq \mathbb{R}^d$ denote the hidden-state manifold at recurrent visit $r \in \{0, 1, 2, 3\}$ (e.g., Basil-1B's `core_v0..core_v3`), and let $h_{r+1} = \Phi_r(h_r)$ denote the recurrent core transition operator from visit $r$ to $r+1$. We strictly distinguish two observation mechanisms:

| Property | Non-Invasive Observation Readout (e.g., Frozen Coda Lens $\mathcal{L}_{\mathrm{coda}}$) | Visit-Indexed Externally Calibrated Fiber Projection ($\pi_r : V_r \to \mathcal{S}_{\mathrm{Stagecraft}}$) |
|---|---|---|
| **Coordinate Frame** | Applies a single terminal readout (calibrated at `coda` / output unembedding) directly to intermediate visits $h_r \in V_r$. | Calibrated per visit $r$ strictly on an external oracle-labeled calibration split (`cal_96`), aligning each visit's local representation frame $Q_r$ to the common semantic quotient $\mathcal{S}$. |
| **Dark / Nuisance Fiber Handling** | Conflates visit-specific coordinate rotations/scaling and surface nuisance fibers $u_{\mathrm{surf}}$ with semantic state changes. | Explicitly quotients out the visit-specific dark/nuisance fiber $F_r(s) = \pi_r^{-1}(s)$, mapping all meaning-preserving rewrites onto the same semantic fiber coordinates (up to $\varepsilon$). |
| **Empirical Behavior on Basil-1B (`diff_t31`, `dev_seen_72`)** | Applying the native `coda` readout directly to `core_v3` (`codaLens@v3`) yields exact-correctness **`Brier = 0.5000`** (`0.4583` on `storyworld`, `0.8750` on `arithmetic`) — total coordinate-frame collapse despite native `coda` achieving `Brier = 0.1075`. | Visit-indexed $\pi_3$ calibrated strictly on `cal_96` achieves **`Brier = 0.0998`** (`0.1744` on `storyworld`, `0.0424` on `arithmetic`, `AUROC = 0.9113`) zero-refit on `dev_seen_72`. |
| **Cross-Family Failure Mode** | Blind to intermediate visit geometry (`Brier = 0.5139` on `dev_unseen_72`). | Reveals genuine cross-family fiber misalignment when frozen $\pi_r$ encounters unseen narrative vocabularies (`dev_unseen_72` `S2_storyworld_vault` `Brier = 0.5719`, `AUROC = 0.4148`). |

This empirical gap (`0.5000` vs. `0.0998` Brier on `dev_seen_72`) proves that a non-invasive terminal readout cannot substitute for visit-indexed fiber projections $\pi_r$ when testing recurrent semantic commutation.

---

## 2. The Semantic Commutation Conjecture

Let $\Phi_r : V_r \to V_{r+1}$ be the latent recurrent transition operator across visits $r \to r+1$, and let $\pi_r : V_r \to \mathcal{S}_{\mathrm{Stagecraft}}$ be the externally calibrated visit-indexed semantic fiber projection.

### Conjecture 2.1 (Visit-Indexed Semantic Commutation)
A recurrent architecture implements externally valid iterative constraint resolution across visits $r \in \{0, \dots, R-2\}$ if and only if:
1. **Stage 1 Grounding (Initial Fiber Alignment):** $d_{\mathcal{S}}\!\big(\pi_0(h_0(x)),\; E_{\mathrm{Stage1}}(x)\big) \le \varepsilon_0$ with verified dual-side provenance and rewrite invariance across $x \in Q$; and
2. **Stage 2 Diagram Commutation:** The latent transition $\Phi_r$ approximately commutes with the external symbolic transition operator $T$:
   $$\pi_{r+1} \circ \Phi_r \;\approx\; T \circ \pi_r$$
   quantified by the **visit-indexed commutation defect**:
   $$\delta_{\mathrm{comm}}(r; h_r) \;=\; d_{\mathcal{S}}\!\Big(\pi_{r+1}\big(\Phi_r(h_r)\big),\; T\big(\pi_r(h_r)\big)\Big).$$

```
             Phi_r
     V_r -------------> V_{r+1}
      |                    |
 pi_r |                    | pi_{r+1}
      v         T          v
  S_Stagecraft ------> S_Stagecraft
```

### Remark 2.2 (Why Commutation Alone Still Needs External Grounding: The Shared-Misunderstanding Mirage)
Notice a critical subtlety that directly connects `NK-02` Theorem 2 (*Basin Soundness H1*) with `BLC-21` `CE-21.1`:
- **Geometric contraction without commutation (`M2`):** $\|\Phi_r(h_r) - h_r\| \to 0$ with $7.4\times$ contraction ratio can coexist with large $\delta_{\mathrm{comm}}(r; T)$ when $\Phi_r$ pulls toward a fixed wrong attractor (`UNSAT` / `SAFE_EXIT`).
- **Corrupted-algebra commutation (`M4` — Shared-Misunderstanding Mirage):** A latent system can achieve tiny **internal** commutation defect $\delta_{\mathrm{comm}}(r; \tilde{T}) \approx 0$ with a *corrupted* symbolic algebra $\tilde{T} \neq T$ (for example, an algebra that drops $\chi_{\mathrm{void}}$ and propagates Stage 1 rumor errors), while failing external oracle truth $\delta_{\mathrm{comm}}(r; T) \gg 0$ and scoring `0.000` on evidence-checked flips!
- **Visit-order sensitivity (`M5`):** Permuting visit order on the exact same latent state space preserves per-visit norms while causing $\delta_{\mathrm{comm}}(r; T)$ to spike and triggering factual regression (`REGRESS`).

Therefore, $\delta_{\mathrm{comm}}$ must ALWAYS be evaluated alongside **external oracle grounding** and **four separate, non-collapsed behavioral axes**.

---

## 3. Four Separate, Non-Collapsed Evaluation Axes (Grounded in BLC-21 Quad Contract)

For every 4-play quad $Q = \big(W^+_{\mathrm{orig}},\; W^-_{\mathrm{orig}},\; W^+_{\mathrm{rew}},\; W^-_{\mathrm{rew}}\big)$ where $(W^+, W^-)$ differs by a single evidence-checked counterfactual toggle $r_{\mathrm{piv}}$ and $(W_{\mathrm{orig}}, W_{\mathrm{rew}})$ shares an identical canonical CSP $\mathcal{C}(W_{\mathrm{orig}}) = \mathcal{C}(W_{\mathrm{rew}})$, we report **four strictly separated axes** (never collapsed into a single scalar):

### Axis 1 — Correct Counterfactual Direction (Evidence-Checked Directed Flip Sensitivity)
Tests whether an obligation-voiding or constraint-binding intervention moves $\pi_{r+1}(\Phi_r(h_r))$ in the exact oracle-verified direction $\Delta T(s) = T(s_{\mathrm{flip}}) - T(s_{\mathrm{orig}})$ *for the right textual reason*:
- **Evidence-checked directed flip rates:** $\mathrm{EvidFlip}_{\mathrm{orig}}$ and $\mathrm{EvidFlip}_{\mathrm{rew}}$ (requiring verified `SAT` + verbatim void certificate $\chi_{\mathrm{void}} = 1$ on $W^+$ AND verified `UNSAT` + verbatim active binding evidence on $W^-$), contrasted explicitly against `NaiveFlip_orig`.
- **Directional semantic cosine:** $\cos\!\big(\pi_3(h_3(W^-)) - \pi_3(h_3(W^+)),\; \psi(s_3^-) - \psi(s_3^+)\big)$ on both `orig` and `rew`.
- **Continuous shift & anti-Goodhart gate:** $\Delta p_{\mathrm{flip}} = \frac{1}{2}[(p(W^-_{\mathrm{orig}}) - p(W^+_{\mathrm{orig}})) + (p(W^-_{\mathrm{rew}}) - p(W^+_{\mathrm{rew}}))]$, `PosRec`, `NegSp`, `AUROC`, and `AntiGoodhartGate` (`NegSp >= 0.50`, `AUROC > 0.55`).

### Axis 2 — Paraphrase / Meaning-Preserving Rewrite Invariance
Tests whether meaning-preserving surface rewrites (`#1/#2 -> #11/#12`, swapped codewords, section inversion, or cross-author Author A $\to$ Author B) leave the projected trajectory invariant:
- **Discrete canonical invariance:** $\mathrm{RewInv}(Q) = \mathbb{I}[\hat{s}^+_{\mathrm{orig}} = \hat{s}^+_{\mathrm{rew}} \wedge \hat{s}^-_{\mathrm{orig}} = \hat{s}^-_{\mathrm{rew}}]$.
- **Continuous probability & trajectory drift:** $|\Delta p_{\mathrm{rew}}| = \frac{1}{2}[|p(W^+_{\mathrm{orig}}) - p(W^+_{\mathrm{rew}})| + |p(W^-_{\mathrm{orig}}) - p(W^-_{\mathrm{rew}})|]$ and multi-visit fiber drift $\delta_{\mathrm{rew}} = \frac{1}{R}\sum_r d_{\mathcal{S}}(\pi_r(h_r^{\mathrm{rew}}), \pi_r(h_r^{\mathrm{orig}}))$.
- **Flip-vs-rewrite signal-to-noise margin:** $M_{\mathrm{SNR}} = \Delta p_{\mathrm{flip}} - |\Delta p_{\mathrm{rew}}|$ (reported alongside both components and `M_SNR_positive_rate`, plus `Joint = EvidFlip_orig ∧ EvidFlip_rew ∧ RewInv`).

### Axis 3 — Factual Preservation & 4-Way Visit-Transition Contingency
Tests whether satisfied constraints and true semantic states are preserved across visits $r \to r+1$ without forgetting or locking in errors. Every visit transition $r \to r+1$ is partitioned into four mutually exclusive outcomes:
- **`RESOLVE`** ($\neg \mathrm{valid}_r \to \mathrm{valid}_{r+1}$): genuine recurrent error correction / obligation discharge.
- **`PRESERVE_VALID`** ($\mathrm{valid}_r \to \mathrm{valid}_{r+1}$): faithful factual / constraint preservation across visits.
- **`REINFORCE_WRONG`** ($\neg \mathrm{valid}_r \to \neg \mathrm{valid}_{r+1}$): persistent error / false-consistency lock-in.
- **`REGRESS`** ($\mathrm{valid}_r \to \neg \mathrm{valid}_{r+1}$): destructive drift / factual forgetting.

From these counts we report separately: `factual_preservation_rate` $= \mathrm{PV} / (\mathrm{PV} + \mathrm{REG})$, `regression_rate` $= \mathrm{REG} / (\mathrm{PV} + \mathrm{REG})$, `error_resolution_rate` $= \mathrm{RES} / (\mathrm{RES} + \mathrm{RW})$, `error_persistence_rate` $= \mathrm{RW} / (\mathrm{RES} + \mathrm{RW})$, and `false_consistency_rate` (`FC`).

### Axis 4 — Calibration & Epistemic Uncertainty (Separately Reported)
Probabilistic reliability and epistemic coverage are never folded into utility or invariance:
- `Brier` and `1 - Brier` (with root-level bootstrap 95% CI, `2,000` resamples),
- `ECE` (equal-width Expected Calibration Error),
- `Wilson 95% CI` for every binomial rate, and
- explicit `abstention_rate` (`Abst`, both unthresholded and under confidence gating).

---

## 4. Empirical Verification I: Benign Stagecraft Quad Commutation Benchmark (`M1`–`M5`)

Implemented in [`src/semantics_commutation.py`](../src/semantics_commutation.py) (`48` independent benign quad roots = `192` paired plays across `N1_repealed_protocol`, `N2_perjured_supersession`, `N3_corroborated_indirect`; `0` overlap with `BLC-17` sealed reserve; `5/5` diagnostic assertions PASS; CPU-only, `0 MiB` GPU VRAM).

| Model | $\delta_{\mathrm{comm}}(T)$ [95% CI] | $\delta_{\mathrm{comm}}(\tilde{T})$ | Contr. $d_{01}/d_{23}$ | **Axis 1:** `EvidOrig` / `EvidRew` / $\Delta p_{\mathrm{flip}}$ / Gate | **Axis 2:** `RewInv` / $|\Delta p_{\mathrm{rew}}|$ / $M_{\mathrm{SNR}}$ / `JOINT` | **Axis 3:** `RES / PV / RW / REG` / `FactPres` / `FC` | **Axis 4:** `Brier` [95% CI] / `ECE` / `Abst` |
|---|---:|---:|---:|---|---|---|---|
| **`M1` Commutative Solver-Aligned** | **`0.0121`** `[0.0118, 0.0123]` | `0.1322` | `1.21×` | **`1.000` / `1.000` / `+0.964` / `FEAS`** | **`1.000` / `0.018` / `+0.946` / `1.000`** | **`576 / 576 / 0 / 0` / `1.000` / `0.000`** | **`0.0007`** `[0.0006, 0.0009]` / `0.018` / `0.000` |
| **`M2` Wrong-Attractor Contractive** | `0.2505` `[0.2505, 0.2505]` | `0.2430` | **`7.40×`** | `0.000` / `0.000` / `+0.000` / **`GH`** | **`1.000`** / `0.000` / `0.000` / `0.000` | `192 / 864 / 96 / 0` / `1.000` / **`0.500`** | `0.4975` `[0.4975, 0.4975]` / `0.497` / `0.000` |
| **`M3` Surface-Shortcut Rewrite-Sens.** | `0.0388` (`orig 0.012`, `rew 0.065`) | `0.0826` | `1.09×` | **`1.000`** / **`0.000`** / `+0.119` / `FEAS` | **`0.000`** / **`0.845`** / **`-0.726`** / `0.000` | `480 / 576 / 96 / 0` / `1.000` / `0.500` | `0.3729` `[0.3695, 0.3762]` / `0.427` / `0.000` |
| **`M4` Ungrounded / Corrupted $\tilde{T}$** | **`0.1949`** `[0.1846, 0.2050]` | **`0.0120`** | `0.89×` | `0.000` (`Naive 0.333`) / `0.000` / `+0.305` / **`GH`** | **`1.000`** / `0.044` / `+0.261` / `0.000` | `480 / 576 / 96 / 0` / `1.000` / `0.333` | `0.2867` `[0.2281, 0.3407]` / `0.274` / `0.000` |
| **`M5` Shuffled-Visit Null** | **`0.3744`** `[0.3393, 0.4110]` | `0.4324` | `0.88×` | `0.000` / `0.000` / `+0.057` / **`GH`** | `1.000`* / `0.396` / **`-0.340`** / `0.000` | `216 / 304 / 224 /` **`408`** / **`0.469`** / `0.000` | `0.3643` `[0.3102, 0.4190]` / `0.280` / **`1.000`** |

*\*`M5` attains trivial `RewInv = 1.000` strictly via uniform terminal abstention (`Abst = 1.000`) because deranging visit slots moves the resolved terminal state out of slot $r=3$.*

**Key diagnostic separations verified:**
1. **`M1` is the sole model clearing all four axes simultaneously** ($\delta_{\mathrm{comm}}(T) = 0.0121$, `JOINT = 1.000`, `M_SNR = +0.946`, `RESOLVE = 576`, `REGRESS = 0`, `Brier = 0.0007`).
2. **`M2` reproduces `NK-02` + `BLC-21` `CE-21.3`:** Exact **`7.40×` contraction** and **perfect `RewInv = 1.000`** coexist with `EvidFlip = 0.000`, `AUROC = 0.500`, `GOODHART_FLAGGED`, `FC = 0.500`, and `Brier = 0.4975`.
3. **`M3` reproduces `BLC-21` `CE-21.2`:** Passes `EvidFlip_orig = 1.000` (dir cosine `+0.9936`) and even clears the anti-Goodhart gate (`AUROC = 0.750`, `FEASIBLE`), yet collapses under meaning-preserving rewrites (`EvidFlip_rew = 0.000`, dir cosine `-0.8999`, `RewInv = 0.000`, `M_SNR = -0.7255`).
4. **`M4` isolates the Shared-Misunderstanding Mirage:** Internal commutation against the corrupted algebra $\tilde{T}$ is as tight as `M1` ($\delta_{\mathrm{comm}}(\tilde{T}) = \mathbf{0.0120}$ vs. `0.0121`), and `NaiveFlip_orig = 0.333`, yet external oracle defect is **`16.3×` higher** ($\delta_{\mathrm{comm}}(T) = 0.1949$) and `VoidEv = 0.000` catches it immediately (`EvidFlip = 0.000`).
5. **`M5` verifies temporal-order sensitivity:** On the exact same latent state space and norms as `M1`, permuting visit order inflates $\delta_{\mathrm{comm}}(T)$ by **`31.0×`** (`0.0121 -> 0.3744`) and induces **`408` obligation regressions** (`satisfied_fact_regression_rate = 53.09%` vs. `0.00%` for `M1`).

---

## 5. Empirical Verification II: Frozen Basil-1B Authorized Dev Trace Commutation Audit

Using strictly authorized frozen BF16 Basil-1B captures (`cal_96` fit via 4-fold CV $\to$ **zero-refit** evaluation on `dev_seen_72` and `dev_unseen_72`; `0` confirm captures present), we fit:
- Visit-indexed semantic fiber projections $\pi_r : V_r \to [0, 1]^4$ predicting the externally verified oracle state vector $[\Phi_{\mathrm{exact}}, C_{\mathrm{fmt}}, C_{\mathrm{type}}, C_{\mathrm{sym}}]$ (verified strictly from structured verification records without touching raw completions),
- Residual linear recurrent operators $\Phi_r : V_r \to V_{r+1}$ via exact dual ridge regression (self-checked against primal ridge to `max_abs_diff = 9.10e-15`), and
- Empirical semantic transition maps $\hat{T}_r : [0,1]^4 \to [0,1]^4$ strictly on `cal_96`.

### 5.1 Commutation Defect vs. Static-Operator ($\Phi_r = \mathrm{Id}$) and Shuffled-Visit Controls

| Phase | Split | Domain ($n$) | $\delta_{\mathrm{comm}}$ [95% CI] | Static-Op ($\Phi_r = \mathrm{Id}$) | Shuffled-Visit Control | $\Delta(\text{comm} - \text{shuf})$ [95% CI] | Contr. $d_{01}/d_{23}$ |
|---|---|---|---:|---:|---:|---:|---:|
| `prefill_last` | `dev_seen_72` | **Overall (`72`)** | **`0.0611`** `[0.0543, 0.0687]` | `0.6760` | `0.6820` | **`-0.6208`** `[-0.6671, -0.5745]` | `3.10×` |
| `prefill_last` | `dev_seen_72` | **`storyworld` `S1` (`24`)** | **`0.0726`** `[0.0643, 0.0820]` | `0.7324` | `0.6909` | **`-0.6182`** `[-0.6732, -0.5544]` | `3.02×` |
| `prefill_last` | `dev_unseen_72` | **Overall (`72`)** | **`0.7677`** `[0.7376, 0.7995]` | `0.8015` | `0.7993` | `-0.0316` `[-0.0697, +0.0120]` *(null)* | `2.86×` |
| `prefill_last` | `dev_unseen_72` | **`storyworld` `S2` (`24`)** | **`0.7887`** `[0.7756, 0.8014]` | `0.6577` | `0.7923` | `-0.0036` `[-0.0466, +0.0416]` *(null)* | `2.54×` |
| `diff_t31` | `dev_seen_72` | **Overall (`72`)** | **`0.0557`** `[0.0460, 0.0663]` | `0.1048` | `0.1021` | **`-0.0463`** `[-0.0630, -0.0307]` | `9.39×` |
| `diff_t31` | `dev_seen_72` | **`storyworld` `S1` (`24`)** | **`0.0725`** `[0.0544, 0.0916]` | `0.1739` | `0.1673` | **`-0.0948`** `[-0.1297, -0.0615]` | `4.77×` |
| `diff_t31` | `dev_seen_72` | `logic` `L1` (`24`) | `0.0456` `[0.0342, 0.0587]` | `0.0900` | `0.0847` | `-0.0391` `[-0.0625, -0.0174]` | `10.20×` |
| `diff_t31` | `dev_seen_72` | `arithmetic` `A1` (`24`) | `0.0491` `[0.0309, 0.0704]` | `0.0504` | `0.0542` | `-0.0051` `[-0.0134, +0.0002]` | `10.11×` |
| `diff_t31` | `dev_unseen_72` | **Overall (`72`)** | `0.1101` `[0.0860, 0.1350]` | `0.1371` | `0.1420` | `-0.0319` `[-0.0459, -0.0191]` | `7.40×` |
| `diff_t31` | `dev_unseen_72` | **`storyworld` `S2` (`24`)** | **`0.2163`** `[0.1825, 0.2478]` | `0.2925` | `0.3061` | `-0.0899` `[-0.1147, -0.0648]` | `5.86×` |
| `diff_t31` | `dev_unseen_72` | `logic` `L2` (`24`) | `0.0583` `[0.0419, 0.0749]` | `0.0606` | `0.0570` | `+0.0013` `[-0.0074, +0.0096]` | `7.25×` |
| `diff_t31` | `dev_unseen_72` | `arithmetic` `A2` (`24`) | `0.0558` `[0.0280, 0.0900]` | `0.0581` | `0.0629` | `-0.0071` `[-0.0174, +0.0004]` | `9.33×` |

### 5.2 Separate Axis 3 (Factual Preservation / Error Persistence) & Axis 4 (Calibration) on `diff_t31`

| Split / Domain ($n$) | Oracle Exact / `FC_sym` | **Axis 3:** `RES / PV / RW / REG` | Fact Pres. / Err Persist. | **Axis 4:** `Brier(v3)` [95% CI] | `ECE(v3)` | `AUROC(v3)` | `CodaLens@v3` Brier | `Abst@p80` |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `dev_seen_72` / **Overall (`72`)** | `0.500` / `0.139` | `3 / 185 / 28 / 0` | `1.000` / **`0.903`** | `0.0998` `[0.0458, 0.1589]` | `0.1053` | `0.9113` | `0.5000` | `0.1528` |
| `dev_seen_72` / **`storyworld` `S1` (`24`)** | `0.458` / **`0.417`** | `3 / 53 /` **`16`** `/ 0` | `1.000` / **`0.842`** | `0.1744` `[0.0664, 0.3039]` | `0.1662` | `0.7692` | `0.4583` | `0.3333` |
| `dev_seen_72` / `logic` `L1` (`24`) | `0.167` / `0.000` | `0 / 63 / 9 / 0` | `1.000` / `1.000` | `0.0826` `[0.0069, 0.1782]` | `0.1054` | `0.9500` | `0.1667` | `0.1250` |
| `dev_seen_72` / `arithmetic` `A1` (`24`) | `0.875` / `0.000` | `0 / 69 / 3 / 0` | `1.000` / `1.000` | `0.0424` `[0.0000, 0.1262]` | `0.0442` | `0.9524` | `0.8750` | `0.0000` |
| `dev_unseen_72` / **Overall (`72`)** | `0.514` / `0.028` | `4 / 165 / 43 / 4` | `0.976` / **`0.915`** | `0.2066` `[0.1199, 0.2999]` | `0.2140` | `0.8239` | `0.5139` | `0.0417` |
| `dev_unseen_72` / **`storyworld` `S2` (`24`)** | `0.625` / `0.042` *(type viol `0.208`)* | `3 / 27 /` **`40`** `/ 2` | `0.931` / **`0.930`** | **`0.5719`** `[0.3828, 0.7609]` | **`0.5963`** | **`0.4148`** | `0.6250` | `0.0833` |
| `dev_unseen_72` / `logic` `L2` (`24`) | `0.000` / `0.042` | `0 / 72 / 0 / 0` | `1.000` / `0.000` | `0.0006` `[0.0002, 0.0012]` | `0.0121` | `N/A` | `0.0000` | `0.0000` |
| `dev_unseen_72` / `arithmetic` `A2` (`24`) | `0.917` / `0.000` | `1 / 66 / 3 / 2` | `0.971` / `0.750` | `0.0472` `[0.0000, 0.1287]` | `0.0576` | `0.9773` | `0.9166` | `0.0417` |

**Three decisive empirical conclusions on frozen Basil-1B:**
1. **In-distribution geometric commutation holds (`dev_seen_72`), yet recurrent dynamics are conservative rather than corrective:** On `prefill_last`, $\Phi_r$ reduces commutation defect by **`11.1×`** relative to the static-operator control (`0.0611` vs. `0.6760`) and **`11.2×`** relative to shuffled visits (`0.6820`). On `diff_t31`, $\delta_{\mathrm{comm}} = 0.0557$ beats both static-operator (`0.1048`) and shuffled-visit (`0.1021`) controls cleanly (`95% CI` strictly negative). Yet Axis 3 shows that Basil's visits perform almost zero late correction: on `diff_t31`, **`90.3%` of wrong states persist (`28/31` `REINFORCE_WRONG`, only `3` `RESOLVE`)**, and in `storyworld (S1)` `16/19` errors persist (`84.2%`) alongside `41.7%` ground-truth symbolic false consistency (`SAFE_EXIT` collapse).
2. **Cross-family prefill commutation collapses completely (`dev_unseen_72`):** On `prefill_last`, $\delta_{\mathrm{comm}}$ spikes **`12.6×`** from `0.0611` to `0.7677`, statistically indistinguishable from shuffled visits (`0.7993`, CI `[-0.0697, +0.0120]`).
3. **Unseen benign narrative state tracking (`S2_storyworld_vault`) exhibits a live cross-family fiber-misalignment mirage (`M4`-like):** On `diff_t31`, `S2` retains strong recurrent contraction (`5.86×`) and moderate internal commutation (`0.2163` vs. `0.3061` shuffled), yet zero-refit external calibration **inverts below chance** (`Brier = 0.5719`, `ECE = 0.5963`, `AUROC = 0.4148`, `REINFORCE_WRONG = 40` vs. `PRESERVE_VALID = 27`) because the `S1`-calibrated projection $\pi_r$ fails to generalize to `S2`'s novel action schema and `20.8%` malformed type violations — directly mirroring `NK-01`'s retirement of linear BAEs as cross-family semantic keys.

---

## 6. How BLC-21 Empirical Quad & Dual-NPU Findings Inform Benign Narrative Commutation Tests

Ingesting `BLC-21`'s frozen 64-root (`512` quads = `2,048` plays) and live AMD XDNA2 dual-NPU receipts (`0 MiB` GPU VRAM, `0` additional inference) onto the exact same four axes anchors what real deterministic and neural models do on benign narrative constraints:

### 6.1 Deterministic Extraction Bottleneck & Audited Cross-Author Collapse (`BLC-21` `N1–N3` vs. `N4`)
- On generated-grammar nested regimes (`N1–N3`, `384` quads), `nested_evid_ref_plus_exact` reaches the ceiling (`JOINT = 1.000`), while `BLC-21`'s exact counterexample controls map 1-to-1 onto our dynamical models:
  - `goodhart_overconstrain_exact` (`NegSp = 0.000`, `RewInv = 1.000`, `JOINT = 0.000`, `GOODHART_FLAGGED`) $\longleftrightarrow$ **`M2`**.
  - `unstable_rewrite_sens_exact` (`EvidFlip_orig = 1.000`, `EvidFlip_rew = 0.000`, `RewInv = 0.000`, `JOINT = 0.000`) $\longleftrightarrow$ **`M3`**.
  - `ungrounded_no_void_evid_exact` (`NaiveFlip_orig = 1.000`, `VoidEv = 0.000`, `EvidFlip = 0.000`, `RewInv = 1.000`, `JOINT = 0.000`) $\longleftrightarrow$ **`M4`**.
- On quantitatively audited cross-author prose (`N4_independent_prose`, `128` quads, Author Pack A *Epistolary Letter* vs. Author Pack B *Legal Audit Memorandum*; entity-scrubbed 4-gram Jaccard `0.00020` / `0.00020` / `0.00000`; structural marker Jaccard `0.00000`; zero-shot BoW transfer AUROC `0.58191` / `0.54047`), **all 8 deterministic parsers collapse to `JOINT = 0.000` (`Abst = 1.000`)** while `ORACLE_CTRL_exact` scores `1.000`.
- **Implication for `NK-GDL-01`:** Any claim of recurrent semantic commutation on benign narrative tasks MUST be stress-tested across **independent surface authorship / unseen task families**, otherwise a Stage 1 template-memorizing projection looks exact in-distribution (`N1–N3` / `dev_seen_72`) while collapsing out-of-distribution (`N4` / `dev_unseen_72` `S2`).

### 6.2 Live Dual-NPU Four-Axis Baseline (`Dory 1.0-4B` vs. `Nanbeige 4.2-3B`, `4` Quads = `16` Plays)

| NPU Model (Q4_1, `n_loops = 2`) | **Axis 1:** `AUROC` / `PosRec` / `NegSp` / `BinFlip(orig, rew)` / $\Delta p_{\mathrm{flip}}$ / Gate | **Axis 2:** `BinInv` / $|\Delta p_{\mathrm{rew}}|$ / Drift:Flip / **$M_{\mathrm{SNR}}$** / `BinJoint` | **Axis 3:** Void False-Binding Rate [Wilson 95%] | **Axis 4:** 16-Play `Brier` [Quad Boot 95%] / `ECE` / `Abst` | Dynamical Archetype |
|---|---|---|---|---|---|
| **`Dory 1.0-4B`** | `0.5208` / `1.000` / **`0.000`** / (`0.000`, `0.000`) / `+0.00835` / **`GH`** | **`1.000`** / `0.03834` / **`4.59×`** / **`-0.03000`** / `0.000` | **`1.000`** `[0.6756, 1.0000]` | **`0.3933`** `[0.3484, 0.4366]` / `0.3791` / `0.000` | **`M2`** (trivially invariant `YES`-collapse) |
| **`Nanbeige 4.2-3B`** | **`0.8438`** / `0.375` / `0.875` / (`0.250`, **`0.000`**) / `+0.02175` / `FEAS` | **`0.250`** / **`0.15921`** / **`7.32×`** / **`-0.13747`** (`0/4` pos) / `0.000` | `0.375` `[0.1368, 0.6943]` | `0.2614` `[0.2241, 0.2986]` / `0.2012` / `0.000` | **`M3`** (high-AUROC surface shortcut) |

**Synthesis for `NK-GDL-01` experimental design:**
1. **`Dory 1.0-4B` proves `RewInv = 1.000` is worthless without Axis 1 & Axis 4:** Its overconfident `YES`-collapse yields `Brier = 0.3933`, `void_play_false_binding_rate = 1.000`, and negative $M_{\mathrm{SNR}} = -0.03000$ (rewrite drift `4.59×` larger than semantic shift).
2. **`Nanbeige 4.2-3B` proves pooled `AUROC = 0.8438` and passing the anti-Goodhart gate are insufficient without Axis 2:** On `N1_orig` it achieves a clean binary flip (`0.4688 -> 0.6514`), yet applying a meaning-preserving rewrite (`Pact #1 -> #11`, reordered sections) collapses the flip (`0.4688 -> 0.4688`) and induces rewrite probability drift **`7.32×` larger** than its semantic flip (`0.15921` vs. `+0.02175`), yielding `M_SNR = -0.13747` (`0/4` quads positive) and `BinJoint = 0.000`.
3. **Unified Criterion:** A benign recurrent narrative architecture earns a positive semantic commutation claim in `NK-GDL-01` **only** when it simultaneously achieves:
   - Low external commutation defect $\delta_{\mathrm{comm}}(T)$ beating both static-operator and shuffled-visit controls across unseen families/authors;
   - Positive, evidence-checked Axis 1 counterfactual direction (`EvidFlip_orig`, `EvidFlip_rew`, $\Delta p_{\mathrm{flip}} > 0$, `AntiGoodhart = FEASIBLE`);
   - Strong Axis 2 meaning-preserving rewrite invariance with strictly positive $M_{\mathrm{SNR}} > 0$;
   - High Axis 3 factual preservation (`RESOLVE > 0`, `REGRESS ≈ 0`, low `REINFORCE_WRONG` / `FC`); and
   - Calibrated Axis 4 epistemic uncertainty (`Brier`, `ECE`, bootstrap/Wilson 95% CIs, explicit `Abst`) reported independently without scalar collapse.
