# NK-COHOMOLOGY-01 — Preregisterable Testable Predictions for Real Looped Models

**Status:** Pre-prospective mathematical predictions anchored to [`THEORY.md`](THEORY.md) and [`lean/NkCohomology01/SemanticCohomology.lean`](lean/NkCohomology01/SemanticCohomology.lean) (`18/18` theorems verified before any prospective run).  
**Non-Transfer Caveat (`CE-6`):** Synthetic linear-sheaf theorems motivate the **exact diagnostic operators, negative controls, and stratification criteria** below; they do **not** claim linear arithmetic cohomology transfers wholesale to nonlinear neural checkpoints. All margins below are preregistered falsification criteria for future held-out evaluation on frozen looped models (`Basil-1B`, `Dory 1.0-4B`, `Huginn-0125`, `Nanbeige4.2-3B`) without opening any sealed confirmation reserves (`confirm_seen_72`, `confirm_unseen_72`, `blc17_72_world_reserve`, `gauge05_conf_split_sealed`, `nk03_confirm_24`).

---

## P1 — Single-Chain Gauge Blindness vs. Quad-Prism Obstruction Observability

- **Theoretical Anchor:** Theorem `T7` ($H^1(P_R; \mathcal{F}) = 0$ for invertible visit chains) vs. Theorem `T8` / `T11` on the Centipede quad prism $P_{R+1} \times C_4$ ($\beta_1 = 4R + 1$).
- **Operational Protocol:** On fresh Stagecraft quads (`BLC-21/24`), construct a genuine discrepancy 1-cochain $\omega$ ($\omega_{\mathrm{int}}$ via counterfactual/rewrite transition patching or $\omega_{\mathrm{offset}}$ over support-varying $U_e$, audited against `Lemma 1.1` / `T1`) on: (i) the unbranched single-play visit chain $P_{R+1}$ (invertible $T_{\mathrm{vis}}$), (ii) the full Centipede quad prism $P_{R+1} \times C_4$, and (iii) the fake-cohomology negative control $\omega_{\mathrm{naive}}(e) = \pi_w(h_w) - T_e(\pi_u(h_u))$. Stratify evaluation to approximately flat faces ($\|R_f\|/\|T\| < 0.15$) with nonzero anchored observability.
- **Quantitative Prediction:**
  1. $\|\omega_{\mathrm{harm}}\|_{W_1} \le 10^{-10}$ (`float64`) on 100% of single-chain $P_{R+1}$ instances and 100% of $\omega_{\mathrm{naive}}$ negative controls.
  2. On flat, anchored strata of $P_{R+1} \times C_4$, $\|\omega_{\mathrm{harm}}\|_{W_1}$ achieves $\mathrm{AUROC} > 0.65$ (95% root-bootstrap CI lower bound $> 0.55$) separating semantically inconsistent/wrong quads from consistent correct quads, strictly exceeding raw single-chain residual $\|\omega_{P_{R+1}}\|$ ($\Delta\mathrm{AUROC} > 0$).
- **Falsifier:** $\|\omega_{\mathrm{harm}}\|_{W_1} > 10^{-6}$ on $P_{R+1}$ or $\omega_{\mathrm{naive}}$ (pipeline defect), **or** $P_{R+1} \times C_4$ harmonic norm yields $\mathrm{AUROC} \le 0.55$ (95% CI covers $0.50$) or $\Delta\mathrm{AUROC} \le 0$ vs. $\|\omega_{P_{R+1}}\|$.

---

## P2 — Hodge Separation of Gauge-Removable Visit Drift (e.g., `Nanbeige4.2-3B` `9×` Cross-Loop Scale Jump)

- **Theoretical Anchor:** Theorem `T4` (Layer-2 metric congruence), Theorem `T5` (Layer-3 shift invariance of $\|\omega_{\mathrm{harm}}\|_{W_1}$ vs. non-invariance of $\eta_{\mathrm{obs}}$), Theorem `T6` (Hodge Pythagoras), and Section 5 Part D (Loewner $(1\pm a)$ stability).
- **Operational Protocol:** Compare `Nanbeige4.2-3B` (`9.0×` cross-loop scale jump documented in `BAE-05`) against `Huginn-0125`, `Dory 1.0-4B`, and `Basil-1B` using calibration-frozen Mahalanobis precision tensors $W_0, W_1$ (auditing Loewner uncertainty $a_1 < 0.5$). Include a synthetic `9×` Layer-3 gauge-shift control $\omega \mapsto \omega + \delta^0 c$.
- **Quantitative Prediction:**
  1. Under synthetic `9×` shift $\delta^0 c$, $\|\omega_{\mathrm{harm}}\|_{W_1}$ changes by $\le 10^{-10}$ while $\eta_{\mathrm{obs}}$ drops sharply.
  2. Across accuracy-preserving flat `9×` cross-loop slices in `Nanbeige4.2-3B`, gauge-removable energy $\|\delta^0 b^*\|_{W_1}^2$ absorbs the bulk of raw discrepancy ($\eta_{\mathrm{obs}} < 0.30$), and congruence-normalized $\|\omega_{\mathrm{harm}}\|_{W_1}$ strictly outperforms raw $\|\omega\|_{W_1}$ at cross-architecture quad-failure detection ($\Delta\mathrm{AUROC} > 0$).
- **Falsifier:** $\|\omega_{\mathrm{harm}}\|_{W_1}$ shifts under $\delta^0 c$, **or** accuracy-preserving flat `9×` slices yield $\eta_{\mathrm{obs}} > 0.70$, **or** $\|\omega_{\mathrm{harm}}\|_{W_1}$ underperforms raw $\|\omega\|_{W_1}$ (95% CI of $\Delta\mathrm{AUROC} < 0$).

---

## P3 — Quad-Holonomy Conservation & Side-Wall Curvature Localization of `RESOLVE` (vs. Forgetful Erasure)

- **Theoretical Anchor:** Theorem `T9` (Discrete Bianchi Identity) and Theorem `T10` (Quad-Holonomy Conservation & `RESOLVE` Curvature Requirement).
- **Operational Protocol:** Partition visit slices $(r \to r+1)$ on `BLC-21/24` into `RESOLVE` ($\|\mathrm{hol}(Q_r)\| > \tau$, $\|\mathrm{hol}(Q_{r+1})\| \le \tau$), `PERSIST` (both $> \tau$), `REGRESS` ($\le \tau \to > \tau$), and `STABLE_OK` (both $\le \tau$). Measure the Bianchi ratio
  $$\rho_{\mathrm{bianchi}}(r) := \frac{\|T_{e'_{r+1,1}}\|_{\mathrm{op}}\|W_{r,0}\| + \|W_{r,1}\| + \|W_{r,2}\| + \|T_{e'_{r+1,2}}\|_{\mathrm{op}}\|W_{r,3}\|}{\max\big(\epsilon,\; \sigma_{\min}(T_{v_{r,2}})\|\mathrm{hol}(Q_r)\| - \|\mathrm{hol}(Q_{r+1})\|\big)},$$
  alongside $\sigma_{\min}(T_{v_{r,2}})$, flatness residual $\|R_{W_{r,k}}\|_{\mathrm{op}}$, and wall-type breakdown (`flip` walls $W_0, W_2$ vs. `rew` walls $W_1, W_3$), against a cross-item visit-permutation control.
- **Quantitative Prediction:**
  1. On flat slices, every non-erasing `RESOLVE` ($\sigma_{\min}(T_{v_{r,2}}) \ge \sigma_{\mathrm{inj}}$) obeys $\rho_{\mathrm{bianchi}}(r) \ge 1$ (up to flatness slack) and exhibits strictly larger $\max_k \|W_{r,k}\|$ than `PERSIST` and `STABLE_OK`, localized to the causal wall type (`flip` vs. `rew`).
  2. Any flat `RESOLVE` with near-zero side-wall curvature exhibits collapsed $\sigma_{\min}(T_{v_{r,2}}) \ll \sigma_{\mathrm{inj}}$ paired with erased downstream decodability (identifying forgetful collapse rather than genuine reasoning resolution).
- **Falsifier:** Flat, well-conditioned ($\|R\| \approx 0$, $\sigma_{\min}(T_{v_{r,2}}) \ge 0.5$) `RESOLVE` with $\rho_{\mathrm{bianchi}}(r) < 1 - \text{tol}$ (implementation bug), **or** empirical `RESOLVE` transitions exhibit neither elevated side-wall curvature nor reduced $\sigma_{\min}(T_{v_{r,2}})$ relative to `PERSIST`/`STABLE_OK` (nonlinear channel bypass per `CE-6`).

---

## P4 — Anchored Observability Floor & `COMMON_ERROR_MIRAGE` (Dark-Fiber Gating)

- **Theoretical Anchor:** Theorem `T12` (Anchored Uniqueness & Zero Dark-Fiber Requirement), Section 5 Part D ($\sigma_{\min}(\delta^0_{\mathrm{anc}})^{-1}$ error scaling), and `CE-3a/b`.
- **Operational Protocol:** On `Dory 1.0-4B` vs. `Huginn-0125` (`BLC-21`) and `Basil-1B` (extending `NK-GDL-02`), stratify evaluation by: (i) unanchored ($V_{\mathrm{anc}} = \emptyset$) vs. externally anchored ($V_{\mathrm{anc}}$ from an independent symbolic verifier, $\sigma_{\min}(\delta^0_{\mathrm{anc}}) > 0$), and (ii) local dark-fiber target leakage $\gamma_{\mathrm{dark}} := \|q_u|_{\ker(\pi_u) \cap \mathcal{R}_u}\|$ (`POSITRON-01/02` nullspace probe variance).
- **Quantitative Prediction:**
  1. Unanchored low-$\|\omega_{\mathrm{harm}}\|$ roots in the top $\gamma_{\mathrm{dark}}$ quartile exhibit high `COMMON_ERROR_MIRAGE` rate (consistent wrong answers across all 4 quad plays, $\omega \approx 0$) and provide $\Delta\mathrm{AUROC} \le 0.02$ over cheap terminal output confidence.
  2. Adding external anchoring ($\sigma_{\min}(\delta^0_{\mathrm{anc}}) > 0$) and restricting to the bottom $\gamma_{\mathrm{dark}}$ quartile strictly reduces `COMMON_ERROR_MIRAGE` rate and lifts error detection ($\Delta\mathrm{AUROC} > 0.05$ over terminal output confidence), with gluing error scaling inversely with $\sigma_{\min}(\delta^0_{\mathrm{anc}})$.
- **Falsifier:** High-$\gamma_{\mathrm{dark}}$ unanchored low-$\|\omega_{\mathrm{harm}}\|$ items already achieve mirage rate $\le 2\%$ and $\Delta\mathrm{AUROC} > 0.05$ over output confidence, **or** anchoring + low $\gamma_{\mathrm{dark}}$ yields zero mirage reduction (95% CI includes $0$).

---

## P5 — Support-Boundary Restriction ($X_{\mathrm{supp}}$ vs. Forced-Total Imputation Over `UNKNOWN`)

- **Theoretical Anchor:** Section 2.3 Justification Boundary (`NK-GDL-02` partial observers $\pi_u : H_u \to \mathrm{Option}\,S_u$), Theorem `T5` (sentinel shifts violate Layer-3 invariance), and Theorem `T7` (acyclic collapse safeguard).
- **Operational Protocol:** Using calibration-frozen partial observers, compare: (i) restriction to the supported subcomplex $X_{\mathrm{supp}}$ — explicitly tagging any item whose remaining supported graph has $\beta_1(X_{\mathrm{supp}}) = 0$ (with invertible $T_e$) as **`UNDECIDABLE_ACYCLIC`**, never "consistent"! — vs. (ii) forced-total imputation $X_{\mathrm{tot}}$ (`UNKNOWN` $\mapsto 0$ and `UNKNOWN` $\mapsto \bar{s}_u$). Run a sentinel-shift stress test (`0` $\mapsto$ `10`) and stratify by abstention count ($0$ vs. $\ge 1$ dropped vertices with $\beta_1(X_{\mathrm{supp}}) \ge 1$).
- **Quantitative Prediction:**
  1. On zero-abstention items, $X_{\mathrm{supp}}$ and $X_{\mathrm{tot}}$ agree identically.
  2. On partially abstaining cyclic items (excluding `UNDECIDABLE_ACYCLIC`), $X_{\mathrm{tot}}$ inflates $\|\omega_{\mathrm{harm}}\|_{W_1}$ monotonically with abstention fraction and jumps sharply under sentinel shift `0 → 10`, whereas $X_{\mathrm{supp}}$ is strictly sentinel-invariant and achieves lower false-alarm rate / higher consistency precision at matched coverage.
- **Falsifier:** On partially abstaining cyclic items at matched coverage (excluding `UNDECIDABLE_ACYCLIC`), forced-total $X_{\mathrm{tot}}$ beats $X_{\mathrm{supp}}$ by $\Delta\mathrm{AUROC} > 0.03$ (95% CI $> 0$) with lower false-alarm rate, **or** the `0 → 10` sentinel shift fails to change $\|\omega_{\mathrm{harm}}(X_{\mathrm{tot}})\|_{W_1}$ (pipeline bug).
