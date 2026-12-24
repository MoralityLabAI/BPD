# GAUGE-WHIR-01 Interface Specification (Intrinsic Observability Certificate Contract)

**Issued by:** `BPD–PKNT-GAUGE-02` (`research/bpd-pknt-gauge-02`)
**Consumer:** `GAUGE-WHIR-01` (Rust WHIR + LogUp + BLAKE3 proof engine)
**Status:** Formal arithmetization and public-input interface specification **ONLY**. This document makes **zero** end-to-end Rust/WHIR proving claims, proof-size claims, or verifier-latency claims; `GAUGE-WHIR-01` qualifies the proof engine independently.

---

## 1. Separation of Trust Boundaries

| Boundary | Owned By | What It Establishes | What It Does NOT Establish |
|---|---|---|---|
| **Layer 1 — BLAKE3 / WHIR Commitment** | `GAUGE-WHIR-01` (Rust) | Prover committed to fixed field witness & public digests before Fiat–Shamir challenges. | Semantic validity, metric non-circularity, or real-valued precision. |
| **Layer 2 — LogUp + R1CS/AIR Constraints** | `GAUGE-WHIR-01` (Rust) | Witness satisfies the finite-field fixed-point algebraic checks in §3 below. | Checkpoint provenance outside public digest, or behavior outside certified ellipsoid/margin. |
| **Layer 3 — Metric Provenance & Nonlinear Semantics** | `BPD–PKNT-GAUGE-02` (Theory / CPU Reference / Lean) | Metric is independently justified (non-circular), Taylor + quantization remainder $R_k(\rho)$ clears threshold/margin, and `UNKNOWN` abstentions are respected. | Model intent, absence of covert computation, or private-weight equivalence. |

---

## 2. Public Inputs and Canonical Digest Binding

All public inputs are canonically serialized (UTF-8 JSON without BOM, sorted keys, exact rational/Q32.32 fixed-point encoding) and bound into the Fiat–Shamir transcript using domain-separated BLAKE3-256:

- `domain_tag`: `"BPD-PKNT-GAUGE-02/INTRINSIC-CERT/V1"`
- `circuit_1_blake3`, `circuit_2_blake3`: 32-byte BLAKE3 digests of the two public circuits.
- `metric_1_blake3`, `metric_2_blake3`: 32-byte BLAKE3 digests of the symmetric metrics $M_1, M_2 \in \mathbb{Q}^{d \times d}$.
- `gramian_1_blake3`, `gramian_2_blake3`: 32-byte BLAKE3 digests of the observability Gramians $W_1, W_2 \in \mathbb{Q}^{d \times d}$ (or dark-fiber restricted pencils).
- `metric_source_id`: `u8` enum strictly restricted to non-circular sources:
  - `1`: `INPUT_ANCHORED` ($M = (E_{\text{in}} \Sigma_u E_{\text{in}}^\top)^{-1}$)
  - `2`: `TASK_COVARIANCE` ($M = \Sigma_h^{-1}$ on frozen calibration inputs)
  - `3`: `CONTROLLABILITY` ($M = \mathcal{C}_s^{-1}$)
  - *Any other value (`0`, readout-derived, or Gramian-derived) MUST cause circuit unsatisfiability / rejection.*
- `fixed_point_scale_bits`: `u8` (default `32`, Goldilocks field $p = 2^{64} - 2^{32} + 1$, signed centered encoding in $[-(2^{48}), 2^{48}]$ with LogUp range guards preventing wrap-around modulo $p$).
- `domain_radius_q`, `enclosure_err_q`, `obs_threshold_q`, `decision_margin_q`: fixed-point bounds for nonlinear enclosure and margin clearance.

---

## 3. In-SNARK Algebraic Gadgets (Eliminating Eigensolvers Inside WHIR)

A direct eigensolver or determinant recursion is expensive inside an arithmetic proof system. `BPD–PKNT-GAUGE-02` specifies **certificate-assisted algebraic relations** of degree $\le 3$ that `GAUGE-WHIR-01` can verify with low constraint count and LogUp range checks:

### 3.1 State-Gauge Invertibility & Tied Diagonal Consistency
- Prover supplies $G, G^{-1} \in \mathbb{F}_p^{d \times d}$ (in Q32.32 fixed point) and per-visit hidden monomials $(P_t, \sigma_t)$.
- **Invertibility:** $G \cdot G^{-1} = S \cdot I_d$ ($d^2$ degree-2 constraints, where $S = 2^{\text{scale\_bits}}$).
- **Permutation bijectivity:** LogUp multiset equality $\sum_{i=0}^{m-1} (\beta - P_t(i))^{-1} = \sum_{i=0}^{m-1} (\beta - i)^{-1}$ in $\mathbb{F}_{p^2}$.
- **Tied diagonal consistency:** Copy constraints enforcing $(G_t, P_t, \sigma_t) = (G_{t'}, P_{t'}, \sigma_{t'})$ for every tied pair $t \sim_P t'$.

### 3.2 Strict Positive-Definiteness of $M_1$ via Witnessed $LDL^\top$ Factorization
Instead of computing $d$ nested determinants inside the SNARK:
- Prover supplies unit lower-triangular $L \in \mathbb{F}_p^{d \times d}$ ($L_{ii} = S$, $L_{ij} = 0$ for $j > i$) and diagonal pivots $D = (D_0, \dots, D_{d-1})$.
- **Symmetry check:** $M_{1,ij} = M_{1,ji}$ for all $i < j$.
- **Factorization check:** $M_1 = L \, \mathrm{diag}(D) \, L^\top$ (checked via auxiliary product $Y = L \, \mathrm{diag}(D)$ then $Y L^\top = M_1$, keeping every constraint degree 2, $O(d^3)$ gates).
- **Strict positivity check:** LogUp range lookup $D_i \in [D_{\min}, 2^{48})$ with $D_{\min} \ge 1$! By Sylvester's criterion, $M_1 = L D L^\top$ with $D_i > 0$ **proves $M_1 \succ 0$** (strict SPD, ruling out all rank-deficient and indefinite metrics!).

### 3.3 Consistent Metric Transport & Gramian Transport (Zero Matrix Inversion Inside Check!)
- **Metric transport:** Verify $G^\top M_2 G = M_1$ (via auxiliary $U_M = M_2 G$, then $G^\top U_M = M_1$, exact or within LogUp-checked fixed-point rounding slack $|\Delta_{ij}| \le \varepsilon_{\text{fp}}$). Because $G G^{-1} = I_d$ is already proved in §3.1, $G^\top M_2 G = M_1 \iff M_2 = G^{-\top} M_1 G^{-1}$ and immediately certifies $M_2 \succ 0$ as well!
- **Gramian transport:** Verify $G^\top W_2 G = W_1$ identically (via $U_W = W_2 G$, then $G^\top U_W = W_1$).

### 3.4 Generalized Spectrum Verification Without an In-SNARK Eigensolver
- Prover supplies generalized eigenvector matrix $V_1 \in \mathbb{F}_p^{d \times d}$ and sorted diagonal eigenvalues $\Lambda = \mathrm{diag}(\lambda_0, \dots, \lambda_{d-1})$ (or restricted $r \times r$ dark-fiber basis $B_1, V_{\text{dark}}, \Lambda_{\text{dark}}$).
- **Monotonicity:** LogUp range checks $\lambda_0 \ge \lambda_1 \ge \dots \ge \lambda_{d-1} \ge 0$.
- **$M_1$-orthonormality:** $V_1^\top M_1 V_1 = I_d$ (proves $V_1$ is a complete, non-degenerate $M_1$-orthonormal basis!).
- **Eigenpair equation on $C_1$:** $W_1 V_1 = M_1 V_1 \Lambda$ (exact or within LogUp-checked residual slack $\delta_{\text{eig}}$).
- **Automatic invariance on $C_2$:** Combined with §3.3 ($G^\top M_2 G = M_1$, $G^\top W_2 G = W_1$), setting $V_2 = G V_1$ algebraically forces $V_2^\top M_2 V_2 = I_d$ and $W_2 V_2 = M_2 V_2 \Lambda$ with the **identical spectrum $\Lambda$**! (Optional redundant check on $C_2$ catches fixed-point drift.)

### 3.5 Nonlinear Enclosure & Fail-Closed `UNKNOWN` Encoding
- **Fixed-point enclosure gate:** Circuit checks `g_lin_lower_q = sqrt_lam_q - R_k_over_rho_q - eig_tol_q`.
- **Tri-state output flag (`ACCEPTED`, `UNKNOWN`, `REJECTED`):** `GAUGE-WHIR-01` MUST NOT coerce an `UNKNOWN` enclosure/margin failure into `ACCEPTED`. When `g_lin_lower_q <= obs_threshold_q` or `readout_err_q >= decision_margin_q`, the circuit must output `UNKNOWN` (or fail the acceptance predicate cleanly).

---

## 4. Machine-Readable Contract

See [`whir_interface_spec.json`](whir_interface_spec.json) for the exact field names, fixed-point scaling, constraint-degree tags, and mandatory negative test vectors that `GAUGE-WHIR-01` must reject.
