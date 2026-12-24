# GAUGE-WHIR-02 Statement & Proof-Engine Contract

**Upstream Anchors**
- Intrinsic metric specification & frozen 14-fixture suite: `BPD-PKNT-GAUGE-02` (`0c948208`, `whir_interface_spec.json`, `GAUGE_WHIR_01_INTERFACE.md`).
- Banked predecessor (`GAUGE-WHIR-01`): `b3a2e8bacec7ade36e205012206180fdef679534` (`research/gauge_whir_01/BANKED_RECEIPT.json`).
- Proof backend pin: `Client-Side-Proving/Plonky3@458ef546a251ab4d9d73c453d24a414334786ca0` (`p3-whir`, `p3-blake3`, `p3-goldilocks`, `SecurityAssumption::JohnsonBound`, `security_bits = 100`, `pow_bits = 12`).

## 1. Two-Layer Separation (Cryptographic Proof vs. Semantic Assurance)

| Layer | Enforced By | What Passing Establishes | What Passing Does **NOT** Establish |
| --- | --- | --- | --- |
| **Layer 1 (Arithmetized Proof)** | Degree-2 R1CS + Haböck LogUp + 5 sumchecks + 2 `p3-whir` openings over Goldilocks $\mathbb{F}_p \hookrightarrow \mathbb{F}_{p^2}$ (`zero_knowledge = false`) | Exists a witness `(G, G_inv, perm, scales, L, D, V_1, Lambda, s_seq, r_seq, ...)` satisfying all 6 `GAUGE-02` gadgets and bound to the public BLAKE3 statement/metadata digest | Does not by itself prove behavioral safety outside the certified radius, does not prove zero knowledge, and — if the `metric_source_id` gate were omitted — would even accept circular metrics (`M = W`) |
| **Layer 2 (Semantic & Provenance Obligations)** | Witness-free independent checker + exact anti-wraparound guard + Lean 4.35.0 formal theorems (`formal/GaugeWhir02.lean`) | Enforces non-circular metric provenance (`metric_source_id ∈ {1,2,3}`), zero Goldilocks wraparound (`lcm ≤ 2^40`, `|scaled| ≤ 2^48`, pivot numerators/denominators `∈ [1, 2^30]`), exact linear Gramian correspondence (`linear_exact`), independently recomputed $M$-whitened regularity `(L_M, H_M, L_q)` (`nonlinear_enclosure`), and conservative `UNKNOWN` non-coercion | Does not claim global behavioral equivalence outside the $M$-ellipsoid tube or claim latency advantage over classical verification on small fixtures |

## 2. All 6 Arithmetized `GAUGE-02` Gadgets

1. **Metric Non-Circularity Gate (`metric_source_id ∈ {1, 2, 3}`):**
   - Public `metric_source_id` (`1 = input_anchored`, `2 = task_covariance`, `3 = controllability`) is absorbed into the BLAKE3 Fiat-Shamir transcript, checked in R1CS via `(s - 1)(s - 2)(s - 3) = 0`, and cross-checked against hash-bound `metadata.metric_source` at Layer 2.
2. **Gadget 1 (`state_gauge_invertibility`):**
   - $G \cdot G^{-1} = I_d$ over exact Goldilocks rational embedding.
3. **Gadget 2 (`tied_diagonal_consistency` + Circuit Parameter Transport):**
   - Sign legality $s_{t,i}^2 = 1$, exact tied copy equality across repeated block visits (`perm[t] == perm[t0]`, `scales[t] == scales[t0]`), linear interface/affine transport ($G E_{\text{in},1} = E_{\text{in},2}$, $G^\top r_2 = r_1$, $G b_{\text{out},1} = b_{\text{out},2}$, $G B_{\text{inp},1} = B_{\text{inp},2}$), and bilinear hidden-unit multiset equality via **Haböck LogUp** against public `circuit_1` tables.
4. **Gadget 3 (`metric_spd_ldlt`):**
   - Symmetric $M_1 = M_1^\top$, unit lower-triangular $L$, $Y = L \cdot \mathrm{diag}(D)$, $Y L^\top = M_1$, and wraparound-free exact rational strict positivity $D_i \cdot k_i = n_i$ with $n_i, k_i \in [1, 2^{30}]$ via 30-bit binary decompositions (formally proven wraparound-free in `GaugeWhir02.goldilocks_pivot_positivity_no_wraparound`).
5. **Gadget 4 (`consistent_metric_and_gramian_transport`):**
   - $U_M = M_2 G$ and exact $G^\top U_M = M_1$ (rejects untransported Euclidean metrics and FC-1 naive Euclidean ridges).
   - $U_W = W_2 G$ with exact $G^\top U_W = W_1$ in `linear_exact` mode, or bit-range-checked integer slack $|S_g (G^\top U_W - W_1)_{ij}| \le \lfloor S_g \varepsilon_{\text{gram}} \rfloor$ in `nonlinear_enclosure` mode.
6. **Gadget 5 (`generalized_eigenbasis_cert`):**
   - Deterministically derives exact rational dark-fiber basis $B_1 = \ker(r_1^\top)$ and $(W_{1,\text{dark}}, M_{1,\text{dark}})$ from public $(W_1, M_1, r_1)$, quantizes to Q20 ($2^{20}$), and verifies descending $\Lambda_0 \ge \dots \ge \Lambda_{r-1} \ge 0$, $M$-orthonormality $|(V_1^\top M_{1,\text{dark}} V_1 - I_r)_{ij}| \le \delta_{\text{eig}}$, and residual $|(W_{1,\text{dark}} V_1 - M_{1,\text{dark}} V_1 \mathrm{diag}(\Lambda))_{ij}| \le \delta_{\text{eig}}$ without running any eigensolver inside the SNARK.
7. **Gadget 6 (`nonlinear_enclosure_and_margin_gate`):**
   - Quantized to Q22 ($2^{22}$, 1 ULP $\approx 2.38 \times 10^{-7}$) with conservative one-sided rounding (upper bounds rounded up, lower bounds rounded down), using independently derived public `(L_M, H_M, L_q)` from `(c1, c2, M1, M2)`.
   - Binds tri-state `claimed_verdict_enum ∈ {2 = ACCEPT_INTRINSIC_NONLINEAR, 3 = UNKNOWN}` with `is_accept = 3 - v`, enforcing strict domain containment, strict margin clearance (`step_err < decision_margin`), and strict observability clearance (`sqrt_lam - R_k/rho - eig_tol > obs_threshold`) whenever `is_accept = 1`. Forging `ACCEPT` on any `UNKNOWN` fixture is cryptographically unsatisfiable.

## 3. Explicit Non-Claims

- **Not Zero Knowledge:** `zero_knowledge = false` on every receipt; standard `p3-whir` + unmasked sumchecks do not hide witness polynomials. Receipts claiming `zero_knowledge = true` are rejected fail-closed.
- **Not Latency-Superior on Small Fixtures:** Classical verification remains faster (`0.36–8.35 ms`) than witness-free WHIR+LogUp (`2.03–13.25 ms`) across tested `d = 2..8, T = 3..8` fixtures. WHIR's concrete value here is independent witness-free verification of all 6 intrinsic-metric gadgets.
- **Not Unconditional Behavioral Assurance:** Layer-1 acceptance certifies only the arithmetized relation; Layer-2 provenance, regularity derivation, and `UNKNOWN` non-coercion remain mandatory.
