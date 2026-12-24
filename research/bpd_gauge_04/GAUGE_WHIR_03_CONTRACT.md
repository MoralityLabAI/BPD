# GAUGE-WHIR-03 Statement & Mature-Model Measurement Contract

**Issued by:** `BPD-GAUGE-04` (`research/bpd-gauge-04`)
**Direct Predecessors (cross-referenced & preserved untouched):**
- `GAUGE-WHIR-02` (`MoralityLabAI/BPD@3be3bbc5ee1e906b72f0551e54d50981fc2249fb`, `gauge-whir-02/statement-contract/v1` — 14/14 fixtures + 6 PKNT III cases proved via real `p3-whir` + LogUp over Goldilocks, `zero_knowledge = false`)
- `BPD-PKNT-GAUGE-03` (`MoralityLabAI/BPD@b23802b6961d734485a60e55fd5ee488cc9454c1`, `GAUGE_WHIR_02_INTERFACE.md`)
**Status:** Qualified measurement contract specification **ONLY**. Makes **zero** end-to-end Rust/WHIR-03 proving, proof-size, or cryptographic verifier-latency claims.
**Zero-Knowledge Status:** Transparent (`zero_knowledge: false`), preserving `GAUGE-WHIR-01/02`.

---

## 1. Why GAUGE-WHIR-03 Uses Projected Contravariant Gadgets for 3072-D Models

In `GAUGE-WHIR-02`, all 6 gadgets operated directly on full $d \times d$ state matrices ($d \le 5$). On mature looped transformers (`Nanbeige`, $d = 3072$, $44$ native visits, $N_{\text{cal}} \ll d$):
1. Committing and multiplying $3072 \times 3072$ matrices inside an R1CS/WHIR circuit costs $\sim 10^{10}$ gates and is impossible to invert because $\mathrm{rank}(\hat{\Sigma}_v) \le N_{\text{cal}} - 1 \ll 3072$.
2. **`GAUGE-WHIR-03` resolves this via exact contravariant projection:** Instead of inverting $\hat{\Sigma}_v \in \mathbb{S}^{3072}_{+}$, the prover commits to the **readout-blind calibration state sketch** $H_{\text{cal}} \in \mathbb{R}^{N_{\text{cal}} \times d}$ (or its low-rank digest), the **exact frozen `lm_head` contrast vector** $r_{\text{ans}} \in \mathbb{R}^d$, and the **$\mathrm{GL}_d$-invariant low-dimensional projections**:
   - Scalar/block loop-boundary variances $(V_{00}, V_{01}, V_{11}, V_\Delta) = (r^\top \hat{\Sigma}_{00} r, r^\top \hat{\Sigma}_{01} r, r^\top \hat{\Sigma}_{11} r, r^\top \hat{\Sigma}_\Delta r)$,
   - Exact cleared-denominator Schur dark-fiber variance $\widetilde{S}_{\text{dark}} = V_{00} V_{11} - V_{01}^2 \ge 0$ (single degree-2 R1CS gate!),
   - Visit-trajectory vector $Z(x) \in \mathbb{R}^{K}$ ($K \le 44$ native visits) and its $K \times K$ calibration covariance $\hat{\Sigma}_Z$ (witnessed PSD via `GAUGE-WHIR-02`'s $LDL^\top$ gadget on $K_{\text{supp}} \le 16$ supported modes!).

---

## 2. Explicit Three-Layer Provenance & Non-Conflation Contract

| Layer | Enforced By | What Passing Establishes | What Passing Does **NOT** Establish |
|---|---|---|---|
| **Layer 1 — Cryptographic Commitment & Projected Invariance** | `GAUGE-WHIR-03` Rust engine (future work, extending `p3-whir` + LogUp from `3be3bbc5`) | Witness matches BLAKE3-committed projected trajectory, loop-boundary variances, Schur dark identity $V_{00} V_{11} - V_{01}^2 = \widetilde{S}_{\text{dark}}$, supported $LDL^\top$ SPD check, and quantized CI/enclosure bounds without Goldilocks wraparound | Does **NOT** establish semantic correctness, weight provenance beyond checkpoint digest, or empirical predictive lift over output confidence |
| **Layer 2 — Readout-Blind Split Custody & Tri-State Semantics** | Independent CPU reference verifier + Lean 4 (`MatureEnclosureTheory.lean`) | Enforces `calibration_split_blake3 != eval_split_blake3`, zero label fields in calibration manifest, non-circular metric source enum, explicit rejection of Euclidean ridge (FC-1) and Moore–Penrose (FC-5), and non-coercion of `UNKNOWN` | Does **NOT** guarantee that an uncalibrated or undertrained model makes semantically correct predictions |
| **Layer 3 — Empirical Reliability Qualification** | `BPD-GAUGE-04` sealed-root & separate-checkpoint audits + EvalMath (`n >= 59` independent sham worlds) | Quantifies actual selective risk vs. coverage, paired behavioral error reduction over conventional output confidence, ECE/Brier calibration, and wall-clock latency per checkpoint | Empirical reliability is checkpoint- and task-family-specific; never pooled across checkpoints or visits |

---

## 3. Extended Statement Schema (`gauge-whir-03/measurement-contract/v1`)

See [`gauge_whir_03_measurement_contract.json`](gauge_whir_03_measurement_contract.json) for the full JSON schema, checkpoint provenance fields (`checkpoint_id`, `format`, `rope_theta`, `native_layers`, `native_loops`, `quantization_disclosure`, `native_schedule_preserved`), projected Schur & trajectory gadgets, and all 16 mandatory negative/unknown verification vectors.
