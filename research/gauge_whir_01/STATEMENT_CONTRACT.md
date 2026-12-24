# GAUGE-WHIR-01: Public Statement, Witness Schema, and Proof-Engine Boundary Contract

**Schema Version:** `gauge-whir-01/statement-contract/v1`
**Proof Backend:** `p3-whir` + `p3-blake3` + `p3-goldilocks` (`Client-Side-Proving/Plonky3` pinned rev `458ef546a251ab4d9d73c453d24a414334786ca0`) + Haböck LogUp (`ePrint 2022/1530`) + multilinear degree-2/3 sumchecks over Goldilocks $\mathbb{F}_p \hookrightarrow \mathbb{F}_{p^2}$ (`Goldilocks` / `BinomialExtensionField<Goldilocks, 2>`, 128-bit challenge space) with BLAKE3 (`blake3 = 1.8.3` / `p3-blake3`) Merkle commitments and `SerializingChallenger64` BLAKE3 Fiat–Shamir transcripts.
**Zero-Knowledge Status:** **`zero_knowledge: false` (TRANSPARENT / NON-ZK).** We run `p3-whir`'s standard `WhirProver` (`SecurityAssumption::JohnsonBound`, provable 100-bit security, NOT `HidingWhirProver`) with unmasked multilinear sumchecks and public witness dimensions. **Do not claim zero knowledge** for this prototype.

---

## 1. Public Statement & Witness Schema

### 1.1 Public Statement (`PublicStatement`)
Every verification run binds an explicit, canonicalized JSON `PublicStatement` whose BLAKE3 digest `statement_digest_blake3` is absorbed into the Spongefish `DomainSeparator` before any commitment or challenge:

```json
{
  "schema_version": "gauge-whir-01/statement-contract/v1",
  "fixture_id": "string",
  "mode": "exact | approx",
  "circuit_family": "recurrent_odd_mlp_v1 | recurrent_relu_mlp_v1 | pknt3_attention_v1",
  "state_subgroup": "gl | orthogonal | signed_perm",
  "schedule": ["block_id_0", "..."],
  "circuit_1_blake3": "64-hex-char BLAKE3 digest of canonical circuit_1",
  "circuit_2_blake3": "64-hex-char BLAKE3 digest of canonical circuit_2",
  "fixed_point_scale_denom": "u64 exact common denominator D_common",
  "approx_spec": {
    "claimed_eps_0": "rational string (optional; required iff mode == approx)",
    "claimed_eps_step": "rational string",
    "claimed_eps_readout": "rational string",
    "claimed_lipschitz": "rational string",
    "domain_bound_linf": "rational string",
    "decision_margin": "rational string"
  },
  "metadata_blake3": "64-hex-char BLAKE3 digest of hash-bound metadata envelope"
}
```

### 1.2 Classical & Factored Witness (`GaugeWitness`)
For classical exact reference verification (Phase 2), the untrusted prover supplies a `GaugeWitness` in either **explicit** form or **Schreier–Sims factored** form (ADS26 Theorem 2.3(3), Eq. 6):
- `state_gauges`: $(G_0, \dots, G_T)$ and explicit inverses $(G_0^{-1}, \dots, G_T^{-1})$ over exact rationals $\mathbb{Q}^{d \times d}$.
- `visit_block_gauges`: for each visit $t \in \{0,\dots,T-1\}$:
  - `perm`: permutation $P_t \in S_m$ (or `factored_transversals`: sequence $(\tau_0, \dots, \tau_{m-1})$ of stabilizer-chain coset representatives where each $\tau_i$ fixes $0,\dots,i-1$ and maps $i \mapsto \tau_i(i) \ge i$, composing to $P_t = \tau_0 \circ \tau_1 \circ \cdots \circ \tau_{m-1}$),
  - `scales`: $s_t \in \mathbb{Q}^m$ (signs $\{\pm 1\}^m$ for odd activations; strictly positive $\mathbb{Q}_{>0}^m$ for ReLU),
  - optional attention scalars $(\alpha_t, \beta_t) \in (\mathbb{Q}^\times)^2$ for `pknt3_attention_v1`.
- Optional consistency attachments when testing quotient lifts:
  - `abelian_cocycle`: per-visit local sign vectors in $\{\pm 1\}^m$, tied pairs, and global diagonal sign (ADS26 §5.4).
  - `scott_factor_graph`: nonabelian factor degree $k$, per-factor permutations $g_D \in S_k$, and directed edges $(u, v, \theta_x, \theta_y)$ checking $g_v \circ \theta_x = \theta_y \circ g_u$ (ADS26 §5.5, Lemma 5.15, Eq. 12).

### 1.3 Proof Receipt (`WhirLogUpReceipt`)
Serialized, self-contained receipt passed to the **independent checker** (which has **no access** to prover state, witness RNG, or search internals):
- `schema_version`: must equal `"gauge-whir-01/receipt/v1"`.
- `zero_knowledge`: boolean (must be `false` for this protocol; rejected if claiming `true` under `Mode::Standard`).
- `statement`: full `PublicStatement` (including `circuit_1_blake3`, `circuit_2_blake3`, `metadata_blake3`).
- `metadata`: `HashBoundMetadata` (label, provenance, timestamp, notes — hashed and matched against `statement.metadata_blake3`).
- `whir_params`: serialized `WhirParamsSummary` (`field = "Goldilocks F_p -> F_{p^3}"`, `regime = "Johnson"`, `mode = "Standard"`, `security_bits = 100`, `hash = "BLAKE3"`, `poly_log_size`, `rate`, `folds`).
- `arithmetization_summary`: explicit counts of witness slots, LogUp lookup slots, quadratic R1CS-style constraint rows, fixed-point denominator $D_{\text{common}}$, and maximum absolute integer magnitude check (`max_abs_int < p / 2^20`).
- `proof_bytes_hex` & `proof_bytes_len`: canonical `bincode`-serialized cryptographic payload (checked for exact length with zero trailing garbage bytes!) covering:
  1. Stage-1 `p3-whir` commitment (`MerkleCap` over BLAKE3) to primary witness multilinear polynomial $W_1 \in \mathbb{F}_p^{2^{\mu_1}}$,
  2. Post-commitment Fiat–Shamir Haböck LogUp challenges $(\eta, \beta) \in \mathbb{F}_{p^2}^2$ sampled from `SerializingChallenger64<Goldilocks, HashChallenger<u8, Blake3, 32>>`,
  3. Stage-2 `p3-whir` commitment to the 2-column base-field representation $[W_{2,c_0}, W_{2,c_1}]$ of the LogUp inverse polynomial $W_2[k] = (\beta - U[k])^{-1} \in \mathbb{F}_{p^2}^{2^{\mu_2}}$,
  4. Five interactive-turned-Fiat–Shamir multilinear sumchecks over $\mathbb{F}_{p^2}$:
     - **Sumcheck #1 (R1CS outer, degree 3):** proves $\sum_x \mathrm{eq}(\tau_1, x)(A(x)B(x) - C(x)) = 0$,
     - **Sumcheck #2 (R1CS inner, degree 2):** reduces claimed $(v_A, v_B, v_C)$ against verifier-compiled public matrices $(M_A, M_B, M_C)$ to $W_1(r_{\text{in}})$,
     - **Sumcheck #3 (LogUp inverse well-formedness, degree 3):** proves $\sum_k \mathrm{eq}(\tau_2, k) S_{\text{active}}(k)(W_2(k)(\beta - U(k)) - 1) = 0$,
     - **Sumcheck #4 (LogUp wire binding, degree 2):** proves $U(r_2) = \langle \mathbf{c}_U(r_2), W_1 \rangle$ reducing to $W_1(r_U)$,
     - **Sumcheck #5 (Per-visit Haböck LogUp rational-sum identity, degree 2):** proves $\sum_k (\sum_t \nu^t S_{\text{visit}, t}(k)) W_2(k) = \sum_t \nu^t \sum_j (\beta - f_1^{(t)}(j))^{-1}$ reducing to $W_2(r_3)$,
  5. Two real `p3-whir` prescribed-point opening proofs (`PrescribedPointPcs::open_at` / `verify_at`, `SecurityAssumption::JohnsonBound`, 100-bit security, BLAKE3 Merkle):
     - Opening $W_1$ at $[0^{\mu_1}, r_{\text{in}}, r_U]$ (verifying $W_1(0) = 1$, $W_1(r_{\text{in}})$, and $W_1(r_U)$),
     - Opening $[W_{2,c_0}, W_{2,c_1}]$ at $[r_2, r_3]$ (verifying $W_2(r_2)$ and $W_2(r_3)$).
- `semantic_attestation`: explicit fields recording classical overflow safety, activation equivariance match, and (for approximate mode) independently certified Lipschitz/defect/margin bounds.

---

## 2. Exact WHIR + LogUp + Sumcheck Arithmetization

Let $p = 2^{64} - 2^{32} + 1$ (Goldilocks prime, `p3_goldilocks::Goldilocks`) and $\mathbb{F} = \mathbb{F}_{p^2}$ (`BinomialExtensionField<Goldilocks, 2>`, 128-bit challenge space). Every rational $a/b \in \mathbb{Q}$ embeds homomorphically into $\mathbb{F}_p$ via $a \cdot b^{-1} \bmod p$ (with Layer-2 semantic anti-wraparound checks enforcing `lcm_denom <= 2^24` and `max_abs_scaled_int <= 2^32`).

### 2.1 Deterministic Public Compiler & Witness Layout
Both the prover and the independent checker call the **exact same deterministic compiler** `compile_public_system(statement, c1, c2)` taking **zero witness input**:

1. **Stage-1 primary witness vector** $W_1 \in \mathbb{F}_p^{N_1}$ ($N_1 = 2^{\mu_1} \ge 32$, committed via `p3-whir` BEFORE $(\eta, \beta)$ are sampled):
   - Slot `0`: constant `1` (verified directly at `Point::hypercube(0, mu_1)` by `p3-whir`).
   - State boundary gauges $G_t, G_t^{-1}$ ($t = 0..T$), per-visit permutations $P_t[0..m]$, scales $s_t[0..m], s_t^{-1}[0..m]$, intermediate quadratic products for $G_t G_t^{-1} = I_d$ (and optional $O_d$ / $B_d$ subgroup gates), 8-bit binary decomposition bits proving $8 s_{t,i} \in [1, 256] \subset \mathbb{Q}_{>0}$ for ReLU circuits, and gauge-transported neuron slices (`scaled_in`, `scaled_b_in`, `scaled_out` for MLP; `alpha`, `beta`, `scaled_w`, `scaled_b`, `scaled_u` for PKNT III).
   - **Public sparse R1CS matrices** $(M_A, M_B, M_C)$ encode: (a) invertibility $G_t G_t^{-1} = I_d$ and declared subgroup constraints, (b) odd-sign $s^2 = 1$ or ReLU 8-bit positivity constraints, (c) **tied diagonal consistency** $(P_t, s_t, G_t, G_{t+1}) = (P_{t_0}, s_{t_0}, G_{t_0}, G_{t_0+1})$ whenever $t \sim_P t_0$ (plus $G_{t+1} = G_t$ whenever $\alpha_{\text{res}} \ne 0$), (d) interface & non-hidden transport equations, and (e) bilinear neuron-slice transport gates.
2. **Stage-2 Haböck LogUp inverse polynomial** $W_2 \in \mathbb{F}_{p^2}^{N_2}$ ($N_2 = 2^{\mu_2} \ge 32$, decomposed into 2 base-field columns `[w2_c0, w2_c1]` and committed via `p3-whir` AFTER $(\eta, \beta) \in \mathbb{F}_{p^2}^2$ are sampled from the BLAKE3 Fiat–Shamir challenger):
   - For each visit $t$ and unit $i$, let $U[t m + i]$ be the $\eta$-fingerprint of `(P_t[i], transported_neuron_slice[t][i])` (or `P_t[i]` alone in `approx` mode), and $W_2[k] = (\beta - U[k])^{-1}$ on active slots ($0$ on padding).
   - **Sumchecks #1–#2 (R1CS):** outer degree-3 sumcheck over $\mathrm{eq}(\tau_1, x)(A(x)B(x) - C(x)) = 0$ followed by inner degree-2 linear-reduction sumcheck tying $(v_A, v_B, v_C)$ via verifier-computed public matrices $(M_A, M_B, M_C)$ to $W_1(r_{\text{in}})$.
   - **Sumchecks #3–#4 (LogUp inverse & wire binding):** degree-3 sumcheck proving $\sum_k E'(k)(W_2(k)(\beta - U(k)) - 1) = 0$ where $E'(k) = \mathrm{eq}(\tau_2, k) S_{\text{active}}(k)$ on $\{0,1\}^{\mu_2}$, plus degree-2 sumcheck binding $U(r_2) = \langle \mathbf{c}_U(r_2), W_1 \rangle$ to $W_1(r_U)$.
   - **Sumcheck #5 (Per-visit Haböck LogUp rational-sum multiset identity):** random batching challenge $\nu \in \mathbb{F}_{p^2}$ proves
     $$\sum_{t=0}^{T-1} \nu^t \sum_{i=0}^{m-1} W_2[t m + i] = \sum_{t=0}^{T-1} \nu^t \sum_{j=0}^{m-1} \frac{1}{\beta - f_1^{(t)}(j)} \quad \text{in } \mathbb{F}_{p^2},$$
     preventing cross-visit multiset swapping and simultaneously certifying **both** per-visit bijectivity $P_t \in S_m$ **and** exact per-unit weight matching against public $C_1$!
   - **WHIR Prescribed-Point Openings:** `pcs1.verify_at` opens $W_1$ at $[0^{\mu_1}, r_{\text{in}}, r_U]$; `pcs2.verify_at` opens $[W_{2,c_0}, W_{2,c_1}]$ at $[r_2, r_3]$.

---

## 3. Exact Three-Layer Trust Boundary

| Layer | Specific Checks Performed | Cryptographic / Proof Primitive | What Passing This Layer Does **NOT** Establish |
|---|---|---|---|
| **Layer 1 — Polynomial Commitment & Arithmetized Constraints** *(Established by `p3-whir` + LogUp + 5 Sumchecks)* | 1. Binding to $W_1$ (before $(\eta,\beta)$) and $W_2$ (after $(\eta,\beta)$) via Reed–Solomon proximity testing (`SecurityAssumption::JohnsonBound`, 100-bit security, `p3-blake3` Merkle).<br>2. Per-visit permutation bijectivity $P_t \in S_m$ + exact hidden-unit weight matching via Haböck LogUp tuple lookups.<br>3. Sign legality $s_{t,j}^2 - 1 = 0$ (odd) or 8-bit positive dyadic range membership $8 s_{t,j} \in [1, 256]$ (ReLU).<br>4. State-gauge invertibility $G_t G_t^{-1} = I_d \pmod p$ and optional $O_d$ / $B_d$ subgroup equations.<br>5. Tied diagonal consistency $(G_t, G_{t+1}, P_t, s_t) = (G_{t_0}, G_{t_0+1}, P_{t_0}, s_{t_0})$ across tied visits $t \sim_P t_0$.<br>6. Exact field-embedded parameter transport equations $\theta_2 - \mathbf{g}\cdot\theta_1 \equiv 0 \pmod p$ (exact mode).<br>7. Domain separation binding `statement_digest_blake3` and `metadata_blake3` into `SerializingChallenger64` BLAKE3 transcript. | `p3-whir` (`WhirProver`, `JohnsonBound`, `p3-blake3`, `Goldilocks` $\mathbb{F}_p \hookrightarrow \mathbb{F}_{p^2}$), Haböck LogUp, 5 multilinear sumchecks | Does **not** prove absence of modular wrap-around mod $p$; does **not** prove activation equivariance $\sigma(Dx)=D\sigma(x)$; does **not** check un-arithmetized side-car quotient-lift cocycles / Scott factor graphs (demonstrated by `neg_abelian_sign_cocycle` & `neg_nonabelian_scott_cycle`); does **not** certify Lipschitz/margin clearance; does **not** bind digests to private weights; does **not** provide zero knowledge. |
| **Layer 2 — Semantic Obligations** *(Outside the polynomial commitment; checked by the independent rational verifier & Lean proofs)* | 1. **Anti-wraparound guard:** exact integer bounds `common_denom <= 2^24`, `max_abs_scaled_int <= 2^32` ensuring $\mathbb{F}_p$ equality implies exact $\mathbb{Q}$ equality.<br>2. **Activation operator-identity contract:** $\sigma$ matches declared symmetry class.<br>3. **Side-car quotient-lift consistency:** Abelian $\mathbb{F}_2^m$ cocycle (§5.4) and Nonabelian Scott factor-graph (Lemma 5.15) consistency when present.<br>4. **Independent Lipschitz & margin clearance (approx mode):** recompute exact rational $L, \varepsilon_0, \varepsilon_{\text{step}}, \varepsilon_q$ from public circuits (never trusting prover-claimed $L$!) and verify $\Delta_t^{\text{readout}} < \gamma_t$ (else emit `UNKNOWN_MARGIN_UNRESOLVED`).<br>5. **Observer/intervention scope:** equivalence holds only on declared $(\mathcal{U}, T)$ and interventions (preserves dark fibers; does not prove accuracy or benign intent).<br>6. **Public artifact correspondence:** `circuit_1_blake3`, `circuit_2_blake3` match inspected public fixtures. | Exact `BigInt`-rational Rust reference verifier (`src/verifier.rs`) + Lean 4.35.0 formal proofs (`formal/GaugeWhir01.lean`) | Does **not** generalize beyond declared $(\mathcal{U}, T)$, does **not** certify intent or absence of unmodeled side channels. |
| **Layer 3 — Hash-Bound Metadata** *(BLAKE3 authenticated only; zero arithmetic constraint)* | 1. `fixture_id`, human description, provenance tag.<br>2. Non-claim disclosure tag. | BLAKE3 digest `metadata_blake3` absorbed into `PublicStatement` and BLAKE3 Fiat–Shamir challenger seed | **Zero semantic or algebraic force.** Tampering with metadata invalidates the transcript binding (fail-closed), but honest metadata proves nothing about circuit math. |

---

## 4. Fail-Closed Rejection Rules for the Independent Checker

The independent checker (`verify_whir_logup_independent`) **must reject** (`Verdict::Reject`) any receipt exhibiting:
1. Missing, null, unknown, or mismatched `schema_version` (`!= "gauge-whir-01/receipt/v1"` or statement `!= "gauge-whir-01/statement-contract/v1"`).
2. False ZK claim (`zero_knowledge == true` under Standard non-ZK WHIR + unmasked sumchecks).
3. `soundness_assumption != "JohnsonBound"` or `security_bits < 80`.
4. Missing or mismatched `circuit_1_blake3`, `circuit_2_blake3`, or `metadata_blake3`.
5. Truncated, corrupted, mismatched-length, or trailing garbage bytes in `proof_bytes_hex` (`bincode::serialized_size` must equal exact decoded byte length).
6. Any `p3-whir` proximity/opening error, sumcheck round mismatch, or LogUp fractional-sum discrepancy.
7. Non-bijective permutation (duplicate or out-of-range index), illegal sign/scale (e.g. negative sign for ReLU), singular state gauge ($\det G = 0$), subgroup violation, or tied-visit diagonal mismatch.
8. Field overflow / modular wrap-around ceiling exceeded (`common_denom > 2^24` or `max_abs_scaled_int > 2^32`).
9. Understated prover-claimed Lipschitz constant or defect (re-certified independently from circuit matrices).
10. Ambiguous approximate case where $\Delta_t^{\text{readout}} \ge \gamma_t$: **never** silently accepted; emits explicit `Verdict::UnknownMarginUnresolved`.
