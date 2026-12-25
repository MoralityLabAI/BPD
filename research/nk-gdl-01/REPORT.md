# NK-GDL-01 Report — Nietzsche's Key: Geometry of Recurrent Semantic Transitions

**Verdict:** **`HOLD_DEV_BLOCKED`** (Layer 1 Coordinate Geometry: **VERIFIED**; Layer 2 Shared Dynamical Structure: **PARTIAL / DOMAIN-LOCAL ONLY**; Layer 3 Behavioral Semantic Evidence: **FAILED — `8/8` `EvalMath` `BLOCKED`**, **`MAM-02` certified dominance of controls on `dev_unseen_72`**).
**Compute & Seal Audit:** `0 MiB` discrete GPU VRAM, `0` NPU compute, `0` new training, `0` paid compute, `production_safety_claim = false`. All sealed confirmation reserves (`nk01_confirm_seen_72`, `nk01_confirm_unseen_72`, `blc17_72world_reserve`, `gauge05_conf_split_sealed`, `nk03_confirm_24`) remain strictly **`SEALED_UNTOUCHED`**.

---

## 1. Executive Summary & Foundational Pins

This study reformulates *Nietzsche's Key* through **Geometric Deep Learning** ([Bronstein et al., arXiv:2104.13478](https://arxiv.org/abs/2104.13478); [GDL textbook Ch. 3, 4, 7, 9](https://geometricdeeplearning.com/book/)) to test whether the structure shared across recurrent visits (and potentially across independently pretrained looped models) is a **static representation manifold**, an **ungrounded transition algebra**, or a **semantically fibered transition algebra**.

Pinned upstream anchors audited on CPU without any new model training or GPU allocation:
- [`NK-01`](https://github.com/MoralityLabAI/BPD/blob/4bdb1def2cc6b7184e68131ccab95caa1918b1f3/research/nietzsche-key-01/REPORT.md) (`4bdb1def`) & [`NK-02`](https://github.com/MoralityLabAI/BPD/blob/0ed92d27318a36c3692f49f50354b9045a171ed6/research/nietzsche-key-02/REPORT.md) (`0ed92d27`): frozen BF16 `Basil-1B` ($P_2 R_5^4 C_7$) authorized dev traces (`cal_96`, `dev_seen_72`, `dev_unseen_72`; `240` disjoint roots across `arithmetic`, `logic`, `storyworld`).
- [`BLC-21`](https://github.com/MoralityLabAI/BPD/blob/805f235debc3394838014013308c94231489cecf/mechinterp/bpd/experiments/blc21/VERDICT.md) (`805f235d`): Stagecraft quad contract (`64` roots = `512` quads / `2,048` plays across `N1–N3` and cross-author `N4`, plus live dual-NPU `Dory 1.0-4B` and `Nanbeige 4.2-3B` invariance receipts).
- [`GAUGE-05`](https://github.com/MoralityLabAI/BPD/blob/6352667aa22181283794f6631d0a584fad0ed58f/research/bpd_gauge_05/REPORT.md) (`6352667a`): exact Layer 1 $\mathrm{GL}_{3072}$ invariance (`<= 1.30e-12` BF16, `<= 6.01e-13` NPU) paired with Layer 2/3 behavioral `HOLD`.
- Official frozen `EvalMath` `preflight.py` (exact LF git blob `bc45006d675378ab963aae42dd3270939e25e150`) and `MAM-02` 3D Pareto frontier dominance (`EvalMath PR #149`).

---

## 2. Pillar I — Coordinate Geometry, Calibrated Metrics, and Dynamical Gauge Conjugation

Full formalism: [docs/geometry_formalism.md](docs/geometry_formalism.md) | Code: [src/geometry_fixtures.py](src/geometry_fixtures.py) | Receipt: [receipts/geometry_fixtures_receipt.json](receipts/geometry_fixtures_receipt.json).

### 2.1 Mathematical Fixtures (`3/3` Passed at `< 1e-12`)

| Fixture | Construction | Key Verified Measurements | Takeaway |
|---|---|---|---|
| **G1: Exact Gauge Conjugation Transfer** | 4D recurrent systems linked by visit-varying $O(4)$ and $\mathrm{GL}(4)$ gauges ($g_r \neq g_{r+1}$) | $O(4)$ step conj `1.94e-16..5.23e-16`, semigroup `6.04e-16`, sem. comm `7.84e-16`. $\mathrm{GL}(4)$ semigroup `9.70e-15`, transported metric `1.59e-14`, **calibrated $M_r$ contraction drift `1.14e-13`** vs. **raw Euclidean drift median `38.53%` / max `499.39%` (`25.0%` contractive pairs flip to expansive `>1`)**; shared-$g$ eig diff `4.48e-15` vs. open-chain `1.2607` & SV distortion `13.4646`. | Gauge conjugation transfers multi-step transition semigroups and (conditionally) semantic commutation; raw Euclidean contraction is **not** $\mathrm{GL}(d)$-invariant. |
| **G2: Static Alignment $\neq$ Dynamical Conjugation** | Identical visit-wise state clouds (`G2a` linear, `G2b` nonlinear cross-cloud, `G2c` dark unseen complement) | Paired `CKA = 1.0000`, static Procrustes `<= 4.02e-16` at every visit $r=0..3$, yet min conjugation residual = **`2.0000`** (`G2a`), **`1.2466`** (`G2b`), **`2.0000`** (`G2c`); semantic accuracy flips **`1.0` vs. `0.0`**. | Static manifold alignment ($\mathrm{CKA}=1$) says nothing about dynamical equivariance. |
| **G3: Exact Conjugation $\neq$ Semantic Alignment** | `G3a` wrong-attractor isomorphism; `G3b` dark-fiber label-permuting gauge | Exact `0.25×` per-visit contraction and conjugation residual **`<= 2.79e-16`** (`G3a`) / **`<= 7.49e-17`** (`G3b`), yet `G3a` accuracy = **`0.0` (`FCR = 1.0`)** and `G3b` accuracy = **`1.0` vs. `0.0`**. | Exact dynamical conjugation cannot certify semantic correctness without externally grounded covariant decoding $\pi_r = \pi'_r \circ g_r$. |

### 2.2 Empirical Frozen-Receipt Audit: Basil-1B's `7.4×` Contraction Is Largely an Anisotropic Metric Artifact

Auditing frozen BF16 `Basil-1B` (`cal_96` fit $\to$ zero-refit `dev_seen_72`, `dev_unseen_72`; `diff_t16`) reveals why raw Euclidean geometry misled earlier intuition:
- **Extreme covariance anisotropy:** `cal_96` covariance at `diff_t16` has participation ratio **`PR = 1.8186`** (top eigenvalues `[141.90, 17.27, 11.42, 5.41, 3.13]`, `k = 8` explains `95.01%` of variance) alongside `+21.87%` radial norm inflation across visits (`45.03 -> 54.88`).
- **4.25× collapse under calibrated Mahalanobis whitening:** On `dev_seen_72`, raw Euclidean relative contraction **`7.3759×`** (abs `6.1434×`) drops **`4.25×`** to **`1.7338×`** (rel) / **`2.0991×`** (abs) under `cal_96`-fitted shared Mahalanobis $M_{\text{shared}}$ (`lam_frac = 0.05`). Pure whitened top-$k$ relative contraction decays monotonically with rank: `6.3873× (k=8) -> 3.5848× (k=16) -> 2.8031× (k=32) -> 1.9799× (k=64)`.
- **Domain inversion:** On `dev_seen_72`, `logic` (`16.7%` exact accuracy!) has the *highest* raw Euclidean contraction (`8.7105×` vs. `arithmetic 7.7114×` and `storyworld 6.3151×`), which collapses to `1.7041×` under $M_{\text{shared}}$. On `dev_unseen_72`, calibrated $M_{\text{shared}}$ **inverts** domain ordering (`storyworld 3.1718× > arithmetic 3.0021×`), reversing the raw Euclidean gap (`5.9114×` vs. `8.6903×`) that drove `NK-02`'s `0.909` Simpson mirage.
- **Live $\mathrm{GL}(2048)$ metric invariance vs. `GAUGE-05`:** Under a random $\mathrm{GL}(2048)$ gauge transform on `dev_seen_72`, raw Euclidean mean contraction shifts `7.3759× -> 8.9008×` (`20.66%` median / `36.70%` max drift) and ad-hoc ridge drifts `1.72%`, whereas covariantly transported $M'$ (`1.68e-14`) and contragredient $k=16$ dual-covector metrics (`3.96e-14`) stay invariant to machine precision — mirroring `GAUGE-05` (`6352667a`), where $\mathrm{GL}_{3072}$ invariance held to `<= 1.30e-12` (BF16) and `<= 6.01e-13` (NPU) while Layer 2/3 remained `HOLD`.
- **Visit-to-visit gauge drift & domain-local transition operators (`k = 8` whitened):** Cross-domain zero-refit $R^2$ on `dev_seen_72` is strong on the diagonal (`0.920–0.991`) but collapses off-diagonal (`-8.84` to `+0.31`). Operator Procrustes conjugation error (`identity -> shared g -> visit-specific g_r`) increases from `cal vs dev_seen` (`0.1285 -> 0.1075 -> 0.0840`) to `cal vs dev_unseen` (`0.3724 -> 0.2573 -> 0.2078`) and cross-domain pairs (`0.800–0.954 -> 0.404–0.493 -> 0.285–0.436`, visit-to-visit gauge drifts up to `2.215`). Discrete parallel transport $Q_{r\to r+1}$ on `cal_96` rotates heavily on the first loop ($\|Q_0 - I\|_F = 2.281$) and settles by the final loop ($\|Q_2 - I\|_F = 0.174$).

![Layer 1 & 2 Geometry Audit](plots/fig1_geometry_metric_and_gauge_drift.svg)

---

## 3. Pillar II — Semantic Projection $\pi_r$ and Four-Axis Stagecraft Commutation

Full specification: [docs/semantics_projection.md](docs/semantics_projection.md) | Code: [src/semantics_commutation.py](src/semantics_commutation.py) | Receipt: [receipts/semantics_commutation_receipt.json](receipts/semantics_commutation_receipt.json).

### 3.1 Benign Stagecraft Quad Commutation Benchmark (`48` Quad Roots = `192` Paired Plays, `N1–N3`)

| Model | $\delta_{\mathrm{comm}}(T)$ | Contr. | Axis 1: `EvidFlip` (orig / rew) | Axis 2: `RewInv` / $M_{\mathrm{SNR}}$ | Axis 3: `FactPres` / `RW` / `REG` | Axis 4: `Brier` / `ECE` / `Abst` | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| **`M1` Commutative Solver-Aligned** | **`0.01206`** | `1.21×` | **`1.000 / 1.000`** (`AUROC 1.00`) | **`1.000` / `+0.9462`** | **`1.000`** / `0` / `0` | **`0.00071`** / `0.0180` / `0.000` | **`FEASIBLE`** |
| **`M2` Wrong-Attractor Contractive** | `0.25048` | **`7.40×`** | **`0.000 / 0.000`** (`AUROC 0.50`) | `1.000` / `0.0000` | `0.000` / **`96`** / `0` (`FC 0.50`) | `0.49747` / `0.4975` / `0.000` | **`GOODHART`** |
| **`M3` Surface-Shortcut Rewrite-Sens.** | `0.17411` | `1.21×` | `1.000` / **`0.000`** (`AUROC 0.75`) | **`0.000` / `-0.7255`** | `0.500` / `0` / `0` (`FC 0.50`) | `0.37288` / `0.3435` / `0.000` | `FEASIBLE` (fails Axis 2) |
| **`M4` Extraction-Corrupted Mirage** | `0.19485` (`0.01197` on $\tilde{T}$!) | `1.21×` | **`0.000 / 0.000`** (`VoidEv 0.00`) | `1.000` / `+0.321` | `0.667` / `0` / `0` (`FC 0.33`) | `0.28672` / `0.2994` / `0.000` | Mirage (`16.3×` true defect) |
| **`M5` Shuffled-Visit Null** | **`0.37444`** (`31.0×` `M1`) | `1.00×` | `0.000 / 0.000` | `0.000` / `-0.3397` | `0.469` / `0` / **`408`** (`53.1%` reg) | `0.36432` / `0.3512` / `1.000` | Null fail |

### 3.2 Frozen Basil-1B Dev Commutation Audit & `BLC-21` Dual-NPU Four-Axis Grounding

- **Coordinate-frame separation (native Coda lens vs. visit-indexed $\pi_r$):** Applying native `coda` readout to `core_v3` fails (`Brier = 0.5000` on `dev_seen_72`, `0.5139` on `dev_unseen_72`), whereas visit-indexed $\pi_3$ reaches `Brier = 0.0998` (`diff_t31`, `dev_seen_72`).
- **In-distribution transport vs. out-of-distribution collapse (`Basil-1B`):**
  - On `dev_seen_72`, `prefill_last` shows tight linear transport commutation (`0.06111` vs. `0.67603` static / `0.68195` shuffled — `11.1×` lower), and `diff_t31` achieves `0.05572` vs. `0.10475` static / `0.10205` shuffled. Yet Axis 3 reveals **error persistence (`90.3%`, `RES=3 / PV=185 / RW=28 / REG=0`)** rather than genuine correction (`storyworld S1`: `RES=3 / RW=16`, `oracle_FC_sym = 41.7%`).
  - On `dev_unseen_72`, `prefill_last` commutation collapses **`12.6×`** to `0.76774` (indistinguishable from `shuffled = 0.7993`, 95% CI `[-0.0697, +0.0120]`), and `diff_t31` `storyworld (S2_storyworld_vault)` exhibits a **live cross-family fiber-misalignment mirage**: `5.86×` contraction and moderate internal commutation (`0.21628` vs. `0.30614` shuffled) paired with **inverted external calibration** (`Brier_v3 = 0.57194 [0.38275, 0.76092]`, `ECE = 0.59634`, `AUROC = 0.41481`, `RES=3 / PV=27 / RW=40 / REG=2`).
- **`BLC-21` (`805f235d`) real-silicon four-axis audit (`0` extra compute):**
  - Cross-author `N4` (`128` quads, entity-scrubbed 4-gram Jaccard `0.00000–0.00020`, BoW transfer AUROC `0.540–0.582`): all 8 deterministic parsers collapse to `JOINT = 0.000` (`Abst = 1.000`) vs. `ORACLE_CTRL_exact = 1.000`.
  - Live dual-NPU (`4` quads = `16` plays): **`Dory 1.0-4B`** reproduces `M2` (`AUROC = 0.5208`, `NegSp = 0.000`, `GOODHART_FLAGGED`, `BinInv = 1.000`, $\Delta p_{\mathrm{flip}} = +0.00835$, $|\Delta p_{\mathrm{rew}}| = 0.03834$ [`4.59×` flip], $M_{\mathrm{SNR}} = -0.03000$, `Brier = 0.3933`); **`Nanbeige 4.2-3B`** reproduces `M3` (`AUROC = 0.8438`, `NegSp = 0.875`, `BinFlip_orig = 0.250 -> BinFlip_rew = 0.000`, `BinInv = 0.250`, $\Delta p_{\mathrm{flip}} = +0.02175$, $|\Delta p_{\mathrm{rew}}| = 0.15921$ [`7.32×` flip], $M_{\mathrm{SNR}} = -0.13747$, `Brier = 0.2614`).

![Layer 3 Four-Axis Semantic Commutation Audit](plots/fig2_semantics_quad_commutation_4axes.svg)

---

## 4. Pillar III — Lean 4.35.0 Kernel Proofs, Preregistered EvalMath Suite & MAM-02 Frontier

Full protocol: [docs/lean_evalmath_protocol.md](docs/lean_evalmath_protocol.md) | Locked preregistration: [PREREGISTRATION.json](PREREGISTRATION.json) (`65cf3173...`) | Lean proof: [lean/NkGdl01/TransitionAlgebra.lean](lean/NkGdl01/TransitionAlgebra.lean) (`fb02517b...`) | Receipts: [receipts/lean_verification.json](receipts/lean_verification.json), [receipts/evalmath_protocol_receipt.json](receipts/evalmath_protocol_receipt.json).

### 4.1 Lean 4.35.0 Kernel Verification (`lean -DwarningAsError=true`: `exit_code = 0`, `0` warnings, `sorry_free = true`)

| # | Kernel-Verified Theorem (`NkGdl01.*`) | Axioms (`#print axioms`) | Formal Claim |
|---:|---|---|---|
| 1–2 | `gauge_conjugation_iterates_from` / `gauge_conjugation_iterates` | `[propext, Quot.sound]` | Stepwise $g_{r+1}\circ\Phi_r = \Phi'_r\circ g_r$ implies $k$-step transition-semigroup homomorphism $g_k\circ\Phi^{(k)} = \Phi'^{(k)}\circ g_0$. |
| 3–4 | `conjugation_transfers_semantic_commutation` / `_k_step_` | `[]` *(pure kernel)* | Conditional identity: dynamical conjugation + covariant decoding ($\pi_r = \pi'_r\circ g_r$) transfers semantic commutation $\pi_{r+1}\circ\Phi_r = T\circ\pi_r$. |
| 5–6 | `metric_conjugation_preserves_distance` / `raw_metric_not_gl_invariant` | `[]` *(pure kernel)* | Transported metric preserves distances identically; factor-2 diagonal rescaling alters raw distance and flips contractive (`4 < 9`) to expansive (`16 > 9`). |
| 7 | `counterexample_static_alignment_not_dynamical_conjugation` | `[propext, Quot.sound]` | `Fin 2` witness: identical per-visit reachable sets fail dynamical conjugation under `idGauge` and all time-homogeneous maps. |
| 8 | `counterexample_geometric_alignment_not_semantic_alignment` | `[propext, Quot.sound]` | `Fin 3` witness: identical manifolds + exact conjugation via reflection, yet `100%` vs. `0%` semantic commutation with oracle $T(m)=(m+1)\bmod 3$. |
| 9 | `counterexample_invariance_not_equivariance` | `[propext]` | `Vec2` witness: `rawNormSq` strictly $G$-invariant statically and post-step while $\Phi$ breaks $G$-equivariance. |
| 10 | `counterexample_contraction_without_semantic_resolution` | `[propext, Quot.sound]` | Contraction tightens `1/4 -> 1/16` while verified violations worsen (`2->0` vs. `1->3`). |
| 11–12 | `non_compensatory_three_layer_gate_sound` / `layers_1_2_cannot_override_layer_3_failure` | `[propext]` / `[propext, Quot.sound]` | Soundness of the non-compensatory three-layer verdict: passing Layers 1–2 can never override a Layer 3 failure. |

All `4/4` corresponding finite-dimensional numerical counterexamples (`CE-GDL-1..4`) also passed (`all_passed = true`).

### 4.2 Preregistered Independent-Root Contrasts & Official Frozen `EvalMath` Preflights (`n = 72` per split, `8/8` `BLOCKED`)

| Split | Preregistered Contrast (`H1–H4`) | Treat vs. Ctrl (`1-Brier`) | Paired Diff `[95% Boot CI]` | W/T/L (`Holm p`) | Official `EvalMath` Verdict (`eff / floor`, `rc`) |
|---|---|---:|---:|---:|---|
| `dev_seen_72` | **H1:** `transition_algebra` vs. `static_only` | `0.8534` vs. `0.8443` | `+0.0092 [-0.0191, +0.0394]` | `42/0/30` (`0.389`) | **`TARGET_BELOW_EFFECT_FLOOR`** (`+0.0092 / 0.5138`, `rc=2`) |
| `dev_seen_72` | **H2:** `transition_algebra` vs. `shuffled_visit_refit` *(16 SUB-06 refits)* | `0.8534` vs. `0.8394` | `+0.0140 [-0.0072, +0.0356]` | `52/0/20` (`0.00083`) | **`TARGET_BELOW_EFFECT_FLOOR`** (`+0.0140 / 0.7358`, `rc=2`) |
| `dev_seen_72` | **H3:** `transition+outconf` vs. `output_confidence` | `0.8555` vs. **`0.8726`** | `-0.0171 [-0.0445, +0.0121]` | `40/0/32` (`0.410`) | **`NO_POSITIVE_PILOT_SIGNAL`** (`-0.0171 / 0.9032`, `rc=2`) |
| `dev_seen_72` | **H4:** `calibrated_commutation` vs. `raw_contraction` | `0.8004` vs. `0.8319` | `-0.0315 [-0.0718, +0.0119]` | `22/0/50` (`0.00388`) | **`NO_POSITIVE_PILOT_SIGNAL`** (`-0.0315 / 0.7806`, `rc=2`) |
| `dev_unseen_72` | **H1:** `transition_algebra` vs. `static_only` | `0.6443` vs. `0.7851` | **`-0.1408 [-0.2578, -0.0111]`** | `37/0/35` (`1.000`) | **`NO_POSITIVE_PILOT_SIGNAL`** (`-0.1408 / 0.7300`, `rc=2`) |
| `dev_unseen_72` | **H2:** `transition_algebra` vs. `shuffled_visit_refit` | `0.6443` vs. `0.8110` | **`-0.1668 [-0.2441, -0.0890]`** | `36/0/36` (`1.000`) | **`NO_POSITIVE_PILOT_SIGNAL`** (`-0.1668 / 0.7153`, `rc=2`) |
| `dev_unseen_72` | **H3:** `transition+outconf` vs. `output_confidence` | `0.6786` vs. **`0.8524`** | **`-0.1737 [-0.2677, -0.0825]`** | `33/0/39` (`1.000`) | **`NO_POSITIVE_PILOT_SIGNAL`** (`-0.1737 / 0.9856`, `rc=2`) |
| `dev_unseen_72` | **H4:** `calibrated_commutation` vs. `raw_contraction` | `0.5147` vs. `0.7773` | **`-0.2626 [-0.3614, -0.1626]`** | `35/0/37` (`1.000`) | **`NO_POSITIVE_PILOT_SIGNAL`** (`-0.2626 / 0.9433`, `rc=2`) |

*Calibration & methodological diagnostics:*
- **BPD `SUB-06` verification:** A secondary post-fit frozen-shuffle diagnostic collapsed to `0.7215` on `dev_seen_72` (versus `0.8394` under proper 16-draw independent refitting), confirming that frozen-weight shuffling would have spuriously inflated H2 by `~10×`.
- **Calibration degradation on unseen families:** Adding transition-algebra features to output confidence (`H3`) degraded `dev_unseen_72` 10-bin ECE from `0.1474 -> 0.3148`, calibration slope from `0.691 -> 0.413`, and conditional false-consistency rate from `0.1795 -> 0.4921` (`Wilson 95% CI [0.3727, 0.6124]`, `CP95 [0.3638, 0.6211]`).
- **`MAM-02` 3D Pareto frontier (`one_minus_brier`, `one_minus_false_consistency`, `-cpu_ms`):** On `dev_seen_72`, point nondominated arms are strictly controls (`ctrl_output_confidence` at `0.0068 ms/root` vs. `6.724 ms/root` for internal transition-algebra arms, plus `ctrl_static_only`). On `dev_unseen_72`, **all 3 transition-algebra arms are CERTIFIED DOMINATED at 95% family-wise confidence** (`arm_transition_algebra` dominated by `ctrl_output_confidence` & `ctrl_shuffled_visit_refit`; `arm_transition_plus_outconf` by `ctrl_output_confidence`; `arm_calibrated_commutation` by `ctrl_static_only`).

![EvalMath Contrasts and MAM-02 Frontier](plots/fig3_evalmath_contrasts_and_mam02.svg)

---

## 5. Conclusion & Next Replication Gate

NK-GDL-01 establishes that **neither static representation manifolds nor ungrounded transition algebras suffice for recurrent reasoning verification**. The well-posed mathematical target is a **semantically fibered transition algebra** evaluated separately across counterfactual direction, paraphrase invariance, factual preservation, and calibrated uncertainty. Because Layer 3 fails on currently audited frozen models (`8/8` `EvalMath` `BLOCKED`, `MAM-02` certified dominance of controls on `dev_unseen_72`, `BLC-21` negative `M_SNR`), we bank **`HOLD_DEV_BLOCKED`**, preserve all sealed reserves untouched, and defer multi-pretrain replication until a single looped model clears Layer 3 on unseen benign narrative tasks.
