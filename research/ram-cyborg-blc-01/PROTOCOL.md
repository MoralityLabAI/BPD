# RAM-CYBORG-BLC-01 Protocol: Unified Support-Mismatch Repair, Calibrated 24D Cyborg Splicing, and Gold-Free Conditional Invocation

**Status:** Frozen pre-readout preregistration (committed strictly prior to evaluating ANY development root `[101..112]`).  
**Evidence tier:** `exposed_development_unified_pilot` (`heldout_sealed = false`, `confirmation_authorized = false`). Zero sealed confirmation cohorts are opened, touched, or claimed (`BPD-CYBORG-04` `[501..756]`, `BPD-CYBORG-SCALE-CONF-01` `[3101..3264]`, `BLC-17` 72-world reserve, `NC09`, `AMM03..11`, `ARG-03-N` all untouched).  
**Stacked Base:** `origin/research/bpd-cyborg-04-confirmation` (`04ec618e15ba1bd34c34b2163f38f6f48110ba43`), zero edits outside `research/ram-cyborg-blc-01/`.  
**Companion Cross-Reference:** [`CROSS_REFERENCE.md`](CROSS_REFERENCE.md) (`22/22` git commit & blob references programmatically verified in [`results/cross_reference_audit.json`](results/cross_reference_audit.json)).

---

## 1. Unified Scientific Question

Synthesizing the five structural isomorphisms identified in [`CROSS_REFERENCE.md`](CROSS_REFERENCE.md) across `RAM-BPD-01..04`, `BPD-CYBORG-01..04 / SCALE`, and `BLC-01..24 / CENTIPEDE`:

> Under off-prototype persistent-state noise (directly generalizing `RAM-BPD-03/04`'s support-mismatch stress test onto real frozen 3-visit `LVMI-02` exact-integer TRMs), does hard discrete projection through the frozen `#428` 4-state FSM paired with `#431`'s unlabeled per-visit 24D I/O interface (`0%` complement flow) repair joint 4-continuation behavior at **both** Visit 2 and Visit 3 strictly above unmodified noisy inference, pooled shared prototypes, continuous learned `tiny_mlp_h16`, non-isomorphic wrong-rule FSMs, and exact-$L_2^2$-matched shams — and can a strictly gold-free `BLC-15`-style manifold violation gate ($V_{\text{exc}}$) preserve clean accuracy at $\sigma = 0$, protect structural-boundary comparators (`untied`, `task_only`), track repair gain across noise levels, and honestly characterize both the high-noise Voronoi **false-consistency** cliff ($\Delta_{\text{FC}}$) and the `BLC-15` Theorem 4 **cold ($Q=1$) vs amortized ($Q=1000$) CPU break-even** ($Q^*$)?

---

## 2. Frozen Splits, Inputs & Zero-Leakage Contracts

1. **Fit / Threshold Calibration Split (already frozen prior to this commit):**
   - Strictly original `LVMI-02` `transport_fit/tied/seed_{10..17}` (`n = 8`).
   - Frozen `#428` tied FSM bundle: `research/bpd-cyborg-01/results/fitted_artifacts/tied_artifacts.json` (SHA-256 `448175396891866861938b526a6c58aad7571c75bb7931dad7c58bee50aec04b`; inner `bounded_fsm.artifact_sha256` = `b6b39ae062d851b2166162658f1844dc549071594b7452b77ae22532a91f6535`, `48` transition-rule ints + `8` Visit-1 2D centroids) and frozen `#428` `tiny_mlp_h16_24d` continuous control (`520` ints).
   - Frozen `#431` per-root 24D I/O calibrator: `research/bpd-cyborg-03/interface_24d.py` (SHA-256 `20f7cd8d5eed841a6e6d03240791a67ca4dc65e436476bc93dc1dc5f6625a46a`), strictly unmodified.
   - Gold-free excess off-manifold violation score: for an incoming 24D persistent vector $h \in \mathbb{Z}^{24}$, root unlabeled calibration prototypes $\{P_q\}_{q=0}^3$ (from `CAL_PREFIXES_16`, `TRANSPORT_FIT_OPS` only, zero `DEV_OPS`, zero oracle labels, zero readout-head queries), mean pairwise prototype separation $s_{\text{proto}}$, and maximum calibration distance $d_{\text{cal,max}}$ on the same 16 calibration trajectories:
     $$V_{\text{exc}}(h) = \frac{\max\bigl(0,\; \min_{q \in \{0..3\}} \|h - P_q\|_2 - d_{\text{cal,max}}\bigr)}{s_{\text{proto}}}.$$
   - Exact thresholds frozen strictly on `transport_fit [10..17]` (`results/fit_gate_calibration.json`, 95th percentile of `256` clean fit states per visit):
     - **`tau_v2 = 0.592952`**
     - **`tau_v3 = 0.462625`**
2. **Development Evaluation Cohorts (Full ITT, `0` Roots Dropped, `0` New Training):**
   - **Primary cohort:** ALL `n = 12` exposed `LVMI-02` `development/tied/v1_causal_iit/seed_{101..112}` roots.
   - **Negative structural-boundary comparators (scored under the exact same frozen protocol):**
     - `n = 12` `development/untied/v1_causal_iit/seed_{101..112}` (untied visits; uses frozen `#428` `untied_artifacts.json` for `shared_fsm`/`tiny_mlp_h16` and `#428` tied/untied rules as recorded).
     - `n = 12` `development/tied/task_only/seed_{101..112}` (no `v1_causal_iit` invariance training).
   - Total: `36` saved exact-integer 3-visit TRMs (`seeds [101..112]`), zero dropped.

---

## 3. Frozen Noise Stress Grid & Replacement Arms (`0%` Complement Flow)

- **Off-prototype support-mismatch noise grid:** `NOISE_SIGMAS = (0, 8, 16, 24, 32, 48, 64)` in exact integer `SCALE = 64` units (`0.000` to `1.000` unscaled).
- **Deterministic paired noise stream:** For each `(seed, visit_idx, sigma, prefix_idx)`, draw 24 independent Gaussian perturbations $\mathcal{N}(0, \sigma^2)$ rounded half-away-from-zero with `random.Random(20261230 + seed * 10000 + visit_idx * 1000 + sigma * 10 + prefix_idx)` and add to all 24 persistent coordinates (`Token 0`, `Token 1`, `Token 3`) of the pre-visit state (`H^(1)` for Visit 2; clean native `H^(2)` for Visit 3). Every arm at `(seed, visit_idx, sigma, prefix_idx)` receives the exact same noisy integer input tensor.
- **Primary pre-specified repair stress point:** **`sigma = 32`** (for `H1–H6` Holm-Bonferroni sign tests and pinned `EvalMath` preflight). Complete curves across all 7 noise levels `{0, 8, 16, 24, 32, 48, 64}` are reported unconditionally.
- **Replacement arms (100% native block bypass / `0%` complement flow at the replaced visit):**
  1. `intact_noisy`: unmodified frozen native block on noisy pre-visit state.
  2. `cyborg_shared_fsm`: frozen `#428` pooled-prototype 4-state FSM (`152` ints, no per-root calibration).
  3. `cyborg_cal_24d_io_2d_enc` (Visit 2 only): `#431` `Calibrated24DIOFSM` using 2D Visit-1 centroids + calibrated 24D `P_v2`.
  4. `cyborg_cal_24d_io`: calibrated 24D Voronoi encoder (`P_v1` at V2, `P_v2` at V3 — calibrated from the exact same `N_cal = 16` unlabeled `TRANSPORT_FIT_OPS` prefixes with zero extra native block calls) + frozen `48`-rule transition table + calibrated 24D output prototypes (`P_v2` at V2, `P_v3` at V3).
  5. `vc_gated_cyborg`: invokes `cyborg_cal_24d_io` iff gold-free $V_{\text{exc}}(h_{\text{pre}}) \ge \tau_v$, else runs native block unchanged.
  6. `tiny_mlp_h16`: frozen `#428` exact-integer 2-layer ReLU MLP (`6 -> 16 -> 24`, continuous learned control).
  7. `wrong_rules_swap_ops_cal`: non-isomorphic wrong-rule FSM (`swap_ops`) with identical `N_cal = 16` per-root 24D calibration.
  8. `wrong_rules_row_shift_cal`: non-isomorphic wrong-rule FSM (`row_shift`) with identical `N_cal = 16` per-root 24D calibration.
  9. `matched_dose_shams` (`4×` exact integer $L_2^2$-preserving coordinate derangements of `cyborg_cal_24d_io`'s `delta24 = out24 - h_pre_noisy`, verifying `l2_sq(sham_delta) == l2_sq(delta24)` on `100%` of evaluations).

---

## 4. Frozen Metrics, Statistical Family & Gates (`G1–G6`)

- **Independent statistical unit:** `1` independently trained LVMI-02 model root (`n = 12` primary `tied/v1_causal_iit` roots). Prefixes (`32`) and continuations (`6`) within a root never increase `n`.
- **Primary behavioral score:** Joint exact correctness across all 4 registered reversible continuations (`rev_sim` on `{ID, INC, DEC, ADD2}` across all 32 `PRIMARY_PREFIXES_32`), alongside `rst_sim` (`{RST0, RST2}`), `wrong -> right` exact recovery, `clean -> wrong` corruption, pre-state radius & displacement $L_2$, **geometric false consistency** ($\Delta_{\text{FC}}^{\text{splice}} = 1 - \text{rev\_sim}(\text{cal\_fsm})$ at $V_{\text{man}}(\text{post}) = 0$, plus Voronoi state-misclassification rate), `BLC-15` Theorem 1 repair/unrepaired decomposition identity, across-noise Spearman $\rho(V_{\text{exc}}, \text{repair\_gain})$, and uncached exact-integer CPU E2E latency (`Q = 1` cold vs `Q = 32, 100, 1000` amortized + exact break-even $Q^*$).
- **Primary 6-test Holm-Bonferroni family (`H1–H6`, one-sided exact root sign tests on `n = 12` primary tied roots at `sigma = 32`):**
  - `H1`: V2 `cyborg_cal_24d_io > intact_noisy`
  - `H2`: V3 `cyborg_cal_24d_io > intact_noisy`
  - `H3`: V2 `cyborg_cal_24d_io > tiny_mlp_h16`
  - `H4`: V3 `cyborg_cal_24d_io > tiny_mlp_h16`
  - `H5`: V2 `cyborg_cal_24d_io > max(wrong_rules_cal, max_sham)`
  - `H6`: V3 `cyborg_cal_24d_io > max(wrong_rules_cal, max_sham)`
- **Frozen Gates (`G1–G6`):**
  - **G1 (`RAM-03/04` Repair at Both Visits):** At `sigma = 32`, `cyborg_cal_24d_io - intact_noisy >= +40.0 pp` (Holm `p < 0.05`) AND `rst_sim >= 90.0%` at both Visit 2 and Visit 3.
  - **G2 (Discrete vs Continuous Control):** At `sigma = 32`, `cyborg_cal_24d_io - tiny_mlp_h16 >= +25.0 pp` (Holm `p < 0.05`) at both Visit 2 and Visit 3.
  - **G3 (Algorithmic Necessity & Exact-Dose Sham Dominance):** At `sigma = 32`, `cyborg_cal_24d_io` beats both `max_wrong_rules_cal` and `max_matched_sham` by `>= +40.0 pp` (Holm `p < 0.05`) at both visits, with `100%` exact integer $L_2^2$ dose conservation.
  - **G4 (`BLC-15` Gold-Free Conditional Gate & Clean Safety):** At `sigma = 0`, `vc_gated_cyborg` has clean-to-wrong loss `<= 5.0%` and invocation rate `<= 15.0%` at both visits; at `sigma = 32`, `vc_gated_cyborg - intact_noisy >= +35.0 pp` (V2) and `>= +25.0 pp` (V3); mean per-root across-noise Spearman $\rho(V_{\text{exc}}, \text{repair\_gain}) \ge +0.60$ at both visits.
  - **G5 (`BLC-15` Thm 4 Cold-vs-Amortized CPU Break-Even):** Uncached exact-integer CPU benchmark shows cold `Q = 1` overhead (`speedup < 1.0×`) AND amortized `Q = 1,000` speedup `>= 1.15×` at both Visit 2 and Visit 3, reporting exact $Q^*$.
  - **G6 (Pinned `EvalMath@64108859 --report --strict` Integrity):** Exact planner SHA-256 `9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602`, truthful flags (`pilot_from_development_only = true`, `heldout_sealed = false`), preserving exact raw exit code (`2`) and v2 schema (`verdict`, `next_action`, `pilot_observation`, `statistical_gate`, `confirmation_authorized = false`).

---

## 5. Compute & Integrity Rules

- **CPU-only exact integer arithmetic** (`0 MiB` GPU VRAM, `0` external downloads, `0` paid compute).
- **Zero post-readout retuning:** Any failed gate or negative boundary finding (including sub-nuisance noise blind spots at $\sigma = 8, 16$, Voronoi false consistency at $\sigma = 48, 64$, `untied`/`task_only` boundary comparators, and cold `Q = 1` calibration overhead) will be reported verbatim in `RESULTS.md`.
