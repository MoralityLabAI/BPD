# NK-GDL-02 Verdict — Perspectival Transition Atlas

**Overall Verdict:** **`HOLD_DEV_BLOCKED`**  
**Confirmation Authorization:** **`false` (all 5 sealed reserves remain `SEALED_UNTOUCHED`)**  
**Production Safety Claim:** **`false`**  
**Compute Envelope:** **`0.0 MiB` discrete GPU VRAM · `0` training / fine-tuning / steering · `0` paid compute** (Suite 1 collected read-only on local AMD Ryzen AI XDNA2 NPU `aie2p` via Dexy's NPU Runners; Suite 2 and all statistical/Lean analyses executed CPU-only).  
**Primary Verdict Receipt:** [`receipts/nk_gdl_02_verdict.json`](receipts/nk_gdl_02_verdict.json)

---

## 1. Non-Compensatory Gate Scorecard (`G0–G4`)

| Gate | Requirement | Status | Primary Evidence |
| :--- | :--- | :---: | :--- |
| **`G0` Custody, Seal & Formal Lock** | Lean 4.35.0 compiles `sorry`-free with `0` warnings **before** any model runs; `PREREGISTRATION.json` locked; Q1 determinism `0.00`; `0 MiB` GPU VRAM; `0` sealed reserve overlap; `CE-GDL2-1..5` + `128`-case gate audit pass. | **PASS** | [`receipts/lean_verification.json`](receipts/lean_verification.json), [`receipts/lattice_counterexamples_receipt.json`](receipts/lattice_counterexamples_receipt.json), [`receipts/suite1_npu_collection_custody.json`](receipts/suite1_npu_collection_custody.json) |
| **`G1` Partial Chart Support & Calibration** | Calibrated partial projections $\pi_{m,r} : V_{m,r} \to \mathrm{Option}\,S_o$ establish in-domain support on `cal` and abstain honestly under out-of-distribution shift without forced total completion. | **PASS** | `Suite 1 N4`: `98.4%–100%` abstention (`4/4` `ABSTAIN_UNSUPPORTED`); `Suite 2 unseen`: `82/88` (`93.2%`) `ABSTAIN_UNSUPPORTED` |
| **`G2` Lattice & Dynamical Structure** | Cross-level agreement (local k-NN, global RDM, calibrated metric, counterfactual/visit transition dynamics) transfers reliably across held-out domains/authors. | **FAIL** | `Suite 1`: `CKA` climbs `0.243 → 0.389` while counterfactual flip cosine turns negative (`+0.153 → -0.069`), collapsing on `N4` (`CKA 0.031–0.165`); `Suite 2`: `14/88` seen → `1/88` unseen `RELIABLE_SHARED` |
| **`G3` External Truth & Common-Error Discrimination** | Similarity + partial commutation beats cheap controls on held-out families **and** separates common successes (`Both-Correct`) from common errors (`Both-Wrong`). | **FAIL** | `Suite 1`: opposite-pole Goodhart collapse (`0.000` `EvidFlip` both models), flat `2×2` similarity (`0.487` vs `0.477`); `Suite 2`: `Both-Wrong > Both-Correct` (`0.605 > 0.515` seen; `0.485 > 0.442` unseen); `H1 = -0.1552` unseen |
| **`G4` `EvalMath` & `MAM-02` Gate** | Official frozen `EvalMath preflight.py --strict --report` (`bc45006d...`) returns `READY` (`rc=0`) and `MAM-02` certifies similarity + commutation on the 3D frontier over output confidence. | **FAIL** | **`0/20` `EvalMath` `READY` (`20/20` `BLOCKED`, `rc=2`)**; on `Suite 1 dev_unseen_16_quads`, **`ctrl_output_confidence` is the sole `MAM-02` certified global frontier arm** (`0.011 ms/root` vs `19.64 ms/root`) |

---

## 2. Four-Valued Perspectival Transition Atlas Summary (`184` Audited Dev Cells)

Each local chart cell `(architecture/pair, domain, visit)` is classified into exactly one of four non-compensatory states verified by Lean Theorems 9–10 (`NkGdl02.perspectival_atlas_cell_verdict_sound`, `NkGdl02.similarity_cannot_override_external_truth_or_abstention`):

| Audit Scope | Total Cells | `RELIABLE_SHARED` | `COMMON_ERROR_MIRAGE` | `CHART_DISAGREE` | `ABSTAIN_UNSUPPORTED` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Suite 1 (`Dory 1.0-4B` vs `Huginn-0125`, `BLC-21` `N1–N3` seen, `v0–v3`)** | 4 | **0** | **4** | 0 | 0 |
| **Suite 1 (`Dory 1.0-4B` vs `Huginn-0125`, `BLC-21` `N4` unseen prose, `v0–v3`)** | 4 | **0** | 0 | 0 | **4** |
| **Suite 2 (`Basil-1B` BF16, `dev_seen_72`, 5 cell families)** | 88 | **14** | **10** | **9** | **55** |
| **Suite 2 (`Basil-1B` BF16, `dev_unseen_72`, 5 cell families)** | 88 | **1** | **5** | 0 | **82** |
| **Combined Perspectival Atlas (`3` frozen looped architectures)** | **184** | **15 (8.2%)** | **19 (10.3%)** | **9 (4.9%)** | **141 (76.6%)** |

Key diagnostic findings:
1. **Rising CKA Masks Opposite-Pole Goodhart Collapse (`Suite 1 N1–N3`):** Across recurrent visits `v0 → v3`, `Dory 1.0-4B` vs `Huginn-0125` calibrated linear CKA climbs monotonically (`0.2433 → 0.3275 → 0.3801 → 0.3887`) with `95.5%–100%` partial-chart agreement on `51.6%–82.8%` joint coverage. Yet counterfactual flip-vector cosine degrades to **`-0.0686`**, `EvidFlip` is **`0.000`** for both models (`Dory` collapsed to always-YES, `NegSp = 0.0104`; `Huginn` collapsed to always-NO, `PosRec = 0.0000`), and every visit classifies as **`COMMON_ERROR_MIRAGE`**.
2. **Partial Abstention Prevents Fabricated Alignment (`Suite 1 N4` & `Suite 2 Unseen`):** Under held-out cross-author prose (`N4`) and unseen Basil task families, partial projections honestly emit **`ABSTAIN_UNSUPPORTED`** (`4/4` on Suite 1 unseen; `82/88` = `93.2%` on Suite 2 unseen, including `48/48` cross-domain cells and `16/16` cross-clock cells), driving unconditional false consistency to **`0.000`** rather than forcing total-map errors (`CE-GDL2-5`: `54.2%` OOD error under forced completion).
3. **Common Errors Match or Exceed Common Successes in Similarity:** On `Suite 1 dev_seen`, per-root composite similarity is flat across `Both-Correct` (`0.4868`), `Both-Wrong` (`0.4766`), `M1-Only` (`0.4840`), and `M2-Only` (`0.4833`). On `Suite 2` (`Basil-1B` v3 cross-clock audit), **`Both-Wrong` similarity exceeds `Both-Correct` similarity** on both seen (`0.6051` vs `0.5145`, `gap = -0.0906`, `p_2sided = 0.0020`) and unseen (`0.4853` vs `0.4421`, `gap = -0.0433`, `p_2sided = 0.0260`) splits.
4. **Cheap Output Confidence Dominates Unseen Splits:** On `Suite 1 dev_unseen_16_quads`, `ctrl_output_confidence` (`1 - Brier = 0.9632`, `0.011 ms/root`) is the **sole `MAM-02` certified global frontier arm**, certifying domination over `arm_atlas_sim_comm` (`0.9614`, `19.64 ms/root`), `arm_atlas_plus_outconf`, `ctrl_static_only`, and `ctrl_shuffled_visit_refit`. On `Suite 2 dev_unseen_72`, `ctrl_output_confidence` beats `arm_atlas_sim_comm` by **`+0.1552`** in `1 - Brier` (`0.7375` at `0.93 ms` vs `0.5823` at `15.40 ms`; `H1 = -0.1552 [-0.2690, -0.0290]`).

---

## 3. Formal Foundation & Sealed Reserve Custody

- **Lean 4.35.0 Formalization (compiled before model runs):** [`lean/NkGdl02/PerspectivalAtlas.lean`](lean/NkGdl02/PerspectivalAtlas.lean) — **`10/10` kernel-verified theorems**, `exit_code = 0`, `0` warnings (`-DwarningAsError=true`), `sorry_free_verified = true`, `standard_axioms_only = true` (`[]`, `[propext]`, or `[propext, Quot.sound]`).
- **Numerical Counterexamples & Exhaustive Audit:** `CE-GDL2-1` through `CE-GDL2-5` all pass, and all `128 = 2^7` Boolean combinations of cell predicates verify Lean Theorems 9–10 (`1 RELIABLE_SHARED`, `16 COMMON_ERROR_MIRAGE`, `47 CHART_DISAGREE`, `64 ABSTAIN_UNSUPPORTED`).
- **Sealed Reserves Status (`5/5` Untouched):** `confirm_seen_72`, `confirm_unseen_72`, `blc17_72_world_reserve`, `gauge05_conf_split_sealed`, `nk03_confirm_24` all remain **`SEALED_UNTOUCHED`**.

---

## 4. Strategic Decision for BPD

Bank the **Perspectival Transition Atlas** architecture (`10` Lean theorems, `5` lattice/abstention counterexamples, `4`-valued non-compensatory cell taxonomy, and `184`-cell empirical audit across `Dory 1.0-4B`, `Huginn-0125`, and `Basil-1B`) and keep all confirmation splits sealed. Do **not** fit more flexible alignment maps or open sealed confirmation reserves when `20/20` `EvalMath` preflights are `BLOCKED` and single-architecture models exhibit `0.000` counterfactual flip rates on `BLC-21` quads. For BPD, an explicit **perspectival reliability atlas** that localizes where interpretations hold (`RELIABLE_SHARED`), flags shared-failure mirages (`COMMON_ERROR_MIRAGE`), preserves disagreement (`CHART_DISAGREE`), and abstains where unsupported (`ABSTAIN_UNSUPPORTED`) is strictly more scientifically defensible than any purported universal manifold or universal decoder of cognition.
