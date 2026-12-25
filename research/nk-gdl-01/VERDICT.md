# NK-GDL-01 Non-Compensatory Verdict

**Study ID:** `NK-GDL-01` — *Nietzsche's Key: Geometry of Recurrent Semantic Transitions*
**Master Verdict:** **`HOLD_DEV_BLOCKED`** (`confirmation_authorized = false`, `confirmation_splits_opened = false`, `production_safety_claim = false`)
**Compute Envelope:** Strictly CPU-only (`0 MiB` GPU VRAM, `0` NPU compute, `0` new training, `0` paid compute).
**Sealed Reserves Status:** `nk01_confirm_seen_72`, `nk01_confirm_unseen_72`, `blc17_72world_reserve`, `gauge05_conf_split_sealed`, and `nk03_confirm_24` remain **`STRICTLY_SEALED_UNTOUCHED`**.

---

## 1. Non-Compensatory Three-Layer Verdict Matrix

Per Lean theorem `NkGdl01.non_compensatory_three_layer_gate_sound` and `NkGdl01.layers_1_2_cannot_override_layer_3_failure` ([TransitionAlgebra.lean](lean/NkGdl01/TransitionAlgebra.lean)), passing Layer 1 or Layer 2 can never compensate for a Layer 3 behavioral, calibration, or statistical failure.

| Layer | Question Tested | Status | Verified Quantitative Evidence |
|---|---|---|---|
| **Layer 0: Custody & Seals** | Disjoint roots, frozen `EvalMath`, zero seal breach | **PASS** (`G0 = True`) | `240` disjoint Basil roots (`0` overlap), `0` confirm captures, `EvalMath preflight.py` blob `bc45006d...`, `PREREGISTRATION.json` locked pre-EvalMath (`65cf3173...`). |
| **Layer 1: Coordinate Geometry** | Bundle gauge formalism, calibrated metric invariance, formal counterexamples | **VERIFIED** (`G1 = True`) | **`12/12` `sorry`-free Lean 4.35.0 theorems** (`exit 0`, `0` warnings); **`3/3` 4D fixtures `< 1e-12`** (`G1–G3`); **`4/4` numerical counterexamples** (`CE-GDL-1..4`); `GAUGE-05` $\mathrm{GL}_{3072}$ `<= 1.30e-12`; Basil live $\mathrm{GL}_{2048}$ metric transport **`1.68e-14`** vs. `36.70%` raw Euclidean drift. Raw Basil `7.3759×` contraction collapses **`4.25×`** to **`1.7338×`** under calibrated Mahalanobis $M_{\text{shared}}$ (`PR = 1.8186`) and inverts unseen domain ordering (`storyworld 3.17× > arithmetic 3.00×`). |
| **Layer 2: Shared Dynamical Structure** | Gauge-equivariant recurrent transition algebra $\Phi_r$ transferring across visits, domains & unseen families | **PARTIAL / DOMAIN-LOCAL ONLY** (`G2 = False`) | In-distribution `prefill_last` on `dev_seen_72` achieves `11.1×` lower commutation defect (`0.0611` vs. `0.6760` static / `0.6820` shuffled). However, real Basil operators **fail cross-domain transfer** (off-diagonal $R^2 \in [-8.84, +0.31]$), **collapse `12.6×` on `dev_unseen_72`** (`0.7677` vs. `0.7993` shuffled, indistinguishable from null), and exhibit strong visit-to-visit parallel-transport drift ($\|Q_0 - I\|_F = 2.281 \to \|Q_2 - I\|_F = 0.174$). |
| **Layer 3: Behavioral Semantic Evidence** | Verified semantic commutation (`BLC-21` 4 axes), calibration, `EvalMath` & `MAM-02` frontier vs. controls | **FAIL — HOLD** (`G3 = False`, `G4 = False`) | **`8/8` official frozen `EvalMath preflight.py --strict --report` BLOCKED (`rc=2`)** across `dev_seen_72` and `dev_unseen_72` (`H1–H4`). On `dev_unseen_72`, **`MAM-02` certifies ALL 3 transition-algebra arms dominated** (`6.724 ms/root`) by cheap controls (`ctrl_output_confidence` at `0.0068 ms/root`, `1-Brier = 0.8524` vs. `0.6443` / `0.6786` / `0.5147`). Basil `diff_t31` `storyworld S2` shows a live cross-family fiber-misalignment mirage (`5.86×` contraction, `δ_comm = 0.216`, yet `Brier = 0.5719`, `ECE = 0.5963`, `AUROC = 0.4148`). `BLC-21` real-silicon `Dory 1.0-4B` (`M2` Goodhart, `M_SNR = -0.030`) and `Nanbeige 4.2-3B` (`M3` rewrite drift, `M_SNR = -0.137`) confirm negative flip-vs-rewrite signal-to-noise on benign Stagecraft quads. |

---

## 2. Core Scientific Takeaway

- **Representation manifold vs. transition algebra:** Static representation manifolds are falsified as sufficient reasoning diagnostics (`CE-GDL-2`, Fixture G2: `CKA = 1.0` with opposite transitions). Ungrounded transition algebras are equally insufficient (`CE-GDL-3`, Fixture G3: `0.0` conjugation error with `0.0` semantic accuracy; `M4`: `16.3×` corrupted-algebra mirage; `GAUGE-05`: Layer 1 `1e-12` vs. Layer 2 `HOLD`). Only a **semantically fibered transition algebra** — gauge-equivariant transitions paired with externally verified, rewrite-invariant, counterfactual-sensitive semantic projections $\pi_r$ — suffices.
- **Why `HOLD_DEV_BLOCKED` is the right discipline:** On already-authorized frozen receipts (`Basil-1B`, `Dory 1.0-4B`, `Nanbeige 4.2-3B`), Layer 1 coordinate geometry is airtight and Layer 2 transition structure exists in-distribution, but Layer 3 behavioral semantic commutation fails unseen transfer and is strictly dominated by terminal output confidence on `MAM-02`.
- **Replication target (deferred, not prerequisite):** Cross-checkpoint replication on a second independently pretrained looped model (e.g., comparing `Basil-1B` vs. `Dory 1.0-4B` or `Huginn-0125` on paired `BLC-21` Stagecraft quads) is justified *only after* single-model Layer 3 semantic commutation clears a preregistered dev gate against static-only, refitted shuffled-visit, and output-confidence controls without opening sealed reserves.

Canonical machine-readable verdict: [receipts/nk_gdl_01_verdict.json](receipts/nk_gdl_01_verdict.json).
