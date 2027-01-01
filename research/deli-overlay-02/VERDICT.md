# DELI-OVERLAY-02 Verdict

**Overall Verdict:** **`PARTIAL_CAUSAL_LOCALIZATION_PASS + STRONG_NESTED_RECURRENCE_EFFECT`**  
*(Pilot causal validation on `16` held-out independent roots in native BF16; formal sealed confirmation `n >= 32` still gated by `evalmath_preflight.py` `CALIBRATE_SHAMS`.)*

---

## 1. What Is Causally Validated (Passes Dose-Matched Sham Gate on Held-Out Roots)

1. **Nested Recurrence (`Q2`) Specifically Matters — Verified Unconfounded at Matched 30M Budget & 44 Visits (`30M_Q2_ord` vs `30M_Q1_ord`):**
   - **Behavior (`32` paired roots):** `30M_Q2_ord` beats `30M_Q1_ord` by **`+67.97 pp`** greedy KV `value` accuracy (`91.41%` vs `23.44%`), **`+31.25 pp`** KV JSON exactness (`p < 1e-6`), **`+1.085`** KV value gold margin (`27/5`, `p = 0.00011`), **`+11.72 pp`** `logic_dependency` decision accuracy (95% CI `[+0.78, +21.88]` pp), and **`+1.454`** logic gold margin (`[+0.237, +2.618]`).
   - **Physical-block geometry (shared scales):** Flat `Q1` suffers anti-aligned `A4` linear-attention rotation (`phys 5 cos_mixer = -0.293`, `cos_mlp_svd32 = -0.640`), `M4` residual norm inflation (`1.53x`), and collapsed `logic_dependency` correctness probe separability (`corr_AUC = 0.45–0.50` vs `0.87–0.92` in `Q2`).
   - **Live causal localization (`8` paired held-out roots/family):** Nested `Q2` concentrates causal computation into Cycle-2 `M4` (`v35 phys 15`), outperforming flat `Q1` by **`+2.489`** logit margin above ortho sham (`+2.560` above block sham, **`8/0` roots, `p = 0.0078`**, `31.2%` vs `3.1%` decision flips) on `kv_recall` donor patching, and **`+3.977`** above ortho sham (`+2.373` above block sham, **`8/0` roots, `p = 0.0078`**, `37.5%` vs `3.1%` flips) on `logic_dependency` core ablation.

2. **Two Cycle-2 `M4` Core Sites on `100M_Q2_ord` Strictly Pass Both Orthogonal & Block Sham Gates (`8/0` held-out roots, `p_holm = 0.0391`):**
   - **`kv_recall` — `v35 phys 15 occ 1 M4 mixer_out` (`cf_donor_patch_core`):** Live counterfactual donor splice shifts margin **`+3.695`** toward the counterfactual value (`15.6%` flips) vs **`-0.035`** ortho sham (`3.1%` flips, `d = +3.730`, 95% CI `[+2.675, +5.082]`) and **`+0.009`** block sham (`d = +3.686`, CI `[+2.696, +4.967]`) — **>100× sham specificity**, positive on all `8/8` held-out roots. *(Replicated on `30M_Q2_ord`: `+3.536`, `31.2%` flips vs `0.0%` shams, `8/0`, `p_holm = 0.0391`.)*
   - **`logic_dependency` — `v34 phys 14 occ 1 M4 mlp_out` (`plain_top_core_ablation`):** Live zero-ablation shifts margin **`+4.419`** (`gold_drop = +1.40`, `12.5%` flips) vs **`+2.343`** ortho sham (`d = +2.076`, CI `[+1.130, +3.033]`) and **`+1.027`** block sham (`0.0%` flips, `d = +3.393`, CI `[+2.370, +4.361]`, **4.3× block sham**).

---

## 2. What FAILED the Causal Gate (Explicitly NOT Called Semantic)

1. **Late `C8` Logit-Lens Peaks (`v39 phys 19`, `v41 phys 21`, `v40 phys 20`) — FAIL Block Sham:** Failed block-sham specificity in **5 of 6 `(ckpt, family)` cells** (`100M_Q2 kv_recall`: `+1.291` live < `+1.433` block sham). High observational logit-lens gap in `C8` does not establish non-redundant causal localization.
2. **Pure Zero-Ablation at `kv_recall phys 15` — FAIL:** Failed sham gates on both `100M_Q2_ord` (`p_holm = 1.0`) and `30M_Q2_ord` (`p_holm = 0.867`) because downstream `C8` full-attention (`phys 19`) provides backup retrieval redundancy; counterfactual donor patching is required to expose causal sufficiency.
3. **SAE & BAE Compression Under Anti-Goodhart #481 Equal-Rank Controls — FAIL:**
   - Offline: `Plain_Component_Map` and `PCA_MatchedRank` match or outperform `SAE_Static_Recon`; `BAE_Transition_Obs` never beats `CTRL_Shuffled_Visit_BAE` (0 of 6 cells).
   - Live: Neither `sae_dir_ablation` nor `bae_dir_ablation` flips a single held-out decision (`0.0%`) or passes `p_holm < 0.05` on any `Q2` checkpoint. The sole Holm-passing SAE directional arm (`30M_Q1_ord logic_dependency`) had **negative `gold_drop = -0.63`** (ablating it improved accuracy — an error-bias direction, not semantic computation).
4. **Flat `30M_Q1_ord` Core Logic Localization — FAIL:** Failed both core zero-ablation (`+0.981` vs `+0.894`, `p_holm = 1.0`) and counterfactual donor patching (`-0.042` vs `+0.173`, `p_holm = 1.0`).
5. **Leading `overridden` Boolean in `kv_recall` — CONSTANT PRIOR:** All 3 checkpoints output `"overridden":true` (`~50%`) before solving the 2-hop key & value (`94.5%` / `91.4%` in Q2). Any causal claim on `kv_recall` applies strictly to the zero-leakage value readout, not the unlearned boolean prefix.

---

## 3. Next Gate for Full Confirmation

To move `evalmath_preflight.py` (`bc45006d...`) from `PILOT_SIGNAL_ABOVE_FLOOR / CALIBRATE_SHAMS` to `CONFIRMED`:
1. Freeze the two passing `100M_Q2_ord` Cycle-2 `M4` hypotheses (`v35 phys 15 mixer_out` donor patching on `kv_recall`; `v34 phys 14 mlp_out` zero-ablation on `logic_dependency`) and the paired `30M_Q2 vs Q1` Cycle-2 `M4` contrast.
2. Run a single-shot sealed confirmation cohort (`n >= 32` fresh roots per family, `>= 20` independent orthogonal sham draws per root for empirical 95% upper sham quantile calibration).
