# PROTOCOL — VOLTRON-NATIVE-01 (Stages E & F: Cross-Model BPD Translators & Native PTO)

- **Repository / Branch**: `MoralityLabAI/BPD` (`research/voltron-native-01-20261207`)

## Stage E: Cross-Model BPD Alignment & Recurrence Interventions
1. Capture prompt-boundary hidden states (`h_last`), layer-22 Engram delta, and entropy from Voltron 1.2 Mini alongside DataGoblin step-8751 `visit=1` (pre-loop), `visit=11` (post-loop1), and `visit=21` (post-loop2) activations and baseline correctness labels on `dev` and `eval` splits.
2. Evaluate incremental error-prediction AUROC/Brier score of `[h_goblin, h_voltron]` over `h_goblin` alone.
3. Fit and compare 5 translators (`ridge`, `procrustes`, `low_rank`, `bpd_subspace`, `gated_mlp`) on `dev` states; inject scaled deltas into Goblin recurrence `visit=11` on held-out `eval` tasks alongside controls (`intact`, `target_only`, `text_mediated`, `ctrl_shuffled_source`, `ctrl_matched_dose`, `ctrl_random_direction`).
4. Measure held-out `wrong_to_right_rate` and `right_to_wrong_rate` separately.

## Stage F: Native PTO & Thermo-RL on Real Activation Traces
1. Document exact algorithmic differences between published PTO (`SphericalZonePartition`, dual-entropy `EntropyRegulatedTempField`, post-AdamW displacement projection, float64 ridge readout folding) and prior CPU proxy (`pto02.py`).
2. Construct orthonormal protected-domain subspace $U_P$ from live Voltron pre-head activations on protected domains (`storyworld`, `lean_proof`, `instruction_following`) strictly disjoint from protected eval and target train/eval roots.
3. Evaluate `adamw`, `hard_proj`, `soft_proj`, `adaptive_proj`, `trust_region`, `learned_temp`, `combined_pto`, `random_subspace_ctrl`, and `shuffled_subspace_ctrl` across both `lm_head` and `adapter` parameter subsets while monitoring optimizer momentum/second-moment leakage in $U_P$.
4. **Provisional Gate**: Retain `>= 80%` of unconstrained AdamW target CE gain while strictly reducing protected-domain KL drift.
5. Profile DataGoblin recurrence state norms, entropy, fixed-point distance across `r=1..4`, and entropy-regulated adaptive halting vs fixed budgets.
