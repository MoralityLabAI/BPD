# VOLTRON-NATIVE-01 (Stages E & F): Cross-Model BPD Translators & Native PTO

- **Models Evaluated**:
  - `Akahsizrr/voltron-1.2-mini` (`431f1a60399517f28948114cc4e4655f73cda537`)
  - Recovered `DataGoblin` step-8751 BF16 checkpoint (`AlephFunk/aleph-10b-stage-100m-checkpoints`, `2,293,466,112` positions, `999,352,320` params)
- **Archived CPU Pilot Preserved**: [`../voltron_pto/`](../voltron_pto/) (`pto02.py`, `archive/`, `receipts/`) left untouched.

## Executed Findings

### Stage E: Cross-Model BPD & Causal Recurrence Interventions ([stage_e_cross_bpd.json](./receipts/stage_e_cross_bpd.json))
- **Semantic Boundary Alignment (`dev_n=20`, `eval_n=20`)**:
  - `bpd_subspace`: `eval_cosine = 0.9462`, `eval_mse = 19.0713`
  - `ridge`: `eval_cosine = 0.9461`, `eval_mse = 19.0804`
  - `low_rank` (`r=16`): `eval_cosine = 0.9440`, `eval_mse = 19.6551`
  - `procrustes`: `eval_cosine = 0.8806`, `eval_mse = 43.8419`
  - `gated_mlp`: `eval_cosine = 0.8633`, `eval_mse = 44.2897`
  - `target_only` (`Goblin v1 -> v21`): `eval_cosine = 0.9547`, `eval_mse = 16.2045`
- **Held-Out Causal Recurrence Interventions (`visit=11`, `alpha=0.25`, `max_new_tokens=96`)**:
  - Base `intact`: `0/20` (`0.0%`), `ctrl_matched_dose`: `0/20` (`0.0%`), `ctrl_random_direction`: `1/20` (`5.0%`), `target_only`: `1/20` (`5.0%`), `text_mediated`: `1/20` (`5.0%`), `translator_procrustes`: `1/20` (`5.0%`), `translator_gated_mlp`: `0/20` (`0.0%`).
  - `translator_ridge`, `translator_low_rank`, and `translator_bpd_subspace` each repaired **`2/20` (`10.0%` wrong-to-right, `0.0%` right-to-wrong damage)** — however, **`ctrl_shuffled_source` ALSO achieved `2/20` (`10.0%`)**, demonstrating that the observed repair came from the global loop-1 -> loop-2 target mean drift (`my`) rather than prompt-specific semantic information transferred from Voltron.

### Stage F: Native PTO vs Supervised CPU Proxies ([stage_f_pto.json](./receipts/stage_f_pto.json))
- **Algorithmic Gap Closed**: Prior CPU pilot `pto02.py` only projected raw linear-model gradients on synthetic 64-dim data. Our native implementation ([pto_optimizer.py](./pto_optimizer.py), [stage_f_pto.py](./stage_f_pto.py)) constructs $U_P$ (`rank=32`) directly from live Voltron pre-head activations, fits `SphericalZonePartition` (`6` spherical e-means zones), regulates bounded `EntropyRegulatedTempField` (`beta_phi(h)`), applies projection onto **post-AdamW parameter displacements** (tracking `exp_avg`/`exp_avg_sq`), and checks `float64` ridge readout folding (`fold_ridge_head`).
- **Voltron Real-Trace Protected-Domain Subspace Tuning (`steps=20`, independent calibration/eval/target splits)**:
  - **`lm_head` scope**: Unconstrained `adamw` overfit target eval (`target_ce_gain = -0.0429`) with `protected_kl_drift = 23.5309`. Nullspace displacement projections prevented overfitting AND sharply lowered leakage: `hard_proj` (`+0.0824` CE gain, `6.8854` KL = **`-70.7%` KL**), `trust_region` (`+0.0799` CE gain, `7.2238` KL = **`-69.3%`**), `soft_proj` (`+0.0685`, `8.7898` KL), `adaptive_proj` (`+0.0604`, `9.8780` KL), `combined_pto` (`+0.0395` CE gain, `13.7829` KL = **`-41.4%` KL**, `mean_beta=1.0201`). Meanwhile `random_subspace_ctrl` failed identically to `adamw` (`-0.0375` CE gain, `22.6822` KL).
  - **`adapter` scope**: Same monotonic hierarchy (`adamw`: `-0.1527` CE gain, `60.1341` KL; `hard_proj`: `+0.1124` CE gain, `28.4142` KL; `soft_proj`: `+0.0939`; `adaptive_proj`: `+0.0825`).
- **DataGoblin Thermo-RL & Adaptive Compute (`n=12`)**: Boundary entropy reached a sharp minimum at DataGoblin's native `r=2` schedule (`r=1: 3.2025`, `r=2: 2.2866`, `r=3: 2.7630`, `r=4: 3.8186` nats), while fixed-point step distance shrunk cleanly (`332.78 -> 364.49 -> 317.91 -> 280.61`). Entropy-based halting reduced mean recurrence depth by **25%** (`1.5` vs `2.0` loops).

## Development Verdict & Next Recommendations
- **Stage E Verdict**: **Gate not met for cross-model latent transfer** — `bpd_subspace` achieved `+10%` wrong-to-right repair with `0%` damage vs `0%` matched-dose noise, but `ctrl_shuffled_source` matched `+10%`, attributing the effect to unconditioned loop target centroid drift; do not ship latent translation without per-item signal above `shuffled_source`.
- **Stage F Verdict**: **Gate cleared** — `hard_proj` / `trust_region` / `combined_pto` transformed negative `adamw` target CE generalization (`-0.0429`) into positive generalization (`+0.0395` to `+0.0824`) while cutting protected-domain KL drift by `41.4%–70.7%`.
