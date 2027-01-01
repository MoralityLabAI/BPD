# BPD-THETA-03 · Phases A–F Execution Report

**Result: clean null / no positive pilot signal.** On 12 independent development roots (ITT, locked outer-fit competitor `local_pca`), `nonlinear_bpd` vs `local_pca` measured **`-0.0651 pp`** (95% root-bootstrap CI `[-1.1719, 0.9766] pp`, sign test `5+/5-/2=`, Holm-adjusted `p = 1.0`, clean gross corruption `0.2604 pp`). The registered `+10 pp` pilot gate did **not** pass, and the pinned EvalMath strict preflight returned **`NO_POSITIVE_PILOT_SIGNAL`** (`confirmation_authorized: false`, exit `2`). Cross-model permutation transfer remained gated off per protocol.

- Branch: `research/bpd-theta03-circuit-local` (base `9a4ba8611e1568439c84a7f9778562ef3403303d`)
- Parent ledger SHA-256: `629dc63fc2a9a4994c6ee284ccca0407395043db68bdf47280040aa1fec6053a`
- Runtime: `torch 2.10.0+cu128`, RTX 3050 Laptop GPU under `vramorama` (`3072M`, `--guard-power 120`), staging on `E:\theta03_staging`
- Scope: strictly isolated from `MoralityLabAI/BPD`'s pre-existing dependency/Dependabot alerts (no manifests modified).

## Resume Execution Integrity

Run 1 stopped at the `84.5 °C` thermal hard stop (`theta03_run1_thermal_stop_telemetry.jsonl`, preserved unchanged) while another host GPU process occupied `2,718 MiB`. Run 2 resumed from the exact partial receipts without rerunning any completed phase:

- Reused unchanged: Stage 0 fixture (`PASS`), Phase C native engineering (`passed: true`), `12/12` outer-fit roots, `fit_selection_lock.json` (`locked_strongest_local_competitor: "local_pca"`), `4/4` localization ablations, and `5/12` dev roots (`r000..r004`).
- Executed on resume: `fit_queue.total_jobs = 0` (`0.016s`), `dev_queue.total_jobs = 7` (`r005..r011`, `885.125s` dev stage wall, `1.608×` overlap speedup vs serial).
- Telemetry (Run 2 Phases A–E): `max_temp_c = 81.0 °C` (< `84.5 °C`), `max_vram_used_mib = 251.0 MiB` (< `3379 MiB`), `peak_tree_rss_gb = 1.595 GB`, `peak_tree_private_gb = 2.836 GB` (< `6.0 GB`), `min_host_avail_gb = 8.072 GiB` (`≥ 2.0 GiB`), `14` cooldown events (`470.08s`), `0` memory throttles, `0` failed arm deliveries.

## Phase B Localization Summary (`n = 4` fit roots)

Matched absolute norm dose `0.184112` across locations (`inj_proj` `w0` norm `4.8192`, `mixed_core` norm `18.4112`):

| Location | Params | Effective rel dose | Repair exact | Δ repair (pp) | Clean gross corr (pp) | Future logit shift |
|---|---:|---:|---:|---:|---:|---:|
| `inj_proj` | 2,304 | 0.038206 | 0.695312 | -1.1719 | 0.9765 | 0.05249 |
| `attn_projs` | 9,216 | 0.018427 | 0.703125 | -0.3906 | 0.1953 | 0.044156 |
| `mlp_gate` | 4,608 | 0.026937 | 0.710938 | +0.3906 | 0.1953 | 0.01563 |
| `rmsnorm` | 96 | 0.018870 | 0.710938 | +0.3906 | 0.1953 | 0.024477 |
| `mixed_core` | 25,440 | 0.010000 | 0.689454 | -1.7578 | 0.7812 | 0.075713 |

## Phases D–E Development Tournament (ITT, `n = 12` dev roots, `12/12` admissible)

| Arm | Mean repair exact | Δ repair (pp) | Clean gross corr (pp) | Clean cond corr (pp) |
|---|---:|---:|---:|---:|
| `nonlinear_bpd` | 0.710287 | +1.3672 | 0.2604 | 0.2694 |
| `local_pca` (locked) | 0.710938 | +1.4323 | 0.0651 | 0.0683 |
| `nonlinear_gradient` | 0.715495 | +1.8880 | 0.1302 | 0.1355 |
| `local_pca_time_matched` | 0.711589 | +1.4974 | 0.1302 | 0.1355 |
| `standard_lora_rank1` | 0.710938 | +1.4323 | 0.0000 | 0.0000 |
| `dense_local_adamw` | 0.710937 | +1.4323 | 0.0651 | 0.0672 |
| `learned_linear_delta` | 0.710287 | +1.3672 | 0.0651 | 0.0683 |
| `dense_local_adamw_time_matched` | 0.710287 | +1.3672 | 0.0000 | 0.0000 |
| `nonlinear_uniform` | 0.709636 | +1.3021 | 0.1953 | 0.2022 |
| `bpd_sparse_coords` | 0.707682 | +1.1068 | 0.0000 | 0.0000 |
| `direct_grad_coords` | 0.705729 | +0.9114 | 0.0651 | 0.0683 |
| `local_random_orthonormal` | 0.704427 | +0.7812 | 0.0000 | 0.0000 |
| `nonlinear_shuffled_bpd` | 0.703125 | +0.6510 | 0.0651 | 0.0672 |
| `wrong_task_donor` | 0.699219 | +0.2604 | 0.3906 | 0.4017 |
| `local_tinylora_time_matched` | 0.699219 | +0.2604 | 0.0000 | 0.0000 |
| `local_tinylora` | 0.697266 | +0.0651 | 0.0000 | 0.0000 |

### Paired Contrasts (ITT, `n = 12`)

- **Primary (`nonlinear_bpd` vs `local_pca`):** `-0.0651 pp`, 95% CI `[-1.1719, 0.9766] pp`, `p = 1.0`, Holm `p = 1.0` (`pilot_gate_passed: false`).
- `nonlinear_bpd` vs `nonlinear_shuffled_bpd`: `+0.7162 pp` (`[-0.1953, 1.7578]`), `p = 0.507812`, Holm `p = 1.0`.
- `nonlinear_bpd` vs `nonlinear_uniform`: `+0.0651 pp` (`[-0.7812, 1.1068]`), `p = 0.453125`, Holm `p = 1.0`.
- `nonlinear_bpd` vs `learned_linear_delta`: `+0.0000 pp` (`[-1.1735, 1.1719]`), `p = 1.0`.
- `nonlinear_bpd` vs `wrong_task_donor`: `+1.1068 pp` (`[0.0, 2.0834]`), `p = 0.070312`.
- `nonlinear_bpd` vs `local_tinylora`: `+1.3021 pp` (`[0.0651, 2.5391]`), `p = 0.109375`.

Note that at `1%` relative norm dose on `inj_proj`, even unconstrained `dense_local_adamw` gained only `+1.4323 pp` repair exact accuracy. EvalMath strict preflight (`evalmath_preflight_12dev.json`) flagged `sham_quantile_uncalibrated`, `target_below_mechanistic_variation_floor`, `pilot_effect_not_above_mechanistic_variation_floor`, and `confirmation_underpowered`, returning `compute_allocation_verdict: "REDESIGN_INTERVENTION"` and `confirmation_authorized: false`.

## Phase F · Frontier, Sham-Subtracted Trajectory, and Symmetry Audit

Phase F ran on `4` fresh independent frontier roots (all `4/4` converged non-floor: clean exact `0.797–0.992`, repair exact `0.180–0.766`). An initial invocation hit `KeyError: 'tok_emb.weight'` in `apply_function_preserving_permutation`; fixed `core.n_heads`, `prelude_embed.weight`, `prelude_pos`, and missing `prelude_norm.weight` in [phase_f_frontier_transfer.py](phase_f_frontier_transfer.py) and re-ran cleanly (`max_temp_c = 82.0 °C`, `max_vram_used_mib = 279.0 MiB`, `peak_tree_private_gb = 2.637 GB`, `min_host_avail_gb = 8.583 GiB`, `4` cooldown events / `157.688s`).

| Method | `k` | Repair exact | Δ repair (pp) | Repair CE | Clean gross corr (pp) | Decoder FP32 bytes |
|---|---:|---:|---:|---:|---:|---:|
| `nonlinear_bpd` | 4 | 0.5684 | +2.7344 | 0.2369 | 0.7812 | 110,720 |
| `nonlinear_shuffled_bpd` | 4 | 0.5625 | +2.1484 | 0.2366 | 0.7812 | 110,720 |
| `local_pca` | 4 | 0.5488 | +0.7812 | 0.2326 | 0.3906 | 36,864 |
| `local_tinylora` | 4 | 0.5449 | +0.3906 | 0.2463 | 0.1953 | 0 |
| `nonlinear_bpd` | 16 | 0.5527 | +1.1719 | 0.2408 | 0.3906 | 221,696 |
| `nonlinear_shuffled_bpd` | 16 | 0.5449 | +0.3906 | 0.2396 | 0.9766 | 221,696 |
| `local_pca` | 16 | 0.5586 | +1.7578 | 0.2306 | 0.5859 | 147,456 |
| `local_tinylora` | 16 | 0.5430 | +0.1953 | 0.2470 | 0.1953 | 0 |
| `nonlinear_bpd` | 64 | 0.5586 | +1.7578 | 0.2327 | 0.3906 | 665,600 |
| `nonlinear_shuffled_bpd` | 64 | 0.5469 | +0.5859 | 0.2340 | 0.3906 | 665,600 |
| `local_pca` | 64 | 0.5566 | +1.5625 | 0.2309 | 0.3906 | 589,824 |
| `local_tinylora` | 64 | 0.5430 | +0.1953 | 0.2455 | 0.0000 | 0 |

Exploratory (`n = 4`) `k = 4` favored both nonlinear decoders over `local_pca` (`+2.73 pp` BPD, `+2.15 pp` shuffled vs `+0.78 pp` PCA), while at `k = 16` `local_pca` led (`+1.76 pp` vs `+1.17 pp`). Sham-subtracted trajectories at `k = 16` show `logit_cos_to_oracle_bpd` and `logit_cos_to_oracle_shuf` rising together across depth (`r = 1 → 16`), leaving sham-subtracted oracle alignment near zero/negative (`+0.0094 → -0.0124 → -0.0057 → -0.0984 → -0.0627`).

### Unmodified Depth Frontier (`n = 4`)

`baseline_unmodified` repair exact accuracy rises strongly with recurrence depth (`r=1: 0.0137`, `r=2: 0.2207`, `r=4: 0.5410`, `r=8: 0.5879`, `r=16: 0.5898`), while cross-entropy reaches a minimum at `r = 4` (`0.2482`) before increasing at `r = 8` (`0.3935`) and `r = 16` (`0.4623`) as contraction ratios fall (`1.0000 → 0.8412 → 0.7308 → 0.6911 → 0.6518`).

### Permutation Symmetry Control & Local LoopedTransformer Audit

- In `phase_f_receipt.json` (left unmodified), trained-weight FP32 logits (max magnitude `8.878`) produced `max_abs = 2.0027e-05` (rel `2.256e-06`), slightly above the hard-coded `1e-5` absolute flag because `RMSNorm.forward` casts to FP32 and sums reorder across 4 loops (`inj_weight_rel_diff_after_perm = 1.408078`).
- Independent [phase_f_permutation_fp64_audit.json](receipts/phase_f/phase_f_permutation_fp64_audit.json) proves exact pure-FP64 invariance without truncation: **`max_abs = 4.874e-14`**. Cross-model transfer sweep remained gated off (`cross_model_transfer_executed: false`).
- Local LoopedTransformer checkpoint (`phase5_matched_tied_looped_seed251_checkpoint.pt`, SHA-256 `06dff9c7e01f7a5d3b9081ed628f82ed5b594efdfca72a39d643a20182d1dc65`) was verified present (`19` 2D tensors, `298,706` params; no downloads or edits).

## Receipts

- [theta03_phases_ae_receipt.json](receipts/phases_ae/theta03_phases_ae_receipt.json)
- [evalmath_preflight_12dev.json](receipts/phases_ae/evalmath_preflight_12dev.json)
- [phase_f_receipt.json](receipts/phase_f/phase_f_receipt.json)
- [phase_f_permutation_fp64_audit.json](receipts/phase_f/phase_f_permutation_fp64_audit.json)
