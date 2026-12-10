# BPD-NR02 Protocol: Numerical Perturbation Amplification Gym

## Scope and Scientific Boundaries

- **Target hardware**: NVIDIA GeForce RTX 3050 Laptop GPU.
- **Starting point**: Verified NR01 commit `047df32ec1b5b93a4a1e38a7316dfcb2c2e206da`, preserving the pinned RLT-GPU-04 execution source digest `6e64358a0acc5d57344175646c6f7937872e332d648a9d1fdbc6fd6009968559` unchanged.
- **Root and evidence tier**: Exposed root `1262410` only. All 102 diagnostic fits are repeated engineering measurements within one already-exposed root (`new independent n = 0`). Confirmation remains **SEALED** and the original GPU-04 scientific verdict (`PILOT_EFFECT_BELOW_FLOOR`, BLOCKED) remains unchanged.
- **Historical cross-host swing under investigation**: Root `1262410` shifted from `+4.6875 pp` (5080: adaptive `28/128`, train-selected `grid4` `22/128`) to `-46.09375 pp` (3050: adaptive `17/128`, train-selected `grid0` `76/128`), a `-50.78125 pp` swing.

## Verified CPU Reference Bundles

- **Reference A (5080 CPU reference)**: `research/bpd_foundations/rlt_gpu04/nr01/results/WIN_RTX5080_CPU_REF_20261210/transfer/cpu-reference/cpu-reference-1262410.npz`
  - SHA-256: `6feecd356d899bebb69fc014030c147ffa88e4af34a2c81fb36968419c647aaf`
- **Reference B (3050 CPU reference)**: local verified NR01 capture `root-a.npz`
  - SHA-256: `d5fa3b6f2f6536b6b563dd5b26de2fc8c0f6e13c62658376db7e7146957b747b`
- **Exact discrete identity**: `tokens`, `train_state`, `held_state`, and all initial `Lens` weights (`E.weight`, `D.weight`, `R.weight`) are verified byte-identical between A and B.
- **Observed displacement `Delta = B - A`**:
  - Teacher parameters (`6/11` active tensors): `||Delta||_2 = 7.337597e-6`, `max_abs = 8.046627e-7`.
  - Prefix H/L states (`4/4` active tensors: `train_H`, `train_L`, `held_H`, `held_L`): `||Delta||_2 = 7.173558e-4`, `max_abs = 1.185276e-4`.

## Phase 1: Shared-Checkpoint GPU Controls (12 fits)

1. `coherent_A` (A teacher + A prefix + A initial lens) x 3 repeats on RTX 3050.
2. `coherent_B` (B teacher + B prefix + A initial lens) x 3 repeats on RTX 3050.
3. `crossed_A_teacher_B_prefix` (A teacher + B prefix + A initial lens) x 3 repeats — **explicitly labeled synthetic diagnostic intervention**.
4. `crossed_B_teacher_A_prefix` (B teacher + A prefix + A initial lens) x 3 repeats — **explicitly labeled synthetic diagnostic intervention**.

Every fit preserves GPU-04's exact 96-step AdamW optimization schedules (`lr=0.004, weight_decay=0.01`), FP32 arithmetic (TF32 disabled, math SDPA, deterministic algorithms), exact chord intervention geometry, and all 14 evaluation arms (`grid0..4`, `constant`, `adaptive`, `shuffle`, `wrong_target`, `clean`, `sham0..3`).

## Phase 2: Numerical Perturbation Landscape (90 fits)

Two perturbation families around Reference A:
- `teacher_weights`: perturb `03_teacher_final/weight.*`, keeping A prefix states fixed.
- `prefix_states`: perturb `train_H`, `train_L`, `held_H`, `held_L`, keeping A teacher weights fixed.

Magnitudes: `0.25x, 0.5x, 1.0x, 2.0x, 4.0x` of the observed displacement norm.
At every `(family, scale)`:
- 1 `measured` direction (`A + scale * (B - A)` rounded to FP32).
- 8 deterministic, per-tensor and globally norm-matched random directions (`rand0..rand7`), seeded via SHA-256 of `(1262410, family, scale, direction, tensor_key)`.
- Realized FP32 perturbation magnitudes (`realized_l2`, `realized_max_abs`, `realized_to_target_ratio`, `cosine_to_measured`) are recorded after rounding. Discrete inputs, token mappings, and labels are asserted unchanged.

Total bounded budget: `12 + 90 = 102` full diagnostic fits plus excluded engineering smoke.

## Phase 3: Locating Amplification

For every fit after `coherent_A` rep 0:
1. **Pre-refit frozen-lens probe**: evaluate perturbed `(teacher, prefix)` with coherent A's frozen direction lens and frozen allocators before refitting (isolating pure recurrent forward sensitivity).
2. **Full 96-step refit**: fit direction lens, constant allocator, and adaptive allocator identically to GPU-04, then evaluate all 7 train arms and 14 held arms.
3. **Captured telemetry per fit**:
   - Recurrent H/L state changes at each operation (`L0`, `H1`, `L1`, `L1_edit`, `H2`, `L2`).
   - Direction-lens latent codes (`train_z`, `held_z`) and tangent directions (`dir0`, `tan0`, `dir1`, `tan1`).
   - Per-step loss, CE, obs loss, gradient norms, parameter norms, and checkpoint distance to A's trajectory.
   - First and second intervention chord errors (`radius0_err`, `radius1_err`, `chord0_err`, `chord1_err`, `total_chord_err`, `h_equal`, `head_err`).
   - Top-two logit margins and argmax flips vs coherent A.
   - Static baseline selection transitions and runner-up margins.
   - All 14 held arm outcomes (`adaptive`, `shuffle`, `grid0..4`, `constant`, `wrong_target`, `clean`, `sham0..3`).
   - Empirical amplification ratios (`output_displacement / realized_input_l2`).

## Execution Limits and Watchdog Safeguards

- Maximum wall time: `120 minutes` including cooldowns.
- Live `3 GiB` VRAMorama lease (`VRAMORAMA_LEASE` verified via `vramorama leases --json`).
- `2 GiB` PyTorch CUDA allocator ceiling.
- `4 GiB` host process-tree working set ceiling.
- `2 GiB` output directory ceiling.
- `71 C` fit-boundary cooldown (`DORY_RLT_COOL_TO_C=71`) and `82 C` hard stop.
- Stop immediately on resource, geometry (`> 1e-4`), nonfinite-value, or provenance failures; preserve all completed atomic `fits/*.json` files.
