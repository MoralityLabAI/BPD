# Pre-Development Calibration Amendment (LVMI-02)

- **Original frozen registration commit:** `69f2c5f8dd9641c0211f1bd69be63860ae3206ce` (`REGISTRATION.json` SHA-256 `84ba92d4e0999fd76f9f8ec9a737dcf7a3bca97a80368df2df7427f391f8e0e5`).
- **Scope of data inspected prior to this amendment:** Strictly calibration seeds `[0, 1]` ONLY. Zero transport-fit roots (`[10..17]`) and zero development roots (`[101..112]`) were trained, evaluated, or inspected.

## Diagnosis on calibration seeds `[0, 1]`

Under the initial v1.0 optimization recipe (`steps = 800`, constant `lr ∈ {0.015, 0.025}`, `aux_weight = 0.25`, uniform sampling across all 12 ops):

1. **Random-reset gradient wiping:** Uniform sampling across 12 ops (4 of which are constant resets) placed at least one reset in `op_2` or `op_3` on `55.6%` of 3-visit trajectories, zeroing Visit-1 gradients on more than half of clean and Visit-1 IIT batches while resets already reached `16/16` by step 200.
2. **Under-convergence and STE quantization bounce:** At 800 constant-LR steps, `tied` calibration reached only `clean = 0.703`, `v1_pos = 0.125`, and `untied` reached `clean = 0.755`, `v1_pos = 0.000` with `grad_norm` bouncing up to `15.9` around `1/64` integer thresholds.
3. **Architecture-specific learning rate sensitivity:** On calibration `seed_0` with cosine LR decay, `2400` steps, `grad_clip = 2.0`, `aux_weight = 1.0`, `iit_weight = 2.0`, and `85% / 15%` reversible/reset sampling:
   - `tied` converged to `96/96 (1.000)` clean and `1.000` Visit-1 positive control at `lr = 0.015` and `lr = 0.020`.
   - `untied` (3× block parameters) stalled at `lr = 0.020` (`72/96`, `v1_pos = 0.000`) but converged cleanly to `96/96 (1.000)` clean and `1.000` Visit-1 positive control at `lr = 0.008`.

## Frozen pre-development optimization update (`v1.1`)

Applied identically before running transport-fit roots `[10..17]` or development roots `[101..112]`:

- `steps = 2400`, `clean_batch_size = 128`, `v1_iit_batch_size = 96` (comparable total forward budget across all architectures).
- Cosine learning-rate schedule annealing from `lr` to `0.05 * lr`, `gradient_clip_norm = 2.0`.
- `aux_weight = 1.0`, `iit_weight = 2.0` (Visit-1 only; Visit-2 intervention loss remains strictly `0.0`).
- Balanced op-family batch sampling: `85%` uniform over the 8 reversible ops, `15%` uniform over the 4 reset ops (all 12 ops trained at all visits).
- Separate calibration LR grids on `calibration_seeds = [0, 1]`:
  - `tied`: `lr ∈ [0.015, 0.020]`
  - `untied`: `lr ∈ [0.006, 0.008, 0.010]`
  - `tied_2visit`: `lr ∈ [0.015, 0.025]`

## Unchanged contracts

Task oracle, architecture dimensions (`d_model=8, d_ff=24, scale=64`), disjoint continuation splits (`TRANSPORT_FIT_OPS` vs `DEV_OPS`), disjoint seed splits (`[0,1]`, `[10..17]`, `[101..112]`), all arms/controls/ablations, prospective worthwhile effect (`0.15`), target (`0.25`), sham rule, gates `G1–G7`, EvalMath `--report --strict` contract, and Lean 4.19.0 certification scope remain 100% unchanged.
