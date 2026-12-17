# LoopTrace-01: recurrent weight-space audit

Status: synthetic CPU reference implemented. Native model audit not executed. This is an engineering pilot, not a result about personality, safety or genuine TinyLoRA training.

## Reproduce

    python -m pip install numpy
    OPENBLAS_NUM_THREADS=1 python Manifold/gym/looptrace01/looptrace.py > pilot.json

The reference checks zero-edit parity, deterministic split separation, zero-state pulse parity, rank-one gauge equivalence, contraction of the clean map, finite-difference agreement and matched edit norms. Five engineering seeds; 64 train and 128 fresh evaluation roots per seed, four edit conditions, each with one singular-spectrum-matched randomized sham. The dev root function is defined but unused in this engineering pilot. The evaluation roots are public and already scored: do not call them a sealed confirmatory set.

Mean target MSE by condition (edit, sham, unedited):
- 1 fixed-basis coordinate: 0.00083395, 0.00090001, 0.00085314.
- 4 fixed-basis coordinates: 0.00052804, 0.00124977, 0.00085314.
- 13 fixed-basis coordinates: 0.00017214, 0.00167925, 0.00085314.
- Gradient-free direct rank-one: 0.00034017, 0.00082129, 0.00085314.

Each edit beat its own sham on 5/5 seeds; maximal centered finite-difference relative error across edits approximately 1.294e-9. These are synthetic target-fit results with unequal doses between families. There is no evidence yet for weight-only behavior classification, a nonlinear manifold, a safety detector, or native TinyLoRA RL.

## Native protocol (freeze before execution)

The keyline is the exact changed module/row/column, serialized delta, frozen basis provenance, and recurrent visit. Inspect existing native hook/atlas code rather than creating a parallel model loader. Use 7M TRM and a pinned local looped checkpoint as available, with no API dependence for interventions. Reuse the BPD read-edge delivery contract; record base and edited checkpoint SHA, source/fixture hashes, dtype, tensor shape, actual signed delivered delta, FP32 reference error, and clean/output parity. No native causal admission without the hook passing. GG-BPD-08B's BF16 delivery discrepancy is a known blocker; do not relabel failed delivery as causal evidence.

Tasks are benign, exact-scored synthetic worlds: pointer chase, Boolean repair, toy proof-step checking, output-format and style classification, fictional rule adherence and evidence calibration. Existing published model-organism checkpoints may be read-only audit fixtures, with evaluation limited to safe probes; no new harmful or evasive behavior training. The safety arm is monitor-only or safety-restoring. Keep external access disabled.

Interventions: true TinyLoRA with frozen projection/SVD bases from the cited implementation, k=1,2,4,8,13,32,64 where practical; ordinary rank-one LoRA; direct bounded benign WSP edits; random matched singular spectrum and module; zero edit; sham delivery; same-edit single-loop pulse; persistent edit; equal total dose comparison across pulse/persistent arms. Keep trainable dimension, matrix rank, number of touched modules, relative Frobenius/spectral norm, optimizer, examples, compute and output quality as distinct variables. Report unmatched conditions as descriptive. Lock targets, edit budgets, model IDs and scorer before opening confirmation.

For each root and edit, record clean and changed loop states h_t, actual K_t delta_theta, native JVP J_t, observed delta h_t, centered finite differences at small signed radii and finite-edit residual. In a tied block S_(t+1)=J_t S_t+K_t; distinguish first local write from cumulative transport. For cyclic fixed points use the Jacobian product of one full cycle, with stability and residual checks. Compute finite-horizon amplification and readout displacement; do not infer global nonlinear attractors from local linear evidence.

Use LoopScope head-visible V, conditional C and trajectory residual R with train-only fits and clean parity; retain decomposition residual, conditional refill and naturally reachable donor controls. Inspect Q/K/V/O and gate/up/down sites when present. Compare latent basis frames by principal angles and Procrustes transport, Grassmann distance and local covariance. Only compute holonomy on actual closed paths with adequate common rank, matched endpoints and gauge/conjugation controls. Use GG-BPD factors only after delivery gate. Atlas visualizations are descriptive unless intervention tests corroborate them.

Blind audit: editor, auditor and verifier are separated; strip task labels, filenames, basis seeds and run metadata that reveal the answer. Train a weight-only auditor using delta spectra, site fractions and base-normalized neuron changes; compare output-only, trace-only, and combined. Predict independently verified behavior class, magnitude, first affected loop, and localization. Score balanced accuracy, class-wise AUROC, MAE and abstention calibration. Fit transforms exclusively on train. Group by task generator root, edit method, basis seed and checkpoint provenance; report held-out method and held-out checkpoint separately. Shared-base results are not cross-model transfer evidence.

Tripwire: select stable diagnostic readouts on train with multiple-test correction, use independent dev to calibrate false alarm target <=5%, and freeze threshold. Report confirmation sensitivity, false positives on benign hard negatives, alarm lead time, utility, uncertainty, and root/checkpoint grouped intervals. Monitor without attempting to defeat controls.

Native budget: first one CPU model, two task families, one bounded coordinate grid, 5 seeds if feasible; 6 GiB RSS cap and <=25 s per engineering arm, explicit timeout receipts. Promote only after native delivery passes and a blinded scorer separates the target from shuffled labels and matched shams. Confirmatory target: >=10 percentage point balanced-accuracy gain over the best weight-norm/metadata baseline with grouped paired 95% interval above zero; false alarm <=5% on independently sampled negatives (report interval, do not claim a bound from point estimate). For geometry, preregister incremental predictive gain over the best non-geometric comparator on frozen confirmation. If uncertainty remains, record inconclusive. All public engineering roots remain dev only. New confirm roots generated by a separate verifier and sealed before editor runs.

## Sources

- TinyLoRA, https://arxiv.org/abs/2602.04118
- Weight-Space Programming, https://arxiv.org/abs/2611.26841
- OpenWSP, https://arxiv.org/abs/2611.36676
- LoRAcles, https://openreview.net/forum?id=EOoc3j4hW8
- Anthropic neuron-basis auditing, https://alignment.anthropic.com/2026/neuron-basis-applications/
- Tripwire, https://arxiv.org/abs/2608.14392
- Cyclic fixed points, https://arxiv.org/abs/2604.11791
- Intrinsic Guardrails, https://arxiv.org/abs/2605.10633
- Prior BPD GG-BPD-08B branch receipt a0aaf302087214b393d70d080db0313e70463bfa; prior LoopScope-03 b1ec7755. Resolve exact native dependency paths and lock full SHAs before running.

## Handoff

Start from this folder. Run synthetic selftest; discover and pin native checkpoint and hook. Implement native adapter and verify numerical delivery, parity, and matched controls before training or native scoring. Run small engineering grid with fixed basis coordinates and benign direct edits. Preserve blocked/failed arms. Freeze auditor splits, thresholds, and source hashes before fresh confirmation; submit source, manifest, result JSON, per-root paired receipts, resource use, geometry table, calibration curves and a claim ladder. Push to a separate research branch with draft PR. Never claim a native result from synthetic fixtures. No API spend unless separately approved.
