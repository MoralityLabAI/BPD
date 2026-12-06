# LT-07: delivery replay (partial engineering work)

This is an offline arithmetic diagnostic, not a native intervention or a behavioral result. It does not resolve the native delivery gate. No causal outcomes are admitted, and no confirmation data were opened.

The input is the GG-BPD-08B evidence directory from BPD commit `7245e3fb19ef71880af07fe9c12daf4133ce6146`, with `manifest.json` SHA-256 `461e5a88e89357d64ccf7be14edc266a57769ee105620ea17e23d6c2a5f92a54`. The script verifies every file in that manifest, replays the 48 saved BF16 cast results exactly, and computes a comparison using FP32 arithmetic on the same BF16 base vectors and requested deltas. It does not simulate a complete FP32 checkpoint or a native FP32 hook. The original evidence retains the full requested and delivered vectors.

```text
python Manifold/gym/looptrace07_native/delivery_replay.py PATH_TO_GG08B_EVIDENCE > delivery.json
```

On this CPU, BF16 delivered 0/48 requests within the original 1% relative-L2 tolerance (errors 0.03949–0.12004); the FP32 arithmetic comparison delivered 48/48 (errors 6.32e-7–2.03e-6). Four development roots all come from one checkpoint and one grammar. This arithmetic result provides a reason to test an actual FP32 hook; it is not evidence of causal repair, safety, or an end-to-end solution. The existing independent `audit_residual_receipts.py` also passed, including rejection of incomplete outcomes.

`delivery-receipt.json` preserves all 48 comparisons; `resource-receipt.json` records a supervised rerun, with 25-second and 6-GiB process-tree sampled RSS limits. Sampling can miss transient peaks. This is engineering only, with no independently measured behavioral effects or matched sham effect distribution; a valid effect-based EvalMath preflight cannot yet be calculated. Per repository instructions, run the preflight on independent development effects and matched shams before interpreting a benchmark or planning confirmation.

## Native CPU delivery pilot

`native_gate.py` uses the existing pure-PyTorch Sudoku TRM loader and the locally supplied, hash-checked `gaoxin492` checkpoint (`932b5e0df4e90021c21a064d4e716154086c46fda7afa676ea294484a30e38c3`). It adds the edit's linear output at `layers.0.o_proj` for either the first visit or all 21 visits in one ACT step. It measures the actual post-addition displacement against an FP32 linear reference on the same input at every visit, with a 1% relative-L2 gate. The zero arm compares full digit logits against an unhooked forward exactly. The fixed public illustrative board is an exposed engineering input, not an evaluation set.

Historical correction: at 7ee6244 the rank-one arm has relative weight Frobenius norm 1%, but the untrained four-coordinate TinyLoRA arm has 2.1123% (see receipt field relative_weight_frobenius). The old code omitted division by the raw TinyLoRA delta norm. The old receipts remain unchanged. Cross-family delivery comparisons are unequal-dose and descriptive only. The current code normalizes both and asserts the requested 1% dose; fresh receipts must be generated separately. The FP32 pulse and persistent arms passed for both, with maximum relative errors respectively 5.73e-6 and 5.04e-5 for rank one, and 5.84e-7 and 1.99e-6 for TinyLoRA. BF16 failed all four nonzero arms: maximum relative errors were 0.366 and 0.893 for rank one and 0.0385 and 0.1275 for TinyLoRA. Zero arms passed exact full-logit parity in both dtypes. The BF16 and FP32 TinyLoRA factors are fit separately to their respective represented base weights. These results cover only this projection, checkpoint, input, dose, hook and runtime. They do not validate the distinct GG-BPD-08B hook or prove BF16 is unusable at other doses. No BF16 causal outcome is admitted.

`tinylora.py` implements the paper's `U Sigma (sum_i v_i P_i) V^T` using frozen factors, a seeded frozen random projection per module, and an externally supplied shared `Parameter`. The corrected delivery pilot normalizes the resulting *untrained* delta to a fixed dose; the historical pilot had the normalization bug documented above. Neither delivery pilot optimized adapters. Unit tests cover the formula, shared parameter count, gradients, rank bound, zero edit, deterministic projection and fixed-dose scale invariance. To reproduce, install PyTorch and psutil, then from the repository root run:

```text
python -m unittest Manifold.gym.looptrace07_native.test_tinylora -v
python -m Manifold.gym.looptrace07_native.run_gates --checkpoint PATH_TO_STEP_21700 --out OUTPUT_DIRECTORY --edit tiny
```

Use `--edit rank1` for the other family. Each arm runs separately under the 25-second and 6-GiB sampled process-tree RSS watchdog. `native_gate_receipts/` and `tiny_gate_receipts/` retain all per-visit results and resource records; no arm timed out. Sampling may miss transient memory peaks. These are intervention-delivery engineering checks, not a causal benchmark. Independent development outcomes and matched shams are still needed for the required EvalMath preflight before benchmark interpretation or confirmation planning.

Remaining: resolve the GG-BPD-08B delivery path, validate additional native sites and finite differences, train adapters, execute the behavioral and geometry experiments, retrieve and verify LT-01–06 artifacts, and produce the dataset and audit. LT-06 CI logs describe synthetic engineering results, not a native calibration. No scientific inference follows from these gates.

## LT-07B: first native optimization and derivative gate

`fit_pilot.py` uses the pinned public TRM in FP32 only. One physical attention-output matrix, four shared-coordinate parameters (rank-two SVD basis), one ACT step, 1% relative Frobenius cap, four fixed optimizer steps, two uniquely solvable generated training boards and two independent generated engineering boards. The objective is correct Sudoku blank-cell NLL. A scalar directional loss derivative is checked against centered differences at three fixed scales; this is not a full trajectory JVP. An equal-singular-spectrum random orientation sham and the clean model are evaluated on the same boards. Report actual per-visit FP32 delivery, cell and board accuracy, NLL and centered digit-head visible energy for z_H/z_L at H-cycle boundaries. The geometry is a readout projection proxy, not native GG-BPD factors. All generated boards and seeds are exposed engineering data, not confirmation or training-corpus deduplication evidence. Retain negative outcomes and failed gates. No BF16 fitting, no GG-BPD-08B causal claim, no model-organism training. The CI arms use 25-second process timeout and /usr/bin/time resource receipts; the hard 6 GiB RSS cap remains unverified in this workflow.
