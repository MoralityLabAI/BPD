# LT-07: delivery replay (partial engineering work)

This is an offline arithmetic diagnostic, not a native intervention or a behavioral result. It does not resolve the native delivery gate. No causal outcomes are admitted, and no confirmation data were opened.

The input is the GG-BPD-08B evidence directory from BPD commit `7245e3fb19ef71880af07fe9c12daf4133ce6146`, with `manifest.json` SHA-256 `461e5a88e89357d64ccf7be14edc266a57769ee105620ea17e23d6c2a5f92a54`. The script verifies every file in that manifest, replays the 48 saved BF16 cast results exactly, and computes a comparison using FP32 arithmetic on the same BF16 base vectors and requested deltas. It does not simulate a complete FP32 checkpoint or a native FP32 hook. The original evidence retains the full requested and delivered vectors.

```text
python Manifold/gym/looptrace07_native/delivery_replay.py PATH_TO_GG08B_EVIDENCE > delivery.json
```

On this CPU, BF16 delivered 0/48 requests within the original 1% relative-L2 tolerance (errors 0.03949–0.12004); the FP32 arithmetic comparison delivered 48/48 (errors 6.32e-7–2.03e-6). Four development roots all come from one checkpoint and one grammar. This arithmetic result provides a reason to test an actual FP32 hook; it is not evidence of causal repair, safety, or an end-to-end solution. The existing independent `audit_residual_receipts.py` also passed, including rejection of incomplete outcomes.

`delivery-receipt.json` preserves all 48 comparisons; `resource-receipt.json` records a supervised rerun, with 25-second and 6-GiB process-tree sampled RSS limits. Sampling can miss transient peaks. This is engineering only, with no independently measured behavioral effects or matched sham effect distribution; a valid effect-based EvalMath preflight cannot yet be calculated. Per repository instructions, run the preflight on independent development effects and matched shams before interpreting a benchmark or planning confirmation.

Remaining: native checkpoint provenance and local inference, actual hook delivery and parity, TinyLoRA, the task and geometry experiments, LT-01–06 artifact retrieval/verification, and the remaining requested dataset and audit. LT-06 CI logs describe synthetic engineering results, not a native calibration. No scientific inference follows from this replay.
