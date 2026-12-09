# TRN-09B: source-derived decoder-call transport

2026-12-09. Engineering contract only. Extends TRN-09A without opening protected cohorts.

## Source audit

Pinned model source: [Transformers Inkling2Loop implementation](https://github.com/huggingface/transformers/blob/e3a65e2c21abb9c25a03704f2f25852f9ad03a18/src/transformers/models/inkling2_loop/modeling_inkling2_loop.py), Git blob 78498834e2806e83a1bb96eea5cf5447d9b1531f. Loader reference: [LoopedTransformers checkpoint.py](https://github.com/MoralityLabAI/LoopedTransformers/blob/68eb6f1c2cca99809e83142f6802c429decb6d3a/research_gym/inkling_routing_01/checkpoint.py).

The text model has 6 pre-loop layers, three 12-layer core passes, then 6 post-loop layers. Zero-based visits 17/29/41 are physical layer 17; 44/45/46 are physical layers 20/21/22. Later core calls have positional arguments hidden_states, block_states, messages (B,T,4,H); first-pass and post-loop calls lack messages. The shared message reader is called 24 times with previous-pass bank and hidden state; cache offsets for the later core calls are 18 and 30.

Important scope amendment: a decoder pre-hook replaces a local argument, not a scheduler-owned block bank or previous-pass memory. The scheduler subsequently appends its own original pre-call hidden state at block boundaries, and regenerates each incoming message from its previous-pass source. A single call's message transport leaves that source intact. Label the implemented intervention one-call local bundle transport, never persistent recurrent-memory transport. Add a separate scheduler-owned intervention before making the broader mechanistic claim.

## Adapter

`native_call_transport.py` accepts a caller-supplied eval-mode loaded model and aligned token IDs. It calls original forward with cache disabled, validates 48 decoder and 24 reader invocations, local tensor shape, storage separation, positions, and pass offsets. It captures target-token inputs and whole-input digests, including the two message source tensors at later visits. At most one selected call is modified; private copies replace selected fields only at the target token, preserving dtype, exact bytes outside support, and original argument bytes. A following hook verifies delivered argument digests. The receipt records realized L2 and before/after radii, and returns the original model's last-token full-vocabulary output. Hooks are removed even on failure.

Checkpoint, tokenizer, semantic pair/oracle, external-hook exclusion and resource custody remain the caller's responsibilities. Captures are in-process records, not adversarially authenticated archives; do not mutate their tensor or dictionary members. The implementation is source-derived and has not yet been exercised on the pinned Transformers class or checkpoint. No KV-cached generation, persistent memory patch, coda, matched-sham generator, or new neural evidence is included.

## Local tests

CPython 3.13.5, PyTorch 2.10.0+cpu; CUDA unavailable. From this folder:

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python test_native_call_transport.py
sha256sum native_call_transport.py test_native_call_transport.py
```

8/8 unittest tests passed (0.506 seconds). A synthetic 24-layer torch module follows the source-derived scheduler, uses BF16 hidden state, FP32 messages, and a 13-token head. It is not Inkling or a learned recurrence. One paired fixture, six sites, both directions: all 52 supported donor replacements had strictly positive measured displacement for every selected field; all 52 corresponding self-swaps had zero displacement and exact full-logit numeric parity. All six clean captures matched the unhooked full logits. A snapshot edit at visit 44 reached the target call and did not replace the caller's saved bank at visit 45. Fault tests cover incorrect position, pass offset, alias storage, nonfinite state and skipped call, plus malformed capture/support and logit parity errors. The initial fixture lacked cross-token context mixing, so its donor displacements were vacuous; corrected fixture adds a causal prefix sum and explicitly requires every selected donor field's dose to be positive. The final tests above are for the corrected fixture.

| File | SHA-256 |
|---|---|
| native_call_transport.py | de0da5260b4335e1dbb5b49d666bd9ed2a040635546dd25b06d49de9d007b1e8 |
| test_native_call_transport.py | 83b3ca7cbf4056fc830b28a3e62faf7b9812eaa7930b99dfdcfcb00c4251edc7 |
| trn09b_test.log | f1c70d5619f2c96ddcf65e6e27db642e204992e512e0198c38c2c6fea1254385 |

Native independent roots: 0. Native cases: 0. Fixture: 1 constructed paired root; repeated sites and supports are not independent. Proposed primary contrast remains native donor-counterfactual final-answer recovery full transport vs matched sham, +0.10 minimum, with scope explicitly one-call unless a separate persistent protocol is implemented. No native sham floor, power or preflight available; no claim of readiness. No model downloads or GPU spend.

## Next

Use the pinned local checkpoint loader and source/version checks on a sacrificial aligned pair, then compare unhooked vs capture-only vs self-swapped logits and per-field doses before attempting donor transport. Preserve native failures, output logits and resource receipts in a new output directory; do not reuse protected roots. For persistent memory separately instrument the scheduler's saved bank and previous hidden state before message generation, with explicit support and downstream persistence tests. No confirmation release.
