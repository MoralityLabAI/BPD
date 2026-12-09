# TRN-09C: pass-wide saved-memory transport

2026-12-09. Engineering evidence only. Parent: TRN-09B, commit 02c35591d472c519c9300a579347781ba4202002.

## Scope and intervention

In the [pinned Inkling text scheduler](https://github.com/huggingface/transformers/blob/e3a65e2c21abb9c25a03704f2f25852f9ad03a18/src/transformers/models/inkling2_loop/modeling_inkling2_loop.py#L1370-L1450), each later core pass restarts from pre-loop state. Its previous_block_states and previous_hidden_states are read by message_input in all 12 core calls. The adapter substitutes private copies of selected source tensors at every specified reader invocation, at one token position. It does not mutate scheduler-owned storage or reset the resulting state; the following pass reads the state produced by the edited pass. This is pass-wide replacement at the consumer interface, equivalent to scheduler-source substitution under the audited consumer-only dependency and tested fixture, not proof of equivalence on arbitrary implementations.

Receiving pass indexes 1 and 2 (zero-based) correspond to the second and third passes. Supports are saved block bank alone, final hidden alone, or both. The single-reader control uses reader 11 only. Same per-field dose at the common invocation does not mean equal cumulative exposure. Reader invocations are correlated uses of the same physical memory; do not multiply the vector displacement by 12 or count them as independent roots. No label is supplied to the adapter.

The hook checks all 48 decoder and 24 message invocations, pass offsets, token positions, dtype/shape, distinct memory storage, source identity and exact input hashes throughout each pass, donor vector digests, off-support bytes, reader output arrival at its decoder, final full-vocabulary logits and cleanup. It rejects pre-existing module-local forward hooks; global hooks and model/source identity remain caller custody obligations. It uses exact hashes for pre-edit clean memory replay. Large tensors are hashed via CPU copies; native time and memory overhead remain unmeasured.

## Reproduce

CPython 3.13.5, PyTorch 2.10.0+cpu, CUDA unavailable. The inherited two TRN-09B files were checked against their exact remote Git blob hashes. From this directory:

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python test_memory_transport.py
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python test_native_call_transport.py
sha256sum memory_transport.py test_memory_transport.py trn09c_test.log trn09c_regression.log
```

| File | SHA-256 |
|---|---|
| memory_transport.py | a52214dc57212faf5864d229e46d741b0b81ac506cbf602099d27fd8542c6ae5 |
| test_memory_transport.py | 1e49264630bd4aa046660947e167be38c47f9194acfc9cd12f1ba5a8891f02cd |
| trn09c_test.log | f2bb074c5559a7ce9e23eb0c9ba44933decd1cd17e62af26529a7ec12d306c8d |
| trn09c_regression.log | 47a3821df5da03532c9e4782320d53170eb9de4d2ee6edb77a5f6a5b9d1632d9 |

Six new unittest tests passed in 0.429 s. Eight inherited decoder-call tests passed again in 0.534 s. The fixture uses a small synthetic 24-layer model with BF16 residuals and FP32 reader outputs, not trained weights. The separate explicit scheduler reference shares fixture layer math but has no intervention hooks.

- One paired fixture, both directions, two receiving passes, three supports: 12/12 pass-wide donor interventions match explicit scheduler substitution in all 13 final logits (zero numerical tolerance) and both pass-source digests. Each selected field has positive measured L2; all 12 receiving readers see identical edited source digests, and the other pass sees its own unmodified sources.
- 12/12 self interventions have zero displacement and exact full-logit parity. Clean capture matches unhooked logits in both directions.
- In all six pass-2 donor interventions the pass-3 original memory digest changes relative to the clean recipient and agrees with the explicit reference. All six pass-3 interventions preserve the earlier pass-source digest.
- Two single-reader controls (one per receiving pass, one direction, joint support) match their independent scheduler reference; their full logits differ from the corresponding pass-wide transport, with identical realized per-field dose at reader 11.
- Negative tests reject malformed capture/digest/roster, pre-existing local hooks, reader mutation, skipped layer, wrong positions or cache offsets; hooks are cleaned up on failure.

## Evidence gate

One constructed pair, not independent neural roots. No native inference, checkpoint loading, model download, neural reader training, GPU spend or protected-data access. Native independent roots/cases zero; no calibrated sham floor or measured primary causal effect. No EvalMath preflight on synthetic engineering tests. The original +0.10 scientific minimum remains proposed; a distinct pass-wide contrast and comparison family require prospective registration before a scientific pilot. No power or confirmation verdict.

## Next step

Build an offline, checkpoint-locked native runner that tests unhooked/capture/self parity and aligned sacrificial pairs for both the one-call and pass-wide adapters. Check actual model version, packed expert loader, tokenizer and source bytes, disable KV cache, use a fresh output directory, preserve every failure and measure native resource overhead. A subsequent dose/radius-matched sham calibration and disjoint development roots are required before any causal or BPD-reader claim. No sealed cohort release.
