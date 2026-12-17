# looptrace and native lenses

[Back to the BPD workstream index](../README.md). This is a point-in-time routing map, not a CI result or promotion decision.

## MLT-01: MoLT cache transport

[MLT-01 bundle](../../molt/mlt01/README.md) records twelve CPU development fits
across residual looping, MoLT-R, MoLT-KV, and U-MoLT. Its three seed roots per
architecture yield `REDESIGN_OR_PILOT_ONLY`. All scheduled fits and the failed
MoLT-KV FP32 parity gate are preserved. The
[registration](https://github.com/MoralityLabAI/BPD/tree/c3d14d1774cbe02ccfc0d1c30a616befc117436f/research/molt/mlt01)
pins the protocol and task roster; [results](../../molt/mlt01/RESULTS.md) link the
checkpoint, full-logit, numerical-audit, and replay receipts.

## Prior workstream snapshot

| PR | Work | Snapshot head / base | Routing note |
|---|---|---|---|
| [#274](https://github.com/MoralityLabAI/BPD/pull/274) | LT-08 Terra instrument validation and checkpoint blocker | [`e31bee07`](https://github.com/MoralityLabAI/BPD/tree/e31bee07feac62d7c5829e80b20dfc53993272ba) → `research/lt08-native-transport` | Draft. Needs exact-head and evidence review before promotion. |
| [#273](https://github.com/MoralityLabAI/BPD/pull/273) | LT-08: Terra native same-root transport gym | [`734f61c3`](https://github.com/MoralityLabAI/BPD/tree/734f61c3b9f46f4540a277380f6c27a82d30c1d0) → `research/looptrace-07-native` | Draft. Needs exact-head and evidence review before promotion. |
| [#265](https://github.com/MoralityLabAI/BPD/pull/265) | LT-07: native Sudoku delivery gates and TinyLoRA pilot | [`3fdafd18`](https://github.com/MoralityLabAI/BPD/tree/3fdafd1817dca7e320fc7d260b38e9dd97cdc5d8) → `research/looptrace-01-20261206` | Draft. Needs exact-head and evidence review before promotion. |
| [#264](https://github.com/MoralityLabAI/BPD/pull/264) | Record LENS-CAT native Stage 0 and semantic gate on RTX 5080 | [`8257cce8`](https://github.com/MoralityLabAI/BPD/tree/8257cce802b3461c11c5ca30df582c4081a460a7) → `research/trn09-semantic-entry-gate-20261206` | Draft. Needs exact-head and evidence review before promotion. |
| [#261](https://github.com/MoralityLabAI/BPD/pull/261) | LoopTrace-01: synthetic weight-space reference and native audit protocol | [`1f27522c`](https://github.com/MoralityLabAI/BPD/tree/1f27522ca101883dc905f6f6e3a986f318236d99) → `main` | Draft. Needs exact-head and evidence review before promotion. |
| [#259](https://github.com/MoralityLabAI/BPD/pull/259) | LENS-CAT-NATIVE-01: stage native derivative qualification and verify hosted continuations | [`988bcdd6`](https://github.com/MoralityLabAI/BPD/tree/988bcdd6e82e056263d972bda3a371241ea33a5c) → `research/trn09-semantic-entry-gate-20261206` | Draft. Needs exact-head and evidence review before promotion. |
| [#258](https://github.com/MoralityLabAI/BPD/pull/258) | TRN09 entry gate: diagnose archived native map signal and fix counterfactual design | [`e1df5497`](https://github.com/MoralityLabAI/BPD/tree/e1df5497cb27b09ead8ecc4b7f67660b50a02716) → `research/trn08-native-lens-20261206` | Draft. Needs exact-head and evidence review before promotion. |
| [#257](https://github.com/MoralityLabAI/BPD/pull/257) | Archive WB-RLT-04 and verify native TRM forward parity | [`a663ecc6`](https://github.com/MoralityLabAI/BPD/tree/a663ecc6ca04ee66452a5c4a515e1a65c92c87e2) → `main` | Draft. Needs exact-head and evidence review before promotion. |
| [#256](https://github.com/MoralityLabAI/BPD/pull/256) | TRN-08: native Inkling atlas lens pilot | [`66c982bf`](https://github.com/MoralityLabAI/BPD/tree/66c982bfe814a7b26b70005ad3dfbd1b62b442e2) → `research/phase2-atlas-lens-20261205` | Draft. Needs exact-head and evidence review before promotion. |
| [#253](https://github.com/MoralityLabAI/BPD/pull/253) | Archive the Looped Lens Challenge submission and evaluation results | [`18b225b2`](https://github.com/MoralityLabAI/BPD/tree/18b225b28ee2f058ab0984e5384680b34538f0c7) → `main` | Open. Aggregate CodeQL failed; keep the provisional score separate from contest acceptance. |
| [#252](https://github.com/MoralityLabAI/BPD/pull/252) | Phase 2: atlas-guided lens development with plain-blend ablation | [`28a0161d`](https://github.com/MoralityLabAI/BPD/tree/28a0161d9c3f36f1fc15ba89877d145affe8cebc) → `research/bpd-sae-causal-atlas-20261205` | Draft. Needs exact-head and evidence review before promotion. |
| [#251](https://github.com/MoralityLabAI/BPD/pull/251) | SWL01 atlas: shared SAE coordinates for recurrent BPD component writes | [`344a9a7a`](https://github.com/MoralityLabAI/BPD/tree/344a9a7a894532186e2d9093d5ade9031b6b7f02) → `research/swl01-storyworld-sae-20261205` | Draft. Needs exact-head and evidence review before promotion. |
| [#250](https://github.com/MoralityLabAI/BPD/pull/250) | SWL01: exact storyworld targets, SAE probes and native tracing gym | [`b77bbb3c`](https://github.com/MoralityLabAI/BPD/tree/b77bbb3cdb72f5153e599b5980c06d8a22cb8e1a) → `research/bpd-t03-blc-ctc-20261205` | Draft. Needs exact-head and evidence review before promotion. |
| [#236](https://github.com/MoralityLabAI/BPD/pull/236) | INK-ATLAS-01: native Inkling read-edge spectral cancellation instrument | [`acf9b162`](https://github.com/MoralityLabAI/BPD/tree/acf9b162cec1cba2191a12a5c5ca8ab6c7bf0155) → `main` | Draft. Needs exact-head and evidence review before promotion. |
