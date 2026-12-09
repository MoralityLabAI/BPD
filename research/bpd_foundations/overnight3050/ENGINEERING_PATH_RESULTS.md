# LAPE and retrieval engineering paths

The registered bridge now persists its fit-only translation, its shuffled
correspondence control and its fit-target mean. The new cache path checks
input lineage, replays the alignment calculation, verifies independently
supplied native-state hashes and exact tensor schemas, and writes FP32
per-tensor conditioning dictionaries and controls. A failed numerical gate
limits the translated arm to diagnostic use. A passing numerical gate is
not an architecture-provenance audit or a Theta or behavioral result.

The family evidence checker binds declared family identities and tensor
schemas to pinned source references and local evidence hashes. Those checks
cannot establish that a declared identity is correct, that local evidence
matches the remote source, or that the schema was properly derived. An
independent review of all three remains required before interpreting a
held-out score. See `ARCHITECTURE_PROVENANCE.md`.

The Qwen retrieval-index implementation uses source-linked atlas metadata,
excluding outcome and training-loss fields from the embedded text. It is a
retrieval aid and cannot supply experimental observations or labels.

The CPU-supervised test suite in `receipts/lape_index_engineering/` passed
18 tests, including synthetic end-to-end cache construction, a deliberately
failed numerical gate, a singleton control, invalid checkpoint hashes and
schemas, changed provenance evidence, token and parity guards, and index
ranking/source links. The supervisor recorded 26.781 seconds, peak sampled
RSS 1,034,821,632 bytes, minimum available RAM 13,840,048,128 bytes and
maximum GPU temperature 74 C. These are synthetic software tests only.

No approved local Qwen3-Embedding-0.6B checkpoint, bundled Theta LAPE store,
or pretrained Theta-200M checkpoint was available for this work. Therefore
no real Qwen embeddings, index, translation score, native conditioning
cache, pretrained Theta geometry result or Dory behavioral conclusion is
claimed here. A source and schema review remains necessary even after the
missing assets are supplied.
