# Real Qwen atlas retrieval index

After the [real Qwen parity check](QWEN_INDEX_PARITY_RESULTS.md) passed, the
verified Qwen3-Embedding-0.6B checkpoint encoded all **12** source-linked
atlas summaries into normalized 1,024-dimensional FP32 vectors. Outcome and
training-loss fields were excluded from embedding text. The model ran in
FP16 on CUDA under a fresh real 3 GiB VRAMorama lease; PyTorch peak allocated
memory was 1,228,810,752 bytes, supervisor peak sampled GPU use was 1,277 MiB,
and maximum sampled temperature was 83 C. The 12 documents and one query took
1.125 seconds of measured inference after model loading. The lease and GPU
allocations were released.

The fixed query `matched-dose recurrent repair` returned source-linked RLT
tied-repeat, RLT Maximin and FDN-07 Maximin records first. Their original
receipts were checked: the tied-repeat comparison was -3.52 points, the
objective-only RLT comparison tied, and FDN-07 improved +5.99 points below
its +10-point gate. Retrieval order or cosine similarity is not evidence for
those findings; the linked sources are. One document
(`fdn07_trained_state_bridge`) exceeded the 256-token limit and was truncated.

The [stored index](receipts/qwen_atlas_index/) contains vectors, source-linked
records, query results, the model receipt, an independent integrity audit and
resource telemetry. The audit checked all vector norms, document/source
bindings and the five retrieved Git blob IDs; maximum vector-norm error was
5.96e-8. It could not independently recompute query cosine scores because the
query vector was not saved. The index is a retrieval aid, not a behavioral
label, independent unit, LAPE alignment result, or confirmation.
