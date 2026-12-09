# Source-linked Qwen retrieval index

The availability statement at the end describes the earlier engineering
run. The later genuine Qwen index is documented in `QWEN_INDEX_RESULTS.md`.

`semantic_index.py` builds a local Qwen3-Embedding-0.6B index from the
shareable `ATLAS.jsonl` rows. It embeds the ID, objective, physical
constraints, geometry descriptions, model provenance, optimizer and control
names. It deliberately omits the outcome and training-loss fields from the
embedding text. The index is for retrieval only: embeddings are not model
inputs to the repair experiment, behavioral labels, independent units or
evidence of a mechanism.

Each indexed row keeps its exact commit, repository path, Git blob and source
URL. Optional query results return those links and cosine scores; verify any
retrieved claim against its original receipt. No generated claim is treated as
a source. Truncation at 256 tokens is recorded per document and query.

After an approved local Qwen checkpoint, exact SHA inventory and real
16-prompt parity receipt are available, run under the same external resource
watchdog and, for CUDA, a fresh admitted 3 GiB VRAMorama lease:

```text
python -m research.bpd_foundations.overnight3050.semantic_index --atlas ATLAS.jsonl --qwen LOCAL_QWEN --qwen-manifest QWEN_SHA.json --layers-manifest LAYERS.json --parity-receipt PARITY/report.json --device cuda --vramorama VRAMORAMA_EXE --lease-id ACTUAL_LEASE --batch 2 --query "matched-dose recurrent repair" --out INDEX_DIR
```

The parity metadata manifest is needed to bind the previously verified
16-prompt receipt; building this index does not require the Theta target
store. CPU FP32 is allowed after a failed GPU parity attempt only when its
receipt records finite CPU outputs. Offline loading, EOS checks and local
checkpoint hashes are mandatory. The output contains normalized FP32
1024-dimensional vectors, source-linked records, optional query rankings and
a hash receipt. No Qwen checkpoint was available here, so only synthetic
index-logic tests were run; no real index or retrieval quality claim exists.
