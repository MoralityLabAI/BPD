# Real Qwen parity for the retrieval index

The fixed [engineering parity roster](QWEN_INDEX_PARITY_PLAN.md) was frozen
before loading the model. It consists of 16 metadata strings from the verified
Theta index and is not a family-disjoint translation cohort.

The real, publisher-hash-verified Qwen3-Embedding-0.6B checkpoint was loaded
once in CPU FP32, evaluated on those 16 prompts, moved to GPU FP16, and
evaluated on the same prompts. All outputs were finite; the minimum cosine
was **0.99999338**, above the registered **0.995** threshold. The configured
conversation EOS and actual attended terminal IDs were 151645 and 151643.

A genuine VRAMorama 3,072 MiB lease `c650890a` was admitted. PyTorch reported
1,203,220,480 bytes peak allocated and 1,220,542,464 bytes peak reserved;
the external supervisor observed at most 1,253 MiB GPU usage, 83 C, and
3,163,422,720 bytes process-tree RSS. The supervised process exited 0 after
31.188 seconds, and the lease and GPU allocations were released. The
[report](receipts/qwen_index_calibration/parity/report.json), raw parity
vectors and supervisor telemetry are retained. These vectors support an
engineering parity check, not a LAPE alignment or behavioral claim.
