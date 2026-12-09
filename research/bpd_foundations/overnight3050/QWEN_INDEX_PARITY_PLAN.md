# Qwen retrieval-index parity preparation

Use the first 16 canonical strings in the SHA-verified, publisher-pinned
Theta LAPE index solely as a deterministic engineering calibration roster.
They are not architecture-family evidence, independent roots, held-out data,
or a LAPE translation cohort. Parse only their names and shapes, label them
`engineering_parity_only`, and freeze their metadata and source hash before
the CPU-FP32/CUDA-FP16 parity run. No target embedding values or scores are
used to choose them.

With the verified Qwen checkpoint and real 3 GiB lease, run the registered
16-prompt parity check. Only if all CPU vectors are finite and every CUDA
cosine is >=.995 may the same checkpoint be used for CUDA retrieval indexing;
otherwise follow the registered CPU fallback and preserve the failure. An
actual index of the existing shareable atlas may then be built under a fresh
lease and watchdog. Its text excludes outcome labels. This engineering
manifest does not satisfy the separate architecture-disjoint provenance or
cohort requirements for collector, translator, conditioning or Theta gates;
a different family-audited manifest requires its own bound parity receipt.
