# Fixed prompt-name perturbation diagnostic

Register this exploratory check before generating any perturbation
embeddings. The upstream LAPE instruction says wrapper names and numeric
indices are unimportant. On the existing 64 additional-development tensor
strings, generate small-Qwen CPU FP32 embeddings for exactly two fixed name
variants: (1) prefix `wrapper.` to the original tensor key and (2) replace
every dot-delimited all-numeric component with `0`. Preserve the shape,
instruction text and checkpoint exactly. Numeric-normalized strings that
are already identical to the original may reuse the original vector; report
how many inputs actually changed. Do not alter the teacher/store, fit or
choose variants after viewing results.

Use the existing source-bound CPU/GPU parity receipt and verified local
checkpoint, tokenizer and 256-token limit. Generate vectors offline in a
single CPU process with CUDA hidden and the same resource watchdog. Apply
the already frozen ridge and shuffled maps without refitting. For each
family and variant, report original-versus-variant cosine in the small and
translated spaces and the signed change in cosine to the original 8B
stored target; report the mean for all rows and separately for rows whose
numeric name actually changed. Also report mean cosine to the original 8B
target for the fixed fit-mean and shuffled controls. Average families equally
and retain all rows and an independent arithmetic replay.

The 8B store contains only the original prompt vectors; it does not say how
the 8B model would embed modified prompts. Therefore these comparisons test
the small model and frozen translator against the original targets, not
teacher invariance. They reuse two exposed development architectures and
cannot establish functional conditioning, independent replication,
statistical significance, behavioral repair or a new gate. Preserve failed
or thermally stopped runs, retain the 87 C or lower threshold and reserve
the final hour of the original session for audit and handoff.
