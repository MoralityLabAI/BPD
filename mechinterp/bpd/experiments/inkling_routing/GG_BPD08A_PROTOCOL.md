# GG-BPD-08A: additive hook engineering preflight

Frozen before the native engineering run. This is a single exposed root,
not a fresh development root or a scientific confirmation. Use only local
resources; no model download, paid inference, NDIF, or sealed roots.

The relay prompt in `gg_bpd08a_engineering.py` has been used previously. Its
exact verifier is the stated Boolean relation: Ava is OFF. The endpoint is
the final-position native logit of the single token ` OFF` minus that of
` ON`; record full-vocabulary top-one correctness as a secondary endpoint.
The tokenizer must encode both labels as single tokens.

Four full forwards: clean, zero additive hook, positive and negative edit.
At the last-token completed block-3 boundary feeding pass 1, use coordinate
0 with signed dose 2% of the clean boundary L2 norm. This is a fixed
engineering probe, not a BPD component or sham, and cannot select a causal
winner. Pass 2 recomputes naturally. Clean and zero-hook full-head logits
must match to absolute 0.003. Every read of both subsequent passes is audited;
the twelve pass-1 readers must receive the identical edited source and block 2
must remain unchanged. The post-cast displacement vector must be within 1%
relative L2 of its requested vector; a zero request must be exact. Any
missing call, wrong source, nonfinite value, parity failure, delivery failure,
or process failure is an engineering failure and must be retained. No dose
or tolerance changes in response to results.

Use the existing `trn08_supervisor.py`, requiring at least 3 GiB host reserve,
600 seconds progress timeout, with an initial worker gate of 8 GiB available
RAM and 14 GiB free GPU memory. Save supervisor samples, worker output and
all arm receipts, including actual reader outputs, separately from any future
scientific pilot. The model shard, tokenizer and Transformers source are
hash checked by the runner; local paths are supplied at execution and are not
part of public receipts. The packed-weight loader and direct reader are from
the previously documented TRN-08 environment and must be source-attested.

Development-root collection and EvalMath sizing are conditional on this
engineering gate. They require a separately frozen task roster, component
selection, endpoint and matching intervention plan and are not implied by
this engineering protocol.
