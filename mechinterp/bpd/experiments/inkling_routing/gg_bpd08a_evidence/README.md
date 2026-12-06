# GG-BPD-08A engineering receipts

The two supervised runs replay the same exposed root, not independent roots.
The second run used the stricter captured-site check and the source at commit
`7a8990751de534ff6847241ae4143989a7e15252`. Both passed the registered
engineering gates. The clean full-vocabulary top-one answer was incorrect.
These runs establish hook mechanics for this root, not causal task utility.
The CPU suite passed 8 original rotation tests and 8 additive tests. An earlier
test invocation from the wrong directory failed to import two test modules.

The available trained site-17 factorization targets `self_attn.q_proj.linear`.
Its output is used to form attention queries before attention and output
projection, rather than being a physical residual write added into completed
block 3. INK-BPD-06 requires a real additive boundary write and independently
assembled remainder. The four fresh development roots and EvalMath sizing
were therefore **not run**; claiming them from these factors would violate the
adapter's capture contract. No sealed roots, NDIF or paid compute were used.

`summary.json` contains both runs' contrasts, vector errors and measured
resources. The compressed arm files contain delivered vectors and actual
outputs and routing probabilities for all 24 reader calls; each file is a
single gzip-compressed JSON document. Supervisor samples and final exit data
are retained separately. `manifest.json` binds their exact bytes. Timing and
memory are measured per run, and sampled memory peaks can miss short spikes.

## Reproduce

From `inkling_routing`, run `python -m unittest -v test_pretrained_message_hook
test_additive_hook`. The latter imports the pinned sibling GG-BPD-08 adapter.
For native replay, unpack `support-sources.tar.gz`; its `looped` and `bpd`
directories provide the exact loader, direct reader and supervisor sources.
Supply a local, licensed pinned checkpoint shard, compatible snapshot and
tokenizer, and the pinned Transformers source to `gg_bpd08a_engineering.py`.
The runner hashes these inputs and refuses downloads or source mismatch.
Invoke it through the unpacked `trn08_supervisor.py` with `--out`,
`--heartbeat`, `--timeout 600`, and `--reserve-gib 3`, then pass the runner
arguments after `--`. The protocol records the exact root, doses and endpoint.
No checkpoint weights or private filesystem locations are included here.
