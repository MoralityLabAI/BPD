# TRN-08 native development: instrument receipts

These are preliminary engineering results; no lens tournament result or
scientific winner is available from these panels. All activations come from
the local pinned Inkling-2-Mini checkpoint, with actual site-17 BPD factors.
The same exposed engineering root was used for dose exploration and must not
be included in tournament training or evaluation. Query-output coordinates
and downstream residual coordinates are distinct.

## Native panel outcomes

The first panel removed component 0 with a nominal query L2 dose of 0.1 and
used an equal-dose random source edit. Source visit 17 preceded residual read
visits 29 and 41. The zero sham had exact residual and full-head parity. BF16
cast rounding caused component and random delivered vector errors of roughly
0.057–0.059 L2 at nominal 0.1, and still larger relative errors at the small
0.01 dose. All nonzero arms failed the pre-existing 2% vector check.

An exposed engineering repair selected component 3 because its measured
source write L2 was 23.6647. At nominal L2 8 the signed component and random
main-dose arms met the 2% vector and dose checks. Their small-dose L2 4 arms
missed the vector check narrowly: absolute errors were 0.0811–0.0855 against
an approximately 0.08 bound. The panel therefore remains **ineligible**.
For the signed main-dose arms only, delivered L2 values ranged 7.9953–8.0035;
visit-29 / visit-41 residual response L2s were 10.9308 / 7.4291 and
7.4188 / 6.9434 for component plus/minus, and 2.5980 / 1.5027 and
5.9288 / 6.6275 for random plus/minus. These are measured finite responses
on one selected root, not evidence of improved reasoning or generalization.

The raw archives contain full logits, probabilities, source and target
vectors, signed deliveries, and paired residual responses. `trn08_audit.py`
replays the arrays, their archived hashes, full-logit/probability parity and
reported delivery norms without running a model. Both audit receipts passed.
The supervisor logs include sampled process-tree RSS, CUDA allocated/reserved
at progress heartbeats, GPU memory, and cleanup. The first complete model run
peaked at 4,034,899,968 bytes of PyTorch allocated CUDA memory and
11,350,228,992 bytes of sampled process-tree RSS. The device returned to
zero reported GPU memory after the worker exited.

The intermediate larger-dose attempt and an initial tournament launch each
terminated with Windows native access violation exit code 3221225477 during
the first forward. Their original progress and supervisor logs are retained.
No failure was silently counted as an eligible panel.

## Hosted storyworld development check

One previously exposed oracle-defined Relay Audit world was sent to the documented free
Thinking Machines Inkling-2-Mini endpoint without `max_completion_tokens`.
Four initial responses (belief, code, observed-state action, and
unobserved-state action) completed and matched the exact oracle. Two complete
secret endings were verified: one with the state already observed and one
after an actual model-requested inspection followed by its selected action
and submitted exact code. Seven total wire requests all ended normally. This
is one world with related questions, not four independent roots. The full
redacted wire ledger and per-case oracle results are in `hosted/`. The legacy
sampler source SHA-256 was
`fafac37a66017ea9cabf69f77826226f663cf6214836bd46b722c4851af99653`;
the local orchestration source SHA-256 was
`482573807a7b8b4d54bb74e4a6e62357aa189f31d137eb90241fa0077e121e23`.
No API key or paid fallback is included.

A development tournament requires admitted fresh signed panels, distinct
training and evaluation roots, frozen learned checkpoints, paired scores and
a new root-level EvalMath preflight. The earlier eight-root preflight measures
a different endpoint and cannot substitute for those outcomes.


A second development run used a new payoff configuration: observation cost 2,
safe reward 1, correct reward 9, wrong reward -5. Its switch configuration
and grammar were already exposed; the changed payoffs do not create an
independent grammar or checkpoint. All four related initial answers matched
the oracle, and the two resulting exact-code secret endings completed, including
one after the model chose and received an observation. All seven uncapped wire
requests finished normally. An offline prompt-hash and exact-oracle replay of
all four outcomes passed; receipts are in `hosted-new-payoff/`.
