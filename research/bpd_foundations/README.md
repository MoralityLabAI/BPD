# BPD-FDN-01: finite-state axioms, CPU-first TRM gyms

Status: exact finite-domain task audit passed locally; Python compilation passed.
Native TRM fit provided, not executed against a complete checkout in the authoring
environment. No model results, causal claims, calibrated sham floor, or confirmation
eligibility. No existing sealed cohorts touched.

## Aim

Recover a state abstraction E and operation maps rho that explain the *change*
in a computation. Begin with the smallest exact transformation monoids.
The host supplies labels and exhaustive algebra, never model predictions.
The model uses the existing PureSudokuTRM attention H/L recurrence, width 32,
one shared layer, one H/L cycle, two outer steps, CPU FP32, one Torch thread.
No pretrained downloads. Full physical 11-token head is scored; invalid
output tokens count as errors.

| Gym | Question | Exact reachable transformations |
|---|---|---:|
| distinction | Preserve two distinguishable states | 1 |
| unary | Identity, flip, reset; involution, idempotence, order | 4 |
| reversible2 | Independent bit flips and swap | 8 |
| irreversible2 | Copy, erase, interaction with reversible maps | 36 |
| automaton3 | Three-state cycle, permutation, merge and reset | 27 |
| interaction2 | Controlled flip and conditional erase, full four-state monoid | 256 |

The exact solver enumerates closure and checks associativity, transition labels,
and word/input split disjointness. The final row is the complete transformation
monoid on four states (4^4). This is an exact task-domain fact, independent of
any trained network.

## Replay

From repository root, Python 3.10+:

    python -m research.bpd_foundations.gym > /tmp/fdn01.json
    diff -u research/bpd_foundations/exact_audit.json /tmp/fdn01.json
    python -m py_compile research/bpd_foundations/gym.py

Install the repository's existing CPU TRM requirements before optional fitting.
No new dependency for the exact audit. First bounded development fit:

    python -m research.bpd_foundations.gym --gym unary --steps 64 --seed 1260801 --out /tmp/fdn01-unary

The runner accepts the other five names, 1..128 steps and an explicit seed.
Each run saves losses, full query-head logits, targets, predictions, complete
final H/L tensors and model weights, input source hash and capture hash.
Use a new output directory. The runner is a development instrument, not a
confirmation or a causal benchmark. Do not launch broad sweeps on its basis.

## Split and evidence boundaries

All starting states are balanced. Train words have lengths 0..2; development
words length 3. Exact words and token sequences are disjoint. Equivalent
transition tables overlap, deliberately; exact_audit.json reports the overlap.
In the unary gym every transformation is already represented in training, so
only word composition generalization is tested. In the interaction gym 27
development transformations are absent from the training word set. The model
receives the complete word and may recompute from its original input. A fit
does not establish that outer recurrence implements individual symbols.

There is no confirmation roster. Rows sharing an operation word or a model
root are correlated. Independent model seeds and independently constructed
symbol/operation environments are needed for empirical inference. Report
each separately; these exhaustive finite cases are not independent neural
replicates. No empirical pilot effects or matched shams exist yet, so no
EvalMath numerical preflight was run or claimed. Read the EvalMath
mechanistic-resolution skill and freeze a causal registration before any
intervention sweep or confirmation planning.

## Next development milestones

1. Smoke the native import and fit; preserve failures and resource receipts.
   Compare a trained model to exact host oracle and identity baseline.
2. Add a streaming prefix interface and intermediate H/L captures. Hold
   start-state names and operation symbols under counterbalanced relabeling.
   Fit E on train histories only. Evaluate unseen word and transition-table
   groups separately; record same-state cross-history equivalence, operator
   composition defect and exact recovery.
3. Freeze a primary causal contrast: predicted semantic target after a
   state transplant through a fixed continuation versus an equal-displacement
   sham, with recipient input held fixed. Include clean, self, wrong donor
   and random same-dose controls. Require actual full-head parity and
   displacement/radius receipts; count recovered and corrupted cases.
   Check that input recomputation is not masking the effect.
4. Establish a scientifically meaningful effect floor, independent unit,
   matched sham variation and multiplicity family before any broad run.
   Use EvalMath report/preflight on new development effects. Keep all
   discovery-exposed cases and seeds separate from any later confirmation.
5. Only then extend the axioms to finite sets and relational/epistemic
   storyworlds. No GPU allocation or remote model calls required here.

## Local verification

Exact audit and py_compile passed in the authoring container. Exact receipt
SHA-256: 820c4d7b9a32de98da89df28a8a7866cdf3f3c9573f5aaeed55fb741c5a98d43.
Source SHA-256: e7792018dbb5d3fc191d21c9034f86106e669e7441b229f1b2d103708035fe5f.
The full repository checkout was unavailable over container networking;
native integration and hosted CI remain unverified.
