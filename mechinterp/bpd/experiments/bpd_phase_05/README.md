# BPD-PHASE-05: one-hop graph-context selection

**Development effect gates passed; scientific verdict REDESIGN_OR_PILOT_ONLY.**
Adaptive unsealed CPU experiment using the three frozen routing-biased synthetic
checkpoints from PHASE-02b. No production BPD/Inkling checkpoint, GPU training,
Lean or confirmation run. Prior branch head 95c7a340f4f957097ffad454867ee543cfa1b8d4.

## Design

Each checkpoint uses 768 calibration, 192 development and 512 readout graph
roots; offsets 13/14/15 were frozen before generation. Readout IDs are disjoint
across checkpoints, and within-checkpoint splits are disjoint from previous
experiments and training IDs. There are 1,536 fresh readout roots and 3,072
root-dose cases, with repeated doses nested within roots and roots nested within
three trained models. The exact six signed PCA axes and L2 dose from PHASE-04
are reused per checkpoint; a seventh zero action supports abstention only.
Noise fractions 1.5 and 2.0 use the original PHASE-04 scale. Independent new
random noise directions are held fixed within each graph root across doses.

Each candidate is scored by a separate fixed-penalty ridge head trained on
terminal correctness of calibration interventions. The blind feature set contains
candidate-edited h4 and next query attention; the context set adds the graph's
one-hop destination distribution, attended self-loop mass, successor-value norm
and destination entropy. Shuffled training/readout context is matched in feature
dimension and architecture; the inference-only permutation control tests the
frozen context policy with another graph's memory. Fixed, random and zero edits
are additional controls. Graph-memory features do not contain a supplied goal,
clean readout activation, future rollout or symbolic path solve. The observed
state and graph are available at inference. The oracle uses readout labels and
is a privileged ceiling, not a policy. Exact reversal uses unequal dose and
privileged noise. Abstention uses predicted improvement >=0.05 and is reported
separately from the forced same-dose comparisons.

## Results

All six conditions satisfy the competence/opportunity gate. Baseline 2,586 of
3,072 terminal predictions correct (84.18%). All forced policies preserve all
3,072 clean terminal predictions.

| Policy | Repairs | Harms | Net |
| --- | ---: | ---: | ---: |
| Context | 113 | 12 | +101 |
| Blind | 58 | 44 | +14 |
| Shuffled context | 50 | 32 | +18 |
| Fixed fit-best | 37 | 42 | -5 |
| Random | 44 | 56 | -12 |
| Permuted context at inference | 66 | 64 | +2 |
| Gated context | 109 | 11 | +98 |
| Privileged bank oracle | 141 | 0 | +141 |
| Exact noise undo | 486 | 0 | +486 |

Context gains 3.288 pp versus zero and 2.832/2.702/3.451/3.678 pp versus the
four registered primary comparators (blind/shuffled/fixed/random). All four
exceed the frozen 2 pp descriptive floor. Net repair counts by checkpoint are
42/36/23 (each out of 1,024 root-dose cases); all exceed zero. Clean safety
passes. The context policy recovers 113/141 available bank repairs (80.14%),
with 12 harms, and the gated policy achieves 98/101 of the net gain at 59.18%
coverage. This is evidence for useful one-hop task context in this synthetic
family under controlled noise, not a general model-causal mechanism claim.
The graph contains the relevant transition structure by construction, and the
positive result may depend on the pointer-lookup inductive bias.

## Resolution and replay

Read BPD AGENTS.md (blob 5ac0ac8e066ed949485a7b14d287229eacc51236) and the
EvalMath mechinterp-power skill. Before generating new roots, the exact upstream
preflight.py (blob 0ff062f76f5534d9f18425f986ae3e750397f50c) returned strict
exit 2 on PHASE-04 checkpoint effects (secant minus random) and random versus
shuffled-policy variation. The latter is an available proxy sham, with unequal
selection distributions; it cannot establish a calibrated null. Three model
units, mean -0.716 pp, observed worst sham 0.781 pp, no 95/95 sham upper
quantile, unverified independence, and unsealed readout. Scientific minimum
2 pp, four planned comparisons, hypothetical 64 confirmation units, target
5 pp. Conditional normal planning estimate seven model units, with an exact
sign-test minimum of seven; no confirmation is authorized. New positive
within-checkpoint outcomes do not resolve model-level generalization or sham
calibration. Reported comparisons are descriptive, without p-values.

Run `python preflight.py --pilot pilot.json --out preflight.json --strict`
(expected exit 2); `python run.py` with adjacent PHASE-02b/02c, PHASE-03 and
PHASE-04 archived checkpoint/trace directories; `python audit.py` independently
refits candidate heads using augmented least squares, checks the chosen actions,
root identities, archived bank parity, doses, replayed terminal predictions,
clean safety and packed paired outcomes. Audit passed 6/6 conditions. The
same feature implementation is used in the audit; dev aggregate diagnostics
are not independently refit, and no hosted replay was performed. Actual CPU
runtime 2.514 s; peak RSS 443232 KiB. Preserve local traces before regeneration.
Packed outcome bits are little-endian; each condition has 512 bits per arm,
plus seven candidate-bank bitsets. The local ZIP contains the binary trace
arrays; Git includes the text runner, protocol, paired bits, receipts, audit,
preflight and checksums. PHASE-02/03/04 local archives remain dependencies for
frozen replay, since checkpoints and historical arrays are not in Git.

Next: freeze a new model-level development study using independent training
seeds and matched repeated sham context permutations per checkpoint; include
an analytical graph-local routing control, an explicit graph-only control and
an unseen generator family. Establish whether learned context adds value over
simple graph heuristics before allocating any sealed confirmation cohort.
