# TRN-05: supervised loop-aware atlas-conditioned token translator

This experiment finally fits a token lens, rather than only fitting a clean
semantic probe or testing a fixed intervention direction. It reuses a frozen
native output head. The same trainable translator is used at all three
post-loop reads. Only the current activation and the declared visit enter
the lens at inference. All oracle and causal labels are offline.

## Label and model contract

The structured Relay Audit planning extension emits final action tokens
S/G/I (IDs 0-2). In an E2 action question the unspoken intermediate is the
inferred outer parity (IDs 3-4); in E3 it is the code in printed relay-chain
order (IDs 5-12). Code/parity queries also occur in teacher training so these
are actual native vocabulary coordinates, but lens evaluation uses action
queries only. No teacher-generated intermediate token is in the prompt.
The three graphs are variable-renaming variants of the same chain grammar,
not unrelated reasoning families. Graph 2 is withheld from map and lens fits,
but taught to the teacher. Structured input is not natural-language Inky.

One teacher, 32 hidden dimensions, three tied attention passes, a unified
13-token head, 2,000 AdamW updates. Action and direct intermediate-query
competence must reach 90% overall and every represented graph/stage/query
and action class on separate public contexts. Wrap the trained query weight
with the original SVD-initialized TiedComponentLinear (12 factors).
This is not behavioral factor training.

## Map construction

24 map-discovery roots with four cases each, graphs 0 and 1. At source query
call 0 measure signed actual component removal-direction and matched random
source edits, with zero sham and smaller-dose centered differences, at later
residual calls 1/2/3. Reuse TRN02 transport and raw replay contracts. Fixed
source dose .05 and largest supported clean-write component per case. One
shared clean-trained TopK6 SAE across read visits, train-only exact
intermediate-token probes in sparse coordinates.

For each visit t, compute the root-weighted response cross-moment with
unit-normalized delivered residual responses and two separately RMS-scaled
blocks: measured native final-action probability delta and finite change
in the SAE-decoded intermediate-token distribution. Their semantics differ;
we do not equate them. The leading rank-four left span is Q_t. The learned
descriptor C_t regresses the standardized projected response on the two
blocks of finite effects. Joint random-source maps get precisely the same
labels, code, contexts and physical edit budgets. Clean supervised and
SAE controls use their clean-label maps; native-only uses response SVD and
a native-effect descriptor. See loop_lens.py for exact normalization.

## Actual shared training

Every arm gets all of the standardized current residual h, four extra map
coordinates z_t, z_t C_t, and the same visit one-hot. A shared trainable MLP
predicts a bounded residual correction and an auxiliary native-effect vector.
Its correction is read through the frozen teacher's actual native head,
with full-vocabulary cross entropy against the exact intermediate token.
The residual correction cap is 2 times clean L2; this is a lens translator,
not a native intervention. The same trainable parameter count and optimizer
recipe apply to each arm. The aux loss fits the observed signed final-head
probability difference on paired h and h+r, normalized by measured RMS
with a noise floor. It does not assign invented intermediate labels to edits.

Ten fixed arms: plain trained raw/PCA translator; clean supervised map;
SAE (actual selected sparse feature values); native-only BPD response;
joint BPD-SAE; equally supervised joint random-source; joint no descriptor
(same basis); joint visit-shuffled descriptor (same basis); two random
residual basis controls with clean-label descriptors. All have raw residual
access, same map discovery data availability, identical supervised labels
and auxiliary finite-effect samples. The map ablations are crucial because
a supervised translator could use raw residuals and ignore the atlas.

Train every arm for 240 optimizer updates, batch 32, two paired lens seeds,
on nested 8 and 32 new labeled training roots, four cases per root. All
arms already share 24 labeled map roots; report incremental label budget
and construction cost, not absolute 8-shot performance. Freeze every
checkpoint, map and roster before generating evaluation. Evaluate on 24
new contexts of seen graphs and 24 new contexts of graph 2, all action-only.
Report per-visit, per-stage, exact top-one intermediate accuracy and
full-vocabulary NLL. Same-activation direct head and actual full-sequence
native suffix replay (parity checked) plus their standardized blend are
diagnostic baselines for this toy teacher, not the official coda code.
Primary contrast fixed at low incremental budget, held-out graph,
joint BPD minus equally supervised random-source. Average seeds, cases
and visits inside generator root. EvalMath planner is run on root-level
readout effects and random-map exploratory variation; no native causal
mechanism or confirmation claim, no sealed confirmation allocated.

## Native handoff

Use actual transport banks built from the already-loaded Inkling checkpoint
and verified native component/factor identity. Restrict the pilot bank to
RAM-safe dimensions/row count; the existing transport archive limits still
apply. Provide actual intermediate native single-token IDs verified against
the exact tokenizer, and a fixed global monitor roster of at most 64 native
token IDs for auxiliary head effects. fit_maps accepts train-only
audited bank arrays and exact evaluator case-label mapping. Freeze
label/monitor rosters, site order, source and factor identities. Do not
expose evaluation labels or use per-question candidate option lists as
inputs. For all arms call fit_arm with the actual frozen norm/unembedding
wrapper and clean lens-training activations, same signed finite-effect
data, same batches. Use head_dtype and device appropriate for native
weights, validate full-head parity, avoid duplicate checkpoint loading.
Save all map buffers, translator weights and provenance. Use a distinct
calibration/evaluation process to check actual frozen identity and no
root/prompt/token exposure; the generic numerical fit functions do not
independently attest custody of caller-provided native arrays. Full vocab
CE can be expensive; measure peak RAM/VRAM and use a bounded batch. No
automatic weight downloads or contest entry. Qualification for Phase 2
requires current organizer rules and official NDIF smoke and fresh
matched comparison against the accepted coda/logit blend.

Run from tournament/storyworld_sae with repository root in PYTHONPATH:
    python -m unittest phase2.test_loop_lens -v
    python -m phase2.loop_lens_fixture --out runs/trn05

All data are public generated development fixtures; old seals unchanged.
