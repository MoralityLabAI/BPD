# LENS-CAT-02: supervised reversible lens and tied-loop retraining gym

The first CI learning pilot uses an explicit finite semantic domain: eight
states and six permutation instructions, grouped as three inverse pairs.
Each word root contains all eight starting states. The model receives the
start state and one instruction per recurrent tick. This is an exact
semantic-to-physical alignment by construction. The model does not execute
the oracle permutation internally; it learns dense action-conditioned
tanh maps and a terminal classifier. This task is one structured grammar,
not a native Inkling or BPD/SAE mechanistic result.

Pretrain three independent 24-dimensional teachers for 144 terminal-only
updates across depths 1–4. A separate engineering prototype found later
budgets saturated longer-depth accuracy, so the fixed earlier budget is an
explicit design choice. Different seeds and word rosters are used here.
Fit a shared bounded residual translator through each frozen native head,
on exact states at every tick of distinct depth-8 and depth-12 words.
The forward lens uses CE, the reversible lens adds .25 symmetric KL
between the actual successor distribution and the exact transported
predecessor distribution. Both receive identical labels, examples,
initialization and optimizer steps. Forward lens still computes the
consistency diagnostic, but its training coefficient is zero.

Freeze both lenses and the teacher. All retraining arms update the same
672-parameter action-conditioned rank-four delta (one shared left matrix,
six right matrices, reused at every visit). The final answer CE and
regularizer are common. Eight arms: task-only, task-only alternate batch
seed (exploratory sham), forward lens, forward lens plus actual edge loss,
reverse-trained lens, reverse-trained lens plus edge loss, reverse-trained
lens with visit weights calibrated from positive shared-parameter gradient
cosines, and the same weights reversed as a shuffled-credit control.
Local semantic CE weight .25 summed with normalized visit weights;
edge consistency weight .10 averaged over all edges. Same batch size,
adapter initialization, 64 optimizer updates, same transition evaluations
per update. Extra lens computations differ. Calibration and lens fitting
are shared preparatory costs, not claimed to be zero-cost.

All arms use the exact replay adjoint with interval three. Adjacent-state
edge loss e(h_t,F(h_t),t) is differentiated in the same local VJP as the
transition; both endpoints contribute, including any explicit parameter
dependence. The engineering tests compare this edge pullback to full-tape
PyTorch, and first-step full-tape parity is checked in every actual
adapter fit. No backward neural inverse. Frozen lens parameters remain
differentiable through their inputs. No trainable teacher parameter copy
per visit. Report actual replay state slots separately from process
memory or autograd workspace.

Gate recorded before adapter evaluation: teacher depth-4 qualification
accuracy >=.8, both lenses intermediate accuracy >=.7 on separate depth-8
qualification roots. CI runs all fixed diagnostic arms even if a gate
fails, preserving failures; a failed gate forbids using the result as
qualified native guidance. Calibration uses 12 separate depth-8 words,
and computes actual per-visit lens/terminal gradient cosine through the
shared adapter at initialization. Positive mean cosines normalized to
sum one; uniform fallback is recorded. These weights are frozen before
training and never adapted to evaluation outcomes.

Each teacher's adapter training has 32 fresh depth-8 roots. Freeze every
fit before generating four 24-root evaluation sets: depth 4 retention,
depth 8 same depth, depth 16 primary transfer, and depth 24 stress.
All starting states are nested in word root, all model seeds share words,
same instruction library throughout. Independent forward and inverse
oracle verification; word signatures disjoint across roles, but
equivalent group elements/grammar can recur. All populations are exposed
development. Primary contrast reverse_edge minus task_only on depth16
actual terminal accuracy; +5 pp floor. Other contrasts: reverse vs
forward, edge vs no edge, aligned vs reversed credit, retention. Both
frozen lenses are rescored on all updated models; lens satisfaction is
secondary. Exact final task predictions use the teacher head alone.
No selection from evaluation. EvalMath planner counts 32 arm-vs-reference
choices across four populations; independent unit is a word root with
seeds nested, independence unverified, no sealed confirmation, alternate
batch sham is exploratory. Keep all null results.

Run from tournament/storyworld_sae with repository root in PYTHONPATH:

    python -m unittest phase2.test_lens_adjoint phase2.test_lens_edge -v
    python -m phase2.lens_retrain_gym --out runs/lens-cat-02

CI saves the complete registration, frozen teachers/lenses/adapters,
credit receipts, exact target/logit arrays and all root-level scores.
No native model optimization or competition submission is represented.
The native follow-up must qualify real task semantics, the packed-weight
backward path and frozen lens reliability on new local Inkling captures.
