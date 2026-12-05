# BPD-T02: the old task gyms with native TRMs

BPD-T02 trains small attention TRMs on Sudoku4, synthetic ARC-style programs,
and the public storyworld. Four method variants learn from each teacher's
discovery trajectories and predict how a fixed physical edit changes its later
probabilities. The experiment has a development scope. Its registration is in
[PROTOCOL.md](PROTOCOL.md), with numerical settings in [config.json](config.json).

The [completed CI results](RESULTS.md) compare all four references and the zero
and native-Jacobian controls. All 18 registered teachers completed; the
repository preserves per-case numerical outcomes and an offline audit.

## Historical sources and corrections

| Historical source | What BPD-T02 uses | Current scope |
|---|---|---|
| [DT01 task gym](../../mechinterp/bpd/experiments/depth_steering_gym/README.md) | Exact Sudoku and synthetic ARC generators, host storyworld transitions | Three bounded tasks with host-owned labels |
| [DT02 CPU teacher study](../../mechinterp/bpd/experiments/depth_steering_gym/RESULTS_CI.md) | Actual `PureSudokuTRM`, width 32, four heads, one shared block, one H/L cycle, 64 AdamW updates, supervision at depths 2/4/6 | Fresh model roots and saved neural checkpoints |
| [DT03 review and task contracts](../../mechinterp/bpd/experiments/depth_steering_gym/DT03_REVIEW.md) | Canonical Sudoku groups and blank loss, public ARC demonstrations, terminal-reachable story policy, output-side singular vectors | Corrections are applied locally while archived sources remain frozen |
| [Repair portfolio](../../mechinterp/bpd/experiments/repair_portfolio/RESULTS.md) | Provenance, resource accounting, and separate recovery/corruption reporting inform the protocol | Its width-16 dense router and search policies remain a separate historical experiment |
| [LOOPSCOPE-02 native TRM implementation](../../mechinterp/loopscope02/scripts/trm_sudoku.py) | Attention, recurrent H/L updates, embeddings, and physical LM head | Weights are initialized locally for the 14,082-parameter model |

DT02 reported zero exact Sudoku and ARC solutions among 64 evaluation cases per
root at both depths 8 and 12. Story action classification reached 61/64 and 59/64,
while terminal success was 0/16 for each root. Those outcomes stay in the
[historical results](../../mechinterp/bpd/experiments/depth_steering_gym/RESULTS_CI.md).
The new loss, inputs, splits, and example reuse make BPD-T02 a corrected study
with its own comparison. The pretrained 7M Sudoku checkpoint and official
ARC-AGI-1 datasets sit outside its scope.

| Task | Teacher inputs and supervision | Evaluation details |
|---|---|---|
| Sudoku4 | Six blanks per uniquely solvable board; loss covers blank cells | Canonical group SHA buckets separate train 0–5, discovery 6–7, and evaluation 8–9 across every model root; report blank accuracy, clue preservation, exact boards, and legality |
| Synthetic ARC-style | Three public demonstration pairs and a marked query occupy 127 tokens; local end token maps 11 to 0 | Train/discovery programs are `flip_h` and `recolor_1_2`; evaluation uses `rotate_180` and `fill_zero`, whose color 3 has no teacher-training target examples |
| Storyworld | Sixteen public-feature tokens, a corrected expert policy, and 12 snapshots per complete episode | World roots stay in one split; public expert trajectories repeat across roots. Closed-loop evaluation runs the model for 12 actions before host ending disclosure |

The story encoder excludes the hidden gate and world ID. Every hidden gate can
be satisfied by the same public plan, so this task measures control and policy
execution. Discovery contains the public snapshots that recur in action
evaluation; episode trajectories show what happens when the model chooses its
own actions. Each task exposes its source identities and limitations in saved
metadata.

## The four variants

| Family | Executed adapter | What it fits |
|---|---|---|
| v1 | [v1_adapter.py](v1_adapter.py), using the existing `BPDModel` | Rank-eight dictionaries for native attention `o_proj` and MLP `down_proj`, with all components active, residual coefficient zero, and a frozen remaining backbone; this reference has no learned CI router |
| v2 | [surrogates.py](surrogates.py), `QuotientSurrogate` | A graph of at most 24 projected prototypes, action transitions, and a stable observable quotient; exact quotient identities refer to this finite graph |
| v2b | [surrogates.py](surrogates.py), `ResponseSurrogate` | Ridge prediction of finite probability effects from state features, signed edit doses, and a linear horizon term |
| v2c | [surrogates.py](surrogates.py), `DictionarySurrogate` | Eight learned operator components for projected transitions, with a fitted probability decoder and 64 optimizer updates |

Each model root supplies one frozen teacher and a shared discovery corpus. The projected
variants use 16 fixed random features of the complete input embedding, H state,
and L state, followed by discovery-fitted normalization and a constant feature.
The v1 reference continues through its fitted native recurrence. These are the
registered implementations for this study; their results describe those concrete
choices within the broader version families.

## What gets compared

Each task uses two calibration model roots and four comparison roots, for 18
new teachers overall. A teacher sees a fixed pool of 128 training cases over
64 updates of 16 cases: 1,024 case exposures. DT02 generated a fresh batch on
each update. Here, each root also receives 12 discovery cases and 16 evaluation
cases, with fixed fit settings throughout.

Edits occur after outer depth 2. A component direction comes from left singular
vectors of the trained attention output weight. Its H displacement lies in the
kernel of the full LM head; the L displacement can alter later recurrence.
Positive and negative component edits are compared with positive and negative
random-direction edits at the same 0.5 total H/L displacement. H carries 20%
of the displacement energy. The random directions share this energy allocation
and protected span. Their signed future Jacobian response remains unmatched.

Adapters fit continuations of 1, 2, and 4 outer steps. Scoring uses 4, 6, and 10
steps, corresponding to total depths 6, 8, and 12. Predictions are committed to
disk before the host computes evaluation futures. The target is
`edited_probability - clean_probability` across all 11 vocabulary outcomes at
each task query. Mean squared error is averaged within each model root before
roots are compared. Zero-effect and privileged local-Jacobian predictors supply
separate host baselines. The runner also records recovered and corrupted task
cells, complete-head parity, actual edit displacement, and state radii.

Six family pairs within each of three tasks define 18 registered contrasts.
The pinned EvalMath planner receives independent calibration roots. Four
comparison roots per task and the available sham controls leave the scientific
verdict at `REDESIGN_OR_PILOT_ONLY`; `matched_sham_floor` is explicitly
uncalibrated and `estimated_power` unresolved. Rankings are descriptive, and
all failed adapter predictions receive the common worst-case loss of 4.

## Run and inspect

The [CI workflow](../../.github/workflows/bpd-trm-tournament.yml) uses Python 3.12
and pins CPU dependencies in [requirements-ci.txt](requirements-ci.txt). From
the repository root, installation and contract tests run with:

```bash
python -m pip install -r tournament/trm_ci/requirements-ci.txt
python -m unittest tournament.tests.test_harness -v
python -m unittest discover -s tournament/trm_ci/tests -v
```

The runner checks the committed `source_lock.json` before training. Each output
directory must be new. One command executes a task's two calibration and four
comparison roots:

```bash
python -m tournament.trm_ci.runner --task sudoku4 --output runs/bpd-t02/sudoku4
python -m tournament.trm_ci.runner --task arc_style --output runs/bpd-t02/arc_style
python -m tournament.trm_ci.runner --task storyworld --output runs/bpd-t02/storyworld
```

Each task directory retains its execution manifest, source lock, EvalMath
inputs/results, common plan, family receipts, score, and summary. Root folders
hold teacher checkpoints, training accesses, discovery data, fitted adapters,
prediction commitments, full per-case task predictions, physical audits, and
failure receipts. `teacher_metrics.json` includes story episodes when applicable.
The configuration creates development roots and leaves archived cohorts intact.
