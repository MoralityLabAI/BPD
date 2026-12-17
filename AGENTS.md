# BPD research-agent instructions

## Research handoff: push and verify before closing the run

Start by naming the authorized repo and branch. For any substantive research
run (including a negative result, a partial result, or a blocker), finish by
committing the shareable work to that branch and pushing it to GitHub. Use a
dedicated research branch if none is assigned. Check the existing branch head
and ownership first; never overwrite another worker's changes or force-push.

Keep the manuscript or report, source/protocol, tests, and replayable receipts
together in a research-family subfolder. Record input hashes, environment,
commands, scope and evidence tier, controls, failed or missing runs, and the
next unresolved decision. Use an immutable manifest with SHA-256 and replay
instructions for large artifacts in already-approved storage. Never upload
credentials, protected cohorts, private raw data, or unauthorized checkpoints.

Before saying the run is done, verify the exact remote commit and bundle path.
The final reply and every downstream handoff prompt must include the
commit-pinned GitHub tree/file URI, the commit SHA, and what was verified
(including separate local, hosted, skipped, and never-run outcomes as relevant).
A local path, an unpushed commit, or a branch-only link is insufficient.
If the chat lacks GitHub write access or build artifacts cannot be shared,
say exactly what is blocked and return a ready-to-transfer bundle and a
bounded handoff. Never claim a push happened unless the remote ref verifies.
The handoff requirement does not authorize merges, new compute spend, sealed
data access, or bypassing branch checks.

The [research workstream index](research/workstreams/README.md) maps PRs and bundles by family.

Before conducting or interpreting a benchmark in this repository, read the
[EvalMath mechanistic-resolution skill](https://github.com/MoralityLabAI/EvalMath/tree/main/skills/evalmath-mechinterp-power)
and run its `scripts/preflight.py` on independent development-unit effects
and matched sham variation.

A useful mechanistic experiment declares an observable *causal* outcome,
physically matched intervention dose, mechanistic minimum effect, independent
unit, controls, multiplicity family, selection exposure and power before GPU
training or a broad readout sweep. Individual tokens, Sudoku cells, loop
iterations, alternative perturbation angles and two checkpoints reusing one
board are repeated measurements rather than new independent roots.

For BPD and LOOPSCOPE use the correct-cell recovery/corruption accounting,
full-head parity, state-radius and actual displacement checks in addition to
future-logit capture. A donor that harms fewer cells than a random control
does not thereby repair clean reasoning. Observational probes and exact
linear-algebraic BPD witnesses belong to different evidence classes from
native model-causal claims.

NC09 Fixed12 scientific confirmation remains **SEALED** after the independent
FC05 calibration completed 59/59 fresh roots and 472 matched shams. Its registered
result is **FULL_TANGENT_CALIBRATION_PILOT_ONLY**. Mean sham-minus-DP12 task NLL
was 0.008083953 nats, with marginal root-bootstrap 95% interval
[0.005644242, 0.010486967], below the registered 0.020 mean requirement.
The independent rootwise 95/95 sham floor is 0.058183573 nats, and pinned
EvalMath returned **REDESIGN_OR_PILOT_ONLY**. Read
`mechinterp/bpd/experiments/nc09_fixed12/full_tangent_calibration_fc05/RESULTS_20261118.md`
and its original evidence receipts before new NC09 work. Preserve all 59 original
root outcomes, the failed first smoke and the separate successful replay audit.
FC05 trained zero scientific confirmation models. Further scientific work needs
a prospective aggregate-null coverage contract and a separately authorized
confirmation release. Earlier FC01, FC02, FC03 and FC04 verdicts stay unchanged.

AMM11's 128 reserved confirmation model roots are **SEALED**.
Its preregistered new 64-model DEVELOPMENT experiment tested
full learned BPD strategy-memory against a **strong analytical
`argmax cosine` donor-displacement alignment rule** at the same
physical intervention dose and identical source-safe first-pass
information budget. The registered PRIMARY gain was only
+1.935pp, Holm-adjusted exact model-root sign p=.004006,
95% model-bootstrap [+0.638,+3.241]pp. The entire interval
fell below the registered +8pp meaningful physical mechanism
minimum. Matched cosine repeatability was 7.42pp and the
corrected EvalMath planner returned `REDESIGN_OR_PILOT_ONLY`.
Only 55/64 models met the preregistered independent teacher/factor
fidelity criteria (required >=56). All failed-fit roots are
retained in ITT scoring. Read
`mechinterp/bpd/experiments/amm11_cosine_transfer/RESULTS.md`,
`AMENDMENT_PRE_DEV_FEATURE_HASH.md`, and the four
`results/` receipt locks. Do not run AMM11 `confirmation`,
construct a release manifest, or treat its nominal root-sign
significance as a meaningfully resolved learned mechanism.
It is a synthetic linear recurrent result with a physically
available first-pass donor displacement reference.

AMM10 is an exploratory **exposed-data analysis only** in
`mechinterp/bpd/experiments/amm10_exposed_dissection/`.
The original AMM09R1 frozen 18-feature strategy-memory policy ranks
six allowed component masks using nine candidate-varying terms,
principally cosine alignment and delayed readout changes. Its
analytical compression was verified on all 8,192 exposed TRAINING
donor cases with zero mask-choice disagreements. Eightfold
root-heldout TRAINING ablation gave 40.14% full-ridge accuracy,
38.51% simple cosine heuristic, and 28.02% ridge without alignment.
On already-scored DEVELOPMENT receipts, frozen memory scored
38.15% and a hindsight best fixed mask per model scored 35.12%;
the descriptive +3.03pp root-bootstrap interval crosses zero.
Read AMM10 `RESULTS.md` and `ANALYSIS_PLAN.md` before interpreting
these selection-exposed results. AMM10 gives no additional
EvalMath readiness and has no root-generation code. Its 19
analysis arms are all reported, including negative controls.

AMM09R1's 128 confirmation roots are **SEALED**. Its separately registered
64-root development study under the accepted CPU recipe measured a
+13.6230pp memory-only advantage over the training-selected pooled mask,
with root-bootstrap 95% [+9.8328,+17.5140]pp and Holm-adjusted root sign
p=1.49194e-6. All development gates passed and 58/64 roots met source
fidelity. Adding noisy local feedback reduced performance by 3.5461pp
relative to memory alone. Read
`mechinterp/bpd/experiments/amm09r_two_slot_memory/RESULTS.md` and its
locked `results/ANALYSIS.json`. The source rejects confirmation generation;
READY grants no release authorization. Preserve every historical cohort seal.

AMM-09's 128 new independently trained confirmation model roots
are **SEALED** even though corrected EvalMath returned
`READY_FOR_CONFIRMATION` for its positive +14.78pp development
effect on constrained two-component BPD actions. The original
`experiment.py.analysis` mislabeled its primary numerator;
the source-preserving `audit_development.py` and
`results/ANALYSIS_CORRECTED.json` independently certify 55
positive, 8 negative and 1 tied root, adjusted p=1.95e-9 and
root-bootstrap 95% [+11.15,+18.66]pp. The original candidate
case bits are archived and SHA-verified.

A cross-host CPU replay changed **27/49,152 TRAIN candidate bits**
and the fitted global policy SHA under identical source hashes.
This is a documented numeric portability failure, not an exact
source replay success. Read
`mechinterp/bpd/experiments/amm09_two_slot_memory/RESULTS.md`,
`AMENDMENT_POST_DEV_ANALYSIS.md` and
`NUMERIC_REPLAY_LIMITATION.md` before new mechanistic claims.
The protocol requires a *separately committed explicit
human-approved release manifest*, which has not been provided.
Do not run AMM09 `--phase confirmation`, fabricate release
approval, or reuse its 128 prospective roots for development.

AMM-08's 128 independent confirmation model roots are **SEALED**.
The preregistered 64-root development study on 6D, rank-three
three-pass trained recurrences found +3.24pp memory-over-local ridge
accuracy, with Holm-adjusted root sign p=.00463. Its paired root
95% interval [+0.66,+5.62]pp falls below the registered +8pp
mechanistic floor, and corrected EvalMath returned
`REDESIGN_OR_PILOT_ONLY`. The 18-feature memory-only policy
chose the full 3-component mask on 99.50% of cases and produced
exactly the same outcomes as a fixed pooled mask. All eight
low-fidelity model roots were retained in the ITT analysis.
Do not run AMM-08 `--phase confirmation`, issue its release
manifest, infer genuine casewise transfer from the nominal root
significance, or reuse the protected cohort. Review
`mechinterp/bpd/experiments/amm08_rank3_causal_memory/RESULTS.md`
and `results/PREFLIGHT.json` before proposing a new test.

AMM-07's 128 independent confirmation model roots are **SEALED**.
Its 64-model development study learned the hidden feedback quality on
59 roots but produced only +0.305pp causal gain above a matched-fit
quality-blind policy. The Holm-adjusted root sign p was 1.0, below
the registered +8pp science floor; the corrected EvalMath planner
returned `REDESIGN_OR_PILOT_ONLY`. An audit-only casewise
oracle headroom of 7.875pp also missed a prespecified veto.
Do not invoke AMM-07 `--phase confirmation` or construct its
release manifest, including from archived pilot receipts. Read
`mechinterp/bpd/experiments/amm07_replicated_feedback/RESULTS.md`
and `AMENDMENT_TRAINING_NUMERIC.md` for fidelity and training
reproducibility audits.

AMM-06's 128 independent confirmation model roots are **SEALED**.
The preregistered 64-root development study measured a +0.81pp
selective-trust advantage over always updating noisy local feedback,
well below the corrected EvalMath 12.5pp independent-root variation
floor, with only 7 accepted roots and insufficient judge-quality
discrimination. The strict planner returned
`REDESIGN_OR_PILOT_ONLY`. Do not run AMM-06 `--phase confirmation`,
construct its release manifest, reuse any protected root population,
or relabel this pilot as a confirmed mechanism. Review
`mechinterp/bpd/experiments/amm06_selective_trust/RESULTS.md`
and the locked `results/PREFLIGHT.json` before new work.

AMM-05's 128-model confirmation roots are **sealed**. Its 64 independent
development models yielded a positive +5.87pp memory-over-local ridge
direction, but the independent-root repeatability variation floor was
+14.06pp, leading the corrected EvalMath planner to
`REDESIGN_OR_PILOT_ONLY`. Do not run AMM-05 `--phase confirmation`,
construct a release manifest from the archived negative preflight,
or reinterpret repeated donor pairs as independent model roots. Refer
to `mechinterp/bpd/experiments/amm05_case_routing/RESULTS.md` and
the source-locked `results/PREFLIGHT.json` before new proposals.

AMM-04's 128-model confirmation cohort is **sealed** after a strict
corrected EvalMath preflight returned `REDESIGN_OR_PILOT_ONLY`.
Its development memory-over-local gain was +3.61 percentage points across
64 independent trained model roots, below the frozen +8pp scientific minimum.
Do not run AMM-04 `--phase confirmation`, pass a fabricated READY receipt,
or repurpose its 128 confirmation roots. Use
`mechinterp/bpd/experiments/amm04_noisy_calibration/RESULTS.md` and
`results/PREFLIGHT.json` to understand the scientific decision.

AMM-03's 128-model confirmation population is **scientifically sealed**:
its 64 independent development roots yielded zero memory-over-local gain
and the source-pinned EvalMath planner misleadingly reported READY from
zero sample variance. Do not invoke AMM-03 `--phase confirmation` even with
its archived READY receipt. Read
`mechinterp/bpd/experiments/amm03_geometry_memory/RESULTS.md` and
`README.md` before proposing new causal-memory transfer runs. Preserve the
source-locked training and development receipts.

The ARG-03-N 168-case protected `test.jsonl` is **strictly sealed**. Preserve
its public SHA locks. Do not open it, pass it as an exclusion file, generate a
replacement with the same role, or run inference against it absent a distinct
explicit authorization and prospective release protocol.

For the current native TRM pilot read:
- `mechinterp/dark_fiber_gyms/fsi04/REGISTRATION.json`
- `mechinterp/FSI04_NATIVE_PILOT.md`
- `mechinterp/dark_fiber_gyms/fsi04/geometry.py`

FSI-04 is a development-only protocol: even 24 fresh S4 roots cannot provide
the required nonparametric 95th-quantile/95%-confidence sham tolerance bound
(59 independent roots minimum for the sample-maximum rule). Block a
confirmation label until a *new* sham calibration and separately sealed
confirmation cohort are registered. Preserve every failed arm and outcome
receipt, including source hashes. Download no pretrained model weights
automatically; native runners require local SHA-locked checkpoints.
