# BPD-T02: native TRM development tournament

Registered recipe date: 2026-12-05. All model roots created here belong to
development. No scientific confirmation cohort is designated or released.
`config.json` fixes the numerical choices below. The committed
`source_lock.json` hashes the runner, its executable dependencies, this protocol,
the workflow and dependency pins. Execution verifies both the hashes and the
committed bytes before generating registered roots.

## Question and scope

How accurately do the four BPD families predict a finite edit's effect on a
small trained native TRM after additional recurrence? Each family receives the
same teacher and permitted discovery corpus. The primary observable is the
change in the complete 11-coordinate output probability vector at every query
position. We compare these predictions on fresh cases at each checkpoint.

The native teacher is `PureSudokuTRM`, with attention, gated MLPs and tied
recurrence. Width is 32, heads 4, tied blocks 1, H/L cycles 1/1 and prefix length
1. One ACT step invokes the block twice. Every teacher has 14,082 parameters.
We train 18 teachers from fresh initialization: two calibration and four
comparison roots for each of Sudoku4, ARC-style grids and storyworld.

The four entrants are concrete references within their families:

| Family | Fitted object | Prediction |
|---|---|---|
| v1 | Original `BPDModel` factors, rank 8 in attention output and MLP down projection | Free native H/L recurrence with fitted factors and zero residual bypass |
| v2 | At most 24 prototypes, a complete finite transition graph and its exact stable quotient | One edited transition followed by clean graph transitions |
| v2b | Original `ResponseModel` with two edit doses, context, quadratic dose terms and a horizon term | Direct finite-response regression |
| v2c | Original eight-component `OperatorDictionary` plus a fitted probability readout | Learned shared rank-one operator composition |

v1 uses SVD initialization, AdamW at 0.003, 64 updates of eight discovery
edges, gradient clip 1 and a state-plus-full-head reconstruction objective.
All rank components are active. Learned CI gates are absent. The copied native
weights outside the two selected matrices remain frozen. The immutable BPD
wrapper still computes its dense residual internally; its multiplier is zero.
Retained native tensors are reported separately from trainable factors.

v2's quotient is exact for its constructed finite graph. Nearest-prototype
construction approximates the native system. Distinct probability readouts can
prevent any quotient reduction, so prototype count, quotient count and graph
approximation diagnostics are part of the results.

v2b fits ridge 0.001. Its fitted horizon values are 1, 2 and 4. v2c uses 64
updates, learning rate 0.01 and group penalty 0.0001. Its readout is fitted on
the permitted discovery probabilities. v2c trains a surrogate mechanism;
the teacher's architecture and objective are shared with the other entrants.
All paths run freely after the initial observed state, including at unseen
horizons. No future teacher state reanchors an entrant.

## Rebuilding the old gyms

We reuse DT02's task generators and native architecture, with DT03's corrected
task contracts. Historical source, receipts and cohort seals remain intact.

Sudoku4 uses six blanks, a loss on blank cells, and canonical puzzle groups.
Digit renaming, row/column band symmetries and transposition determine a
seed-independent group hash. Buckets 0–5 train the teacher, 6–7 supply discovery
and 8–9 supply evaluation. Every generated candidate and admission decision is
recorded. Canonical siblings cannot cross these boundaries. Scoring reports
blank accuracy, clue preservation, legality and whole-board exactness.

ARC inputs include three demonstration pairs and the query, totaling 127
tokens. The local adapter maps the historical end marker 11 to token 0, which
fits the native embedding's legal range 0–10. Query output positions are
109–124 before the prefix. Training and discovery use `flip_h` and
`recolor_1_2`; evaluation uses `rotate_180` and `fill_zero`. Training targets
use colors 0–2, while color 3 appears in evaluation targets and public
demonstrations. We disclose this program and color shift when reporting exact
grids and cell accuracy.

Storyworld uses the corrected reachable public policy to supervise all 12
steps. The encoder preserves day units/tens and public horizon; it excludes
the hidden gate. World roots have disjoint IDs, while expert trajectories have
the same 12 public states across roots and splits. Action-label accuracy
therefore measures fitting these public snapshots. Separate episodes execute
the model's own actions for all 12 steps before the host reads the ending.
Episode roots remain repeated observations within each trained model root.

Teachers receive 64 AdamW updates at 0.004, batch size 16, gradient clip 2,
with supervision at ACT depths 2, 4 and 6. A fixed pool of 128 cases is cycled
to produce 1,024 supervised case exposures. This changes DT02's fresh-case
sampling on each update. The changed input/loss/split contracts also prevent
interpreting old-to-new task differences as the effect of one isolated fix.
No outcome-based checkpoint selection occurs. Every trained root is retained,
including teachers that fail to solve their task.

## Physical edits and observable

The intervention boundary is ACT depth 2 with phase fixed at an outer-loop
boundary. Complete state includes the input embedding, H and L. A fixed
Gaussian projection maps their concatenation to 16 coordinates; discovery
means/scales normalize these coordinates, with scale floor 0.05. A constant
coordinate gives width 17. Projection matrices and fitted normalizers are
saved. Initial native state supplies context to all entrants; v1 also retains
the full frozen native recurrence described above.

There are four nonzero actions: component plus/minus and random plus/minus.
Each action displaces the complete H/L state by global L2 0.5, with 20% of
squared displacement in H and 80% in L. Prefix displacement is zero.
Component directions use left singular vectors of the trained attention output
matrix. H displacement is projected into the kernel of the full 11-output
head. Random directions share that protected span, match H/L energies, and
are orthogonal to the component direction in each state. The sign reverses
the same physical vector. Directions and dose are fixed without a search.

Audit every case for delivered displacement, H/L state radii and immediate
probability parity across all positions and all 11 head coordinates. Maximum
parity error must be at most 1e-6; dose error must be at most 5e-6. A failed
physical audit preserves the attempt and prevents complete native admission.

Random controls match physical dose and the protected span. Their signed
future Jacobian response is unmatched. This limits any mechanistic null
interpretation. We therefore also compute the exact directional Jacobian of
every future probability coordinate through the native recurrence. This host
control has privileged derivative access and runs after entrant predictions
are committed. Its costs are separately recorded.

The target is edited minus clean full-head probability. A zero-effect predictor
measures signal strength. Target RMS and each family's gain over zero accompany
MSE, since recurrence can erase the edit. Task changes record correct-cell
recovery and corruption separately, including blank cells for Sudoku.

## Discovery, sealing and scoring

Each root supplies 12 discovery cases. Five paths per case (clean and four
edits) run four ACT steps, giving 240 transitions. Each edit occurs once at
the first step; subsequent actions are clean. Response regression sees
continuations 1, 2 and 4. No discovery case uses the evaluation split.

All adapters finish fitting before 16 evaluation cases are generated. Raw
case IDs and dependency group IDs must be disjoint from teacher training and
discovery. The public story-state repetition remains disclosed above.
Every entrant predicts four edit actions at continuation horizons 4, 6 and
10, corresponding to absolute ACT depths 6, 8 and 12. Predictions and learned
checkpoint hashes are written to an immutable commitment before any future
evaluation rollout or Jacobian control is called. The commitment hash is
checked again after targets are captured.

The primary score averages squared probability-effect error across all query
positions and all 11 coordinates, then equally across cases, actions and
horizons within a root. Model roots receive equal weight. Four comparison
roots supply each task's descriptive table, with 768 rows per family per task.
Calibration roots stay outside that score. We show horizon-specific scores,
zero and Jacobian controls, root ranges and marginal root bootstrap intervals
(5,000 resamples with a fixed seed). Every comparison among the six family
pairs within each task is reported, for a declared family of 18 contrasts.
No scientific winner or confirmatory significance claim is issued.

Failed fits or predictions receive loss 4, the maximum bounded-vector MSE,
and stay in the planned denominator. An unavailable teacher target creates an
explicit failed-root artifact and blocks a complete comparison, since no
replacement target can be invented. Failed attempts are never replaced by new
roots. Partial training counts are retained by the adapter exception ledger.

## Preflight and limits

Before comparison roots run, the pinned EvalMath planner consumes measured
effects from each task's two independent calibration teachers. For each family
pair, the effect is right-minus-left MSE divided by four. A within-root random
sign discrepancy supplies physically matched variation: the difference between
the pair's plus/minus gains divided by eight. The exact conversions are in the
saved planner inputs. These signs do not establish a calibrated causal null.

The prospective meaningful difference is 1e-6 MSE, planning target 1e-5 MSE,
and measurement resolution 1e-12 MSE. EvalMath receives these quantities
divided by four. Its hypothetical confirmation-size field is four, solely to
show the resolution of this compute budget. `heldout_sealed` is false.
No confirmation roots are generated. Two calibration roots cannot establish
the required 95th-quantile/95%-confidence sham bound; the bound and estimated
power stay explicitly unresolved in the tournament plan.

The expected `REDESIGN_OR_PILOT_ONLY` verdict permits this bounded development
comparison and authorizes no confirmation. Both the complete planner input and
output are preserved. Historical sealed cohorts are never opened or reused.
Engineering tests use separate fixture seeds and at most two training updates;
they verify execution contracts without choosing settings from task outcomes.

## Costs and reproducibility

The same upper allowances apply to every entrant. Calibration and comparison
costs are both counted. Actual expenditure can differ. Per-root caps are
100,000 training-example exposures, 16,384 host labels, 100,000 forward units,
1,000 backward calls, 128 optimizer updates, four intervention candidates,
zero dose-search rollouts, one hyperparameter recipe, 1,800 seconds and 4 GiB
peak process memory. Fitted adapter capacity is capped at one million values.

`model_parameters` is the common teacher size, 14,082; `adapter_parameters`
counts the largest fitted surrogate plus 32 normalizer values. The immutable
teacher copies retained by v1, fixed random projection storage and finite graph
storage are separately visible in checkpoints and summaries. Equal allowances
do not imply equal architecture size or equal FLOPs.

Forward units count native physical block invocations per example plus explicit
surrogate transition/response evaluations. Source ledgers distinguish their
types, embedding/head calls, native teacher training and family fitting.
Training exposures include teacher cases, shared discovery rows, repeated
gradient-fit rows and the v2c decoder's fit rows. Peak RSS is the conservative
whole-process high-water mark; it cannot isolate one family's memory. Host
targets, full task grading and privileged Jacobian controls remain evaluation
overhead, separate from entrant fitting/prediction budgets.

CI uses Python 3.12, NumPy 2.3.5, CPU Torch 2.5.1, one Torch/BLAS thread and
deterministic algorithms. The environment's installed dependencies are archived.
Teacher and fitted checkpoints, native discovery edges, projection/corpus
arrays, per-case predictions/targets, physical audits and source hashes are
uploaded for every attempt. Exact floating-point portability is assessed only
if a separately labeled replay is performed.
