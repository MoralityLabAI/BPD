# LVMI01 results: causal intervention training with exact Lean certificates

Date: 2026-12-09. Registration was published before calibration at
[`c17db6ea834b9f75399c4be4ca99e547b5ad939e`](https://github.com/MoralityLabAI/BPD/tree/c17db6ea834b9f75399c4be4ca99e547b5ad939e/research/lean_mechinterp/lvmi01).

## Observed result

All six causal-IIT models, covering both architectures and seeds 0, 101 and
202, satisfy the entire finite task and intervention contract. Lean checked
their exact exported integer programs. The six corresponding CEGIS models
also pass. Every final model in every treatment solves all eight clean inputs.
The remaining 18 models have Lean-certified intervention failures.

The main development results use seeds 101 and 202. Seed zero supplied the
separate calibration run. Each table entry aggregates two model roots with
eight clean cases and 64 donor pairs per root.

| Training treatment | Untied clean | Untied intervention | Tied clean | Tied intervention |
|---|---:|---:|---:|---:|
| Task loss | 16/16 | 68/128 (53.125%) | 16/16 | 64/128 (50%) |
| Intermediate-state supervision | 16/16 | 64/128 (50%) | 16/16 | 72/128 (56.25%) |
| Causal interchange training | 16/16 | 128/128 (100%) | 16/16 | 128/128 (100%) |
| Shuffled correspondence | 16/16 | 64/128 (50%) | 16/16 | 74/128 (57.8125%) |
| Causal training plus certificate feedback | 16/16 | 128/128 (100%) | 16/16 | 128/128 (100%) |

The untied model has 197 trainable parameters; the tied model has 101. Both
have two block visits, identical initial block/head values for a given seed,
and the same 400-step budget. Weight tying changes capacity in this comparison.

## Counterexample feedback outcome

Each of the six CEGIS midpoint certificates contained zero task errors and zero
intervention errors. Consequently all case weights stayed at one. Every final
CEGIS model is byte-identical to its corresponding causal-IIT model.

This pilot establishes the working checkpoint/export/proof/admission path.
Its CEGIS comparison reports zero added effect. The next feedback experiment
needs a harder contract or a prospectively chosen earlier checkpoint that
produces verified errors. The existing outcome remains archived.

## Proof scope

The task has three Boolean inputs `(a, b, nuisance)` and requires `a XOR b`.
The intervention replaces the first coordinate of the query token after the
first block with its donor value. The required output is `donor.a XOR base.b`.

The model uses fixed uniform attention (`Q = K = 0`) with learned OV weights,
residual ReLU MLPs and explicit integer floor arithmetic. The certificate
contains the literal trained parameters and complete evaluator. Lean checks
first-visit hidden states before checking all eight clean logits and all 64
intervention logits. Exact wrong-set theorems preserve failed candidates.
Successful contracts quantify over every Boolean input or input pair.

These proofs cover the exported integer model at exactly two visits. The
float64 trainer uses straight-through gradients. Its execution agrees with the
integer evaluator on every checked finite case; that bridge is measured.
Optimizer correctness, full softmax attention and arbitrary loop counts remain
outside this certificate's scope.

## Evidence and verification receipts

| Item | Recorded outcome |
|---|---:|
| Training runs | 30 |
| Paired initialization seeds | 0, 101, 202 |
| Task families | 1 |
| Optimizer steps | 12,000 |
| Final models admitted under both exact contracts | 12 |
| Final models with exact certified failures | 18 |
| Kernel-checked certificates including six midpoints | 36 |
| Lean-checked clean/intervention logit claims | 2,592 |
| Saved stages with float64/integer parity | 60 |
| Parity logit comparisons, all equal | 4,320 |
| Maximum recorded integer sum bound | 300,109 |
| Model, certificate and admission tests | 29 passed |
| GPU training or paid inference | None |

The test suite includes deliberate wrong logits, malformed exports, forbidden
proof dependencies, stale model receipts, changed snapshots and compiled
objects, and wrong toolchain versions. Its independent evaluator test compares
3,456 logits from 48 generated models at four integer scales. Test logs live
in `results/tests.log`.

Every model certificate records its input bytes, formal semantics, generated
source, Lean executable, required theorem dependencies and compiler output.
Fresh source replay is performed by `replay.py`; the replay receipt records
its completion independently of the original issuance. Compiled `.olean`
files are omitted from the shared bundle and rebuilt during replay.

## Statistical resolution and controls

The primary comparison is causal IIT versus ordinary intermediate-state
supervision, separately for tied and untied architectures. The additional
CEGIS comparison is retained in the four-comparison family. The registered
mechanistic minimum is 10 percentage points, with a 20-point planning target.
The two development seeds give observed IIT-minus-aux means of 50 points for
untied models and 43.75 points for tied models on the finite intervention
domain.

Each model also receives coordinate shams with exactly the same signed scalar
displacement as the causal patch, applied in each of the other query
coordinates. Receipts record every dose, state radius, output and
recovery/corruption event. On label-changing pairs, the main-development mean
causal advantage over the strongest coordinate sham is 81.25 points for
untied causal-IIT models and 67.1875 points for tied causal-IIT models. These
are descriptive finite-model control measurements.

The pinned EvalMath planner returned **REDESIGN_OR_PILOT_ONLY** for both
architectures after calibration and again after development. The final
receipts cite the exposed readout, uncalibrated sham quantile and too few
independent roots. The statistical unit is a paired training seed within an
architecture. The 64 donor pairs are repeated measurements on that model.
The same task family is reused throughout. No scientific confirmation was run.

## Reproduction and interpretation

`analyze.py` regenerates the descriptive counts from the individual receipts.
`preflight.py` rebuilds planner inputs from measured model-root effects and
equal-dose shams. `replay.py` checks the complete SHA manifest and rebuilds all
certificates from their model parameters using Lean 4.19.0.

The result demonstrates a training recipe that produces an exact finite
interventional contract in both architecture variants. The baseline models'
perfect task accuracy coexists with certified intervention failures. Evidence
about new task families and full attention models requires an expanded
protocol. [ARCHITECTURE.md](ARCHITECTURE.md) states the refinement and invariant
obligations for that extension; [LEANDOJO_PLAN.md](LEANDOJO_PLAN.md) records the
unexecuted proof-search adapter.
