# CM-02: constrained Pareto mechanism revision

Development-only follow-up to [CM-01](../causal_muon01/README.md).
CM-01's joint-score sham floor was 0.5454 and its raw gradient arm led the joint
score. Preserve its receipts and every existing sealed BPD cohort. This study
uses new seeds 86040200..86040263, fixed synthetic nonlinear recurrent
checkpoints, and no model fitting or native transformer claims.

Two distinct tests:
1. Fixed physical Frobenius cap 0.06 and first-order target q. The exact
   minimum-damage solution for SPD H minimizes d^T H d subject to g^T d=q and
   ||d||<=rho. H is trace-normalized with ridge .01. The KKT solution is
   d=q (H+lambda I)^(-1)g / (g^T(H+lambda I)^(-1)g). When lambda=0 violates
   the radius, bisect lambda, since norm is nonincreasing (Cauchy-Schwarz in
   the eigenbasis). The maximum linear gain at a specified damage budget is
   found by bisection on q; feasible q forms an interval by scaling. Compare
   to all frozen directions at the same predicted damage upper bound and cap.
   Budget is 1/4 the normalized damped predicted damage of the Euclidean
   minimum-norm update achieving q. Actual old drift and new progress are
   reported separately. Exact optimization of the linearized objective
   gives no general guarantee for finite nonlinear loss.
2. Matched calibration learning progress, with the same physical cap.
   Per root target is 25% of best raw-gradient calibration progress on a
   fixed 25-point line grid; q is the corresponding local linear approximation,
   clipped at .99 times the feasible gain ceiling. Each arm uses calibration
   only to bracket and bisect the first target crossing; nonattainment
   retains the best grid point and is scored as failure. Evaluation data
   never select a step. Evaluation progress is not enforced equal and actual
   dose can differ: report both. This is a matched-progress design with a
   common maximum dose, not an equal-dose intervention.

Independent unit: one synthetic checkpoint/data root; 64 roots, each with
128 old and 128 new calibration cases and disjoint 128+128 evaluation cases.
23 arms: 9 substantive and 14 orthogonally rotated metrics. Primary score =
exp(-old evaluation MSE / (rho^2 * mean(old calibration readout^2)+1e-8))
if calibration target reached and new evaluation progress >= half the target;
zero otherwise. Report all components and all failed arms. Primary comparison
transport_trust minus mean of rotated_0..3 scores; sham contrasts rotated_4
minus mean rotated_5..8 and rotated_9 minus mean rotated_10..13. Each root
contributes one effect and the worst of two one-vs-four shams. All comparisons
except this one are descriptive, including gradient and visit-local baselines.
Scientific minimum .03 score units, design target .06, measurement resolution
1e-6, 95/95 independent-root sham tolerance bound and strict pinned EvalMath
preflight. 128 hypothetical confirmation roots for planning only. No sealed
cohort exists, so confirmation is blocked regardless of the measured result.
The score is a chosen development instrument and does not establish a
meaningful native-model mechanism.

Tests: 100 randomized SPD KKT and inverse-budget cases, 3,200 feasible
comparison witnesses, per-root trust and budget feasibility and dominance
checks. Raw receipts include all outcomes and source hash. Existing CM-01
geometry imported unchanged from parent commit a8328b4. No LLM calls or GPU.

Run from repository root:
```sh
OPENBLAS_NUM_THREADS=1 python -m mechinterp.bpd.experiments.causal_muon02.pilot --out /tmp/cm02
```
