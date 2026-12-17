# CM-01: Causal Muon in tied recurrent factor space

**Development only. No confirmation release, no pretrained weights, no existing
sealed BPD cohort.** This is a synthetic nonlinear recurrence, not a trained
transformer, a native BPD component discovery run, or evidence of generalization.

The intervention is a single shared-parameter update W += U ΔM V^T, with
orthonormal U,V, dimension 8, factor rank 3, four visits and identical physical
Frobenius dose 0.04 in every arm. Each of 64 fresh seeds defines a separately
generated checkpoint, heads, factors, teacher change and independent calibration
and evaluation input batches. The original checkpoint provides the protected
old task; a perturbed teacher defines the new task. The model is not fit before
the intervention. Evaluation batches are independent within each development
root, but the entire development cohort is selection-exposed.

For a protected readout y, compute J = d y / d vec(M) by summing all transported
visit Jacobians. H = E[J^T J] contains cross-visit terms; a visit-local control
drops them. The separable approximation uses transported read sensitivities A
and input covariance B. For SPD H with damping, let S = H^(-1/2) and
D = reshape(S vec(polar(reshape(S vec(G))))). This is the exact spectral-ball
steepest direction for the induced norm ||reshape(H^(1/2) vec(D))||_2 before
physical-dose rescaling. Here H is trace-normalized and ridge-regularized.
Physical Frobenius rescaling changes the constraint, so the experiment tests
directions at equal dose, not exact solutions to a joint constrained problem.

Controls: raw gradient, ordinary exact-SVD Muon direction, activation-only,
separable causal, visit-local metric and eight random orthogonal conjugations
of the full metric (same eigenvalues). All arms use the same new-task gradient.
This is a single-step geometry test without optimizer momentum. No comparison
claims about practical Newton-Schulz Muon are warranted. All arm outcomes are
retained. Central differences independently check the tied Jacobian per root.

Primary (one planned comparison): full transported metric minus rotated_0 on
joint = exp(-old MSE / (dose² * mean(old target²) + 1e-8)) *
clip(1 - new MSE / initial new MSE, 0, 1). Larger is better. The bounded score
prevents a no-op update from looking successful. Report both constituents and
absolute old drift, including deterioration and failed roots. Mechanistic
minimum 0.05 joint-score units, design target 0.10, resolution 1e-6. Three
disjoint placebo differences (1–2, 3–4, 5–6) per root define the worst absolute
sham; rotated_7 is an additional diagnostic. Independent root count = 64,
evaluation cases per root per arm = 128 (64 old + 64 new); repetitions and
arms do not increase n. No tests of secondary contrasts, no winner selection.

The frozen EvalMath preflight reports the 95/95 root-level sham tolerance
bound, prospective resolution, and planning-only verdict. It must block
confirmation because no sealed readout exists. 128 roots is a hypothetical
planning budget, not a generated cohort. No significance or causal-model
claim follows. Preserve every outcome and report negative results.

Run from repository root:
```sh
OPENBLAS_NUM_THREADS=1 python mechinterp/bpd/experiments/causal_muon01/pilot.py --out /tmp/cm01
python /path/to/EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py --pilot /tmp/cm01/pilot.json --out /tmp/cm01/preflight.json --strict
```
The expected strict status is 2. The workflow pins EvalMath to
3c9afc089d4e3ef57b876d19952a270fe44944dc and uploads both raw and planner receipts.

Next, only after reviewing development results: add independently trained
small tied attention checkpoints, exact parameter-patch hooks, source-fitted
BPD read/write factors, matched rank/dose and strong activation-only controls;
calibrate independent sham units and prospectively register new confirmation
roots. Extend to multi-step revision with matched new-task progress, retention
and loop-depth transfer; do not reuse this development data as confirmation.
