# CA-02: frozen-mode calibration to finite replay

Stacked on CausalAtlas-01 (#233). The prior native fixtures passed; CM-04
optimizer superiority remains unresolved. This deliberately small CPU
engineering pilot tests a more direct mechanistic application.

Use existing LoopedChase model and BPD adapter. Each of eight fresh
checkpoint seeds trains 400 steps (batch 32, six nodes, three supervised
visits, 32 hidden dimensions). The 720 permutation graphs are partitioned
480 training, 120 calibration, 120 evaluation independently by root.
Calibration and evaluation each sample 32 distinct graphs. All roots
retained, including low source fit (threshold .75/.60/.50 by hop).
One independently trained checkpoint and graph partition is one unit;
the finite universe is shared across roots. No previous protected data.

Freeze four SVD-initialized native BPD rank-one directions at core.0.proj.
They are engineering bases, not learned semantic BPD components. Use
CausalAtlas-01 on calibration only (two doses .01/.005) to estimate
H_full and H_local for the final cursor readout. On physical Gram quotient,
solve the regularized generalized Rayleigh problem H_full versus
H_local + ridge*G. Select the lowest mode with local energy at least
10% of average physical local eigenvalue; if none, retain the max-local
candidate and mark gate failure. All source numerical failures retained.

On separate evaluation graphs replay the chosen mixed-component direction
and five Gaussian random directions in the same physical span. Unit
Frobenius normalization verified against dense matrices; dose .04 per
active visit, both signs and one-visit/all-visit patches, full native
continuation through a temporary forward hook. This is physical parameter
dose matching, not activation-dose matching. Report actual output write
displacements, local and tied finite response energies, nonlinear even
residual, raw centered final changes, and correct-to-wrong/wrong-to-correct
counts by hop. The chosen finite score is L/(L+F) where L is summed
single-visit energy and F is tied energy; zero for negligible L. A larger
score can coexist with smaller local signal, so inspect both raw energies
and recovery/corruption. It is a cancellation diagnostic, not a task
improvement metric.

Primary development contrast spectral minus sham_0; two disjoint sham
differences (1-2,3-4) per root. Scientific minimum .05 score units,
target .10, measurement resolution 1e-6. The source-pinned EvalMath
strict preflight is expected to block: eight roots cannot calibrate
a 95/95 tail and no sealed confirmation cohort exists. No confirmation
generation, semantic attribution or native large-model claim. Before a
scientific claim register a fresh independently resolved physical
intervention on a task outcome, dose-matched controls and independent
root count per BPD AGENTS.md. All scores archived; no post-hoc promotion.

Use the existing native collector and a loaded frozen LoopedChase
checkpoint with disjoint input batches:

```python
from mechinterp.bpd.experiments.causal_atlas02.replay import audit_frozen
result = audit_frozen(model, "core.0.proj", calibration_tokens,
                      evaluation_tokens, evaluation_hops,
                      root_id="local-dev-01", seed=123,
                      factors={"V": frozen_V, "U": frozen_U})
```

Caller must establish checkpoint, factor and split provenance. Hashes
are canonical tensor hashes (not artifact file hashes); preserve both
when using external checkpoints. The function uses the actual wrapped
model, which it modifies in-place by installing a BPD wrapper; use a
dedicated frozen copy. Factor count <=32. External checkpoint loaders
and Inkling/Nanbeige model-specific hooks remain separate work.
No automatic model downloads or paid APIs.

CPU run: python -m mechinterp.bpd.experiments.causal_atlas02.replay --out /tmp/ca02
