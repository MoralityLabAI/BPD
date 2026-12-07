# MRD-02: coupled-state read-only representation audit

This is a separate development-only experiment following the registered MRD-01 stop.
No perturbations, state edits, reward optimization, model training, causal claims, or
confirmation generation are permitted by this protocol.

## Predeclared design
- Frozen gaoxin492 7M Sudoku TRM, FP32 CPU, one native ACT step (three H cycles).
- 128 fit and 96 fresh development base roots, each with two exact digit-1/2
  relabelings. A root is a single unit. Puzzles have 50 holes and a unique
  solver-certified solution; both candidate digits are locally permitted, only
  one extends to a solution. The same generator and orbit-separating invariant
  as MRD-01 v2/v3 are reused. Reconstruct and exclude all 480 previous v2/v3
  mask-orbit digests. V1 had 40 holes. Population independence and pretraining
  contamination remain unaudited.
- Capture both full 97 x 512 recurrent states at each H-cycle boundary.
  Check exact equality of final H, L, and logits against a fresh native ACT
  execution on every variant. No hooks or interventions.
- Align coordinates by target cell, row peers, column peers, remaining box peers,
  remaining board positions, then model prefix. This is a fixed coordinate
  convention, not a proof of complete Sudoku symmetry equivariance.
- For each representation form a within-root pair difference D=(a-b)/2,
  where a and b denote the digit-1 and digit-2 legal variants respectively.
  Fit a linear ridge score through exact (up to floating arithmetic) Gram
  matrices, K=DD^T; full-state kernels use every coordinate. Differences are
  formed in FP32; Gram accumulation and ridge solve in FP64.
  Normalize each block by mean fit diagonal. Equal-weight joint H/L kernel is
  the average of the normalized blocks. Ridge is 0.10 times mean fit diagonal.
  Probe sees activations only, with the externally specified target position;
  labels determine the fit contrast but are not passed into the model.
- Primary: joint full H/L state at visits 1 and 2. Diagnostic comparisons:
  individual H/L, local target cell, joint local, joint context excluding
  target cell, native digit head, full input embeddings and aligned input
  one-hot tokens. Terminal visit 3 is descriptive. Sixteen balanced fit-label
  sign shuffles supply a descriptive null check, not a formal p-value.
- Admission: at both early visits joint full-state pair-order accuracy >=70%,
  gain >=10 percentage points over both input controls and accuracy above the
  largest shuffled-control accuracy. These thresholds are an exploratory
  allocation rule, not a statistical proof. Pair ordering assumes both
  relabelings are provided; it is not a calibrated single-instance classifier.
  Report paired root-bootstrap intervals for gains. No post-hoc choice of site,
  visit, regularization, or feature block can satisfy the primary gate.
- 6 GiB hard Docker cgroup, CPU only, 25 seconds per capture including native
  parity check. Save partial receipts on failure.

If either early visit misses its gate, STOP_READOUT_SERIES. If both pass,
REVIEW_READOUT_ONLY: independent review and a separate protocol are required
before considering confirmation. Passing the gate cannot authorize a causal
or behavioral intervention. MRD-01 remains closed either way.

## Reproduce
```sh
python -m Manifold.gym.mrd02.native_readout --self-test
python -m Manifold.gym.mrd02.native_readout --fit 128 --dev 96 --out runs/mrd02
python -m Manifold.gym.mrd02.replay runs/mrd02
```

The native command requires the pinned checkpoint, PyTorch CPU 2.5.1, NumPy
1.26.4, huggingface_hub 0.27.1 and a verified <=6 GiB memory cgroup.

Retain manifests, per-variant state digests, parity and resource receipts,
all normalized Gram matrices, scales, scores, summaries and replay audit.
Raw full activations are not archived; native recapture is needed to verify
their digests and regenerate kernels. The replay verifies fit, score and
summary reproducibility from the saved Gram matrices, not independent native
capture. Input baselines are linear predictive controls, not every possible
algorithm using the puzzle input.

MRD-02 uses solver labels from a toy task. Evidence here cannot establish
motivated reasoning, an external permission representation, causal coupling,
or whether a safety controller will work.
