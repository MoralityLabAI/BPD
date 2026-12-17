# CPU gradient baselines and synthetic Theta device smoke

This is a historical snapshot. Later real-checkpoint results are listed in
[README.md](README.md); the availability statements below refer to this
earlier continuation only.

These continuation checks add no pretrained Theta or behavioral result.
The Qwen and Theta checkpoints and genuine LAPE store remain unlocated in
the searched local stores. The earlier Dory capture remains stopped at 82 C.

## Native-gradient reference baselines

Using the existing FP32 native gradients, the registered fixed-rank FP64
analysis fit uncentered PCA on unit gradient directions from 12 fit roots,
with equal root weighting, and evaluated 12 disjoint development roots.
Each root contributed 16 correlated gradient chunks. At fixed rank 16,
PCA captured a root-average **0.51085** of development gradient energy;
the four random bases averaged **0.02727**. The isotropic expectation at
rank 16 of 532 is 0.03008. Individual PCA root averages range from 0.36886
to 0.68919. These are observational gradient projections, not behavioral
improvements, independent tasks, or a comparison to Theta.

The root-weighted fit matrix's first 16 singular directions contain 0.88505
of its energy. For normalized squared singular values p, the entropy
effective rank exp(-sum(p log p)) is 18.5074 and the participation ratio
1/sum(p²) is 11.0644. The full 192-value fit spectrum, four random controls
per root, fixed seeds and original FP32 input hash are in the
[baseline receipt](receipts/gradient_baseline/report.json). Analysis used
FP64 and took 0.094 s inside the process, or 1.094 s including supervisor
and process startup. A separate Gram eigendecomposition and QR-based random
control audit reproduced root captures to <=4.45e-16 and <=6.94e-17
absolute error respectively.

Rank 16 was fixed before this readout because it is the planned number of
sampled Theta directions. It is **not** a rank match to an actual Theta
Jacobian, whose rank is unknown. The gradients were already available before
this baseline registration and the model/symbol roots share one unary algebra.
No Theta gate, statistical significance, causal effect or confirmation follows.

## Randomly initialized upstream Theta architecture

The same amended probe was exercised with a tiny 970,624-parameter random
model constructed from the real upstream Theta architecture at
`4c77ccff3332889664bd60f9fd81ff9ac7562998`, synthetic LAPE vectors and
engineering-smoke roots. A small adapter supplied the random in-memory model;
it did not load a pretrained checkpoint.

On CPU, exact residual initialization passed. Relative half-step and
reverse-mode VJP discrepancies were 0.001289 and 0.001124. Under a fresh
real 3,072 MiB VRAMorama lease, the same synthetic architecture passed the
CPU/CUDA FP32 check: the maximum absolute difference across the latent and two
fixed decoded outputs was 3.58e-7 at atol=rtol=2e-4. CUDA residual
initialization was exact; the half-step and VJP relative discrepancies were
0.000716 and 0.000768. Independent audits recomputed the saved numerical
witnesses; they did not rerun the model.

The GPU smoke peaked at 74 C and 211 MiB sampled GPU use. PyTorch reported
73,777,152 bytes peak allocated and 75,497,472 bytes peak reserved, within
the 2 GiB allocator cap. The model probe took 0.797 s inside the process;
the supervised child took 7.719 s including startup. A PyTorch cuBLAS context
warning was recorded; the smoke and audits exited 0. VRAMorama subsequently
reported no lease and nvidia-smi reported zero GPU memory in use.

The small model, synthetic conditioning and four smoke roots provide an
engineering check of the code path only. They cannot establish numerical
parity or tangent capture for Theta-200M. No new behavioral data exist, so
EvalMath preflight for a new causal contrast remains NOT RUN. The previous
historical preflight and all Dory stop conclusions are unchanged.
