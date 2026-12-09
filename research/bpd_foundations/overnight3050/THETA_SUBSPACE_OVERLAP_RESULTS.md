# Theta conditioning subspace overlap

At the fixed 532-parameter lens base, the normalized projection overlap of
the 16 sampled translated-Theta directions was 0.982563 with shuffled-key
conditioning, 0.902012 with shuffled-correspondence conditioning, and
0.702058 with direct small-Qwen conditioning. Corresponding-column cosine
means were 0.986995, 0.939405 and 0.739409 respectively. The same fixed
latent directions were used, but the conditioning changes the evaluation
point. The CPU/CUDA distinction and incomplete per-control parity remain.

Translated Theta's overlap with the original fit-only rank-16 PCA subspace
was 0.025708; its mean overlap with the four fixed random bases was
0.030130, near the isotropic 16/532 reference of 0.030075. The other Theta
conditionings' PCA overlaps ranged from 0.026634 to 0.036860. This is a
numerical observation that the sampled translated and shuffled-key
subspaces were highly similar and that the sampled Theta and PCA subspaces
had little overlap at this one base. It does not establish why, imply full
Jacobian invariance, or demonstrate a causal mechanism or behavioral effect.

The independent Gram-eigendecomposition and alternate-random-basis replay
matched all projection overlaps, principal cosines, singular spectra and
corresponding-column cosines within 6.94e-15. The full matrix, principal
cosines, exact source hashes and telemetry are in
`receipts/theta_subspace_overlap/`.
