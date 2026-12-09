# Exploratory Theta conditioning and subspace overlap

Register this post-result diagnostic before inspecting its overlap values.
Use only the four already saved rank-16 Theta Jacobians for the fixed RLT
lens: translated, direct, shuffled-correspondence and shuffled-key. Bind
their exact hashes, shared lens base, finite-difference directions and source
probe receipts. The translated Jacobian was generated on CUDA; the other
three were generated on CPU and lack full per-arm CUDA parity. The older
cross-device limitation remains.

For each Jacobian, compute its 16-dimensional orthonormal column basis by
FP64 SVD. Compute the original equal-root fit-only rank-16 PCA basis and the
four fixed random bases (seeds 801–804), with no development-gradient input.
For every pair of bases, report all principal cosines and the normalized
projection overlap `||Q1.T @ Q2||_F^2 / 16`, including the same-conditioning
diagonal, Theta-versus-PCA and Theta-versus-random controls. Also report the
cosine between corresponding saved Jacobian columns; the same fixed latent
directions were used, but their evaluation points differ by conditioning.
Record rank, singular spectra and exact hashes. Audit the matrix and spectra
using an independent Gram-eigendecomposition/QR implementation.

This is observational geometry at one fixed lens base. It uses previously
exposed directions and cannot establish a cause for the gradient-capture
result, functional conditioning, a statistical significance level,
behavioral repair or a new advancement gate. Do not select conditionings,
ranks, roots or thresholds after viewing the values. No model, new root or
protected data is needed; use the same resource watchdog.
