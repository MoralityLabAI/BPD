# Campaign runs 4-5: SSE relabel-retrain canonicalization + cross-family transfer

SSE canonicalization (nb43, visit-perm arm seed 3, root-disjoint seed 7): orig held-out acc
0.5882, relabeled 0.6471, prediction agreement 0.9412; gate false (accuracy gap 0.0589 >
0.05 threshold despite high agreement) - learned SSE fails strict canonicalization, matching
strandB3 SSE cosine 0.9240 false. Cheap spectral stats remain the canonicalization-true arm.

Cross-family transfer nb43->inky (train nb43 56 roots, test inky 48 roots, 4 common classes):
transfer acc 0.2917 BELOW inky clock majority 0.5 - transfer collapse reproduced on GPU
pilot, consistent with strandB3 (max 0.5312 pooled, arms below chance). Shared learned channel
does not transfer as-is; architecture-specific calibration or shared-geometry-only channel
required per dot's distinction.
