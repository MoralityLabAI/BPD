# Campaign runs 2-3: Inky pilot + canonicalization battery

Inky pilot (48 roots x 6 visits, 32-dim fp16 bibae codes, existing shard only): tiny SSE
last-visit transition class, root-disjoint 70/30 seed 0: held-out acc cuda 0.6, cpu 0.4667,
clock majority 0.3333; train loss ~0.065-0.069 overfit. REINFORCE_WRONG absent from
last-visit labels in this sample (4 classes present) - class coverage gap negative finding.

Canonicalization battery (visit-order relabeling within trajectories, existing codes):
nb43 std 1.0090458393096924 invariant under perm, mean_abs 0.8091377019882202 invariant,
canonical true, PCA top-component abs-cosine gap 0.0; inky std 0.9748793840408325 invariant,
mean_abs 0.7687166929244995 invariant, canonical true, PCA gap 0.0. Cheap spectral stats
canonicalize on both banks as predicted; learned-SSE relabel-retrain canonicalization still
pending (next run). Zero cryptanalytic content; sealed untouched.
