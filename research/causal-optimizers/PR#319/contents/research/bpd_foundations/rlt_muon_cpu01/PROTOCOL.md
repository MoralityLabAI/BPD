# RLT-MUON-CPU01: architecture x optimizer development pilot

Separate from PR #318 and its visit-shared BPD lens. This is a small native
TRM teacher experiment inspired by arXiv:2611.16265 (both paper arms AdamW),
not a reproduction of its language model or time conditioning. Stream one
unary operation at a time. Within each operation run four native H/L visits,
sharing weights and holding the operation embedding fixed. Direct uses eta=1;
rectified uses eta=1/(K-j), j=0..K-1, interpolating both H and L. Uniform full
vocabulary CE on each native predicted H output before feedback, including
initial-bit step. Same inputs, architecture and initialization across arms.
No extra AdaLN time/step conditioning. Native width 32, one attention block,
one H/L cycle, CPU FP32, one thread.

8 fresh seed/symbol draws 1261601..1261608, 64 full-batch teacher updates on
all 32 length-two programs. 4 arms direct/rectified x AdamW/Muon. AdamW lr .004,
betas (.9,.95), weight decay .01. Muon uses torch.optim.Muon on shared hidden
2D matrices, lr .004, match_rms_adamw scaling, momentum .95, weight decay .01,
default Newton-Schulz/Nesterov; remaining parameters AdamW. Packed QKV/gate-up
matrices are treated as stored, not split. This is PyTorch Muon, not Prime RL
v0.12.0 parity. No optimizer or LR tuning after readout. Clip grad norm 2.
Smoke seed 1261699 uses two updates and is excluded from evidence.

Development: all 128 length-three prefixes per root, 20 one-/two-operation
continuations, scoring full-vocabulary argmax. Clean inference at K=2,4,8.
At K=4 inject two independently seeded additive isotropic perturbations after
prefix, each 4 L2 per H/L token block (8 joint L2 across four blocks), paired
across all arms; same input and perturbation draws, not head-null edits.
Primary: RLT Muon minus RLT AdamW, all-six reversible continuations jointly
correct, mean over both noise draws per root. +10pp minimum, +20pp target;
1/256 measurement resolution. Report all four arms, clean and noisy all-six,
complete signatures, reset correctness, NLL, minimum reversible margin and
mean final joint-state displacement amplification. Secondary descriptive
factorial interaction = (RLT Muon - RLT AdamW) - (direct Muon - direct AdamW).
No inference-depth or dose tuning. Eight independent paired model/environment
roots conditional on one fixed algebra; repeated cases/words are correlated.
The EvalMath planning input uses noise-draw differences as repeatability
shams, not an optimizer-specific null; no calibrated 95/95 floor. No sealed
confirmation cohort, no causal BPD transport or cross-task claim. One primary
comparison; all other contrasts descriptive. Any advancement needs a fresh
calibrated null and prospective replication. Run pinned preflight --report
--strict; archive exit. No GPU, downloads, sealed data, merges, or work on
active Dory branches.

Analytical note: for a uniformly L-Lipschitz native map on joint H/L at fixed
input, interpolation gives per-visit bound 1+eta*(L-1). Product over K visits
is prod_{j=1}^K (1+(L-1)/j). For L>=1, this grows at most exp((L-1)H_K),
polynomial in K. This is conditional, not a global certificate for the learned
TRM. A positive minimum full-head margin across the six reversible words
certifies only that finite signature at the actual state. If every margin
function is C-Lipschitz on a neighborhood, radius < min_margin/C preserves
that signature locally. Measure margins/amplification without asserting C.
