# LT-07N: coordinate-resolved transport atlas

Engineering extension of LT-07M. No new behavior experiment, optimizer,
new Sudoku roots, or pretrained checkpoint download.

For the frozen TinyLoRA factors, form the actual weight matrices for all
coordinate directions. Diagonalize their small physical Frobenius Gram
matrix and retain singular directions above 1e-6 relative tolerance.
Use an orthogonal basis with each matrix scaled to 1% of the base weight
Frobenius norm. This respects the physical coordinate rank; the rank
of each edit matrix is a separate quantity. Check reconstruction of
the existing fitted direction before running any response.

For each direction and visit record the local linear write on the clean
input, terminal coupled H/L JVP, centered terminal digit-logit JVP,
signed centered FD at radius .5 and actual delivery. For persistent
edits, the clean local writes are concatenated across visits and are a
first-order input metric, not the finite edited trajectory's actual
write magnitudes. The reducer diagonalizes the terminal and logit Grams
in the metric of the clean local writes, discards unresolved input
directions, and reports any terminal energy in their nullspace.
Generalized singular values are dimensionless for state responses;
logit gains are per unit activation norm. State participation ranks are
coordinate-response ranks, distinct from LT-07M's visit-response rank.
Verify the first-order sum across visits for each physical direction,
and reconstruct the original fitted persistent JVP from its coefficients.
The finite difference errors are descriptive, especially for weak
signals. These are tangent diagnostics, not causal repair effects.

CI runs one width-24 random-weight instance of the native TRM
architecture with 21 visits, four raw coordinates and rank-two frozen
factors. The fixture exercises all effective directions at each visit
and persistently, plus one fitted-direction persistent check (89 arms
if the physical coordinate dimension is four). It also checks a known
generalized spectrum and its invariance under coordinate mixing.
Retain frame, raw response arrays and receipts for offline replay.

Local native use: same previously exposed LT-07K root 761202 and original
SHA-locked adapter and checkpoint as LT-07M. One direction/visit per
supervised process. If any arm fails or times out, keep the failure;
the reducer must not fill missing arms. Use one output folder for a
consistent frame and source. Example from repository root:

    python -m Manifold.gym.looptrace07_native.supervise --receipt OUT/c00_v00.resource.json python -m Manifold.gym.looptrace07_native.coordinate_atlas --checkpoint PATH_TO_STEP_21700 --root-receipt Manifold/gym/looptrace07_native/lt07k_development/761202/receipt.json --direction 0 --visit 0 --out OUT
    python -m Manifold.gym.looptrace07_native.coordinate_replay --atlas OUT --out OUT/summary.json

Run integer directions 0 through effective dimension minus one, visits
0 through 20 and persistent, then --direction fitted --visit persistent.
The existing supervisor measures sampled process-tree RSS and enforces
25-second timeout; hard memory limit is not established.
No native run or native geometry claim follows from CI.
No fresh independent development effects: existing EvalMath
REDESIGN_OR_PILOT_ONLY verdicts and sealed populations remain untouched.
