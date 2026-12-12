# BPD-RG-04: graph spectrum versus transported controls

**Evidence: fresh trained synthetic pointer-chase development. Negative graph-specific contrast; confirmation blocked.**

The pre-data protocol is committed at 1842bd421c0cdbc0380274700a5ac0ee493158ca, descended from RG-03. No native checkpoints, protected cohorts, external model APIs, GPU spend, or confirmation data were accessed. The BPD AGENTS.md and EvalMath mechanistic-resolution skill govern this study.

## Setup

Two 9,512-parameter, width-32, four-head recurrent attention networks, two tied passes, input reinjection, explicit hop supervision at both boundaries, no positional embeddings. CPU FP32, 1,600 AdamW steps per fit, batch 64, seed 7401 primary and 7402 sensitivity. Final 50-step mean losses .00027835 and .00029384. Each fit saw 102,400 training graphs; unique training graph union 203,603. Generate 128 fresh functional graph roots with 8 vertices; reject any recipient/donor graph in the training union or earlier development rows. Three candidates rejected. Change one recipient edge offline to obtain a distinct two-hop donor answer. Two prompt orderings per root, canonical and randomly permuted edge rows with the query cursor fixed. Both fits solve all 256 recipient and donor prompts.

At each loop boundary project the full donor-minus-recipient displacement onto a rank-four token-axis subspace, then rescale to 35% of whole-state Frobenius norm. Equal additive displacement dose; state radius may change. Nine arms: symmetric graph-Laplacian low/high, three rotated graph-low controls (rot0/1/2), aligned random, DCT low/high, positional random. Graph modes are computed from the recipient graph plus the cursor connected to the start node. The three rotations preserve edge-DC and cursor exactly. Aligned controls travel with edge identities; positional controls stay fixed in prompt coordinates. No target used to construct bases. Donor selection uses the offline counterfactual answer; this is not a deployable donor policy.

## Exact transport identity

For an edge-row permutation matrix P fixing the cursor, and a canonical projection E=Q Q^T, transported E'=P E P^T. If h'=P h and d'=P d, then E'd'=P Ed. The Frobenius norm is invariant, so the norm-matched additive edit commutes with P, including the zero-direction guard. An equivariant suffix with invariant cursor readout then returns the same logits. This identity holds for every transported projection, including random ones. It is an engineering symmetry property, not evidence for preferential graph spectral localization. Eigenspace cutoffs can be degenerate: 27/128 low and 15/128 high cutoffs have gap <1e-9. Canonical label-dependent basis selection is held fixed and transported; invariance to relabeling vertices is not claimed.

## Readout

Primary bounded effect is (score(graph_low) - score(rot0))/2, averaged over the two orderings at boundary 1 and readout after boundary 2, where score = tanh((patched donor margin - clean donor margin)/4). Donor margin is donor-answer logit minus recipient-answer logit. Delivery failures would count zero. One registered primary comparison on fit 7401; fit 7402 and every other contrast are descriptive. Shams are the same effect with rot1 and rot2 in place of graph_low. Independent unit is the graph root conditional on fixed fit and control draws, not prompts, loop boundaries or repeated fits.

Primary mean .0124345500; sensitivity fit .0153155353. Scientific floor .08, target .25. Official EvalMath strict preflight exits 2, TARGET_BELOW_EFFECT_FLOOR, PILOT_EFFECT_BELOW_FLOOR, BLOCKED, confirmation_authorized=false. Root SD .11286714; 95/95 upper sham quantile .33157633 (order statistic 126/128), observed worst sham .34463546. Approximate resolvable effect .35952534 for hypothetical 128 confirmation roots; no sample-size solution for target .25 below the sham floor. Reasons: heldout_unsealed, target_below_mechanistic_variation_floor, pilot_effect_not_above_mechanistic_variation_floor, confirmation_underpowered. No post-hoc target change.

Registered fidelity gate also fails: full donor state replacement at boundary 1 with recipient input reinjection switches 118/256 (46.09%) on primary and 116/256 (45.31%) on sensitivity, below 50%. At final boundary full replacement switches 256/256 both. Clean and full donor accuracy gates pass. Since all recipients start correct, no genuine correction headroom exists; every donor switch is a corruption of the original answer. Full replacement is an unnormalized reference, not a same-dose arm.

### All arms

Each cell is bounded score / clean donor switches / original-answer corruptions, out of 256 prompts. No clean recoveries, no delivery failures. All 9,216 edits scored (2 fits x 2 boundaries x 9 arms x 256 prompts).

| Arm | 7401 boundary 1 | 7401 boundary 2 | 7402 boundary 1 | 7402 boundary 2 |
|---|---|---|---|---|
|graph low|.53300 / 34 / 46|.93630 / 54 / 54|.53030 / 44 / 56|.93638 / 52 / 52|
|graph high|.33317 / 2 / 2|.37402 / 4 / 4|.33705 / 2 / 2|.45686 / 2 / 2|
|rot0|.50813 / 26 / 34|.89717 / 24 / 24|.49967 / 26 / 38|.90287 / 32 / 32|
|rot1|.51926 / 24 / 38|.90044 / 32 / 32|.51167 / 30 / 42|.90382 / 32 / 32|
|rot2|.54000 / 26 / 36|.90299 / 38 / 38|.52561 / 22 / 34|.90996 / 38 / 38|
|aligned random|.56637 / 42 / 58|.94497 / 60 / 60|.54522 / 50 / 64|.95164 / 58 / 58|
|DCT low|.58222 / 36 / 48|.95397 / 55 / 55|.56825 / 36 / 53|.96072 / 62 / 62|
|DCT high|.28053 / 0 / 1|.46866 / 0 / 0|.28891 / 0 / 0|.47292 / 0 / 0|
|positional random|.66757 / 65 / 81|.98245 / 119 / 119|.62324 / 66 / 82|.98328 / 112 / 112|

Primary boundary-1 mean absolute score change between orderings: graph-low 2.24e-7, aligned random 2.20e-7, DCT-low .09067, DCT-high .14158, positional random .09413. All transported arms have zero order-induced top-token disagreements, with maximum transported-logit gap across both fits/boundaries 1.46e-5. DCT-low changes the top token in 8/128 and 10/128 roots at boundary 1, and 17/128 and 14/128 at boundary 2. Thus ordinary token-position spectra can confound causal localization by serialization, but transport alone resolves the confound in this architecture. Graph-low captures more state energy than aligned random (.591 vs .409 at the primary boundary); aligned random has greater mean donor effect. Positional random is even stronger descriptively. No evidence for an advantage of graph-specific low modes, and no claim of equivalence.

## Replay and receipt

Run from this folder with Python 3.13.5, NumPy 2.3.5 and PyTorch 2.10.0+cpu:

    OMP_NUM_THREADS=1 python experiment.py run
    OMP_NUM_THREADS=1 python experiment.py replay
    python /path/to/EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py --pilot run/power_input.json --strict --report --out run/preflight_result.json
    python /path/to/EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py --pilot replay/power_input.json --strict --report --out replay/preflight_result.json

Expected preflight source Git blob bc45006d675378ab963aae42dd3270939e25e150; SHA256 9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602. Use the pinned blob, not an updated implementation. Both CPU runs produced identical results, summary, power input and preflight output. Embedded orthonormality, full-head resume/zero-dose parity, transport and dose checks passed. Maximum relative dose error 1.0521e-8. Additive state radius ratio can deviate substantially (e.g. .816 to 1.208 for primary graph-low); no on-manifold or equal-radius claim. Hosted CI unrun, native checkpoints unrun. Code regenerates the full raw per-case ledger, including all logits, edits, energy and radius diagnostics. SHA-256 of original generated files:

| File | SHA-256 |
|---|---|
| experiment.py | 706772fc6d9553c3c2a829eb407d8484a9530af90db3ba6d6578a04a7a3a80c8 |
| run/results.json | 114794b4208b453c9639052ea36088b6a812179db8b8f64b080135fc2508bb05 |
| run/summary.json | fa31151a2cad98375bd51de449e1ed58d7e36c013467b822d1364586c7115aed |
| run/power_input.json | 55fc9290e0dbfa8e35ed886d749840bc114df91b7a1fce5cd51451f5c35e80e5 |
| run/preflight_result.json | 26d0e21891953e9791e629122516b0e292d6c5258b6acb372f0f1157bbf82445 |
| primary_effects.f64le.zlib.b64 | 177f36ae45b9a65e9179edb55d432fcc1e719a22d22eb0104a2a5e7822b066b2 |

The final file encodes the exact 128 x 3 little-endian float64 primary effects and two shams, rows in registered root order. Decode via numpy.frombuffer(zlib.decompress(base64.b64decode(file.read_bytes())), dtype='<f8').reshape(128,3). These are the values in power_input.json, independent of the text formatting of the JSON. Raw larger receipts are reproduced by the pinned source; a separate downloadable replay bundle retains the complete generated files.

## Next decision

A next development study should separate transport from the learned causal geometry. Use an architecture with a meaningful early-boundary donor ceiling (instrument donor displacement before or after recipient reinjection separately), and rank/dose/radius matched transported random and cursor-leverage controls. Compare graph-diffusion subspaces against learned subspaces with independent fit roots and equal causal information budgets. Measure graph relabeling using entire degenerate eigenspaces or polynomial filters, rather than arbitrary eigenvector slices. Register a target informed by a new sham calibration and freeze before readout. No confirmation authorized by this run. Do not scale the current contrast or recast late-readout superiority as early reasoning localization.
