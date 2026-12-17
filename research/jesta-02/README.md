# JESTA-02: attention over current-predictor residuals

2026-12-12. Development-only. Protocol frozen at f08061e7c9fe876afd87fa8288ba6c0695480693; receipt at 95331ac29b0b1a1790c6e630639b9be4c0f03dfe. Base JESTA-01 commit bb596b0c329bf97f91e69fd44add6b4770dc48d4. 64 new environment and nominal-fit roots; 384 scored predictions per root per arm (24,576 per arm, 270,336 forecast scores total across 11 arms). CPU/V8, no GPU, checkpoints, external data, sealed roots or spending. Independent unit is environment plus nominal fit; scores across steps and arms within a root are repeated measures.

## Exact engineering identity

Let p = b(x)+W f(x), and let attention weights alpha_i sum to 1 over the bounded history. Store nominal residual r_i = z_(i+1)-b(x_i) and the fast adapter's causal historical feature f_i. The current residual head is

    R_W(q) = sum_i alpha_i [r_i - W f_i]
           = rbar(q) - W fbar(q)
    zhat = p + g R_W(q).

For any linear W, even when W has changed since the memory was written, both expressions coincide by linearity. The old blend uses rbar-W f(x), which subtracts a prediction at a different input. Their correction difference is g W(f(x)-fbar). No learned latent representation or nonlinear adapter is needed for the identity. With a low-rank factorization W = U V, attention can pool features first and apply V then U once, rather than re-evaluate each historical value; actual latency is unmeasured. The same identity extends to a fixed linear readout on nonlinear but cached features, not to arbitrary mutable feature encoders.

## Measured results

| Arm | Bounded loss | Raw latent MSE | Attention calls/root |
|---|---:|---:|---:|
| frozen | 0.517330 | 0.074374 | 0 |
| ttt | 0.197244 | 0.018587 | 0 |
| stale_adaptive | 0.195610 | 0.018104 | 96 |
| fresh_adaptive | 0.193229 | 0.018049 | 96 |
| fresh_random0 | 0.192482 | 0.017880 | 96 |
| fresh_random1 | 0.192485 | 0.017890 | 96 |
| fresh_periodic | 0.192507 | 0.017881 | 96 |
| fresh_cue | 0.193612 | 0.018114 | 96 |
| fresh_always | 0.178469 | 0.015818 | 384 |
| shuffled0 | 0.196921 | 0.018542 | 96 |
| shuffled1 | 0.196855 | 0.018546 | 96 |

| Contrast (positive favors named candidate) | Mean bounded loss reduction | Wins/losses | Descriptive root bootstrap 95% |
|---|---:|---:|---:|
| primary_fresh_vs_stale | 0.002381 | 39/25 | [0.000924, 0.003989] |
| fresh_vs_ttt | 0.004015 | 64/0 | [0.003714, 0.004304] |
| fresh_vs_random | -0.000746 | 15/49 | [-0.000967, -0.000536] |
| fresh_vs_periodic | -0.000722 | 16/48 | [-0.000971, -0.000469] |
| fresh_vs_cue | 0.000382 | 51/13 | [0.000239, 0.000527] |
| fresh_vs_shuffled | 0.003659 | 64/0 | [0.003360, 0.003948] |
| fresh_vs_always | -0.014761 | 0/64 | [-0.015530, -0.013932] |
| stale_vs_ttt | 0.001634 | 41/23 | [0.000021, 0.003166] |

Primary paired contrast refreshed vs stale same adaptive schedule +0.002381, above the observed two-sham tolerance bound 0.002225 but far below the registered .02 scientific floor. 39/64 roots positive. The interval spans neither zero nor the meaningful floor; this is an exposed development contrast, not a confirmation. Raw MSE advantage refreshed over stale is only 0.30%. Refreshed adaptive vs TTT-only improves raw MSE ~2.89% (bounded-loss direction positive 64/64), but quota-random and uniform periodic routing outperform surprise routing. The always-on refreshed head improves raw MSE ~14.89% vs TTT-only with 4x attention calls relative to quota arms. The stale head in JESTA-01 and refreshed head here exhibit different compute/benefit tradeoffs; old and new roots differ, and a paired always-stale arm was not run in this experiment. Causal delivery is exact at the toy predictor level: same W, source, observed stream, cache, keys, gate and gain for primary comparison; all states shared, sidecar has no feedback to W. Two permutation sham streams compare wrong cache value/feature associations at same gate. A random-route pair also contributes to the sham envelope; neither is an exact sample of the primary null. No same-FLOP claim (runner intentionally computes dense diagnostics).

## EvalMath

Pinned source https://github.com/MoralityLabAI/EvalMath/blob/814bc8f4bdac895f13c2811a204ba711503b8516/skills/evalmath-mechinterp-power/scripts/preflight.py ; exact Git blob bc45006d675378ab963aae42dd3270939e25e150, SHA-256 9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602. Container DNS could not resolve raw.githubusercontent.com; reconstructed the fetched connector source and verified its exact blob before executing the original Python CLI (Python 3.13.5). Compact pilot extracted from remote receipt and verified Git blob c83c1a80069e448fa15896ddcb41e106429d9aba, SHA-256 e98b1cfe0aa31ee30584f80b8e72546c677be86b50348651bd68668bfcbc7857. Executed `python preflight.py --pilot pilot.json --strict --report --out preflight.json`; actual exit 2. Exact planner output archived. Verdict PILOT_EFFECT_BELOW_FLOOR, gate BLOCKED. 95/95 sham calibration on 64 independent roots, order statistic rank 64, max abs .0022249545; effective floor .02. Hypothetical 128-world planning resolution .021902 and hypothetical target .05 requires >=8 roots under the planner, which is not a reason to scale an inadequate measured effect. 8 registered comparisons; bootstrap intervals descriptive, unadjusted; all exposed and retained. No sealed confirmation cohort created or used.

## Verification and replay

Remote source blob a5147af6b8aefbc62f95249956feb92a90ff7701, protocol 611fd1bb99beee90c7e164f47ba95ce5019bd012, receipt 5902bbab6e042e9177acc7ec676378b4d93c5856. Exact full replay in a separate V8 invocation of fetched committed source matched every JSON field. Three explicit smoke assertions (repeat, causal suffix mutation, encoder isometry), 24576 algebra checks, worst absolute error 4.718447854656915e-16; every quota block and bounded update check passed. Stream FNV-1a32 checksums in receipt are for replay, not cryptographic authentication. No hosted CI or cross-engine run yet. Run `node run.mjs > replay.json`; verify the receipt numerically across engines. Extract preflight pilot with `node -e 'process.stdout.write(JSON.stringify(JSON.parse(require("fs").readFileSync("receipt.json")).pilot))' > pilot.json`. Verify source blob before running pinned preflight.

## Next design

Surprise reflects the fast predictor's last observed miss; routing needs the prospective expected *reduction* from a sidecar. Let d(q,W) be refreshed correction and e be unknown next-target residual. For MSE the exact improvement from an additive gain g is 2g e^T d - g^2 ||d||^2 (divide by latent dimension for mean squared error). The posttarget value is a causal training label for a pretarget utility predictor. Learn E[e^T d | state] using available inputs, calibration and occasional randomized probes; use the correct compute budget including shadow evaluations. If d is computed only when the head runs, gate using cheap summaries independent of full retrieval, or account for a paid cheap first-stage retrieval. Compare uniform periodic and quota random as strong nulls. Avoid an oracle using current target or future block scores. The full-head residual identity offers a cheap architecture for a fixed feature map plus rank-limited mutable adapter. In a native model, freeze/cache adapter input features or version the features if the encoder changes online; do not assume freshness across mutable encoder updates.

Prepare a small native PyTorch unit/smoke harness with EMA target, variance/covariance checks, multihorizon predictive loss, causal recurrence and bounded low-rank fast adapter. Engineering validation can proceed separately from the blocked claim. Defer costly 5–20M training and confirmation of adaptive routing until a new contrast shows a meaningful effect against periodic/random baselines. No claim of full JEPA, trainable SSM, Transformer-sidecar generalization or planning from this toy.
