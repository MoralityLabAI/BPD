# BPD-PHASE-04: derivative precision and finite-dose transport

Development-only follow-up to PHASE-03 (routing-biased 20,368-parameter surrogate). No new training, production Inkling/BPD weights, GPU, protected roots, or confirmation. Read BPD AGENTS.md and EvalMath mechanistic-resolution skill. The upstream preflight.py Git blob is 0ff062f76f5534d9f18425f986ae3e750397f50c; strict preflight on PHASE-03 checkpoint-level effects and matched shams returns REDESIGN_OR_PILOT_ONLY. The scientific floor is 2 pp, four registered comparisons, hypothetical 64 checkpoint confirmation units; only three checkpoint-level pilot units, observed mean zero, worst sham 1.302 pp, no 95/95 sham quantile, independence unverified and readout unsealed. Planner's conditional normal estimate is seven units for hypothetical 5 pp target, but the failed gates block any confirmation authorization. Report graph roots separately, with dose repeated within root.

## Protocol and results

Three frozen checkpoints, 192 fit/128 dev/256 readout roots each; disjoint from all prior per-checkpoint roots and training root IDs. Two fixed noise fractions 1.5 and 2.0. Same six signed clean-fit PCA axes (rank 3) at L2 dose 0.15 times median centered clean h4 radius; compare ridge finite-dose margin secants, FP64 gradient predictions, denoising, random, shuffled secant, zero. Secondary abstention when predicted secant gain below 0.01, privileged bank oracle, noise-direction matched oracle and exact undo. All six conditions meet the competence/repair opportunity gate. No tuning or confirmation. All 768 test graph roots reused across two doses; 1,536 cases, 1,301 correct corrupted baseline. Four registered primary-family contrasts (secant vs gradient, denoise, random, shuffled); no p-value or population inference. Root IDs and compact paired outcomes archived in paired_bits.json; full traces in local ZIP.

| Arm | Repairs | Harms | Net |
| --- | ---: | ---: | ---: |
| Secant | 22 | 24 | -2 |
| Gradient | 26 | 23 | 3 |
| Denoise | 16 | 32 | -16 |
| Random | 26 | 17 | 9 |
| Shuffled | 25 | 22 | 3 |
| Gated secant | 22 | 22 | 0 |
| Matched noise oracle | 42 | 1 | 41 |
| Exact undo | 235 | 0 | 235 |
| Bank oracle | 71 | 0 | 71 |

All non-oracle arms zero clean harms. Secant vs gradient -0.326 pp; denoise +0.911 pp; random -0.716 pp; shuffle -0.326 pp; zero -0.130 pp. None reaches 2 pp improvement, one checkpoint negative versus zero. Oracle within bank recovers 30.2% of failures; oracle chooses with readout labels, not a deployable policy. Gated secant has lower dose exposure; separate secondary comparison. Exact undo uses unequal dose and privileged corruption. Full bank forced edits matched in L2; no equal-dose inference for abstention or exact undo.

## Numerical finding

Median relative central-difference error over six conditions, step fractions 1e-2/1e-3/1e-4/1e-5/1e-6: FP32 606448/101.36/1036.60/8584.35/85947.56; FP64 605298/0.003323/0.00016389/0.00005643/0.00049700. At large steps both precisions fail local linearization; at small steps FP64 resolves cancellation. Nine of 768 dev root-dose directions exceed abs derivative 1e-6; these are repeated measurements across doses. Median abs FP64 directional derivatives across conditions ~1e-11. Full-dose absolute margin RMSE 1.54 to 4.04. The near-zero gradients and finite-step nonlinearity explain why numerical correction alone has limited value; this is an instrument diagnostic, not a proof of mechanism. The primary causal contrast remains negative.

## Replay and limitations

Run `python preflight.py --pilot pilot.json --out preflight.json --strict` (expected exit 2); `python run.py` requires archived PHASE-02 routing checkpoints and traces and PHASE-03 traces beside this directory; `python audit.py` replays all six conditions, split identities, dose, bank oracle, and causal counts, passed 6/6. Runtime 2.5885 s, peak RSS 402168 KiB. Audit does not independently refit regressors or verify derivative diagnostics. All comparisons conditional on three reused checkpoints; no sealed confirmation, no hosted CI. Binary NPZ trace artifacts remain in local archive, checksummed. Next: graph-context-aware candidate scoring, using calibration targets only; a direct finite-dose margin or success classifier with matched context-blind/shuffled controls and explicit abstention. Register before opening fresh graph roots; further cross-model claims require independent trained checkpoints and sham calibration.
