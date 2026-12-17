# SR-01: endogenous reward readout instrument

Status: development-only registration and synthetic instrument test. No native activation data was scored, no native causal claim, no confirmation release. Native traces are local/checkpoint-specific; the known BPD LENS-CAT work is recorded at https://github.com/MoralityLabAI/BPD/tree/8257cce802b3461c11c5ca30df582c4081a460a7. The LENS_NATIVE_GYM.md path was unavailable on main (404). Source motivation: Xu, Yuksekgonul and Zou, arXiv:2602.00986v3 (2026-11-04), https://arxiv.org/abs/2602.00986v3. Their sparse reward result motivates testing recurrent boundary features; it does not establish this transfer.

## Frozen development instrument

One row per independently generated source root and one predeclared visit (29). One task family and one checkpoint per invocation. JSON array rows: {root_id: string, split: 'train'|'development', family: string, visit: 29, y: 0|1, public: number[], x: number[]}. y is oracle-scored terminal correctness; all features must be available at the visit, without future tokens, label leakage, or intervention results. Choose a native MLP post-nonlinearity coordinate panel of 8–1024 units *before* reading labels; log exact tensor name, layer, coordinates, checkpoint SHA256, trace SHA256, root provenance, prompt template, visit and token position, extraction runtime/dtype and public feature definitions in a private input manifest. A panel is not a full-width neuron localization result. No automatic downloads. Verify root families and split lineage outside the adapter. At least 32 distinct roots per split with both classes; target 256 train and 128 fresh development per task family. Existing two Dory traces are instrument examples only. Do not use sealed or ARG-03-N protected data.

Baseline: regularized linear probability model of predeclared public logit margin, entropy and prefix-length features if available, with train-only normalization. Primary candidate: four coordinates ranked by absolute training residual correlation, refit with public controls. Dense same-panel ridge and eight fixed-seed four-coordinate random subsets are secondary diagnostics. All ridge penalties fixed at 8; clip scores to [0,1]. Primary descriptive endpoint: paired Brier-loss reduction vs baseline on fresh roots, with all per-root outcomes emitted. Report gain vs dense and strongest random subset, all random sets, and selection exposure. No development threshold tuning. Proposed screening threshold +0.02 mean Brier reduction versus baseline and strongest random subset; a pass permits designing causal calibration only. Never call the observational output a mechanism, PRM, or promotion authorization.

## Separate causal follow-up, not executed

SR-02: measure future oracle correctness of continuation at fixed prefix, comparing equal-budget extra recurrent pass vs baseline and predicting benefit with frozen visit features. SR-04: paired native direction intervention against sign-reversed, rank- and displacement-matched random and no-op arms; dose 1% of layer-state L2 norm, verify delivered displacement and full-head parity; report repair/corruption separately, net oracle accuracy and NLL. Independent unit source root within a fixed checkpoint and task family. Predeclare +0.08 absolute net correctness gain over strongest matched sham, measurement resolution from repeatability, 59 independent development roots minimum for 95/95 sham floor (eight matched shams per root), prospective 128 confirmation roots proposed but not generated or authorized; familywise alpha .05, primary candidate and three matched contrasts (four total). Run pinned EvalMath strict preflight with actual independent-root effects and per-root matched shams; no numerical floor, power, or readiness until then. Do not feed observational Brier or synthetic fixtures into causal preflight. The planner source read has Git blob SHA 0ff062f76f5534d9f18425f986ae3e750397f50c; skill blob c1c60a502e0e512b77387056da4e1036c68b09dc. See https://github.com/MoralityLabAI/EvalMath/tree/main/skills/evalmath-mechinterp-power. Actual causal comparisons: zero; actual native dose: none; actual native units: zero; matched causal sham floor: unavailable; verdict: BLOCKED_NATIVE_INPUT_AND_CAUSAL_PREFLIGHT.

## Replay

```sh
node probe.mjs --selftest > replay.json
node probe.mjs /local/authorized-dev-rows.json > /local/sr01-development.json
# causal only, once actual paired root effects and matched shams exist:
python /path/to/EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py --pilot /local/causal-pilot.json --strict
```

Synthetic fixtures are generated deterministically from embedded seeds 20261208 and 20261209. The JavaScript implementation was executed directly in the assistant's V8 isolate, including all nine assertions; Node CLI wrapper and hosted CI were not run. Receipt contains every synthetic root loss, fitted coefficient fingerprint, and all random arm results. Synthetic fixture outcomes are instrumentation only. Native data, raw private activations and weights remain local. No confirmation inputs accessed. No GPU spend.

Synthetic summary:

```json
{
  "signal": {
    "n_train": 256,
    "n_development": 128,
    "selected": [
      0,
      1,
      30,
      6
    ],
    "metrics": {
      "baseline": 0.1832369736645855,
      "sparse": 0.023217976931572556,
      "dense": 0.025672951606381115,
      "random": [
        0.18589641839752552,
        0.08465729542554712,
        0.19114795902513904,
        0.19552192017174005,
        0.0866535588938245,
        0.09243844701411305,
        0.0860605441408148,
        0.030674841954597614
      ]
    },
    "gain": 0.16001899673301295,
    "gain_over_dense": 0.0024549746748085584,
    "gain_over_best_random": 0.007456865023025058
  },
  "null": {
    "n_train": 256,
    "n_development": 128,
    "selected": [
      19,
      0,
      15,
      24
    ],
    "metrics": {
      "baseline": 0.18837309800590737,
      "sparse": 0.18674948342727696,
      "dense": 0.21842667737350693,
      "random": [
        0.19208460870830066,
        0.18880228997407103,
        0.18949226389798404,
        0.19784401733438617,
        0.18842773709251165,
        0.18879011136195334,
        0.18922924555680182,
        0.19242530892402399
      ]
    },
    "gain": 0.0016236145786304168,
    "gain_over_dense": 0.031677193946229976,
    "gain_over_best_random": 0.0016782536652346913
  }
}
```
