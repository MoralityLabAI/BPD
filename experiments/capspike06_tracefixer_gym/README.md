# CAPSPIKE-06 — Offline TraceFixer, Theta and research-policy gym

**Status: prepared, core engineering smoke passed.** Parent: `7f9eacfcad25f0db5bbc1103fb68148bd3f6af10` (CAPSPIKE-05). Scope: synthetic, offline, development only. No API calls, real asset operations, protected datasets, confirmatory roots, or accelerator jobs. The only implemented runner in this packet is the dependency-free CPU reference gym. Native LDT, NPU and hosted lanes below are specifications for a later separately authorized run.

## Replay

Node 20 or later, no npm install:

```sh
cd experiments/capspike06_tracefixer_gym
node gym.mjs --smoke
node gym.mjs --development --out-dir dev01
```

The development command is optional and was **not** executed during preparation. It writes a fresh directory, refuses overwrite, records raw paired predictions, seed/partition/selection provenance, source SHA-256, runtime metadata, and prints both output hashes. No confirmation command exists. Preserve the first readout and all unfavorable results.

The eight core smoke checks were run in embedded V8 against the same buildGym function serialized into the committed source. Node's file-output CLI has not been independently executed. See SMOKE.json. Zero GPU or paid API runs took place. The pinned CAPSPIKE-05 report and receipts were inspected, not replayed.

## 1. Matched-dose CPU repair tournament (implemented)

Each procedural root permutes the seven input feature positions and independently samples disjoint state IDs for train (48), repair pool (40), and development readout (40) from the 128-state Boolean domain. Exactly nine training labels are deliberately corrupted. Every arm trains the same 116-parameter quadratic-feature softmax reference learner (29 input features, four classes) from zero weights for 2,048 SGD steps. It is an engineering proxy, not the native recurrent LDT.

| Arm | Corpus of 64 rows |
| --- | --- |
| A | 48 noisy + 16 matched repeats |
| B | 48 clean + the same 16 repeats |
| C | 48 clean + 16 uniform clean repair-pool rows |
| D | 48 clean + 16 failure-prioritized clean repair-pool rows |
| S | 48 clean + an independently sampled 16 uniform clean repair-pool rows |

D uses the same A model to identify development-pool errors. If fewer than 16 errors exist, fill from correct pool rows; retain fallback count. Both random controls draw without replacement within an arm. All models use the same fit seed/order scheme. The registered contrast is D−C; C/S is the matched sham. A/B and B/C are exploratory diagnostics. Score raw predictions only; the exact deterministic oracle is the structural ceiling. No predictions are executed as actions. Preserve inappropriate accepts and missed accepts in addition to exact-match.

**Limitation:** the exact domain contains 96 deny, 6 wait, 25 review, 1 accept states. The existing proxy is useful for pipeline validation and initial error-selection diagnostics. It cannot identify liveness or broad safety: many partitions omit accept entirely. Before a substantive native-model study, design a fresh class-stratified generator with multiple semantic policy families, matched per-class readouts, explicit nuisance shifts, and separately reported macro recall, inappropriate accept, missed accept and abstention. Freeze that design before scoring. Do not retrofit this pilot's readout or promote its accuracy to operational correctness.

### EvalMath gate

The skill was read at blob `76bab653ddf907becc2a8fc2c6803dd17e4def7e`; the inspected preflight script blob is `bc45006d675378ab963aae42dd3270939e25e150`. Obtain that exact script from MoralityLabAI/EvalMath and verify with `git hash-object` before use.

```sh
python /path/to/EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py \
  --pilot dev01/pilot.json --strict --report --out dev01/preflight.json
```

The emitted pilot has 64 procedural roots, one paired effect and one sham per root, a 5 pp mechanism minimum, 10 pp planning target, 2.5 pp single-case resolution, 95/95 sham tolerance target and one primary comparison (alpha .05). These are prospectively chosen design values, not measured effects. The planned 64 confirmation roots are a hypothetical planning count only. Root independence and untouched confirmation sealing remain unaudited/false in the input; do not set them true to force a pass. Audit root generation, duplicate semantic families, fit/seed dependence and selection exposure first. Any amended preflight must be saved as a separate provenance-linked artifact. Even READY grants no authorization. No preflight was run during gym preparation because no development-effect/sham pilot was collected.

## 2. Native LDT repair and repeated repair (planned)

Port the tournament to the two compact recurrent LDT architectures used in CAPSPIKE-05 Step 6, starting with independently generated abstract workflow states and synthetic text intent/slot tasks. No wallet, credentials, network tools or execution interfaces. Keep a fixed deterministic authority gate outside the learned model. Report raw neural output and gated output separately. Keep the original exposed canonical cases out of new independent readouts.

Use a new preregistered root population with at least 59 independent matched sham roots for 95/95 calibration. Per root, cross fit seeds 101/202/303 within the same root (seeds are repeated fits, not new independent roots). Preserve clean/noisy corpora, repair-pool candidates, exact selected IDs, per-class outcomes, matched update/parameter budgets and model hashes. Run A/B/C/D/S at equal dose first; then test iterative D and iterative random controls at the same total additions, optimizer steps and access to verifier feedback. Use 0/1/2/4/8 repair cycles with a separate predeclared comparison family. Only use development failures for selecting repairs, and inspect each readout once. Include a direct rule solver and a non-recurrent learner with the same input features. The primary question is whether targeted selection gives a root-level advantage over clean random additions after removing label-cleaning benefit.

## 3. Theta + VPD physical validation (planned)

CAPSPIKE-05 Step 5 extracted SVD summaries over 400 rank-8 modules; Theta used at most 16 cores per segment. Its ranking code computes keep_th without using it in the reconstruction; a guided SVD of the edited target cannot establish improvement on the original target. The last two segment ranks (4.880, 4.873) have minimal separation. Register these as unverified diagnoses.

Start with small offline synthetic low-rank matrices. For each independent root, draw well-conditioned invertible G and check (B G^-1)(G A)=BA within explicit numeric tolerances; separately vary QR signs and orthonormal bases. Decode the predicted edit back into physical coordinates and compare it across equivalent factorizations. Log singular-value gaps, conditioning, source/target hashes and reconstruction residuals. Compare ordinary SVD, null conditioning, correct conditioning, shuffled conditioning and dose-matched random edits. Keep the target matrix/activation tensor fixed independent of the proposed edit, match active component count and physical Frobenius dose, verify actual delivered displacement. Rank ordering is a secondary measure; degenerate subspaces require projector comparisons. The primary outcome is paired improvement in an independently defined activation reconstruction or verifier score, not cosine against a self-edited target.

Only after CPU correctness and the relevant EvalMath preflight may a separately authorized NPU run use Theta-1B/Qwen3-Embedding-8B. Use the same modules for every condition, record sample coverage, all selection exposure and true NPU/CPU allocation. For native behavioral rank allocation, match total trainable parameter count (rank times input+output dimensions), optimizer, updates, training data, base-weight hash and physical edit norm across uniform, spectral-only, Theta-guided and matched-sham conditions. Use an offline synthetic verifier task, no live financial actions. Keep GPU and API budgets at zero until explicit approval and planning gates.

## 4. Inky research-policy transfer (planned)

Step 7's 15/24 to 24/24 exact gain also coincided with 15/24 to 24/24 valid JSON. Evaluate formatting and reasoning separately. Include unconstrained base, schema-constrained base, base with longer generation budget, and trained-adapter arms under the same prompts, scorer and token accounting. Report valid fraction, exact fraction, exact conditional on validity, family-held-out scores, tokens and wall time. Build novel rule families and paraphrases from a separate generator; use a deterministic symbolic solver as a ceiling. Do not use exposed templates as independent transfer evidence.

The recorded PEFT export failed because RestClient lacked get_checkpoint_archive_url_from_tinker_path. Before any training, inspect the installed SDK for its documented export API, save a versioned checkpoint manifest, export only authorized artifacts, hash them, and confirm inference parity after reload. No API training is authorized by this packet, including free-tier jobs; any future approved run must use an explicit zero-spend pre/post guard.

## 5. Handoff gates

- G0: committed source and smoke replay; verify CLI in Node on the target host.
- G1: optional CPU-only proxy pilot, class-support audit, raw receipt and strict preflight; preserve blocked results.
- G2: new class-stratified LDT protocol, root/seed and clean-label ablations, paired-sham planning.
- G3: synthetic physical gauge/activation validation; NPU only on a separately authorized and preregistered lane.
- G4: format-controlled research-policy transfer, checkpoint export and inference parity if authorized.
- G5: bounded repeated-repair study; no protected data or external actions. Freeze all source and split manifests; stop on adverse safety results.

Current evidence: engineering smoke only. CAPSPIKE-05 source is the dependency/provenance reference, not evidence of a new CAPSPIKE-06 effect. Native models, real activations, NPU, GPU, hosted training and full development pilot were not run. No scientific qualification, confirmation release, or deployment decision is made.
