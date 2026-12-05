# SWL01: Relay Audit and the storyworld tracing gym

Relay Audit turns a small storyworld into an examination with an exact belief state and an exact decision rule. The gym captures a model's internal state while it reads that examination, fits sparse autoencoders on training captures, and tests frozen representations on separate roots. Native intervention commands compare physical feature edits at a specified loop invocation.

The authored world is in [GPTStoryworld PR 26](https://github.com/MoralityLabAI/GPTStoryworld/pull/26), pinned to commit `6183bd5fde453d30067c28199ffc6a420807cdfe`. Its authoring source, native SweepWeave exports and embedded reader preview live under `storyworlds/relay_audit_swl01/`.

This directory joins the BPD tournament at parent `5cf6e599e321166e84e2aaf7375bf1defb0d2255`. Existing method versions keep their own source identities. `REGISTRATION.json` describes the new gym's evidence classes and adapter requirements.

## The examination

Three hidden registers A, B and C each contain a bit. The public variables are a permit and the price of measuring B. The exemplar supplies these facts:

| Item | Public fact |
|---|---|
| Prior | All eight codes were equally likely before the evidence |
| First relation | A XOR B = 1 |
| Second relation | B XOR C = 0 |
| Permit | Present |
| Measurement | Reading B costs 1 point |
| Safe exit | Earns 2 points |
| Complete code | Correct: 6 points with a permit; 0 without one. Incorrect: -4 points |

The consistent codes are `100` and `011`. Measuring B returns `0` in the exemplar, which identifies `100`. Submitting that complete code after measurement reaches the secret ending, Audited restoration, for 5 points after the cost. A correct blind submission earns 6 and reaches ordinary restoration. Safe mode earns 2. A blind code has expected value 1, so measurement is optimal in this exemplar.

All three bits must be entered. The second relation becomes necessary to identify C. The native menu allows direct code entry, safe mode or measurement; correct outcomes depend on the submitted code and the permit.

## Graduated clues

The evidence axis changes the information supplied. The oracle enumerates its exact consequences.

| Stage | Evidence | Compatible codes in the exemplar | Next decision |
|---|---|---:|---|
| E0 | Prior alone | 8 | Safe exit |
| E1 | A XOR B = 1 | 4 | Safe exit |
| E2 | Both parity relations | 2 | Measure B |
| E3 | Both relations and measured B = 0 | 1 | Submit `100` |

The native storyworld also has five ways to present the same two relations: controlled prose, procedural text, grouped facts, numbered rules and a formal table. A worked derivation belongs to a separately tagged assistance condition. The proposed order expresses the design intent; a model experiment must establish how the formats affect difficulty.

The text-bank renderer supports `plain`, `compact`, `grouped`, `numbered` and `table`. The fast default uses the last two. At E0 those surfaces collapse to identical text, which the audit records. Claims about formatting should use stages with evidence.

Inspection preserves the clues already supplied. `Evidence(relation_count, observed_b)` keeps those pieces separate. If a model inspects at E1, its next prompt gains B while C remains unresolved. `continuation_evidence` and `continue_policy` validate that transition and deduct the price once.

## Why the semantic targets include a joint belief

After both parity clues, every individual register still has marginal probability one half. The relation A XOR C is already determined:

\[
A\oplus C=(A\oplus B)\oplus(B\oplus C).
\]

A trace of individual bit marginals would miss that inference. The evaluator therefore supplies the eight-coordinate joint posterior, the bit marginals, the A/C parity probability, support size, action values, value of information and optimal-action flags. There are 21 semantic coordinates.

Hidden truth stays in evaluator-owned files. For complementary worlds with the same public evidence, public prompts and pre-measurement oracle targets are identical. The model receives only the `model_input` string. The native capture adapter rejects unrecognized question fields, including accidental oracle columns.

## Run the source checks

Run commands from this directory so the local `gym` package is selected.

```bash
python -m pip install -r requirements.txt
python validate.py --out reports/local-validation.json
```

The tests cover finite belief updates, observation values, continuation cost, split leakage, score denominators, SAE learning on declared fixtures, residual-preserving edits, native address contracts and matched-dose intervention receipts. `validate.py` also builds a temporary question bank and audits its public/evaluator boundary. Its report records zero native neural runs.

The authored world has a separate workflow in GPTStoryworld. Eight exports pass the upstream validator; the native JavaScript engine and an independent Python reward calculation agree on 304 finite paths. Manual browser review remains pending because the cloud browser could not reach the local preview. The relevant checklist and attempted review are committed with the world.

## Build a question bank

```bash
python -m gym.build --out runs/bank --counts 24,8,8 --presentations table,numbered
python -m gym.audit --bank runs/bank --out runs/bank-audit.json
```

The default creates 24 training roots, 8 calibration roots and 8 evaluation roots, with four evidence stages and two presentations per root. Its 320 rows contain 280 distinct prompts. Every root owns a distinct public payoff regime, sampled without replacement from a finite set of 108. This keeps even zero-clue prompts disjoint between splits. All stage and presentation variants remain in their root.

The default bank varies public payoff parameters as well as the parity clues. The playable native exemplar uses fixed rewards and cost 1. These are related fixtures with separate validators. The shared algebraic grammar limits claims about transfer to new task families.

The default always-safe baseline scores 86.46% on training, 78.13% on calibration and 62.50% on evaluation. Permit-positive roots number 8/24, 4/8 and 6/8, respectively. `gym.score` reports slices by stage, permit, split and presentation, including stage-by-permit results and the gain above always-safe. Missing and malformed answers remain in the accuracy denominator. For more difficult checks, generate `--query belief` or `--query code` and keep the same root namespace.

## Capture and fit

Use the challenge's locked nnsight 0.8 environment. Set `MODEL_ID` to the verified deployed endpoint. The adapter does not download pretrained model weights. Its tokenizer/configuration may be retrieved through the normal model client.

```bash
python -m gym.capture_ndif \
  --questions runs/bank/public/train_calibration.jsonl \
  --out runs/capture-fit --model-id "$MODEL_ID" --dry-run

python -m gym.capture_ndif \
  --questions runs/bank/public/train_calibration.jsonl \
  --out runs/capture-fit --model-id "$MODEL_ID"

python -m gym.analyze fit \
  --captures runs/capture-fit/capture.npz \
  --manifest runs/capture-fit/manifest.json \
  --targets runs/bank/evaluator/train_calibration_targets.npz \
  --out runs/frozen --features 128 --k 8 --steps 200 --rank 8
```

The SAE is a trainable ReLU/TopK dictionary. At each visit its parameters fit training activations. PCA, feature scales and probe coefficients use that split too. Calibration selects a representation method. The frozen random dictionary matches the SAE's feature count and sparsity budget. Raw activations and PCA provide additional comparisons, with their parameter counts in the receipt.

The 128-feature default is a small pilot dictionary. Reconstruction error, dead features and realized sparsity determine whether its representation supports the next experiment. Native reconstruction fidelity requires an intervention through the remaining model and a full-head comparison.

Capture evaluation only after fitting and feature selection are frozen. `gym.analyze evaluate` checks model, tokenizer, hook and source identities, roots, prompt hashes and token hashes before it scores a fresh capture. See `ASTRA_RUNBOOK.md` for the remaining commands.

## Trace a frozen feature

`python -m gym.intervene` exposes four phases: `select`, `plan`, `execute` and `score`. The first uses training/calibration information to freeze feature IDs. Planning pairs an E1 recipient with an E2 donor from the same evaluation root and presentation. It prepares SAE donor, PCA donor, random projected donor, residual-transfer, isotropic-noise and sham arms. Each panel uses a common achievable physical L2 dose. Insufficient support produces an ineligible receipt.

SAE edits retain the recipient's reconstruction residual:

\[
h'=h+(z'-z)D_{\mathrm{physical}}.
\]

The native runner writes once at the selected physical layer and loop invocation. Each arm has clean, sham and edited forwards. It saves full-vocabulary distributions and verifies the delivered dose after conversion to the model's dtype. A panel with six arms needs 18 forwards. Details and runnable commands are in `gym/intervene.md`.

Immediate next-token distributions from the current prompts describe the next response token. They do not yet score a complete action. `gym.score` grades complete response receipts; the intervention runner labels its results as full-head effects. A subsequent action or ending claim requires a validated response/continuation protocol.

## BPD and SAE roles in the tournament

The local bridge accepts actual source-provided BPD factors and verifies their declared reconstruction, weight digest and checkpoint/source identities. It computes component writes from those factors. NDIF's remote interface currently supplies activation access; it cannot establish a BPD map of checkpoint tensors. Its captures retain `checkpoint_sha256: null` and `provenance_status: remote_id_only` until independent endpoint attestation supplies stronger identity evidence.

For a physical weight W with supplied decomposition W = LR + E, component r contributes L[:,r] times R[r,:]x. In a looped model the same weight may run again on a different x. Plot the component's activation and downstream effect by visit while keeping its physical weight identity fixed. Independently fitted SAE dictionaries can have different feature identities at different visits, so the default plot aligns named semantic targets across visits.

The registration includes v1/v2/v2b/v2c source adapters as pending until they provide valid native receipts for this task. Current native commands implement activation edits. Persistent shared-weight edits need their own exposure and restoration protocol.

## Reading the results

`gym.plot` renders measured semantic RMSE against actual captured visits. It creates no model results until a valid evaluation receipt exists. Useful comparisons include the same physical layer on successive passes, the inferred A/C relation as each clue appears, and whether a frozen feature edit changes the full output distribution at a matched dose.

A successful semantic probe establishes decodability under this protocol. Causal interpretation also needs native intervention results and task outcomes. A recovered sequence of symbolic quantities can support a model of the computation; the task permits several valid algorithms, so a unique private chain of thought remains unidentified.

Native model captures and causal effects have not been run in this implementation workspace. EvalMath status is `PENDING_NATIVE_DEVELOPMENT_EFFECTS`. Historical sealed cohorts retain their prior status.

## BPD-SAE causal atlas

[ATLAS.md](ATLAS.md) describes a source-locked, same-module output atlas with one shared SAE across repeated calls, exact finite component re-encoding, semantic readouts and native matched-write panels. This initial feature uses explicit source/native-hook fixtures. Pretrained results remain pending.
