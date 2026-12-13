# NAN-THETA-03: LoopMoLE causal decomposition and geometric rank allocation

Status: PREPARED_CPU_REFERENCE_ONLY / DEVELOPMENT_ONLY. No native run, spend, sealed access, or confirmation release occurred in prep.

## Immutable inputs and verification

- Parent BPD commit: 2f8ea2cc4f822cf4709b6d1a5c1efa2a2767e544 (research/nan-theta02-bpd-logic-hillclimb). Read AGENTS.md, nan_theta02/RESULTS.md, campaign.py, mole_engine.py, nanbeige_deep_mod.py, logic_evals.py and HF_ARTIFACTS_MANIFEST.json at this commit.
- Prior artifact archive: https://huggingface.co/datasets/AlephFunk/nan-theta02-bpd-logic-hillclimb/tree/1d40dff4740f310627b0ad6680e9ab8b32ad66ea. Check manifest hashes against actual local bytes and independently record pinned artifact paths. Use only already-authorized local model weights; no automatic pretrained download. Prefer safe tensor loading; audit any legacy serialization before loading.
- Base model revision recorded by NAN-THETA-02: e46ac262e4e8baad8ac4c34ea96e49ab4d3a81de. Require the native 44 logical layer BF16 path and unchanged tokenizer/config. Quantized substitution is a separate experiment.
- EvalMath preflight.py Git blob bc45006d675378ab963aae42dd3270939e25e150; verify by git hash-object before running. Source: MoralityLabAI/EvalMath, skills/evalmath-mechinterp-power/scripts/preflight.py. Run --strict --report and keep exit code.
- Historical source pilot Git blob 77cf365a3021af53cbd1302bbcb7f8914b1c1db7 at parent, receipts/evalmath_pilot_bpd_theta27b_mole_v2_nanbeige.json.

Historical proxy subtracts trained-bottom-minus-base from MoLE-minus-base block by block. The 16 resulting item-block effects average +15.625 pp (sample SD 9.639 pp); the old bottom-minus-base values serve only as an unmatched surrogate, not a new matched sham. Scientific floor 8 pp, illustrative target 15 pp, 20-item block resolution 5 pp, 95/95 calibration, five comparison planning family. Strict preflight exit 2: AUDIT_PROVENANCE, BLOCKED; unsealed, independence unverified, sham quantile uncalibrated. The numerical 23-world planning estimate is invalid as a model-root power claim. This proxy cannot qualify any new intervention. Old reports remain immutable.

CPU verification in Python 3.13.5 / NumPy 2.3.5: `python geometry.py` passed 5/5 tests; byte-exact retrieved EvalMath script hash checked, strict proxy run exited 2. SHA-256:
```
8e3125bb36ab898cba97e54aa165d4d1145565eb8d62f9a6b283f27cdeb1db78  geometry.py
41f63917d87e08b739e92acdc67ad10c76f71a1e8cc1a04da6a390b145077437  pilot_proxy.json
abe38674b3c76cc30c72d164b3eb4d2812a85e0c7b3376252b92ca0ffe7f4b0b  preflight_proxy.json
```
Replay: run python geometry.py then python PATH_TO_PINNED_PREFLIGHT --pilot pilot_proxy.json --strict --report --out replay.json; exit 2 expected; compare replay.json with preflight_proxy.json. The native harness remains to be implemented on host. No GPU parity claimed.

## Research question

Can loop-indexed adapter freedom explain part of LoopMoLE's advantage at equal expert routing, train tokens and parameter budget? Do Theta's right subspaces or BPD's layer localization add value over ordinary matched alternatives? Can a train-only loop/family gradient Gram and right-energy spectrum predict where to allocate rank?

For each same-shaped physical matrix, collect per-loop, per-family gradient contributions g[t,e] from one frozen train-only loss convention. Verify g_tied = sum_t g[t] within dtype-specific numerical tolerance. Raw Gram G[(t,e),(s,f)] = Frobenius inner product of those gradients. Record norms, cosines, conflict fraction and eigenvalues, with zero-norm convention. Orthogonality is descriptive. Negative dot products, curvature and constrained update interference are separate questions.

For an orthonormal right basis V_t, the local captured-gradient energy is sum_e w_e ||g[t,e] V_t||_F^2. Top right singular directions of the weighted gradient stack maximize this surrogate under fixed rank. For two loops of the same physical matrix and equal per-rank cost, choose rank allocation maximizing the sum of the leading eigenvalues under r0+r1=32. See geometry.py. Across matrices use actual parameter costs, not an equal-rank-cost assumption. The surrogate neither guarantees loss reduction nor proves causal importance. Use blockwise FP32 sketches on GPU, fixed seeds and held-back TRAIN gradients to audit approximation error; do not materialize all dense gradient matrices simultaneously. Pilot layer L21.mlp.down_proj and L14, then other projections as budget permits.

## Budget and order (local RTX 5080 16 GB assumed)

Suggested hard deadline 8 hours wall-clock, last 40 minutes reserved for receipts, tests and push. No Colab or remote compute. Use batch 1, gradient checkpointing and existing native BF16 path. Stop before OOM using measured allocator peak plus headroom (aim <14.5 GiB); no swapping into an unregistered numerical recipe. Check competing GPU jobs; leave them untouched. If only 4 GB GPU or weights unavailable, run CPU/reference and receipt audit, record blocker. Smoke benchmark 8 updates and a small inference batch, measure seconds/update and seconds/item, make a resource plan before full runs. Never promise all arms. Partial paired blocks and all failure receipts retained; incomplete arms do not enter full-cohort paired comparisons.

### Stage 0: prepare and lock

1. Verify remote parent and branch head, read AGENTS.md and EvalMath skill. Run CPU tests, original NAN-THETA-02 tests where dependencies permit, historical proxy replay; inspect old checkpoint receipt and artifact hashes. Log environment, GPU driver, model config, tokenizer, source and input hashes. Check whether previous v2 expert reuse is byte-identical and whether dose receipts correspond to the selected checkpoint rather than last training round; remeasure loaded checkpoint dose.
2. Implement fresh DEVELOPMENT generator namespace, e.g. nan_theta03_dev_20261214_v1, with explicit independent source world IDs and canonical problem-structure hashes. Audit disjointness against only authorized old development/train/val/retention manifests and across new train/validation/evaluation. Renamings, paraphrases and reordered premises of one problem stay in one world. Freeze generated inputs, labels, split provenance, selection policy and arm priority before GPU evaluation. Use 32 new development roots per logic family, each with canonical + one semantic-preserving paraphrase where possible; separate arithmetic and mixed/novel-template stress items (32 each if feasible). Gold proof/verifier consistency mandatory. Mixed task must require both reasoning skills, and have an explicit verified answer; report unscorable cases. All are open development; no sealed cohort reads or release.
3. Freeze router trained only on historical train or new train; in primary trained pair use exactly the same router and routing decisions, identical expert labels, train-only per-family layer set, base weights, trace and minibatch stream, optimizer schedule, tokenizer and greedy inference parameters. Fixed training streams shared across matched arms; no validation-dependent rollback difference unless predeclared and report fixed-final as well. For inference ablations, use exact published checkpoints and fixed router.
4. Native smoke: original vs wrapper zero-delta identity, cache/uncached greedy parity, full-head logits tolerance and top-1, independent loop indexing, restoration after expert switch, no-adapter fallback equality, deterministic generation and correct loop-specific gradient hooks. Log actual trainable parameter counts, optimizer-state memory, adapter/bridge/gate norms and RMS residual displacement on train-only calibration prompts. Never infer dose from rank alone.

### Stage 1: frozen-checkpoint inference diagnostics

On identical fresh inputs and fixed decoding: base; original full v2; remove Loop-0 adapter; remove Loop-1 adapter; remove bridge (separate gamma and MLP if budget); remove Loop-1 gates; force family-mismatched expert with deterministic family derangement; force base on all; evaluate router on paraphrase, mixed tasks and OOD. Ablations are zero-dose lesion tests, explicitly not physically matched. Add deterministic random orientation / sham adapter perturbation on the same layers and pass, calibrated on train-only prompts to match RMS residual displacement within 10% and report state radius, actual displacement distribution and future-logit changes. No calibration on scored readout. Never label uncalibrated perturbations matched. Record routing abstention, recovery and regression counts, per-family and per-world effects, proof validity, decode tokens and latency. Keep old 320 solely as exposed regression diagnostic. If checkpoint/hash or parity fails stop native lane and preserve receipt.

### Stage 2: bounded matched training (priority over broad sweeps)

Fixed first two families: constraint_order and syllogism_fol, selected from historical results before fresh readout. Start with 80 updates per family per arm (grad accumulation 4, batch 1; same batch stream, actual nonpadding tokens and LR schedule). Use frozen train-only prebuilt verified traces; no arm-specific new STaR traces in primary controlled comparison. Three-way priority A/E/B; complete each matched family/seed block before adding another. First family constraint_order then syllogism_fol; first seed 30391, paired second seed 30491 if time. Fit seeds share the one base model root; count separately. Shortened recipe labeled matched short-run, not full v2 replication. Report per-expert, pooled and conditional-on-routing ITT results, including failures, with all arms evaluated on identical inputs. Original checkpoint evaluated separately.

| ID | Arm | Contract |
|---|---|---|
| A | Loop-specific rank-16/16, Theta subspace | Reference with BPD layers, bridge/gates |
| E | Tied rank-32 per matrix | Same routing, bridge/gates, trainable parameter budget and schedule; report measured dose |
| B | Random rank-16/16 orthonormal basis | Same architecture and initialization scale; same bridge/gates and layer locations |
| C | Ordinary weight-SVD right basis | Same rank, training and layers |
| D | Random layer selection | Match parameter count and projection type; keep bridge/gates |
| F/G | Loop 0 only / Loop 1 only rank-32 | Same parameter budget and training |
| H | Bridge-free | Report reduced parameters; add matched-capacity or dose control before causal interpretation |
| I | Train-only geometric rank allocation | r0+r1=32 per matrix, same total trainable params; compare both a fixed-rank gradient-basis control and Theta baseline; distinguish basis vs allocation |

Primary new contrast A-E, secondary A-B. For any additional completed arms register actual comparison family and report Holm across applicable comparisons. If time left prioritize a second matched seed and SVD control before adaptive rank arm. Stage 3 may be CPU-only if time. Pairwise reporting always includes exact item join, world-level effects and recovery/regression; require actual optimizer updates, nonpadding train tokens, parameter counts and estimated forward/backward compute. Training contrasts describe the complete intervention if endpoint dose differs. For a separate causal perturbation claim use dose-matched activation intervention/sham on same pass and layers. No hidden test-driven recipe changes.

### Stage 3: geometry and causal discrimination

Compute Gram and spectrum on training data only for L21/L14. Report gradient-additivity residual, orthogonality, negative cross-family dots, spectral energy captured by Theta/random/SVD bases and held-back TRAIN projection residual. Freeze rank allocation before evaluating any new development cases for I. Compare energy prediction against measured loss changes on held-back TRAIN samples, and report activation dose and finite-step discrepancies. Test whether the same-pass matched random direction changes correct outcomes less than the structured direction; a larger perturbation is not evidence of geometry. Optional A/B/E second fit seed precedes extra arms. Keep exact small-matrix math and native observational findings in separate evidence lanes.

## Statistics and stopping

Primary endpoint paired accuracy gain A-E on all registered matched fresh worlds (macro-average across the two planned families), directional minimum +8 pp, target +15 pp for planning, retention stress reported separately. Root unit for conditional task generalization: independently generated canonical source problem world; its paraphrases are repeated observations, and family-stratified pooling is explicit. Training architecture generalization unit is independently trained model checkpoint root; overnight n=1, so architecture-level inference remains development only. Planned fresh readout n=32 per family, 64 primary task worlds, 128 paired items if every world has two forms; report actual counts. Fit seeds are a sensitivity audit. For inference lesions report diagnostic direct contrasts, primary matched A-E training contrast and A-B; each claim needs separate null calibration. Do not pool arms as independent data or use historical proxy's 23-world number for power.

Run EvalMath preflight before GPU expansion using independent development-world effects and genuinely matched sham variation if available; absence means explicit blocker, run only bounded development diagnostic. For 95/95 population tolerance bound at least 59 independent matched sham worlds of the relevant claim unit required. Run strict --report again on new receipts with correct unit and matched sham family, unsealed development flag and no confirmation authorization. Record all blocked reasons. Use exact paired binary McNemar only on independent item pairs, group paraphrases by world and use world-level signed inference/bootstrap; Holm for registered family and report actual comparisons and all selection exposure. No sealed split generated or opened. All code/results/negative evidence survive budget or gate failure.

## Handoff

Reserve 40 minutes. Produce RESULTS.md, environment.json, REGISTRATION.json, source/split/arm and token-budget manifests, phase timings, full paired scrubbed receipts and SHA256SUMS.txt; archive large authorized checkpoints only to an already approved destination with immutable revision and checksums, otherwise local path and blocker. Run geometry.py, original unit tests and new runner tests; log failures/skips. Scrub private/protected data, credentials and absolute personal paths. Commit and push to research/nan-theta03-loop-geometry without force, verify exact remote commit plus bundle and record CI separately. Preserve every partial/failed arm. No merge, no automatic confirmation. Return commit-pinned URI, remote verification, local and hosted test outcomes, costs, strongest competing explanation, and one next decision.
