# TRN-05: supervised loop-aware translator results

Source: [Phase2 TRN05 supervised loop lens CI, run 47527967420](https://github.com/MoralityLabAI/BPD/actions/runs/47527967420). Artifact 15935689026, SHA256 fd5c54b618bfa90bdd6dc6fb16b159ac8fcdeaea6d5365c05a289c52af01c71a. The connector reports source ref b2ca34b3fecc659327f8a054dee46e362e820cdd; its full Git object identity could not be resolved independently. The run, files at the named branch, downloaded archive and archive contents were available. This is structured development evidence, not an official NDIF submission or native Inkling score.

## Training contract and coverage

The 32-dimensional tied-attention teacher (9,325 parameters after wrapping) trained for 2,000 updates on 9,216 structured cases from 64 generator contexts. Teacher competence is 288/288, including all represented graph, query, stage and action-class cells. Intermediate token targets on action prompts are exact outer parity at E2 and the inferred complete code in printed chain order at E3. The teacher output on these prompts is an action token, whereas the supervised lens targets the intermediate. The held-out graph changes the variable naming, not the reasoning grammar; the teacher was trained on all three graph variants.

Map discovery used 24 independent contexts, 96 source panels and 384 signed finite-response rows (1,056 trace/selection forwards). Original TiedComponentLinear query factors are SVD initialized, not behaviorally trained. All source panels passed. A shared clean-trained TopK6 32-feature SAE was fitted across three post-loop residual reads; normalized reconstruction MSE .0158003, inactive fraction .15625.

Ten map-conditioned translator arms, two paired initialization/batch seeds, two nested incremental label budgets of eight and 32 roots: 40 fitted lenses, 240 AdamW updates per lens, 9,600 updates overall. Each has 4,749 trainable parameters. All receive the same raw current residual, visit indicator, four map coordinates and fixed-width descriptor input. All receive the same intermediate labels and native finite-effect supervision. The frozen native norm/unembedding reads the bounded learned correction. Each read depends on its own activation and frozen parameters. All arms share the 24 labeled map roots; incremental eight-root training is therefore not an absolute eight-shot result. The auxiliary target is actual native final-head probability change; no intermediate oracle label is invented for edited activations.

## Fresh development readout

Each population has 24 distinct generator roots and 96 action-prompt cases, three visits, two paired lens seeds. Entries are mean exact full-vocabulary top-one accuracy across seeds and visits.

| Lens | Seen graphs, +8 | Seen graphs, +32 | Withheld graph, +8 | Withheld graph, +32 |
|---|---:|---:|---:|---:|
| Plain trained | 61.2847 | 80.0347 | 63.7153 | 81.2500 |
| Clean supervised | 62.3264 | 79.8611 | 64.4097 | 81.4236 |
| SAE | 62.5000 | 78.2986 | 62.3264 | 81.7708 |
| BPD native | 61.4583 | 78.4722 | 62.6736 | 80.2083 |
| Joint BPD-SAE | 59.2014 | 77.9514 | 62.1528 | 81.5972 |
| Joint random-source-SAE | 61.6319 | 78.8194 | 63.5417 | 80.5556 |
| Joint no descriptor | 59.7222 | 77.9514 | 60.2431 | 80.3819 |
| Joint shuffled descriptor | 59.0278 | 77.0833 | 62.3264 | 80.9028 |
| Random map 0 | 61.8056 | 80.9028 | 64.0625 | 81.0764 |
| Random map 1 | 59.7222 | 80.3819 | 62.1528 | 81.7708 |

Prespecified primary contrast: +8 budget, withheld graph, joint component vs equally supervised joint random-source. Difference -1.388889 percentage points; 5 positive, 7 negative, 12 tied roots. At +32 the descriptive difference is +1.041667 pp; compared with plain translator +.347222 pp. Joint NLL .68123984, plain .63071972 at +32 on the withheld graph. On seen graphs joint accuracy trails plain at both budgets.

Direct head, native full-sequence suffix and their standardized blend have zero exact top-one intermediate accuracy on these action prompts. This is a consequence of the explicitly trained structured output protocol, which separates final action and intermediate token IDs. It is not a comparison with accepted competition coda. The native suffix replays the final action output.

EvalMath: REDESIGN_OR_PILOT_ONLY. The observed effect is below the five-point minimum, 24 independent contexts cannot establish the 95/95 sham envelope, and no confirmation population is sealed/allocated. Repeated visits, seeds and cases within a context are not independent roots. No scientific winner.

## Independent checkpoint replay

The downloaded CI archive contains 241 members. Its ZIP hash and 235 referenced member hashes were verified. Independent functional PyTorch (2.10.0 CPU) reconstructed the structured public inputs and intermediate/action targets, replayed native teacher source and intervention computations, clean residuals, native direct and suffix logits, loaded tensor-only frozen lens checkpoints, and independently evaluated all 23,040 saved lens readouts. 11,029 numerical/identity/coverage checks, zero mismatches. This includes 1,040 independent teacher batch-forward/suffix invocations and all 96 source panels. Maximum absolute teacher edited residual error 1.55e-6, maximum lens logit replay error 6.68e-6, all top-one predictions identical. Maximum source dose norm error 6.60e-8. Split root/prompt/token hashes are disjoint. No independent optimization replay or factor retraining.

## Posthoc frozen-lens input ablation (exposed population)

These are interventions on the trained translator inputs, not on the native teacher and not retrained controls. No new model fitting. On the withheld graph:

| Lens/budget | Full accuracy (%) | Descriptor zeroed | Map coords and descriptor zeroed | Standardized raw feature block zeroed |
|---|---:|---:|---:|---:|
| Joint BPD +8 | 62.1528 | 60.2431 | 56.7708 | 25.5208 |
| Joint random-source +8 | 63.5417 | 61.4583 | 58.1597 | 28.8194 |
| Joint BPD +32 | 81.5972 | 75.1736 | 71.3542 | 19.2708 |
| Joint random-source +32 | 80.5556 | 77.0833 | 71.1806 | 20.6597 |
| Plain +32 | 81.2500 | 81.2500 | 76.3889 | 10.4167 |
| SAE +32 | 81.7708 | 80.3819 | 72.7431 | 13.8889 |

For the +32 joint BPD lens, descriptor removal changes 11.6319% of top-one readouts and increases NLL from .68123984 to .88203016. Removing both map coordinates and descriptor changes 18.2292%. The mean first-layer preactivation contribution norms for the raw, map-coordinate and descriptor blocks are 5.3151, 1.1465, 1.1118. Mean correction radius / clean residual L2 is 1.3953. Zeroing the raw feature block still retains the original residual skip path. Ablation shifts the trained input distribution; use these as map-use diagnostics only. The matched retraining comparison remains the relevant BPD-specific test. Descriptor use is real in this frozen translator; a transferable BPD advantage remains unresolved.

At fixed visit, descriptor z C_t is a deterministic linear transform of z. With a concatenated first affine layer, its contribution can be absorbed into an effective visit-conditioned map-coordinate weight. Thus the descriptor offers an inductive bias for sharing parameters across visits, not additional independent activation information. Unrestricted residual correction and raw access give the model a bypass. Native probability changes are also small (RMS about 2.38e-6 component and 1.28e-6 random), whereas intermediate probe finite changes can be large. The auxiliary loss uses a 1e-5 scale floor. Further causal supervision should use validated action log-odds or centered logits where saturation is the bottleneck.

## Next design

Keep this entire population exposed. Preregister a gated low-rank translator whose trainable correction is explicitly routed through the transported span, with equal-capacity and equally supervised random-source and clean-probe controls. Compare to a matched unrestricted translator and add independently held-out native residual responses as a causal validation target. Check rank bottleneck limits and correction radius, and measure label efficiency using a nested but fresh split. Native Inky remains the goal: source-locked capture/adapter and factor identity, verified native intermediate single-token targets, current phase rules and a fresh legal same-activation comparison with the ordinary coda/logit blend. No historical protected cohort opened. No competition submission made.
