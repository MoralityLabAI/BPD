# CPU Inkling contender replay

A frozen rank-eight site-17 query operator reconstructed the dense query better than native rank-eight SVD at physical layer 17 on all 8 current roots and all 92 historical development roots. The one-step native optimizer products stayed within 0.000068 mean relative L2 of the corresponding SVD control on each cohort. Query reconstruction and residual-to-vocabulary readouts use different targets and are reported independently.

## Cohorts and denominators

| Cohort | Roots | Query captures per arm on each eligible physical layer | Vocabulary readouts per eligible arm | Vocabulary target |
|---|---:|---:|---:|---|
| Current native routing gym | 8 | 24 across three passes | 48 across layers 11 and 17, three passes each | Final greedy token observed in the original native SQUID trace |
| Historical BPD development replay | 92 | 276 across three passes | 552 across layers 11 and 17, three passes each | Any single vocabulary token decoding to the verified intermediate integer |

Both cohorts use captures from the frozen native Inkling-2-Mini checkpoint in SQUID NVFP4 mode, with FP8 KV and MTP disabled. Current roots are the eight explicitly development-only prompts in the native routing plan. Historical tensors come from the dedicated historical development archive and are restricted to the exact 92-root allowlist in the original development receipt. This preserves the original 86 exclusions across splits, 36 of which are in the development archive. The scoring code opens no excluded tensor, mixed-split corpus, or held-back capture. It recovers the intermediate labels from the historical development generator and verifies all selected latent root and rendered prompt hashes against the archive. The two cohorts remain separate throughout.

Each arm evaluates the same captures as the other arms at its site. Within-root visits are repeated measurements. Query results average the three visits at a physical layer per root. Historical token ranking averages the six reciprocal ranks per root, then gives the six task families equal weight. Current token ranking gives the eight roots equal weight. Rank is one plus the number of logits strictly above the best token realizing the target. The raw rows preserve score ties and deterministic argmax IDs. Unrepresentable historical targets contribute zero reciprocal rank. Their eligibility is shared across all arms. Top-ten roots count a root once when any of its six visits reaches the top ten.

## Dense-query reconstruction on captured inputs

The CPU reference is the checkpoint's full BF16 query weight applied in FP32 to SQUID's captured FP16 query inputs. It has zero reference reconstruction error by construction. The trained native optimizer arms use their saved rank-eight V/U product. The separate site-17 fit uses the saved input rows and output basis. The serialized BF16 site-17 SQUID overlay is a rounding replay of the same fit and appears as a precision diagnostic.

The SVD control uses the top eight right singular directions of the same native weight and its native map. The summary records the eigensolver residual and the eighth and ninth singular values. Four seeded random orthonormal rank-eight input planes also use the native map restricted to their planes. Each fitted arm gets an additional native map restricted to its learned input plane and four matched orientation controls. For the latter, the fitted input's QR basis is replaced by a random orthonormal basis while the fitted eight-feature output map is retained. The raw rows also record captured input energy in each plane and the native query delta under a unit-L2 removal of that projection. These are algebraic diagnostics with no downstream model re-execution.

Lower relative L2 is better. Wins, losses and ties are paired by root against same-layer SVD with a mean relative-L2 tie tolerance of 0.0000001.

| Frozen arm | Physical layer | Current relative L2 | Current W–L–T | Historical relative L2 | Historical W–L–T |
|---|---:|---:|---:|---:|---:|
| Native SVD8 | 11 | 0.920284 | — | 0.954859 | — |
| Native optimizer CPU | 11 | 0.920338 | 1–7–0 | 0.954869 | 6–85–1 |
| Native optimizer CUDA | 11 | 0.920351 | 1–7–0 | 0.954854 | 51–39–2 |
| Native SVD8 | 12 | 0.949240 | — | 0.964135 | — |
| Native optimizer CUDA layer 12 | 12 | 0.949254 | 3–5–0 | 0.964155 | 0–92–0 |
| Native SVD8 | 17 | 0.865313 | — | 0.862549 | — |
| Native optimizer CPU | 17 | 0.865305 | 4–4–0 | 0.862563 | 1–90–1 |
| Native optimizer CUDA | 17 | 0.865328 | 1–7–0 | 0.862552 | 37–55–0 |
| Site-17 fitted factors | 17 | **0.726358** | **8–0–0** | **0.644689** | **92–0–0** |
| Site-17 BF16 overlay replay | 17 | 0.726358 | 8–0–0 | 0.644685 | 92–0–0 |

The four native-on-random-plane controls had mean relative L2 between 0.99657 and 1.00004 across the six cohort-by-layer groups. Site-17's native-on-learned-plane control had 0.779849 current and 0.744738 historical mean error. Those values are consistent with the site-17 product's advantage involving how its input and output coordinates are coupled. The BF16 precision replay changes mean error by at most 0.000004 across cohorts.

## Residual-to-vocabulary contender eligibility

- **Ladder L0 and prior.** The direct native norm and vocabulary head score each captured layer-input residual. The frozen prior adds a visit-specific intercept before the same norm and head.
- **Ladder L2 and L3.** L2 adds a differently fitted full-width affine correction per visit. L3 adds a fitted correction with a shared matrix and pass-specific intercept at each physical layer. These models have higher capacity than the eight-feature families.
- **Ladder L4, L5 and L6.** A frozen bridge reads each residual into eight features learned with BPD, native SVD or random query directions. L4 uses a shared affine decoder, L5 a visit-specific affine decoder, and L6 augments a visit-specific decoder with eight centered squared features. Within each rung, BPD, SVD and random have matched parameterization. The permuted L5 uses the BPD bridge and a decoder fitted under the original label permutation.
- **Acquisition.** The frozen seed, BPD, behavioral-error, uncertainty and random variants apply their saved visit-specific affine corrections. Each acquisition rule has two matched-budget rounds, with 12 added training roots in the first and 24 by the second. The common seed uses 60 roots. Comparison across rounds changes the training budget. The latter rule is separate from orientation randomization.
- **Ineligible vocabulary arms.** There is no layer-12 ladder or acquisition readout. The native optimizer V/U and site-17 factors produce query outputs; those outputs have no compatible vocabulary decoder. The conditional-importance head predicts component importance. L1 requires singleton continuation through the model coda, beyond the frozen residual-readout tournament.

The vocabulary scorer uses the native BF16 RMS norm and BF16 unembedding over all 200,058 unpadded tokens. It never updates the checkpoint or readouts. For the current gym, the target is an observed model output on open-ended prompts, so a high rank measures agreement with that output. The historical endpoint uses independently generated intermediate answer labels. Neither endpoint estimates intervention effects, and neither cohort supplies new sealed confirmation evidence.

## Historical development intermediate-token ranks

L2 led the 23 eligible arms. In the registered rank-matched L5 comparison, BPD exceeded SVD by 0.000115 in family-balanced MRR with 35 wins, 21 losses and 36 ties by root. BPD trailed the random orientation by 0.005689 with 42 wins, 36 losses and 14 ties. The original historical ladder study found an interval spanning zero for the BPD–SVD comparison. Both BPD and SVD reached the top ten on the same 39 roots.

| Selected readout | Family-balanced MRR | Roots in top ten out of 92 |
|---|---:|---:|
| Ordinary affine L2 | **0.202541** | **47** |
| Shared affine L3 | 0.194108 | 46 |
| BPD L6 | 0.191748 | 40 |
| Random L5 | 0.187935 | 41 |
| BPD acquisition, round one | 0.183424 | 45 |
| BPD L5 | 0.182247 | 39 |
| SVD L5 | 0.182131 | 39 |
| Permuted L5 | 0.180065 | 38 |
| Random acquisition, round two | 0.178270 | 42 |
| BPD acquisition, round two | 0.177150 | 44 |
| Direct native L0 | 0.003247 | 0 |

At the larger matched acquisition budget, BPD trailed random by 0.001120 family-balanced MRR despite reaching the top ten on two more roots. The acquisition family keeps Lean out of its fitting pool. Both historical targets without a single-token realization are retained as misses for every arm. All 552 eligible token rows were scored. The CPU re-score matches 7,697 of 7,728 historical CUDA ladder rankings exactly. The largest difference among the 31 changed ranks is four places, with zero changes in top-ten status.

## Current development final-greedy-token fidelity

Direct native L0 had MRR 0.089730, one exact argmax match among 48 visits and top-ten agreement on five of eight roots. Random L6 had the highest fitted-arm MRR at 0.002465. All 22 non-L0 arms had zero top-ten roots. BPD L5 had MRR 0.000324, SVD L5 had 0.000314 and random L5 had 0.002226. These specialized readouts were fitted for intermediate integers, while these current targets are model-generated continuations.

## Reproduction and raw results

The deterministic replay is in the sprint Git workspace at `work/ram-contenders/replay.py`. Run it from the sprint root with the old workspace path as the second argument. It uses four PyTorch CPU threads and reads the verified native shard with the BPD bounded BF16 tensor loader. The large-shard safetensors mapping raised a Windows access violation in this Python stack. The bounded loader reads only the named tensors for scoring. CPU scoring used the existing local checkpoint, saved fit artifacts and captured activations. There was no fitting, GPU or NPU execution, download, external service, or spend.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:CUDA_VISIBLE_DEVICES='-1'
python -B -u work/ram-contenders/replay.py . <old-workspace>
```

- Current paired captures, memberships and ranks. [Query rows](current-native-dev-query.jsonl) · [Root identities](current-native-dev-roots.jsonl) · [Token rows](current-native-dev-token.jsonl)
- Historical development paired captures, memberships and ranks. [Query rows](historical-development-query.jsonl) · [Root identities](historical-development-roots.jsonl) · [Token rows](historical-development-token.jsonl)
- All arm summaries and matched pairwise comparisons, capture and fit hashes, exclusions, prior CUDA rank parity and source code identity. [Machine-readable receipt](summary.json)
