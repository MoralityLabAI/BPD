# Native Inkling site-17 development replay

Each SQUID arm ran one greedy decoding step on the same eight public development prompt IDs. The outcome is the log probability assigned to the dense checkpoint's chosen token, alongside the edited next token. The prompts supply no externally graded endpoint. Each prompt contributes one paired observation.

| SQUID arm | Top-token changes | Mean dense-reference logprob change | Sampled peak GPU MiB |
|---|---:|---:|---:|
| Dense checkpoint | 0/8 | +0.00000 | 14,827 |
| Dense repeat | 0/8 | +0.00000 | 14,827 |
| Frozen site-17 learned replacement | 1/8 | -0.10712 | 14,827 |
| Frozen rank-eight SVD | 1/8 | -0.14152 | 14,827 |
| Learned direction sham | 1/8 | -0.02700 | 14,827 |
| Single-step native BPD factor export | 1/8 | -0.14029 | 14,827 |
| Single-step BPD direction sham | 1/8 | -0.03380 | 14,827 |
| Calendar step-32 BPD factor export | 1/8 | -0.13963 | 14,827 |
| Calendar direction sham | 1/8 | -0.03349 | 14,827 |
| CL01 seed-151 step-32 BPD factor export | 1/8 | -0.16765 | 14,827 |
| CL01 direction sham | 1/8 | -0.02637 | 14,827 |

The frozen learned replacement averaged +0.03440 nats against rank-eight SVD on the dense-token outcome (4/8 higher). Both arms changed the top token on the same prompt (language). The mean learned-minus-sham logprob was -0.08012 nats. The sham also produced the same replacement token on that prompt. The learned arm also had a smaller mean clamped query dose at each visit.

The dense repeat matched 8/8 capture payloads bit for bit. The largest change in the dense token's logprob was 0 nats.

## Interventions and controls

SQUID loaded the frozen physical layer-17 query replacement once per edited run and applied it at all three visits (17, 29 and 41). The pretrained checkpoint and binary were held fixed. NVFP4 weights and routed experts ran on the RTX 5080 Laptop GPU with FP8 KV and the embeddings pinned in host RAM. MTP was disabled. The first learned run's memory samples cover the latter part of model loading and inference.

The historical site-17 learned arm and SVD replace a query projection with a rank-eight factorization. The other three factor exports directly materialize the archived rank-eight VU term as a static replacement. The original closed-loop and readout trials used experiment-specific residuals, gates and normalization. The static weights sit 0.46% from the SVD operator for the single-step native fit, 1.51% for calendar step 32, and 1.37% for CL01 seed 151 step 32, measured by relative Frobenius distance.

Each direction sham applies a signed permutation to the paired change from the dense query operator. This preserves the change's rank and output norm in exact arithmetic. The host RAM mirror uses FP32 arithmetic on BF16 weights and identical FP16 native dense inputs to measure encoding effects on dose across the 24 prompt-visits.

| Paired direction control | Largest relative dose mismatch | Mean edited-minus-sham logprob | Roots with higher edited logprob |
|---|---:|---:|---:|
| Frozen site-17 learned replacement | 0.009% | -0.08012 | 1/8 |
| Single-step native BPD factor export | 0.006% | -0.10649 | 1/8 |
| Calendar step-32 BPD factor export | 0.010% | -0.10613 | 1/8 |
| CL01 seed-151 step-32 BPD factor export | 0.009% | -0.14128 | 1/8 |

## Final-token query-write deletion

The native CUDA hook subtracts the eight archived BPD component writes at the final prompt position at one visit per forward. The controls are a signed permutation of the displacement and a rank-eight SVD deletion rescaled to the BPD dose for each prompt. The packed-expert-offload CUDA runner uses its own dense reference. The identity lane had bitwise-equal logits to dense on all eight prompts at every completed visit.

| Visit | BPD next-token changes | BPD minus dense | BPD minus direction sham | BPD minus dose-matched SVD | Worst post-cast dose mismatch |
|---|---:|---:|---:|---:|---:|
| 17 | 0/8 | +0.00129 | -0.01990 | -0.00418 | 0.025% |
| 29 | 0/8 | +0.02088 | +0.01854 | -0.00279 | 0.023% |
| 41 | 0/8 | -0.00072 | +0.00526 | +0.00698 | 0.018% |

From visit 17 to 41, the mean BPD contrast moved by -0.00201 nats against dense, +0.02515 against the direction sham, and +0.01116 against dose-matched SVD. [Per-prompt visit-41 minus visit-17 contrasts](native-early-late-paired.jsonl)

The packed CUDA visit runs reached 4,229 MiB of sampled physical GPU memory. [Visit 29 outcomes](native-visit29-paired.jsonl) | [Visit 29 receipt](native-visit29-summary.json)

The raw SQUID records include each prompt, token IDs, vocabulary reference outcome, and per-visit mirror measurements. The receipt records source, executable, overlay and trace hashes. [Paired outcomes](paired.jsonl) | [Run receipt](summary.json) | [Replay sources](reproduce/README.md)
