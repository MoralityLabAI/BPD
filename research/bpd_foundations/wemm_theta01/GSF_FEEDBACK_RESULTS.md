# Theta feedback on the four-visit GSF-10 transformer

**Moving the same state distance later in the loop recovered both borderline decisions. The recovery was shared by WeMM, native Qwen, the wrong key, and a random subspace.** After a visit-3 write, aligned WeMM reached 32/72 correct versus 30/72 frozen, with zero final corruptions. A visit-1 write using the same final WeMM proposal recovered neither case. The mean correct-token probability after a visit-3 write was **0.402270** for WeMM and **0.402416** for Qwen. The registered WeMM-minus-Qwen effect was **−0.000146**. [Protocol](GSF_FEEDBACK_PROTOCOL.md) · [Metrics and roster](gsf_feedback_metrics.json) · [Raw-logit audit](gsf_feedback_audit.json)

| Proposal | Visit-1 write, final correct / 72 | Visit-3 write, final correct / 72 | Visit-3 write, mean correct-token probability |
|---|---:|---:|---:|
| Frozen | 30 | 30 | 0.402573 |
| Shared initial proposal | 31 | 31 | 0.401421 |
| Native Qwen | 30 | 32 | 0.402416 |
| Aligned WeMM decoder | 30 | 32 | 0.402270 |
| Wrong-key WeMM decoder | 30 | 32 | 0.402625 |
| WeMM, replayed feedback | 31 | 32 | 0.401975 |
| Random subspace A | 31 | 32 | 0.404234 |
| Random subspace B | 30 | 31 | 0.401047 |
| Unrestricted weight gradient | 31 | 32 | 0.407425 |

With visit-3 delivery, native Qwen, WeMM, wrong-key WeMM, replayed feedback, random A and the unrestricted gradient recovered the **same two prefixes**, with no final corruptions. The frozen correct-token logit margins were −0.00833 and −0.05539. The two cases came from periods 3 and 2 respectively. In period 1 the final classification stayed 16/24 for every arm. The larger timing difference and narrow native margins support a local sensitivity explanation for these two flips. The wrong-key and random controls provide direct evidence against attributing those flips to semantic conditioning.

The fit used 48 separately generated prefixes. The readout used 72 new prefixes with 24 per period and no overlap with 6,144 candidate historical prefixes or the feedback roster. These independent task prefixes share **one** trained model. The strict EvalMath verdict was `NO_POSITIVE_PILOT_SIGNAL`. Its 95/95 matched-sham upper bound was **0.041235** on this conditional task endpoint, above the registered 0.02 mechanism floor and the 0.04 planning effect. The strict CLI exited 2 and no confirmation was designated. [Preflight input](gsf_feedback_preflight_input.json) · [Strict result](gsf_feedback_preflight.json)

## Delivery and replay

- A single counterfactual `block.o.weight` change supplied a direction for a one-position state write. The native transformer used the original weights to propagate that state through the remaining visits. Both timing conditions used the same absolute chord distance for each prefix, equal to 3% of the smaller clean radius across the two candidate visits. Native full logits and clean K/V cache matched the intervention-free trace bit for bit. Native incremental versus full-prefix maximum logit discrepancy was 2.86 × 10⁻⁶ on feedback and 1.91 × 10⁻⁶ on development.
- The independent NumPy audit verified 1,152 writes. Maximum relative chord and radius errors were **8.40 × 10⁻⁷** and **2.03 × 10⁻⁸** respectively. Earlier full-head logits and other token positions agreed bit for bit. The initial proposal, latent direction seeds, and Qwen encoder were held fixed across the relevant comparisons. The state write used the full-matrix proposal.
- WeMM ran for **192.59 s** including startup on the RTX 5080 using 14 offload slots, a **6.00 GiB** working set, **13,852 MiB** device-wide peak VRAM, and **49.84 °C** peak temperature. The two text prompts produced all FP32 components at 0.862 input tokens/s including startup. Qwen used the verified CPU BF16 path at **0.99973** cosine to the archived CUDA calibration, **59.25 s**, and **1.61 GiB** sampled peak RSS. The Theta and transformer CPU phase took **33.39 s** at **1.26 GiB** peak sampled RSS. [Reproduction commands](GSF_FEEDBACK_REPLAY.md)

A follow-up can test specificity directly by restricting the Theta update to pass-indexed shared BPD components, then applying the same state dose to component-matched shams. This would test whether component selection yields a different set of recoveries before spending more compute on the embedding-size comparison.
