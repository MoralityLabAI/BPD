# NAN-THETA-01 workstation results

Evidence tier is native engineering parity. The branch starts at BPD `cd0360aeddadb0d8aa137e98c16e119943b30fb6`. Its first result commit, `409eb031aa5952b234a388b22e6d76b3a56245d6`, freezes the public Collatz source roots and completion smoke before scoring. See [workstation replay](WORKSTATION_REPLAY.md) for commands and [artifact manifest](WORKSTATION_MANIFEST.json) for shareable source and receipt hashes.

## Checkpoint and recurrence

- Nanbeige4.3-3B was provisioned at `e46ac262e4e8baad8ac4c34ea96e49ab4d3a81de`. The Apache-2.0 model card, configuration, tokenizer, native Python sources and both shards match [their pins](nanbeige43_lock.json). The verified shard headers contain 201 tensors and 4,169,800,704 BF16 parameters, accounting for 8,339,624,728 bytes including headers. The full worker validated the native parameter key sets and shapes. Weights remain on the workstation.
- In the no-cache eager path, both passes visited the same 22 physical decoder modules in the same order, with the same query projection parameter objects. The same RMSNorm ran at the end of both passes. The pass-two input was the exact tensor returned by the intervention hook at the first norm. The hook checked causal masking and positions and measured zero delivered displacement for the identity arm. The native output projection and input embedding are untied.
- Across the thinking and non-thinking instrumentation prompts, the unaltered and identity-intercepted paths produced bit-identical logits at every position and on all 166,144 vocabulary entries. This passed in CPU FP32 and BF16 and in RTX 5080 CUDA BF16, with maximum absolute difference `0`. The two prompt lengths were 37 and 41 tokens. The CPU and CUDA receipts compare each backend with itself.
- In a reduced random-weight model using the pinned Python source, a prefix write of L2 norm `0.125` left the boundary's last-position state bit-identical and changed the final-position logits by at most `1.354e-5`. The separate native cache fixture raised a size mismatch between six key positions and a four-position mask. The eager cache path updates by physical layer index in both recurrences. All full-checkpoint execution in this bundle explicitly disables caching.

## Resources and failures

The workstation has an RTX 5080 Laptop GPU, driver `577.05`, compute capability 12.0, and 50,592,600,064 bytes of host RAM. Admission waited while `llama-server` was active and sampled up to 99% device utilization. The admitted run began with 15,915 MiB free, no competing compute process and a temperature of 57°C. The supervisor enforced the 83°C stop.

The initial resident BF16 worker reached 11,322 MiB of device usage and stopped at the 11 GiB device cap. Two subsequent GPU attempts and one preliminary CPU reference reached the host memory floor with legacy RoPE cosine and sine buffers allocated. The pinned eager forward computes its RoPE values from the inverse frequencies and positions. The final setup materializes only those inverse frequencies and streams one native module's checkpoint weights at a time. The reduced fixture verified the computed frequencies against the upstream constructor. The caps stayed fixed.

The successful BF16 parity process took 64.0 seconds, or 78.8 seconds with supervision. It reached 58°C and 2,194 MiB sampled device-wide usage. Peak Torch allocation was 1,095,809,024 bytes and peak reservation was 2,048,917,504 bytes. The supervisor sampled peak worker RSS of 2,693,140,480 bytes. The CPU FP32 and BF16 replay took 116.1 seconds with peak sampled RSS of 3,200,495,616 bytes. The successful run and all three GPU stops have separate receipts.

## Public Collatz calibration case

The completion smoke used `d=13`, the manifest's cross-basin case, with target `A` and at most four greedy generation forwards per mode. The pinned 4.2 comparator `451ed48c3273ecef7ea8faaa43c31ce529763bb1` passed the source and full-shard checks. Rendered prompts and their token IDs were identical across checkpoints within mode, at 90 tokens with thinking enabled and 94 with thinking disabled.

| Checkpoint | Thinking | Non-thinking | Forwards | Supervised time | Max GPU temperature |
| --- | --- | --- | ---: | ---: | ---: |
| Nanbeige4.2 | Four-token cap before an answer | `A` then EOS, correct | 6 | 99.1 s | 56°C |
| Nanbeige4.3 | Four-token cap before an answer | `B` then EOS, incorrect | 6 | 103.0 s | 58°C |

The thinking outputs are censored. Each decoder used about 1.05 GiB peak Torch allocation and 1.91 GiB peak reservation. The registered task, model and completion cap are fixed for this engineering comparison. The 4.3 clean competence miss leaves this recipient unsuitable as a clean-correct control. Baseline accuracy across the frozen roots, donor-specific headroom and repair eligibility remain unresolved.

## Theta and scientific readiness

The pinned Theta-200M index has 1,589,944 published rows. Of the 154 two-dimensional Nanbeige decoder matrices, 98 have a unique exact key-and-shape row. That is all 22 K and V projections and 18 of 22 matrices for each MLP projection type. The output and query attention projections have zero matches in this index. This audit reads index metadata and checks the publisher SHA-256. The shortlisted rows remain unselected for causal analysis.

The five original synthetic wiring checks replayed, including the anchored derivative and first-only, second-only and tied effects. Native dyadic headroom, recipient repair and corruption, triadic live-versus-stale writes, frozen Theta anchor and derivatives, conditional controls, and pass-local versus tied weight interventions were not measured in this run. A tied edit would act on the shared parameter at both native visits. The prefix hook here is localized to the first pass boundary.

The registered independent unit is the source world within the task family and fixed checkpoint scope. The parity runs contribute zero behavioral roots or matched shams. The immutable 32-root COL-02 trace manifest is a baseline population, and its first case is a cross-basin calibration fixture. The source audit identified an exact COL-02 oracle. The separately scoped ARG-03-N, Storyworld, pointer chase, Boolean repair, FDN, FP-Solve and Lean arms have no matched scored output in this bundle. The required fit split, comparison family and independent sham calibration remain open. The pinned EvalMath preflight needs independent intervention effects and matched shams. This pilot generated neither and did not invoke it. On 12 prior one-block roots, translated Theta captured `0.022469` gradient energy, random captured `0.029041` and fit-only PCA captured `0.457274`. The historical two-block derivative audit failed. All sealed cohorts were preserved. [PR #326](https://github.com/MoralityLabAI/BPD/pull/326)

Local verification includes the published fixture's five synthetic checks, the new native fixture and checkpoint parity receipts, Python compilation, and the COL-02 cases, interventions, scoring and runner subset. The latter reported 21 passed, three skipped, and 31 subtests passed.
