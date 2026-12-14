# WEMM-THETA-01: initial qualification

The official WeMM Q8_0 model produced text vectors on the RTX 5080 Laptop GPU through the native Windows CUDA runner. A small Theta-1B comparison found 3.28% less relative squared logit error with ridge-aligned WeMM than with the matched native Qwen description. The null description scored better than either. This single-root trial qualifies the path from both encoders through the frozen Theta decoder. It leaves the 5% held-out functional gate unmet.

The authorized starting repository is MoralityLabAI/BPD, base e738b09ec2862f085e8b0ea93ca10c4df8860cba, branch research/wemm-theta-01. Prior work in ../nan_theta01 includes native Qwen LAPE receipts and a Theta-200M investigation; it does not establish a Theta-1B or WeMM baseline. Read that work and AGENTS.md before proceeding. Do not use sealed cohorts.

## Storage and memory gate

On 2026-12-14, Windows D: had 37,153,198,080 bytes free (34.60 GiB). Ubuntu-24.04 is backed by D:\wsl\ext4.vhdx, a sparse file with 663,872,798,720 bytes physically allocated before trim. Linux reported 376 GiB available inside the filesystem, which is not a guarantee of backing-volume capacity. The official Q8 language file is 35.42 GiB alone; do not initiate its download until sufficient physical disk headroom exists. The user's requested fstrim reported 411.2 GiB trimmed, but D: free space and VHD physical allocation did not materially change; offline Windows compaction was not verified. Do not count the trim output as reclaimed capacity.

Host physical memory was 50,592,600,064 bytes (47.12 GiB); the configured WSL cap is 20 GB and swap 48 GB on C:. C: had approximately 1.92 GiB free at initial measurement. Host-free RAM varied; 17,939,656 KiB was reported at one later point. Thus the nominal swap limit is not a guarantee of physically available backing space. Before inference, remeasure both disks, available RAM and swap, and ensure no sustained swapping or OOM. A 20 GB WSL cap makes Q8 CPU residency especially constrained. Do not change WSL memory configuration without checking physical headroom and other workloads.

GPU: NVIDIA GeForce RTX 5080 Laptop GPU, 16,303 MiB reported, 16,003 MiB free at one snapshot; max PCIe generation 4, width x16 as reported by nvidia-smi (not measured throughput or current negotiated link). CPU: AMD Ryzen AI 9 365, 10 cores / 20 threads presented to WSL. Memory bandwidth, power, NPU runtime, live PCIe traffic and peak resource use have not been measured. WSL nvidia-smi reported driver 620.85.01 / CUDA UMD 13.5. g++ and cmake exist; nvcc was not found on the inspected PATH. A prior WeMM-related environment exists under /home/tester/.venvs/ludo-omni-wemm and a prior llama.cpp build exists under /home/tester/ludo-omni-01-models/wemm35b_build; neither has been validated for this checkpoint or CUDA.

## Immutable upstream references

- WeMM source: https://github.com/Tencent/WeMM-Embedding/tree/000e56b4c4e534277acb84ea09aa691db6e85ff8
- WeMM pinned llama.cpp revision in that source: 88aaf325a7026ac1127d0897394b0a3d6413dc2a.
- GGUF checkpoint: https://huggingface.co/tencent/WeMM-Embedding-Omni-35B-A3B-GGUF/tree/948e58f630169ca60de8b986fdd19fe611dde106
- Theta source: https://github.com/weightspacelabs/theta/tree/c9470aa79ac184383f16e84f5997c61d884c8668
- Theta-1B checkpoint: https://huggingface.co/weightspacelabs/theta-1B/tree/93e53379c0107bf235c4e0d9e543004cc3cc3694
- Native Qwen checkpoint: https://huggingface.co/Qwen/Qwen3-Embedding-8B/tree/1d8ad4ca9b3dd8059ad90a75d4983776a23d44af

Pins were resolved from public endpoints on 2026-12-14. The Q8 file and native projector were downloaded and verified against publisher hashes. See the [checkpoint manifest](checkpoint_manifest.json) for the remaining qualification status. The WeMM model card specifies a normalized final hidden state at the dedicated embedding token and 2048 full dimensions. The Theta README states that Theta normalizes the first 512 elements of each conditioning vector. Direct truncation does not establish coordinate alignment.

## Next decision

First freeze a larger public development corpus with disjoint model families and competent source checkpoints. Include the null description and mismatched description alongside matched Qwen. Compare all registered bridges and controls on that corpus, measure warm WeMM throughput and paging, and use independently paired development effects and matched shams for the repository's mechanistic-resolution preflight. The adapter gate remains 5% relative improvement over native Qwen on a registered held-out functional metric. The one-root engineering smoke does not resolve it.

## Earlier storage qualification, 2026-12-14

A user-authorized, SHA-256-verified private archive was created for a separate 15.4 GiB Harrier checkpoint and the identical local file was removed. D: then had 53,650,239,488 bytes free. The official WeMM Q8 file is 38,041,567,968 bytes (SHA-256 `b75e7eb58a5ef42743b8e966dedffe5fc8c49a13db2d2aba95b299570db3d353`); native `mmproj.gguf` is 899,283,040 bytes (SHA-256 `553c9ff6728f84bcf07c457309eab6ab2cfae7a5b46b4176d7ebb25d6906ca24`). Neither has been downloaded for this campaign. Pinned native source unconditionally requires and initializes mmproj, including text-only requests; its options expose `gpu_layers` as llama.cpp layer count, not a demonstrated independent expert residency control. The Python hybrid path unconditionally constructs its media frontend and loads `frontend.safetensors` in this source revision. Generic llama.cpp compatibility is unproven.

The previously existing WSL PyTorch environment reports torch 2.11.0+cu128, CUDA 12.8 available; nvcc exists at /usr/local/cuda/bin/nvcc. Its old WeMM build is incomplete and GGML_CUDA=OFF; the adjacent llama.cpp checkout is the pinned 88aaf325a7026ac1127d0897394b0a3d6413dc2a. Existing local Theta-1B and Qwen-8B checkpoint directories have been located but have not been fully verified for this campaign.

**New stop condition:** creation of the WSL model directory failed with a read-only filesystem error. The Linux kernel recorded an ext4 directory checksum error at inode 33559183 in a postgres process, an aborted journal, and a read-only remount; it had also logged that the filesystem was mounted with errors and recommended e2fsck. Windows reports D: NTFS health `Warning`, operational status `Scan Needed`; the physical Kingston XS1000 reports healthy. An attempted `chkdsk D: /scan` returned access denied from this non-administrator process. Do not equate physical device health with filesystem integrity. A separately installed Yukon WSL environment reported a writable root and GPU access, but is also backed by D: and has not been qualified for the campaign. No repair, forced remount or download was attempted after the filesystem error. Have an administrator perform a non-repairing NTFS scan and assess both filesystems and backups before further writes or repair. C: had approximately 1.2 GiB free after the archive upload, materially constraining the configured WSL swap backing.

## Windows Q8 text smoke, 2026-12-14

The user approved a targeted NTFS spot repair, which repaired four queued records on D:. The follow-up scan reported no NTFS problems. Main Ubuntu ext4 repair remains pending. The model trial used native Windows, the shared D: cache, MSVC 19.44, and portable CUDA 12.9 targeting SM 12.0.

| Offload slots | Runner RAM cap | Peak runner working set | Peak device VRAM | Outcome |
| --- | ---: | ---: | ---: | --- |
| 12 | uncapped | 18.14 GiB | 12,020 MiB | Host RAM guard stopped the run at 97.7 s |
| 14 | uncapped | 20.62 GiB | 13,848 MiB | Host RAM guard stopped the run at 125.4 s |
| 14 | 12 GiB | 12.00 GiB | 13,848 MiB | Four validated cases in 182.4 s |

The successful runner offloaded 13 repeating layers and the output slot. It reported a 12,432.19 MiB CUDA weight buffer and 24,805.65 MiB of mapped CPU weight addresses. The latter measures virtual mapping rather than resident RAM. The device-wide VRAM reading includes the model and other GPU allocations. Available system RAM briefly dipped to 0.70 GiB in the successful run and recovered before the guard's three consecutive low samples.

Each vector had 2,048 finite components, terminal token 248077, and an L2 norm from 0.99997 to 1.00127. Each persisted FP32 vector is 8,192 bytes. The identical dog prompt produced the same SHA-256 twice. In this small sanity check the dog prompt scored cosine 0.823 with a related puppy sentence and 0.407 with an unrelated finance sentence. The four sequential cases totaled 61 input tokens in 182.4 seconds including initialization, or 0.022 documents/s and 0.334 tokens/s on that end-to-end measure. Warm throughput, sustained swap or pagefile traffic, power, PCIe traffic, and across-placement drift remain unmeasured.

[Replay commands](REPLAY_WINDOWS.md) and [machine-readable results](windows_smoke_metrics.json) cover the three attempts. This is an engineering smoke test. The registered Theta comparisons and corpus evaluation remain pending.

## Frozen Theta-1B description comparison, 2026-12-14

On one seeded linear classification head, the verified Theta-1B checkpoint ran in BF16 with a microbatch of one. The four conditions used the same FP32 posterior latent and bundled native Qwen LAPE rows. The reference head achieved 9.38% teacher-label top-1 on 64 held-out synthetic feature vectors, close to chance on this ten-way task. The primary engineering measure is relative squared error against the source head's logits. The independent unit is the single model fixture, not the 64 repeated measurements.

| Description | Relative squared logit error | Relative squared weight error |
| --- | ---: | ---: |
| T0 null | 0.39620 | 0.37975 |
| T1 matched Qwen | 0.41863 | 0.39694 |
| Mismatched Qwen control | 0.40494 | 0.38119 |
| T2 direct WeMM | 0.64365 | 0.67652 |
| T3 ridge-aligned WeMM | 0.40489 | 0.38095 |

The ridge bridge used 12 generic descriptions across four fit families, a fixed ridge coefficient of 0.1, and no classifier-head description in training. The held-out description's cosine with its native Qwen direction rose from 0.04767 to 0.58611. Despite that geometric improvement, T3 reduced relative logit error by only 3.28% against T1, remained worse than T0, and was almost tied with mismatched Qwen. Direct truncation increased the same error by 53.75% versus T1. The better alignment on this one direction does not establish better task behavior. Independent development roots, matched shams, and uncertainty estimates remain unavailable.

Three Adam steps on the frozen decoder's null-description latent reduced relative logit error from 0.39620 to 0.36836 in the comparison run. The separate null-only run reached 0.36758. The native Qwen worker streamed the repaired and verified weights in BF16 and produced 14 descriptions in 39.1 s. WeMM produced 13 validated FP32 vectors in 276.25 s with 14 offload slots and an 8 GiB working-set cap, including cold initialization. Device-wide peak VRAM was 13,852 MiB and peak working set was 8.00 GiB. The comparison process recorded 4.09 GiB peak PyTorch CUDA allocation and 3.46 GiB sampled host RSS. The two GPU models ran sequentially.

[Replay](THETA_REPLAY_WINDOWS.md), [frozen pilot protocol](THETA_PILOT_PROTOCOL.md), and [machine-readable receipts](theta_development_metrics.json) include the failed attempts. This covers T0, T1, a mismatched-description control, T2 and a one-direction ridge T3 smoke. It does not cover the full placement sweep, corpus, alignment method comparison, T4, statistically matched T5/T6 controls, simultaneous residency or adapter training.

## NAN-THETA-01 replay with WeMM LAPE

The original crossed native-Qwen control replay matched all 40 archived witness arrays exactly. In the same Theta-200M K-projection window, a 16-row ridge bridge moved the average WeMM to native Qwen embedding cosine from −0.016 to 0.879. Even with alignment, both-stage WeMM changed sampled weight directions. Retaining native Qwen in the encoder preserved both cosines above 0.96 with aligned WeMM decoding. The aligned wrong-key control beat the aligned correct key on both sampled directions. See the [separate replay report](NAN_THETA01_RESULTS.md) for the measured displacement differences, negative controls, thermal and memory readings, and limits of the numerical result.

## Feedback on four archived recurrent revision models

Three matched-dose rounds reduced the frozen stage-six Brier error from 0.075551 to 0.073461 with aligned WeMM in the Theta decoder and to 0.073355 with native Qwen. The WeMM advantage over the wrong-key control was only 0.000023, and one rank-matched random subspace scored lower Brier than WeMM. The unrestricted weight gradient produced the lowest mean Brier while corrupting 62 originally correct leading-class decisions and recovering 53. Its mean final hidden displacement was about five times that of the WeMM arm at the same per-round weight dose. EvalMath returned `NO_POSITIVE_PILOT_SIGNAL` on the four exposed development roots. [Recurrent experiment, per-root outcomes, and replay](RECURRENT_FEEDBACK_RESULTS.md)

## State-matched feedback on the GSF-10 transformer

The visit-3 WeMM state write recovered two of 72 final predictions with zero new errors. At the same absolute displacement, a visit-1 write recovered neither. Native Qwen, wrong-key WeMM, the replayed gradient, random subspace A and the unrestricted weight gradient recovered the same two borderline prefixes with the visit-3 write. WeMM's primary effect against native Qwen was −0.000146 mean correct-token probability. EvalMath returned `NO_POSITIVE_PILOT_SIGNAL` on one trained transformer with 72 new development prefixes. [GSF-10 feedback results and replay](GSF_FEEDBACK_RESULTS.md)

## Shared BPD components on a fresh GSF-10 roster

WeMM-conditioned Theta and direct feedback in the same eight fit-selected shared components both scored 33/72, equal to the frozen model, with no final recoveries on the visit-3 write. The mean correct-token probability gain of adding Theta was +0.000049 and the strict gate returned `PILOT_EFFECT_BELOW_FLOOR`. The two matched random component sets each recovered one decision available to the common starting proposal at a different visit. The independent audit verified 24 weight updates and 1,296 matched state writes. [Component selection, controls, and replay](GSF_COMPONENT_RESULTS.md)

## Known-lesion repair across three GSF-10 checkpoints

An equal-dose exact inverse recovered all 17 previously correct decisions broken by the shared BPD lesion. WeMM, Qwen and wrong-key Theta repaired the exact same seven decisions and introduced the same two corruptions. Direct feedback in the same mask recovered eight and introduced two. Seed 659's fit mask included all four damaged components, and all three Theta variants improved on the direct gradient there. The registered equal-checkpoint effect for WeMM was −0.35 percentage points. [Lesion intervention, geometry, and replay](GSF_LESION_RESULTS.md)

## Paired-head lesion localization across eight new GSF-10 checkpoints

Ranking by paired clean and damaged fit logits raised the captured squared norm of the known inverse weight from 73.2% to 95.3%, with all four damaged components found on all four leading-spectrum lesions. Under the same WeMM/Theta task-feedback rule, both masks repaired 16 of 33 damaged clean predictions and paired selection corrupted three more surviving decisions. The primary paired-minus-task effect was −0.39 percentage points. The known-support direct control still left 17 cases unrepaired, while the exact same-dose state inverse restored all 33. [Component localizations, controls, and replay](GSF_LOCALIZATION_RESULTS.md)

## Clean-head feedback across twelve new GSF-10 checkpoints

With the component mask and physical dose fixed, clean-head WeMM/Theta recovered 39 of 53 lesion errors, versus 21 with task feedback. It caused 16 corruptions, versus 31. Direct clean-head feedback recovered 47 and caused 13 corruptions. The primary clean-versus-task feedback effect was +2.86 percentage points, and strict EvalMath returned `CALIBRATE_SHAMS` on the unsealed twelve-root development cohort. [Clean-head repair results and replay](GSF_CLEAN_FEEDBACK_RESULTS.md)

## Native two-visit Nanbeige clean-head transfer

The matched final-visit WeMM/Theta run preserved all 72 initially correct A/B decisions in every arm on 96 new prompts. Clean feedback reduced A/B KL by roughly 104-fold versus task feedback, and the lesion alone had lower KL than either. A disjoint fit-only check with the native chat template scored 20/24 exact first-token answers. At the first-visit boundary, lesions up to 36% of native state radius shifted A/B margins after the second visit without changing any decisions. No fit-only dose qualified for behavioral repair. [Native Nanbeige experiment, calibration, and replay](NAN_NATIVE_FEEDBACK_RESULTS.md)

## Answer-sensitive BPD localization at Nanbeige's first loop

The second-visit answer gradient located a 32-row V window where a direct weight lesion broke three of 26 originally correct choices at a 24% boundary chord. The selected eight BPD components broke none through a 48% chord, and the privileged state-gradient control broke ten at 12%. The selected BPD mask captured about 0.00023% of local squared gradient. On the window's 384 exact native Theta tokens, aligned WeMM and wrong-key WeMM had similarly small overlap with that mask. The direct lesion now has a separate, frozen development repair protocol. [Boundary component results](NAN_BOUNDARY_COMPONENT_RESULTS.md)

## Native first-loop repair on fresh Nanbeige prompts

The frozen direct lesion broke ten initially correct answers, all affirmative odd-parity cases, on a fresh 96-prompt development roster. Unrestricted direct feedback repaired all ten with no new errors. WeMM–Theta within the selected BPD mask recovered two and corrupted one, compared with one recovery and one corruption for the same-mask direct gradient. One rotated teacher and wrong-key WeMM each recovered three. The registered primary effect was +1.04 percentage points and strict EvalMath returned `PILOT_EFFECT_BELOW_FLOOR`. On the ten broken cases, mean cosine to the inverse was 0.743 for unrestricted direct repair and 0.186 for unrestricted WeMM–Theta. [Native repair results and replay](NAN_BOUNDARY_REPAIR_RESULTS.md)
