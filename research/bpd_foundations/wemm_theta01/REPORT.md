# WEMM-THETA-01: initial qualification

Status: BLOCKED AT G0. No WeMM or Theta-1B inference has been performed in this campaign; all throughput, peak-memory, bridge, functional and negative-control results remain unmeasured. This is an environment qualification, not evidence for or against semantic conditioning.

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

Pins were resolved from public endpoints on 2026-12-14; checkpoint content has not been downloaded or hash-verified in this campaign. The model card specifies a normalized final hidden state at the dedicated embedding token and 2048 full dimensions. The Theta README states that Theta normalizes the first 512 elements of each conditioning vector. Direct truncation does not establish coordinate alignment.

## Next decision

After offline disk compaction, verify D: actual free bytes and Ubuntu integrity. Check existing shared caches before downloads. Inspect the pinned official runner for text-only requirements, flags, layer/expert placement and CUDA build requirements; do not assume generic llama.cpp behavior. Validate storage and host-memory budgets before a resumable pinned download; only then begin the bounded four-hour compute window. Establish native Theta-1B and Qwen baselines and controls before judging any bridge; do not advance an adapter without the registered 5% functional improvement. The repository requires its mechanistic-resolution preflight before interpreting benchmarks; no independent development-unit effects or matched shams exist yet, so no preflight result is claimed.
