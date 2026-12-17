# Basil-1B matched-control audit: pre-execution receipt

Date: 2026-12-17. Status: **BLOCKED BEFORE MODEL EXECUTION**. No inference, intervention, benchmark, training or fallback was launched. No peak allocation or OOM was observed; EvalMath verdict is **not run**. The screening below was read-only.

## Observations

| Check | Receipt |
|---|---|
| Hardware inventory | The available local host reported one NVIDIA GeForce RTX 5080 Laptop GPU, 16,303 MiB total, 15,984 MiB used and 100% utilization. The requested 4 GB RTX 3050 was not available to this session. No existing job was changed. |
| Scheduler | `vramorama ps` and `vramorama leases` both exited 2: Windows dedicated GPU process memory counter unavailable (0xC0000BC8). `vramorama power` exited 0 and identified the active 5080. No lease attempted. |
| Local Basil candidate | 2,000,519,952-byte `model.safetensors`, SHA-256 `6de4d8a5f77c4c9dcd3ea210d21dc51c39626ec64b863f559763ff7ec31f0b92`; `config.json` SHA-256 `5092b9e905c428d40bd3decf76ee5f214ee2fab266b2e9613ec82405ad40dacc`. Local byte hashes, not an inference result. |
| 11B-token continuation | No distinct checkpoint identified in the model locations checked; supplied field was a placeholder. Require an exact path or HF identifier plus revision, model/tokenizer hashes and training provenance. Do not silently substitute the vendor's TSD model. |

Inventory command: `nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv` (read-only). Hash command: PowerShell `Get-FileHash -Algorithm SHA256 -LiteralPath <file>`. Local paths and weights excluded.

## Baseline correction

The [Rhine AI model card](https://huggingface.co/Rhine-AI/basil-1b#results) identifies this release as its **base post-trained** checkpoint. In benchmark order GSM8K / MATH-500 / HumanEval / MBPP, 71.6 / 47.6 / 42.7 / 37.0 are its **FP8 gated_of** scores. Its reported **BF16 lossless** row is 72.7 / 44.2 / 46.3 / 36.4. Both used H200. Cite these as external operating points; estimate retention from the two checkpoints locally with identical BF16 decoder/settings, data revisions, prompt templates, horizons, initial-noise seeds, scoring rules and batch size 1. Freeze arithmetic exact match and code pass@1 using isolated graders. Freeze the unfinished-answer and repeated n-gram definitions before readout; report counts and denominators for every task. No corpus attribution follows from a checkpoint difference alone.

## Resume gates

1. On the actual RTX 3050, require working `vramorama ps`, `vramorama power`, and `vramorama leases`, and an acquired 3500M lease through `vramorama run --vram 3500M --owner basil1b-bpd -- <command>` for each GPU command. Use `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Sequential separate benchmark processes provide an unload boundary; explicitly empty CUDA cache between phases. Record peak allocated and reserved bytes, settings, exits and hashes. No silent host substitution.
2. Separate denoising time from network depth: at each denoiser evaluation the network is prelude 2, core 5 repeated up to 4, then coda 7. Bucket across denoising times where needed; preserve core visit and component identity. Verify zero-patch parity and actual displacement after dtype conversion. No GPU patching before independent development calibration and the pinned [EvalMath preflight](https://github.com/MoralityLabAI/EvalMath/tree/main/skills/evalmath-mechinterp-power) on paired effects and matched-sham variation.
3. Before unblinding, freeze the independent root manifest, effect floors, and multiplicity. Proposed A unit: independent problem/generator-family root; donors, tokens, noise draws and visits within it are repeated observations. Primary A contrast: BPD vs B4 at equal rank, empirical Frobenius dose, and state radius target, with random-source controls. Retain correct-cell recovery and induced corruption separately. Proposed B unit: independently initialized and paired training run crossed with held-out root families; one training seed cannot establish across-seed superiority. Primary B contrast: BPD vs random-all-visit with matched KL, with uniform and unprotected controls retained. Register both primary one-sided contrasts as one Holm family before scoring; treat other contrasts as diagnostics unless included prospectively.
4. For B, cache teacher top-k **and residual mass** offline for the same diffusion inputs and noise state. Top-k plus a single tail bin defines a coarsened KL, not full-vocabulary KL; use the same reduction, weighting, eligible visit dose and optimizer schedule for every anchored arm. Keep only one model on GPU. If 4-bit with offload still cannot pass the memory gate, record the exact allocation failure and stop without an unmatched reduced arm or automatic remote fallback.

## Results ledger

| Stage | Status |
|---|---|
| Frozen base and 11B retention | Not run; no local task scores |
| EvalMath strict report | Not run; no independent development/sham receipt |
| A: BPD patching vs B4 | Not tested |
| B: BPD protection vs random-all-visit + matched KL | Not tested |
