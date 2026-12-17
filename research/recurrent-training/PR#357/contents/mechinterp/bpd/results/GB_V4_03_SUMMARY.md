# GB-V4-03 Reusable Spectral LoRA & Local Student Interference Summary

**Branch:** `research/gb-v4-03-spectral-composition`  
**Epistemic Boundary:** Local PyTorch looped-transformer student observations (`student_interference.py`, `gb_v4_03_student_interference_density.json`) are strictly separated from black-box Inkling-2-Mini weight-space spectral/intervention measurements (`spectral_lora.py`). All capability-density curves are reported strictly as **empirical achievable bounds** within the tested architecture and training protocol. All sealed BPD cohorts (`NC09`, `AMM03`–`AMM10`, `ARG-03-N`, `FSI-04`) remain strictly untouched.

## Added Reusable Modules

- `mechinterp/bpd/spectral_lora.py`: Streamed pure-NumPy gauge-invariant low-rank PEFT spectral atlas ($\Delta W = (\alpha / r) B A$ via thin QR / Gram-SVD without materializing dense expert matrices), principal-angle & 3-way step-alignment analysis, and monomial-preserving / fused-SwiGLU (`w1.lora_A == w3.lora_A`) causal adapter surgery with exact Frobenius refactorization certificates.
- `mechinterp/bpd/student_interference.py`: RTX-3050-compatible (`111.14 MiB` measured peak CUDA VRAM, explicit manual attention) `160,139`-parameter looped-transformer dual-capability student gym comparing 5 interference-mitigation strategies across 5 independent seeds, visit-by-visit trajectory separability, 6-arm physically dose-matched causal patching (with target margin/flip AND clean-item corruption accounting, `bpd_mechanism_verified = False`), and rank/depth capability-density sweeps.
- `mechinterp/bpd/tests/test_spectral_lora_and_interference.py`: Deterministic offline unit tests verifying $GL(r)$ gauge invariance, exact Gram-SVD parity, fused `w1`/`w3` `lora_A` tying across all surgery modes, FLOP accounting, and 6-arm patching contract.
- `mechinterp/bpd/results/gb_v4_03_student_interference_density.json`: Full 5-seed Phase 4 & Phase 5 empirical receipt.

## Key Local-Student Empirical Findings (`seeds = 101, 202, 303, 404, 505`, `peak_vram_mib = 111.14 MiB`)

### 1. Sequential Capability Interference (Task A Reasoning -> Task B Recovery, 5 seeds)

| Strategy | Reason Acc | Recov Acc | Mixed Acc | Retention Acc | Reason Forgetting |
|---|---:|---:|---:|---:|---:|
| `ordinary_sequential_lora` | `0.0725 ± 0.0449` | `1.0000 ± 0.0000` | `0.5625` | `0.0758` | `+0.5933` |
| `orthogonal_gradient_projection` *(negative result)* | `0.0908 ± 0.0418` | `1.0000 ± 0.0000` | `0.5758` | `0.0925` | `+0.5750` |
| `modular_skill_adapters` *(split-rank `4+4`, 0 replay)* | `0.6642 ± 0.0373` | `1.0000 ± 0.0000` | `0.8250` | `0.8242` | `+0.0017` |
| `replay_balanced_lora` *(`37.5%` replay)* | `0.6758 ± 0.0396` | `1.0000 ± 0.0000` | `0.8258` | `0.8492` | `-0.0100` |
| `bpd_subspace_protection` *(`21.7%` replay + visit-weighted subspace)* | `0.6700 ± 0.0390` | `1.0000 ± 0.0000` | `0.8266` | `0.8625` | `-0.0042` |

- **Key Negative Result:** Pure `orthogonal_gradient_projection` fails in a shared-weight looped transformer (`+0.5750` forgetting vs `+0.5933` ordinary) because weight updates orthogonal to Stage-1 singular subspaces still perturb intermediate activations recycled across subsequent loop visits (`v = 1..5`).

### 2. Visit-by-Visit Separability & 6-Arm Dose-Matched Patching (`bpd_mechanism_verified = False`)

| Visit | Linear Sep (`A vs B`) | Centroid Cosine | Early-Exit Reason | Early-Exit Recov | Donor Margin Shift (`STOP->RETRY`) | Orth-Random Margin Shift | Clean Reason Corruption (`Donor / Orth`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `v=0` | `0.8750` | `+0.6928` | `0.6042` | `0.0375` | `+5.63` (`-12.97 -> -7.34`) | `+0.14` (`-12.83`) | `0.042 / 0.000` |
| `v=1` | `0.9208` | `+0.1956` | `0.6958` | `0.3250` | `+6.83` (`-12.97 -> -6.14`) | `+0.03` (`-12.94`) | `0.008 / 0.000` |
| `v=2` | `0.9333` | `-0.1293` | `0.7083` | `0.8417` | `+5.83` (`-12.97 -> -7.14`) | `+0.03` (`-12.94`) | `0.000 / 0.000` |
| `v=3` | `0.9667` | `-0.2286` | `0.7167` | `1.0000` | `+4.97` (`-12.97 -> -8.00`) | `-0.38` (`-13.35`) | `0.000 / 0.000` |
| `v=4` | `0.9750` | `-0.4320` | `0.7125` | `1.0000` | `+3.54` (`-12.97 -> -9.43`) | `+0.72` (`-12.25`) | `0.000 / 0.000` |
| `v=5` | `0.9750` | `-0.4180` | `0.6958` | `1.0000` | `+2.62` (`-12.97 -> -10.35`) | `+0.75` (`-12.22`) | `0.000 / 0.004` |

- Reasoning and recovery start strongly aligned at `v=0` (`cos = +0.6928`), orthogonalize at `v=1..2`, and diverge into antipodal `97.5%` linearly separable attractors by `v=4..5`.
- Single-visit dose-matched `donor_causal_patch` yields a `227x` larger logit-margin shift (`+6.83` vs `+0.03` orthogonal random at `v=1`) with `0.000` clean reasoning corruption at `v=2..5`, yet `0.000` argmax flips against the `-12.97`-nat multi-visit decision margin (honestly reported null flip result, `bpd_mechanism_verified = False`).

### 3. Empirical Capability-Density Frontier (5 seeds, Empirical Achievable Bounds Only)

- **Rank Sweep (`T = 6`):** `r = 1` (`1,611` trainable params, `eff_r = 1.00`) already achieves `rec = 1.0000`, `rea = 0.6533`, `ret = 0.8525`, `joint = 0.8300`. Peak rank-Pareto joint accuracy is `r = 2` (`2,507` trainable params, `eff_r = 1.85`, `joint = 0.8325`), while `r = 16` (`15,051` trainable params, `eff_r = 4.70`) peaks on reasoning (`0.6642`). No rank meets the `90% / 90% / 95%` joint gate at `d_model = 64` / `200` steps.
- **Depth Sweep (`r = 8`):** `T = 2` (`4.13M` FLOPs) achieves highest joint mean (`0.8444`, `ret = 0.8817`); `T = 8` (`16.52M` FLOPs) achieves highest multi-step reasoning (`0.6717`, `joint = 0.8396`); `T = 10` (`20.65M` FLOPs) degrades (`rea = 0.6358`, `joint = 0.8198`).
