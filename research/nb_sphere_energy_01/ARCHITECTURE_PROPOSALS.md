# Prospective Nested-Loop Architectures (Specified Separately for Review)

> **Authorization Status:** `PROPOSAL_FOR_REVIEW_ONLY` — `implemented_for_training = false`, `training_authorized = false`.
>
> **Strict Separation Rule:** Everything in this document modifies model dynamics and/or adds trainable parameters around `Nanbeige/Nanbeige4.3-3B@1839e48bbb22c1991b1b7ff53122a26d981fc82d`. It is strictly separated from the frozen-weight, read-only observer harness (`Arms A–D`). **Zero training or paid compute is authorized or executed in `NB-SPHERE-ENERGY-01`.**

Machine-readable specification: [`configs/prospective_nested_loops.json`](configs/prospective_nested_loops.json) · Exact parameter audit: [`receipts/footprint_audit.json`](receipts/footprint_audit.json).

---

## 1. Epistemological & Gate Prerequisites Before Any Training

Before ANY proposal below may be implemented for training:
1. **Stage B Live-Checkpoint Qualification (`Arms A–D` Frozen):** Run the read-only observers on real frozen `Nanbeige 4.3-3B` (BF16 CPU/GPU + converted `Q4_1` XDNA2 NPU for exact same-checkpoint parity) across fresh, root-disjoint Stagecraft quads (strictly preserving all 7 BPD sealed reserves + `nb_sphere_energy_01_sealed_confirm_48`).
2. **Non-Compensatory MAM-01 & EvalMath Strict Preflight:** Demonstrate genuine incremental signal over Arm A calibrated terminal confidence (`conf_margin_top12` / `output_full_vocab_p1`) AND matched shuffled-visit / permuted-intrinsic shams on development roots. Remember `GAUGE-05`'s lesson (`6352667a`): geometric invariance does **not** override a reliability `HOLD`.
3. **Explicit Human Authorization:** Obtain separate sign-off specifying exact GPU/NPU budget and stopping rules.

---

## 2. Proposal Comparison Matrix

| Proposal | Inspiration Pins | LSA Schedule Word $w$ | Exact Added Trainable Params (`% of 4.17B`) | Step-0 Frozen Equiv? | True nGPT / EBR Dynamics? | Est. Stage-1 Train VRAM (Frozen Base) | Fits Local RTX 5080 `16 GiB`? |
|---|---|---|---:|---|---|---:|---|
| **`P1` Loop-Conditioned Coda** | `Dory 2.0` (`d6a003a0`), `Nanbeige 4.3` | `E_in.(C_cond.L_22c.N.Delta)^4.MCoda.H_lm` | **`45,027,328`** (`1.080%`) | **Yes** (zero-init) | Dory 2.0 adaptive-delta + $(\tau_i, \kappa)$ | `10.64 GiB` | **Yes** (`14G` lease) |
| **`P2a` Tangent Spherical Adapters** | `Dory 1.0` (`ee517dd3`), `nGPT` (`ed19eb23`) | `E_in.(L_22.TangentSphUpdate.N)^K.H_lm` | **`4,460,544`** (`0.107%`) | **Yes** (zero-init) | **NO** *(frozen Euclidean base weights)* | `10.03 GiB` | **Yes** (`14G` lease) |
| **`P2b` Scratch nGPT Nested Loop** | `Dory 1.0`, `nGPT` (`2410.01131v2`) | `E_in.I_blk.(R_blk)^K.O_blk.H_sz` | **`3,975,229,440`** (`95.334%`) | No | **Yes** *(true unit-norm manifold)* | `71.24 GiB` *(full pretrain)* | **NO** *(multi-GPU cluster)* |
| **`P3` EBR Bottleneck Coda Refiner** | `EBR` (`5036bda8`, `2611.08977v1`) | `E_in.(L_22.N)^2.Enc_z.((G_E.P_sph)^8)^2.Dec_z.H_lm` | **`4,523,520`** (`0.108%`) | **Yes** (zero-init `Dec_z`) | Bottleneck EBR only *(not board CSP)* | `11.33 GiB` *(2nd-order)* | **Yes** (`14G` lease) |
| **`P4` BPD Dual-Timescale Meta-Coda** | `Nanbeige`, `Dory 1/2`, `EBR`, `NietzscheKey` | `E_in.((L_22.N)^2.Obs_SE.M_coda.Bridge)^2.H_lm` | **`8,658,432`** (`0.208%`) | **Yes** (zero-init `Bridge`) | Hybrid dual-timescale outer coda | `10.10 GiB` | **Yes** (`14G` lease) |

---

## 3. Detailed Architectural Specifications & Risk Reviews

### 3.1 `P1` — Dory 2.0-Inspired Zero-Init Loop Conditioning + Adaptive-Delta + Meta-Coda
- **Mechanism:** Mirrors Dory 2.0's verified mechanism (`d6a003a0`, report SHA-256 `10c3fd0d...`): a sinusoidal conditioner $c_i = \mathrm{MLP}([\phi(\tau_i), \phi(\kappa)])$ with progress $\tau_i = i/k$ and budget $\kappa = k/4$, bottleneck FiLM modulation (`256 -> 32 -> 3*3072`) + rank-`64` loop adapters across all `22` Nanbeige layers, low-rank adaptive-delta exit gate $s_i = s_{i-1} + \hat{\beta}_i \odot (r_i - s_{i-1})$, and a `2`-layer `1024`-d meta-coda readout head.
- **Exact Parameter Accounting (`45,027,328`):** `Cond_MLP` (`81,920`) + `22` bottleneck FiLM modulators (`6,668,288`) + `22` rank-64 adapters (`8,650,752`) + low-rank adaptive-delta gate (`2,359,296`) + `2`-layer `1024`-d SwiGLU `MetaCoda` (`27,267,072`).
- **Why Attractive:** Preserves exact frozen `Nanbeige 4.3-3B` outputs at initialization (`K=2`), directly addresses `BLC-22`'s empirical finding that naive elastic over-looping (`loops=4`) collapsed Nanbeige's specificity (`0.792 -> 0.167`) because native Nanbeige has no loop-progress conditioning!
- **Key Risks:** Can overfit Stagecraft without Dory 2.0's `10%` 1-loop rank override and diverse general-text replay; exit gate $\hat{\beta}_i$ may collapse to identity bypass without depth distillation.

### 3.2 `P2a` vs. `P2b` — Tangent Spherical Retrofit vs. From-Scratch Intrinsic nGPT
- **Critical Distinction (`nGPT` `arXiv:2410.01131v2`):** Retrofitting tangent-space rotational adapters (`P2a`, `4,460,544` params: `22` rank-32 tangent updates + per-layer angular/radial gates) onto frozen Euclidean Nanbeige weights is **NOT** equivalent to nGPT or Dory 1.0, because Nanbeige's frozen weight rows do not reside on $S^{d-1}$ and its Pre-RMSNorm residual stream encodes information in radial scale.
- **Why `P2b` Is Infeasible Locally & Scientifically Caution-Flagged:** True intrinsic nGPT (`P2b`, `3.975B` params) requires multi-trillion-token pretraining (`6T` tokens for Dory 1.0) with post-step weight normalization. Moreover, `BLC-22` (`7aa7e7d6`) already demonstrated empirically that frozen `Dory 1.0-4B` suffered severe genre-switch rewrite drift (`N4 Drift = 0.232`) and `YES`-collapse (`NegSp = 0.069`), proving intrinsic hypersphere geometry alone does **not** solve Stagecraft rewrite calibration!

### 3.3 `P3` — EBR-Inspired Compressed Bottleneck Energy Refiner
- **Mechanism:** Encodes frozen Nanbeige loop-exit states `(h_exit_0, h_exit_1)` into a compressed `256`-d coda bottleneck $z_0$ (`Enc_z`), runs `C = 8` inner gradient-descent microsteps × `M = 2` outer segments on a `2`-layer `256`-d `ScalarEnergy` transformer $E_\phi(z; h_{\text{ctx}})$ (`4,523,520` total added params), projects via whole-bottleneck unit-RMS `sphere()`, halts via relative-move residual $r_t < \delta$, and writes back via zero-init `Dec_z`.
- **Critical Epistemological Warning (`EBR` `arXiv:2611.08977v1`):** Published EBR evidence is strictly on fixed-grid algorithmic CSPs (`Sudoku-Extreme`, `Maze-Hard`, `N-Queens`, `Graph Coloring`) with explicit SXM multi-solution exploration — **NOT** mature LLM retrofits. Unconstrained energy descent in LLM latent space is directly vulnerable to `BLC-16` false-consistent wrong attractors (as proved in Suite 1!) unless anchored by external symbolic verifiers and hard negative modes. Second-order autograd (`create_graph = True` on `grad_cycles = 4`) also requires `math`/`fused` SDPA and raises memory footprint (`~11.33 GiB`).

### 3.4 `P4` — Proposed BPD Dual-Timescale Nested Meta-Coda
- **Mechanism:** Wraps Nanbeige's frozen `2`-loop core (`L`-level) inside an outer `2`-layer `512`-d meta-coda register $z_H$ (`H`-level, `8,658,432` added params: `Obs_SE` encoder + `2`-layer `M_coda` with explicit `UNKNOWN` abstention head + zero-init rank-`64` cross-timescale feedback bridge $z_H \to h_L$).
- **Compute Warning:** Each outer cycle executes the full `44`-visit Nanbeige pass (`K_outer = 2` -> `88` effective layers = `2×` inference FLOPs), so `P4` must beat Arm A terminal confidence + Stage-2 deterministic symbolic solving on **cost per verified quad** before any scaling is justified.
