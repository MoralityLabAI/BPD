# `NB-EBR-PT-01` — Nanbeige Nested Meta-Coda Qualification Report

**Status / Verdict:** **`PRE_COMPUTE_QUALIFICATION_COMPLETE_ZERO_GPU_COMMITTED`** *(Dataset manifest, sealed-cohort custody, CPU reference benchmark, optimizer audit, and VRAMorama/NPU lease estimate complete; `0` GPU hours, `0 MiB` GPU VRAM, `0.00 USD` paid compute; Stage B awaits explicit authorization; coupled/unfrozen architectures remain **BLOCKED**.)*

**Branch:** `review/nb-ebr-pt-01` (isolated review worktree on `MoralityLabAI/BPD`)
**Deliverables:** [`DATASET_MANIFEST.md`](DATASET_MANIFEST.md) · [`OPTIMIZER_AUDIT.md`](OPTIMIZER_AUDIT.md) · [`manifests/LEASE_AND_COMPUTE_PLAN.md`](manifests/LEASE_AND_COMPUTE_PLAN.md) · [`configs/upstream_pins.json`](configs/upstream_pins.json) · [`receipts/cpu_reference_benchmark.json`](receipts/cpu_reference_benchmark.json) · [`receipts/SHA256SUMS.txt`](receipts/SHA256SUMS.txt)

---

## 1. Scientific Scope & Epistemological Boundary

`NB-EBR-PT-01` is a **narrow, decoupled observer post-training qualification package** — explicitly **not** another general reasoning SFT and **not** a coupled backbone retrofit.

- **Frozen Base:** [`Nanbeige/Nanbeige4.3-3B@1839e48b`](https://huggingface.co/Nanbeige/Nanbeige4.3-3B/tree/1839e48bbb22c1991b1b7ff53122a26d981fc82d) BF16 (`4,169,800,704` params, `8.34 GB` BF16, `22` physical layers × `2` native loops = `44` logical visits, `skip_loop_final_norm = false`, `hidden_size = 3072`, `rope_theta = 120,000,000`), weights strictly frozen.
- **Trainable Component:** A small read-only observer (`~1.61M` params at `d = 3072`, `< 0.04%` of Nanbeige) trained independently on verifier-labeled Stagecraft transitions contrasting four mutually exclusive classes: `CORRECT_REVISION`, `REGRESSION`, `STABLE_VALID`, and `STABLE_WRONG` (including `50%` hard-negative `STATIONARY_WRONG` attractors).
- **Primary Question:** Can a decoupled observer **distinguish verified semantic progress from mere latent stationarity** on unseen Stagecraft worlds and meaning-preserving rewrites — outperforming native output confidence (`GAUGE-05`), ordinary supervised (`Gimme O1/O2`), and hyperspherical matched controls at matched data and compute — *before* any coupled architecture is ever considered?
- **Standalone Value Criterion:** Even if Nanbeige's raw task accuracy never changes, a calibrated decoupled observer that reliably predicts verified semantic transitions and rejects confident stationary-wrong attractors under meaning-preserving rewrites is a valuable standalone result. Conversely, if native output confidence wins (as in `GAUGE-05`) or ordinary/spherical observers dominate at lower cost (as in `Gimme`), the gate returns **`HOLD`** honestly.

### Architectural Contrast (LSA Notation) vs. `Gimme` Frozen Retrofit

| System | LSA Form | Backbone Coupling | Trainable Scope | Status |
|---|---|---|---|---|
| Native `Nanbeige 4.3` baseline | $E_{\text{in}} \cdot (L_{22} \cdot N)^2 \cdot H_{\text{lm}}$ | Frozen native 2-pass | `0` (`ctrl0`: `20` cal params) | Baseline |
| **`NB-EBR-PT-01` Decoupled Observer (This Study)** | $E_{\text{in}} \cdot (L_{22} \cdot N)^2 \cdot H_{\text{lm}} \;\Vert\; O_{\text{ebr\_pt01}}(H_{1:44}, c_{\text{out}})$ | **Strict read-only tap (`detach()`)** — zero perturbation to residual stream or logits | `~1.61M` (`0.039%`) observer only | **Stage-A CPU qualified; Stage-B gated** |
| `Gimme/qwen_gimme_ebr_01` (`E1`/`E2` retrofit) | Coupled residual/head injection on frozen `Qwen3.5-0.8B` | Perturbs hidden state / logits -> retention KL risk | Adapter + energy head | Prior `NO-GO / HOLD (0/5 gates)` |
| Prospective Coupled Meta-Coda (Phase 3) | Feedback-gated loop control | Alters pass-2/pass-3 state | Adapter / loop controller | **STRICTLY BLOCKED** pending Stage-B pass |

---

## 2. Resolved Pinned Sources (Zero Mutable Links or Tracking Parameters)

All upstream and internal references are resolved to immutable commits/versions in [`configs/upstream_pins.json`](configs/upstream_pins.json):

| Anchor | Pinned Revision | Role in `NB-EBR-PT-01` |
|---|---|---|
| **Nanbeige 4.3-3B BF16** | [`Nanbeige/Nanbeige4.3-3B@1839e48b`](https://huggingface.co/Nanbeige/Nanbeige4.3-3B/tree/1839e48bbb22c1991b1b7ff53122a26d981fc82d) ([`config.json`](https://huggingface.co/Nanbeige/Nanbeige4.3-3B/blob/1839e48bbb22c1991b1b7ff53122a26d981fc82d/config.json)) | Frozen native two-pass recurrent base (`22 × 2 = 44` visits, `d = 3072`, `rope_theta = 120M`) |
| **BLC-21 Stagecraft** | [`MoralityLabAI/BPD@805f235d`](https://github.com/MoralityLabAI/BPD/tree/805f235debc3394838014013308c94231489cecf/mechinterp/bpd/experiments/blc21) ([`VERDICT.md`](https://github.com/MoralityLabAI/BPD/blob/805f235debc3394838014013308c94231489cecf/mechinterp/bpd/experiments/blc21/VERDICT.md)) | Fresh benign Stagecraft 4-play Quad generator (`N1–N3` structured + `N4` Author A Epistolary vs. Author B Legal Brief) & rewrite-invariance contract |
| **EBR §3 & Appendix A** | [`arXiv:2611.08977v1`](https://arxiv.org/html/2611.08977v1) · [`wwillchen/ebr@5036bda8`](https://github.com/wwillchen/ebr/tree/5036bda850a3db12f0db381935d1a4cbbfda9c30) | Manifold descent Eq. (2), step residual Eq. (4), convergence supervision Eq. (5) ($\kappa = 0.05$), App. A.2 `Muon + AdamW`, App. A.3 gradient clipping; explicitly notes *"Convergence alone does not imply correctness"* |
| **GAUGE-05 Negative Calibration Control** | [`MoralityLabAI/BPD@6352667a`](https://github.com/MoralityLabAI/BPD/blob/6352667aa22181283794f6631d0a584fad0ed58f/research/bpd_gauge_05/REPORT.md) | Frozen Nanbeige 4.3-3B (BF16) & 4.2-3B (Q4_1 NPU) negative calibration control: terminal full-vocab confidence beat intrinsic probes (`HOLD`); motivates `Bench B` null stress test |
| **Gimme Frozen-Retrofit Baseline** | [`MoralityLabAI/DataGoblin@691351b1`](https://github.com/MoralityLabAI/DataGoblin/blob/691351b111f01bde6e7ba4cd2caa389d92d00dfc/Gimme/qwen_gimme_ebr_01/REPORT.md) | Prior frozen-retrofit `NO-GO/HOLD (0/5 gates)`: `O2_deep_ctrl` beat `E1`/`E2`, raw `-E` AUROC at chance (`0.457–0.524`), `79.4%–95.1%` low-energy false consistency, `1.64×–2.54×` eager autograd wall-clock penalty |
| **NB-SPHERE-ENERGY-01 (Sibling)** | [`MoralityLabAI/BPD@125e9dc7`](https://github.com/MoralityLabAI/BPD/blob/125e9dc7f502abc1f0b70799d362b9e85ddb6090/research/nb_sphere_energy_01/REPORT.md) | Sibling frozen-observer tournament (PR #441) establishing spherical/energy diagnostic framing |

---

## 3. Dataset Manifest & Sealed-Cohort Custody Summary

Full specification: [`DATASET_MANIFEST.md`](DATASET_MANIFEST.md) · [`configs/dataset_manifest.json`](configs/dataset_manifest.json) · [`receipts/dataset_manifest_receipt.json`](receipts/dataset_manifest_receipt.json).

- **Exact Disjointness Witness (`ACCEPT_DISJOINT_AND_SEALED`):** `656` unique normalized passage SHA-256 digests across `train` (`48` roots / `192` plays), `cal` (`16` roots / `64` plays), `dev_unseen` (`36` roots / `144` plays), and hash-committed `nb_ebr_pt_01_sealed_confirm_64` (`64` roots / `256` plays, **UNOPENED**). All `6` pairwise split overlaps = **`0`**, strictly ascending digest verification = **`true`**.
- **`BLC-17` `72`-World Reserve Exclusion:** All `72` exact `canonical_csp_sha256` hashes loaded into [`configs/sealed_cohort_exclusions.json`](configs/sealed_cohort_exclusions.json) (`blc17_sealed_72_evaluated = false`); verified **`blc17_sealed_72_overlap = 0`** across both `Bench A` and `Bench B`.
- **All `10` Sealed Reserves Strictly Preserved (`accessed = false`):** `blc17_72world_reserve`, `gauge05_conf_split_sealed`, `nk01_confirm_seen_72`, `nk01_confirm_unseen_72`, `nk03_confirm_24`, `nc09_fixed12_confirm`, `amm11_128_confirm_roots`, `nb_sphere_energy_01_sealed_confirm_48`, `qwen_gimme_ebr_01_confirm_sealed`, and `nb_ebr_pt_01_sealed_confirm_64`.
- **Non-Vacuous Hard `STATIONARY_WRONG` Attractors Verified:** Exact `50%` of `STABLE_WRONG` plays (`24` train, `8` cal, `18` dev_unseen) carry tiny latent movement $\|\Delta h\|$, tight angular contraction, and overconfident terminal logits while violating predicate-evidence consistency.

---

## 4. CPU Reference Benchmark Results (3 Seeds, `0 MiB` GPU VRAM, `99.31 s`)

Source: [`receipts/cpu_reference_benchmark.json`](receipts/cpu_reference_benchmark.json) (`torch 2.15.0+cpu`, `cuda_initialized = false`, `3` seeds `[202601, 202602, 202603]`, `40` epochs, `batch = 32`, matched `Muon+AdamW` optimizer + bias-corrected `EMA = 0.99` across Controls `1–3`, `cal`-only Platt scaling).

All metrics below are **unseen `dev_unseen` (`36` roots = `144` plays)** means across `3` seeds, with paired root-cluster bootstrap `95%` CIs (`2,000` resamples over `36` independent root quads) and exact Clopper-Pearson `95%` intervals on uncollapsed selective risk at `60%` coverage (`86/144`).

### 4.1 Bench A — Progress vs. Mere Latent Stationarity (Confounded Confidence + Radial & Rewrite Nuisance)

| Control (`d = 64` params) | 4-Class Macro-F1 | Prog. vs. Stat. AUROC | Hard `STAT_WRONG` FA Rate | Valid AUROC (Orig / Shuf-Visit) | Brier (`all` / `orig` / `rew`) | `ΔBrier` vs. `ctrl0` `[95% CI]` | `ΔBrier` vs. `ctrl1` `[95% CI]` | `ΔBrier` vs. `Shuf` `[95% CI]` | Rew. Bin. Inv. / Drift | Cond. Risk@60% (`86/144`, Seed 0 `[CP95]`) | Train `s`/seed | Stage-1 Gate Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`ctrl0` Native Conf.** (`20`) | `0.245` | `0.348` | **`0.444`** ❌ | `0.472` / `0.472` | `0.2492` (`0.2504`/`0.2480`) | `+0.0000` | `-0.2044` `[-0.225, -0.180]` | `0.0000` | `0.606` / `0.019` | `51.6%` (`46/86 = 53.5%` `[42.4, 64.3]`) | `1.76` | **`HOLD`** (`1/5`) |
| **`ctrl1` Ordinary MLP** (`25,797`) | `0.956` | `0.999` | `0.000` | `0.985` / `0.879` | `0.0449` (`0.0303`/`0.0595`) | `+0.2044` `[+0.181, +0.225]` | `0.0000` | `+0.1312` `[+0.084, +0.183]` | `0.903` / `0.116` | `17.1%` (`15/86 = 17.4%` `[10.1, 27.1]`) | `3.11` | **`HOLD`** (`4/5`, fails G2 vs `ctrl2`) |
| **`ctrl2` Spherical + Radius** (`26,245`) | **`0.986`** | **`1.000`** | **`0.000`** | `0.998` / `0.930` | `0.0182` (`0.0187`/`0.0177`) | `+0.2311` `[+0.218, +0.242]` | `+0.0267` `[+0.010, +0.045]` | `+0.1327` `[+0.088, +0.183]` | `0.949` / `0.068` | **`16.3%`** (`14/86 = 16.3%` `[9.2, 25.8]`, `-35.3 pp` vs `ctrl0`) | **`2.19`** | **`CPU_FIXTURE_QUALIFIED`** (`5/5`) |
| **`ctrl3` EBR-Inspired** (`25,992`) | `0.972` | **`1.000`** | **`0.000`** | **`0.998`** / `0.912` | **`0.0154`** (`0.0143`/`0.0165`) | **`+0.2338`** `[+0.225, +0.242]` | **`+0.0295`** `[+0.009, +0.053]` | **`+0.1445`** `[+0.101, +0.189]` | **`0.968`** / **`0.059`** | **`16.3%`** (`14/86 = 16.3%` `[9.2, 25.8]`, `-35.3 pp` vs `ctrl0`) | `4.92` | **`CPU_FIXTURE_QUALIFIED`** (`5/5`) |

**Key Scientific Observations on Bench A (Honest Nuance):**
1. **Hard `STATIONARY_WRONG` Attractors Break Native Confidence (`ctrl0`):** `ctrl0` falls below chance on Progress-vs-Stationarity (`AUROC = 0.348`), falsely accepts **`44.4%`** of hard stationary-wrong attractors (violating `G4 <= 20%`), and suffers `51.6%` conditional risk at `60%` coverage (`seed0: 46/86 = 53.5%`, unconditional FA `46/144 = 31.9%`).
2. **Unit-Scale Geometry (`ctrl2` & `ctrl3`) Clearly Beats Euclidean MLP (`ctrl1`):** Under world-level radial scaling nuisance (`0.65×–1.65×`) and cross-author `N4` rewrite shifts, Euclidean `ctrl1` degrades sharply on rewrites (`Brier_orig = 0.0303 -> Brier_rew = 0.0595`, `ΔBrier_rew = +0.0291`, probability drift `0.116`) and fails Gate G2 against `ctrl2` (`ΔBrier = -0.0267 [-0.044, -0.011]`). Both `ctrl2` (`Brier = 0.0182`, `ΔBrier_rew = -0.0010`) and `ctrl3` (`Brier = 0.0154`, `ΔBrier_rew = +0.0022`) defeat `ctrl1` with `95%` root-bootstrap CIs strictly above `0`.
3. **Genuine Pareto Tradeoff Between `ctrl2` (Spherical) and `ctrl3` (EBR) — Why Both Controls Stay Essential:** `ctrl3` (EBR) achieves the lowest overall Brier (`0.0154` vs. `0.0182`, paired contrast `+0.0028 [-0.0080, +0.0149]`, not statistically separated) and highest binary rewrite invariance (`0.968` vs. `0.949`, lower probability drift `0.059` vs. `0.068`). Meanwhile, `ctrl2` (Spherical) achieves slightly higher 4-class transition Macro-F1 (`0.986` vs. `0.972`, contrast `+0.0139 [-0.0046, +0.0301]`) at **`2.24×` faster training wall-clock** (`2.19s` vs. `4.92s/seed`). Neither strictly dominates the other on CPU fixtures — proving that `ctrl2` MUST remain a first-class Stage-B competitor against `ctrl3`.
4. **Raw EBR Diagnostics Expose a Critical Mechanism (`p_conv` vs. Contrastive Energy):** Inside `ctrl3` on Bench A:
   - Supervised scalar energy `-E1` achieves **`AUROC = 0.9657`** and energy descent `-ΔE` separating `CORRECT_REVISION` from `REGRESSION` achieves **`AUROC = 0.9969`** (because `E_phi` is explicitly supervised with contrastive ranking against hard `STATIONARY_WRONG` states).
   - **However, standalone EBR Eq. (5) convergence probability `p_conv = σ((δ - r_ebr)/κ)` scores `AUROC = 0.4236` overall and `0.3820` against `STATIONARY_WRONG`!** This directly confirms `EBR` §3's own warning (*"Convergence alone does not imply correctness"*): a small virtual step `r_ebr` measures local flatness, not semantic truth; without contrastive energy supervision + the meta-coda transition head, raw step-convergence alone fails on flat wrong attractors.

### 4.2 Bench B — `GAUGE-05` / `Gimme` Negative Calibration Stress Control (Terminal Confidence Dominates)

When terminal full-vocab confidence already captures ground-truth validity (including `35%` non-`True`/`False` formatting failures, matching `GAUGE-05`) and hidden-state trajectories are high-variance nuisance noise, **every hidden-state observer MUST honestly fail Gate G1 and return `HOLD`**:

| Control | 4-Class Macro-F1 | Brier (`all`) | `ΔBrier` vs. `ctrl0` `[95% CI]` | Valid AUROC (Orig / Shuf-Visit) | `ΔBrier` vs. `Shuf` `[95% CI]` | Rew. Bin. Inv. / Drift | Cond. Risk@60% (Seed 0) | Stage-1 Gate Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`ctrl0` Native Conf.** | `0.418` | **`0.0005`** | `0.0000` | **`1.000`** / `1.000` | `0.0000` | **`1.000`** / **`0.016`** | **`16.3%`** (`14/86`) | **BASELINE WINNER (`HOLD` for upgrades)** |
| `ctrl1` Ordinary MLP | `0.453` | `0.1065` | `-0.1060` `[-0.133, -0.081]` | `0.931` / `0.939` | `-0.0076` `[-0.035, +0.017]` | `0.727` / `0.287` | `22.5%` (`21/86 = 24.4%`) | **`HOLD`** (`2/5`) |
| `ctrl2` Spherical + Radius | `0.512` | `0.0112` | `-0.0106` `[-0.019, -0.004]` | `0.999` / `0.999` | `+0.0039` `[-0.006, +0.016]` | `0.963` / `0.040` | `16.3%` (`14/86`) | **`HOLD`** (`3/5`) |
| `ctrl3` EBR-Inspired | `0.458` | `0.0609` | `-0.0603` `[-0.079, -0.044]` | `0.978` / `0.978` | `-0.0028` `[-0.028, +0.022]` | `0.838` / `0.174` | `18.2%` (`16/86 = 18.6%`) | **`HOLD`** (`2/5`) |

- On Bench B, `ctrl3`'s raw energy diagnostics also collapse cleanly to chance — **`raw_neg_E1_auroc = 0.5174`**, **`raw_neg_delta_E = 0.4352`**, **`p_conv_auroc = 0.5023`** — reproducing `Gimme`'s negative calibration result (`0.457–0.524`) and verifying that our gating suite does **not** rubber-stamp hidden-state complexity when terminal confidence suffices.

---

## 5. Optimizer Audit & Compute Lease Summary

- **Optimizer Audit ([`OPTIMIZER_AUDIT.md`](OPTIMIZER_AUDIT.md)):**
  - `Muon + AdamW` (`EBR` App. A.2, `5`-step NS, `clip = 1.0`, bias-corrected `EMA = 0.99`) wins on accuracy (`0.9653`), Brier (`0.05411`), zero non-finite gradients, and bounds `proj_z` spectral norm at **`1.5527`** (vs. `7.4236` clipped `AdamW` and `10.3411` unclipped 2nd-order autograd).
  - Un-warmed raw `EMA = 0.999` retains `78.65%` initialization weights over `240` steps and blows up Brier to `0.13146` — **banned** for short-horizon observer training.
  - Closed-form analytic $\nabla_{\hat{z}} E_\phi$ matches eager `torch.autograd.grad` to `<= 7.45e-9` at both `d = 64` and `d = 3072` and delivers **`1.924×` (`d = 64`) / `1.292×` (`d = 3072`) inference speedup** inside `torch.no_grad()`.
- **VRAMorama & NPU Lease Estimate ([`manifests/LEASE_AND_COMPUTE_PLAN.md`](manifests/LEASE_AND_COMPUTE_PLAN.md) · [`manifests/vramorama_lease_estimate.json`](manifests/vramorama_lease_estimate.json)):**
  - **Live Host Snapshot (`vramorama 0.16.1`):** RTX 5080 Laptop (`16,003 MiB`) was observed at `15,512 MiB` in use (`5,378 MiB` spilled to RAM, `3` resets in past `24h`). Zero GPU compute was touched (`execution_authorized = false`).
  - **Path A (NPU-First, `0.000` GPU-hrs):** Convert `Nanbeige/Nanbeige4.3-3B@1839e48b` (`rope_theta = 120M` — do NOT substitute local `4.2-3B` with `rope_theta = 70M`) to XDNA2 Q4_1 (`~2.83 GB`) via `Dexy-s-NPU-Runners` (`0 MiB` GPU VRAM, `~6.5 min` for `768` plays, `207.6 MB` cached features) + train all `4 × 3 = 12` decoupled `d = 3072` observers on CPU (`~6.0 min`, `0 MiB` GPU VRAM).
  - **Path B (Exact BF16 GPU Parity, `0.088` total GPU-hrs):** Phase 1B `vramorama run --vram 11G --max-commit 92 --guard-power 60 --restart 3 --after-quiet 120` (`9.12 GiB` peak, `~4.5 min` = `0.075` GPU-hrs) + Phase 2 `2G` lease (`0.65 GiB` peak, `~45 s` = `0.013` GPU-hrs).
  - **Phase 3 (Coupled / Unfrozen Backbone):** **STRICTLY BLOCKED** (unfrozen full BF16 AdamW requires `~64.5 GiB` and does not fit RTX 5080 `16 GiB`; even frozen-base coupled adapters require `~11.4 GiB` and explicit pass of all 5 Stage-1 decoupled gates first).

---

## 6. Stage-B Go/No-Go Decision Gate (Before Committing Any Compute)

1. **Ready for Human Authorization:** Stage-B decoupled feature extraction (`train=120`, `cal=24`, `dev_unseen=48` roots; `nb_ebr_pt_01_sealed_confirm_64` strictly **UNOPENED**) + `4 × 3` matched-control training on frozen `Nanbeige/Nanbeige4.3-3B@1839e48b` (`0.000` GPU-hrs on NPU+CPU, or `0.088` GPU-hrs on RTX 5080 BF16 via `vramorama`).
2. **Non-Compensatory Promotion Gates (`G1–G5`) to Ever Consider Sealed Confirm or Coupled Meta-Coda:**
   - **G1:** Beat `ctrl0` (native full-vocab output confidence) on unseen `dev_unseen` paired root `95%` CI LCB `> 0` (`ΔBrier >= 0.015` or selective risk@60% gain `>= 5.0 pp`).
   - **G2:** `ctrl3` (EBR) or `ctrl2` (Spherical) beats `ctrl1` (Ordinary) on Progress-vs-Stationarity AUROC / Brier / Macro-F1 at matched compute; honestly report whether `ctrl3` justifies its `2.96×` observer FLOPs over `ctrl2`.
   - **G3:** Rewrite calibration drift `|ΔBrier_rew| <= 0.03`, binary rewrite invariance `>= 0.85`, AND strictly beats shuffled-visit sham.
   - **G4:** Hard `STATIONARY_WRONG` false-accept rate `<= 0.20` (preventing `Gimme`'s `79.4%–95.1%` false-consistency failure).
   - **G5:** Zero NaN/Inf gradients and closed-form analytic inference overhead audited cleanly.
   - If real frozen Nanbeige 4.3 behaves like `GAUGE-05` (`Bench B`), record **`HOLD`** cleanly without touching `nb_ebr_pt_01_sealed_confirm_64` or launching any coupled training.
